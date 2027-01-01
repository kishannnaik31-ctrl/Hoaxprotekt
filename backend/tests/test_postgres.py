"""Tests that need a real PostgreSQL server.

Skipped without HOAXPROTEKT_TEST_DATABASE_URL. With it, all other tests also run
on PostgreSQL.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from database import POSTGRES_URL, connect, run_sql

from app import postgres, storage
from app.config import Settings
from app.errors import ApiError
from app.schemas import UpdateRequest
from app.storage import open_store

needs_postgres = pytest.mark.skipif(
    not POSTGRES_URL, reason="HOAXPROTEKT_TEST_DATABASE_URL is not set"
)
LIMITS = {"min_clients": 3, "max_abs_weight": 10.0}


@pytest.fixture
def other_store(settings):
    """A second server process would use the same database like this."""
    store = open_store(settings)
    store.initialize()
    yield store
    store.close()


@pytest.fixture
def make_update(update):
    def _make_update(name, round_number=0):
        body = {**update, "client_id": name, "round": round_number}
        return UpdateRequest.model_validate(body)

    return _make_update


def wait_until_blocked(settings):
    """Wait until another connection is waiting for a lock."""
    for _ in range(100):
        waiting = run_sql(
            settings,
            "SELECT 1 FROM pg_locks WHERE NOT granted AND pid IN "
            "(SELECT pid FROM pg_stat_activity "
            "WHERE application_name = current_setting('application_name'))",
        )
        if waiting:
            return
        time.sleep(0.05)
    raise AssertionError("nothing is waiting for the lock")


@needs_postgres
def test_backend_really_uses_postgres(client, settings):
    assert isinstance(client.app.state.store, postgres.PostgresStore)
    assert not settings.database_path.exists()


@needs_postgres
def test_two_servers_publish_only_one_model(client, settings, other_store, make_update):
    stores = [client.app.state.store, other_store]
    for index, name in enumerate(("a", "b", "c")):
        stores[index % 2].queue_update(make_update(name))

    def aggregate(index):
        try:
            return stores[index % 2].aggregate_round(0, **LIMITS).current_round
        except ApiError as error:
            return error.content["code"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(aggregate, range(8)))
    assert sorted(results, key=str) == [1] + ["STALE_ROUND"] * 7
    assert run_sql(settings, "SELECT COUNT(*) FROM aggregations") == [(1,)]


@needs_postgres
def test_two_servers_never_lose_an_update(client, settings, other_store, make_update):
    stores = [client.app.state.store, other_store]
    for name in ("a", "b", "c"):
        other_store.queue_update(make_update(name))

    def work(index):
        if index == 10:
            return other_store.aggregate_round(0, **LIMITS)
        try:
            stores[index % 2].queue_update(make_update(f"client_{index}"))
        except ApiError as error:
            return error.content["code"]
        return "accepted"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(work, range(40)))
    result = results.pop(10)
    assert set(results) <= {"accepted", "STALE_ROUND"}
    assert result.client_count == 3 + results.count("accepted")
    assert run_sql(settings, "SELECT COUNT(*) FROM model_updates") == [(0,)]


@needs_postgres
def test_update_waits_for_a_running_aggregation(client, settings, make_update):
    """An update that waited must see the new round, not the old one."""
    store = client.app.state.store
    with connect(settings) as writer, ThreadPoolExecutor() as pool:
        writer.execute("BEGIN")
        writer.execute("SELECT id FROM model_state FOR UPDATE")
        waiting = pool.submit(store.queue_update, make_update("late"))
        wait_until_blocked(settings)
        writer.execute("UPDATE model_state SET current_round = 1")
        writer.execute("COMMIT")
        with pytest.raises(ApiError) as error:
            waiting.result(timeout=5)
    assert error.value.content["code"] == "STALE_ROUND"
    assert run_sql(settings, "SELECT COUNT(*) FROM model_updates") == [(0,)]


@needs_postgres
def test_write_gives_up_if_the_lock_is_never_released(
    client, settings, make_update, monkeypatch
):
    monkeypatch.setattr(postgres, "TIMEOUT_SECONDS", 1)
    store = client.app.state.store
    with connect(settings) as writer:
        writer.execute("BEGIN")
        writer.execute("SELECT id FROM model_state FOR UPDATE")
        with pytest.raises(psycopg.errors.LockNotAvailable):
            store.queue_update(make_update("a"))
        writer.execute("ROLLBACK")
    store.queue_update(make_update("a"))  # nothing was saved, so a retry works


@needs_postgres
def test_lost_connection_during_aggregation_changes_nothing(
    client, settings, make_update, monkeypatch
):
    store = client.app.state.store
    for name in ("a", "b", "c"):
        store.queue_update(make_update(name))
    original = storage.federated_average

    def disconnect_and_average(updates):
        # Ends every other connection of this test, as a database restart does.
        run_sql(
            settings,
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE pid <> pg_backend_pid() "
            "AND application_name = current_setting('application_name')",
        )
        return original(updates)

    monkeypatch.setattr(storage, "federated_average", disconnect_and_average)
    with pytest.raises(psycopg.OperationalError):
        store.aggregate_round(0, **LIMITS)
    monkeypatch.undo()

    assert store.get_queue_status() == (0, 3)  # the pool connected again
    assert run_sql(settings, "SELECT COUNT(*) FROM aggregations") == [(0,)]
    assert store.aggregate_round(0, **LIMITS).client_count == 3


@needs_postgres
def test_servers_can_start_together(settings, bundle, open_client):
    settings.initial_model_path.write_text(json.dumps(bundle), encoding="utf-8")

    def start(_):
        with open_client(settings) as client:
            return client.get("/model/current").json()

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(start, range(4))) == [bundle] * 4
    assert run_sql(settings, "SELECT COUNT(*) FROM model_state") == [(1,)]


# --- These do not need a server ----------------------------------------------


def test_url_selects_postgres_and_stays_out_of_repr(monkeypatch):
    url = "postgresql://user:secret-password@localhost/db"
    monkeypatch.setenv("HOAXPROTEKT_DATABASE_URL", url)
    settings = Settings.from_env()
    assert isinstance(open_store(settings), postgres.PostgresStore)
    assert "secret-password" not in repr(settings)


@pytest.mark.parametrize("value", [None, ""])
def test_sqlite_is_used_without_a_url(monkeypatch, value):
    monkeypatch.delenv("HOAXPROTEKT_DATABASE_URL", raising=False)
    if value is not None:
        monkeypatch.setenv("HOAXPROTEKT_DATABASE_URL", value)
    assert type(open_store(Settings.from_env())) is storage.FederatedStore


@pytest.mark.parametrize("url", ["secret-password", "postgresql://u:secret%zz@h/db"])
def test_invalid_url_is_refused_without_repeating_it(url):
    with pytest.raises(ValueError, match="URL is not valid") as error:
        open_store(Settings(database_url=url))
    assert "secret" not in str(error.value)
    assert error.value.__suppress_context__  # not shown in the traceback either
