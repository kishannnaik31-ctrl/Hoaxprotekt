"""Tests for aggregating rounds. All client updates are simulated.

They show that the backend works, not that a real extension can train or submit.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from database import POSTGRES_URL, DatabaseError, run_sql

from app import storage
from app.config import Settings
from app.errors import ApiError
from app.schemas import ModelBundle, UpdateRequest
from app.storage import AggregationResult, open_store

BACKEND_DIR = Path(__file__).resolve().parent.parent


sqlite_only = pytest.mark.skipif(
    bool(POSTGRES_URL), reason="checks the SQLite database file"
)


def snapshot(settings):
    """Everything that a failed aggregation must leave unchanged."""
    return [
        run_sql(settings, f"SELECT * FROM {table} ORDER BY 1")
        for table in ("model_state", "model_updates", "aggregations")
    ]


@pytest.fixture
def store(settings, bundle):
    federated_store = open_store(settings)
    federated_store.initialize()
    federated_store.set_initial_bundle(ModelBundle.model_validate(bundle))
    yield federated_store
    federated_store.close()


@pytest.fixture
def queue(store, update):
    """Queue one simulated update per (num_examples, kernel value, bias)."""

    def _queue(*clients, round_number=0):
        for index, (num_examples, value, bias) in enumerate(clients):
            simulated = {
                **update,
                "round": round_number,
                "client_id": f"simulated_{index}",
                "num_examples": num_examples,
                "weights": {"kernel": [value] * 2048, "bias": bias},
            }
            store.queue_update(UpdateRequest.model_validate(simulated))

    return _queue


@pytest.fixture
def aggregate(store, settings):
    def _aggregate(round_number=0):
        return store.aggregate_round(
            round_number,
            min_clients=settings.min_clients,
            max_abs_weight=settings.max_abs_weight,
        )

    return _aggregate


THREE_CLIENTS = [(10, 1.0, -1.0), (30, 2.0, 0.0), (60, 4.0, 5.0)]


# --- Publishing a new model --------------------------------------------------


def test_aggregation_publishes_the_next_round(store, queue, aggregate, bundle):
    bundle_before = store.get_state().bundle
    queue(*THREE_CLIENTS)
    assert aggregate() == AggregationResult(
        aggregated_round=0, current_round=1, client_count=3, total_examples=100
    )

    state = store.get_state()
    assert state.current_round == 1
    published = state.bundle.model_dump(exclude_unset=True)
    assert published["weights"] == {
        "kernel": [float(np.float32(3.1))] * 2048,
        "bias": float(np.float32(2.9)),
    }
    assert published["metadata"] == {
        "round": 1,
        "created_by": "fedavg",
        "notes": "FedAvg of 3 client updates from round 0",
    }
    for field in bundle.keys() - {"weights", "metadata"}:
        assert published[field] == bundle[field], field
    assert list(published) == list(bundle_before.model_dump())


def test_history_keeps_the_previous_model_without_client_data(
    settings, queue, aggregate
):
    ((before,),) = run_sql(settings, "SELECT bundle_json FROM model_state")
    queue(*THREE_CLIENTS)
    aggregate()
    ((round_number, previous, clients, examples, completed_at),) = run_sql(
        settings, "SELECT * FROM aggregations"
    )
    assert (round_number, previous, clients, examples) == (0, before, 3, 100)
    assert completed_at
    assert "simulated_" not in str(snapshot(settings))


def test_every_previous_model_is_kept_over_several_rounds(
    store, settings, queue, aggregate
):
    active = []
    for round_number in range(3):
        active.append(run_sql(settings, "SELECT bundle_json FROM model_state")[0])
        queue(*THREE_CLIENTS, round_number=round_number)
        assert aggregate(round_number).current_round == round_number + 1
    history = "SELECT previous_bundle_json FROM aggregations ORDER BY round"
    assert run_sql(settings, history) == active
    assert store.get_state().bundle.metadata.round == 3


# --- Deleting used updates ---------------------------------------------------


def test_only_the_aggregated_updates_are_deleted(settings, queue, aggregate):
    queue(*THREE_CLIENTS)
    # Not possible through the API: proves that other rounds are left alone.
    run_sql(
        settings,
        "INSERT INTO model_updates SELECT 'other', model_id, 7, client_id, "
        "num_examples, format_version, feature_spec_version, kernel, bias, "
        "received_at FROM model_updates LIMIT 1",
    )
    aggregate()
    assert run_sql(settings, "SELECT update_id FROM model_updates") == [("other",)]


@sqlite_only
def test_deleted_updates_are_overwritten_in_the_database_file(
    settings, queue, aggregate
):
    queue(*THREE_CLIENTS)
    assert b"simulated_1" in settings.database_path.read_bytes()
    aggregate()
    content = settings.database_path.read_bytes()
    assert b"simulated_" not in content
    assert np.full(100, 2.0, dtype="<f4").tobytes() not in content


# --- Refused aggregations ----------------------------------------------------


@pytest.mark.parametrize("count", [0, 1, 2])
def test_too_few_updates_are_refused_and_kept(settings, queue, aggregate, count):
    queue(*THREE_CLIENTS[:count])
    before = snapshot(settings)
    with pytest.raises(ApiError) as error:
        aggregate()
    assert error.value.status_code == 409
    assert error.value.content["code"] == "NOT_ENOUGH_UPDATES"
    assert error.value.content["pending_updates"] == count
    assert error.value.content["required_updates"] == 3
    assert snapshot(settings) == before


def test_a_round_cannot_be_aggregated_twice(settings, queue, aggregate):
    queue(*THREE_CLIENTS)
    aggregate()
    before = snapshot(settings)
    with pytest.raises(ApiError) as error:
        aggregate()
    assert error.value.content["code"] == "STALE_ROUND"
    assert snapshot(settings) == before


# --- Failures ----------------------------------------------------------------

# Database triggers make each step fail without changing the code. For every step:
# when it runs, then what it does in SQLite and in PostgreSQL.
FAIL = ("SELECT RAISE(ABORT, 'forced failure');", "RAISE EXCEPTION 'forced failure';")
FAILING_STEPS = {
    "saving the history": ("BEFORE INSERT ON aggregations", *FAIL),
    "publishing the model": ("BEFORE UPDATE ON model_state", *FAIL),
    "deleting the updates": ("BEFORE DELETE ON model_updates", *FAIL),
    "published model is wrong": (
        "{} UPDATE ON model_state",
        "UPDATE model_state SET bundle_json = OLD.bundle_json;",
        "NEW.bundle_json := OLD.bundle_json; RETURN NEW;",
    ),
    "saved model is wrong": (
        "{} INSERT ON aggregations",
        "UPDATE aggregations SET previous_bundle_json = '{}';",
        "NEW.previous_bundle_json := '{}'; RETURN NEW;",
    ),
    "one update is not deleted": (
        "BEFORE DELETE ON model_updates",
        "SELECT RAISE(IGNORE) WHERE OLD.client_id = 'simulated_1';",
        "IF OLD.client_id = 'simulated_1' THEN RETURN NULL; END IF; RETURN OLD;",
    ),
}


def break_step(settings, step):
    """Make one step fail and return a function that repairs it."""
    event, sqlite_action, postgres_action = FAILING_STEPS[step]
    if not POSTGRES_URL:
        event = event.format("AFTER")
        run_sql(settings, f"CREATE TRIGGER broken {event} BEGIN {sqlite_action} END")
        return lambda: run_sql(settings, "DROP TRIGGER broken")
    run_sql(
        settings,
        "CREATE FUNCTION broken() RETURNS trigger LANGUAGE plpgsql "
        f"AS $$ BEGIN {postgres_action} END $$",
    )
    event = event.format("BEFORE") + " FOR EACH ROW"
    run_sql(settings, f"CREATE TRIGGER broken {event} EXECUTE FUNCTION broken()")
    return lambda: run_sql(settings, "DROP FUNCTION broken CASCADE")


@pytest.mark.parametrize("step", FAILING_STEPS)
def test_failed_step_changes_nothing_and_can_be_retried(
    settings, queue, aggregate, step
):
    queue(*THREE_CLIENTS)
    before = snapshot(settings)
    repair = break_step(settings, step)
    with pytest.raises((DatabaseError, RuntimeError)):
        aggregate()
    assert snapshot(settings) == before

    repair()
    assert aggregate().client_count == 3


def test_failed_calculation_changes_nothing(settings, queue, aggregate, monkeypatch):
    queue(*THREE_CLIENTS)
    before = snapshot(settings)

    def fail(_):
        raise ValueError("forced failure")

    monkeypatch.setattr(storage, "federated_average", fail)
    with pytest.raises(ValueError, match="forced failure"):
        aggregate()
    assert snapshot(settings) == before


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("kernel", b"\0"),
        ("kernel", bytes(8196)),
        ("bias", 10.5),
        ("format_version", 2),
        ("feature_spec_version", "other"),
    ],
)
def test_damaged_stored_update_stops_the_aggregation(
    settings, queue, aggregate, column, value
):
    queue(*THREE_CLIENTS)
    run_sql(
        settings,
        f"UPDATE model_updates SET {column} = ? WHERE client_id = 'simulated_1'",
        (value,),
    )
    before = snapshot(settings)
    with pytest.raises(ValueError, match="a stored update"):
        aggregate()
    assert snapshot(settings) == before


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 10.5])
def test_damaged_stored_weight_stops_the_aggregation(
    settings, queue, aggregate, value
):
    queue(*THREE_CLIENTS)
    kernel = np.zeros(2048, dtype="<f4")
    kernel[2047] = value
    run_sql(settings, "UPDATE model_updates SET kernel = ?", (kernel.tobytes(),))
    before = snapshot(settings)
    with pytest.raises(ValueError, match="outside the allowed range"):
        aggregate()
    assert snapshot(settings) == before


def test_model_for_another_round_stops_the_aggregation(
    settings, queue, aggregate, set_round
):
    set_round(4)
    queue(*THREE_CLIENTS, round_number=4)
    before = snapshot(settings)
    with pytest.raises(ValueError, match="different round"):
        aggregate(4)
    assert snapshot(settings) == before


# Stops the process after every change but before the commit. The tiny cache
# makes SQLite write unfinished changes to the file, so recovery is really used.
CRASH = """
import os
from contextlib import contextmanager
from app.config import Settings
from app.storage import open_store

settings = Settings.from_env()
store = open_store(settings)
store.initialize()
original = store._write_transaction

@contextmanager
def crash_before_commit():
    with original() as connection:
        if not settings.database_url:
            connection.execute("PRAGMA cache_size = 1")
        yield connection
        os._exit(7)

store._write_transaction = crash_before_commit
store.aggregate_round(0, min_clients=3, max_abs_weight=10)
"""


def test_stopped_process_is_undone_when_the_database_is_opened_again(
    settings, queue, aggregate
):
    queue(*THREE_CLIENTS)
    before = snapshot(settings)
    environment = {
        **os.environ,
        "HOAXPROTEKT_DATABASE_PATH": str(settings.database_path),
        "HOAXPROTEKT_DATABASE_URL": settings.database_url or "",
    }
    process = subprocess.run(
        [sys.executable, "-B", "-c", CRASH],
        cwd=BACKEND_DIR,
        env=environment,
        timeout=60,
    )
    assert process.returncode == 7
    if not POSTGRES_URL:  # unfinished work was left behind
        assert os.path.getsize(f"{settings.database_path}-journal") > 0

    assert snapshot(settings) == before
    assert aggregate().current_round == 1


# --- Settings and existing databases -----------------------------------------


@pytest.mark.parametrize("value", [1, 0, -3])
def test_minimum_clients_cannot_be_below_two(value):
    with pytest.raises(ValueError, match="min_clients"):
        Settings(min_clients=value)


def test_minimum_clients_can_come_from_the_environment(monkeypatch):
    monkeypatch.delenv("HOAXPROTEKT_MIN_CLIENTS", raising=False)
    assert Settings.from_env().min_clients == 3
    monkeypatch.setenv("HOAXPROTEKT_MIN_CLIENTS", "5")
    assert Settings.from_env().min_clients == 5


def test_database_from_before_this_phase_keeps_its_data(settings, store, queue):
    queue(*THREE_CLIENTS)
    run_sql(settings, "DROP TABLE aggregations")
    tables = ("model_state", "model_updates")
    before = [run_sql(settings, f"SELECT * FROM {table}") for table in tables]
    store.initialize()
    assert [run_sql(settings, f"SELECT * FROM {table}") for table in tables] == before
    assert run_sql(settings, "SELECT * FROM aggregations") == []


# --- POST /federated/aggregate -----------------------------------------------

UPDATE_URL = "/federated/update"
AGGREGATE_URL = "/federated/aggregate"


def submit(client, update, *names, round_number=0):
    """Submit one simulated update per name and return the status codes."""
    return [
        client.post(
            UPDATE_URL, json={**update, "client_id": name, "round": round_number}
        ).status_code
        for name in names
    ]


def test_aggregate_endpoint_publishes_the_model(client, update, bundle, caplog):
    caplog.set_level("INFO")
    assert submit(client, update, "sim_a", "sim_b", "sim_c") == [202] * 3
    response = client.post(AGGREGATE_URL, json={"round": 0})
    assert response.status_code == 200
    assert response.json() == {
        "status": "aggregated",
        "model_id": "hoaxprotekt-logreg-v1",
        "aggregated_round": 0,
        "current_round": 1,
        "clients": 3,
        "total_examples": 30,
    }

    # Every endpoint agrees on the new round.
    model = client.get("/model/current").json()
    assert model["metadata"]["round"] == 1
    assert model["weights"] == update["weights"]  # three identical clients
    assert model["threshold"] == bundle["threshold"]
    assert client.get("/model/version").json()["round"] == 1
    assert client.get("/federated/status").json() == {
        "model_id": "hoaxprotekt-logreg-v1",
        "current_round": 1,
        "pending_updates": 0,
        "aggregation_status": "not_started",
    }
    assert "Aggregated round 0: 3 clients, 30 examples" in caplog.text
    assert "sim_" not in caplog.text


def test_clients_can_continue_in_the_next_round(client, update):
    names = ("sim_a", "sim_b", "sim_c")
    submit(client, update, *names)
    client.post(AGGREGATE_URL, json={"round": 0})
    # Late and repeated updates are refused although the old ones were deleted.
    assert submit(client, update, "sim_a", "sim_late") == [409, 409]
    assert submit(client, update, *names, round_number=1) == [202] * 3
    response = client.post(AGGREGATE_URL, json={"round": 1})
    assert response.json()["current_round"] == 2


def test_new_model_is_kept_after_a_restart(client, settings, update, open_client):
    submit(client, update, "sim_a", "sim_b", "sim_c")
    client.post(AGGREGATE_URL, json={"round": 0})
    published = client.get("/model/current").json()
    # The round 0 file still exists, but must not replace the new model.
    assert settings.initial_model_path.is_file()
    with open_client(settings) as restarted:
        assert restarted.get("/model/current").json() == published


def test_duplicates_do_not_count_towards_the_minimum(client, update):
    assert submit(client, update, "sim_a", "sim_b", "sim_a") == [202, 202, 409]
    response = client.post(AGGREGATE_URL, json={"round": 0})
    assert response.status_code == 409
    assert response.json() == {
        "code": "NOT_ENOUGH_UPDATES",
        "message": "This round does not have enough updates yet. "
        "The queued updates were kept.",
        "pending_updates": 2,
        "required_updates": 3,
    }
    assert client.get("/federated/status").json()["pending_updates"] == 2


def test_repeated_and_future_aggregations_are_refused(client, update):
    submit(client, update, "sim_a", "sim_b", "sim_c")
    client.post(AGGREGATE_URL, json={"round": 0})
    for round_number, code in [(0, "STALE_ROUND"), (2, "FUTURE_ROUND")]:
        response = client.post(AGGREGATE_URL, json={"round": round_number})
        assert response.status_code == 409
        assert response.json()["code"] == code
        assert response.json()["submitted_round"] == round_number
        assert response.json()["current_round"] == 1


def test_aggregation_without_a_model_is_503(empty_client):
    response = empty_client.post(AGGREGATE_URL, json={"round": 0})
    assert response.status_code == 503
    assert response.json()["code"] == "MODEL_NOT_INITIALIZED"


@pytest.mark.parametrize(
    "body", [{}, {"round": -1}, {"round": "0"}, {"round": True}, {"round": 0, "x": 1}]
)
def test_invalid_aggregation_request_is_refused(client, body):
    response = client.post(AGGREGATE_URL, json=body)
    assert response.status_code == 422
    assert response.json()["code"] == "INVALID_REQUEST"


def test_plain_text_request_cannot_start_an_aggregation(client, update):
    # Browsers let any website send plain text to a local server.
    submit(client, update, "sim_a", "sim_b", "sim_c")
    response = client.post(
        AGGREGATE_URL, content='{"round": 0}', headers={"content-type": "text/plain"}
    )
    assert response.status_code == 422
    assert client.get("/model/version").json()["round"] == 0


def test_failed_aggregation_is_a_500_and_keeps_everything(
    client, settings, update, monkeypatch, caplog, open_client
):
    submit(client, update, "sim_a", "sim_b", "sim_c")
    before = snapshot(settings)

    def fail(_):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(storage, "federated_average", fail)
    with open_client(settings, raise_server_exceptions=False) as failing:
        response = failing.post(AGGREGATE_URL, json={"round": 0})
    assert response.status_code == 500
    assert response.json() == {
        "code": "INTERNAL_ERROR",
        "message": "An unexpected error occurred.",
    }
    assert "Aggregation of round 0 failed" in caplog.text
    assert snapshot(settings) == before


def test_simultaneous_aggregations_publish_only_one_model(client, settings, update):
    submit(client, update, "sim_a", "sim_b", "sim_c")
    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(
            pool.map(
                lambda _: client.post(AGGREGATE_URL, json={"round": 0}), range(8)
            )
        )
    assert sorted(r.status_code for r in responses) == [200] + [409] * 7
    assert client.get("/model/version").json()["round"] == 1
    assert run_sql(settings, "SELECT COUNT(*) FROM aggregations") == [(1,)]


def test_updates_during_an_aggregation_are_counted_or_refused(client, update):
    submit(client, update, "sim_a", "sim_b", "sim_c")

    def send(index):
        if index == 10:
            return client.post(AGGREGATE_URL, json={"round": 0})
        return client.post(UPDATE_URL, json={**update, "client_id": f"sim_{index}"})

    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(send, range(30)))
    aggregation = responses.pop(10)
    codes = [response.status_code for response in responses]
    assert aggregation.status_code == 200
    assert set(codes) <= {202, 409}
    # Every accepted update was averaged: none was lost or left behind.
    assert aggregation.json()["clients"] == 3 + codes.count(202)
    assert client.get("/federated/status").json()["pending_updates"] == 0


# --- The real trained model --------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("HOAXPROTEKT_TEST_MODEL_PATH"),
    reason="HOAXPROTEKT_TEST_MODEL_PATH is not set; the trained model is not in Git",
)
def test_real_model_is_averaged_with_simulated_clients(settings, update, open_client):
    path = Path(os.environ["HOAXPROTEKT_TEST_MODEL_PATH"])
    source = json.loads(path.read_bytes())
    settings = replace(
        settings,
        initial_model_path=path,
        initial_model_sha256=Settings.initial_model_sha256,
        max_num_examples=Settings.max_num_examples,
        max_abs_weight=Settings.max_abs_weight,
    )
    start = np.array([*source["weights"]["kernel"], source["weights"]["bias"]])

    # Simulated training: small random changes to the real round 0 weights.
    random = np.random.default_rng(42)
    counts = [10, 25, 50]
    clients = [
        (start + random.normal(0, 0.01, 2049)).astype(np.float32) for _ in counts
    ]
    with open_client(settings) as client:
        for index, (count, weights) in enumerate(zip(counts, clients)):
            simulated = {
                **update,
                "client_id": f"simulated_{index}",
                "num_examples": count,
                "weights": {
                    "kernel": weights[:2048].tolist(),
                    "bias": float(weights[2048]),
                },
            }
            assert client.post(UPDATE_URL, json=simulated).status_code == 202
        response = client.post(AGGREGATE_URL, json={"round": 0})
        assert response.status_code == 200
        model = client.get("/model/current").json()

    expected = np.average(
        np.array(clients, dtype=np.float64), axis=0, weights=counts
    ).astype(np.float32)
    result = np.array([*model["weights"]["kernel"], model["weights"]["bias"]])
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-6)
    assert model["threshold"] == 0.22
    assert model["metadata"]["round"] == 1
    assert model["metadata"]["created_by"] == "fedavg"
    for field in source.keys() - {"weights", "metadata"}:
        assert model[field] == source[field], field

    ((saved,),) = run_sql(settings, "SELECT previous_bundle_json FROM aggregations")
    assert json.loads(saved) == source  # round 0 is kept exactly
