"""Tests for production mode, the first installation and the health check."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import psycopg
import pytest
from database import POSTGRES_URL, run_sql
from fastapi.testclient import TestClient
from psycopg.conninfo import make_conninfo

from app import health, postgres
from app.config import INITIAL_MODEL_SHA256, Settings
from app.main import create_app
from app.model_loader import StartupError
from app.schemas import ModelBundle
from app.storage import open_store

UPDATE_URL = "/federated/update"
AGGREGATE_URL = "/federated/aggregate"
URL = "postgresql://user:secret-password@127.0.0.1:1/db"

needs_postgres = pytest.mark.skipif(
    not POSTGRES_URL, reason="HOAXPROTEKT_TEST_DATABASE_URL is not set"
)


def in_hours(hours):
    return datetime.now(timezone.utc) + timedelta(hours=hours)


# --- Settings ----------------------------------------------------------------


@pytest.fixture
def environment(monkeypatch):
    """Set only the given HOAXPROTEKT_ variables and return the settings."""

    def _environment(**variables):
        for name in (
            *("ENVIRONMENT", "DATABASE_URL", "FIRST_INSTALL_UNTIL"),
            *("CLIENT_TOKENS", "CLIENT_TOKEN_HASHES", "OPERATOR_TOKEN_HASHES"),
        ):
            monkeypatch.delenv(f"HOAXPROTEKT_{name}", raising=False)
        for name, value in variables.items():
            monkeypatch.setenv(f"HOAXPROTEKT_{name}", value)
        return Settings.from_env()

    monkeypatch.delenv("RENDER", raising=False)
    return _environment


def test_development_is_the_default_and_uses_sqlite(environment):
    settings = environment()
    assert not settings.production
    assert settings.database_url is None


@pytest.mark.parametrize("url", [None, "", "  "])
def test_production_without_a_database_url_is_refused(environment, url):
    variables = {} if url is None else {"DATABASE_URL": url}
    with pytest.raises(ValueError, match="needs HOAXPROTEKT_DATABASE_URL"):
        environment(ENVIRONMENT="production", **variables)


def test_render_is_production_even_if_nobody_sets_it(environment, monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    with pytest.raises(ValueError, match="needs HOAXPROTEKT_DATABASE_URL"):
        environment()
    assert environment(DATABASE_URL=URL).production


def test_misspelled_environment_is_refused(environment):
    with pytest.raises(ValueError, match="must be 'development' or 'production'"):
        environment(ENVIRONMENT="prod")


def test_production_always_checks_the_model_file():
    with pytest.raises(ValueError, match="needs the SHA-256"):
        Settings(production=True, database_url=URL, initial_model_sha256=None)


def test_agreed_checksum_is_the_default(environment):
    assert environment().initial_model_sha256 == INITIAL_MODEL_SHA256
    changed = environment(INITIAL_MODEL_SHA256="AB" * 32)
    assert changed.initial_model_sha256 == "ab" * 32


@pytest.mark.parametrize("value", ["true", "2027-01-31T18:00"])
def test_install_permission_must_be_a_time_with_a_zone(environment, value):
    with pytest.raises(ValueError, match="(?i)first_install_until"):
        environment(FIRST_INSTALL_UNTIL=value)


# --- Starting with a wrong database ------------------------------------------


@pytest.mark.parametrize("url", ["mysql://user:secret-password@h/db", "secret-password"])
def test_production_does_not_start_with_an_invalid_url(settings, url):
    app = create_app(
        replace(
            settings,
            production=True,
            database_url=url,
            initial_model_sha256=INITIAL_MODEL_SHA256,
        )
    )
    with pytest.raises(ValueError, match="URL is not valid") as error, TestClient(app):
        pass
    assert "secret-password" not in str(error.value)
    assert not settings.database_path.exists()


def test_production_does_not_start_without_its_database(
    settings, monkeypatch, caplog
):
    caplog.set_level("INFO")
    monkeypatch.setattr(postgres, "TIMEOUT_SECONDS", 1)
    app = create_app(
        replace(
            settings,
            production=True,
            database_url=URL,  # nothing listens on that port
            initial_model_sha256=INITIAL_MODEL_SHA256,
        )
    )
    with pytest.raises(ConnectionError, match="cannot be reached"), TestClient(app):
        pass
    assert not settings.database_path.exists()  # no fallback to SQLite
    assert "Environment: production. Storage: PostgreSQL." in caplog.text
    assert "secret-password" not in caplog.text


# --- First installation ------------------------------------------------------


@pytest.fixture
def production(settings, bundle):
    """Production settings with a made-up model file and its real checksum."""
    content = json.dumps(bundle).encode()
    settings.initial_model_path.write_bytes(content)
    return replace(
        settings,
        production=True,
        initial_model_sha256=hashlib.sha256(content).hexdigest(),
    )


@pytest.fixture
def allowed(production):
    return replace(production, first_install_until=in_hours(1))


def assert_does_not_start(settings, message):
    with pytest.raises(StartupError, match=message), TestClient(create_app(settings)):
        pass


def tables(settings):
    sql = "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
    return run_sql(settings, sql)


def all_rows(settings):
    names = ("model_state", "model_updates", "aggregations")
    return [run_sql(settings, f"SELECT * FROM {name} ORDER BY 1") for name in names]


@needs_postgres
@pytest.mark.parametrize(
    ("hours", "reason"),
    [(None, "not set"), (-1, "in the past"), (25, "more than 24 hours")],
)
def test_empty_database_is_never_set_up_silently(production, hours, reason):
    until = None if hours is None else in_hours(hours)
    settings = replace(production, first_install_until=until)
    assert_does_not_start(settings, f"no global model.*{reason}")
    assert tables(settings) == []


@needs_postgres
def test_first_installation_then_restarts(
    allowed, production, bundle, open_client, caplog
):
    with open_client(allowed) as client:
        assert client.get("/model/current").json() == bundle
    assert "First installation" in caplog.text
    before = all_rows(allowed)

    # Afterwards neither the permission nor the model file is needed or read.
    production.initial_model_path.write_text("something else", encoding="utf-8")
    for settings in (production, allowed):
        with open_client(settings) as client:
            assert client.get("/model/current").json() == bundle
    production.initial_model_path.unlink()
    with open_client(production) as client:
        assert client.get("/model/current").json() == bundle
    assert all_rows(production) == before


@needs_postgres
def test_later_rounds_survive_restarts(allowed, update, open_client):
    with open_client(allowed) as client:
        for name in ("a", "b", "c"):
            client.post(UPDATE_URL, json={**update, "client_id": name})
        assert client.post(AGGREGATE_URL, json={"round": 0}).status_code == 200
        published = client.get("/model/current").json()
        waiting = {**update, "client_id": "d", "round": 1}
        assert client.post(UPDATE_URL, json=waiting).status_code == 202
    # The permission is still valid and the round 0 file is still there.
    with open_client(allowed) as client:
        assert client.get("/model/current").json() == published
        assert published["metadata"]["round"] == 1
        assert published["threshold"] == 0.35
        assert client.get("/federated/status").json()["pending_updates"] == 1


@needs_postgres
def test_wrong_model_file_is_not_installed(allowed, bundle):
    changed = {**bundle, "threshold": 0.36}  # valid, but not the agreed file
    allowed.initial_model_path.write_text(json.dumps(changed), encoding="utf-8")
    assert_does_not_start(allowed, "not the expected file")
    assert tables(allowed) == []


@needs_postgres
def test_missing_model_file_stops_the_installation(allowed):
    allowed.initial_model_path.unlink()
    assert_does_not_start(allowed, "cannot be read")
    assert tables(allowed) == []


@needs_postgres
def test_expected_but_invalid_model_is_not_installed(allowed):
    content = b'{"threshold": 0.22}'
    allowed.initial_model_path.write_bytes(content)
    settings = replace(
        allowed, initial_model_sha256=hashlib.sha256(content).hexdigest()
    )
    assert_does_not_start(settings, "is invalid")
    assert tables(settings) == []


@needs_postgres
def test_interrupted_installation_can_be_repeated(allowed, bundle, open_client):
    store = open_store(allowed)
    store.initialize()  # the tables exist, but the model was not saved
    store.close()
    with open_client(allowed) as client:
        assert client.get("/model/current").json() == bundle


@needs_postgres
def test_servers_can_install_together(allowed, bundle, open_client):
    def start(_):
        with open_client(allowed) as client:
            return client.get("/model/current").json()

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(start, range(4))) == [bundle] * 4


DAMAGE = {
    "model lost": "UPDATE model_state SET bundle_json = NULL",
    "state lost": "DELETE FROM model_state",
    "state table lost": "DROP TABLE model_state",
}


@needs_postgres
@pytest.mark.parametrize("damage", DAMAGE)
def test_damaged_database_is_never_reset(allowed, update, open_client, damage):
    """Not even with the permission to install."""
    with open_client(allowed) as client:
        for name in ("a", "b", "c"):
            client.post(UPDATE_URL, json={**update, "client_id": name})
        client.post(AGGREGATE_URL, json={"round": 0})
    run_sql(allowed, DAMAGE[damage])
    before = tables(allowed), run_sql(allowed, "SELECT * FROM aggregations")
    assert_does_not_start(allowed, "Restore a backup")
    assert (tables(allowed), run_sql(allowed, "SELECT * FROM aggregations")) == before


def test_first_model_is_refused_if_there_is_older_data(client, settings, update, bundle):
    """The last protection, inside the database statement itself."""
    assert client.post(UPDATE_URL, json=update).status_code == 202
    run_sql(settings, "UPDATE model_state SET bundle_json = NULL")
    with pytest.raises(ValueError, match="already has a model or other data"):
        client.app.state.store.set_initial_bundle(ModelBundle.model_validate(bundle))


def test_development_also_refuses_a_wrong_model_file(
    settings, bundle, open_client, caplog
):
    settings.initial_model_path.write_text(json.dumps(bundle), encoding="utf-8")
    strict = replace(settings, initial_model_sha256=INITIAL_MODEL_SHA256)
    with open_client(strict) as client:
        assert client.get("/model/current").status_code == 503
    assert "not the expected file" in caplog.text


# --- Health check ------------------------------------------------------------


@pytest.fixture
def fresh_health(monkeypatch):
    """Check the database for every request, without reusing results."""
    monkeypatch.setattr(health, "REUSE_SECONDS", 0)


def assert_unhealthy(response):
    assert response.status_code == 503
    assert response.json() == {
        "code": "DATABASE_UNAVAILABLE",
        "message": "The database cannot be reached right now.",
    }


def test_health_fails_if_the_state_cannot_be_read(
    client, settings, fresh_health, caplog
):
    assert client.get("/health").status_code == 200
    run_sql(settings, "ALTER TABLE model_state RENAME TO hidden")
    assert_unhealthy(client.get("/health"))
    assert "model_state" not in caplog.text  # only the type of error is logged
    run_sql(settings, "ALTER TABLE hidden RENAME TO model_state")
    assert client.get("/health").status_code == 200


def test_many_health_requests_share_one_check(client, monkeypatch):
    calls = []
    monkeypatch.setattr(client.app.state.store, "check", lambda: calls.append(1))
    with ThreadPoolExecutor(max_workers=8) as pool:
        codes = list(pool.map(lambda _: client.get("/health").status_code, range(40)))
    assert codes == [200] * 40
    assert len(calls) == 1


@needs_postgres
def test_health_answers_in_time_if_the_database_hangs(
    client, settings, fresh_health, monkeypatch
):
    monkeypatch.setattr(health, "TIMEOUT_SECONDS", 0.3)
    with psycopg.connect(settings.database_url) as blocker:
        blocker.execute("LOCK TABLE model_state IN ACCESS EXCLUSIVE MODE")
        assert_unhealthy(client.get("/health"))
    assert client.get("/health").status_code == 200


@needs_postgres
def test_health_reports_a_lost_database_and_its_return(
    settings, update, bundle, open_client, fresh_health
):
    """Uses a database of its own, whose connections PostgreSQL really cuts."""
    name = f"test_{uuid4().hex}"
    settings.initial_model_path.write_text(json.dumps(bundle), encoding="utf-8")
    own = replace(settings, database_url=make_conninfo(POSTGRES_URL, dbname=name))
    with psycopg.connect(POSTGRES_URL, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
        try:
            with open_client(own) as client:
                assert client.post(UPDATE_URL, json=update).status_code == 202
                assert client.get("/health").status_code == 200

                admin.execute(f"ALTER DATABASE {name} ALLOW_CONNECTIONS false")
                admin.execute(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = %s",
                    (name,),
                )
                assert_unhealthy(client.get("/health"))

                admin.execute(f"ALTER DATABASE {name} ALLOW_CONNECTIONS true")
                codes = {client.get("/health").status_code for _ in range(3)}
                assert 200 in codes
                assert client.get("/federated/status").json()["pending_updates"] == 1
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")
