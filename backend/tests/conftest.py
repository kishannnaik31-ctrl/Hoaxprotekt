"""Shared fixtures. Every test gets its own temporary database."""

import hashlib
import json
from uuid import uuid4

import psycopg
import pytest
from database import POSTGRES_URL, run_sql
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

# Only used by the tests. Real tokens are never written in the project.
OPERATOR_TOKEN = "test-operator-token"
CLIENT_TOKENS = {"client_A": "test-client-token"} | {
    name: f"test-token-{name}"
    for name in (
        *("a", "b", "c", "d", "e", "client_B", "client_C"),
        *("sim_a", "sim_b", "sim_c", "sim_late"),
        *(f"sim_{index}" for index in range(30)),
        *(f"simulated_{index}" for index in range(3)),
    )
}


def _add_token(request):
    """Send the token that each request needs, unless the test sets its own."""
    if request.url.path == "/federated/aggregate":
        token = OPERATOR_TOKEN
    else:
        try:
            token = CLIENT_TOKENS[json.loads(request.content)["client_id"]]
        except (KeyError, TypeError, ValueError):  # a test with an invalid body
            token = CLIENT_TOKENS["client_A"]
    request.headers.setdefault("Authorization", f"Bearer {token}")
    return request


@pytest.fixture
def open_client():
    """Return a function that builds a server and a client with test tokens."""

    def _open_client(settings, **options):
        test_client = TestClient(create_app(settings), **options)
        test_client.auth = _add_token
        return test_client

    return _open_client


@pytest.fixture
def database_url():
    """None for SQLite, or a PostgreSQL URL with an empty schema for this test."""
    if not POSTGRES_URL:
        yield None
        return
    schema = f"test_{uuid4().hex}"
    with psycopg.connect(POSTGRES_URL, autocommit=True) as connection:
        connection.execute(f"CREATE SCHEMA {schema}")
        separator = "&" if "?" in POSTGRES_URL else "?"
        yield (
            f"{POSTGRES_URL}{separator}options=-csearch_path%3D{schema}"
            f"&application_name={schema}"
        )
        connection.execute("SET lock_timeout = '10s'")
        connection.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.fixture
def settings(tmp_path, database_url):
    return Settings(
        database_url=database_url,
        database_path=tmp_path / "data" / "test.db",
        initial_model_path=tmp_path / "initial_model.json",
        initial_model_sha256=None,  # the test models are made up
        max_num_examples=100,
        max_abs_weight=10.0,
        client_tokens={
            name: hashlib.sha256(token.encode()).hexdigest()
            for name, token in CLIENT_TOKENS.items()
        },
        operator_token_hashes=frozenset(
            [hashlib.sha256(OPERATOR_TOKEN.encode()).hexdigest()]
        ),
        write_rate_limit=1000,  # test_security.py tests the real limits
    )


@pytest.fixture
def empty_client(settings, open_client):
    """A server that has not been given a global model."""
    with open_client(settings) as test_client:
        yield test_client


@pytest.fixture
def client(settings, bundle, open_client):
    """A server with a global model made of test values."""
    settings.initial_model_path.write_text(json.dumps(bundle), encoding="utf-8")
    with open_client(settings) as test_client:
        yield test_client


@pytest.fixture
def update():
    """A valid update. The weights are test values, not trained ones."""
    return {
        "format_version": 1,
        "round": 0,
        "client_id": "client_A",
        "model_id": "hoaxprotekt-logreg-v1",
        "num_examples": 10,
        "feature_spec_version": "hoaxprotekt-hash-v1",
        "weights": {"kernel": [0.25] * 2048, "bias": -0.5},
    }


@pytest.fixture
def bundle():
    """A bundle in the AI team's canonical layout. The weights are test values."""
    return {
        "format": "hoaxprotekt.linear-model",
        "format_version": 1,
        "model_type": "logistic_regression",
        "feature_spec_version": "hoaxprotekt-hash-v1",
        "feature_dim": 2048,
        "dtype": "float32",
        "threshold": 0.35,
        "weights": {"kernel": [0.125] * 2048, "bias": 0.75},
        "metadata": {"round": 0, "created_by": "training", "notes": "Test values"},
    }


@pytest.fixture
def set_round(settings):
    """Move the active round directly, as a later aggregation phase will."""

    def _set_round(value):
        run_sql(settings, "UPDATE model_state SET current_round = ?", (value,))

    return _set_round
