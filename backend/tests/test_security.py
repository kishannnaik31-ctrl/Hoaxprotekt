"""Tests for tokens, rate limits and the request size limit."""

import hashlib
import json
import logging
import re
from dataclasses import replace

import anyio
import pytest
from fastapi.testclient import TestClient

from app import security
from app.config import Settings
from app.main import create_app

UPDATE_URL = "/federated/update"
AGGREGATE_URL = "/federated/aggregate"
CLIENT = {"Authorization": "Bearer test-client-token"}
OPERATOR = {"Authorization": "Bearer test-operator-token"}


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def start(settings, bundle):
    """Start a server with changed settings. Its client sends no token itself."""
    settings.initial_model_path.write_text(json.dumps(bundle), encoding="utf-8")
    clients = []

    def _start(**changes):
        client = TestClient(create_app(replace(settings, **changes)))
        clients.append(client)
        return client.__enter__()

    yield _start
    for client in clients:
        client.__exit__(None, None, None)


def pending_updates(client):
    return client.get("/federated/status").json()["pending_updates"]


# --- Tokens ------------------------------------------------------------------


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "Bearer",
        "Bearer ",
        "Bearer wrong",
        "Bearer TEST-CLIENT-TOKEN",
        "Bearer test-client-token x",
        "Basic test-client-token",
        "test-client-token",
        "Bearer test-operator-token",  # must not work for updates
        "Bearer " + sha256("test-client-token"),  # a leaked hash is not a token
        "Bearer t\u00f6ken".encode("latin-1"),
    ],
)
def test_update_without_a_valid_client_token_is_refused(start, update, header):
    client = start()
    headers = {} if header is None else {"Authorization": header}
    response = client.post(UPDATE_URL, json=update, headers=headers)
    assert response.status_code == 401
    assert response.json() == {
        "code": "UNAUTHORIZED",
        "message": "A valid bearer token is required.",
    }
    assert response.headers["www-authenticate"] == "Bearer"
    assert pending_updates(client) == 0


@pytest.mark.parametrize("headers", [{}, CLIENT, {"Authorization": "Bearer wrong"}])
def test_aggregation_without_the_operator_token_is_refused(start, update, headers):
    client = start()
    for name in ("a", "b", "c"):
        body = {**update, "client_id": name}
        assert client.post(UPDATE_URL, json=body, headers=CLIENT).status_code == 202
    response = client.post(AGGREGATE_URL, json={"round": 0}, headers=headers)
    assert response.status_code == 401
    assert client.get("/model/version").json()["round"] == 0

    response = client.post(AGGREGATE_URL, json={"round": 0}, headers=OPERATOR)
    assert response.status_code == 200


def test_token_is_checked_before_the_body(start):
    client = start()
    for body in (b"{broken", b"x" * 200_000):
        assert client.post(UPDATE_URL, content=body).status_code == 401


def test_server_without_tokens_refuses_everything(start, update, caplog):
    client = start(client_token_hashes=frozenset(), operator_token_hashes=frozenset())
    assert client.post(UPDATE_URL, json=update, headers=CLIENT).status_code == 401
    response = client.post(AGGREGATE_URL, json={"round": 0}, headers=OPERATOR)
    assert response.status_code == 401
    assert "every update will be refused" in caplog.text
    assert "aggregation will be refused" in caplog.text


def test_several_tokens_work_and_can_be_cancelled_alone(start, update):
    both = frozenset([sha256("token-one"), sha256("token-two")])
    one = {"Authorization": "bearer token-one"}  # the scheme ignores case
    two = {"Authorization": "Bearer token-two"}
    client = start(client_token_hashes=both)
    codes = [
        client.post(UPDATE_URL, json={**update, "client_id": name}, headers=token)
        for name, token in [("a", one), ("b", two)]
    ]
    assert [response.status_code for response in codes] == [202, 202]

    client = start(client_token_hashes=frozenset([sha256("token-two")]))
    update["client_id"] = "c"
    assert client.post(UPDATE_URL, json=update, headers=one).status_code == 401
    assert client.post(UPDATE_URL, json=update, headers=two).status_code == 202


@pytest.mark.parametrize(
    "path", ["/", "/health", "/model/version", "/model/current", "/federated/status"]
)
def test_read_endpoints_need_no_token(start, path):
    assert start().get(path).status_code == 200


# --- Rate limits -------------------------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    """A clock that only moves when the test moves it."""

    class Clock:
        now = 1000.0

        def monotonic(self):
            return self.now

    fake = Clock()
    monkeypatch.setattr(security, "time", fake)
    return fake


def test_updates_are_limited_per_token(start, update, clock):
    tokens = frozenset([sha256("token-one"), sha256("token-two")])
    client = start(client_token_hashes=tokens, write_rate_limit=3)

    def send(name, token):
        return client.post(
            UPDATE_URL,
            json={**update, "client_id": name},
            headers={"Authorization": f"Bearer {token}"},
        )

    assert [send(n, "token-one").status_code for n in "abc"] == [202] * 3
    clock.now += 20
    response = send("d", "token-one")
    assert response.status_code == 429
    assert response.json()["code"] == "RATE_LIMITED"
    assert response.headers["retry-after"] == "40"
    assert pending_updates(client) == 3
    assert send("e", "token-two").status_code == 202  # has its own limit

    clock.now += 40
    assert send("d", "token-one").status_code == 202


def test_invalid_updates_count_towards_the_limit(start, clock):
    client = start(write_rate_limit=2)
    codes = [
        client.post(UPDATE_URL, json={}, headers=CLIENT).status_code for _ in range(3)
    ]
    assert codes == [422, 422, 429]


def test_wrong_tokens_are_limited_without_blocking_valid_ones(start, update, clock):
    client = start(write_rate_limit=2)
    codes = [client.post(UPDATE_URL, json=update).status_code for _ in range(4)]
    assert codes == [401, 401, 429, 429]
    assert client.post(UPDATE_URL, json=update, headers=CLIENT).status_code == 202


def test_reads_are_limited_but_health_is_not(start, clock):
    client = start(read_rate_limit=3)
    paths = ("/model/version", "/model/current", "/federated/status")
    assert [client.get(path).status_code for path in paths] == [200] * 3
    for path in paths:
        response = client.get(path)
        assert response.status_code == 429
        assert response.json()["code"] == "RATE_LIMITED"
    assert {client.get("/health").status_code for _ in range(20)} == {200}


# --- Request size ------------------------------------------------------------


def padded(update, size):
    """The update as JSON, filled with spaces to exactly this many bytes."""
    return json.dumps(update).encode().ljust(size)


JSON_CLIENT = {**CLIENT, "Content-Type": "application/json"}


def test_body_limit_is_exact(start, update):
    client = start()
    limit = 128 * 1024
    response = client.post(
        UPDATE_URL, content=padded(update, limit + 1), headers=JSON_CLIENT
    )
    assert response.status_code == 413
    assert response.json() == {
        "code": "REQUEST_TOO_LARGE",
        "message": "The request body must not exceed 131072 bytes.",
    }
    assert pending_updates(client) == 0
    response = client.post(
        UPDATE_URL, content=padded(update, limit), headers=JSON_CLIENT
    )
    assert response.status_code == 202


def test_largest_realistic_update_is_accepted(start, update):
    update["client_id"] = "c" * 64
    update["weights"] = {"kernel": [-1.2345678901234567e-100] * 2048, "bias": 0.1}
    response = start().post(UPDATE_URL, json=update, headers=CLIENT)
    assert response.status_code == 202


@pytest.mark.parametrize("declared", [None, "10"])
def test_reading_stops_at_the_limit(start, declared):
    """The limit holds even if Content-Length is missing or wrong."""
    app = start().app
    sent = []
    chunks_read = 0

    async def receive():
        nonlocal chunks_read
        chunks_read += 1
        return {"type": "http.request", "body": b"x" * 65536, "more_body": True}

    async def send(message):
        sent.append(message)

    headers = [(b"authorization", b"Bearer test-client-token")]
    if declared:
        headers.append((b"content-length", declared.encode()))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": UPDATE_URL,
        "raw_path": UPDATE_URL.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": headers,
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 8000),
    }
    anyio.run(app, scope, receive, send)
    assert sent[0]["status"] == 413
    assert chunks_read == 3  # an endless body, stopped just after 128 KB


# --- Secrets and settings ----------------------------------------------------


def test_tokens_and_hashes_never_reach_the_logs(start, update, caplog, monkeypatch):
    caplog.set_level(logging.DEBUG)
    client = start()
    client.post(UPDATE_URL, json=update, headers=CLIENT)
    client.post(UPDATE_URL, json=update, headers={"Authorization": "Bearer sesame"})
    client.post(AGGREGATE_URL, json={"round": 0}, headers=OPERATOR)
    monkeypatch.setattr(client.app.state.store, "queue_update", lambda _: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        client.post(UPDATE_URL, json=update, headers=CLIENT)

    text = caplog.text + repr(client.app.state.settings)
    for token in ("test-client-token", "test-operator-token", "sesame"):
        assert token not in text
        assert sha256(token) not in text
    assert "authorization" not in text.lower()


def test_token_settings_come_from_the_environment(monkeypatch):
    first, second, operator = sha256("1"), sha256("2"), sha256("3")
    hashes = f" {first},{second.upper()} ,"
    monkeypatch.setenv("HOAXPROTEKT_CLIENT_TOKEN_HASHES", hashes)
    monkeypatch.setenv("HOAXPROTEKT_OPERATOR_TOKEN_HASHES", operator)
    monkeypatch.setenv("HOAXPROTEKT_MAX_BODY_BYTES", "70000")
    monkeypatch.setenv("HOAXPROTEKT_WRITE_RATE_LIMIT", "5")
    monkeypatch.setenv("HOAXPROTEKT_READ_RATE_LIMIT", "6")
    settings = Settings.from_env()
    assert settings.client_token_hashes == {first, second}
    assert settings.operator_token_hashes == {operator}
    assert settings.max_body_bytes == 70000
    assert settings.write_rate_limit == 5
    assert settings.read_rate_limit == 6


def test_token_pasted_instead_of_a_hash_is_not_repeated():
    with pytest.raises(ValueError, match="not a SHA-256 value") as error:
        Settings(client_token_hashes=frozenset(["my-real-token"]))
    assert "my-real-token" not in str(error.value)


def test_one_token_cannot_have_both_roles():
    shared = frozenset([sha256("same")])
    with pytest.raises(ValueError, match="must not also be"):
        Settings(client_token_hashes=shared, operator_token_hashes=shared)


@pytest.mark.parametrize(
    "name", ["max_body_bytes", "write_rate_limit", "read_rate_limit"]
)
def test_limits_must_be_positive(name):
    with pytest.raises(ValueError, match=re.escape("at least 1")):
        Settings(**{name: 0})


def test_docs_show_which_endpoints_need_a_token(start):
    paths = start().get("/openapi.json").json()["paths"]
    protected = {
        path: operation["security"]
        for path, operations in paths.items()
        for operation in operations.values()
        if "security" in operation
    }
    assert protected == {
        UPDATE_URL: [{"Client token": []}],
        AGGREGATE_URL: [{"Operator token": []}],
    }
