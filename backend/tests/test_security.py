"""Tests for tokens, rate limits and the request size limit."""

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from dataclasses import replace

import anyio
import pytest
from database import run_sql
from fastapi.testclient import TestClient

from app import security
from app.config import BACKEND_DIR, Settings
from app.main import create_app

UPDATE_URL = "/federated/update"
AGGREGATE_URL = "/federated/aggregate"
CLIENT = {"Authorization": "Bearer test-client-token"}
OPERATOR = {"Authorization": "Bearer test-operator-token"}


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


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
        token = bearer(f"test-token-{name}")
        assert client.post(UPDATE_URL, json=body, headers=token).status_code == 202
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
    client = start(client_tokens={}, operator_token_hashes=frozenset())
    assert client.post(UPDATE_URL, json=update, headers=CLIENT).status_code == 401
    response = client.post(AGGREGATE_URL, json={"round": 0}, headers=OPERATOR)
    assert response.status_code == 401
    assert "every update will be refused" in caplog.text
    assert "aggregation will be refused" in caplog.text


def test_several_tokens_work_and_can_be_cancelled_alone(start, update):
    both = {"a": sha256("token-one"), "b": sha256("token-two")}
    one = {"Authorization": "bearer token-one"}  # the scheme ignores case
    two = {"Authorization": "Bearer token-two"}
    client = start(client_tokens=both)
    codes = [
        client.post(UPDATE_URL, json={**update, "client_id": name}, headers=token)
        for name, token in [("a", one), ("b", two)]
    ]
    assert [response.status_code for response in codes] == [202, 202]

    client = start(client_tokens={"c": sha256("token-two")})
    update["client_id"] = "c"
    assert client.post(UPDATE_URL, json=update, headers=one).status_code == 401
    assert client.post(UPDATE_URL, json=update, headers=two).status_code == 202


@pytest.mark.parametrize(
    "path", ["/", "/health", "/model/version", "/model/current", "/federated/status"]
)
def test_read_endpoints_need_no_token(start, path):
    assert start().get(path).status_code == 200


# --- Client IDs --------------------------------------------------------------

THREE_CLIENTS = {f"client-{n}": sha256(f"token-{n}") for n in (1, 2, 3)}


@pytest.fixture
def send(start, update):
    """Submit an update to a server with three clients, as (token, client_id)."""
    client = start(client_tokens=THREE_CLIENTS)

    def _send(token, client_id):
        body = {**update, "client_id": client_id}
        return client.post(UPDATE_URL, json=body, headers=bearer(token))

    _send.client = client
    return _send


@pytest.mark.parametrize("client_number", [1, 2, 3])
@pytest.mark.parametrize("token_number", [1, 2, 3])
def test_token_works_only_for_its_own_client_id(send, token_number, client_number):
    response = send(f"token-{token_number}", f"client-{client_number}")
    if token_number == client_number:
        assert response.status_code == 202
        assert pending_updates(send.client) == 1
    else:
        assert response.status_code == 403
        assert response.json() == {
            "code": "CLIENT_ID_MISMATCH",
            "message": "This token is not valid for this client_id.",
        }
        assert pending_updates(send.client) == 0


@pytest.mark.parametrize("client_id", ["client-4", "CLIENT-1", "client-", "client-11"])
def test_client_id_must_match_exactly(send, client_id):
    assert send("token-1", client_id).status_code == 403
    assert pending_updates(send.client) == 0


def test_refused_update_is_not_stored_and_blocks_nobody(send, settings):
    assert send("token-1", "client-2").status_code == 403
    assert run_sql(settings, "SELECT client_id FROM model_updates") == []
    assert send("token-2", "client-2").status_code == 202
    assert send("token-1", "client-1").status_code == 202
    rows = run_sql(settings, "SELECT client_id FROM model_updates ORDER BY client_id")
    assert rows == [("client-1",), ("client-2",)]


def test_one_token_cannot_reach_the_minimum_alone(send):
    codes = [send("token-1", name).status_code for name in THREE_CLIENTS]
    assert codes == [202, 403, 403]
    response = send.client.post(AGGREGATE_URL, json={"round": 0}, headers=OPERATOR)
    assert response.status_code == 409
    assert response.json()["code"] == "NOT_ENOUGH_UPDATES"

    assert send("token-2", "client-2").status_code == 202
    assert send("token-3", "client-3").status_code == 202
    response = send.client.post(AGGREGATE_URL, json={"round": 0}, headers=OPERATOR)
    assert response.status_code == 200
    assert response.json()["clients"] == 3


@pytest.mark.parametrize("client_id", ["client-1", "client-4"])
@pytest.mark.parametrize("token", ["", "unknown", "test-operator-token"])
def test_other_tokens_stay_unauthorized_for_every_client_id(send, token, client_id):
    """A 401 also does not show whether a client ID exists."""
    response = send(token, client_id)
    assert response.status_code == 401
    assert response.json()["code"] == "UNAUTHORIZED"
    assert pending_updates(send.client) == 0


def test_client_id_is_checked_before_the_round_and_model(send, update):
    update.update(client_id="client-2", round=7, model_id="other")
    response = send.client.post(UPDATE_URL, json=update, headers=bearer("token-1"))
    assert response.status_code == 403


def test_replaced_token_keeps_the_client_id(start, update):
    """Also within a round: a new token does not allow a second update."""
    update["client_id"] = "client-1"
    client = start(client_tokens=THREE_CLIENTS)
    response = client.post(UPDATE_URL, json=update, headers=bearer("token-1"))
    assert response.status_code == 202
    client = start(client_tokens={**THREE_CLIENTS, "client-1": sha256("new-token")})
    codes = [
        client.post(UPDATE_URL, json=update, headers=bearer(token)).status_code
        for token in ("token-1", "new-token")
    ]
    assert codes == [401, 409]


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
    tokens = {"a": sha256("token-one"), "b": sha256("token-two")}
    client = start(client_tokens=tokens, write_rate_limit=3)

    def send(name, token):
        body = {**update, "client_id": name}
        return client.post(UPDATE_URL, json=body, headers=bearer(token))

    # Accepted, duplicate and wrong client ID: all of them count.
    codes = [send(name, "token-one").status_code for name in ("a", "a", "b")]
    assert codes == [202, 409, 403]
    clock.now += 20
    response = send("a", "token-one")
    assert response.status_code == 429
    assert response.json()["code"] == "RATE_LIMITED"
    assert response.headers["retry-after"] == "40"
    assert pending_updates(client) == 1
    assert send("b", "token-two").status_code == 202  # has its own limit

    clock.now += 40
    assert send("a", "token-one").status_code == 409  # allowed again, but a duplicate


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
    client = start(client_tokens={"c" * 64: sha256("test-client-token")})
    update["weights"] = {"kernel": [-1.2345678901234567e-100] * 2048, "bias": 0.1}
    response = client.post(UPDATE_URL, json=update, headers=CLIENT)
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
    client.post(UPDATE_URL, json=update, headers=bearer("sesame"))
    other = {**update, "client_id": "client_B"}
    response = client.post(UPDATE_URL, json=other, headers=CLIENT)
    assert response.status_code == 403
    client.post(AGGREGATE_URL, json={"round": 0}, headers=OPERATOR)
    monkeypatch.setattr(client.app.state.store, "queue_update", lambda _: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        client.post(UPDATE_URL, json=update, headers=CLIENT)

    text = caplog.text + response.text + repr(client.app.state.settings)
    assert "client_B" not in text
    for token in ("test-client-token", "test-operator-token", "sesame"):
        assert token not in text
        assert sha256(token) not in text
    assert "authorization" not in text.lower()


def test_token_settings_come_from_the_environment(monkeypatch):
    first, second, operator = sha256("1"), sha256("2"), sha256("3")
    tokens = f" client-1={first}, client-2 = {second.upper()} \n"
    monkeypatch.setenv("HOAXPROTEKT_CLIENT_TOKENS", tokens)
    monkeypatch.setenv("HOAXPROTEKT_OPERATOR_TOKEN_HASHES", operator)
    monkeypatch.setenv("HOAXPROTEKT_MAX_BODY_BYTES", "70000")
    monkeypatch.setenv("HOAXPROTEKT_WRITE_RATE_LIMIT", "5")
    monkeypatch.setenv("HOAXPROTEKT_READ_RATE_LIMIT", "6")
    settings = Settings.from_env()
    assert settings.client_tokens == {"client-1": first, "client-2": second}
    assert settings.operator_token_hashes == {operator}
    assert settings.max_body_bytes == 70000
    assert settings.write_rate_limit == 5
    assert settings.read_rate_limit == 6


HASH = sha256("secret")
OTHER = sha256("other secret")
BAD_CLIENT_TOKENS = {
    "only a hash": (HASH, "client_id=hash pairs"),
    "old list of hashes": (f"{HASH},{OTHER}", "client_id=hash pairs"),
    "empty pair": (f"client-1={HASH},", "client_id=hash pairs"),
    "only a comma": (",", "client_id=hash pairs"),
    "semicolon": (f"client-1={HASH};client-2={OTHER}", "not a SHA-256"),
    "colon": (f"client-1:{HASH}", "client_id=hash pairs"),
    "no hash": ("client-1=", "not a SHA-256"),
    "token instead of hash": ("client-1=my-real-token", "not a SHA-256"),
    "short hash": (f"client-1={HASH[:-1]}", "not a SHA-256"),
    "quotes": (f'"client-1={HASH}"', "not a SHA-256"),
    "no client ID": (f"={HASH}", "invalid client_id"),
    "space in client ID": (f"client 1={HASH}", "invalid client_id"),
    "email as client ID": (f"a@example.com={HASH}", "invalid client_id"),
    "long client ID": (f"{'c' * 65}={HASH}", "invalid client_id"),
    "same client ID": (f"client-1={HASH},client-1={OTHER}", "same client_id twice"),
    "same pair twice": (f"client-1={HASH},client-1={HASH}", "same client_id twice"),
    "same hash": (f"client-1={HASH},client-2={HASH}", "must not share"),
    "same hash in capitals": (
        f"client-1={HASH},client-2={HASH.upper()}",
        "must not share",
    ),
    "operator's hash": (f"client-1={sha256('operator')}", "must not also be"),
}


@pytest.mark.parametrize("environment", ["development", "production"])
@pytest.mark.parametrize("case", BAD_CLIENT_TOKENS)
def test_wrong_client_tokens_are_refused_without_repeating_them(
    monkeypatch, case, environment
):
    value, message = BAD_CLIENT_TOKENS[case]
    monkeypatch.setenv("HOAXPROTEKT_ENVIRONMENT", environment)
    monkeypatch.setenv("HOAXPROTEKT_DATABASE_URL", "postgresql://127.0.0.1:1/db")
    monkeypatch.setenv("HOAXPROTEKT_OPERATOR_TOKEN_HASHES", sha256("operator"))
    monkeypatch.setenv("HOAXPROTEKT_CLIENT_TOKENS", value)
    with pytest.raises(ValueError, match=message) as error:
        Settings.from_env()
    shown = str(error.value).lower()
    for secret in (HASH, OTHER, sha256("operator"), "my-real-token", "example.com"):
        assert secret not in shown


@pytest.mark.parametrize("new_value", [None, "", "  "])
def test_production_refuses_only_the_old_variable(monkeypatch, new_value):
    monkeypatch.setenv("HOAXPROTEKT_ENVIRONMENT", "production")
    monkeypatch.setenv("HOAXPROTEKT_DATABASE_URL", "postgresql://127.0.0.1:1/db")
    monkeypatch.setenv("HOAXPROTEKT_CLIENT_TOKEN_HASHES", HASH)
    if new_value is None:
        monkeypatch.delenv("HOAXPROTEKT_CLIENT_TOKENS", raising=False)
    else:
        monkeypatch.setenv("HOAXPROTEKT_CLIENT_TOKENS", new_value)
    with pytest.raises(ValueError, match="Set HOAXPROTEKT_CLIENT_TOKENS") as error:
        Settings.from_env()
    assert HASH not in str(error.value)

    # During the change both are set, and only the new one counts.
    monkeypatch.setenv("HOAXPROTEKT_CLIENT_TOKENS", f"client-1={OTHER}")
    assert Settings.from_env().client_tokens == {"client-1": OTHER}


def test_development_ignores_the_old_variable(monkeypatch):
    """The server starts, but tokens without a client ID are never accepted."""
    monkeypatch.setenv("HOAXPROTEKT_ENVIRONMENT", "development")
    monkeypatch.delenv("HOAXPROTEKT_CLIENT_TOKENS", raising=False)
    monkeypatch.setenv("HOAXPROTEKT_CLIENT_TOKEN_HASHES", HASH)
    assert Settings.from_env().client_tokens == {}


@pytest.mark.parametrize(
    "variables",
    [
        {"HOAXPROTEKT_CLIENT_TOKENS": f"client-1={HASH},client-1={OTHER}"},
        {"HOAXPROTEKT_CLIENT_TOKEN_HASHES": f"{HASH},{OTHER}"},
    ],
)
def test_real_production_server_stops_without_showing_secrets(variables):
    """Starts the program as Render does, so the whole traceback is checked."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("HOAXPROTEKT_")
    }
    environment |= {
        "HOAXPROTEKT_ENVIRONMENT": "production",
        "HOAXPROTEKT_DATABASE_URL": "postgresql://user:db-password@127.0.0.1:1/db",
        **variables,
    }
    result = subprocess.run(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", "0"],
        cwd=BACKEND_DIR,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "HOAXPROTEKT_CLIENT_TOKENS" in output
    for secret in (HASH, OTHER, "db-password"):
        assert secret not in output


def test_one_token_cannot_have_both_roles():
    with pytest.raises(ValueError, match="must not also be"):
        Settings(client_tokens={"a": HASH}, operator_token_hashes=frozenset([HASH]))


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
