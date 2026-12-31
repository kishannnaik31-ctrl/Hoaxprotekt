"""Tests for submitting updates and reading the federated status."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app

UPDATE_URL = "/federated/update"


def pending_updates(client):
    return client.get("/federated/status").json()["pending_updates"]


def assert_rejected(client, response, status_code, code):
    """The error is as expected and nothing was queued."""
    assert response.status_code == status_code, response.text
    assert response.json()["code"] == code
    assert response.json()["message"]
    assert pending_updates(client) == 0


# --- Accepted updates --------------------------------------------------------


def test_valid_update_is_accepted(client, update):
    response = client.post(UPDATE_URL, json=update)

    assert response.status_code == 202
    body = response.json()
    UUID(body.pop("update_id"))  # raises if it is not a valid UUID
    assert body == {
        "status": "accepted",
        "model_id": "hoaxprotekt-logreg-v1",
        "round": 0,
        "message": "Update accepted and queued for aggregation.",
    }


def test_update_ids_are_unique(client, update):
    ids = {
        client.post(UPDATE_URL, json={**update, "client_id": name}).json()["update_id"]
        for name in ("client_A", "client_B", "client_C")
    }
    assert len(ids) == 3


def test_accepted_weights_are_stored_in_order(client, settings, update):
    kernel = [i / 2048 for i in range(2048)]
    update["weights"] = {"kernel": kernel, "bias": 0.1}
    assert client.post(UPDATE_URL, json=update).status_code == 202

    connection = sqlite3.connect(settings.database_path)
    blob, bias = connection.execute("SELECT kernel, bias FROM model_updates").fetchone()
    connection.close()
    assert np.array_equal(np.frombuffer(blob, "<f4"), np.array(kernel, "<f4"))
    assert bias == float(np.float32(0.1))


def test_whole_numbers_are_valid_weights(client, update):
    update["weights"] = {"kernel": [0] * 2048, "bias": 1}
    assert client.post(UPDATE_URL, json=update).status_code == 202


def test_accepting_an_update_does_not_advance_the_round(client, update):
    client.post(UPDATE_URL, json=update)
    assert client.get("/model/version").json()["round"] == 0


def test_updates_survive_a_restart(client, settings, update):
    assert client.post(UPDATE_URL, json=update).status_code == 202
    with TestClient(create_app(settings)) as second_run:
        assert pending_updates(second_run) == 1
        assert second_run.post(UPDATE_URL, json=update).status_code == 409


# --- No global model ---------------------------------------------------------


def test_update_is_rejected_without_a_global_model(empty_client, update):
    response = empty_client.post(UPDATE_URL, json=update)
    assert_rejected(empty_client, response, 503, "MODEL_NOT_INITIALIZED")


def test_rejected_client_can_submit_once_a_model_exists(settings, update, bundle):
    with TestClient(create_app(settings)) as before:
        assert before.post(UPDATE_URL, json=update).status_code == 503
    settings.initial_model_path.write_text(json.dumps(bundle), encoding="utf-8")
    with TestClient(create_app(settings)) as after:
        assert after.post(UPDATE_URL, json=update).status_code == 202


# --- Invalid weights ---------------------------------------------------------


@pytest.mark.parametrize("length", [0, 1, 2047, 2049])
def test_wrong_kernel_length_is_rejected(client, update, length):
    update["weights"]["kernel"] = [0.25] * length
    response = client.post(UPDATE_URL, json=update)
    assert_rejected(client, response, 422, "INVALID_REQUEST")
    assert response.json()["details"][0]["field"] == "weights.kernel"


@pytest.mark.parametrize("value", ["0.5", None, True, [0.5], {}, 1e39, 10**400])
def test_invalid_bias_is_rejected(client, update, value):
    update["weights"]["bias"] = value
    response = client.post(UPDATE_URL, json=update)
    assert_rejected(client, response, 422, "INVALID_REQUEST")


@pytest.mark.parametrize("value", ["0.5", None, True, [0.5], -1e39])
def test_invalid_kernel_value_is_rejected(client, update, value):
    update["weights"]["kernel"][1000] = value
    response = client.post(UPDATE_URL, json=update)
    assert_rejected(client, response, 422, "INVALID_REQUEST")
    assert response.json()["details"][0]["field"] == "weights.kernel.1000"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("target", ["kernel", "bias"])
def test_non_finite_weights_are_rejected(client, update, target, value):
    if target == "kernel":
        update["weights"]["kernel"][0] = value
    else:
        update["weights"]["bias"] = value
    # json.dumps writes NaN and Infinity, which HTTPX's json= refuses to send.
    response = client.post(
        UPDATE_URL,
        content=json.dumps(update),
        headers={"Content-Type": "application/json"},
    )
    assert_rejected(client, response, 422, "INVALID_REQUEST")


@pytest.mark.parametrize("value", [10.001, -10.001, 3e38, -3e38])
@pytest.mark.parametrize("target", ["kernel", "bias"])
def test_extreme_weights_are_rejected(client, update, target, value):
    if target == "kernel":
        update["weights"]["kernel"][2047] = value
    else:
        update["weights"]["bias"] = value
    response = client.post(UPDATE_URL, json=update)
    assert_rejected(client, response, 422, "WEIGHT_OUT_OF_RANGE")


def test_weights_at_the_limit_are_accepted(client, update):
    update["weights"] = {"kernel": [10.0, -10.0] * 1024, "bias": 10.0}
    assert client.post(UPDATE_URL, json=update).status_code == 202


def test_error_details_are_limited(client, update):
    update["weights"]["kernel"] = ["bad"] * 2048
    response = client.post(UPDATE_URL, json=update)
    assert_rejected(client, response, 422, "INVALID_REQUEST")
    assert len(response.json()["details"]) == 10


# --- Invalid or incompatible fields ------------------------------------------


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("model_id", "another-model", "MODEL_MISMATCH"),
        ("format_version", 2, "UNSUPPORTED_FORMAT_VERSION"),
        ("feature_spec_version", "hoaxprotekt-hash-v2", "FEATURE_SPEC_MISMATCH"),
        ("num_examples", 101, "NUM_EXAMPLES_TOO_LARGE"),
        ("num_examples", 0, "INVALID_REQUEST"),
        ("num_examples", -5, "INVALID_REQUEST"),
        ("num_examples", 1.5, "INVALID_REQUEST"),
        ("num_examples", "10", "INVALID_REQUEST"),
        ("num_examples", True, "INVALID_REQUEST"),
        ("format_version", "1", "INVALID_REQUEST"),
        ("format_version", True, "INVALID_REQUEST"),
        ("round", -1, "INVALID_REQUEST"),
        ("round", "0", "INVALID_REQUEST"),
        ("client_id", "", "INVALID_REQUEST"),
        ("client_id", "   ", "INVALID_REQUEST"),
        ("client_id", "a" * 65, "INVALID_REQUEST"),
        ("client_id", "client_A\n", "INVALID_REQUEST"),
        ("client_id", "student@example.com", "INVALID_REQUEST"),
        ("client_id", 123, "INVALID_REQUEST"),
    ],
)
def test_invalid_field_is_rejected(client, update, field, value, code):
    response = client.post(UPDATE_URL, json={**update, field: value})
    assert_rejected(client, response, 422, code)


def test_largest_allowed_num_examples_is_accepted(client, update):
    response = client.post(UPDATE_URL, json={**update, "num_examples": 100})
    assert response.status_code == 202


@pytest.mark.parametrize(
    "field",
    [
        "format_version",
        "round",
        "client_id",
        "model_id",
        "num_examples",
        "feature_spec_version",
        "weights",
    ],
)
def test_missing_field_is_rejected(client, update, field):
    del update[field]
    response = client.post(UPDATE_URL, json=update)
    assert_rejected(client, response, 422, "INVALID_REQUEST")
    assert response.json()["details"][0]["field"] == field


@pytest.mark.parametrize("field", ["message", "features", "label"])
def test_private_data_is_rejected_and_not_echoed(client, update, field):
    response = client.post(UPDATE_URL, json={**update, field: "private text"})
    assert_rejected(client, response, 422, "INVALID_REQUEST")
    assert "private text" not in response.text


def test_malformed_json_is_rejected(client):
    response = client.post(
        UPDATE_URL,
        content='{"format_version": 1,',
        headers={"Content-Type": "application/json"},
    )
    assert_rejected(client, response, 422, "MALFORMED_JSON")


# --- Rounds and duplicates ---------------------------------------------------


@pytest.mark.parametrize(
    ("submitted", "code"), [(2, "STALE_ROUND"), (4, "FUTURE_ROUND")]
)
def test_wrong_round_is_rejected(client, update, set_round, submitted, code):
    set_round(3)
    response = client.post(UPDATE_URL, json={**update, "round": submitted})
    assert_rejected(client, response, 409, code)
    assert set(response.json()) == {
        "code",
        "message",
        "submitted_round",
        "current_round",
    }
    assert response.json()["submitted_round"] == submitted
    assert response.json()["current_round"] == 3


def test_duplicate_is_rejected_and_first_update_kept(client, settings, update):
    first_id = client.post(UPDATE_URL, json=update).json()["update_id"]
    response = client.post(UPDATE_URL, json={**update, "num_examples": 99})

    assert response.status_code == 409
    assert response.json()["code"] == "DUPLICATE_UPDATE"
    connection = sqlite3.connect(settings.database_path)
    rows = connection.execute(
        "SELECT update_id, num_examples FROM model_updates"
    ).fetchall()
    connection.close()
    assert rows == [(first_id, 10)]


def test_same_client_can_submit_in_the_next_round(client, update, set_round):
    assert client.post(UPDATE_URL, json=update).status_code == 202
    set_round(1)
    response = client.post(UPDATE_URL, json={**update, "round": 1})
    assert response.status_code == 202


def test_simultaneous_duplicates_queue_only_one_update(client, update):
    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(
            pool.map(lambda _: client.post(UPDATE_URL, json=update), range(8))
        )
    assert sorted(r.status_code for r in responses) == [202] + [409] * 7
    assert pending_updates(client) == 1


# --- Reading during a write --------------------------------------------------


@pytest.mark.parametrize(
    "path", ["/model/current", "/model/version", "/federated/status"]
)
def test_reads_work_while_another_connection_is_writing(client, settings, path):
    before = client.get(path).json()
    writer = sqlite3.connect(settings.database_path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("UPDATE model_state SET current_round = 9")
    try:
        response = client.get(path)
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    assert response.status_code == 200
    assert response.json() == before  # the unfinished write is not visible


# --- Status and unexpected errors --------------------------------------------


def test_status_before_and_after_an_update(client, update):
    expected = {
        "model_id": "hoaxprotekt-logreg-v1",
        "current_round": 0,
        "pending_updates": 0,
        "aggregation_status": "not_started",
    }
    assert client.get("/federated/status").json() == expected

    client.post(UPDATE_URL, json=update)
    expected.update(pending_updates=1, aggregation_status="pending")
    assert client.get("/federated/status").json() == expected


def test_status_counts_only_the_active_round(client, update, set_round):
    client.post(UPDATE_URL, json=update)
    set_round(1)
    assert client.get("/federated/status").json()["pending_updates"] == 0


def test_unexpected_error_hides_internal_details(settings, update, monkeypatch):
    app = create_app(settings)
    with TestClient(app, raise_server_exceptions=False) as client:

        def fail(_):
            raise RuntimeError("secret internal detail")

        monkeypatch.setattr(app.state.store, "queue_update", fail)
        response = client.post(UPDATE_URL, json=update)

    assert response.status_code == 500
    assert response.json() == {
        "code": "INTERNAL_ERROR",
        "message": "An unexpected error occurred.",
    }
