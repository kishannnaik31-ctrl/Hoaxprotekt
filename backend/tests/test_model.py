"""Tests for the global model endpoints and loading the initial model."""

import hashlib
import json
import os
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.main import create_app


def write_model(settings, content):
    settings.initial_model_path.write_text(json.dumps(content), encoding="utf-8")


def assert_not_initialized(response):
    assert response.status_code == 503
    assert response.json()["code"] == "MODEL_NOT_INITIALIZED"
    assert set(response.json()) == {"code", "message"}


def test_version_structure(client):
    response = client.get("/model/version")
    assert response.status_code == 200
    assert response.json() == {
        "model_id": "hoaxprotekt-logreg-v1",
        "format_version": 1,
        "round": 0,
        "feature_spec_version": "hoaxprotekt-hash-v1",
    }


def test_current_model_is_503_without_a_real_model(empty_client):
    assert_not_initialized(empty_client.get("/model/current"))


def test_version_and_status_work_without_a_model(empty_client):
    assert empty_client.get("/model/version").json()["round"] == 0
    assert empty_client.get("/federated/status").json()["current_round"] == 0


def test_current_model_returns_the_provided_bundle(settings, bundle):
    write_model(settings, bundle)
    with TestClient(create_app(settings)) as client:
        response = client.get("/model/current")
    assert response.status_code == 200
    assert response.json() == bundle


def test_stored_model_is_kept_after_a_restart(settings, bundle):
    write_model(settings, bundle)
    with TestClient(create_app(settings)):
        pass
    settings.initial_model_path.unlink()
    with TestClient(create_app(settings)) as client:
        assert client.get("/model/current").json() == bundle


def test_missing_notes_stay_missing(settings, bundle):
    del bundle["metadata"]["notes"]
    write_model(settings, bundle)
    for _ in range(2):  # the second run reads the stored copy
        with TestClient(create_app(settings)) as client:
            assert client.get("/model/current").json() == bundle


@pytest.mark.parametrize("threshold", [0.01, 0.22, 0.5, 0.99])
def test_threshold_comes_from_the_bundle(settings, bundle, threshold):
    bundle["threshold"] = threshold
    write_model(settings, bundle)
    with TestClient(create_app(settings)) as client:
        assert client.get("/model/current").json()["threshold"] == threshold


def test_bundle_created_by_fedavg_is_valid(settings, bundle):
    bundle["metadata"]["created_by"] = "fedavg"
    write_model(settings, bundle)
    with TestClient(create_app(settings)) as client:
        assert client.get("/model/current").json() == bundle


# --- Invalid bundles ---------------------------------------------------------

INVALID_VALUES = [
    ("format", ["other", None]),
    ("format_version", [0, 2, "1", 1.0, True]),
    ("model_type", ["neural_network", None]),
    ("feature_spec_version", ["hoaxprotekt-hash-v2", None]),
    ("feature_dim", [1024, "2048", 2048.0]),
    ("dtype", ["float64", None]),
    ("threshold", [0, 1, -0.1, 1.5, "0.22", True, None, float("nan")]),
    ("weights.kernel", [[], [0.1] * 2047, [0.1] * 2049, [[0.1]] * 2048, None]),
    ("weights.bias", ["0.1", True, None, [0.1], float("nan"), float("inf"), 1e39]),
    ("metadata.round", [-1, 5, "0", 0.0, False, None]),
    ("metadata.created_by", ["", "initialization", None]),
    ("metadata.notes", [5, None, ["text"]]),
    # Fields that are not part of the canonical bundle.
    ("model_id", ["hoaxprotekt-logreg-v1"]),
    ("weights.extra", [1]),
    ("metadata.model_id", ["hoaxprotekt-logreg-v1"]),
    ("metadata.model_type", ["logistic_regression"]),
]


def assert_never_served(settings, bundle):
    write_model(settings, bundle)
    with TestClient(create_app(settings)) as client:
        assert_not_initialized(client.get("/model/current"))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param(field, value, id=f"{field}-{index}")
        for field, values in INVALID_VALUES
        for index, value in enumerate(values)
    ],
)
def test_invalid_bundle_is_never_served(settings, bundle, field, value):
    *parents, name = field.split(".")
    target = bundle
    for parent in parents:
        target = target[parent]
    target[name] = value
    assert_never_served(settings, bundle)


@pytest.mark.parametrize(
    "value", ["0.1", True, None, float("nan"), float("inf"), float("-inf"), 1e39]
)
def test_bundle_with_an_invalid_kernel_value_is_never_served(settings, bundle, value):
    bundle["weights"]["kernel"][2047] = value
    assert_never_served(settings, bundle)


@pytest.mark.parametrize(
    "field",
    [
        "format",
        "format_version",
        "model_type",
        "feature_spec_version",
        "feature_dim",
        "dtype",
        "threshold",
        "weights",
        "metadata",
        "weights.kernel",
        "weights.bias",
        "metadata.round",
        "metadata.created_by",
    ],
)
def test_bundle_with_a_missing_field_is_never_served(settings, bundle, field):
    *parents, name = field.split(".")
    target = bundle
    for parent in parents:
        target = target[parent]
    del target[name]
    assert_never_served(settings, bundle)


def test_obsolete_bundle_layout_is_never_served(settings, bundle):
    old_layout = {
        "format": "hoaxprotekt.linear-model",
        "format_version": 1,
        "metadata": {
            "model_id": "hoaxprotekt-logreg-v1",
            "model_type": "logistic_regression",
            "round": 0,
            "created_by": "training",
        },
        "feature_spec": {
            "version": "hoaxprotekt-hash-v1",
            "dimension": 2048,
            "dtype": "float32",
        },
        "decision_threshold": 0.5,
        "weights": bundle["weights"],
    }
    assert_never_served(settings, old_layout)


def test_broken_json_file_is_never_served(settings):
    settings.initial_model_path.write_text("{broken", encoding="utf-8")
    with TestClient(create_app(settings)) as client:
        assert_not_initialized(client.get("/model/current"))


DUPLICATE_KEYS = {
    "top level": ('"threshold": 0.35', '"threshold": 0.35, "threshold": 0.9'),
    "same value": ('"threshold": 0.35', '"threshold": 0.35, "threshold": 0.35'),
    "escaped name": ('"threshold": 0.35', '"threshold": 0.35, "thresh\\u006fld": 0.9'),
    "in weights": ('"bias": 0.75', '"bias": 0.75, "bias": 0.5'),
    "in metadata": ('"round": 0', '"round": 0, "round": 0'),
}


@pytest.mark.parametrize("case", DUPLICATE_KEYS)
def test_duplicate_keys_are_never_served(settings, bundle, caplog, case):
    original, duplicated = DUPLICATE_KEYS[case]
    text = json.dumps(bundle)
    assert text.count(original) == 1
    settings.initial_model_path.write_text(
        text.replace(original, duplicated), encoding="utf-8"
    )
    with TestClient(create_app(settings)) as client:
        assert_not_initialized(client.get("/model/current"))
    assert "duplicate key" in caplog.text


def test_database_with_an_old_layout_model_is_left_untouched(
    client, settings, update
):
    assert client.post("/federated/update", json=update).status_code == 202
    old_model = '{"decision_threshold": 0.5}'

    def read_all():
        connection = sqlite3.connect(settings.database_path)
        rows = [
            connection.execute(f"SELECT * FROM {table}").fetchall()
            for table in ("model_state", "model_updates")
        ]
        connection.close()
        return rows

    connection = sqlite3.connect(settings.database_path)
    with connection:
        connection.execute("UPDATE model_state SET bundle_json = ?", (old_model,))
    connection.close()
    before = read_all()

    with pytest.raises(ValidationError), TestClient(create_app(settings)):
        pass
    assert read_all() == before


# --- The real trained model --------------------------------------------------

REAL_MODEL_VARIABLE = "HOAXPROTEKT_TEST_MODEL_PATH"
REAL_MODEL_SHA256 = "77515a3b75d59ba80d96d12e4df3cf21157581702f4ed13b9e514cd8805c9c8e"


@pytest.mark.skipif(
    not os.environ.get(REAL_MODEL_VARIABLE),
    reason=f"{REAL_MODEL_VARIABLE} is not set; the trained model is not in Git",
)
def test_real_trained_model_is_served_exactly(tmp_path, update):
    path = Path(os.environ[REAL_MODEL_VARIABLE])
    content = path.read_bytes()
    assert hashlib.sha256(content).hexdigest() == REAL_MODEL_SHA256
    source = json.loads(content)
    # Default limits, as on a real server, with a temporary database.
    settings = Settings(database_path=tmp_path / "real.db", initial_model_path=path)

    for _ in range(2):  # the second run reads the stored copy
        with TestClient(create_app(settings)) as client:
            response = client.get("/model/current")
        assert response.status_code == 200
        served = response.json()
        assert served == source
        assert list(served) == list(source)
        assert len(served["weights"]["kernel"]) == 2048
        assert served["weights"]["bias"] == -3.4874656200408936
        assert served["threshold"] == 0.22
        assert set(served["metadata"]) == {"round", "created_by", "notes"}

    update["weights"] = source["weights"]
    with TestClient(create_app(settings)) as client:
        assert client.post("/federated/update", json=update).status_code == 202
    assert path.read_bytes() == content


# --- Rounds, settings and errors ---------------------------------------------


def test_every_endpoint_reports_the_same_round(client, update, set_round):
    set_round(7)
    assert client.get("/model/version").json()["round"] == 7
    assert client.get("/federated/status").json()["current_round"] == 7
    response = client.post("/federated/update", json={**update, "round": 7})
    assert response.status_code == 202
    assert response.json()["round"] == 7


def test_settings_can_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("HOAXPROTEKT_DATABASE_PATH", str(tmp_path / "other.db"))
    monkeypatch.setenv("HOAXPROTEKT_MAX_NUM_EXAMPLES", "5")
    monkeypatch.setenv("HOAXPROTEKT_MAX_ABS_WEIGHT", "2.5")
    settings = Settings.from_env()
    assert settings.database_path == tmp_path / "other.db"
    assert settings.max_num_examples == 5
    assert settings.max_abs_weight == 2.5


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_weight_limit_must_be_positive_and_finite(value):
    with pytest.raises(ValueError, match="max_abs_weight"):
        Settings(max_abs_weight=value)


def test_unknown_path_uses_the_standard_error_format(client):
    response = client.get("/does-not-exist")
    assert response.status_code == 404
    assert response.json() == {"code": "HTTP_404", "message": "Not Found"}
