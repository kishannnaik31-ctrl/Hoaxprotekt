"""Tests for the global model endpoints and loading the initial model."""

import json

import pytest
from fastapi.testclient import TestClient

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


@pytest.mark.parametrize(
    "break_bundle",
    [
        lambda b: b["weights"].update(kernel=[]),
        lambda b: b["weights"].update(kernel=[0.1] * 2047),
        lambda b: b["weights"].update(bias=float("nan")),
        lambda b: b["metadata"].update(model_id="another-model"),
        lambda b: b["metadata"].update(round=5),
        lambda b: b["feature_spec"].update(dimension=1024),
        lambda b: b.update(decision_threshold=1.5),
        lambda b: b.pop("feature_spec"),
    ],
)
def test_invalid_model_file_is_never_served(settings, bundle, break_bundle):
    break_bundle(bundle)
    write_model(settings, bundle)
    with TestClient(create_app(settings)) as client:
        assert_not_initialized(client.get("/model/current"))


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
