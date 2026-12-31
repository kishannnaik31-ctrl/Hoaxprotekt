"""Shared fixtures. Every test gets its own temporary database."""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def settings(tmp_path):
    return Settings(
        database_path=tmp_path / "data" / "test.db",
        initial_model_path=tmp_path / "initial_model.json",
        max_num_examples=100,
        max_abs_weight=10.0,
    )


@pytest.fixture
def empty_client(settings):
    """A server that has not been given a global model."""
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def client(settings, bundle):
    """A server with a global model made of test values."""
    settings.initial_model_path.write_text(json.dumps(bundle), encoding="utf-8")
    with TestClient(create_app(settings)) as test_client:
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
    """A correctly shaped model bundle. The weights are test values."""
    return {
        "format": "hoaxprotekt.linear-model",
        "format_version": 1,
        "metadata": {
            "model_id": "hoaxprotekt-logreg-v1",
            "model_type": "logistic_regression",
            "round": 0,
            "created_by": "initialization",
        },
        "feature_spec": {
            "version": "hoaxprotekt-hash-v1",
            "dimension": 2048,
            "dtype": "float32",
        },
        "decision_threshold": 0.5,
        "weights": {"kernel": [0.125] * 2048, "bias": 0.75},
    }


@pytest.fixture
def set_round(settings):
    """Move the active round directly, as a later aggregation phase will."""

    def _set_round(value):
        connection = sqlite3.connect(settings.database_path)
        with connection:
            connection.execute("UPDATE model_state SET current_round = ?", (value,))
        connection.close()

    return _set_round
