"""Tests for the root, health and documentation endpoints."""

import pytest
from fastapi.testclient import TestClient  # built on HTTPX

from app.main import app

client = TestClient(app)


def test_root_returns_200():
    assert client.get("/").status_code == 200


def test_health_returns_200():
    assert client.get("/health").status_code == 200


def test_root_has_correct_application_name():
    assert client.get("/").json()["name"] == "Hoaxprotekt Backend"


def test_health_reports_healthy():
    assert client.get("/health").json()["status"] == "healthy"


def test_root_json_structure():
    response = client.get("/")

    assert response.headers["content-type"] == "application/json"
    assert response.json() == {
        "name": "Hoaxprotekt Backend",
        "message": "Welcome to the Hoaxprotekt Backend API",
        "version": "1.0.0",
        "status": "running",
    }


def test_health_json_structure():
    response = client.get("/health")

    assert response.headers["content-type"] == "application/json"
    assert response.json() == {
        "status": "healthy",
        "name": "Hoaxprotekt Backend",
        "version": "1.0.0",
    }


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_documentation_is_available(path):
    assert client.get(path).status_code == 200
