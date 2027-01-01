"""Tests for the root, health and documentation endpoints."""

import pytest


@pytest.fixture
def client(empty_client):
    """A running server. Health does not depend on having a model."""
    return empty_client


def test_root_returns_200(client):
    assert client.get("/").status_code == 200


def test_health_returns_200(client):
    assert client.get("/health").status_code == 200


def test_root_has_correct_application_name(client):
    assert client.get("/").json()["name"] == "Hoaxprotekt Backend"


def test_health_reports_healthy(client):
    assert client.get("/health").json()["status"] == "healthy"


def test_root_json_structure(client):
    response = client.get("/")

    assert response.headers["content-type"] == "application/json"
    assert response.json() == {
        "name": "Hoaxprotekt Backend",
        "message": "Welcome to the Hoaxprotekt Backend API",
        "version": "1.0.0",
        "status": "running",
    }


def test_health_json_structure(client):
    response = client.get("/health")

    assert response.headers["content-type"] == "application/json"
    assert response.json() == {
        "status": "healthy",
        "name": "Hoaxprotekt Backend",
        "version": "1.0.0",
    }


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_documentation_is_available(client, path):
    assert client.get(path).status_code == 200
