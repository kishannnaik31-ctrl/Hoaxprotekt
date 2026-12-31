"""Entry point of the Hoaxprotekt backend."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

APP_NAME = "Hoaxprotekt Backend"
API_VERSION = "1.0.0"
APP_DESCRIPTION = (
    "Backend service for Hoaxprotekt (ScamShield), a privacy-preserving Chrome "
    "extension that helps students spot fraudulent internships, courses and "
    "certifications. Messages are analysed locally in the browser; this service "
    "is the foundation for coordinating federated learning."
)


class RootResponse(BaseModel):
    """Basic information about the service."""

    name: str
    message: str
    version: str
    status: Literal["running"]


class HealthResponse(BaseModel):
    """Result of a health check."""

    status: Literal["healthy"]
    name: str
    version: str


app = FastAPI(
    title=APP_NAME,
    description=APP_DESCRIPTION,
    version=API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)


@app.get("/", tags=["System"], summary="Service information")
def read_root() -> RootResponse:
    """Return the application name, welcome message, version and status."""
    return RootResponse(
        name=APP_NAME,
        message="Welcome to the Hoaxprotekt Backend API",
        version=API_VERSION,
        status="running",
    )


@app.get("/health", tags=["System"], summary="Health check")
def read_health() -> HealthResponse:
    """Confirm that the service is up and able to answer requests."""
    return HealthResponse(status="healthy", name=APP_NAME, version=API_VERSION)
