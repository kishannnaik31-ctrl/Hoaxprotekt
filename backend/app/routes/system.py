"""Service information and health check."""

from fastapi import APIRouter

from app.config import API_VERSION, APP_NAME
from app.schemas import HealthResponse, RootResponse

router = APIRouter(tags=["System"])


@router.get("/", summary="Service information")
def read_root() -> RootResponse:
    """Return the application name, welcome message, version and status."""
    return RootResponse(
        name=APP_NAME,
        message="Welcome to the Hoaxprotekt Backend API",
        version=API_VERSION,
        status="running",
    )


@router.get("/health", summary="Health check")
def read_health() -> HealthResponse:
    """Confirm that the service is up and able to answer requests."""
    return HealthResponse(status="healthy", name=APP_NAME, version=API_VERSION)
