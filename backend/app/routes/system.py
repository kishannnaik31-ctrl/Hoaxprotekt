"""Service information and health check."""

from fastapi import APIRouter, Request

from app.config import API_VERSION, APP_NAME
from app.dependencies import StoreDep
from app.errors import ApiError
from app.schemas import ErrorResponse, HealthResponse, RootResponse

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


@router.get(
    "/health",
    summary="Health check",
    responses={503: {"model": ErrorResponse, "description": "Database not reachable"}},
)
async def read_health(request: Request, store: StoreDep) -> HealthResponse:
    """Confirm that the service is up and can read its database."""
    if not await request.app.state.health_check.is_healthy(store):
        raise ApiError(
            503, "DATABASE_UNAVAILABLE", "The database cannot be reached right now."
        )
    return HealthResponse(status="healthy", name=APP_NAME, version=API_VERSION)
