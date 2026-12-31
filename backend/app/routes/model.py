"""Global model download and version."""

from fastapi import APIRouter

from app.config import FEATURE_SPEC_VERSION, FORMAT_VERSION, MODEL_ID
from app.dependencies import StoreDep
from app.errors import model_not_initialized
from app.schemas import ErrorResponse, ModelBundle, ModelVersionResponse
from app.security import PublicRoute

router = APIRouter(
    prefix="/model",
    tags=["Global model"],
    route_class=PublicRoute,
    responses={429: {"model": ErrorResponse, "description": "Too many requests"}},
)


@router.get(
    "/current",
    summary="Download the global model",
    response_model_exclude_unset=True,  # never add fields the bundle lacks
    responses={503: {"model": ErrorResponse, "description": "No model available yet"}},
)
def read_current_model(store: StoreDep) -> ModelBundle:
    """Return the full global model, or 503 if no real model has been provided."""
    bundle = store.get_state().bundle
    if bundle is None:
        raise model_not_initialized()
    return bundle


@router.get("/version", summary="Global model version")
def read_model_version(store: StoreDep) -> ModelVersionResponse:
    """Return the active round, so clients can tell if they need to download."""
    return ModelVersionResponse(
        model_id=MODEL_ID,
        format_version=FORMAT_VERSION,
        round=store.get_state().current_round,
        feature_spec_version=FEATURE_SPEC_VERSION,
    )
