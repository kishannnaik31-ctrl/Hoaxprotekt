"""Global model download and version."""

from fastapi import APIRouter

from app.config import FEATURE_SPEC_VERSION, FORMAT_VERSION, MODEL_ID
from app.dependencies import StoreDep
from app.errors import ApiError
from app.schemas import ErrorResponse, ModelBundle, ModelVersionResponse

router = APIRouter(prefix="/model", tags=["Global model"])


@router.get(
    "/current",
    summary="Download the global model",
    responses={503: {"model": ErrorResponse, "description": "No model available yet"}},
)
def read_current_model(store: StoreDep) -> ModelBundle:
    """Return the full global model, or 503 if no real model has been provided."""
    bundle = store.get_state().bundle
    if bundle is None:
        raise ApiError(
            503,
            "MODEL_NOT_INITIALIZED",
            "No trained global model is available yet.",
        )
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
