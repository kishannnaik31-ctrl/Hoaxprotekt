"""Client update submission and round status."""

from fastapi import APIRouter

from app.config import MODEL_ID
from app.dependencies import SettingsDep, StoreDep
from app.schemas import (
    ConflictErrorResponse,
    ErrorResponse,
    FederatedStatusResponse,
    UpdateAcceptedResponse,
    UpdateRequest,
    ValidationErrorResponse,
)
from app.validation import validate_compatibility

router = APIRouter(prefix="/federated", tags=["Federated learning"])


@router.post(
    "/update",
    status_code=202,
    summary="Submit a client update",
    responses={
        409: {
            "model": ConflictErrorResponse,
            "description": "Stale round, future round or duplicate update",
        },
        422: {
            "model": ValidationErrorResponse,
            "description": "Invalid or incompatible update",
        },
        503: {
            "model": ErrorResponse,
            "description": "No global model to train from yet",
        },
    },
)
def submit_update(
    update: UpdateRequest, store: StoreDep, settings: SettingsDep
) -> UpdateAcceptedResponse:
    """Validate and queue one client's weights. No aggregation happens here."""
    validate_compatibility(update, settings)
    update_id = store.queue_update(update)
    return UpdateAcceptedResponse(
        status="accepted",
        update_id=update_id,
        model_id=update.model_id,
        round=update.round,
        message="Update accepted and queued for aggregation.",
    )


@router.get("/status", summary="Federated learning status")
def read_federated_status(store: StoreDep) -> FederatedStatusResponse:
    """Return the active round and the number of updates waiting for it."""
    current_round, pending_updates = store.get_queue_status()
    return FederatedStatusResponse(
        model_id=MODEL_ID,
        current_round=current_round,
        pending_updates=pending_updates,
        aggregation_status="pending" if pending_updates else "not_started",
    )
