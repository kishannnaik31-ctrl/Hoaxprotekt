"""Client update submission, round status and manual aggregation."""

import logging
from time import perf_counter

from fastapi import APIRouter, Request

from app.config import MODEL_ID
from app.dependencies import SettingsDep, StoreDep
from app.errors import ApiError
from app.schemas import (
    AggregationRequest,
    AggregationResponse,
    ConflictErrorResponse,
    ErrorResponse,
    FederatedStatusResponse,
    NotEnoughUpdatesErrorResponse,
    UpdateAcceptedResponse,
    UpdateRequest,
    ValidationErrorResponse,
)
from app.security import (
    CLIENT_TOKEN_DOCS,
    OPERATOR_TOKEN_DOCS,
    ClientRoute,
    OperatorRoute,
    PublicRoute,
    require_own_client_id,
)
from app.validation import validate_compatibility

RATE_LIMIT_ERROR = {429: {"model": ErrorResponse, "description": "Too many requests"}}
TOKEN_ERRORS = {
    401: {"model": ErrorResponse, "description": "Missing or wrong token"},
    413: {"model": ErrorResponse, "description": "Request body too large"},
    **RATE_LIMIT_ERROR,
}

# One router per kind of access. They are joined at the end of this file.
client_router = APIRouter(
    route_class=ClientRoute, dependencies=[CLIENT_TOKEN_DOCS], responses=TOKEN_ERRORS
)
public_router = APIRouter(route_class=PublicRoute, responses=RATE_LIMIT_ERROR)
operator_router = APIRouter(
    route_class=OperatorRoute,
    dependencies=[OPERATOR_TOKEN_DOCS],
    responses=TOKEN_ERRORS,
)

# Uvicorn's own logger, so that these lines appear in the server output.
logger = logging.getLogger("uvicorn.error")


@client_router.post(
    "/update",
    status_code=202,
    summary="Submit a client update",
    responses={
        403: {
            "model": ErrorResponse,
            "description": "The token belongs to another client_id",
        },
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
    update: UpdateRequest, request: Request, store: StoreDep, settings: SettingsDep
) -> UpdateAcceptedResponse:
    """Validate and queue one client's weights. No aggregation happens here."""
    require_own_client_id(request, update.client_id)
    validate_compatibility(update, settings)
    update_id = store.queue_update(update)
    return UpdateAcceptedResponse(
        status="accepted",
        update_id=update_id,
        model_id=update.model_id,
        round=update.round,
        message="Update accepted and queued for aggregation.",
    )


@public_router.get("/status", summary="Federated learning status")
def read_federated_status(store: StoreDep) -> FederatedStatusResponse:
    """Return the active round and the number of updates waiting for it."""
    current_round, pending_updates = store.get_queue_status()
    return FederatedStatusResponse(
        model_id=MODEL_ID,
        current_round=current_round,
        pending_updates=pending_updates,
        aggregation_status="pending" if pending_updates else "not_started",
    )


@operator_router.post(
    "/aggregate",
    summary="Aggregate a round (operator only)",
    responses={
        409: {
            "model": ConflictErrorResponse | NotEnoughUpdatesErrorResponse,
            "description": "Stale round, future round or not enough updates",
        },
        422: {"model": ValidationErrorResponse, "description": "Invalid request"},
        503: {"model": ErrorResponse, "description": "No global model yet"},
    },
)
def aggregate_round(
    request: AggregationRequest, store: StoreDep, settings: SettingsDep
) -> AggregationResponse:
    """Average the round's updates, publish the next model and delete the updates.

    Started by the operator; the extension must not call it. Success does not mean
    that the new model is more accurate.
    """
    started = perf_counter()
    # Log only counts and codes, never client IDs or weights.
    try:
        result = store.aggregate_round(
            request.round,
            min_clients=settings.min_clients,
            max_abs_weight=settings.max_abs_weight,
        )
    except ApiError as error:
        logger.info(
            "Aggregation of round %d refused: %s", request.round, error.content["code"]
        )
        raise
    except Exception:
        logger.error(
            "Aggregation of round %d failed. Check the current round before retrying.",
            request.round,
        )
        raise

    logger.info(
        "Aggregated round %d: %d clients, %d examples, %.0f ms. Current round: %d",
        result.aggregated_round,
        result.client_count,
        result.total_examples,
        (perf_counter() - started) * 1000,
        result.current_round,
    )
    return AggregationResponse(
        status="aggregated",
        model_id=MODEL_ID,
        aggregated_round=result.aggregated_round,
        current_round=result.current_round,
        clients=result.client_count,
        total_examples=result.total_examples,
    )


router = APIRouter(prefix="/federated", tags=["Federated learning"])
router.include_router(client_router)
router.include_router(public_router)
router.include_router(operator_router)
