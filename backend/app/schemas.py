"""Pydantic models describing every request and response."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

from app.config import (
    CLIENT_ID_MAX_LENGTH,
    CLIENT_ID_PATTERN,
    FEATURE_DIMENSION,
    FEATURE_SPEC_VERSION,
    FORMAT_VERSION,
    MODEL_FORMAT,
    MODEL_ID,
    MODEL_TYPE,
    WEIGHT_DTYPE,
)

# Weights are float32, so a larger number would turn into infinity when stored.
FLOAT32_MAX = 3.4028234663852886e38

# Strict: strings and booleans are rejected, never converted to numbers.
WeightValue = Annotated[
    float,
    Field(strict=True, allow_inf_nan=False, ge=-FLOAT32_MAX, le=FLOAT32_MAX),
]


class StrictModel(BaseModel):
    """Rejects unknown fields, so raw messages or labels cannot be slipped in."""

    model_config = ConfigDict(extra="forbid")


class Weights(StrictModel):
    """All trainable parameters: the kernel first, then the bias."""

    kernel: list[WeightValue] = Field(
        min_length=FEATURE_DIMENSION,
        max_length=FEATURE_DIMENSION,
        description="Exactly 2048 finite numbers, in feature bucket order 0 to 2047.",
    )
    bias: WeightValue = Field(description="One finite number.")


# --- System ------------------------------------------------------------------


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


# --- Federated updates -------------------------------------------------------


class UpdateRequest(StrictModel):
    """A client's locally trained weights for one round."""

    format_version: StrictInt = Field(examples=[FORMAT_VERSION])
    round: StrictInt = Field(ge=0, examples=[0])
    client_id: StrictStr = Field(
        min_length=1,
        max_length=CLIENT_ID_MAX_LENGTH,
        pattern=CLIENT_ID_PATTERN,
        description=(
            "The ID that was assigned together with the client token. It must not "
            "contain personal information."
        ),
        examples=["client-1"],
    )
    model_id: StrictStr = Field(examples=[MODEL_ID])
    num_examples: StrictInt = Field(ge=1, examples=[10])
    feature_spec_version: StrictStr = Field(examples=[FEATURE_SPEC_VERSION])
    weights: Weights


class UpdateAcceptedResponse(BaseModel):
    """Confirms that an update was queued, not that it was aggregated."""

    status: Literal["accepted"]
    update_id: str
    model_id: str
    round: int
    message: str


class FederatedStatusResponse(BaseModel):
    """Progress of the active round."""

    model_id: str
    current_round: int
    pending_updates: int
    aggregation_status: Literal["not_started", "pending"]


class AggregationRequest(StrictModel):
    """The round to aggregate. Naming it makes repeated requests harmless."""

    round: StrictInt = Field(ge=0, examples=[0])


class AggregationResponse(BaseModel):
    """Confirms that a new global model was published, not that it is better."""

    status: Literal["aggregated"]
    model_id: str
    aggregated_round: int
    current_round: int
    clients: int
    total_examples: int


# --- Global model ------------------------------------------------------------


class ModelMetadata(StrictModel):
    round: StrictInt = Field(ge=0)
    created_by: Literal["training", "fedavg"]
    # Optional. Bundles are written with exclude_unset, so missing notes stay
    # missing instead of becoming an empty string.
    notes: StrictStr = ""


class ModelBundle(StrictModel):
    """The complete global model, in the AI team's canonical layout.

    It has no model_id: that field belongs to the update API only.
    """

    format: Literal[MODEL_FORMAT]
    # Not Literal: Literal[1] would also accept true and 1.0.
    format_version: StrictInt = Field(ge=FORMAT_VERSION, le=FORMAT_VERSION)
    model_type: Literal[MODEL_TYPE]
    feature_spec_version: Literal[FEATURE_SPEC_VERSION]
    feature_dim: StrictInt = Field(ge=FEATURE_DIMENSION, le=FEATURE_DIMENSION)
    dtype: Literal[WEIGHT_DTYPE]
    threshold: float = Field(
        strict=True,
        gt=0,
        lt=1,
        description="Flag a message when its scam probability is at least this.",
    )
    weights: Weights
    metadata: ModelMetadata


class ModelVersionResponse(BaseModel):
    """Identifies the global model without sending its weights."""

    model_id: str
    format_version: int
    round: int
    feature_spec_version: str


# --- Errors ------------------------------------------------------------------


class ErrorResponse(BaseModel):
    code: str
    message: str


class ErrorDetail(BaseModel):
    field: str
    message: str


class ValidationErrorResponse(ErrorResponse):
    details: list[ErrorDetail] = []


class ConflictErrorResponse(ErrorResponse):
    submitted_round: int
    current_round: int


class NotEnoughUpdatesErrorResponse(ErrorResponse):
    pending_updates: int
    required_updates: int
