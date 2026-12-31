"""Pydantic models describing every request and response."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

from app.config import (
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
        max_length=64,
        pattern=r"^[A-Za-z0-9._:-]+$",
        description=(
            "Opaque random identifier. It is not proof of identity and must not "
            "contain personal information."
        ),
        examples=["client_A"],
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


# --- Global model ------------------------------------------------------------


class ModelMetadata(StrictModel):
    model_id: Literal[MODEL_ID]
    model_type: Literal[MODEL_TYPE]
    round: StrictInt = Field(ge=0)
    created_by: StrictStr = Field(min_length=1, max_length=64)


class FeatureSpec(StrictModel):
    version: Literal[FEATURE_SPEC_VERSION]
    dimension: Literal[FEATURE_DIMENSION]
    dtype: Literal[WEIGHT_DTYPE]


class ModelBundle(StrictModel):
    """The complete global model that clients download."""

    format: Literal[MODEL_FORMAT]
    format_version: Literal[FORMAT_VERSION]
    metadata: ModelMetadata
    feature_spec: FeatureSpec
    decision_threshold: float = Field(strict=True, gt=0, lt=1)
    weights: Weights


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
