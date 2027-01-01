"""Validation helpers for Hoaxprotekt federated client update payloads.

The backend update contract is intentionally separate from the canonical model
bundle contract. No credentials, raw messages, feature rows, labels, or private
client metadata belong in an update payload.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .features import FEATURE_DIM, FEATURE_SPEC_VERSION

UPDATE_FIELDS = (
    "format_version",
    "round",
    "client_id",
    "model_id",
    "num_examples",
    "feature_spec_version",
    "weights",
)
MAX_UPDATE_EXAMPLES = 1000

_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class ClientUpdateValidationError(ValueError):
    """Raised when a federated client update violates the backend contract."""


def validate_client_id(client_id: object) -> str:
    if not isinstance(client_id, str) or not _CLIENT_ID_RE.fullmatch(client_id):
        raise ClientUpdateValidationError(
            "client_id must be 1-64 characters using letters, numbers, '.', '_' or '-'."
        )
    return client_id


def validate_update_payload(payload: object) -> dict[str, Any]:
    """Validate and normalize the exact seven-field backend update payload."""
    if not isinstance(payload, Mapping):
        raise ClientUpdateValidationError("Update payload must be a JSON object.")

    missing = [key for key in UPDATE_FIELDS if key not in payload]
    extra = sorted(set(payload.keys()) - set(UPDATE_FIELDS))
    if missing:
        raise ClientUpdateValidationError(f"Missing update field(s): {', '.join(missing)}")
    if extra:
        raise ClientUpdateValidationError(f"Unexpected update field(s): {', '.join(map(str, extra))}")

    version = payload["format_version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ClientUpdateValidationError("format_version must be integer 1.")

    round_number = payload["round"]
    if isinstance(round_number, bool) or not isinstance(round_number, int) or round_number < 0:
        raise ClientUpdateValidationError("round must be a non-negative integer as defined by the backend contract.")

    client_id = validate_client_id(payload["client_id"])
    model_id = payload["model_id"]
    if not isinstance(model_id, str) or not model_id.strip() or len(model_id) > 256:
        raise ClientUpdateValidationError("model_id must be a non-empty string of at most 256 characters.")

    num_examples = payload["num_examples"]
    if (
        isinstance(num_examples, bool)
        or not isinstance(num_examples, int)
        or num_examples <= 0
        or num_examples > MAX_UPDATE_EXAMPLES
    ):
        raise ClientUpdateValidationError(
            f"num_examples must be an integer between 1 and {MAX_UPDATE_EXAMPLES}."
        )

    if payload["feature_spec_version"] != FEATURE_SPEC_VERSION:
        raise ClientUpdateValidationError(
            f"feature_spec_version must be {FEATURE_SPEC_VERSION!r}."
        )

    weights = payload["weights"]
    if not isinstance(weights, Mapping) or set(weights.keys()) != {"kernel", "bias"}:
        raise ClientUpdateValidationError("weights must contain exactly 'kernel' and 'bias'.")

    kernel = weights["kernel"]
    if isinstance(kernel, np.ndarray):
        if kernel.ndim != 1:
            raise ClientUpdateValidationError("weights.kernel must be one-dimensional.")
        kernel_values = kernel.tolist()
    elif isinstance(kernel, Sequence) and not isinstance(kernel, (str, bytes)):
        kernel_values = list(kernel)
    else:
        raise ClientUpdateValidationError("weights.kernel must be an array of 2048 numbers.")
    if len(kernel_values) != FEATURE_DIM:
        raise ClientUpdateValidationError(
            f"weights.kernel must contain exactly {FEATURE_DIM} values."
        )
    for index, value in enumerate(kernel_values):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ClientUpdateValidationError(f"weights.kernel[{index}] must be a finite number.")
        if not math.isfinite(float(value)):
            raise ClientUpdateValidationError(f"weights.kernel[{index}] must be a finite number.")
    kernel_array = np.asarray(kernel_values, dtype=np.float64)

    bias = weights["bias"]
    if isinstance(bias, bool) or not isinstance(bias, (int, float, np.integer, np.floating)):
        raise ClientUpdateValidationError("weights.bias must be a finite number.")
    bias_float = float(bias)
    if not math.isfinite(bias_float):
        raise ClientUpdateValidationError("weights.bias must be a finite number.")
    if not np.isfinite(np.float32(bias_float)):
        raise ClientUpdateValidationError("weights.bias is outside the float32 range.")

    normalized_kernel = np.asarray(kernel_array, dtype=np.float32)
    if not np.all(np.isfinite(normalized_kernel)):
        raise ClientUpdateValidationError("weights.kernel contains values outside the float32 range.")

    return {
        "format_version": 1,
        "round": int(round_number),
        "client_id": client_id,
        "model_id": model_id.strip(),
        "num_examples": int(num_examples),
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "weights": {
            "kernel": [float(value) for value in normalized_kernel],
            "bias": float(np.float32(bias_float)),
        },
    }
