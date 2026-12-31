"""Canonical model bundle creation, validation, serialisation and inference.

Implements the interface contract in ``docs/weight_format.md``:

* a single UTF-8 JSON object with ``format = "hoaxprotekt.linear-model"``,
  ``format_version = 1``, ``model_type = "logistic_regression"``,
  ``feature_spec_version = "hoaxprotekt-hash-v1"``, ``feature_dim = 2048``,
  ``dtype = "float32"``, ``threshold`` in ``(0, 1)``;
* ``weights.kernel`` = 2048 finite float32-compatible numbers, bucket order
  0..2047, serialised first; ``weights.bias`` = one finite scalar, serialised
  second;
* ``metadata`` with non-negative integer ``round``, ``created_by``
  (``"training"`` or ``"fedavg"``) and optional ``notes``.

Builder and loader share :func:`validate_bundle`, so an exported bundle is
guaranteed to satisfy the same invariants a consumer checks.  Malformed or
incompatible bundles are rejected, never repaired.  NaN and Infinity are
rejected both in memory and in JSON text, and negative zero is normalised to
positive zero.  No separate model version field is introduced: the contract
uses ``format_version``, ``feature_spec_version`` and ``metadata.round``.

The module depends only on NumPy and the standard library; TensorFlow is not
needed to validate, reload or run the linear model.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import BundleValidationError
from .features import FEATURE_DIM, FEATURE_DTYPE, FEATURE_SPEC_VERSION

FORMAT = "hoaxprotekt.linear-model"
FORMAT_VERSION = 1
MODEL_TYPE = "logistic_regression"
DTYPE = "float32"
DEFAULT_THRESHOLD = 0.5

BUNDLE_TOP_LEVEL_FIELDS = (
    "format",
    "format_version",
    "model_type",
    "feature_spec_version",
    "feature_dim",
    "dtype",
    "threshold",
    "weights",
    "metadata",
)
_ALLOWED_TOP_LEVEL = set(BUNDLE_TOP_LEVEL_FIELDS)
_ALLOWED_WEIGHTS = {"kernel", "bias"}
_CREATED_BY_VALUES = {"training", "fedavg"}


def _is_number(value: object) -> bool:
    """True for real numbers, excluding booleans."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _finite_float32(value: object, field: str) -> float:
    """Validate one scalar, cast it to float32, reject non-finite values and -0.0."""
    if not _is_number(value):
        raise BundleValidationError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise BundleValidationError(f"{field} must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        cast = np.float32(number)
    if not np.isfinite(cast):
        raise BundleValidationError(f"{field} is outside the float32 range")
    if cast == 0:
        return 0.0
    return float(cast)


def _validate_kernel(kernel: object) -> list[float]:
    if isinstance(kernel, (str, bytes)) or not isinstance(kernel, Sequence):
        if not isinstance(kernel, np.ndarray):
            raise BundleValidationError("weights.kernel must be an array of 2048 numbers")
    if isinstance(kernel, np.ndarray):
        if kernel.ndim != 1:
            raise BundleValidationError("weights.kernel must be one-dimensional")
        items: Sequence[Any] = kernel.tolist()
    elif isinstance(kernel, Sequence) and not isinstance(kernel, (str, bytes)):
        items = kernel
    else:
        raise BundleValidationError("weights.kernel must be an array of 2048 numbers")

    if len(items) != FEATURE_DIM:
        raise BundleValidationError(
            f"weights.kernel must have length {FEATURE_DIM}, got {len(items)}"
        )
    normalized: list[float] = []
    for index, value in enumerate(items):
        normalized.append(_finite_float32(value, f"weights.kernel[{index}]"))
    return normalized


def _validate_json_safe(value: object, path: str) -> None:
    """Reject non-JSON-safe or non-finite values in free-form metadata."""
    if value is None or isinstance(value, (str, bool, np.bool_)):
        return
    if isinstance(value, (int, np.integer)):
        return
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise BundleValidationError(f"{path} must be finite")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json_safe(item, f"{path}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise BundleValidationError(f"{path} keys must be strings")
            _validate_json_safe(item, f"{path}.{key}")
        return
    raise BundleValidationError(f"{path} contains a non-JSON-serialisable value")


def _validate_metadata(metadata: object) -> dict[str, Any]:
    if not isinstance(metadata, Mapping):
        raise BundleValidationError("metadata must be an object")
    if "round" not in metadata:
        raise BundleValidationError("metadata.round is required")
    round_value = metadata["round"]
    if isinstance(round_value, bool) or not isinstance(round_value, (int, np.integer)):
        raise BundleValidationError("metadata.round must be a non-negative integer")
    if int(round_value) < 0:
        raise BundleValidationError("metadata.round must be a non-negative integer")
    if "created_by" not in metadata:
        raise BundleValidationError("metadata.created_by is required")
    created_by = metadata["created_by"]
    if not isinstance(created_by, str) or created_by not in _CREATED_BY_VALUES:
        raise BundleValidationError(
            "metadata.created_by must be 'training' or 'fedavg'"
        )
    notes = metadata.get("notes", "")
    if not isinstance(notes, str):
        raise BundleValidationError("metadata.notes must be a string when present")

    result: dict[str, Any] = {
        "round": int(round_value),
        "created_by": created_by,
        "notes": notes,
    }
    # Metadata is documented as free-form; preserve additional JSON-safe fields.
    for key, value in metadata.items():
        if key not in result:
            if not isinstance(key, str):
                raise BundleValidationError("metadata keys must be strings")
            _validate_json_safe(value, f"metadata.{key}")
            result[key] = value
    return result


def _validate_threshold(threshold: object) -> float:
    if not _is_number(threshold):
        raise BundleValidationError("threshold must be a number strictly between 0 and 1")
    number = float(threshold)
    if not math.isfinite(number) or not (0.0 < number < 1.0):
        raise BundleValidationError("threshold must be strictly between 0 and 1")
    return number


def validate_bundle(bundle: object) -> dict[str, Any]:
    """Validate ``bundle`` and return a normalized deep copy.

    Raises :class:`BundleValidationError` on the first contract violation.
    Unknown top-level fields and unknown ``weights`` fields are rejected.
    """
    if not isinstance(bundle, Mapping):
        raise BundleValidationError("Model bundle must be a JSON object")

    missing = [field for field in BUNDLE_TOP_LEVEL_FIELDS if field not in bundle]
    if missing:
        raise BundleValidationError(
            "Model bundle is missing required field(s): " + ", ".join(missing)
        )
    unknown = sorted(set(bundle.keys()) - _ALLOWED_TOP_LEVEL)
    if unknown:
        raise BundleValidationError(
            "Model bundle has unknown top-level field(s): " + ", ".join(map(str, unknown))
        )

    if bundle["format"] != FORMAT:
        raise BundleValidationError(f"Unsupported bundle format: {bundle['format']!r}")
    format_version = bundle["format_version"]
    if isinstance(format_version, bool) or not isinstance(format_version, (int, np.integer)):
        raise BundleValidationError("format_version must be an integer")
    if int(format_version) != FORMAT_VERSION:
        raise BundleValidationError(
            f"Unsupported bundle format_version: {format_version!r} (expected {FORMAT_VERSION})"
        )
    if bundle["model_type"] != MODEL_TYPE:
        raise BundleValidationError(f"Unsupported model_type: {bundle['model_type']!r}")
    if bundle["feature_spec_version"] != FEATURE_SPEC_VERSION:
        raise BundleValidationError(
            f"Unsupported feature_spec_version: {bundle['feature_spec_version']!r} "
            f"(expected {FEATURE_SPEC_VERSION!r})"
        )
    feature_dim = bundle["feature_dim"]
    if isinstance(feature_dim, bool) or not isinstance(feature_dim, (int, np.integer)):
        raise BundleValidationError("feature_dim must be an integer")
    if int(feature_dim) != FEATURE_DIM:
        raise BundleValidationError(
            f"Unsupported feature_dim: {feature_dim!r} (expected {FEATURE_DIM})"
        )
    if bundle["dtype"] != DTYPE:
        raise BundleValidationError(f"Unsupported dtype: {bundle['dtype']!r}")

    threshold = _validate_threshold(bundle["threshold"])

    weights = bundle["weights"]
    if not isinstance(weights, Mapping):
        raise BundleValidationError("weights must be an object")
    missing_weights = [key for key in ("kernel", "bias") if key not in weights]
    if missing_weights:
        raise BundleValidationError(
            "weights is missing required field(s): " + ", ".join(missing_weights)
        )
    unknown_weights = sorted(set(weights.keys()) - _ALLOWED_WEIGHTS)
    if unknown_weights:
        raise BundleValidationError(
            "weights has unknown field(s): " + ", ".join(map(str, unknown_weights))
        )
    # Serialisation/validation order is explicitly kernel first, then bias.
    kernel = _validate_kernel(weights["kernel"])
    bias = _finite_float32(weights["bias"], "weights.bias")
    metadata = _validate_metadata(bundle["metadata"])

    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "model_type": MODEL_TYPE,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "feature_dim": FEATURE_DIM,
        "dtype": DTYPE,
        "threshold": threshold,
        "weights": {"kernel": kernel, "bias": bias},
        "metadata": metadata,
    }


def build_bundle(
    kernel: Sequence[float] | np.ndarray,
    bias: float,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    round: int = 0,
    created_by: str = "training",
    notes: str = "",
) -> dict[str, Any]:
    """Build and validate a canonical bundle from kernel and bias values.

    ``kernel`` is cast to float32 and serialised in bucket order 0..2047 as
    ``weights.kernel`` first, followed by the scalar ``weights.bias``.
    """
    if isinstance(kernel, np.ndarray):
        if kernel.ndim == 2 and kernel.shape == (FEATURE_DIM, 1):
            kernel_values: Sequence[Any] = kernel.reshape(-1).tolist()
        elif kernel.ndim == 1:
            kernel_values = kernel.tolist()
        else:
            raise BundleValidationError(
                "kernel must have shape (2048,) or (2048, 1)"
            )
    else:
        kernel_values = kernel
    candidate = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "model_type": MODEL_TYPE,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "feature_dim": FEATURE_DIM,
        "dtype": DTYPE,
        "threshold": threshold,
        "weights": {"kernel": kernel_values, "bias": bias},
        "metadata": {
            "round": round,
            "created_by": created_by,
            "notes": notes,
        },
    }
    return validate_bundle(candidate)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant not allowed: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def parse_bundle_json(text: str) -> dict[str, Any]:
    """Parse JSON text strictly (no NaN/Infinity, no duplicate keys) and validate."""
    if not isinstance(text, str):
        raise BundleValidationError("Model bundle JSON must be text")
    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        raise BundleValidationError(f"Invalid model bundle JSON: {exc}") from exc
    return validate_bundle(parsed)


def load_bundle(path: str | Path) -> dict[str, Any]:
    """Read, parse and validate a canonical bundle JSON file."""
    bundle_path = Path(path)
    if not bundle_path.is_file():
        raise BundleValidationError(f"Model bundle not found: {bundle_path}")
    try:
        text = bundle_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BundleValidationError(f"Could not read model bundle: {exc}") from exc
    return parse_bundle_json(text)


def serialize_bundle(bundle: object) -> str:
    """Validate a bundle and return deterministic UTF-8 JSON text."""
    normalized = validate_bundle(bundle)
    return json.dumps(normalized, ensure_ascii=False, allow_nan=False, indent=1) + "\n"


def save_bundle(bundle: object, path: str | Path) -> Path:
    """Validate and write a canonical bundle JSON file (UTF-8, LF)."""
    normalized = validate_bundle(bundle)
    bundle_path = Path(path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(normalized, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    bundle_path.write_text(text, encoding="utf-8", newline="\n")
    return bundle_path


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def predict_probability(features: Sequence[float] | np.ndarray, bundle: object) -> float:
    """Return p(scam | features) for an already validated bundle.

    The dot product is accumulated in float64 in ascending bucket order and the
    logistic sigmoid is evaluated in float64.  This is the reference value the
    JavaScript/browser implementations are compared against (tolerance 1e-5).
    """
    normalized = validate_bundle(bundle)
    vector = np.asarray(features, dtype=np.float64)
    if vector.ndim != 1 or vector.shape[0] != FEATURE_DIM:
        raise BundleValidationError(f"features must be a vector of length {FEATURE_DIM}")
    if not np.all(np.isfinite(vector)):
        raise BundleValidationError("features must contain only finite numbers")
    kernel = np.asarray(normalized["weights"]["kernel"], dtype=np.float64)
    z = float(np.dot(vector, kernel)) + float(normalized["weights"]["bias"])
    return _sigmoid(z)


def predict_probability_matrix(features: np.ndarray, bundle: object) -> np.ndarray:
    """Vectorised reference p(scam | features) for a ``[n, 2048]`` matrix.

    Uses float64 accumulation and a stable sigmoid, matching
    :func:`predict_probability` row by row (up to floating-point summation
    order).  Returns a 1-D float64 array.
    """
    normalized = validate_bundle(bundle)
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_DIM:
        raise BundleValidationError(f"features must have shape [n, {FEATURE_DIM}]")
    if not np.all(np.isfinite(matrix)):
        raise BundleValidationError("features must contain only finite numbers")
    kernel = np.asarray(normalized["weights"]["kernel"], dtype=np.float64)
    bias = float(normalized["weights"]["bias"])
    z = matrix @ kernel + bias
    result = np.empty(z.shape[0], dtype=np.float64)
    positive = z >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    result[~positive] = exp_z / (1.0 + exp_z)
    return result


def classify_probability(probability: float, threshold: float) -> int:
    """Apply the decision rule: label 1 when ``probability >= threshold``."""
    if not (_is_number(probability) and math.isfinite(float(probability))):
        raise BundleValidationError("probability must be a finite number")
    if not (0.0 <= float(probability) <= 1.0):
        raise BundleValidationError("probability must be in [0, 1]")
    if not (_is_number(threshold) and 0.0 < float(threshold) < 1.0):
        raise BundleValidationError("threshold must be strictly between 0 and 1")
    return 1 if float(probability) >= float(threshold) else 0


def predict_text(text: str, bundle: object) -> tuple[float, int]:
    """Extract features locally from ``text`` and return ``(probability, label)``."""
    from .features import extract_features

    normalized = validate_bundle(bundle)
    features = extract_features(text)
    probability = predict_probability(features, normalized)
    label = classify_probability(probability, normalized["threshold"])
    return probability, label
