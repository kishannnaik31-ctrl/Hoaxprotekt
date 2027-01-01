"""Label normalisation for binary scam classification.

Class semantics
---------------
* ``1`` -> scam / fraudulent / fake opportunity (positive class)
* ``0`` -> legitimate / non-scam (negative class)

Dataset rule
------------
``spam`` is deliberately **not** mapped by default. Ordinary spam advertising
is not necessarily a scam. Adapters must apply an explicit, documented policy
before such ambiguous labels are used.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from .errors import DataValidationError

POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0

# Explicit alias sets. Raw labels are compared after strip() + lower().
DEFAULT_LABEL_ALIASES: dict[str, int] = {
    # positive (scam / fraudulent / fake)
    "1": 1,
    "1.0": 1,
    "scam": 1,
    "fraud": 1,
    "fraudulent": 1,
    "fake": 1,
    "phishing": 1,
    # negative (legitimate / non-scam)
    "0": 0,
    "0.0": 0,
    "legit": 0,
    "legitimate": 0,
    "ham": 0,
    "benign": 0,
    "safe": 0,
    "real": 0,
    "genuine": 0,
    "non_scam": 0,
    "non-scam": 0,
    "not_scam": 0,
}

# Labels that are intentionally ambiguous for scam detection. They are never
# present in DEFAULT_LABEL_ALIASES and require an explicit policy/override.
AMBIGUOUS_LABELS: tuple[str, ...] = ("spam",)


def normalize_raw_label(value: object) -> str:
    """Return the stripped string form of a raw label (``""`` when missing)."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def label_key(value: object) -> str:
    """Case-insensitive lookup key for a raw label (``""`` when missing)."""
    return normalize_raw_label(value).lower()


def _validate_binary_label(value: object, *, context: str) -> int:
    if isinstance(value, bool) or value not in (0, 1):
        raise DataValidationError(f"{context}: label must be 0 or 1, got {value!r}")
    return int(value)


def build_label_map(
    overrides: Mapping[str, object] | None = None,
    *,
    include_defaults: bool = True,
) -> dict[str, int]:
    """Build a raw-label -> binary-label mapping.

    Explicit overrides are applied after the defaults and always win. Keys are
    compared case-insensitively with surrounding whitespace stripped. Values
    must be ``0`` or ``1``.
    """
    mapping: dict[str, int] = dict(DEFAULT_LABEL_ALIASES) if include_defaults else {}
    for raw, label in (overrides or {}).items():
        key = label_key(raw)
        if not key:
            raise DataValidationError("Label override keys must be non-empty")
        mapping[key] = _validate_binary_label(label, context=f"Label override for {raw!r}")
    return mapping


def parse_label_overrides(items: Iterable[str] | None) -> dict[str, int]:
    """Parse CLI-style overrides such as ``["spam=0,foo=1"]``."""
    overrides: dict[str, int] = {}
    for item in items or []:
        for part in str(item).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise DataValidationError(
                    f"Invalid --label-map entry {part!r}; expected RAW=0 or RAW=1"
                )
            raw, _, raw_value = part.partition("=")
            key = label_key(raw)
            if not key:
                raise DataValidationError(
                    f"Invalid --label-map entry {part!r}; raw label is empty"
                )
            value_text = raw_value.strip()
            if value_text not in {"0", "1"}:
                raise DataValidationError(
                    f"Invalid --label-map entry {part!r}; value must be 0 or 1"
                )
            value = int(value_text)
            if key in overrides and overrides[key] != value:
                raise DataValidationError(f"Conflicting --label-map values for {key!r}")
            overrides[key] = value
    return overrides
