"""Shared label policy helpers for SMS spam/ham corpora.

These datasets label messages as ``ham`` or ``spam`` (and, for the Mendeley SMS
phishing dataset, ``smishing`` as well). Ordinary ``spam`` is not automatically a
scam, so it is never mapped to label 1 by the helpers in this module.

Policies for raw ``spam`` rows:

* ``exclude`` (default): leave ``spam`` unmapped so rows are excluded and
  reported as unmapped labels.
* ``negative``: explicitly map ``spam`` to 0 (non-scam) as an opt-in. This is
  still never mapped to 1.
"""
from __future__ import annotations

from collections.abc import Mapping

from ..errors import DataValidationError
from ..labels import build_label_map

SPAM_POLICIES: tuple[str, ...] = ("exclude", "negative")
AMBIGUOUS_SMS_LABELS: tuple[str, ...] = ("spam",)


def build_sms_label_map(
    spam_policy: str = "exclude",
    *,
    positive_overrides: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Build a label map for an SMS corpus with an explicit ``spam`` policy.

    ``positive_overrides`` may add source-specific positive labels (for example
    ``{"smishing": 1}`` for the Mendeley phishing dataset). Mapping ``spam`` to
    anything through ``positive_overrides`` is rejected; use ``spam_policy``.
    """
    if spam_policy not in SPAM_POLICIES:
        raise DataValidationError(
            f"spam_policy must be one of {SPAM_POLICIES}, got {spam_policy!r}"
        )
    overrides: dict[str, int] = {}
    for raw, label in (positive_overrides or {}).items():
        key = str(raw).strip().lower()
        if key in AMBIGUOUS_SMS_LABELS:
            raise DataValidationError(
                f"{raw!r} is an ambiguous spam label and cannot be mapped via positive_overrides; "
                "use spam_policy instead"
            )
        overrides[key] = label
    mapping = build_label_map(overrides)
    mapping.pop("spam", None)
    if spam_policy == "negative":
        mapping["spam"] = 0
    return mapping


def validate_spam_policy(spam_policy: str) -> str:
    if spam_policy not in SPAM_POLICIES:
        raise DataValidationError(
            f"spam_policy must be one of {SPAM_POLICIES}, got {spam_policy!r}"
        )
    return spam_policy


def spam_policy_notes(
    *,
    dataset_note: str,
    spam_policy: str,
    ambiguous_description: str = "ordinary spam is not automatically a scam",
) -> str:
    """Build a consistent explanation of the label policy for report metadata."""
    validate_spam_policy(spam_policy)
    if spam_policy == "exclude":
        policy_text = "spam rows are excluded by default."
    else:
        policy_text = "spam rows are explicitly mapped to 0 via spam_policy='negative'."
    return (
        f"{dataset_note} 'spam' is ambiguous ({ambiguous_description}) and is never "
        f"mapped to 1. {policy_text}"
    )
