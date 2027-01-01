"""Dataset review approval gate for Phase 2 model training.

``docs/model_spec.md`` requires the Phase 1 dataset review to be accepted by
the team before training starts.  The recorded approval lives in
``docs/dataset_approval.json``.  It must contain:

* ``"approved": true`` (boolean),
* non-empty ``approved_by`` and ``approved_at`` strings,
* ``dataset`` pointing at the processed dataset being trained on,
* ``quality_report_sha256`` matching that dataset's ``quality_report.json`` so
  that an approval cannot silently carry over to a regenerated/changed dataset.

Any missing, incomplete, unapproved or stale record raises
:class:`DatasetApprovalError`; there is no silent override.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .errors import DatasetApprovalError

APPROVAL_SCHEMA = "hoaxprotekt.dataset-approval-v1"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_APPROVAL_PATH = PROJECT_ROOT / "docs" / "dataset_approval.json"


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_approval_record(path: str | Path = DEFAULT_APPROVAL_PATH) -> dict[str, Any]:
    """Read the approval JSON file without asserting that approval was granted."""
    approval_path = Path(path)
    if not approval_path.is_file():
        raise DatasetApprovalError(f"Dataset approval record not found: {approval_path}")
    try:
        record = json.loads(approval_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetApprovalError(f"Could not parse dataset approval record: {exc}") from exc
    if not isinstance(record, dict):
        raise DatasetApprovalError("Dataset approval record must be a JSON object")
    return record


def require_dataset_approval(
    dataset_dir: str | Path,
    approval_path: str | Path = DEFAULT_APPROVAL_PATH,
) -> dict[str, Any]:
    """Return the approval record or raise :class:`DatasetApprovalError`."""
    record = read_approval_record(approval_path)

    if record.get("schema") != APPROVAL_SCHEMA:
        raise DatasetApprovalError(
            f"Dataset approval record has unsupported schema {record.get('schema')!r}"
        )
    if record.get("approved") is not True:
        raise DatasetApprovalError(
            "Dataset approval has not been recorded: 'approved' is not true in "
            f"{Path(approval_path)}. Training is blocked until the team accepts the "
            "Phase 1 dataset review and records approved=true with approved_by and "
            "approved_at."
        )
    approved_by = record.get("approved_by")
    approved_at = record.get("approved_at")
    if not isinstance(approved_by, str) or not approved_by.strip():
        raise DatasetApprovalError("Dataset approval record is missing a non-empty approved_by")
    if not isinstance(approved_at, str) or not approved_at.strip():
        raise DatasetApprovalError("Dataset approval record is missing a non-empty approved_at")
    if record.get("revoked") is True:
        raise DatasetApprovalError("Dataset approval has been revoked; training is blocked")

    approved_dataset = record.get("dataset")
    if not isinstance(approved_dataset, str) or not approved_dataset.strip():
        raise DatasetApprovalError("Dataset approval record is missing the dataset path")
    resolved_dataset = Path(dataset_dir).resolve()
    candidate = Path(approved_dataset)
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    else:
        candidate = candidate.resolve()
    if candidate != resolved_dataset:
        raise DatasetApprovalError(
            f"Dataset approval is for {approved_dataset!r}, not for {resolved_dataset}"
        )

    quality_path = resolved_dataset / "quality_report.json"
    if not quality_path.is_file():
        raise DatasetApprovalError(f"Dataset quality report not found: {quality_path}")
    expected_hash = record.get("quality_report_sha256")
    actual_hash = sha256_file(quality_path)
    if not isinstance(expected_hash, str) or expected_hash.lower() != actual_hash:
        raise DatasetApprovalError(
            "Dataset approval does not match the current dataset quality report "
            f"(approved sha256={expected_hash!r}, current sha256={actual_hash!r}); "
            "the dataset must be re-reviewed and approved again."
        )
    return record


def approval_status(
    dataset_dir: str | Path,
    approval_path: str | Path = DEFAULT_APPROVAL_PATH,
) -> dict[str, Any]:
    """Return a non-raising status summary for reports and dashboards."""
    path = Path(approval_path)
    try:
        record = read_approval_record(path)
        require_dataset_approval(dataset_dir, path)
        return {
            "recorded": True,
            "approved": True,
            "approval_file": str(path),
            "approved_by": record.get("approved_by"),
            "approved_at": record.get("approved_at"),
            "reason": "Dataset approval is recorded and matches the current quality report.",
        }
    except DatasetApprovalError as exc:
        approved_flag = False
        recorded = False
        try:
            record = read_approval_record(path)
            recorded = True
            approved_flag = record.get("approved") is True
        except DatasetApprovalError:
            pass
        return {
            "recorded": recorded,
            "approved": False,
            "approval_file": str(path),
            "approved_by": record.get("approved_by") if recorded else None,
            "approved_at": record.get("approved_at") if recorded else None,
            "reason": str(exc),
        }
