"""Tests for the Phase 2 dataset-review approval gate."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from ai_engine.approval import (
    APPROVAL_SCHEMA,
    approval_status,
    read_approval_record,
    require_dataset_approval,
    sha256_file,
)
from ai_engine.errors import DatasetApprovalError


def _make_dataset(tmp_path: Path) -> tuple[Path, str]:
    dataset_dir = tmp_path / "processed" / "merged"
    dataset_dir.mkdir(parents=True)
    report = dataset_dir / "quality_report.json"
    report.write_text('{"dataset_name": "merged"}\n', encoding="utf-8")
    return dataset_dir, sha256_file(report)


def _approval_record(dataset_dir: Path, digest: str) -> dict:
    return {
        "schema": APPROVAL_SCHEMA,
        "approved": True,
        "approved_by": "Team Reviewer",
        "approved_at": "2026-12-31T12:00:00Z",
        "revoked": False,
        "dataset": str(dataset_dir),
        "quality_report_sha256": digest,
        "scope": "phase 1 dataset review",
    }


def _write(path: Path, record: object) -> Path:
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_no_approval_record_found_blocks(tmp_path: Path) -> None:
    dataset_dir, _ = _make_dataset(tmp_path)
    with pytest.raises(DatasetApprovalError, match="not found"):
        require_dataset_approval(dataset_dir, tmp_path / "missing.json")


def test_default_template_exists_and_is_consistent(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    default_path = root / "docs" / "dataset_approval.json"
    assert default_path.is_file(), "docs/dataset_approval.json template must exist"
    record = read_approval_record(default_path)
    assert record["schema"] == APPROVAL_SCHEMA
    assert record["dataset"] == "dataset/processed/merged"
    assert len(record["quality_report_sha256"]) == 64
    # The recorded template must never be silently approved by these tests.
    status = approval_status(root / record["dataset"], default_path)
    assert status["recorded"] is True
    assert status["approved"] is (record["approved"] is True)


def test_unapproved_record_blocks_with_clear_reason(tmp_path: Path) -> None:
    dataset_dir, digest = _make_dataset(tmp_path)
    record = _approval_record(dataset_dir, digest)
    record["approved"] = False
    record["approved_by"] = None
    record["approved_at"] = None
    path = _write(tmp_path / "approval.json", record)
    with pytest.raises(DatasetApprovalError, match="not been recorded"):
        require_dataset_approval(dataset_dir, path)
    status = approval_status(dataset_dir, path)
    assert status["recorded"] is True
    assert status["approved"] is False
    assert status["approved_by"] is None
    assert "not been recorded" in status["reason"]


def test_approved_true_with_required_fields_passes(tmp_path: Path) -> None:
    dataset_dir, digest = _make_dataset(tmp_path)
    path = _write(tmp_path / "approval.json", _approval_record(dataset_dir, digest))
    record = require_dataset_approval(dataset_dir, path)
    assert record["approved"] is True
    status = approval_status(dataset_dir, path)
    assert status["approved"] is True
    assert status["approved_by"] == "Team Reviewer"


def test_relative_dataset_path_is_resolved_against_project_root(tmp_path: Path, monkeypatch) -> None:
    from ai_engine import approval as approval_module

    project_root = tmp_path / "project"
    dataset_dir = project_root / "dataset" / "processed" / "merged"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "quality_report.json").write_text("{}\n", encoding="utf-8")
    digest = sha256_file(dataset_dir / "quality_report.json")
    record = _approval_record(dataset_dir, digest)
    record["dataset"] = "dataset/processed/merged"
    path = _write(tmp_path / "approval.json", record)
    monkeypatch.setattr(approval_module, "PROJECT_ROOT", project_root)
    assert require_dataset_approval(dataset_dir, path)["approved"] is True


@pytest.mark.parametrize(
    ("field", "value", "pattern"),
    [
        ("approved", "true", "not been recorded"),
        ("approved", 1, "not been recorded"),
        ("approved", None, "not been recorded"),
        ("schema", "other-schema", "unsupported schema"),
        ("approved_by", "", "approved_by"),
        ("approved_by", None, "approved_by"),
        ("approved_at", "   ", "approved_at"),
        ("approved_at", None, "approved_at"),
        ("revoked", True, "revoked"),
        ("dataset", "dataset/processed/other", "not for"),
        ("dataset", "", "dataset path"),
        ("quality_report_sha256", "0" * 64, "does not match"),
        ("quality_report_sha256", None, "does not match"),
    ],
)
def test_invalid_approval_record_blocks(tmp_path: Path, field, value, pattern) -> None:
    dataset_dir, digest = _make_dataset(tmp_path)
    record = _approval_record(dataset_dir, digest)
    record[field] = value
    path = _write(tmp_path / "approval.json", record)
    with pytest.raises(DatasetApprovalError, match=pattern):
        require_dataset_approval(dataset_dir, path)


def test_stale_hash_blocks_after_dataset_changes(tmp_path: Path) -> None:
    dataset_dir, digest = _make_dataset(tmp_path)
    path = _write(tmp_path / "approval.json", _approval_record(dataset_dir, digest))
    assert require_dataset_approval(dataset_dir, path)["approved"] is True
    # Dataset quality report changed after approval: approval is stale.
    (dataset_dir / "quality_report.json").write_text('{"changed": true}\n', encoding="utf-8")
    with pytest.raises(DatasetApprovalError, match="does not match"):
        require_dataset_approval(dataset_dir, path)
    status = approval_status(dataset_dir, path)
    assert status["recorded"] is True
    assert status["approved"] is False


def test_quality_report_case_insensitive_hash_and_missing_report(tmp_path: Path) -> None:
    dataset_dir, digest = _make_dataset(tmp_path)
    record = _approval_record(dataset_dir, digest.upper())
    path = _write(tmp_path / "approval.json", record)
    assert require_dataset_approval(dataset_dir, path)["approved"] is True

    (dataset_dir / "quality_report.json").unlink()
    with pytest.raises(DatasetApprovalError, match="quality report not found"):
        require_dataset_approval(dataset_dir, path)


def test_malformed_approval_files_raise_approval_error(tmp_path: Path) -> None:
    dataset_dir, _ = _make_dataset(tmp_path)
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetApprovalError, match="Could not parse"):
        require_dataset_approval(dataset_dir, bad_json)
    array = _write(tmp_path / "array.json", [])
    with pytest.raises(DatasetApprovalError, match="JSON object"):
        require_dataset_approval(dataset_dir, array)
    status = approval_status(dataset_dir, tmp_path / "absent.json")
    assert status["recorded"] is False and status["approved"] is False


def test_require_approval_never_mutates_record(tmp_path: Path) -> None:
    dataset_dir, digest = _make_dataset(tmp_path)
    record = _approval_record(dataset_dir, digest)
    path = _write(tmp_path / "approval.json", record)
    before = copy.deepcopy(record)
    require_dataset_approval(dataset_dir, path)
    assert json.loads(path.read_text(encoding="utf-8")) == before
    assert hashlib.sha256(path.read_bytes()).hexdigest() == hashlib.sha256(
        json.dumps(before).encode("utf-8")
    ).hexdigest()
