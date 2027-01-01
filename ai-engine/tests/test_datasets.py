"""Tests for Phase 1 processed dataset readiness verification."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ai_engine.datasets import (
    load_processed_splits,
    read_processed_csv,
    verify_processed_dataset,
)
from ai_engine.errors import DataValidationError
from ai_engine.schema import NORMALIZED_COLUMNS, SPLIT_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_MERGED = PROJECT_ROOT / "dataset" / "processed" / "merged"


def _row(split: str, index: int, label: int, message: str | None = None, **overrides) -> dict:
    record = {
        "record_id": f"{split}_{index:04d}",
        "message": message if message is not None else f"synthetic {split} message number {index}",
        "label": str(label),
        "category": "job_posting" if index % 2 == 0 else "sms",
        "source": "fake_jobs" if index % 2 == 0 else "uci_sms",
        "source_id": f"{split}:{index}",
        "raw_label": "scam" if label == 1 else "legit",
        "source_file": "synthetic.csv",
        "split": split,
    }
    record.update(overrides)
    return record


def _build_processed_dataset(root: Path, rows_per_split: int = 6) -> Path:
    """Create a tiny processed dataset folder with all seven files."""

    dataset_dir = root / "processed" / "synthetic"
    dataset_dir.mkdir(parents=True)
    frames = {}
    for split in SPLIT_NAMES:
        rows = [
            _row(split, index, 1 if index < rows_per_split // 2 else 0)
            for index in range(rows_per_split)
        ]
        frame = pd.DataFrame(rows, columns=list(NORMALIZED_COLUMNS))
        frame.to_csv(dataset_dir / f"{split}.csv", index=False, lineterminator="\n")
        frames[split] = frame
    combined = pd.concat(list(frames.values()), ignore_index=True)
    combined.to_csv(dataset_dir / "normalized.csv", index=False, lineterminator="\n")
    (dataset_dir / "quality_report.json").write_text(
        json.dumps({"dataset_name": "synthetic", "splits": {"train": {"rows": rows_per_split}}})
        + "\n",
        encoding="utf-8",
    )
    return dataset_dir


def _rewrite(dataset_dir: Path, split: str, frame: pd.DataFrame) -> None:
    frame.to_csv(dataset_dir / f"{split}.csv", index=False, lineterminator="\n")


def _refresh_normalized(dataset_dir: Path) -> None:
    frames = [read_processed_csv(dataset_dir / f"{split}.csv") for split in SPLIT_NAMES]
    pd.concat(frames, ignore_index=True).to_csv(
        dataset_dir / "normalized.csv", index=False, lineterminator="\n"
    )


def test_valid_synthetic_dataset_passes_with_counts(tmp_path: Path) -> None:
    dataset_dir = _build_processed_dataset(tmp_path)
    summary = verify_processed_dataset(dataset_dir)
    assert summary["checks_passed"] is True
    assert summary["duplicate_leakage"] is False
    assert summary["total_rows"] == 18
    assert summary["label_counts"] == {"0": 9, "1": 9}
    assert summary["positive_rate"] == 0.5
    for split in SPLIT_NAMES:
        info = summary["splits"][split]
        assert info["rows"] == 6
        assert info["label_counts"] == {"0": 3, "1": 3}
        assert sum(info["category_counts"].values()) == 6
        assert sum(info["source_counts"].values()) == 6
        assert len(info["sha256"]) == 64
    assert summary["dataset_dir"] == str(dataset_dir)
    assert len(summary["quality_report_sha256"]) == 64


def test_load_processed_splits_keeps_values_as_strings(tmp_path: Path) -> None:
    dataset_dir = _build_processed_dataset(tmp_path)
    frames = load_processed_splits(dataset_dir)
    assert list(frames) == ["train", "val", "test"]
    for split, frame in frames.items():
        assert list(frame.columns) == list(NORMALIZED_COLUMNS)
        assert frame["label"].map(type).eq(str).all()
        assert (frame["split"] == split).all()
    missing = tmp_path / "absent"
    with pytest.raises(DataValidationError, match="not found"):
        load_processed_splits(missing)


def test_cross_split_duplicate_message_is_rejected(tmp_path: Path) -> None:
    dataset_dir = _build_processed_dataset(tmp_path)
    val = read_processed_csv(dataset_dir / "val.csv")
    # Same dedupe key as train row 0, with extra whitespace (trim + collapse).
    val.loc[0, "message"] = "  synthetic   train message number 0  "
    _rewrite(dataset_dir, "val", val)
    _refresh_normalized(dataset_dir)
    with pytest.raises(DataValidationError, match="duplicate message leakage"):
        verify_processed_dataset(dataset_dir)


def test_duplicate_within_split_is_rejected(tmp_path: Path) -> None:
    dataset_dir = _build_processed_dataset(tmp_path)
    train = read_processed_csv(dataset_dir / "train.csv")
    train.loc[1, "message"] = train.loc[0, "message"]
    _rewrite(dataset_dir, "train", train)
    _refresh_normalized(dataset_dir)
    with pytest.raises(DataValidationError, match="exact duplicate message key"):
        verify_processed_dataset(dataset_dir)


def test_duplicate_record_id_is_rejected(tmp_path: Path) -> None:
    dataset_dir = _build_processed_dataset(tmp_path)
    train = read_processed_csv(dataset_dir / "train.csv")
    train.loc[1, "record_id"] = train.loc[0, "record_id"]
    _rewrite(dataset_dir, "train", train)
    with pytest.raises(DataValidationError, match="duplicated record_id"):
        verify_processed_dataset(dataset_dir)
    # Cross-split record id reuse is also rejected.
    dataset_dir2 = _build_processed_dataset(tmp_path / "other")
    val = read_processed_csv(dataset_dir2 / "val.csv")
    train0 = read_processed_csv(dataset_dir2 / "train.csv")
    val.loc[0, "record_id"] = train0.loc[0, "record_id"]
    _rewrite(dataset_dir2, "val", val)
    _refresh_normalized(dataset_dir2)
    with pytest.raises(DataValidationError, match="appears in both"):
        verify_processed_dataset(dataset_dir2)


def test_invalid_labels_and_missing_class_are_rejected(tmp_path: Path) -> None:
    dataset_dir = _build_processed_dataset(tmp_path)
    val = read_processed_csv(dataset_dir / "val.csv")
    val.loc[0, "label"] = "2"
    val.loc[1, "label"] = "scam"
    _rewrite(dataset_dir, "val", val)
    _refresh_normalized(dataset_dir)
    with pytest.raises(DataValidationError, match="labels other than 0/1"):
        verify_processed_dataset(dataset_dir)

    dataset_dir2 = _build_processed_dataset(tmp_path / "second")
    test = read_processed_csv(dataset_dir2 / "test.csv")
    test["label"] = "0"
    _rewrite(dataset_dir2, "test", test)
    _refresh_normalized(dataset_dir2)
    with pytest.raises(DataValidationError, match="no rows with label 1"):
        verify_processed_dataset(dataset_dir2)


def test_empty_or_whitespace_message_is_rejected(tmp_path: Path) -> None:
    dataset_dir = _build_processed_dataset(tmp_path)
    train = read_processed_csv(dataset_dir / "train.csv")
    train.loc[0, "message"] = "   "
    _rewrite(dataset_dir, "train", train)
    _refresh_normalized(dataset_dir)
    with pytest.raises(DataValidationError, match="empty message"):
        verify_processed_dataset(dataset_dir)


def test_missing_file_columns_and_wrong_split_are_rejected(tmp_path: Path) -> None:
    dataset_dir = _build_processed_dataset(tmp_path / "a")
    (dataset_dir / "val.csv").unlink()
    with pytest.raises(DataValidationError, match="val.csv is missing"):
        verify_processed_dataset(dataset_dir)

    dataset_dir = _build_processed_dataset(tmp_path / "b")
    train = read_processed_csv(dataset_dir / "train.csv")
    train = train.drop(columns=["category"])
    _rewrite(dataset_dir, "train", train)
    _refresh_normalized(dataset_dir)
    with pytest.raises(DataValidationError, match="canonical schema"):
        verify_processed_dataset(dataset_dir)

    dataset_dir = _build_processed_dataset(tmp_path / "c")
    train = read_processed_csv(dataset_dir / "train.csv")
    train.loc[0, "split"] = "test"
    _rewrite(dataset_dir, "train", train)
    _refresh_normalized(dataset_dir)
    with pytest.raises(DataValidationError, match="split column is not 'train'"):
        verify_processed_dataset(dataset_dir)


def test_missing_quality_report_and_normalized_mismatch_are_rejected(tmp_path: Path) -> None:
    dataset_dir = _build_processed_dataset(tmp_path / "a")
    (dataset_dir / "quality_report.json").unlink()
    with pytest.raises(DataValidationError, match="quality_report.json is missing"):
        verify_processed_dataset(dataset_dir)
    with pytest.raises(DataValidationError, match="dataset directory not found"):
        verify_processed_dataset(tmp_path / "absent")

    dataset_dir = _build_processed_dataset(tmp_path / "b")
    normalized = read_processed_csv(dataset_dir / "normalized.csv")
    normalized.iloc[:-1].to_csv(dataset_dir / "normalized.csv", index=False, lineterminator="\n")
    with pytest.raises(DataValidationError, match="normalized.csv row count"):
        verify_processed_dataset(dataset_dir)


def test_error_messages_do_not_leak_message_text(tmp_path: Path) -> None:
    dataset_dir = _build_processed_dataset(tmp_path)
    secret = "PRIVATE_MESSAGE_TEXT_SHOULD_NOT_APPEAR_IN_ERRORS"
    train = read_processed_csv(dataset_dir / "train.csv")
    train.loc[0, "message"] = secret
    train.loc[1, "message"] = f"{secret}   duplicate"
    # Force dedupe collision between the two messages via whitespace collapse:
    train.loc[1, "message"] = secret + "   "
    _rewrite(dataset_dir, "train", train)
    _refresh_normalized(dataset_dir)
    with pytest.raises(DataValidationError) as excinfo:
        verify_processed_dataset(dataset_dir)
    assert secret not in str(excinfo.value)


def test_real_merged_dataset_readiness_when_present() -> None:
    """Local integration check against the git-ignored processed merged dataset."""
    if not (REAL_MERGED / "train.csv").is_file():
        pytest.skip("processed merged dataset not generated in this checkout")
    summary = verify_processed_dataset(REAL_MERGED)
    assert summary["checks_passed"] is True
    assert summary["duplicate_leakage"] is False
    assert summary["total_rows"] == 22809
    assert summary["label_counts"] == {"0": 21534, "1": 1275}
    assert summary["splits"]["train"]["rows"] == 15966
    assert summary["splits"]["val"]["rows"] == 3421
    assert summary["splits"]["test"]["rows"] == 3422
    assert summary["splits"]["train"]["label_counts"] == {"0": 15074, "1": 892}
    assert summary["splits"]["val"]["label_counts"] == {"0": 3230, "1": 191}
    assert summary["splits"]["test"]["label_counts"] == {"0": 3230, "1": 192}
    assert summary["category_counts"] == {"job_posting": 15879, "sms": 6930}
    assert summary["quality_report_sha256"] == (
        "1088cb136e2056536a7658e832d530f78df2d792bacce018473acd86ba639ccb"
    )
