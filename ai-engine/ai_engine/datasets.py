"""Phase 1 processed dataset loading and readiness verification.

Reads ``dataset/processed/<name>/{train,val,test}.csv`` produced by the
ingestion pipeline and verifies the invariants training relies on:

* all three split files exist and are non-empty;
* canonical columns are present and the split column matches the file;
* labels are only ``0`` / ``1`` and both classes are present in each split;
* messages are non-empty strings;
* record ids are unique;
* no duplicate messages (Phase 1 dedupe key) occur within or across splits;
* category/source provenance is retained;
* optional ``normalized.csv`` agrees with the concatenated splits.

Labels are source-provided and are not validated here; this module only checks
structural readiness.  Failure messages and summaries never include raw message
text.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .approval import sha256_file
from .cleaning import dedupe_key
from .errors import DataValidationError
from .schema import NORMALIZED_COLUMNS, SPLIT_NAMES


def read_processed_csv(path: str | Path) -> pd.DataFrame:
    """Read a Phase 1 CSV with all values kept as strings (empty cells stay '')."""
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
        engine="python",
    )


def _counts(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts().sort_index().items()}


def load_processed_splits(dataset_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load ``train``, ``val`` and ``test`` frames from a processed dataset folder."""
    directory = Path(dataset_dir)
    frames: dict[str, pd.DataFrame] = {}
    for split in SPLIT_NAMES:
        path = directory / f"{split}.csv"
        if not path.is_file():
            raise DataValidationError(f"Processed split file not found: {path}")
        frames[split] = read_processed_csv(path)
    return frames


def verify_processed_dataset(dataset_dir: str | Path) -> dict[str, Any]:
    """Validate a processed dataset folder and return a counts-only summary.

    Raises :class:`DataValidationError` listing every detected problem.  The
    summary never contains raw messages.
    """
    directory = Path(dataset_dir)
    issues: list[str] = []
    if not directory.is_dir():
        raise DataValidationError(f"Processed dataset directory not found: {directory}")

    quality_path = directory / "quality_report.json"
    if not quality_path.is_file():
        issues.append("quality_report.json is missing")

    summary_splits: dict[str, Any] = {}
    seen_record_ids: dict[str, str] = {}
    seen_datakeys: dict[str, str] = {}
    all_frames: dict[str, pd.DataFrame] = {}

    for split in SPLIT_NAMES:
        path = directory / f"{split}.csv"
        if not path.is_file():
            issues.append(f"{split}.csv is missing")
            continue
        frame = read_processed_csv(path)
        all_frames[split] = frame

        columns = list(frame.columns)
        if columns != list(NORMALIZED_COLUMNS):
            missing = [c for c in NORMALIZED_COLUMNS if c not in columns]
            extra = [c for c in columns if c not in NORMALIZED_COLUMNS]
            issues.append(
                f"{split}.csv columns do not match canonical schema "
                f"(missing={missing}, extra={extra})"
            )
        if frame.empty:
            issues.append(f"{split}.csv is empty")
            summary_splits[split] = {
                "file": path.name,
                "sha256": sha256_file(path),
                "rows": 0,
                "label_counts": {},
            }
            continue

        required_present = all(column in frame.columns for column in NORMALIZED_COLUMNS)
        if not required_present:
            summary_splits[split] = {
                "file": path.name,
                "sha256": sha256_file(path),
                "rows": int(len(frame)),
                "columns_error": True,
            }
            continue

        labels = frame["label"].astype(str)
        bad_labels = sorted(set(labels) - {"0", "1"})
        if bad_labels:
            issues.append(f"{split}.csv has labels other than 0/1: {bad_labels[:10]}")
        label_counts = _counts(labels)
        for expected in ("0", "1"):
            if label_counts.get(expected, 0) == 0:
                issues.append(f"{split}.csv has no rows with label {expected}")

        messages = frame["message"]
        non_string_messages = int((messages.map(type) != str).sum())
        empty_messages = int((messages.str.strip() == "").sum())
        if non_string_messages:
            issues.append(f"{split}.csv has {non_string_messages} non-string message value(s)")
        if empty_messages:
            issues.append(f"{split}.csv has {empty_messages} empty message(s)")

        record_ids = frame["record_id"]
        if int((record_ids.str.strip() == "").sum()):
            issues.append(f"{split}.csv has empty record_id value(s)")
        duplicated_ids = int(record_ids.duplicated(keep=False).sum())
        if duplicated_ids:
            issues.append(f"{split}.csv has {duplicated_ids} row(s) with duplicated record_id")
        for rid in record_ids:
            if rid in seen_record_ids:
                issues.append(
                    f"record_id {rid!r} appears in both {seen_record_ids[rid]} and {split}"
                )
            else:
                seen_record_ids[rid] = split

        if not (frame["split"].astype(str) == split).all():
            issues.append(f"{split}.csv has rows whose split column is not {split!r}")

        categories = frame["category"].astype(str).str.strip()
        if int((categories == "").sum()):
            issues.append(f"{split}.csv has {int((categories == '').sum())} empty category value(s)")
        sources = frame["source"].astype(str).str.strip()
        if int((sources == "").sum()):
            issues.append(f"{split}.csv has {int((sources == '').sum())} empty source value(s)")

        keys = messages.map(dedupe_key)
        within_duplicates = int(keys.duplicated(keep=False).sum())
        if within_duplicates:
            issues.append(
                f"{split}.csv has {within_duplicates} row(s) sharing an exact duplicate message key"
            )
        for key in keys:
            if key in seen_datakeys and seen_datakeys[key] != split:
                issues.append(
                    f"duplicate message leakage between {seen_datakeys[key]} and {split}"
                )
                break
            seen_datakeys.setdefault(key, split)

        rows = int(len(frame))
        positives = int(label_counts.get("1", 0))
        summary_splits[split] = {
            "file": path.name,
            "sha256": sha256_file(path),
            "rows": rows,
            "label_counts": label_counts,
            "positive_rate": round(positives / rows, 6) if rows else 0.0,
            "category_counts": _counts(categories),
            "source_counts": _counts(sources),
        }

    # Check normalized.csv consistency when present.
    normalized_path = directory / "normalized.csv"
    if normalized_path.is_file() and all_frames:
        normalized = read_processed_csv(normalized_path)
        combined_ids = set()
        for frame in all_frames.values():
            if "record_id" in frame.columns:
                combined_ids.update(frame["record_id"].astype(str))
        normalized_ids = set(normalized["record_id"].astype(str)) if "record_id" in normalized.columns else set()
        if int(len(normalized)) != sum(int(len(frame)) for frame in all_frames.values()):
            issues.append(
                "normalized.csv row count does not equal the sum of train/val/test rows"
            )
        if normalized_ids != combined_ids:
            issues.append("normalized.csv record_ids do not match the union of split record_ids")
    elif not normalized_path.is_file():
        issues.append("normalized.csv is missing")

    if issues:
        joined = "; ".join(dict.fromkeys(issues))
        raise DataValidationError(f"Processed dataset {directory} failed verification: {joined}")

    total_rows = sum(item["rows"] for item in summary_splits.values())
    total_label_counts = {"0": 0, "1": 0}
    for item in summary_splits.values():
        for label, count in item["label_counts"].items():
            total_label_counts[label] = total_label_counts.get(label, 0) + count
    total_categories: dict[str, int] = {}
    total_sources: dict[str, int] = {}
    for item in summary_splits.values():
        for key, value in item.get("category_counts", {}).items():
            total_categories[key] = total_categories.get(key, 0) + value
        for key, value in item.get("source_counts", {}).items():
            total_sources[key] = total_sources.get(key, 0) + value
    total_positives = total_label_counts.get("1", 0)
    return {
        "dataset_dir": str(directory),
        "quality_report_sha256": sha256_file(quality_path),
        "splits": summary_splits,
        "total_rows": total_rows,
        "label_counts": total_label_counts,
        "positive_rate": round(total_positives / total_rows, 6) if total_rows else 0.0,
        "category_counts": total_categories,
        "source_counts": total_sources,
        "duplicate_leakage": False,
        "checks_passed": True,
    }
