"""Cleaning, label normalisation, de-duplication and provenance for ingested rows.

Order of operations (per raw row)
---------------------------------
1. Trim the message; empty messages are excluded (``empty_message``).
2. Normalise the raw label through the adapter's label map. Missing labels are
   excluded (``missing_label``); unmapped labels are excluded
   (``unmapped_label``) and counted by raw label value.
3. Exact duplicate messages among label-valid rows are excluded
   (``duplicate_message``). Duplicate key = message with surrounding whitespace
   trimmed and internal whitespace runs collapsed, case-sensitive. The first
   occurrence is kept; label conflicts are counted and reported.

Nothing is silently dropped: every excluded row is returned in ``excluded``
with its provenance and a reason.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import pandas as pd

from .errors import DataValidationError
from .labels import label_key, normalize_raw_label
from .schema import (
    DEFAULT_CATEGORY,
    EXCLUDED_COLUMNS,
    NORMALIZED_VALUE_COLUMNS,
    RAW_COLUMNS,
)

EXCLUSION_REASONS: tuple[str, ...] = (
    "empty_message",
    "missing_label",
    "unmapped_label",
    "duplicate_message",
)


def normalize_category(value: object) -> str:
    """Return a lower-cased, whitespace-collapsed category (or ``uncategorized``)."""
    if value is None:
        return DEFAULT_CATEGORY
    text = " ".join(str(value).split()).lower()
    return text or DEFAULT_CATEGORY


def dedupe_key(message: str) -> str:
    """Duplicate key: trimmed message with internal whitespace runs collapsed."""
    return " ".join(message.split())


def make_record_id(source: str, source_id: str, message: str) -> str:
    """Deterministic 16-hex-char identifier for a provenance triple."""
    payload = f"{source}\x1f{source_id}\x1f{dedupe_key(message)}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass
class CleaningResult:
    clean: pd.DataFrame
    excluded: pd.DataFrame
    stats: dict[str, Any]


def clean_records(raw: pd.DataFrame, label_map: Mapping[str, int]) -> CleaningResult:
    """Normalise labels, remove empty rows/exact duplicates and preserve provenance."""
    missing = [col for col in RAW_COLUMNS if col not in raw.columns]
    if missing:
        raise DataValidationError(
            f"Adapter output is missing required raw columns: {missing}"
        )
    if not isinstance(label_map, Mapping) or not label_map:
        raise DataValidationError("label_map must be a non-empty mapping of raw labels to 0/1")

    clean_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    excluded_counts = {reason: 0 for reason in EXCLUSION_REASONS}
    unmapped_labels: dict[str, int] = {}
    conflicts = 0
    missing_category_rows = sum(
        1 for value in raw["category"].tolist() if not str(value).strip()
    )

    def exclude(base: dict[str, Any], reason: str, detail: str = "") -> None:
        excluded_counts[reason] += 1
        row = dict(base)
        row["exclusion_reason"] = reason
        row["exclusion_detail"] = detail
        excluded_rows.append(row)

    for position, row in enumerate(raw.to_dict(orient="records"), start=1):
        message = str(row["message"]).strip()
        raw_label_text = normalize_raw_label(row["raw_label"])
        key = label_key(raw_label_text)
        category = normalize_category(row["category"])
        source = str(row["source"])
        source_id = str(row["source_id"])
        source_file = str(row["source_file"])
        try:
            row_number = int(row["row_number"])
        except (TypeError, ValueError):
            row_number = position
        base = {
            "message": message,
            "raw_label": raw_label_text,
            "category": category,
            "source": source,
            "source_id": source_id,
            "source_file": source_file,
            "row_number": row_number,
        }

        if not message:
            exclude(base, "empty_message")
            continue
        if not key:
            exclude(base, "missing_label")
            continue
        mapped = label_map.get(key)
        if mapped is None:
            unmapped_labels[key] = unmapped_labels.get(key, 0) + 1
            exclude(base, "unmapped_label", detail=raw_label_text)
            continue
        label_int = int(mapped)
        if label_int not in (0, 1):
            raise DataValidationError(
                f"label_map maps {raw_label_text!r} to {mapped!r}; only 0 or 1 are allowed"
            )

        dkey = dedupe_key(message)
        if dkey in seen:
            kept = seen[dkey]
            detail_parts = [f"duplicate_of={kept['record_id']}"]
            if kept["label"] != label_int:
                conflicts += 1
                detail_parts.append(
                    f"label_conflict=true(kept={kept['label']},dropped={label_int})"
                )
            exclude(base, "duplicate_message", detail=";".join(detail_parts))
            continue

        record = {
            "record_id": make_record_id(source, source_id, message),
            "message": message,
            "label": label_int,
            "category": category,
            "source": source,
            "source_id": source_id,
            "raw_label": raw_label_text,
            "source_file": source_file,
        }
        seen[dkey] = record
        clean_rows.append(record)

    clean = pd.DataFrame(clean_rows, columns=list(NORMALIZED_VALUE_COLUMNS))
    clean["label"] = clean["label"].astype("int64")
    excluded = pd.DataFrame(excluded_rows, columns=list(EXCLUDED_COLUMNS))
    excluded["row_number"] = excluded["row_number"].astype("int64")

    total_excluded = int(len(excluded_rows))
    if total_excluded + len(clean_rows) != len(raw):
        raise DataValidationError("Internal accounting error while cleaning rows")

    stats: dict[str, Any] = {
        "rows_read": int(len(raw)),
        "rows_after_cleaning": int(len(clean_rows)),
        "excluded_counts": {**excluded_counts, "total": total_excluded},
        "removed_duplicates": int(excluded_counts["duplicate_message"]),
        "duplicate_label_conflicts": int(conflicts),
        "unmapped_labels": dict(sorted(unmapped_labels.items())),
        "missing_category_rows": int(missing_category_rows),
    }
    return CleaningResult(clean=clean, excluded=excluded, stats=stats)


@dataclass
class MergeCleaningResult:
    merged: pd.DataFrame
    excluded: pd.DataFrame
    kept_counts: dict[str, int]
    cross_source_duplicates: int
    cross_source_label_conflicts: int


def merge_cleaned_records(
    source_frames: Sequence[tuple[str, pd.DataFrame]],
    *,
    row_numbers: Mapping[tuple[str, str], int] | None = None,
) -> MergeCleaningResult:
    """Merge already-cleaned per-source frames and remove cross-source duplicates.

    ``source_frames`` is an ordered sequence of ``(source_name, cleaned_frame)``.
    Duplicates are detected with the same whitespace-collapsed, case-sensitive
    ``dedupe_key`` used within a source. The first occurrence in merge order is
    kept; later occurrences are moved to the returned excluded frame with reason
    ``duplicate_message``. Conflicting labels across sources are counted.
    """
    merged_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    kept_counts: dict[str, int] = {name: 0 for name, _ in source_frames}
    seen: dict[str, dict[str, Any]] = {}
    duplicates = 0
    conflicts = 0
    numbers = row_numbers or {}

    for source_name, frame in source_frames:
        missing = [col for col in NORMALIZED_VALUE_COLUMNS if col not in frame.columns]
        if missing:
            raise DataValidationError(
                f"Cleaned frame for {source_name!r} is missing required columns: {missing}"
            )
        for row in frame.to_dict(orient="records"):
            message = str(row["message"])
            key = dedupe_key(message)
            label = int(row["label"])
            if key in seen:
                kept = seen[key]
                duplicates += 1
                detail_parts = [
                    f"cross_source_duplicate_of={kept['record_id']}",
                    f"kept_source={kept['source']}",
                ]
                if int(kept["label"]) != label:
                    conflicts += 1
                    detail_parts.append(
                        f"label_conflict=true(kept={kept['label']},dropped={label})"
                    )
                lookup_key = (str(row["source"]), str(row["source_id"]))
                excluded_rows.append(
                    {
                        "message": message,
                        "raw_label": str(row["raw_label"]),
                        "category": str(row["category"]),
                        "source": str(row["source"]),
                        "source_id": str(row["source_id"]),
                        "source_file": str(row["source_file"]),
                        "row_number": int(numbers.get(lookup_key, 0)),
                        "exclusion_reason": "duplicate_message",
                        "exclusion_detail": ";".join(detail_parts),
                    }
                )
                continue
            record = {col: row[col] for col in NORMALIZED_VALUE_COLUMNS}
            record["label"] = label
            seen[key] = record
            merged_rows.append(record)
            kept_counts[source_name] = kept_counts.get(source_name, 0) + 1

    merged = pd.DataFrame(merged_rows, columns=list(NORMALIZED_VALUE_COLUMNS))
    merged["label"] = merged["label"].astype("int64")
    excluded = pd.DataFrame(excluded_rows, columns=list(EXCLUDED_COLUMNS))
    excluded["row_number"] = excluded["row_number"].astype("int64")
    return MergeCleaningResult(
        merged=merged,
        excluded=excluded,
        kept_counts=kept_counts,
        cross_source_duplicates=duplicates,
        cross_source_label_conflicts=conflicts,
    )
