"""End-to-end Phase 1 ingestion pipeline.

Single source: adapter -> label normalisation -> cleaning/de-duplication ->
stratified split -> CSV outputs + quality reports.

Merged sources: run the same per-source ingestion stages, remove exact
duplicates across sources (first source in the given order wins), then split the
merged dataset and write outputs + a merged quality report. No model training
happens here.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .adapters import get_adapter
from .cleaning import (
    EXCLUSION_REASONS,
    CleaningResult,
    clean_records,
    dedupe_key,
    merge_cleaned_records,
)
from .errors import DataValidationError, IngestionError
from .quality import (
    build_merged_quality_report,
    build_quality_report,
    write_quality_report,
)
from .schema import EXCLUDED_COLUMNS, SPLIT_NAMES
from .splitting import SplitConfig, SplitResult, split_dataset

_DATASET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_dataset_name(name: str) -> str:
    """Validate the dataset name used as an output folder name."""
    text = str(name).strip()
    if not _DATASET_NAME_RE.fullmatch(text):
        raise DataValidationError(
            "Dataset name must be 1-64 characters, start with a letter or digit and "
            "contain only letters, digits, '.', '_' or '-'"
        )
    return text


def default_dataset_name(input_path: str | Path) -> str:
    """Return a filesystem-safe default dataset name derived from the input stem."""
    stem = Path(input_path).stem or "dataset"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")[:64]
    if not slug or not slug[0].isalnum():
        slug = f"dataset-{slug}" if slug else "dataset"
    return slug[:64]


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV deterministically (UTF-8, LF line endings, no index)."""
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


@dataclass
class IngestionOutput:
    dataset_name: str
    output_dir: Path
    files: dict[str, Path]
    report: dict[str, Any]
    split_result: SplitResult
    cleaning: CleaningResult


@dataclass
class SourceSpec:
    """One input source in a merged ingestion run."""

    source: str
    input_path: str | Path
    adapter_options: Mapping[str, Any] | None = None


@dataclass
class MergedIngestionOutput:
    dataset_name: str
    output_dir: Path
    files: dict[str, Path]
    report: dict[str, Any]
    split_result: SplitResult
    inputs: list[dict[str, Any]] = field(default_factory=list)
    excluded: pd.DataFrame | None = None


def _load_source(
    *,
    source: str,
    input_path: str | Path,
    adapter_options: Mapping[str, Any] | None,
) -> tuple[Any, Path, dict[str, Any], CleaningResult]:
    """Load one source through its adapter, clean it and collect provenance."""
    input_file = Path(input_path)
    adapter = get_adapter(source)
    options = dict(adapter_options or {})
    adapter_result = adapter.load(input_file, **options)
    input_info = {
        "file": input_file.name,
        "sha256": sha256_file(input_file),
        "rows_read": int(adapter_result.input_rows),
    }
    cleaning = clean_records(adapter_result.raw, adapter_result.label_map)
    return adapter_result, input_file, input_info, cleaning


def _write_outputs(
    *,
    output_dir: Path,
    dataset_name: str,
    split_result: SplitResult,
    excluded: pd.DataFrame,
    report: dict[str, Any],
) -> tuple[Path, dict[str, Path]]:
    out_dir = output_dir / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {
        "normalized": out_dir / "normalized.csv",
        "train": out_dir / "train.csv",
        "val": out_dir / "val.csv",
        "test": out_dir / "test.csv",
        "excluded": out_dir / "excluded.csv",
    }
    write_csv(split_result.normalized, files["normalized"])
    for split_name in SPLIT_NAMES:
        write_csv(split_result.splits[split_name], files[split_name])
    write_csv(excluded, files["excluded"])
    files.update(write_quality_report(report, out_dir))
    return out_dir, files


def run_ingestion(
    *,
    source: str,
    input_path: str | Path,
    dataset_name: str | None = None,
    output_dir: str | Path = "dataset/processed",
    split_config: SplitConfig | None = None,
    adapter_options: Mapping[str, Any] | None = None,
) -> IngestionOutput:
    """Run the full ingestion pipeline for one source file.

    Raises ``AIEngineError`` subclasses on invalid input; in that case no output
    directory is created (all validation and splitting happens before writing).
    """
    input_file = Path(input_path)
    name = validate_dataset_name(
        dataset_name if dataset_name is not None else default_dataset_name(input_file)
    )
    config = split_config or SplitConfig()
    config.validate()

    adapter_result, input_file, input_info, cleaning = _load_source(
        source=source, input_path=input_file, adapter_options=adapter_options
    )
    if cleaning.clean.empty:
        raise IngestionError(
            "No valid labelled records remained after cleaning. "
            "Check the label mapping, input columns and data quality."
        )

    split_result = split_dataset(cleaning.clean, config)
    report = build_quality_report(
        dataset_name=name,
        adapter_result=adapter_result,
        input_info=input_info,
        cleaning=cleaning,
        split_result=split_result,
    )

    out_dir, files = _write_outputs(
        output_dir=Path(output_dir),
        dataset_name=name,
        split_result=split_result,
        excluded=cleaning.excluded,
        report=report,
    )
    return IngestionOutput(
        dataset_name=name,
        output_dir=out_dir,
        files=files,
        report=report,
        split_result=split_result,
        cleaning=cleaning,
    )


def _combine_excluded_frames(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    non_empty = [frame for frame in frames if len(frame)]
    if not non_empty:
        return pd.DataFrame(columns=list(EXCLUDED_COLUMNS))
    combined = pd.concat(non_empty, ignore_index=True)
    return combined[list(EXCLUDED_COLUMNS)].reset_index(drop=True)


def run_merged_ingestion(
    *,
    sources: Sequence[SourceSpec],
    dataset_name: str,
    output_dir: str | Path = "dataset/processed",
    split_config: SplitConfig | None = None,
) -> MergedIngestionOutput:
    """Ingest several source files, merge them and write one split dataset.

    Each source is loaded and cleaned with its own adapter/label policy first.
    Exact duplicate messages are then removed across sources; the first
    occurrence in ``sources`` order is kept and later ones are recorded in
    ``excluded.csv`` with reason ``duplicate_message``. Splitting happens only
    after the merge so duplicates cannot leak across train/val/test.
    """
    if not sources:
        raise DataValidationError("Merged ingestion requires at least one source")
    name = validate_dataset_name(dataset_name)
    config = split_config or SplitConfig()
    config.validate()

    cleaned_frames: list[tuple[str, pd.DataFrame]] = []
    per_source_excluded: list[pd.DataFrame] = []
    input_reports: list[dict[str, Any]] = []
    row_numbers: dict[tuple[str, str], int] = {}
    seen_sources: set[str] = set()
    within_source_conflicts = 0
    missing_category_rows = 0

    for spec in sources:
        if spec.source in seen_sources:
            raise DataValidationError(
                f"Source {spec.source!r} appears more than once in the merge list"
            )
        seen_sources.add(spec.source)
        adapter_result, input_file, input_info, cleaning = _load_source(
            source=spec.source,
            input_path=spec.input_path,
            adapter_options=spec.adapter_options,
        )
        if cleaning.clean.empty:
            raise IngestionError(
                f"Source {spec.source!r} ({input_file.name}) produced no valid labelled "
                "records after cleaning. Check the label mapping, input columns and "
                "data quality."
            )
        for source_value, source_id, row_number in zip(
            adapter_result.raw["source"],
            adapter_result.raw["source_id"],
            adapter_result.raw["row_number"],
        ):
            row_numbers[(str(source_value), str(source_id))] = int(row_number)

        within_source_conflicts += int(cleaning.stats["duplicate_label_conflicts"])
        missing_category_rows += int(cleaning.stats.get("missing_category_rows", 0))
        cleaned_frames.append((spec.source, cleaning.clean))
        per_source_excluded.append(cleaning.excluded)
        input_reports.append(
            {
                "source": adapter_result.source,
                "adapter": adapter_result.name,
                "file": input_info["file"],
                "sha256": input_info["sha256"],
                "rows_read": input_info["rows_read"],
                "rows_after_cleaning": int(cleaning.stats["rows_after_cleaning"]),
                "rows_kept_after_merge": 0,
                "excluded_counts": dict(cleaning.stats["excluded_counts"]),
                "unmapped_labels": dict(cleaning.stats["unmapped_labels"]),
                "label_map": {str(k): int(v) for k, v in sorted(adapter_result.label_map.items())},
                "label_notes": adapter_result.label_notes,
                "metadata": adapter_result.metadata,
                "adapter_options": dict(spec.adapter_options or {}),
                "cleaning": {
                    "rows_read": int(cleaning.stats["rows_read"]),
                    "rows_after_cleaning": int(cleaning.stats["rows_after_cleaning"]),
                    "excluded_counts": dict(cleaning.stats["excluded_counts"]),
                    "unmapped_labels": dict(cleaning.stats["unmapped_labels"]),
                },
            }
        )

    merge_result = merge_cleaned_records(cleaned_frames, row_numbers=row_numbers)
    if merge_result.merged.empty:
        raise IngestionError(
            "No valid labelled records remained after cleaning and merging the sources."
        )

    kept_by_source = merge_result.kept_counts
    for item in input_reports:
        item["rows_kept_after_merge"] = int(kept_by_source.get(item["source"], 0))

    # Aggregate cleaning stats. ``rows_after_cleaning`` is the final merged row
    # count so that rows + excluded.total == rows_read holds for the merge.
    excluded_counts = {
        reason: sum(int(item["excluded_counts"].get(reason, 0)) for item in input_reports)
        for reason in EXCLUSION_REASONS
    }
    excluded_counts["duplicate_message"] += int(merge_result.cross_source_duplicates)
    excluded_counts["total"] = sum(excluded_counts[reason] for reason in EXCLUSION_REASONS)

    unmapped_labels: dict[str, int] = {}
    for item in input_reports:
        for raw_label, count in item["unmapped_labels"].items():
            unmapped_labels[raw_label] = unmapped_labels.get(raw_label, 0) + int(count)

    merged_stats: dict[str, Any] = {
        "rows_read": int(sum(item["rows_read"] for item in input_reports)),
        "rows_after_cleaning": int(len(merge_result.merged)),
        "excluded_counts": excluded_counts,
        "removed_duplicates": int(excluded_counts["duplicate_message"]),
        "duplicate_label_conflicts": int(
            within_source_conflicts + merge_result.cross_source_label_conflicts
        ),
        "unmapped_labels": dict(sorted(unmapped_labels.items())),
        "missing_category_rows": int(missing_category_rows),
    }
    merge_info = {
        "source_order": [spec.source for spec in sources],
        "cross_source_duplicates_removed": int(merge_result.cross_source_duplicates),
        "cross_source_label_conflicts": int(merge_result.cross_source_label_conflicts),
        "dedupe_scope": (
            "Exact duplicate messages (trimmed, whitespace-collapsed, case-sensitive) "
            "across all merged sources; the first occurrence in source order is kept."
        ),
    }

    split_result = split_dataset(merge_result.merged, config)
    report = build_merged_quality_report(
        dataset_name=name,
        inputs=input_reports,
        cleaning_stats=merged_stats,
        merge_info=merge_info,
        split_result=split_result,
    )

    excluded = _combine_excluded_frames([*per_source_excluded, merge_result.excluded])
    out_dir, files = _write_outputs(
        output_dir=Path(output_dir),
        dataset_name=name,
        split_result=split_result,
        excluded=excluded,
        report=report,
    )
    return MergedIngestionOutput(
        dataset_name=name,
        output_dir=out_dir,
        files=files,
        report=report,
        split_result=split_result,
        inputs=input_reports,
        excluded=excluded,
    )
