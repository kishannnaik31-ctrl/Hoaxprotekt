"""Basic data quality reports (JSON + Markdown) for ingested datasets.

Reports contain counts, distributions and label-policy metadata only. Raw
message text is never included in the report.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from .adapters.base import AdapterResult
from .cleaning import CleaningResult
from .schema import (
    LABEL_VALIDATION_NOTE,
    LABEL_VALIDATION_STATUS,
    REPORT_SCHEMA_VERSION,
    SPLIT_NAMES,
)
from .splitting import SplitResult, summarize_split


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _text_stats(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}
    lengths = df["message"].astype(str).str.len()
    return {
        "min": int(lengths.min()),
        "max": int(lengths.max()),
        "mean": round(float(lengths.mean()), 2),
        "median": round(float(lengths.median()), 2),
    }


def build_quality_report(
    *,
    dataset_name: str,
    adapter_result: AdapterResult,
    input_info: dict[str, Any],
    cleaning: CleaningResult,
    split_result: SplitResult,
) -> dict[str, Any]:
    """Assemble a deterministic quality report from the ingestion stages."""
    normalized = split_result.normalized
    stats = cleaning.stats
    rows = int(len(normalized))

    label_counts = {"0": 0, "1": 0}
    if rows:
        counts = normalized["label"].value_counts()
        label_counts = {"0": int(counts.get(0, 0)), "1": int(counts.get(1, 0))}
    positive = label_counts["1"]
    positive_rate = round(positive / rows, 6) if rows else 0.0

    category_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    if rows:
        category_counts = {
            str(k): int(v)
            for k, v in normalized["category"].value_counts().sort_index().items()
        }
        source_counts = {
            str(k): int(v)
            for k, v in normalized["source"].value_counts().sort_index().items()
        }

    excluded = stats["excluded_counts"]
    warnings: list[str] = []
    if excluded.get("unmapped_label", 0) > 0:
        detail = ", ".join(f"{k!r}: {v}" for k, v in stats["unmapped_labels"].items())
        warnings.append(
            f"{excluded['unmapped_label']} row(s) were excluded because their raw labels "
            "are not mapped to scam (1) or legitimate (0)"
            + (f" ({detail})." if detail else ".")
        )
    if stats["removed_duplicates"] > 0:
        warnings.append(
            f"{stats['removed_duplicates']} duplicate message(s) were removed before "
            "splitting to prevent train/test leakage."
        )
    if stats["duplicate_label_conflicts"] > 0:
        warnings.append(
            f"{stats['duplicate_label_conflicts']} duplicate message(s) had conflicting "
            "labels; the first occurrence was kept. Review the source data."
        )
    if positive_rate < 0.1 or positive_rate > 0.9:
        warnings.append(
            f"Class balance is skewed: positive (scam) rate is {positive_rate:.1%}. "
            "Consider class weights or a more balanced dataset."
        )
    if rows < 100:
        warnings.append(
            f"Cleaned dataset has only {rows} rows; do not train a production model on this alone."
        )
    if "uncategorized" in category_counts:
        warnings.append(
            f"{category_counts['uncategorized']} row(s) have category 'uncategorized'."
        )
    if stats.get("missing_category_rows", 0) > 0:
        warnings.append(
            f"{stats['missing_category_rows']} source row(s) had an empty category; "
            "cleaned rows use 'uncategorized'."
        )
    total_read = int(stats["rows_read"])
    if rows + int(excluded.get("total", 0)) != total_read:
        warnings.append(
            "Accounting check failed: cleaned rows + excluded rows do not equal rows read."
        )

    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "dataset_name": dataset_name,
        "source": {
            "adapter": adapter_result.name,
            "source": adapter_result.source,
            "file": input_info["file"],
            "sha256": input_info["sha256"],
            "rows_read": int(input_info["rows_read"]),
        },
        "adapter": {
            "label_map": {str(k): int(v) for k, v in sorted(adapter_result.label_map.items())},
            "label_notes": adapter_result.label_notes,
            "metadata": adapter_result.metadata,
        },
        "label_validation": {
            "status": LABEL_VALIDATION_STATUS,
            "note": LABEL_VALIDATION_NOTE,
        },
        "cleaning": {
            "rows_read": int(stats["rows_read"]),
            "rows_after_cleaning": int(stats["rows_after_cleaning"]),
            "excluded_counts": {str(k): int(v) for k, v in stats["excluded_counts"].items()},
            "removed_duplicates": int(stats["removed_duplicates"]),
            "duplicate_label_conflicts": int(stats["duplicate_label_conflicts"]),
            "unmapped_labels": {str(k): int(v) for k, v in stats["unmapped_labels"].items()},
        },
        "dataset": {
            "rows": rows,
            "label_counts": label_counts,
            "positive_rate": positive_rate,
            "category_counts": category_counts,
            "source_counts": source_counts,
            "text_length_chars": _text_stats(normalized),
        },
        "splitting": {
            "method": (
                "two-step scikit-learn train_test_split with shuffle=True and "
                "stratify=label (train vs val+test, then val vs test)"
            ),
            "library": f"scikit-learn {sklearn.__version__}",
            "random_state": int(split_result.config.random_state),
            "ratios": split_result.config.ratios,
            "stratified_by": "label",
            "splits": {name: split_result.summary[name] for name in SPLIT_NAMES},
            "total_across_splits": int(
                sum(split_result.summary[name]["rows"] for name in SPLIT_NAMES)
            ),
        },
        "warnings": warnings,
    }
    return _json_safe(report)


def render_quality_report_markdown(report: dict[str, Any]) -> str:
    """Render a human-readable Markdown summary of the quality report."""
    lines: list[str] = []
    source = report["source"]
    cleaning = report["cleaning"]
    dataset = report["dataset"]
    splitting = report["splitting"]
    lines.append(f"# Data Quality Report - {report['dataset_name']}")
    lines.append("")
    lines.append(f"- **Adapter:** `{source['adapter']}` (source `{source['source']}`)")
    lines.append(f"- **Input file:** `{source['file']}`")
    lines.append(f"- **Input SHA-256:** `{source['sha256']}`")
    lines.append(f"- **Rows read:** {source['rows_read']}")
    lines.append(
        f"- **Label validation:** `{report['label_validation']['status']}` - "
        "source-provided labels, not independently validated by the AI engine"
    )
    lines.append("")

    lines.append("## Label policy")
    lines.append("")
    label_map = report["adapter"]["label_map"]
    positive = ", ".join(f"`{k}`" for k, v in label_map.items() if int(v) == 1)
    negative = ", ".join(f"`{k}`" for k, v in label_map.items() if int(v) == 0)
    lines.append(f"- Mapped to 1 (scam): {positive}")
    lines.append(f"- Mapped to 0 (legitimate/non-scam): {negative}")
    lines.append("- `spam` is not mapped by default (ordinary spam is not automatically a scam).")
    lines.append(f"- {report['adapter']['label_notes']}")
    lines.append("")

    lines.append("## Cleaning funnel")
    lines.append("")
    lines.append("| Stage | Rows |")
    lines.append("| --- | ---: |")
    lines.append(f"| Rows read | {cleaning['rows_read']} |")
    excluded = cleaning["excluded_counts"]
    for reason in ("empty_message", "missing_label", "unmapped_label", "duplicate_message"):
        lines.append(f"| Excluded: {reason} | {excluded.get(reason, 0)} |")
    lines.append(f"| **Rows after cleaning** | **{cleaning['rows_after_cleaning']}** |")
    lines.append("")
    lines.append(
        f"- Duplicate messages removed: {cleaning['removed_duplicates']} "
        f"(label conflicts: {cleaning['duplicate_label_conflicts']})"
    )
    if cleaning["unmapped_labels"]:
        detail = ", ".join(f"`{k}`: {v}" for k, v in cleaning["unmapped_labels"].items())
        lines.append(f"- Unmapped raw labels: {detail}")
    lines.append("")

    lines.append("## Class balance (cleaned data)")
    lines.append("")
    lines.append("| Label | Meaning | Rows |")
    lines.append("| ---: | --- | ---: |")
    lines.append(f"| 1 | scam | {dataset['label_counts']['1']} |")
    lines.append(f"| 0 | legitimate | {dataset['label_counts']['0']} |")
    lines.append(f"| | **Total** | **{dataset['rows']}** |")
    lines.append("")
    lines.append(f"Positive (scam) rate: {dataset['positive_rate']:.2%}")
    lines.append("")

    lines.append(
        f"## Splits (random_state={splitting['random_state']}, stratified by `{splitting['stratified_by']}`)"
    )
    lines.append("")
    ratios = splitting["ratios"]
    lines.append(
        f"Configured ratios: train={ratios['train']}, val={ratios['val']}, test={ratios['test']} "
        f"({splitting['library']})"
    )
    lines.append("")
    lines.append("| Split | File | Rows | Label 0 | Label 1 | Positive rate |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for name in SPLIT_NAMES:
        split = splitting["splits"][name]
        lines.append(
            f"| {name} | `{name}.csv` | {split['rows']} | {split['label_counts']['0']} | "
            f"{split['label_counts']['1']} | {split['positive_rate']:.2%} |"
        )
    lines.append("")

    lines.append("## Categories (cleaned data)")
    lines.append("")
    if dataset["category_counts"]:
        lines.append("| Category | Rows |")
        lines.append("| --- | ---: |")
        for category, count in dataset["category_counts"].items():
            lines.append(f"| {category} | {count} |")
    else:
        lines.append("No categories.")
    lines.append("")

    lines.append("## Text length (characters, cleaned messages)")
    lines.append("")
    text = dataset["text_length_chars"]
    lines.append(
        f"min={text['min']}, median={text['median']}, mean={text['mean']}, max={text['max']}"
    )
    lines.append("")

    lines.append("## Warnings")
    lines.append("")
    if report["warnings"]:
        for warning in report["warnings"]:
            lines.append(f"- {warning}")
    else:
        lines.append("No warnings.")
    lines.append("")
    return "\n".join(lines)


def _write_text(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _label_counts(df: pd.DataFrame) -> dict[str, int]:
    counts = {"0": 0, "1": 0}
    if len(df):
        vc = df["label"].astype(int).value_counts()
        counts = {"0": int(vc.get(0, 0)), "1": int(vc.get(1, 0))}
    return counts


def _merged_split_summary(df: pd.DataFrame) -> dict[str, Any]:
    summary = summarize_split(df)
    if len(df):
        summary["source_counts"] = {
            str(k): int(v) for k, v in sorted(df["source"].value_counts().items())
        }
        summary["source_label_counts"] = {
            str(source): _label_counts(group)
            for source, group in sorted(df.groupby("source"), key=lambda item: str(item[0]))
        }
    else:
        summary["source_counts"] = {}
        summary["source_label_counts"] = {}
    return summary


def build_merged_quality_report(
    *,
    dataset_name: str,
    inputs: list[dict[str, Any]],
    cleaning_stats: dict[str, Any],
    merge_info: dict[str, Any],
    split_result: SplitResult,
) -> dict[str, Any]:
    """Assemble the quality report for a dataset merged from several sources."""
    normalized = split_result.normalized
    rows = int(len(normalized))
    label_counts = _label_counts(normalized)
    positive = label_counts["1"]
    positive_rate = round(positive / rows, 6) if rows else 0.0
    category_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    source_label_counts: dict[str, dict[str, int]] = {}
    if rows:
        category_counts = {
            str(k): int(v)
            for k, v in normalized["category"].value_counts().sort_index().items()
        }
        source_counts = {
            str(k): int(v)
            for k, v in normalized["source"].value_counts().sort_index().items()
        }
        source_label_counts = {
            str(source): _label_counts(group)
            for source, group in sorted(normalized.groupby("source"), key=lambda item: str(item[0]))
        }

    excluded = cleaning_stats["excluded_counts"]
    warnings: list[str] = []
    if excluded.get("unmapped_label", 0) > 0:
        details: list[str] = []
        for item in inputs:
            unmapped = item["unmapped_labels"]
            if unmapped:
                detail = ", ".join(f"{k!r}: {v}" for k, v in unmapped.items())
                details.append(f"{item['source']}: {detail}")
        warnings.append(
            f"{excluded['unmapped_label']} row(s) were excluded because their raw labels are "
            "not mapped to scam (1) or legitimate (0)"
            + (f" ({'; '.join(details)})." if details else ".")
        )
    if cleaning_stats["removed_duplicates"] > 0:
        warnings.append(
            f"{cleaning_stats['removed_duplicates']} duplicate message(s) were removed before "
            "splitting to prevent train/test leakage."
        )
    if merge_info["cross_source_duplicates_removed"] > 0:
        warnings.append(
            f"{merge_info['cross_source_duplicates_removed']} duplicate message(s) appeared in "
            "more than one source and were kept only from the first source in the merge order."
        )
    if cleaning_stats["duplicate_label_conflicts"] > 0:
        warnings.append(
            f"{cleaning_stats['duplicate_label_conflicts']} duplicate message(s) had conflicting "
            "labels; the first occurrence was kept. Review the source data."
        )
    if positive_rate < 0.1 or positive_rate > 0.9:
        warnings.append(
            f"Class balance is skewed: positive (scam) rate is {positive_rate:.1%}. "
            "Consider class weights or a more balanced dataset."
        )
    if rows < 100:
        warnings.append(
            f"Merged dataset has only {rows} rows; do not train a production model on this alone."
        )
    if "uncategorized" in category_counts:
        warnings.append(
            f"{category_counts['uncategorized']} row(s) have category 'uncategorized'."
        )
    if cleaning_stats.get("missing_category_rows", 0) > 0:
        warnings.append(
            f"{cleaning_stats['missing_category_rows']} source row(s) had an empty category; "
            "cleaned rows use 'uncategorized'."
        )
    single_class_sources = [
        f"{source} (only label {'0' if counts['1'] == 0 else '1'})"
        for source, counts in source_label_counts.items()
        if counts["0"] == 0 or counts["1"] == 0
    ]
    if single_class_sources:
        warnings.append(
            "Some merged sources contribute only one class after cleaning: "
            + ", ".join(single_class_sources)
            + ". Evaluate per-source performance before relying on the merged model."
        )
    if rows + int(excluded.get("total", 0)) != int(cleaning_stats["rows_read"]):
        warnings.append(
            "Accounting check failed: cleaned rows + excluded rows do not equal rows read."
        )

    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "dataset_kind": "merged",
        "dataset_name": dataset_name,
        "source": {
            "adapter": "merged",
            "source": "merged",
            "file": None,
            "sha256": None,
            "rows_read": int(cleaning_stats["rows_read"]),
        },
        "inputs": inputs,
        "label_validation": {
            "status": LABEL_VALIDATION_STATUS,
            "note": LABEL_VALIDATION_NOTE,
        },
        "merge": merge_info,
        "cleaning": {
            "rows_read": int(cleaning_stats["rows_read"]),
            "rows_after_cleaning": int(cleaning_stats["rows_after_cleaning"]),
            "excluded_counts": {str(k): int(v) for k, v in excluded.items()},
            "removed_duplicates": int(cleaning_stats["removed_duplicates"]),
            "duplicate_label_conflicts": int(cleaning_stats["duplicate_label_conflicts"]),
            "unmapped_labels": {
                str(k): int(v) for k, v in cleaning_stats["unmapped_labels"].items()
            },
        },
        "dataset": {
            "rows": rows,
            "label_counts": label_counts,
            "positive_rate": positive_rate,
            "category_counts": category_counts,
            "source_counts": source_counts,
            "source_label_counts": source_label_counts,
            "text_length_chars": _text_stats(normalized),
        },
        "splitting": {
            "method": (
                "two-step scikit-learn train_test_split with shuffle=True and "
                "stratify=label (train vs val+test, then val vs test)"
            ),
            "library": f"scikit-learn {sklearn.__version__}",
            "random_state": int(split_result.config.random_state),
            "ratios": split_result.config.ratios,
            "stratified_by": "label",
            "splits": {
                name: _merged_split_summary(split_result.splits[name]) for name in SPLIT_NAMES
            },
            "total_across_splits": int(
                sum(len(split_result.splits[name]) for name in SPLIT_NAMES)
            ),
        },
        "warnings": warnings,
    }
    return _json_safe(report)


def render_merged_quality_report_markdown(report: dict[str, Any]) -> str:
    """Render a human-readable Markdown summary for a merged dataset report."""
    lines: list[str] = []
    source = report["source"]
    cleaning = report["cleaning"]
    dataset = report["dataset"]
    splitting = report["splitting"]
    merge = report["merge"]

    lines.append(f"# Data Quality Report - {report['dataset_name']} (merged)")
    lines.append("")
    lines.append(f"- **Adapters:** merged from {len(report['inputs'])} source(s), in this order: "
                 + ", ".join(f"`{s}`" for s in merge["source_order"]))
    lines.append(f"- **Total rows read:** {source['rows_read']}")
    lines.append(
        f"- **Label validation:** `{report['label_validation']['status']}` - "
        "source-provided labels, not independently validated by the AI engine"
    )
    lines.append("")

    lines.append("## Inputs")
    lines.append("")
    lines.append("| Source | File | Rows read | Rows cleaned | Kept after merge | Excluded | Label 0 | Label 1 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for item in report["inputs"]:
        counts = dataset["source_label_counts"].get(item["source"], {"0": 0, "1": 0})
        excluded_total = item["excluded_counts"].get("total", 0)
        lines.append(
            f"| {item['source']} | `{item['file']}` | {item['rows_read']} | "
            f"{item['rows_after_cleaning']} | {item['rows_kept_after_merge']} | "
            f"{excluded_total} | {counts['0']} | {counts['1']} |"
        )
    lines.append("")

    lines.append("## Label policy")
    lines.append("")
    for item in report["inputs"]:
        lines.append(f"- **{item['source']}:** {item['label_notes']}")
    lines.append("")

    lines.append("## Cleaning funnel (aggregated)")
    lines.append("")
    lines.append("| Stage | Rows |")
    lines.append("| --- | ---: |")
    lines.append(f"| Rows read | {cleaning['rows_read']} |")
    excluded = cleaning["excluded_counts"]
    for reason in ("empty_message", "missing_label", "unmapped_label", "duplicate_message"):
        lines.append(f"| Excluded: {reason} | {excluded.get(reason, 0)} |")
    lines.append(f"| **Rows after cleaning** | **{cleaning['rows_after_cleaning']}** |")
    lines.append("")
    lines.append(
        f"- Duplicate messages removed: {cleaning['removed_duplicates']} "
        f"(label conflicts: {cleaning['duplicate_label_conflicts']})"
    )
    if cleaning["unmapped_labels"]:
        detail = ", ".join(f"`{k}`: {v}" for k, v in cleaning["unmapped_labels"].items())
        lines.append(f"- Unmapped raw labels: {detail}")
    lines.append("")

    lines.append("## Merge and de-duplication")
    lines.append("")
    lines.append(f"- Source order (first occurrence wins): {', '.join(merge['source_order'])}")
    lines.append(
        f"- Cross-source duplicates removed: {merge['cross_source_duplicates_removed']} "
        f"(label conflicts: {merge['cross_source_label_conflicts']})"
    )
    lines.append(f"- {merge['dedupe_scope']}")
    lines.append("")

    lines.append("## Class balance (merged, cleaned data)")
    lines.append("")
    lines.append("| Label | Meaning | Rows |")
    lines.append("| ---: | --- | ---: |")
    lines.append(f"| 1 | scam | {dataset['label_counts']['1']} |")
    lines.append(f"| 0 | legitimate | {dataset['label_counts']['0']} |")
    lines.append(f"| | **Total** | **{dataset['rows']}** |")
    lines.append("")
    lines.append(f"Positive (scam) rate: {dataset['positive_rate']:.2%}")
    lines.append("")

    lines.append(
        f"## Splits (random_state={splitting['random_state']}, stratified by `{splitting['stratified_by']}`)"
    )
    lines.append("")
    ratios = splitting["ratios"]
    lines.append(
        f"Configured ratios: train={ratios['train']}, val={ratios['val']}, test={ratios['test']} "
        f"({splitting['library']})"
    )
    lines.append("")
    lines.append("| Split | File | Rows | Label 0 | Label 1 | Positive rate |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for name in SPLIT_NAMES:
        split = splitting["splits"][name]
        lines.append(
            f"| {name} | `{name}.csv` | {split['rows']} | {split['label_counts']['0']} | "
            f"{split['label_counts']['1']} | {split['positive_rate']:.2%} |"
        )
    lines.append("")
    lines.append("Per-source rows per split (`total: label0 / label1`):")
    lines.append("")
    for name in SPLIT_NAMES:
        split = splitting["splits"][name]
        parts = []
        for src, counts in split["source_label_counts"].items():
            total = counts["0"] + counts["1"]
            parts.append(f"{src}: {total} ({counts['0']} / {counts['1']})")
        lines.append(f"- **{name}:** " + ("; ".join(parts) if parts else "none"))
    lines.append("")

    lines.append("## Categories (merged, cleaned data)")
    lines.append("")
    if dataset["category_counts"]:
        lines.append("| Category | Rows |")
        lines.append("| --- | ---: |")
        for category, count in dataset["category_counts"].items():
            lines.append(f"| {category} | {count} |")
    else:
        lines.append("No categories.")
    lines.append("")

    lines.append("## Text length (characters, cleaned messages)")
    lines.append("")
    text = dataset["text_length_chars"]
    lines.append(
        f"min={text['min']}, median={text['median']}, mean={text['mean']}, max={text['max']}"
    )
    lines.append("")

    lines.append("## Warnings")
    lines.append("")
    if report["warnings"]:
        for warning in report["warnings"]:
            lines.append(f"- {warning}")
    else:
        lines.append("No warnings.")
    lines.append("")
    return "\n".join(lines)


def write_quality_report(
    report: dict[str, Any], output_dir: str | Path, *, stem: str = "quality_report"
) -> dict[str, Path]:
    """Write ``quality_report.json`` and ``quality_report.md`` into ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    if report.get("dataset_kind") == "merged":
        markdown = render_merged_quality_report_markdown(report)
    else:
        markdown = render_quality_report_markdown(report)
    _write_text(json_path, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    _write_text(md_path, markdown)
    return {"quality_report_json": json_path, "quality_report_md": md_path}
