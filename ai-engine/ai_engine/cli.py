"""Command line interface for the Hoaxprotekt AI engine (Phase 1 ingestion)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

from .adapters import SMS_POLICY_SOURCES, SOURCE_CHOICES
from .errors import AIEngineError, DataValidationError
from .labels import parse_label_overrides
from .pipeline import (
    IngestionOutput,
    MergedIngestionOutput,
    SourceSpec,
    default_dataset_name,
    run_ingestion,
    run_merged_ingestion,
)
from .splitting import SplitConfig

DEFAULT_OUTPUT_DIR = "dataset/processed"

# Which adapter options each source supports (validated in the CLI).
LABEL_MAP_SOURCES = {"generic_csv", "fake_jobs"}
MESSAGE_COLUMN_SOURCES = {"generic_csv", "india_sms", "mendeley_phishing"}
LABEL_COLUMN_SOURCES = {"generic_csv", "fake_jobs", "india_sms", "mendeley_phishing"}
CATEGORY_COLUMN_SOURCES = {"generic_csv", "fake_jobs"}
SMS_SOURCES = set(SMS_POLICY_SOURCES)


def _source_choices_help() -> str:
    return ", ".join(SOURCE_CHOICES)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-engine",
        description="Hoaxprotekt AI engine - Phase 1 dataset ingestion (no model training).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser(
        "ingest",
        help="Ingest one labelled dataset into normalized CSV splits and quality reports.",
        description=(
            "Read a labelled raw dataset, normalise labels to 0/1, remove empty messages "
            "and exact duplicates, split into stratified train/val/test sets "
            "(random_state=42 by default) and write a data quality report."
        ),
    )
    ingest.add_argument(
        "--source",
        required=True,
        choices=SOURCE_CHOICES,
        help=f"Dataset adapter to use ({_source_choices_help()}).",
    )
    ingest.add_argument(
        "--input",
        required=True,
        help="Path to the raw dataset file (never commit raw data).",
    )
    _add_common_output_args(ingest)
    ingest.add_argument(
        "--message-column",
        default=None,
        help="[generic_csv, india_sms, mendeley_phishing] Explicit message column name.",
    )
    ingest.add_argument(
        "--label-column",
        default=None,
        help="[generic_csv, fake_jobs, india_sms, mendeley_phishing] Explicit label column name.",
    )
    ingest.add_argument(
        "--category-column",
        default=None,
        help="[generic_csv, fake_jobs] Explicit category column name.",
    )
    ingest.add_argument(
        "--text-columns",
        default=None,
        help="[fake_jobs] Comma-separated text columns used to compose the message.",
    )
    ingest.add_argument(
        "--default-category",
        default="job_posting",
        help="[fake_jobs] Category used when --category-column is not given (default: job_posting).",
    )
    _add_ratio_args(ingest)
    ingest.add_argument(
        "--spam-policy",
        choices=("exclude", "negative"),
        default="exclude",
        help=(
            "[uci_sms, india_sms, mendeley_phishing] Policy for raw 'spam' labels "
            "(default: exclude; 'negative' maps spam -> 0, never -> 1)."
        ),
    )
    ingest.add_argument(
        "--category",
        default="uncategorized",
        help="[uci_sms, india_sms, mendeley_phishing] Fixed category for all rows (default: uncategorized).",
    )
    ingest.add_argument(
        "--label-map",
        action="append",
        default=None,
        metavar="RAW=0|1",
        help=(
            "[generic_csv, fake_jobs] Extra label mapping, e.g. --label-map ordinary_ad=0. "
            "May be repeated or comma-separated."
        ),
    )

    merge = subparsers.add_parser(
        "merge",
        help="Merge several datasets into one normalized split dataset and quality report.",
        description=(
            "Clean each source with its own adapter and label policy, remove exact "
            "duplicates across sources (first source in --source order wins), then "
            "split the merged data into stratified train/val/test sets."
        ),
    )
    merge.add_argument(
        "--source",
        action="append",
        required=True,
        metavar="SOURCE=PATH",
        help=(
            "Source adapter and input path, repeatable in merge order. Example: "
            "--source uci_sms=dataset/raw/uci_sms/SMSSpamCollection. "
            f"Adapters: {_source_choices_help()}."
        ),
    )
    merge.add_argument(
        "--name",
        default="merged",
        help="Output dataset name / folder (default: merged).",
    )
    merge.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Base output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    merge.add_argument(
        "--spam-policy",
        choices=("exclude", "negative"),
        default="exclude",
        help="Policy for raw 'spam' labels in SMS sources (default: exclude; 'negative' maps spam -> 0).",
    )
    merge.add_argument(
        "--sms-category",
        default="sms",
        help="Category assigned to SMS sources in the merged dataset (default: sms).",
    )
    merge.add_argument(
        "--job-category",
        default="job_posting",
        help="Category for fake_jobs when no --job-category-column is given (default: job_posting).",
    )
    merge.add_argument(
        "--job-category-column",
        default=None,
        help="[fake_jobs] Optional source column used as the category instead of --job-category.",
    )
    _add_ratio_args(merge)
    return parser


def _add_common_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--name",
        default=None,
        help="Output dataset name / folder (default: sanitized input file stem).",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Base output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )


def _add_ratio_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train split ratio (default: 0.70).")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio (default: 0.15).")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test split ratio (default: 0.15).")
    parser.add_argument("--seed", type=int, default=42, help="Random state for splitting (default: 42).")


def _split_config_from_args(args: argparse.Namespace) -> SplitConfig:
    return SplitConfig(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_state=args.seed,
    )


def _options_from_args(args: argparse.Namespace) -> dict[str, Any]:
    options: dict[str, Any] = {}
    source = args.source

    if args.label_map and source not in LABEL_MAP_SOURCES:
        raise DataValidationError(
            f"--label-map is not supported for {source}; use --spam-policy for SMS sources"
        )
    if args.message_column and source not in MESSAGE_COLUMN_SOURCES:
        raise DataValidationError(
            "--message-column is only supported for generic_csv, india_sms and mendeley_phishing"
        )
    if args.label_column and source not in LABEL_COLUMN_SOURCES:
        raise DataValidationError(
            "--label-column is only supported for generic_csv, fake_jobs, india_sms and mendeley_phishing"
        )
    if args.category_column and source not in CATEGORY_COLUMN_SOURCES:
        raise DataValidationError("--category-column is only supported for generic_csv and fake_jobs")
    if args.text_columns and source != "fake_jobs":
        raise DataValidationError("--text-columns is only supported for fake_jobs")
    if args.default_category != "job_posting" and source != "fake_jobs":
        raise DataValidationError("--default-category is only supported for fake_jobs")
    if args.spam_policy != "exclude" and source not in SMS_SOURCES:
        raise DataValidationError(
            "--spam-policy is only supported for SMS sources (uci_sms, india_sms, mendeley_phishing)"
        )
    if args.category != "uncategorized" and source not in SMS_SOURCES:
        raise DataValidationError(
            "--category is only supported for SMS sources (uci_sms, india_sms, mendeley_phishing); "
            "use --category-column for CSV sources"
        )

    if source == "generic_csv":
        options.update(
            message_column=args.message_column,
            label_column=args.label_column,
            category_column=args.category_column,
        )
        if args.label_map:
            options["label_overrides"] = parse_label_overrides(args.label_map)
    elif source == "fake_jobs":
        if args.text_columns:
            text_columns = [col.strip() for col in args.text_columns.split(",") if col.strip()]
            if not text_columns:
                raise DataValidationError("--text-columns must name at least one column")
            options["text_columns"] = text_columns
        options.update(
            label_column=args.label_column,
            category_column=args.category_column,
            default_category=args.default_category,
        )
        if args.label_map:
            options["label_overrides"] = parse_label_overrides(args.label_map)
    elif source in SMS_SOURCES:
        options.update(spam_policy=args.spam_policy, category=args.category)
        if source != "uci_sms":
            options.update(
                message_column=args.message_column,
                label_column=args.label_column,
            )
    return options


def parse_source_specs(values: Sequence[str]) -> list[tuple[str, Path]]:
    """Parse repeatable ``SOURCE=PATH`` merge arguments."""
    specs: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for value in values:
        raw = str(value).strip()
        if "=" not in raw:
            raise DataValidationError(
                f"Invalid --source entry {raw!r}; expected SOURCE=PATH "
                f"(source one of: {', '.join(SOURCE_CHOICES)})"
            )
        source, _, path_text = raw.partition("=")
        source = source.strip()
        path_text = path_text.strip()
        if source not in SOURCE_CHOICES:
            raise DataValidationError(
                f"Unknown source adapter {source!r} in --source; choose one of: "
                f"{', '.join(SOURCE_CHOICES)}"
            )
        if not path_text:
            raise DataValidationError(
                f"Missing input path in --source entry {raw!r}; expected SOURCE=PATH"
            )
        if source in seen:
            raise DataValidationError(f"Duplicate source {source!r} in --source list")
        seen.add(source)
        specs.append((source, Path(path_text)))
    return specs


def _merge_specs_from_args(args: argparse.Namespace) -> list[SourceSpec]:
    pairs = parse_source_specs(args.source)
    specs: list[SourceSpec] = []
    for source, path in pairs:
        if source in SMS_SOURCES:
            options: dict[str, Any] = {
                "spam_policy": args.spam_policy,
                "category": args.sms_category,
            }
        elif source == "fake_jobs":
            options = {
                "default_category": args.job_category,
                "category_column": args.job_category_column,
            }
        else:
            options = {}
        specs.append(SourceSpec(source=source, input_path=path, adapter_options=options))
    if args.job_category_column and "fake_jobs" not in {spec.source for spec in specs}:
        raise DataValidationError("--job-category-column requires a fake_jobs source in --source")
    return specs


def format_summary(output: IngestionOutput) -> str:
    """Format a short human-readable ingestion summary."""
    report = output.report
    splits = report["splitting"]["splits"]
    cleaning = report["cleaning"]
    lines = [
        f"Ingested '{output.dataset_name}' with adapter '{report['source']['adapter']}' -> {output.output_dir}",
        f"  rows read: {report['source']['rows_read']} | cleaned: {cleaning['rows_after_cleaning']} "
        f"| excluded: {cleaning['excluded_counts'].get('total', 0)}",
    ]
    lines.extend(_split_summary_lines(splits))
    lines.extend(_warning_lines(report["warnings"]))
    lines.append("  files: " + ", ".join(path.name for path in output.files.values()))
    return "\n".join(lines)


def format_merged_summary(output: MergedIngestionOutput) -> str:
    """Format a short human-readable summary for a merged ingestion run."""
    report = output.report
    splits = report["splitting"]["splits"]
    cleaning = report["cleaning"]
    lines = [
        f"Merged '{output.dataset_name}' from {len(output.inputs)} source(s) -> {output.output_dir}",
        f"  rows read: {report['source']['rows_read']} | cleaned: {cleaning['rows_after_cleaning']} "
        f"| excluded: {cleaning['excluded_counts'].get('total', 0)}",
    ]
    for item in output.inputs:
        lines.append(
            f"  source {item['source']}: {item['rows_read']} read | "
            f"{item['rows_after_cleaning']} cleaned | {item['rows_kept_after_merge']} kept after merge"
        )
    lines.extend(_split_summary_lines(splits))
    lines.extend(_warning_lines(report["warnings"]))
    lines.append("  files: " + ", ".join(path.name for path in output.files.values()))
    return "\n".join(lines)


def _split_summary_lines(splits: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for name in ("train", "val", "test"):
        split = splits[name]
        lines.append(
            f"  {name:5s}: {split['rows']:>5d} rows "
            f"(label 0: {split['label_counts']['0']}, label 1: {split['label_counts']['1']})"
        )
    return lines


def _warning_lines(warnings: Sequence[str]) -> list[str]:
    lines = [f"  warnings: {len(warnings)}"]
    for warning in warnings:
        lines.append(f"    - {warning}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "ingest":
            config = _split_config_from_args(args)
            config.validate()
            options = _options_from_args(args)
            name = args.name if args.name else default_dataset_name(args.input)
            output = run_ingestion(
                source=args.source,
                input_path=args.input,
                dataset_name=name,
                output_dir=args.output_dir,
                split_config=config,
                adapter_options=options,
            )
            print(format_summary(output))
            return 0
        if args.command == "merge":
            config = _split_config_from_args(args)
            config.validate()
            specs = _merge_specs_from_args(args)
            output = run_merged_ingestion(
                sources=specs,
                dataset_name=args.name,
                output_dir=args.output_dir,
                split_config=config,
            )
            print(format_merged_summary(output))
            return 0
    except AIEngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
