#!/usr/bin/env python3
"""Run Phase 4 baseline error analysis on an unchanged canonical model bundle.

Example (from ``ai-engine/``)::

    python scripts/analyze_errors.py
    python scripts/analyze_errors.py --bundle artifacts/phase2/model_bundle.json --split test

Writes JSON, Markdown, and non-sensitive per-row outcome metadata CSV under
``artifacts/phase4/baseline_error_analysis/`` (git-ignored).  Never alters the
bundle, retrains the model, or logs raw message text.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.approval import DEFAULT_APPROVAL_PATH  # noqa: E402
from ai_engine.error_analysis import (  # noqa: E402
    DEFAULT_DATASET_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_ROUND0_BUNDLE,
    DEFAULT_SPLIT,
    run_baseline_error_analysis,
)
from ai_engine.errors import AIEngineError  # noqa: E402
from ai_engine.schema import SPLIT_NAMES  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run baseline error analysis on a canonical Hoaxprotekt model bundle."
    )
    parser.add_argument(
        "--bundle",
        default=str(DEFAULT_ROUND0_BUNDLE),
        help="Path to canonical model_bundle.json (default: artifacts/phase2/model_bundle.json)",
    )
    parser.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_DATASET_DIR),
        help="Path to processed Phase 1 dataset directory",
    )
    parser.add_argument(
        "--split",
        default=DEFAULT_SPLIT,
        choices=list(SPLIT_NAMES),
        help="Dataset split to analyze (default: test)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for error_analysis.{json,md} and error_records.csv",
    )
    parser.add_argument(
        "--approval-file",
        default=str(DEFAULT_APPROVAL_PATH),
        help="Dataset approval record to include in report metadata",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Do not write output files to disk",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Write JSON and Markdown reports without per-row metadata CSV",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON report to stdout",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_baseline_error_analysis(
            bundle_path=args.bundle,
            dataset_dir=args.dataset_dir,
            split=args.split,
            output_dir=None if args.no_write else args.output_dir,
            approval_path=args.approval_file,
            write_records_csv=not args.no_csv,
        )
    except AIEngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = result.report
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    b = report["bundle"]
    s = report["summary"]
    oc = s["outcomes"]
    conc = report["error_concentration"]
    print(f"Baseline error analysis PASSED (split={report['split']}, rows={s['total_rows']})")
    print(f"  bundle: {b['path']} (round={b['round']}, threshold={b['threshold']}, sha256={b['sha256']})")
    print(
        f"  outcomes: TP={oc['tp']['count']} ({oc['tp']['pct_of_total']:.2f}%) | "
        f"FP={oc['fp']['count']} ({oc['fp']['pct_of_total']:.2f}%) | "
        f"FN={oc['fn']['count']} ({oc['fn']['pct_of_total']:.2f}%) | "
        f"TN={oc['tn']['count']} ({oc['tn']['pct_of_total']:.2f}%)"
    )
    print(
        f"  total errors: {s['total_errors']} ({s['error_pct_of_total']:.2f}%) | "
        f"FP share={oc['fp']['pct_of_all_errors']:.2f}% | "
        f"FN share={oc['fn']['pct_of_all_errors']:.2f}%"
    )
    print(
        f"  peak FP decile={conc['peak_fp_decile']['range']} ({conc['peak_fp_decile']['fp']} FPs) | "
        f"peak FN decile={conc['peak_fn_decile']['range']} ({conc['peak_fn_decile']['fn']} FNs)"
    )
    if result.files:
        print(f"  outputs: {', '.join(str(p) for p in result.files.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
