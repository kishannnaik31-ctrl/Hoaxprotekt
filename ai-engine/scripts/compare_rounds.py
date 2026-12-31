#!/usr/bin/env python3
"""Evaluate and compare Round 0 and Round 1 canonical Hoaxprotekt model bundles.

Examples (from ``ai-engine/``)::

    python scripts/compare_rounds.py --round1-bundle path/to/round1_bundle.json
    python scripts/compare_rounds.py --round0-bundle artifacts/phase2/model_bundle.json --round1-bundle round1.json --splits val test

Does not modify either bundle, retrain the model, or tune thresholds on test data.
Exit codes: 0 success, 2 validation/input error.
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
from ai_engine.errors import AIEngineError  # noqa: E402
from ai_engine.evaluation import (  # noqa: E402
    DEFAULT_DATASET_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_ROUND0_BUNDLE,
    DEFAULT_SPLITS,
    evaluate_round_comparison,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Round 0 vs Round 1 canonical JSON bundles on the processed "
            "dataset splits (metrics, per-source/per-category slices, parameter deltas, "
            "prediction flips and synthetic sanity examples)."
        )
    )
    parser.add_argument(
        "--round0-bundle",
        default=str(DEFAULT_ROUND0_BUNDLE),
        help="Path to Round 0 canonical model_bundle.json",
    )
    parser.add_argument(
        "--round1-bundle",
        required=True,
        help="Path to Round 1 canonical model_bundle.json",
    )
    parser.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_DATASET_DIR),
        help="Path to processed Phase 1 dataset directory",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(DEFAULT_SPLITS),
        choices=("train", "val", "test"),
        help="Dataset split(s) to evaluate (default: test)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for comparison_report.{json,md} and prediction CSVs",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Do not write report or CSV files to disk",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Write JSON/Markdown reports without per-row prediction CSVs",
    )
    parser.add_argument(
        "--approval-file",
        default=str(DEFAULT_APPROVAL_PATH),
        help="Dataset approval record to include in report metadata",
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
        result = evaluate_round_comparison(
            round0_bundle=args.round0_bundle,
            round1_bundle=args.round1_bundle,
            dataset_dir=args.dataset_dir,
            splits=args.splits,
            output_dir=None if args.no_write else args.output_dir,
            approval_path=args.approval_file,
            write_predictions_csv=not args.no_csv,
        )
    except AIEngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = result.report
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    r0 = report["bundles"]["round0"]
    r1 = report["bundles"]["round1"]
    pd_info = report["parameter_delta"]
    print("Round comparison PASSED")
    print(
        f"  Round {r0['round']} ({r0['created_by']}, threshold={r0['threshold']}) -> "
        f"Round {r1['round']} ({r1['created_by']}, threshold={r1['threshold']})"
    )
    print(
        f"  parameter delta: kernel_l2={pd_info['kernel_l2_norm']:.6f} | "
        f"max_|dK|={pd_info['kernel_max_abs_change']:.6f} | "
        f"|dB|={pd_info['bias_abs_change']:.6f}"
    )
    for split_name in report["evaluated_splits"]:
        sp = report["splits"][split_name]
        o0 = sp["round0"]["overall"]
        o1 = sp["round1"]["overall"]
        od = sp["metric_delta"]["overall"]
        fl = sp["prediction_flips"]
        print(f"  split={split_name} ({sp['rows']} rows):")
        print(
            f"    R0: acc={o0['accuracy']:.4f} prec={o0['precision']:.4f} "
            f"rec={o0['recall']:.4f} f1={o0['f1']:.4f} fpr={o0['false_positive_rate']:.4f} "
            f"roc_auc={o0['roc_auc']} pr_auc={o0['pr_auc']}"
        )
        print(
            f"    R1: acc={o1['accuracy']:.4f} prec={o1['precision']:.4f} "
            f"rec={o1['recall']:.4f} f1={o1['f1']:.4f} fpr={o1['false_positive_rate']:.4f} "
            f"roc_auc={o1['roc_auc']} pr_auc={o1['pr_auc']}"
        )
        print(
            f"    delta: dF1={od['f1']:+.4f} dRec={od['recall']:+.4f} "
            f"dPrec={od['precision']:+.4f} dFPR={od['false_positive_rate']:+.4f} | "
            f"flips={fl['changed_predictions']} (0->1:{fl['flipped_0_to_1']}, 1->0:{fl['flipped_1_to_0']})"
        )
    if result.files:
        print(f"  outputs: {', '.join(str(p) for p in result.files.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
