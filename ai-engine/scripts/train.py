#!/usr/bin/env python3
"""Run gated Phase 2 training and evaluation from the processed merged dataset.

Training is **blocked** until ``docs/dataset_approval.json`` records team
approval of the Phase 1 dataset review (``approved: true`` with
``approved_by``, ``approved_at`` and a matching quality report SHA-256).
Exit codes: 0 success, 2 error, 3 blocked by the dataset approval gate.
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
from ai_engine.errors import AIEngineError, DatasetApprovalError  # noqa: E402
from ai_engine.training import TrainingConfig, run_training  # noqa: E402


def _parse_learning_rates(value: str) -> tuple[float, ...]:
    rates = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not rates:
        raise argparse.ArgumentTypeError("at least one learning rate is required")
    for rate in rates:
        if not (rate > 0):
            raise argparse.ArgumentTypeError("learning rates must be positive")
    return rates


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2 training: gated by docs/dataset_approval.json; trains the fixed "
            "2048->1 sigmoid model, selects the threshold on validation only, evaluates "
            "the test split once, exports the canonical JSON bundle and verifies reload."
        )
    )
    parser.add_argument("--dataset-dir", default="dataset/processed/merged")
    parser.add_argument("--output-dir", default="artifacts/phase2")
    parser.add_argument("--approval-file", default=str(DEFAULT_APPROVAL_PATH))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--learning-rates", type=_parse_learning_rates, default=(0.01, 0.001))
    parser.add_argument("--target-recall", type=float, default=0.85)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = TrainingConfig(
        dataset_dir=Path(args.dataset_dir),
        output_dir=Path(args.output_dir),
        approval_path=Path(args.approval_file),
        seed=args.seed,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        learning_rates=args.learning_rates,
        target_recall=args.target_recall,
    )
    try:
        result = run_training(config)
    except DatasetApprovalError as exc:
        print("BLOCKED: dataset approval has not been recorded.", file=sys.stderr)
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except AIEngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = result.report
    threshold = report["threshold_selection"]["chosen_threshold"]
    test = report["test"]["overall"]
    print(f"Training completed -> {config.output_dir}")
    print(
        f"  dataset: {report['dataset']['total_rows']} rows "
        f"(train {report['dataset']['splits']['train']['rows']}, "
        f"val {report['dataset']['splits']['val']['rows']}, "
        f"test {report['dataset']['splits']['test']['rows']})"
    )
    print(
        f"  selected learning rate: {report['selected_candidate']['learning_rate']} | "
        f"best epoch: {report['selected_candidate']['best_epoch']} | "
        f"best val loss: {report['selected_candidate']['best_val_loss']:.6f}"
    )
    print(
        f"  chosen threshold (validation only): {threshold} | "
        f"val recall {report['validation']['at_chosen_threshold']['recall']:.4f} | "
        f"val precision {report['validation']['at_chosen_threshold']['precision']:.4f}"
    )
    print(
        f"  test @ {threshold}: accuracy {test['accuracy']:.4f} | precision {test['precision']:.4f} | "
        f"recall {test['recall']:.4f} | f1 {test['f1']:.4f} | "
        f"roc_auc {test['roc_auc']} | pr_auc {test['pr_auc']}"
    )
    print(
        f"  bundle: {result.files['bundle']} (sha256 {report['bundle_export']['sha256'][:16]}...) | "
        f"reload passed: {report['reload_verification']['passed']}"
    )
    print(f"  report: {result.files['report_json']}")
    print(json.dumps({"test_metrics": test}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
