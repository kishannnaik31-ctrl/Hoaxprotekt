#!/usr/bin/env python3
"""Run Phase 3B controlled local-training experiments from Round 0 bundle."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.approval import DEFAULT_APPROVAL_PATH  # noqa: E402
from ai_engine.errors import AIEngineError, DatasetApprovalError  # noqa: E402
from ai_engine.local_experiments import (  # noqa: E402
    DEFAULT_DATASET_DIR,
    DEFAULT_OUTPUT_DIR,
    LOCAL_SEED,
    ROUND0_BUNDLE_PATH,
    run_local_training_experiments,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--bundle-path", default=str(ROUND0_BUNDLE_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--approval-file", default=str(DEFAULT_APPROVAL_PATH))
    parser.add_argument("--seed", type=int, default=LOCAL_SEED)
    args = parser.parse_args(argv)

    try:
        summary = run_local_training_experiments(
            dataset_dir=args.dataset_dir,
            bundle_path=args.bundle_path,
            output_dir=args.output_dir,
            approval_path=args.approval_file,
            seed=args.seed,
        )
    except DatasetApprovalError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 3
    except AIEngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"Phase 3B experiments completed -> {args.output_dir}")
    print(f"  Round 0 SHA-256 unchanged: {summary['round0_integrity']['unchanged']}")
    print(
        f"  {'ID':3s} {'N':>4s} {'BS':>3s} {'Safe/Scam':>9s} {'InitLoss':>10s} "
        f"{'FinalLoss':>10s} {'KernL2':>10s} {'Max|dK|':>10s} {'|dB|':>10s} {'>100':>5s}"
    )
    for exp in summary["experiments"]:
        ds = exp["dataset"]
        m = exp["metrics"]
        km = exp["kernel_movement"]
        bm = exp["bias_movement"]
        exceeds = km["exceeds_abs_100"] or bm["exceeds_abs_100"]
        print(
            f"  {exp['experiment_id']:3s} {exp['num_examples']:4d} "
            f"{exp['training_config']['batch_size']:3d} "
            f"{ds['safe_count']:>4d}/{ds['scam_count']:<4d} "
            f"{m['initial_loss']:10.6f} {m['final_loss']:10.6f} "
            f"{km['l2_norm']:10.6f} {km['max_abs_change']:10.6f} "
            f"{bm['abs_change']:10.6f} {str(exceeds):>5s}"
        )
    agg = summary["aggregates"]
    print(
        f"  max_kernel_l2={agg['max_kernel_l2_norm']:.6f} ({agg['max_kernel_l2_experiment']}) | "
        f"max_|dK|={agg['max_abs_kernel_change']:.6f} ({agg['max_abs_kernel_change_experiment']}) | "
        f"max_|dB|={agg['max_abs_bias_change']:.6f} ({agg['max_abs_bias_change_experiment']}) | "
        f"max_|w|={agg['max_resulting_abs_weight']:.6f} ({agg['max_resulting_abs_weight_experiment']}) | "
        f"any>100={agg['any_value_exceeds_abs_100']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
