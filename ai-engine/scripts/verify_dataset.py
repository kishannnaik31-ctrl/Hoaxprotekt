#!/usr/bin/env python3
"""Verify a processed Phase 1 dataset folder and print a counts-only summary."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.approval import (  # noqa: E402
    DEFAULT_APPROVAL_PATH,
    approval_status,
)
from ai_engine.datasets import verify_processed_dataset  # noqa: E402
from ai_engine.errors import AIEngineError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default="dataset/processed/merged")
    parser.add_argument("--approval-file", default=str(DEFAULT_APPROVAL_PATH))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        summary = verify_processed_dataset(args.dataset_dir)
    except AIEngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    approval = approval_status(args.dataset_dir, args.approval_file)
    payload = {"dataset": summary, "approval": approval}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(f"Dataset verification PASSED: {summary['dataset_dir']}")
    print(
        f"  total rows: {summary['total_rows']} | label 0: {summary['label_counts']['0']} | "
        f"label 1: {summary['label_counts']['1']} | positive rate: {summary['positive_rate']}"
    )
    for split, info in summary["splits"].items():
        print(
            f"  {split:5s}: {info['rows']:>6d} rows | label 0: {info['label_counts'].get('0', 0)} | "
            f"label 1: {info['label_counts'].get('1', 0)} | categories: {info['category_counts']}"
        )
    print(f"  duplicate leakage: {summary['duplicate_leakage']}")
    print(f"  quality_report_sha256: {summary['quality_report_sha256']}")
    print(f"Dataset approval: {'APPROVED' if approval['approved'] else 'NOT APPROVED'}")
    print(f"  {approval['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
