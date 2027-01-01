#!/usr/bin/env python3
"""CLI for generating local Hoaxprotekt client updates without network I/O."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.errors import AIEngineError  # noqa: E402
from ai_engine.local_client import (  # noqa: E402
    DEFAULT_APPROVAL_PATH,
    DEFAULT_MAX_CLIENT_EXAMPLES,
    DEFAULT_MIN_CLIENT_EXAMPLES,
    DEFAULT_OUTPUT_DIR,
    LocalClientTrainingError,
    generate_single_csv_client_update,
    generate_three_csv_client_updates,
    generate_three_simulated_client_updates,
)
from ai_engine.update_validation import ClientUpdateValidationError  # noqa: E402


def _parse_client_csv(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use CLIENT_ID=PATH for each --client-csv argument.")
    client_id, raw_path = value.split("=", 1)
    if not client_id or not raw_path:
        raise argparse.ArgumentTypeError("Use CLIENT_ID=PATH for each --client-csv argument.")
    return client_id, Path(raw_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    simulate = subparsers.add_parser("simulate", help="Partition the approved train split into three clients.")
    simulate.add_argument("--model-id", required=True, help="Model identifier supplied by the backend contract.")
    simulate.add_argument("--dataset-dir", default="dataset/processed/merged")
    simulate.add_argument("--approval-path", default=str(DEFAULT_APPROVAL_PATH))
    simulate.add_argument("--bundle", default="artifacts/phase2/model_bundle.json")
    simulate.add_argument("--client-ids", nargs=3, default=["client-1", "client-2", "client-3"])
    simulate.add_argument("--round", type=int, required=True, help="Exact round value agreed with the backend team.")
    simulate.add_argument("--seed", type=int, default=42)
    simulate.add_argument("--min-examples", type=int, default=DEFAULT_MIN_CLIENT_EXAMPLES)
    simulate.add_argument("--max-examples", type=int, default=DEFAULT_MAX_CLIENT_EXAMPLES)
    simulate.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))

    csv_mode = subparsers.add_parser("csv", help="Use three independent client CSV files.")
    csv_mode.add_argument("--model-id", required=True)
    csv_mode.add_argument("--client-csv", action="append", type=_parse_client_csv, required=True)
    csv_mode.add_argument("--bundle", default="artifacts/phase2/model_bundle.json")
    csv_mode.add_argument("--round", type=int, required=True, help="Exact round value agreed with the backend team.")
    csv_mode.add_argument("--seed", type=int, default=42)
    csv_mode.add_argument("--min-examples", type=int, default=DEFAULT_MIN_CLIENT_EXAMPLES)
    csv_mode.add_argument("--max-examples", type=int, default=DEFAULT_MAX_CLIENT_EXAMPLES)
    csv_mode.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))

    client_mode = subparsers.add_parser("client", help="Use one independent client CSV file.")
    client_mode.add_argument("--client-id", required=True, help="Client identifier.")
    client_mode.add_argument("--client-csv", type=Path, required=True, help="Path to client CSV file.")
    client_mode.add_argument("--model-id", required=True, help="Model identifier supplied by the backend contract.")
    client_mode.add_argument("--bundle", default="artifacts/phase2/model_bundle.json")
    client_mode.add_argument("--round", type=int, required=True, help="Exact round value agreed with the backend team.")
    client_mode.add_argument("--seed", type=int, default=42)
    client_mode.add_argument("--min-examples", type=int, default=DEFAULT_MIN_CLIENT_EXAMPLES)
    client_mode.add_argument("--max-examples", type=int, default=DEFAULT_MAX_CLIENT_EXAMPLES)
    client_mode.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))

    args = parser.parse_args()
    try:
        if args.mode == "simulate":
            results = generate_three_simulated_client_updates(
                dataset_dir=args.dataset_dir,
                approval_path=args.approval_path,
                bundle_path=args.bundle,
                model_id=args.model_id,
                client_ids=args.client_ids,
                target_round=args.round,
                output_dir=args.output_dir,
                seed=args.seed,
                min_examples=args.min_examples,
                max_examples=args.max_examples,
            )
        elif args.mode == "csv":
            client_csvs = dict(args.client_csv)
            results = generate_three_csv_client_updates(
                client_csvs,
                bundle_path=args.bundle,
                model_id=args.model_id,
                target_round=args.round,
                output_dir=args.output_dir,
                seed=args.seed,
                min_examples=args.min_examples,
                max_examples=args.max_examples,
            )
        else:
            results = [
                generate_single_csv_client_update(
                    client_id=args.client_id,
                    csv_path=args.client_csv,
                    bundle_path=args.bundle,
                    model_id=args.model_id,
                    target_round=args.round,
                    output_dir=args.output_dir,
                    seed=args.seed,
                    min_examples=args.min_examples,
                    max_examples=args.max_examples,
                )
            ]
    except (LocalClientTrainingError, ClientUpdateValidationError, AIEngineError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    summary = [
        {
            "client_id": item["report"]["client_id"],
            "original_num_examples": item["report"]["original_num_examples"],
            "num_examples": item["report"]["num_examples"],
            "safe_count": item["report"]["safe_count"],
            "scam_count": item["report"]["scam_count"],
            "payload_file": str(item["payload_path"]),
            "report_file": str(item["report_path"]),
            "kernel_length": item["report"]["kernel_length"],
            "bias_count": item["report"]["bias_count"],
            "payload_sha256": item["report"]["payload_sha256"],
        }
        for item in results
    ]
    print(json.dumps({"generated_updates": summary, "network_submission": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
