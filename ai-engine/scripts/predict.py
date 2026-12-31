#!/usr/bin/env python3
"""Run local inference with a canonical JSON model bundle.

Examples (from ``ai-engine/``)::

    python scripts/predict.py --bundle artifacts/phase2/model_bundle.json --text "Pay the registration fee now"
    python scripts/predict.py --bundle artifacts/phase2/model_bundle.json --sanity

The message text is processed locally by ``hoaxprotekt-hash-v1``, is never
printed back or written to disk, and is never sent anywhere by this script.
``--sanity`` runs the hand-written synthetic examples (not dataset rows and not
evidence of real-world accuracy).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.bundle import load_bundle, predict_text  # noqa: E402
from ai_engine.errors import AIEngineError  # noqa: E402
from ai_engine.sanity_examples import (  # noqa: E402
    SYNTHETIC_SANITY_NOTE,
    run_sanity_predictions,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local bundle inference (hoaxprotekt-hash-v1 + canonical linear bundle)."
    )
    parser.add_argument("--bundle", required=True, help="Path to canonical model_bundle.json")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Message text to classify locally (not echoed)")
    group.add_argument(
        "--sanity",
        action="store_true",
        help="Run hand-written synthetic sanity examples (not real dataset evaluation)",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        bundle = load_bundle(args.bundle)
        if args.text is not None:
            probability, label = predict_text(args.text, bundle)
            payload = {
                "probability": probability,
                "threshold": bundle["threshold"],
                "label": label,
                "note": "Screening signal only; not proof that an offer is fraudulent.",
            }
            if args.json:
                print(json.dumps(payload, ensure_ascii=False))
            else:
                print(f"scam_probability: {probability:.6f}")
                print(f"threshold: {bundle['threshold']}")
                print(f"predicted_label: {label} ({'scam' if label == 1 else 'legitimate'})")
                print("note: screening signal only; not proof that an offer is fraudulent.")
            return 0

        results = run_sanity_predictions(bundle)
        payload = {
            "note": SYNTHETIC_SANITY_NOTE,
            "threshold": bundle["threshold"],
            "examples": results,
        }
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        print(SYNTHETIC_SANITY_NOTE)
        print(f"threshold: {bundle['threshold']}")
        print(f"{'example':24s} {'input category':44s} {'probability':>11s} {'label':>5s}")
        for item in results:
            print(
                f"{item['name']:24s} {item['category']:44s} "
                f"{item['probability']:11.6f} {item['label']:5d}"
            )
        return 0
    except AIEngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
