#!/usr/bin/env python3
"""Regenerate synthetic inference parity fixtures for Python and JavaScript.

Usage (from ``ai-engine/``)::

    python scripts/build_inference_golden_vectors.py

The bundle written here is a deterministic, hand-constructed *synthetic* weight
vector used only to test bundle serialisation, reload, Python/JS inference
parity and threshold handling.  It is NOT a trained model and must never be
used for real scam predictions or described as one.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.bundle import build_bundle, predict_probability, predict_text  # noqa: E402
from ai_engine.features import FEATURE_DIM, extract_features  # noqa: E402

OUTPUT_PATH = ROOT / "tests" / "golden" / "inference_golden_vectors.json"
SYNTHETIC_BUNDLE_PATH = ROOT / "tests" / "golden" / "synthetic_test_bundle.json"

TEXTS = [
    "",
    "!!!",
    "internship",
    "Verify ACCOUNT Now verify account NOW",
    "Visit https://secure-login.example.com/verify?token=abc123 or email support@example.com now",
    "Pay Rs. 2,500 registration fee to confirm your internship offer",
    "Café naïve résumé — Übung Straße",
    "🎉 Congratulations 🚀 apply now 💰 offer",
    "नमस्ते दुनिया 你好世界",
    "t40 t53 t40",
    "students apply now for internship opportunity 0 at company example0 stipend 5000 certificate included",
]


def synthetic_kernel() -> list[float]:
    """Deterministic pseudo-random synthetic weights (not trained)."""
    values: list[float] = []
    for index in range(FEATURE_DIM):
        raw = math.sin(index * 0.37) * 0.02 + ((index % 7) - 3) * 0.005
        values.append(float(np.float32(raw)))
    return values


def build() -> tuple[dict, dict]:
    bundle = build_bundle(
        kernel=synthetic_kernel(),
        bias=float(np.float32(0.15)),
        threshold=0.535,
        round=0,
        created_by="training",
        notes=(
            "SYNTHETIC deterministic test bundle for serialization/parity tests only; "
            "not a trained model."
        ),
    )
    cases = []
    for index, text in enumerate(TEXTS):
        features = extract_features(text)
        probability = predict_probability(features, bundle)
        case_probability, label = predict_text(text, bundle)
        assert probability == case_probability
        cases.append(
            {
                "name": f"case_{index}",
                "text": text,
                "expected_probability": probability,
                "expected_label": label,
            }
        )
    golden = {
        "schema": "hoaxprotekt.inference-golden-v1",
        "note": (
            "Synthetic weights only. Used to verify bundle validation, reload and "
            "Python vs JavaScript/TensorFlow.js inference parity; never evidence of "
            "real-world model accuracy."
        ),
        "threshold": bundle["threshold"],
        "weights": bundle["weights"],
        "cases": cases,
    }
    return bundle, golden


def main() -> int:
    bundle, golden = build()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SYNTHETIC_BUNDLE_PATH.write_text(
        json.dumps(bundle, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    OUTPUT_PATH.write_text(
        json.dumps(golden, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"Wrote {SYNTHETIC_BUNDLE_PATH.relative_to(ROOT)} and "
        f"{OUTPUT_PATH.relative_to(ROOT)} with {len(golden['cases'])} cases"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
