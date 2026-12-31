#!/usr/bin/env python3
"""Regenerate the shared Python/JavaScript golden feature vectors.

Usage (from ``ai-engine/``)::

    python scripts/build_golden_vectors.py

The output file ``tests/golden/feature_golden_vectors.json`` is committed so
that both the Python and TypeScript/JavaScript test suites check the exact same
vectors.  The values are produced only by the Python reference extractor; the
JavaScript implementation is tested against the file and never used to create
it, so a bug in one language cannot silently cancel out a bug in the other.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.features import (  # noqa: E402
    FEATURE_DIM,
    FEATURE_DTYPE,
    FEATURE_SPEC_VERSION,
    HASH_SEED,
    extract_features,
    murmurhash3_x86_32,
)

OUTPUT_PATH = ROOT / "tests" / "golden" / "feature_golden_vectors.json"


def _find_collision() -> tuple[str, str, int]:
    """Find two ASCII tokens whose ``w1:`` keys hash to the same bucket.

    Note: under ``hoaxprotekt-hash-v1`` the bucket is ``h & 0x7FF`` and the sign
    is ``+1`` iff ``h & 1 == 0``.  Because bit 0 is part of the bucket, every
    key hashed into a given bucket has the same sign (even buckets are always
    positive, odd buckets always negative), so an opposite-sign collision
    cannot occur in v1.  This helper therefore returns same-sign collisions.
    """
    seen: dict[int, tuple[str, int]] = {}
    for index in range(100_000):
        token = f"t{index}"
        h = murmurhash3_x86_32(("w1:" + token).encode("utf-8"), HASH_SEED)
        bucket = h & 0x7FF
        previous = seen.get(bucket)
        if previous is not None and previous[0] != token:
            return previous[0], token, bucket
        seen.setdefault(bucket, (token, h))
    raise RuntimeError("Could not find a hash collision")


def _cases() -> list[dict[str, str]]:
    long_parts: list[str] = []
    for i in range(45):
        long_parts.append(
            f"students apply now for internship opportunity {i} at company "
            f"example{i} stipend 5000 certificate included"
        )
    long_parts.extend(f"uniquetoken{i}" for i in range(150))
    long_message = " ".join(long_parts)

    first, second, bucket = _find_collision()
    collision_text = f"{first} {second} {first}"

    return [
        {"name": "empty", "text": ""},
        {"name": "whitespace_only", "text": " \t\n\r "},
        {"name": "punctuation_only", "text": "!!! ... --- ??? ;;; @@@ ###"},
        {"name": "single_token", "text": "internship"},
        {"name": "repeated_words", "text": "verify verify verify account account"},
        {"name": "mixed_case", "text": "Verify ACCOUNT Now verify account NOW"},
        {"name": "url_and_email", "text": "Visit https://secure-login.example.com/verify?token=abc123 or email support@example.com now"},
        {"name": "numbers_and_currency", "text": "Pay Rs. 2,500 or $99 fee before 2026-12-31, 100% guaranteed"},
        {"name": "accented_characters", "text": "Café naïve résumé — Übung Straße"},
        {"name": "emoji", "text": "🎉 Congratulations 🚀 apply now 💰 offer"},
        {"name": "non_latin_scripts", "text": "नमस्ते दुनिया 你好世界"},
        {"name": "punctuation_between_tokens", "text": "apply...now, apply--now; apply\nnow"},
        {"name": "fullwidth_compatibility", "text": "ＡＰＰＬＹ　ＮＯＷ　１２３"},
        {"name": "collision_same_bucket", "text": collision_text},
        {"name": "collision_accumulation", "text": f"{first} {second} {first} {second} {first}"},
        {"name": "long_message", "text": long_message},
    ]


def build_golden() -> dict:
    first, second, bucket = _find_collision()
    cases = []
    for case in _cases():
        vector = extract_features(case["text"]).astype(FEATURE_DTYPE, copy=False)
        assert vector.shape == (FEATURE_DIM,)
        nonzero = [
            [int(index), float(vector[index])]
            for index in np.nonzero(vector)[0].tolist()
        ]
        cases.append(
            {
                "name": case["name"],
                "text": case["text"],
                "nonzero_count": len(nonzero),
                "nonzero": nonzero,
                "sha256_float32_le": hashlib.sha256(vector.astype("<f4").tobytes()).hexdigest(),
            }
        )

    hash_check_strings = [
        "",
        "foo",
        "hello",
        "hello, world!",
        "w1:verify",
        "w2:verify account",
        "café",
    ]
    hash_checks = [
        {
            "text": value,
            "utf8_hex": value.encode("utf-8").hex(),
            "unsigned": murmurhash3_x86_32(value.encode("utf-8"), HASH_SEED),
        }
        for value in hash_check_strings
    ]

    bucket_first = murmurhash3_x86_32(("w1:" + first).encode("utf-8"), HASH_SEED)
    bucket_second = murmurhash3_x86_32(("w1:" + second).encode("utf-8"), HASH_SEED)
    return {
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "feature_dim": FEATURE_DIM,
        "dtype": "float32",
        "hash": "murmurhash3_x86_32",
        "seed": HASH_SEED,
        "generated_by": "ai_engine.features.extract_features (Python reference)",
        "hash_checks": hash_checks,
        "hash_collision": {
            "tokens": [first, second],
            "keys": ["w1:" + first, "w1:" + second],
            "hashes": [bucket_first, bucket_second],
            "bucket": bucket,
            "signs": [1 if (bucket_first & 1) == 0 else -1, 1 if (bucket_second & 1) == 0 else -1],
            "same_bucket": (bucket_first & 0x7FF) == (bucket_second & 0x7FF),
            "opposite_sign_collision_possible": False,
            "note": (
                "Under v1 the bucket is h & 0x7FF and the sign is +1 iff h & 1 == 0. "
                "Bit 0 is part of the bucket, so every key in a given bucket has the same "
                "sign: even buckets are always positive, odd buckets always negative. "
                "Opposite-sign collisions within one bucket cannot occur; these two keys "
                "collide in the same bucket with the same sign and their contributions add."
            ),
        },
        "cases": cases,
    }


def main() -> int:
    golden = build_golden()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(golden, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {OUTPUT_PATH.relative_to(ROOT)} with {len(golden['cases'])} cases "
        f"({OUTPUT_PATH.stat().st_size} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
