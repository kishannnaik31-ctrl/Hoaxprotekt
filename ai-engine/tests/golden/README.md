# Phase 2 synthetic golden vectors

Everything in this directory is **deterministic synthetic test data**, not real dataset
records and not a trained model. No messages here come from `dataset/raw/` or
`dataset/processed/`.

| File | Purpose | Generator |
| --- | --- | --- |
| `feature_golden_vectors.json` | 16 shared Python/JavaScript `hoaxprotekt-hash-v1` feature cases plus known MurmurHash3 checks and collision metadata. | `python scripts/build_golden_vectors.py` |
| `synthetic_test_bundle.json` | Canonical JSON bundle with deterministic synthetic weights (`threshold = 0.535`, `created_by = training`, round 0). For schema, reload and TF.js parity tests only — it is **not** a trained model. | `python scripts/build_inference_golden_vectors.py` |
| `inference_golden_vectors.json` | 11 synthetic-message inference cases (6 positive / 5 negative at the frozen threshold) with Python reference probabilities/labels computed from `synthetic_test_bundle.json`. | `python scripts/build_inference_golden_vectors.py` |

Notes:

- Feature vectors are compared bit-for-bit as float32 via SHA-256 of little-endian float32
  bytes in Python (`tests/test_features.py`) and JavaScript
  (`client/tests/feature_parity.test.ts`).
- Probabilities are compared with absolute tolerance `1e-5` between Python, pure JS and
  TensorFlow.js (`client/tests/tfjs_inference.test.ts`).
- **Collision finding:** v1 defines `bucket = h & 0x7FF` (which includes bit 0) and sign
  `+1` iff `h & 1 == 0`. Bucket parity therefore fixes the sign, so opposite-sign
  collisions inside one bucket are mathematically impossible under v1. The collision
  cases use same-bucket same-sign tokens (`t40`, `t53`, bucket 748) and record
  `opposite_sign_collision_possible: false`; the algorithm was not altered.
- If you edit either generator, re-run it and both test suites (Python and Node). Regenerate
  files in place from the `ai-engine/` root.
