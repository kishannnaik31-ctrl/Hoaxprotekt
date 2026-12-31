# Hoaxprotekt Scam Classifier — Model & Feature Specification (Proposed, Phase 0)

> **Status (Phase 2 update):** the contracts below are implemented in `ai_engine/` and
> `client/`, and the fixed architecture, feature extractor and canonical bundle format are
> verified by tests. **No model has been trained on the real dataset yet** because the
> required team acceptance of the Phase 1 dataset review is not recorded
> (`docs/dataset_approval.json` has `approved: false`). Training is blocked until that
> approval is recorded; see `docs/phase2_report.md`.
>
> Any change to feature extraction requires a new `feature_spec_version`; the model
> architecture, 2048 dimensions and `hoaxprotekt-hash-v1` identifier are fixed for this
> phase.

## 1. Task

Binary text classification of student-facing opportunity messages (internships, jobs,
courses, certifications) into:

| Label | Meaning |
| ---: | --- |
| `1` | Scam / fraudulent / fake opportunity (positive class) |
| `0` | Legitimate / non-scam (negative class) |

The model is a **screening signal**, not proof that an offer is fraudulent.

## 2. Model architecture (proposed)

A lightweight logistic-regression-style neural network implemented in Keras:

```text
Input("features"): float32[batch, 2048]
        │
Dense(units=1, activation="sigmoid", use_bias=True, name="logit")
        │
Output("scam_probability"): float32[batch, 1]   # p(scam | features)
```

Mathematically this is logistic regression:

```text
z = x · w + b                       # w: 2048-vector (kernel), b: scalar (bias)
p = sigmoid(z) = 1 / (1 + exp(-z))  # scam probability in [0, 1]
```

| Property | Value |
| --- | --- |
| Parameters | `2048 × 1` kernel + `1` bias = **2049** |
| Parameter size | ~8 KB as float32 (about 4 KB more as float16, not used) |
| Input dimension | 2048 (`feature_dim = 2048`) |
| Output | 1 probability per message |
| Feature spec id | `hoaxprotekt-hash-v1` |

A single dense layer is chosen so the model is small enough for in-browser inference with
TensorFlow.js and simple enough for direct parameter averaging with FedAvg.

### Decision rule

```text
label = 1  if p >= threshold, else 0
```

`threshold = 0.5` is the initial default. In Phase 2 it should be tuned on the
**validation** split only (for example, to reach a chosen recall target), recorded in the
weight bundle, and then kept fixed for the test split. The final operating threshold is
not yet decided.

## 3. Model input — feature extraction v1 (`hoaxprotekt-hash-v1`)

Feature extraction runs **locally** (browser extension in JavaScript, Python for training
and reference checks). The original message must never be sent to the backend. Both
implementations must produce the same 2048-dimension vector for the same input string.

The algorithm is fully specified below so that it can be implemented identically in
Python and JavaScript without fitting a vocabulary or storing IDF tables.

### 3.1 Steps

Given a raw message string `message`:

1. **Unicode normalisation.** Apply Unicode NFKC (`unicodedata.normalize("NFKC", text)`
   in Python, `text.normalize("NFKC")` in JavaScript).
2. **Lowercase.** Apply locale-independent lowercase (Python `str.lower()`,
   JavaScript `String.prototype.toLowerCase()`).
3. **Tokenise.** Split into tokens that are maximal runs of ASCII letters and digits:
   `[a-z0-9]+`.
   - Python: `re.findall(r"[a-z0-9]+", text)`.
   - JavaScript: `text.match(/[a-z0-9]+/g) ?? []`.
   - All other characters (punctuation, whitespace, emoji, non-ASCII letters) act as
     token separators. An empty token list yields the zero vector.
4. **Build feature keys with counts.**
   - For each distinct token `t`: key `"w1:" + t`, with occurrence count `c(t)`.
   - For each distinct adjacent token pair `(t_i, t_{i+1})`: key
     `"w2:" + t_i + " " + t_{i+1}`, with occurrence count `c(pair)`.
   - Bigrams are formed from the full token sequence (every adjacent pair, including
     pairs across punctuation/whitespace). Only unigrams and word bigrams are used in v1;
     there are no character n-grams and no hand-crafted indicator features.
5. **Weight.** For each key with count `c >= 1`: `value = 1 + ln(c)` (sublinear term
   frequency).
6. **Signed feature hashing into 2048 buckets.**
   - Hash the UTF-8 bytes of the key with **MurmurHash3 x86 32-bit** (the variant used
     by `mmh3.hash(key, seed=0, signed=False)`), seed `0`, producing unsigned 32-bit `h`.
   - Bucket index: `bucket = h & 0x7FF` (equivalently `h mod 2048`).
   - Sign: `+1` if `(h & 1) == 0`, otherwise `-1`.
   - Accumulate: `x[bucket] += sign * value`.
   - The namespacing prefixes `w1:` and `w2:` keep unigram and bigram keys distinct.
     Collisions are expected and accepted (this is the hashing trick).
7. **L2 normalisation.** Let `n = sqrt(sum(x_i^2))`.
   - If `n > 0`: `x_i = x_i / n` for all `i`.
   - If `n == 0` (for example, an empty message): `x` is the zero vector.
   - Accumulate in double precision and cast the final 2048 values to `float32`.
8. **Output.** `x` is a `float32` vector of length exactly 2048. `x[bucket]` is multiplied
   by `kernel[bucket]` in the model.

### 3.2 Why this design

- **No fitted vocabulary / IDF table to ship:** the extension only needs the hash
  function and the 2048 weights, which keeps the payload tiny.
- **Deterministic parity:** hashing, tokenisation, weighting and normalisation are
  arithmetic, so Python and JavaScript can be checked against each other bit-for-bit
  (within float32 rounding).
- **Signed hashing** reduces systematic collision bias compared with unsigned hashing.

### 3.3 Parity requirements (Phase 2 implementation gate)

- Python reference implementation and JavaScript implementation must agree on a shared
  set of golden test vectors (including empty text, punctuation-only text, repeated words,
  uppercase/mixed case, URLs, numbers, accented letters, emoji, very long text, and
  messages where hashing buckets collide by construction).
- Feature vectors must match exactly as float32 arrays; the resulting probability must
  match within `1e-5` absolute tolerance against the reference Python model.
- Hash collision tests use same-bucket collisions. Under the v1 formulas,
  `bucket = h & 0x7FF` includes bit 0 and the sign is `+1` iff `h & 1 == 0`, so bucket
  parity fixes the sign (even bucket -> `+1`, odd bucket -> `-1`). Opposite-sign
  collisions within one bucket are mathematically impossible in v1 without changing the
  algorithm; this corrects the earlier "differing signs" requirement, which was
  inconsistent with the v1 formula.
- Golden vectors and both reference implementations now exist:
  `ai_engine/features.py`, `client/features.ts` and
  `tests/golden/feature_golden_vectors.json` (16 cases: empty, whitespace, punctuation,
  single/repeated words, mixed case, URL/email, numbers/currency, accented characters,
  emoji, non-Latin zero vectors, punctuation-separated bigrams, full-width NFKC, long
  text, and same-bucket collision/accumulation). Python and JavaScript vectors are
  compared bit-for-bit as float32 SHA-256, and Python vs TensorFlow.js probabilities are
  compared within `1e-5` absolute tolerance on a synthetic test bundle.

### 3.4 Known limitations of v1

- ASCII-only tokens: text in non-Latin scripts or messages relying on Unicode letters
  produce few or no tokens. Character n-grams or script-specific tokenisation are future
  work and require a version bump.
- No semantic features (domains, phone numbers, payment requests); these can be added
  later as additional namespaced keys (`w1:`, `w2:`, future `lex:`), with a version bump.
- Case, spacing and obfuscation variants (`"fr33"`, zero-width characters) may evade the
  hashed features. NFKC normalisation removes compatibility variants but not all evasions.
- The feature vector and model probabilities are not privacy-proof: model updates derived
  from user data can leak some information in theory. See `docs/weight_format.md` for the
  current threat-model notes and future privacy options.

## 4. Training setup (implemented; real training blocked pending dataset approval)

Training must not start until the dataset review in Phase 1 is accepted by the team.
The gate is implemented in `ai_engine/approval.py` and checked by `scripts/train.py` and
`notebooks/phase2_train_colab.ipynb`: it reads `docs/dataset_approval.json` and requires
`approved: true`, non-empty `approved_by` / `approved_at`, `dataset` matching the
training directory, and `quality_report_sha256` matching that dataset's current
`quality_report.json`. Without a valid record, training exits with code `3`, prints
`BLOCKED`, reads no data and creates no output directory. The repository template is
intentionally `approved: false`.

| Item | Value / implementation |
| --- | --- |
| Framework | TensorFlow / Keras (`requirements-train.txt`; verified with `tensorflow-cpu` 2.22.1 / Keras 3.16.0 on Python 3.13, also suitable for Google Colab) |
| Input | `Input(shape=(2048,), dtype="float32", name="features")`, float32 `[batch, 2048]` from `hoaxprotekt-hash-v1` |
| Architecture | `Dense(1, activation="sigmoid", use_bias=True, name="logit")`; kernel `(2048, 1)` + bias `(1,)` = 2,049 parameters |
| Loss | Binary cross-entropy |
| Optimizer | Adam; candidates `0.01` and `0.001`, both trained with seed 42; the candidate with the lowest best validation loss is selected (tie-break: lower learning rate) |
| Batch size | 64 |
| Epochs | Up to 30 with early stopping (patience 3) on `val_loss`, restoring the best weights |
| Class weighting | Balanced `class_weight` computed from the **train** split only (`sklearn.utils.class_weight.compute_class_weight`) |
| Random seed | 42 (Python, NumPy, TensorFlow); deterministic ops requested |
| Splits | Use `train.csv` / `val.csv` / `test.csv` from the Phase 1 pipeline; never merge splits; never resample before splitting |
| Threshold selection | Validation split only: highest threshold on the `0.05..0.95` grid (step `0.01`) whose validation recall is at least `0.85` (fewest false positives). If no threshold meets the target, fall back to the highest validation F1 (tie-break: precision, then threshold). The chosen threshold is frozen in the bundle before test evaluation. |
| Metrics | Accuracy, precision, recall, F1, ROC-AUC and PR-AUC (average precision) on validation at threshold 0.5 and at the chosen threshold; test split evaluated once with the frozen threshold; confusion matrix, per-category and per-source breakdowns |
| Leakage guard | Duplicates removed before splitting; no test data in feature statistics, threshold selection, class weights or training |
| Entry points | `scripts/train.py` (CLI) and `notebooks/phase2_train_colab.ipynb` (Colab driver); core logic in `ai_engine/training.py`, `ai_engine/model.py`, `ai_engine/metrics.py` |
| Outputs (only after success) | `artifacts/phase2/model_bundle.json` (canonical), `training_report.json`, `training_report.md`, `threshold_analysis.csv`, `test_predictions.csv`, `sanity_predictions.json`; all git-ignored |

Evaluation notes for Phase 2:

- Report per-category results where categories exist. In the merged dataset the only
  categories are `sms` and `job_posting`; internship/course/certification subcategories do
  not exist in the source data and must not be invented.
- Report per-source metrics and confusion matrices; do not tune on the test split.
- Label quality is **not validated** by `ai-engine/`; public dataset labels are noisy and
  domain-shifted. Report this limitation alongside every metric.
- Synthetic sanity examples (`ai_engine/sanity_examples.py`) are hand-written, never used
  for training or evaluation, and are not evidence of real-world accuracy.

## 5. Export and deployment path

1. Train in Colab (or locally) once dataset approval is recorded; select the candidate by
   validation loss and the threshold on validation only.
2. Export the canonical JSON bundle described in [`weight_format.md`](weight_format.md)
   via `ai_engine.model.export_weights_to_bundle` / `ai_engine.bundle.build_bundle`
   (kernel as a length-2048 list first, bias scalar second, threshold, feature spec
   version, metadata). `.keras`/`.h5`/SavedModel files are internal only and are never
   distributed as the model artifact.
3. Reload the exported bundle into a fresh Keras model (`load_bundle_for_inference`) and
   compare predictions on the test inputs (tolerance `1e-5`); this is performed
   automatically by `scripts/train.py`.
4. The extension performs feature extraction locally and loads the bundle with
   TensorFlow.js for on-device inference. The Python loader rejects NaN/Infinity,
   malformed or incompatible bundles; the isolated TypeScript reference validator and
   TensorFlow.js inference path are tested in `client/` (the extension itself lives in
   another module and has not been integration-tested here).
5. For federated learning, the Python FastAPI backend is intended to aggregate
   client-submitted weight updates with FedAvg and redistribute a new bundle. That
   backend and flow are not implemented or tested in this repository yet; messages must
   never be uploaded.
6. `feature_spec_version` and `feature_dim` must match everywhere; mismatches are
   rejected rather than silently coerced.

## 6. Privacy summary

| Stage | Where it happens | What leaves the device |
| --- | --- | --- |
| Feature extraction | Browser extension (JS) | Nothing |
| Inference | Browser extension (TF.js) | Nothing (unless the user explicitly requests a check) |
| Local training / update (Phase 2+) | Client or Colab on local data | Only model parameters (`kernel`, `bias`) and counts |
| Aggregation | FastAPI backend | Receives weight updates only; never raw messages or feature vectors |

Raw message text remains on the user's device. Dataset CSVs produced by this repository
contain original messages and are therefore ignored by git and must not be uploaded to the
backend.
