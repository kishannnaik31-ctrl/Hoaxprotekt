# Hoaxprotekt Scam Classifier — Model & Feature Specification (Proposed, Phase 0)

> **Status:** design contract for Phase 2. No model has been trained yet in `ai-engine/`.
> Values marked *proposed* may change before training, but any change to feature extraction
> requires a new `feature_spec_version`.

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
- Hash collisions with differing signs must be included in the tests.
- The golden vectors and both reference implementations are **not yet written**
  (Phase 2 work). This document is the contract they will be tested against.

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

## 4. Planned training setup (Phase 2, not yet performed)

Training must not start until the dataset review in Phase 1 is accepted by the team.

| Item | Proposed value |
| --- | --- |
| Framework | TensorFlow / Keras (Google Colab, Python 3.10+) |
| Input | float32 `[batch, 2048]` from `hoaxprotekt-hash-v1` |
| Architecture | `Dense(1, activation="sigmoid", use_bias=True)` with input dim 2048 |
| Loss | Binary cross-entropy |
| Optimizer | Adam, initial learning rate `0.01` (or `0.001`; tune on validation) |
| Batch size | 64 |
| Epochs | Up to 30 with early stopping (patience 3) on validation loss (monitor `val_loss` or `val_auc`) |
| Class weighting | `class_weight` computed from the **train** split only |
| Random seed | 42 (Python, NumPy, TensorFlow) |
| Splits | Use `train.csv` / `val.csv` / `test.csv` from the Phase 1 pipeline; never merge splits; never resample before splitting |
| Metrics | Accuracy, precision, recall, F1, ROC-AUC, PR-AUC on validation; test split evaluated once after freezing threshold |
| Leakage guard | Duplicates removed before splitting; no test data in feature statistics, threshold selection or class weights |

Evaluation notes for Phase 2:

- Report per-category results (internship / course / certification) where categories exist.
- Report confusion matrix and error examples on validation; do not tune on the test split.
- Label quality is **not validated** by `ai-engine/`; public dataset labels are noisy and
  domain-shifted. Report this limitation alongside every metric.

## 5. Export and deployment path

1. Train in Colab, select the checkpoint by validation performance.
2. Convert `keras` weights to the canonical JSON bundle described in
   [`weight_format.md`](weight_format.md) (kernel as a length-2048 list, bias scalar,
   threshold, feature spec version, metadata).
3. Extension performs feature extraction locally and loads the bundle with TensorFlow.js
   for on-device inference.
4. For federated learning, the Python FastAPI backend aggregates client-submitted weight
   updates with FedAvg and redistributes a new bundle. Messages are never uploaded.
5. `feature_spec_version` and `feature_dim` must match everywhere; mismatches are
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
