# Hoaxprotekt AI Engine — Integration Handoff (Member 1 → Backend & Extension)

**Date:** 2026-12-31  
**Author:** Member 1 (AI/ML Engine — Pavan Kumar M.)  
**Source Branch:** `feature/ai-engine` (uncommitted local artifacts; nothing pushed)  
**Trained Bundle Status:** **Valid, reload-verified, ready for integration testing (Round 0)**  
**Important:** This model is a **screening signal only**, not proof that an offer or message is fraudulent.

This document is the single integration contract for:
- **Member 2 (Backend / FastAPI + FedAvg)**
- **Member 3 (Chrome Extension / Browser JS + TensorFlow.js)**

Related specs in `ai-engine/docs/`:
- [`model_spec.md`](model_spec.md) — model & feature specification (`hoaxprotekt-hash-v1`)
- [`weight_format.md`](weight_format.md) — canonical JSON bundle & proposed FedAvg protocol
- [`dataset_approval.json`](dataset_approval.json) — Member 1 dataset review approval record
- [`phase2_report.md`](phase2_report.md) — pre-training verification report (superseded for metrics by `artifacts/phase2/training_report.md`)

---

## 1. Trained Model Artifact & Location

| Property | Value |
| --- | --- |
| Local file path | `ai-engine/artifacts/phase2/model_bundle.json` (**git-ignored**; transfer securely out-of-band or via backend model store) |
| File size | `47,891` bytes (~46.8 KB UTF-8 JSON) |
| File SHA-256 | `77515a3b75d59ba80d96d12e4df3cf21157581702f4ed13b9e514cd8805c9c8e` |
| Supporting report | `ai-engine/artifacts/phase2/training_report.json` / `training_report.md` (git-ignored) |
| Validation threshold table | `ai-engine/artifacts/phase2/threshold_analysis.csv` (git-ignored) |
| Test predictions (no message text) | `ai-engine/artifacts/phase2/test_predictions.csv` (git-ignored) |
| Dataset approved | `dataset/processed/merged` (`22,809` rows; `quality_report.json` SHA-256 `1088cb136e2056536a7658e832d530f78df2d792bacce018473acd86ba639ccb`) |
| Approval record | `approved: true`, `approved_by: "Pavan Kumar M."`, `approved_at: "2026-12-31T14:37:13+05:30"` |

**Verified bundle integrity (read-only check):**
- Strict schema validation (`ai_engine.bundle.load_bundle`): **PASS**
- `weights.kernel`: length `2048`, **all finite**, **2,048 non-zero**, min `-13.115736`, max `9.030492`
- `weights.bias`: `-3.4874656200408936` (finite scalar)
- `metadata`: `{"round": 0, "created_by": "training", "notes": "Phase 2 first linear model; features=hoaxprotekt-hash-v1; threshold selected on validation split"}`
- Keras reload parity (all `3,422` test rows, tol `1e-5`): max abs diff `0.000e+00` (original vs reloaded Keras), `2.440e-07` (reloaded Keras vs bundle reference), `0` label mismatches
- Isolated TensorFlow.js parity (`client/inference.ts` + `@tensorflow/tfjs@4.22.0`, 4 test strings): `params=2049`, max abs diff `5.788e-8`, `0` label mismatches

> **Note:** `ai-engine/artifacts/` is git-ignored so dataset-derived artifacts are not accidentally committed. Coordinate secure distribution of `model_bundle.json` (and verify its SHA-256) with Member 2.

---

## 2. Model Architecture

A binary logistic-regression classifier implemented as a single-layer Keras `Sequential` network:

```text
Input(name="features", shape=(2048,), dtype="float32")
        │
Dense(units=1, activation="sigmoid", use_bias=True, name="logit")
        │
p(scam | features): float32[batch, 1]   # conceptual output ("scam_probability" in model_spec.md)
```

*(Note: `model.py` names the Keras `Sequential` model `"hoaxprotekt_linear"`, the input `"features"`, and the single Dense layer `"logit"`. `"scam_probability"` is a conceptual label from `model_spec.md`, not a separately named Keras layer.)*

| Property | Value |
| --- | --- |
| Model type | `logistic_regression` |
| Trainable layer | Single layer named **`"logit"`** |
| Parameter order (`model.get_weights()`) | 1. `kernel` shape `(2048, 1)` → flattened `weights.kernel[0..2047]`<br>2. `bias` shape `(1,)` → scalar `weights.bias` |
| Total trainable parameters | **`2,049`** (`2,048` kernel + `1` bias) |
| Loss / Optimizer | Binary cross-entropy / Adam (selected LR `0.01`, batch `64`, seed `42`) |
| Class weights (train split only) | `0`: `0.529587`, `1`: `8.949552` |
| Training stop | `epochs_run: 30`, `max_epochs: 30`, `best_epoch: 30`, `early_stopped: false` (`val_loss`: epoch 1 `0.469432` → epoch 15 `0.171663` → epoch 27 `0.139107` → epoch 30 `0.135518`) |
| Math | `z = sum(kernel[i] * x[i]) + bias`, `p = 1 / (1 + exp(-z))` |

---

## 3. Feature Extraction Specification (`hoaxprotekt-hash-v1`)

Feature extraction **must run locally** on the user's device. Raw message text must **never** be sent to the backend.

- **Spec ID:** `hoaxprotekt-hash-v1`
- **Output:** `float32[2048]` vector (L2-normalized; zero vector if no tokens)
- **Steps (identical in Python `ai_engine/features.py` and TypeScript `client/features.ts`):**
  1. **Unicode NFKC normalize:** Python `unicodedata.normalize("NFKC", text)` / JS `text.normalize("NFKC")`.
  2. **Lowercase:** Python `.lower()` / JS `.toLowerCase()`.
  3. **Tokenize (ASCII only):** maximal runs of `[a-z0-9]+`. All punctuation, whitespace, emoji, and non-ASCII characters act as separators. Empty token list → zero vector.
  4. **Build feature keys with counts (first-seen order):**
     - Unigrams: `"w1:" + token` with count `c`
     - Adjacent word bigrams (across punctuation/whitespace): `"w2:" + t_i + " " + t_{i+1}` with count `c`
  5. **Sublinear TF weight:** `value = 1.0 + ln(c)` for each distinct key.
  6. **Signed MurmurHash3 x86 32-bit hashing (`seed = 0`, UTF-8 bytes of key):**
     - `bucket = h & 0x7FF` (`0..2047`)
     - `sign = +1` if `(h & 1) == 0`, else `-1`
     - Accumulate in double precision: `vec[bucket] += sign * value`
     - *Spec note:* Because bit 0 is used in both `bucket` and `sign`, every key landing in an even bucket has sign `+1` and every key in an odd bucket has sign `-1` (opposite-sign collisions within a single bucket do not occur in v1). Do **not** alter this formula without bumping `feature_spec_version` and retraining.
  7. **L2 normalize:** sum `vec[i]^2` in ascending bucket order in double precision; divide by `sqrt(sum)` if `> 0`.
  8. **Cast to `float32`** (replace `-0.0` with `0.0`).
- **Parity guarantee:** Python and TypeScript implementations match bit-for-bit on all 16 golden cases in `ai-engine/tests/golden/feature_golden_vectors.json`.

---

## 4. Model Bundle Format & Validation Rules

Canonical UTF-8 JSON object (no `.h5` / `.keras` / binary weights over the wire):

```json
{
  "format": "hoaxprotekt.linear-model",
  "format_version": 1,
  "model_type": "logistic_regression",
  "feature_spec_version": "hoaxprotekt-hash-v1",
  "feature_dim": 2048,
  "dtype": "float32",
  "threshold": 0.22,
  "weights": {
    "kernel": ["... 2048 finite float32 numbers, bucket 0..2047 ..."],
    "bias": -3.4874656200408936
  },
  "metadata": {
    "round": 0,
    "created_by": "training",
    "notes": "Phase 2 first linear model; features=hoaxprotekt-hash-v1; threshold selected on validation split"
  }
}
```

**Mandatory invariants (reject—never repair—any violation):**
1. Exact top-level keys: `format`, `format_version`, `model_type`, `feature_spec_version`, `feature_dim`, `dtype`, `threshold`, `weights`, `metadata` (no separate `model_version` field in format v1; versioning uses `format_version`, `feature_spec_version`, and `metadata.round`).
2. `format == "hoaxprotekt.linear-model"`, `format_version == 1`, `model_type == "logistic_regression"`, `dtype == "float32"`.
3. `feature_spec_version == "hoaxprotekt-hash-v1"` and `feature_dim == 2048`.
4. `len(weights.kernel) == 2048`; `weights.bias` is a single finite scalar; no `NaN`, `Infinity`, `null`, booleans, or strings; no duplicate JSON keys.
5. `0 < threshold < 1` (finite).
6. `metadata.round` is an integer `>= 0`; `metadata.created_by` is `"training"` or `"fedavg"`. `metadata.notes` is **optional** (string when present; defaults to `""`). No PII, user IDs, raw messages, or dataset rows in `metadata`.

**Python vs TypeScript validator differences:**
- **Python (`ai_engine/bundle.py`):** `parse_bundle_json()` rejects duplicate JSON keys and `NaN`/`Infinity` constants; `validate_bundle()` enforces finite `float32` value range for `kernel`/`bias`, and **preserves** any extra JSON-safe keys in `metadata`.
- **TypeScript (`client/inference.ts`):** `validateBundle()` validates an already-parsed object (so it cannot detect duplicate JSON keys itself), checks `Number.isFinite` without an explicit `float32` overflow check, and **strips** extra `metadata` keys down to `{ round, created_by, notes }`.

---

## 5. Decision Threshold & Operating-Point Trade-Offs

- **Bundle decision rule:** `label = 1 if p >= threshold else 0` (inclusive `>=`).
- **Frozen Round 0 threshold:** **`0.22`** (selected on the **validation split only** as the highest threshold achieving recall `>= 0.85`).
- **Do not re-tune on the test split.** If product/UX needs fewer false positives later, recalibrate using **validation data only** (or post-deployment feedback) and record the reason in `metadata.notes`.

Validation-split reference points (for product/UX context only; `0.22` is the active bundle threshold):

| Threshold | Val Precision | Val Recall | Val F1 | Val FPR | Val FP / FN (out of 3,230 neg / 191 pos) |
| ---: | ---: | ---: | ---: | ---: | --- |
| **`0.22` (active)** | 0.3505 | **0.8534** | 0.4970 | **0.0935** | 302 FP / 28 FN |
| `0.35` | 0.4404 | 0.8325 | 0.5761 | 0.0625 | 202 FP / 32 FN |
| `0.50` | 0.5205 | 0.7958 | 0.6294 | 0.0433 | 140 FP / 39 FN |
| `0.70` | 0.6388 | 0.7592 | 0.6938 | 0.0254 | 82 FP / 46 FN |
| `0.90` | 0.8947 | 0.6230 | 0.7346 | 0.0043 | 14 FP / 72 FN |

---

## 6. Input / Output Contract

### Local Inference (Chrome Extension / Python Reference)
- **Input:** raw message string (`text: string` / `str`).
- **Internal step:** `x = extract_features(text)` → `float32[2048]` (stays strictly local).
- **Output:**
  - `probability`: float in `[0, 1]` (`p(scam | x)`). Empty or non-ASCII-only text produces zero vector → `sigmoid(bias) = 0.029671`.
  - `threshold`: float from bundle (`0.22`).
  - `label`: `1` (flagged as suspicious screening signal) if `probability >= threshold`, else `0`.
- **Privacy rule:** Raw text and feature vectors **never** leave the browser during inference.

### Proposed FedAvg Exchange Protocol (Backend ↔ Extension)
From [`weight_format.md`](weight_format.md) §4 (not yet implemented/tested in `ai-engine/`):

**Client update payload (`POST` to backend):**
```json
{
  "round": 1,
  "client_id": "anonymous-device-id",
  "num_examples": 120,
  "feature_spec_version": "hoaxprotekt-hash-v1",
  "format_version": 1,
  "weights": {
    "kernel": ["... 2048 finite float32 numbers ..."],
    "bias": -3.41
  }
}
```

**Backend validation & FedAvg aggregation:**
- Reject any individual update if `round != current_round`, `feature_spec_version` or `format_version` mismatch, `len(kernel) != 2048`, non-finite numbers, `num_examples <= 0`, or duplicate `client_id` in the same round.
- **Reject the entire round** if `N = sum(n_k) == 0`, if any update in the round fails validation, or if `feature_spec_version` is not uniform across accepted updates.
- Aggregate in `float64` (summing in ascending `client_id` order for determinism), cast back to `float32`:
  - `kernel_global[i] = sum_k (n_k / N) * kernel_k[i]`
  - `bias_global = sum_k (n_k / N) * bias_k`
- Publish back as a complete canonical bundle with `metadata.created_by = "fedavg"`, `metadata.round = round`, and unchanged `feature_spec_version`, `feature_dim`, `dtype`, and `threshold`.

---

## 7. Python and TypeScript Inference Interfaces

### Python (`ai-engine/ai_engine/`)
```python
from ai_engine.bundle import classify_probability, load_bundle, predict_probability
from ai_engine.features import extract_features

bundle = load_bundle("artifacts/phase2/model_bundle.json")  # strict JSON + schema validation
features = extract_features(message_text)                    # np.ndarray, shape (2048,), float32
probability = predict_probability(features, bundle)          # float64 reference p(scam)
label = classify_probability(probability, bundle["threshold"])  # 0 or 1 (p >= threshold)
```
- **Convenience / matrix / Keras helpers:**
  - `ai_engine.bundle.predict_text(text, bundle)` → `(probability, label)` (extracts features locally, runs reference inference, applies `bundle["threshold"]`)
  - `extract_feature_matrix(messages)` → `[n, 2048]` `float32`
  - `predict_probability_matrix(matrix, bundle)` → `[n]` `float64`
  - `ai_engine.model.load_bundle_into_model(bundle)` → fresh Keras `Sequential` model with loaded weights
  - `ai_engine.model.load_bundle_for_inference(bundle)` → 2-tuple `(model, threshold)` (fresh compiled Keras `Sequential` model + float threshold)
- **CLI smoke test (never echoes input text):**
  ```powershell
  python scripts/predict.py --bundle artifacts/phase2/model_bundle.json --text "..."
  python scripts/predict.py --bundle artifacts/phase2/model_bundle.json --sanity
  ```

### TypeScript / JavaScript Reference (`ai-engine/client/`)
Copy/vendor `client/features.ts` and `client/inference.ts` (zero runtime dependencies for pure JS inference; compatible with `@tensorflow/tfjs@4.22.0`).

```ts
import { extractFeatures } from "./features.ts";
import { validateBundle, predictProbability, classifyProbability } from "./inference.ts";

const bundle = validateBundle(rawJsonObject);               // throws on any contract mismatch
const features = extractFeatures(messageText);              // Float32Array(2048)
const probability = predictProbability(features, bundle);   // number in [0, 1]
const label = classifyProbability(probability, bundle.threshold); // 0 | 1
```

**TensorFlow.js model loading and inference (optional, if using TF.js instead of pure JS dot product):**
```ts
const model = tf.sequential();
model.add(tf.layers.dense({
  units: 1,
  activation: "sigmoid",
  useBias: true,
  inputShape: [bundle.feature_dim],
  name: "logit",
}));
const kernel = tf.tensor2d(bundle.weights.kernel, [bundle.feature_dim, 1], "float32");
const bias = tf.tensor1d([bundle.weights.bias], "float32");
model.layers[0].setWeights([kernel, bias]);
kernel.dispose();
bias.dispose();

// Prediction + tensor disposal
const input = tf.tensor2d(features, [1, bundle.feature_dim], "float32");
const output = model.predict(input) as tf.Tensor;
const probability = (await output.data())[0];
const label = classifyProbability(probability, bundle.threshold);
input.dispose();
output.dispose();
```
*(Always compare TF.js output against pure JS/Python reference within `1e-5` tolerance; dispose input/output tensors after each prediction.)*

---

## 8. Actual Evaluation Metrics (Round 0)

Environment: Python `3.13.14`, TensorFlow `2.22.1`, Keras `3.16.0`, NumPy `2.5.2`, pandas `3.0.5`, scikit-learn `1.9.1` (Windows 11 CPU).

Dataset splits (`dataset/processed/merged`, stratified 70/15/15, `random_state=42`):
- **Train:** `15,966` (`0`: `15,074`, `1`: `892`, positive rate `5.59%`)
- **Validation:** `3,421` (`0`: `3,230`, `1`: `191`, positive rate `5.58%`)
- **Test:** `3,422` (`0`: `3,230`, `1`: `192`, positive rate `5.61%`)

### Test Split — Evaluated Once at Frozen Threshold `0.22`

| Slice | Rows | Pos Rate | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | FNR | Confusion (`TN / FP / FN / TP`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Overall** | 3,422 | 5.61% | **0.9193** | **0.4009** | **0.8854** | **0.5519** | **0.9645** | **0.7884** | **0.0786** | 0.1146 | `2976 / 254 / 22 / 170` |
| Category: `job_posting` | 2,350 | 4.51% | 0.9174 | 0.3321 | 0.8208 | 0.4728 | 0.9519 | 0.6467 | 0.0780 | 0.1792 | `2069 / 175 / 19 / 87` |
| Category: `sms` | 1,072 | 8.02% | 0.9235 | 0.5123 | 0.9651 | 0.6694 | 0.9802 | 0.9183 | 0.0801 | 0.0349 | `907 / 79 / 3 / 83` |
| Source: `fake_jobs` | 2,350 | 4.51% | 0.9174 | 0.3321 | 0.8208 | 0.4728 | 0.9519 | 0.6467 | 0.0780 | 0.1792 | `2069 / 175 / 19 / 87` |
| Source: `mendeley_phishing` | 185 | 46.49% | 0.9243 | 0.8830 | 0.9651 | 0.9222 | 0.9823 | 0.9862 | 0.1111 | 0.0349 | `88 / 11 / 3 / 83` |
| Source: `india_sms` *(neg-only)* | 201 | 0.00% | 0.9104 | 0.0000 | 0.0000 | 0.0000 | n/a | n/a | **0.0896** | 0.0000 | `183 / 18 / 0 / 0` |
| Source: `uci_sms` *(neg-only)* | 686 | 0.00% | 0.9271 | 0.0000 | 0.0000 | 0.0000 | n/a | n/a | **0.0729** | 0.0000 | `636 / 50 / 0 / 0` |

*(No `internship`, `course`, or `certification` subcategory labels exist in the source datasets, so none are reported.)*

---

## 9. Critical Model Limitations — False-Positive Rate & Domain Shift

> **WARNING FOR UI/UX AND PRODUCT:** Do **not** present a `label = 1` prediction as "Confirmed Scam" or auto-block content. Use cautious warning language (e.g., *"Potential risk signal — verify independently"*).

### A. High False-Positive Rate & Low Overall Precision (Active Threshold `0.22`)
Because `0.22` optimizes for high recall (`>= 0.85` on validation) on an imbalanced `5.6%` positive dataset:
- **Overall test FPR:** **`7.86%`** (`254` false positives out of `3,230` legitimate test messages).
- **Overall test precision:** **`40.09%`** — meaning roughly **6 out of 10 alerts** in the test distribution are **false alarms** (`254` FP vs `170` TP).
- **In `fake_jobs` specifically:** precision drops to **`33.21%`** (2 out of 3 flagged job postings are legitimate).
- **In negative-only SMS sources:** `uci_sms` has **`7.29%` FPR** (`50 / 686`), `india_sms` has **`8.96%` FPR** (`18 / 201`).
- **In `mendeley_phishing`:** FPR is **`11.11%`** (`11 / 99` legitimate messages flagged), though precision looks high (`88.30%`) purely because that source is nearly 50/50 balanced (`46.49%` positive).

### B. Severe Domain Shift (Student Opportunities vs Training Corpora)
The training corpus contains **only `job_posting` (69.6%) and general `sms` (30.4%)**—NOT student internships, online courses, certifications, campus notices, or offer letters. Evidence from the 10 hand-written synthetic sanity examples (illustrative only, not a benchmark):
- `fake_certification` → probability **`0.0129`** → **missed (`label = 0`)**
- `legit_course_ad` → probability **`0.7505`** → **false positive (`label = 1`)**
- `unseen_legit_offer` → probability **`0.6047`** → **false positive (`label = 1`)**
- `phishing_credentials` → probability `0.2540` (barely above `0.22`)
- `fake_internship_fee` (`0.7312`), `placement_guarantee` (`0.8025`), `legit_internship` (`0.0118`) scored as expected; `unseen_ambiguous_offer` (`0.2006`) stayed just under `0.22`.

Additional data & modeling caveats:
1. **Single-class source confounding:** `uci_sms` and `india_sms` contain **zero positive rows**; `mendeley_phishing` is the **sole positive SMS source**. The model may rely on source-style vocabulary rather than scam semantics.
2. **Unvalidated source labels & excluded `spam`:** Labels are source-provided and not independently verified; `1,981` ambiguous `spam` rows were excluded.
3. **Not fully converged at epoch 30:** Both learning rates hit `best_epoch = 30` with `early_stopped = false`. Future Round 0 retraining could explore more epochs / L2 regularization.
4. **ASCII-only features:** Non-Latin scripts (e.g. Hindi/regional languages) produce few or no tokens; `24` rows in the merged dataset (`22` `india_sms`, `2` `uci_sms`, all label `0`) already hash to the zero vector → baseline `sigmoid(bias) = 0.0297`.
5. **Minor case-sensitive dedupe overlap:** `17` rows (8 unique messages, all label `0`, `0` label conflicts) overlap across splits under case-insensitive comparison (`~0.07%` of dataset); Phase 1 dedupe is exact case-sensitive.
6. **Source licences not bundled:** Raw/processed datasets remain git-ignored; verify individual dataset licence terms before any external redistribution of trained artifacts.
7. **Privacy note on FedAvg:** Raw messages never leave the device, but gradient/weight updates in FedAvg are not cryptographically protected in v1 (no secure aggregation or differential privacy yet).

---

## 10. Integration Requirements by Member

### Member 2 — Backend (FastAPI + FedAvg)
1. **Host & serve Round 0 bundle:** Load `model_bundle.json` (verify SHA-256 `77515a3b75d59ba80d96d12e4df3cf21157581702f4ed13b9e514cd8805c9c8e`), validate schema strictly, and serve it via HTTPS `GET` endpoint.
2. **Validate every incoming update (`POST`):** Enforce exact `round`, `feature_spec_version == "hoaxprotekt-hash-v1"`, `format_version == 1`, `len(kernel) == 2048`, finite numbers only, `num_examples > 0`, and reject/deduplicate repeat `client_id` within a round. Reject any payload containing unexpected message/text fields.
3. **Implement deterministic FedAvg helper:** Weighted average in `float64` sorted by ascending `client_id`, cast to `float32`, emit complete canonical bundle with `metadata.round = round`, `metadata.created_by = "fedavg"`, and carried-over `threshold` (`0.22` unless formally recalibrated).
4. **Operational safeguards:** HTTPS only, authentication/authorization, rate limiting, payload size limits (bundle is ~48 KB; reject oversized bodies), audit logging of round metadata only (never log raw text or full client weight arrays with PII).
5. **Contract check:** Confirm with Member 1 whether FastAPI requires an explicit `model_version` string field (if so, add via `format_version` bump or agree to derive from `metadata.round`).
6. **Note:** No `backend/` code exists in this repository branch; Member 2 implements and tests the endpoints against these invariants.

### Member 3 — Chrome Extension (Browser JS / TensorFlow.js)
1. **Bundle parity modules:** Vendor `ai-engine/client/features.ts` and `ai-engine/client/inference.ts` (or compiled JS) verbatim. Do **not** re-implement MurmurHash3 or tokenization independently without passing all 16 cases in `ai-engine/tests/golden/feature_golden_vectors.json`.
2. **On-device inference only:** Fetch the canonical bundle from backend `GET`, validate with `validateBundle()`, cache locally (e.g. `chrome.storage.local`), extract `Float32Array(2048)` locally, and run inference with either pure JS `predictProbability` (zero dependency, faster startup, tiny footprint) or TF.js (`Dense(1, sigmoid, name="logit")`). Verify probability parity within `1e-5` on `tests/golden/inference_golden_vectors.json`.
3. **Honor bundle threshold & framing:** Read `bundle.threshold` dynamically (`0.22` for Round 0)—do **not** hardcode `0.5`. Frame alerts strictly as screening warnings (accounting for `~7.9%` FPR / `~40%` precision and domain shift), and offer a clear "Dismiss / False positive" control.
4. **Privacy & security:** Never send raw page/message text or 2,048-d feature vectors to the backend. Enforce CSP compliance (if using TF.js in MV3 service worker/offscreen doc, test backend initialization and tensor disposal; pure JS `predictProbability` avoids TF.js CSP/bundle overhead entirely for this linear model).
5. **FedAvg updates (when Phase 4 client training lands):** Send only `{ round, client_id, num_examples, feature_spec_version, format_version, weights: { kernel, bias } }` with an opaque pseudonymous `client_id`. Handle HTTP rejection on version/round mismatch by refreshing the global bundle first.
6. **Note:** Chrome extension runtime, UI, MV3 service-worker constraints, and browser CSP have **not yet been tested** by `ai-engine/`.

---

## 11. Verification & Hand-Off Artifacts

Quick verification commands (run from `ai-engine/`):

```powershell
# 1. Verify dataset and Member 1 approval gate
python scripts/verify_dataset.py

# 2. Verify exported bundle CLI inference (no text echoed)
python scripts/predict.py --bundle artifacts/phase2/model_bundle.json --sanity

# 3. Verify JS/TS reference & TF.js parity tests
cd client
npm test
```

*Reminder:* Do **not** modify `model_bundle.json`, retrain the model, or change `hoaxprotekt-hash-v1` / `Dense("logit", 1, sigmoid)` without coordinating a version bump with Members 2 and 3.
