# Hoaxprotekt Phase 2 Engineering Report

**Date:** 2026-12-31
**Repository:** `C:\Users\HP\Desktop\Hoaxprotekt\ai-engine` (branch `feature/ai-engine`, base commit `a52b7ae`)
**Scope:** post-Phase-1 / first Phase 2 model verification: feature extraction, dataset readiness, model/bundle/inference verification, Python ↔ JavaScript/TensorFlow.js parity, tests.

> **Update (post-approval, Round 0 completed):** This document is preserved as the
> pre-approval Phase 2 engineering verification record. Dataset approval has since been
> recorded in [`dataset_approval.json`](dataset_approval.json), and the first real Round 0
> model has been trained, evaluated, exported, and reload-verified. See
> [`ai_integration_handoff.md`](ai_integration_handoff.md) (and the git-ignored
> `artifacts/phase2/training_report.md`) for the completed Round 0 training results and
> integration contract.
>
> **Bottom line (historical pre-approval state):** Phase 2 code and verification are implemented and tested against
> synthetic fixtures, but **real model training and real evaluation are BLOCKED because
> no team acceptance of the Phase 1 dataset review is recorded**. `docs/dataset_approval.json`
> is intentionally `approved: false`. No real model was trained, no real validation/test
> metrics exist, and no trained canonical bundle was produced. No metric in this report
> is presented as real-world performance.

---

## A. Environment

| Item | Value |
| --- | --- |
| OS | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Shell | PowerShell |
| Python | 3.13.14 (CPython, 64-bit) |
| NumPy / pandas / scikit-learn | 2.5.2 / 3.0.5 / 1.9.1 |
| pytest | 9.2.0 |
| TensorFlow / Keras | `tensorflow-cpu` 2.22.1 / Keras 3.16.0 (installed in user site for Phase 2 verification; not used on real data) |
| mmh3 | 5.3.2 (test-only cross-check of pure-Python MurmurHash3) |
| Node.js / npm | v26.14.0 / 11.21.3 (native TypeScript type stripping via `node --test`) |
| TensorFlow.js client test dependency | `@tensorflow/tfjs` 4.22.0 (devDependency, `client/package-lock.json`) |
| Working tree | Uncommitted Phase 2 changes on `feature/ai-engine`; no commit/push was made |

Notes:

- At the start of Phase 2, the repository contained only Phase 0/1 (`ai_engine` ingestion
  and tests). There was no `ai_engine/features.py`, training/export code, TS client,
  `extension/` or `backend/` directory. Phase 2 code was authored in this working tree.
- `ai-engine/client/` is an **isolated TypeScript/JavaScript reference and compatibility
  test bed**; it is not the Chrome extension (extension code is not in this repository).
- Installing `tensorflow-cpu` pulled `protobuf` 7.37.1 and emitted dependency-conflict
  warnings for unrelated pre-installed Google packages (`google-ai-generativelanguage`,
  `grpcio-status`). This did not affect project tests; use a dedicated venv/Colab for
  training to avoid touching other projects' packages.
- `tensorflow-cpu` was used instead of full `tensorflow` because this verification runs
  CPU-only; `requirements-train.txt` keeps `tensorflow>=2.16` for Colab/general use.

---

## B. Dataset

**Dataset inspected:** git-ignored local Phase 1 processed merged dataset at
`dataset/processed/merged/` (columns `record_id, message, label, category, source,
source_id, raw_label, source_file, split`). Seven files exist (`train.csv`, `val.csv`,
`test.csv`, `normalized.csv`, `excluded.csv`, `quality_report.json`,
`quality_report.md`).

### B.1 Split counts (verified by `ai_engine.datasets.verify_processed_dataset`)

| Split | Rows | Label 0 (legit) | Label 1 (scam) | Positive rate | Category counts |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 15,966 | 15,074 | 892 | 5.59% | `job_posting` 11,157; `sms` 4,809 |
| Validation | 3,421 | 3,230 | 191 | 5.58% | `job_posting` 2,372; `sms` 1,049 |
| Test | 3,422 | 3,230 | 192 | 5.61% | `job_posting` 2,350; `sms` 1,072 |
| **Total** | **22,809** | **21,534** | **1,275** | **5.59%** | `job_posting` 15,879; `sms` 6,930 |

Per-source totals kept after Phase 1 merge: `fake_jobs` 15,879; `uci_sms` 4,518;
`india_sms` 1,326; `mendeley_phishing` 1,086. `quality_report.json` SHA-256:
`1088cb136e2056536a7658e832d530f78df2d792bacce018473acd86ba639ccb`.

### B.2 Readiness checks performed

`python scripts/verify_dataset.py` and `tests/test_datasets.py` checked:

- canonical column order/schema and split column values (`train` / `val` / `test`);
- labels only `0`/`1`, both classes present in every split, non-empty messages, unique
  `record_id` values, non-empty category/source;
- no within-split or cross-split duplicate message keys (Phase 1 dedupe key: trimmed with
  internal whitespace collapsed, case-sensitive);
- `normalized.csv` row count and record ids agree with the union of splits;
- quality report presence/hash and no raw message text in validation errors.

Result for the current merged dataset: **readiness PASSED**, `duplicate_leakage: false`.
These are structural checks only; labels are source-provided and are **not validated** by
the AI engine.

### B.3 Dataset review approval — MISSING (blocker)

- `docs/model_spec.md` §4 requires training not to start until the Phase 1 dataset review
  is accepted by the team.
- No acceptance/approval record existed in `README.md`, `docs/*.md`, `dataset/README.md`
  or git history.
- A machine-checkable gate was added at `docs/dataset_approval.json`, intentionally left
  `"approved": false` with `approved_by: null`, `approved_at: null`. The gate in
  `ai_engine/approval.py` also requires `dataset` to match the training directory and
  `quality_report_sha256` to match the dataset's current `quality_report.json`, so an old
  approval cannot silently carry over to a regenerated dataset.
- Consequence: **no training, no class-weight computation on real data, no feature
  matrix extraction for training, no threshold selection and no test evaluation were run
  on the real splits.** The task rule "If approval cannot be established, do not start
  training or silently assume approval" was followed.

---

## C. Feature extraction

**Spec identifier:** `hoaxprotekt-hash-v1` (unchanged), **dimension:** 2048 (unchanged).

Algorithm implemented identically in Python (`ai_engine/features.py`) and TypeScript
(`client/features.ts`):

1. Unicode NFKC normalisation, locale-independent lowercase.
2. ASCII tokens `[a-z0-9]+`; punctuation/whitespace/non-ASCII/emoji separate tokens.
3. Keys: `w1:<token>` unigrams and `w2:<t1> <t2>` adjacent bigrams over the full token
   sequence (including across punctuation/whitespace).
4. Sublinear term weight per distinct key with count `c`: `1 + ln(c)`.
5. Signed feature hashing into 2048 buckets: MurmurHash3 x86 32-bit (seed 0) of the UTF-8
   key bytes; `bucket = h & 0x7FF`; sign `+1` if `(h & 1) == 0` else `-1`; collisions
   accumulate signed values.
6. L2 normalisation in ascending bucket order in double precision; zero vector stays zero.
7. Final vector cast to float32, length 2048, fresh writable array.

Python MurmurHash3 is pure Python (no extra runtime dependency) and matches reference
`mmh3.hash(value, seed, signed=False)` values, including `"" -> 0`,
`"foo" -> 4138058784`, `"hello" -> 613153351`, `"hello, world!" -> 3967868818`,
multi-block tails, UTF-8 bytes and non-zero seeds (`mmh3` cross-check test executed and
passed).

### C.1 Golden vectors and parity

`tests/golden/feature_golden_vectors.json` (generated by `scripts/build_golden_vectors.py`)
contains **16 shared cases**: empty, whitespace-only, punctuation-only, single token,
repeated words, mixed case, URL + email, numbers + currency, accented characters, emoji,
non-Latin scripts (zero vector), punctuation-separated bigrams, full-width NFKC,
same-bucket collision, collision accumulation, and a long message (>2,000 chars, >100
non-zero buckets). Each case records non-zero values, count and SHA-256 of little-endian
float32 bytes.

- Python (`tests/test_features.py`, 13 tests): bit-for-bit match on all golden cases,
  shape/dtype/L2 norm, zero vectors, manual bucket/sign/sublinear TF formulas, bigram
  namespacing, punctuation spanning, collision accumulation, matrix shape, type errors.
- JavaScript (`client/tests/feature_parity.test.ts`, 7 tests): bit-for-bit match on all 16
  golden cases, hash checks, tokenization, zero vectors, determinism, L2 norm, collision
  property, type errors.
- Result: **exact float32 parity PASS**.

### C.2 Spec inconsistency found and documented

Under v1, `bucket = h & 0x7FF` includes bit 0 and sign is `+1` iff `h & 1 == 0`.
Therefore bucket parity fixes the sign (even bucket → `+1`, odd bucket → `-1`); every key
in a bucket has the same sign, and **opposite-sign collisions within one bucket are
mathematically impossible**. The earlier `model_spec.md` requirement to test "hash
collisions with differing signs" was inconsistent with the v1 formula. The algorithm and
identifier were **not changed**. Golden metadata records
`opposite_sign_collision_possible: false`; collision tests use same-bucket same-sign tokens
`t40` and `t53` (bucket 748, both `+1`). `docs/model_spec.md` §3.3 was corrected to state
this. If opposite-sign collisions are desired, that requires a future
`feature_spec_version` (e.g. different sign/bucket derivation) and retraining.

Known v1 limitation retained: ASCII-only tokens; non-Latin text yields few/no tokens.

---

## D. Model

### D.1 Fixed architecture verified

`ai_engine/model.py` builds (TensorFlow imported lazily):

```text
Input(shape=(2048,), dtype="float32", name="features")
  -> Dense(1, activation="sigmoid", use_bias=True, name="logit")
  -> float32 p(scam)
```

- Kernel `(2048, 1)` = 2,048 parameters + bias `(1,)` = 1 parameter → **2,049 parameters**
  (all trainable); only the Dense layer has weights.
- `model.get_weights()` order verified as `[kernel (2048, 1), bias (1,)]`; canonical bundle
  export flattens kernel in bucket order 0..2047 first, then bias scalar.
- Keras 3 omits the InputLayer from `Sequential.layers`; the architecture checker validates
  Keras 3 via `model.inputs` (name `features`, dtype float32, shape `(None, 2048)`) and
  exactly one Dense layer, while remaining compatible with Keras 2's explicit InputLayer.
  Tests reject wrong units, activation, name, missing bias or extra layers.
- Compile config verified: Adam, binary cross-entropy; metric functions include accuracy,
  ROC-AUC, PR-AUC, precision, recall.

### D.2 Training pipeline implemented (not run on real data)

`ai_engine/training.py` + `scripts/train.py` + `notebooks/phase2_train_colab.ipynb`
implement, in order:

1. **Approval gate first** (`require_dataset_approval`): invalid/missing/unapproved/stale
   record raises `DatasetApprovalError`; CLI prints `BLOCKED` and exits `3`; no dataset is
   read and no output directory is created.
2. Processed dataset readiness verification and separate `hoaxprotekt-hash-v1` feature
   matrices for train/val/test (splits never merged or resampled).
3. Balanced class weights from **train split only** (`compute_class_weight`).
4. Training config: seed 42 (Python/NumPy/TensorFlow), batch 64, max 30 epochs, early
   stopping patience 3 on `val_loss` restoring best weights, Adam candidates
   `0.01` and `0.001`; both candidates trained; selected by lowest best validation loss
   (tie-break lower learning rate).
5. **Validation-only** threshold selection: highest threshold on grid `0.05..0.95` (step
   `0.01`) whose validation recall is `>= 0.85` (fewest false positives); if none reaches
   the target, fall back to highest validation F1 (tie-break precision, then threshold).
6. Freeze chosen threshold in the canonical bundle **before** evaluating the test split
   **once** at that threshold.
7. Test metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC (average precision),
   confusion matrix (TN/FP/FN/TP), FPR/FNR/TPR/TNR, per-category and per-source metrics.
   Only categories present in the data are reported (`sms`, `job_posting`); no
   internship/course/certification subcategories were invented.
8. Export canonical bundle, reload into a fresh Keras model, compare predictions on test
   inputs (tolerance `1e-5`), verify disk round-trip; write outputs only after success.

### D.3 Verification performed on synthetic data only

- Architecture/export/reload tests (`tests/test_model.py`, 11 tests) pass on
  TensorFlow 2.22.1 / Keras 3.16.0.
- `tests/test_training.py` (8 tests): gate tests (unapproved, missing, stale approval,
  missing TensorFlow, invalid dataset, CLI exit 3) create no output. One **tiny synthetic
  integration test** builds a temporary 40-row hand-written processed dataset (20 train /
  10 val / 10 test), a temporary approval record, and runs the full pipeline with
  `max_epochs=3`, `batch_size=8`, learning rates `(0.01, 0.001)`. It verifies files,
  report structure, train-only class weights, validation-only threshold, frozen test
  threshold, single evaluation path, canonical bundle, reload and disk verification,
  synthetic sanity separation and absence of message text in outputs.
- **That synthetic run is a pipeline mechanics test only and is not evidence of
  model quality or real-world performance.**
- **No real training was performed.** `python scripts/train.py` on the real merged
  dataset exits `3` (`BLOCKED: dataset approval has not been recorded`) and creates no
  `artifacts/` directory.

---

## E. Evaluation

### E.1 Real evaluation — NOT RUN (BLOCKED)

No validation or test metrics exist for the real dataset:

- no trained model weights, no selected real threshold, no class-weight values for real
  training, no validation/test accuracy, precision, recall, F1, ROC-AUC, PR-AUC,
  confusion matrix, per-category or per-source results;
- no real prediction file or real `training_report.json`;
- **no numbers are fabricated or estimated here.** Any accuracy claim for this project at
  this time would be unsupported.

The only "evaluation" evidence is test-level verification of metric/threshold code on
small synthetic arrays and golden fixtures:

- `tests/test_metrics.py` (10 tests): hand-checked confusion matrix/precision/recall/F1/
  ROC-AUC/average precision, inclusive `p >= threshold` rule, undefined AUC for single-class
  groups, validation-only threshold choice (highest threshold meeting recall target),
  fallback when no threshold meets target, custom candidate grid, per-group metrics,
  input validation.
- `tests/test_bundle.py` (15 tests) and `client/tests/tfjs_inference.test.ts` (6 tests):
  reference inference, inclusive threshold, golden probability parity, malformed inputs.

### E.2 Planned evaluation outputs once approval is recorded

`scripts/train.py` will write under `artifacts/phase2/` (git-ignored):

- `training_report.json` / `training_report.md`: environment, approval record, split
  counts, feature matrices, class weights, candidates (history and best epoch), selected
  candidate, validation metrics at `0.5` and chosen threshold, frozen test metrics once,
  per-category/per-source test metrics, bundle export metadata/SHA-256, reload verification,
  limitations;
- `threshold_analysis.csv`: validation threshold table with one `chosen` row;
- `test_predictions.csv`: `record_id, true_label, probability, predicted_label, category,
  source` (no message text);
- `model_bundle.json`: canonical bundle;
- `sanity_predictions.json`: hand-written synthetic sanity examples.

### E.3 Synthetic sanity checks (not evaluation)

`ai_engine/sanity_examples.py` defines 10 hand-written synthetic messages (legitimate
internship, fake internship fee, placement guarantee, fake certification, legitimate
course ad, phishing credentials, empty, punctuation-only, unseen legitimate offer,
unseen ambiguous offer). They are clearly labelled as synthetic, never used for training,
and are not evidence of real-world accuracy. `tests/test_bundle.py` and
`tests/test_scripts.py` exercise them through the reference bundle; outputs never echo
the message text. Empty/punctuation-only messages produce the zero feature vector and
therefore probability `sigmoid(bias)`.

---

## F. Deployment

### F.1 Canonical JSON bundle — implemented and validated

`ai_engine/bundle.py` (Python) and `client/inference.ts` (TypeScript) implement the
contract in `docs/weight_format.md`:

- top-level fields in canonical order: `format: "hoaxprotekt.linear-model"`,
  `format_version: 1`, `model_type: "logistic_regression"`,
  `feature_spec_version: "hoaxprotekt-hash-v1"`, `feature_dim: 2048`,
  `dtype: "float32"`, `threshold`, `weights`, `metadata`;
- `weights` order: `kernel` (2,048 finite float32-compatible numbers in bucket order
  0..2047) first, `bias` (finite scalar) second;
- `metadata`: non-negative integer `round`, `created_by` in `{"training", "fedavg"}`,
  optional `notes`, plus optional JSON-safe extra fields;
- **no separate model version field**; no embedded checksum field in format v1;
- `-0.0` normalised to `0.0`; weights cast to float32 in the bundle.

Rejection behavior verified: malformed JSON, `NaN`/`Infinity` constants, duplicate JSON
keys (Python strict parser), missing/unknown top-level fields, unknown `weights` fields,
wrong format/version/model type/feature spec/dimension/dtype, bad threshold (`<=0`,
`>=1`, non-number, non-finite), wrong kernel length, non-number/bool/null/string/NaN/Inf
weights, values outside float32 range, bad metadata, non-finite/non-JSON metadata values.
Bundles are validated and copied, never silently repaired. Serialization is deterministic
UTF-8 JSON with LF and trailing newline, `allow_nan=False`.

### F.2 Export / reload / inference verification (synthetic bundle only)

- Golden synthetic bundle: `tests/golden/synthetic_test_bundle.json` (threshold `0.535`,
  metadata `created_by: training`, round 0) and 11 inference golden cases (6 positive /
  5 negative) in `tests/golden/inference_golden_vectors.json`, regenerated by
  `scripts/build_inference_golden_vectors.py`. **These are deterministic synthetic
  weights, not a trained model.**
- Python Keras tests: export → validate → JSON save/load round-trip → fresh Keras load →
  predictions on golden cases match Python reference within `1e-5`, labels match; disk
  round-trip verified in training integration test.
- Isolated TensorFlow.js tests (`client/tests/tfjs_inference.test.ts`, 6 tests) using
  `@tensorflow/tfjs@4.22.0`: model `Dense(1, sigmoid)` with `setWeights([kernel(2048,1),
  bias(1)])` has 2,049 params; Python golden vs pure JS vs TF.js probabilities agree within
  `1e-5`; labels agree; threshold rule inclusive; bad features/bundles rejected.
- `scripts/predict.py` local CLI verified: `--text` outputs probability/threshold/label
  without echoing input; `--sanity` outputs synthetic examples; malformed bundle exits `2`.
- **No real trained bundle exists**; real trained-model export is blocked with training.

### F.3 Chrome extension compatibility — NOT TESTED

- No `extension/` code exists in this repository. Full Chrome extension loading/inference
  compatibility (extension UI, message passing, CSP, bundling, TF.js backend choice,
  service-worker constraints) is **NOT TESTED** and not claimed.
- Only the isolated TS/TF.js client reference (`client/features.ts`, `client/inference.ts`)
  was tested against shared golden vectors and the canonical bundle. It is intended as a
  parity reference for the extension team; it is not shipped extension code.
- `@tensorflow/tfjs` 4.22.0 was used in Node with its default JS backend (no `tfjs-node`
  native backend installed); Node printed an informational banner, all 13 tests passed.
  Performance in a browser/extension environment was not measured.

### F.4 Federated learning readiness — BLOCKED / NOT TESTED

- `docs/weight_format.md` defines the proposed FedAvg client update payload and weighted
  averaging rule, but no backend (`backend/` absent), no FedAvg aggregation helper, no
  client update flow, authentication, secure aggregation or differential privacy exists
  in this repository. None were implemented or tested in this phase.
- No real global/trained bundle exists to exchange, and threshold calibration for
  federated rounds is undefined beyond the contract. Federated learning readiness is
  therefore **BLOCKED**, not ready.
- The canonical bundle's `metadata.round` / `created_by: "fedavg"` fields are validated
  by the shared bundle schema, but that alone is not federated learning validation.

---

## G. Testing

### G.1 Actual runs (final)

| Suite | Command | Result |
| --- | --- | --- |
| Python (full) | `python -m pytest -q` (from `ai-engine/`) | **239 passed, 0 failed, 0 skipped**, 1 third-party `anyio` deprecation warning, 62.78 s |
| JavaScript feature parity | `node --test tests/feature_parity.test.ts` (from `client/`) | 7 passed, 0 failed |
| JavaScript TF.js/bundle | `node --test tests/tfjs_inference.test.ts` (from `client/`) | 6 passed, 0 failed |
| JavaScript (combined `npm test`) | `npm test` (from `client/`) | **13 passed, 0 failed** |
| Notebook sanity | `json.loads` on `notebooks/phase2_train_colab.ipynb` | valid JSON, 12 cells, nbformat 4.5 |
| Dataset readiness | `python scripts/verify_dataset.py` | readiness PASSED; approval **NOT APPROVED** |
| Training gate | `python scripts/train.py --output-dir artifacts/phase2` | exit 3, `BLOCKED`, no `artifacts/` created |

The 145 existing Phase 1 tests are preserved unchanged; **94 Phase 2 tests** were added
(239 total). TensorFlow was installed during this verification, so `test_model.py` and
the integration test in `test_training.py` executed; they are written to skip with
`NOT TESTED` semantics if TensorFlow is absent in another environment.

Per-file Python counts (collection):

| File | Tests | Notes |
| --- | ---: | --- |
| Existing Phase 1 files (`test_labels`, `test_cleaning`, `test_splitting`, `test_adapters`, `test_quality`, `test_pipeline`, `test_cli`) | 145 | unchanged |
| `tests/test_features.py` | 13 | hash, tokens/NFKC, norm, zeros, manual formula, bigrams, collisions, 16 golden vectors, matrix, types; mmh3 cross-check ran (not skipped) |
| `tests/test_bundle.py` | 15 | canonical build/order, `-0.0`, validation mutation matrix, strict JSON, round-trip, reference probability/matrix, threshold rule, golden inference, sanity, no model_version |
| `tests/test_approval.py` | 22 | approval gate unit/parametrized cases, default template consistency, staleness, malformed files |
| `tests/test_datasets.py` | 11 | schema/labels/duplicates/records/normalized checks, no message leak, local real-dataset readiness check (ran, not skipped) |
| `tests/test_metrics.py` | 10 | metrics, threshold selection/fallback, grouping, validation |
| `tests/test_model.py` | 11 | Keras architecture/params/compile, seed determinism, export, load, TF vs reference `1e-5`, predictions |
| `tests/test_training.py` | 8 | gate/no-output cases, CLI blocked, one tiny synthetic end-to-end training run |
| `tests/test_scripts.py` | 4 | predict/verify CLI behavior, golden match, no input echo, malformed exit code |
| **Phase 2 subtotal** | **94** | |
| **Total** | **239** | |

### G.2 What is deliberately NOT tested

- Real training, real validation/test metrics, real trained bundle export/reload/
  inference and real threshold selection (blocked by missing dataset approval).
- Chrome extension integration/UI/service-worker behavior (extension code absent).
- Federated learning/backend aggregation/client updates (backend absent/not implemented).
- Google Colab execution itself (notebook cells were syntax/JSON-checked and wrap the
  locally tested CLI; no Colab runtime session was executed).
- `.keras`/`.h5`/SavedModel distribution (intentionally not used; canonical JSON bundle is
  the artifact).

### G.3 Reproduction commands

```powershell
cd C:\Users\HP\Desktop\Hoaxprotekt\ai-engine
python -m pytest -q
python scripts/verify_dataset.py
python scripts/train.py                    # exits 3 BLOCKED until approval recorded
python scripts/predict.py --bundle tests/golden/synthetic_test_bundle.json --sanity
cd client
npm install
npm test
```

---

## H. Readiness statuses

| Area | Status | Evidence / blocker |
| --- | --- | --- |
| Dataset pipeline | **PASS** | 145 Phase 1 tests pass; processed merged dataset readiness check passes (22,809 rows, canonical schema, 0/1 labels, both classes per split, unique IDs, no duplicate leakage, hash `1088cb13...`). Labels are source-provided and not validated by AI engine. |
| Feature extraction | **PASS** | `hoaxprotekt-hash-v1` Python + TypeScript implementations match all 16 golden cases bit-for-bit as float32; pure-Python MurmurHash3 cross-checked with `mmh3`; 13 Python + 7 JS tests pass. Opposite-sign collision spec inconsistency documented; algorithm unchanged. |
| Model training | **BLOCKED** | Missing recorded team approval of Phase 1 dataset review (`docs/dataset_approval.json` `approved: false`). Architecture (2,049 params) and training pipeline verified only on synthetic fixtures; real training not started; CLI exits `3` with no artifacts. |
| Evaluation | **BLOCKED** | No real validation/test metrics exist; test split never evaluated; no threshold selected for real data. Metrics/threshold code verified on synthetic arrays and golden fixtures only. No fabricated metrics. |
| Export | **PASS (mechanics, synthetic-verified); real trained-model export BLOCKED** | Canonical bundle builder/validator/serializer/loader and Keras export → reload (within `1e-5`) verified using deterministic synthetic bundle; malformed/incompatible bundles rejected. No trained bundle exported yet because training is blocked. Internal `.keras`/`.h5`/SavedModel not distributed. |
| Inference | **PASS (reference + isolated TF.js on synthetic bundle)** | Python reference, pure JS and TensorFlow.js `Dense(1, sigmoid)` agree within `1e-5` on 11 synthetic golden cases (6 positive / 5 negative); threshold inclusive; bad features/bundles rejected; `scripts/predict.py` tested without echoing input. Real-model inference awaits a trained bundle. |
| Chrome extension compatibility | **NOT TESTED** | No extension code in this repository; only isolated TS/TF.js client reference tests passed. Cannot claim Chrome extension integration. |
| Federated learning readiness | **BLOCKED** | No backend/FastAPI code, no FedAvg helper implementation, no client update flow/auth/secure aggregation/DP, no trained global bundle. Weight-format contract exists only; not tested end-to-end. |

---

## Authorization required to proceed

Real training must not begin until the team accepts the Phase 1 dataset review and the
approval is recorded. To unblock:

1. Review the Phase 1 dataset outputs and quality report
   (`dataset/processed/merged/quality_report.json`, SHA-256
   `1088cb136e2056536a7658e832d530f78df2d792bacce018473acd86ba639ccb`; 22,809 rows;
   train 15,966 / val 3,421 / test 3,422; 1,275 positives; labels source-provided and
   unvalidated). Confirm the dataset, label policy, duplicates treatment and splits are
   accepted by the team.
2. Update `docs/dataset_approval.json`:
   `"approved": true`, `"approved_by": "<name/role>"`, `"approved_at": "<ISO date/time>"`,
   keeping `"dataset": "dataset/processed/merged"` and the matching
   `"quality_report_sha256"`. If the dataset is regenerated or changed, re-review and
   update the hash (stale approvals are rejected by the gate).
3. Run `python scripts/train.py` (or the Colab notebook). On success it writes
   `artifacts/phase2/model_bundle.json`, reports, threshold analysis, test predictions and
   sanity predictions. Review the real validation-only threshold and single frozen-threshold
   test metrics, then update this report and tests with those actual artifacts.
4. No commit or push has been made. Commit/push and any extension/backend integration
   require explicit user approval and review of generated artifacts.

**Current status: awaiting recorded dataset-review approval; real training/evaluation not
started.**
