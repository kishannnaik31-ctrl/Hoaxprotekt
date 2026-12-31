# Hoaxprotekt AI Engine

AI/ML module for **Hoaxprotekt**, a privacy-preserving student scam detection project.
This folder (`ai-engine/`) is the responsibility of Member 1 (AI/ML development).

**Current status: Phase 0 and Phase 1 complete; Phase 2 implementation and verification
complete, but real model training is BLOCKED pending recorded team approval of the
Phase 1 dataset review.** See [`docs/phase2_report.md`](docs/phase2_report.md).

- **Phase 0 (done):** clean AI module structure, dependencies, architecture notes, and
  proposed model input/output and weight-format contracts.
- **Phase 1 (done):** dataset ingestion adapters for the four team datasets
  (UCI SMS Spam, India Spam SMS, Mendeley SMS Phishing, Fake Job Postings) plus a generic
  CSV adapter; label normalisation; cleaning/de-duplication; merged multi-source
  ingestion; reproducible stratified splits; data quality reports; synthetic-fixture tests.
- **Phase 2 (implemented and verified on synthetic/test fixtures; real training blocked):**
  pure-Python and matching TypeScript `hoaxprotekt-hash-v1` extractors with 16 shared
  golden vectors; canonical JSON bundle validation/export/reload/inference; isolated
  TensorFlow.js client parity tests; gated TensorFlow/Keras training pipeline and Colab
  notebook. Real training, real validation/test metrics and a trained bundle do not exist
  yet because `docs/dataset_approval.json` is `approved: false` (no team acceptance of
  the Phase 1 dataset review is recorded). The full evidence, statuses and next step are
  in [`docs/phase2_report.md`](docs/phase2_report.md).

Nothing in this folder modifies `extension/` or `backend/`. No real dataset files or
processed outputs are committed to git (see [`dataset/README.md`](dataset/README.md)).

---

## 1. Architecture and privacy model

```text
                        +---------------------- browser (user device) ----------------------+
                        |  message text                                                        |
                        |      |                                                               |
                        |      v                                                               |
                        |  JS feature extraction (hoaxprotekt-hash-v1) --> 2048-d float32 vec  |
                        |      |                                                               |
                        |      v                                                               |
                        |  TensorFlow.js linear model (2048 -> 1 sigmoid) --> scam probability |
                        |      |                                                               |
                        |      +-- optional local training / update --> weights (kernel,bias) |
                        +---------------------------------------+------------------------------+
                                                                | only weights + counts
                                                                v
+-------------------------------+    Python FastAPI backend (other member)    +----------------+
| Google Colab (training)       |--> FedAvg aggregation of client updates <--| weight bundle  |
| Python features + Keras model |    validation, no raw messages stored       | (JSON)         |
+-------------------------------+                                             +----------------+
```

Key rules built into this module:

- Original user messages never need to be sent to the backend; feature extraction and
  inference happen locally. Dataset CSVs produced here contain source message text and
  stay local (git-ignored).
- Feature extraction is specified precisely enough to be implemented identically in
  Python and JavaScript ([`docs/model_spec.md`](docs/model_spec.md)).
- Model parameters are simple named arrays (`kernel` length 2048, `bias` scalar) so FedAvg
  can average them in Python and TensorFlow.js can load them
  ([`docs/weight_format.md`](docs/weight_format.md)).
- Labels from the source datasets are **source-provided and not validated** by this
  module. Ordinary `spam` is never silently treated as `scam` (`1`).

## 2. Folder structure

```text
ai-engine/
|-- README.md                       # this file
|-- requirements.txt                # Phase 1 runtime (numpy, pandas, scikit-learn)
|-- requirements-dev.txt            # + pytest, mmh3 (hash cross-check)
|-- requirements-train.txt          # + TensorFlow for Phase 2 training
|-- pyproject.toml                  # package metadata and pytest configuration
|-- .gitignore                      # keeps raw/processed data, artifacts, node_modules, caches, secrets out of git
|-- ai_engine/
|   |-- __init__.py
|   |-- __main__.py                 # `python -m ai_engine`
|   |-- cli.py                      # `ingest` and `merge` CLI commands
|   |-- errors.py                   # custom exception types (incl. DatasetApprovalError, BundleValidationError)
|   |-- labels.py                   # label aliases, overrides, explicit unmapped `spam`
|   |-- schema.py                   # canonical column names and constants
|   |-- cleaning.py                 # empty/duplicate removal, cross-source merge, provenance
|   |-- splitting.py                # stratified train/val/test split (random_state=42)
|   |-- quality.py                  # JSON + Markdown data quality reports
|   |-- pipeline.py                 # end-to-end single-source and merged orchestration
|   |-- adapters/                   # source adapters (generic, UCI, India, Mendeley, fake jobs)
|   |-- approval.py                 # dataset-review approval gate (docs/dataset_approval.json)
|   |-- datasets.py                 # processed split loading and readiness checks
|   |-- features.py                 # hoaxprotekt-hash-v1 Python reference + pure-Python MurmurHash3
|   |-- bundle.py                   # canonical JSON bundle build/validate/save/load + reference inference
|   |-- model.py                    # fixed Keras architecture, canonical export, reload, predictions
|   |-- metrics.py                  # binary metrics, validation-only threshold selection, per-group metrics
|   |-- sanity_examples.py          # hand-written synthetic sanity messages (not real data)
|   |-- training.py                 # gated train -> validation threshold -> single test eval -> export/reload
|   `-- ...                         # Phase 1 modules listed below in sections 5-8
|-- client/                         # isolated TS/JS reference (NOT the Chrome extension)
|   |-- package.json                # @tensorflow/tfjs 4.22.0 dev dependency
|   |-- package-lock.json
|   |-- features.ts                 # TypeScript hoaxprotekt-hash-v1 extractor
|   |-- inference.ts                # bundle validation, pure-JS probability/classification, TF.js loading
|   `-- tests/
|       |-- feature_parity.test.ts  # bit-exact golden vector tests (Node test runner)
|       `-- tfjs_inference.test.ts  # Python vs pure JS vs TensorFlow.js parity + malformed bundles
|-- scripts/
|   |-- ingest.py                   # wrapper: `python -m ai_engine.cli ingest ...`
|   |-- merge.py                    # wrapper: `python -m ai_engine.cli merge ...`
|   |-- verify_dataset.py           # processed split readiness + approval status summary
|   |-- build_golden_vectors.py     # regenerates tests/golden/feature_golden_vectors.json
|   |-- build_inference_golden_vectors.py  # regenerates synthetic bundle + inference golden vectors
|   |-- train.py                    # gated Phase 2 training/export CLI (exit 3 when blocked)
|   `-- predict.py                  # local inference CLI (`--text` or synthetic `--sanity`)
|-- notebooks/
|   `-- phase2_train_colab.ipynb    # Colab driver for scripts/train.py (same approval gate)
|-- docs/
|   |-- model_spec.md               # model, feature spec, training contract + Phase 2 status
|   |-- weight_format.md            # canonical bundle + TF.js/FedAvg contract
|   |-- dataset_approval.json       # approval record template (currently approved=false)
|   `-- phase2_report.md            # Phase 2 engineering report (sections A-H)
|-- dataset/
|   |-- README.md                   # dataset layout, provenance, label caveats
|   |-- raw/                        # raw source files (git-ignored)
|   `-- processed/                  # generated outputs (git-ignored)
`-- tests/
    |-- conftest.py
    |-- fixtures/                   # small SYNTHETIC fixtures only (see fixtures/README.md)
    |-- golden/                     # synthetic shared golden vectors/bundle (see golden/README.md)
    |-- test_labels.py              # Phase 1 tests (145 existing tests across these files)
    |-- test_cleaning.py
    |-- test_splitting.py
    |-- test_adapters.py
    |-- test_quality.py
    |-- test_pipeline.py
    |-- test_cli.py
    |-- test_features.py            # Phase 2: hash, tokens, normalization, golden vectors
    |-- test_bundle.py              # Phase 2: bundle validation, JSON strictness, inference, sanity
    |-- test_approval.py            # Phase 2: approval gate behavior
    |-- test_datasets.py            # Phase 2: processed dataset readiness/leakage checks
    |-- test_metrics.py             # Phase 2: metrics and validation-only threshold selection
    |-- test_model.py               # Phase 2: Keras architecture/export/reload/TF parity (needs TensorFlow)
    |-- test_training.py            # Phase 2: gate + tiny synthetic end-to-end training (needs TensorFlow)
    `-- test_scripts.py             # Phase 2: predict.py / verify_dataset.py CLI checks
```

No real dataset files or processed outputs are committed. The FastAPI backend and browser
extension are other members' modules and do not exist in this repository; `client/` is an
isolated reference/compatibility test bed, not extension code.

## 3. Setup

Requirements: Python 3.10+ (tested locally on Python 3.13, NumPy 2.5.2, pandas 3.0.5,
scikit-learn 1.9.1). Run all commands from `ai-engine/`.

```powershell
# Windows PowerShell
cd C:\Users\HP\Desktop\Hoaxprotekt\ai-engine
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

```bash
# macOS / Linux
cd ai-engine
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

- `requirements.txt` - runtime dependencies for ingestion and bundle inference.
- `requirements-dev.txt` - adds `pytest` and `mmh3` (used only to cross-check the
  pure-Python MurmurHash3 implementation in tests; feature extraction itself has no
  dependency beyond NumPy and the standard library).
- `requirements-train.txt` - adds `tensorflow` for Phase 2 training (not needed for
  ingestion or bundle inference). Verified locally with `tensorflow-cpu==2.22.1` /
  Keras 3.16.0 on Python 3.13; Google Colab already provides TensorFlow. Tests that need
  TensorFlow are skipped (reported as NOT TESTED) when it is absent.

The isolated TypeScript client reference (Node 26.14.0 / npm 11.21.3 tested, native
TypeScript type stripping requires a current Node release):

```powershell
cd client
npm install
npm test
```

`npm install` downloads `@tensorflow/tfjs@4.22.0`; `client/node_modules/` is git-ignored.

## 4. Datasets and raw layout

The four team datasets are copied explicitly into `dataset/raw/` (never committed; see
[`dataset/README.md`](dataset/README.md)). No synthetic or invented records are placed in
`dataset/raw/` or `dataset/processed/`.

| Raw folder | File | Adapter (`--source`) | Rows | Labels in source |
| --- | --- | --- | ---: | --- |
| `dataset/raw/uci_sms/` | `SMSSpamCollection` (headerless TSV) | `uci_sms` | 5,574 | `ham` 4,827, `spam` 747 |
| `dataset/raw/india_sms/` | `spam_ham_india.csv` (`Msg`, `Label`) | `india_sms` | 2,267 | `ham` 1,522, `spam` 745 |
| `dataset/raw/mendeley_phishing/` | `Dataset_5971.csv` (`LABEL`, `TEXT`, `URL`, `EMAIL`, `PHONE`) | `mendeley_phishing` | 5,971 | `ham` 4,844, `smishing` 638, `spam` 489 |
| `dataset/raw/fake_jobs/` | `fake_job_postings.csv` (`fraudulent` 0/1) | `fake_jobs` | 17,880 | `0` 17,014, `1` 866 |

There is also a `generic_csv` adapter (`message`, `label`, optional `category` columns)
for any future CSV the team supplies in that shape; it is covered by tests using the
synthetic fixture only.

## 5. Quick start - dataset ingestion

### 5.1 Single-source ingestion

Each command reads a raw file, normalises labels to `0`/`1`, removes empty records and
exact duplicates, makes a stratified train/validation/test split (`random_state=42`), and
writes CSV outputs plus quality reports under `dataset/processed/<name>/`.

```powershell
# Fake job postings (positive = fraudulent 1, negative = real 0)
python scripts/ingest.py --source fake_jobs --input dataset/raw/fake_jobs/fake_job_postings.csv --name fake_jobs
# optional source category instead of default job_posting:
python scripts/ingest.py --source fake_jobs --input dataset/raw/fake_jobs/fake_job_postings.csv --name fake_jobs --category-column industry

# Mendeley SMS phishing (smishing = 1, ham = 0, spam excluded by default)
python scripts/ingest.py --source mendeley_phishing --input dataset/raw/mendeley_phishing/Dataset_5971.csv --name mendeley_phishing

# UCI SMS and India SMS are negative-only under the default spam policy, so ingestion
# alone raises a SplitError (no positive class). Use them through `merge` instead:
python scripts/ingest.py --source uci_sms --input dataset/raw/uci_sms/SMSSpamCollection --name uci_sms
python scripts/ingest.py --source india_sms --input dataset/raw/india_sms/spam_ham_india.csv --name india_sms
```

### 5.2 Merged ingestion (all four datasets)

`merge` cleans each source with its own adapter/label policy, removes exact duplicate
messages across sources (the **first source in `--source` order wins**), then splits the
merged data. It writes the same files as single-source ingestion, with a merged quality
report that includes per-source counts and per-split source breakdowns.

```powershell
python scripts/merge.py `
  --source uci_sms=dataset/raw/uci_sms/SMSSpamCollection `
  --source fake_jobs=dataset/raw/fake_jobs/fake_job_postings.csv `
  --source mendeley_phishing=dataset/raw/mendeley_phishing/Dataset_5971.csv `
  --source india_sms=dataset/raw/india_sms/spam_ham_india.csv `
  --name merged
```

Real-data run results (recorded from these exact files, default `--spam-policy exclude`):

| Stage | Rows |
| --- | ---: |
| Rows read (4 sources) | 31,692 |
| Excluded: unmapped `spam` | 1,981 |
| Excluded: duplicate messages (within + across sources) | 6,902 |
| Rows after cleaning/merge | 22,809 |
| Label `1` (scam: smishing + fraudulent jobs) | 1,275 (5.6%) |
| Label `0` (legitimate) | 21,534 |
| Train / val / test | 15,966 / 3,421 / 3,422 |

Per-source kept after merge: `uci_sms` 4,518; `fake_jobs` 15,879;
`mendeley_phishing` 1,086; `india_sms` 1,326 (4,311 cross-source duplicates removed;
first source in order kept). Categories: `sms` 6,930, `job_posting` 15,879.

Generated outputs currently present locally (all git-ignored):
`dataset/processed/fake_jobs/`, `dataset/processed/mendeley_phishing/`,
`dataset/processed/merged/`.

### 5.3 Options

Equivalent module form: `python -m ai_engine.cli ingest ...` and
`python -m ai_engine.cli merge ...`.

`ingest` options:

| Option | Applies to | Description |
| --- | --- | --- |
| `--source` | all | `generic_csv`, `uci_sms`, `india_sms`, `mendeley_phishing` or `fake_jobs`. |
| `--input` | all | Raw dataset path (not committed). |
| `--name` | all | Output folder name (default: sanitized input file stem). 1-64 chars, letters/digits/`.`/`_`/`-`. |
| `--output-dir` | all | Base output folder (default: `dataset/processed`). |
| `--message-column` | `generic_csv`, `india_sms`, `mendeley_phishing` | Explicit message column name (case-insensitive). |
| `--label-column` | `generic_csv`, `fake_jobs`, `india_sms`, `mendeley_phishing` | Explicit label column name. |
| `--category-column` | `generic_csv`, `fake_jobs` | Explicit category column name. |
| `--text-columns` | `fake_jobs` | Comma-separated columns used to compose the message. |
| `--default-category` | `fake_jobs` | Category when no category column is used (default: `job_posting`). |
| `--label-map RAW=0\|1` | `generic_csv`, `fake_jobs` | Explicit extra label mapping; repeatable or comma-separated. |
| `--spam-policy` | `uci_sms`, `india_sms`, `mendeley_phishing` | `exclude` (default) or `negative`; never maps `spam` to `1`. |
| `--category` | `uci_sms`, `india_sms`, `mendeley_phishing` | Fixed category for all rows (default: `uncategorized`). |
| `--train-ratio`, `--val-ratio`, `--test-ratio` | all | Defaults `0.70` / `0.15` / `0.15`; must sum to 1. |
| `--seed` | all | Split random state (default: `42`). |

`merge` options:

| Option | Description |
| --- | --- |
| `--source SOURCE=PATH` | Repeatable; merge order matters for duplicate precedence. Each adapter may appear once. |
| `--name` | Output folder name (default: `merged`). |
| `--output-dir` | Base output folder (default: `dataset/processed`). |
| `--spam-policy` | Applies to all SMS sources in the merge (`exclude` default, or `negative`). |
| `--sms-category` | Category assigned to SMS sources (default: `sms`). |
| `--job-category` | Category for `fake_jobs` when no `--job-category-column` is given (default: `job_posting`). |
| `--job-category-column` | Use a fake-job source column (for example `industry`) as its category. |
| `--train-ratio`, `--val-ratio`, `--test-ratio`, `--seed` | Same defaults as `ingest` (`0.70`/`0.15`/`0.15`, seed `42`). |

Exit codes: `0` success, `2` validation/runtime error with `error: ...` on stderr.
Output files are written only after cleaning and splitting succeed; on failure no output
directory is created.

### 5.4 Adapter details

- **`uci_sms`**: accepts the original headerless tab-separated `SMSSpamCollection` or a
  CSV export with header (`v1,v2` / `label,message`). Commas and quotes in messages are
  preserved.
- **`india_sms`**: CSV with `Msg` and `Label` (aliases and explicit column overrides
  supported).
- **`mendeley_phishing`**: CSV with `LABEL` and `TEXT`; `URL`, `EMAIL`, `PHONE` are left
  untouched in the raw file and listed under `ignored_columns` in report metadata. Label
  matching is case-insensitive (`smishing`, `Smishing`, `SMISHING` all map to `1`).
- **`fake_jobs`**: composes `message` from non-empty `title`, `company_profile`,
  `description`, `requirements`, `benefits` in order, joined by a blank line; keeps
  `job_id` as `source_id` (falls back to `row:N`). Label column defaults to `fraudulent`.
- **`generic_csv`**: case-insensitive aliases `message/text/content/body/sms`,
  `label/target/class`, optional `category/type`.

## 6. Label policy (important)

Binary target: `1` = scam/fraudulent/fake/phishing (positive class), `0` = legitimate /
non-scam (negative class).

Default raw-label aliases (matched after trimming and lowercasing):

- **-> 1 (scam):** `1`, `1.0`, `scam`, `fraud`, `fraudulent`, `fake`, `phishing`
- **-> 0 (legitimate):** `0`, `0.0`, `legit`, `legitimate`, `ham`, `benign`, `safe`,
  `real`, `genuine`, `non_scam`, `non-scam`, `not_scam`
- **Not mapped by default:** `spam` (and any other unknown value). Such rows are excluded
  and counted in `quality_report.json` under `cleaning.unmapped_labels` and in
  `excluded.csv` with reason `unmapped_label`. They are never silently coerced.

Adapter-specific rules:

- **UCI SMS and India SMS:** `ham` -> `0` (non-spam negative proxy). `spam` (ordinary
  promotional SMS, not verified as fraud) is:
  - `--spam-policy exclude` (default): excluded and reported as unmapped;
  - `--spam-policy negative` (explicit opt-in): mapped to `0`;
  - **never** mapped to `1`. `--label-map` is rejected for all SMS adapters.
  - Consequence: these two corpora contribute only negative examples; ingested alone they
    raise `SplitError` (both classes required for splitting).
- **Mendeley SMS Phishing:** `ham` -> `0`, `smishing` (case-insensitive) -> `1`, `spam`
  follows the same ambiguous policy above (excluded by default or `0` with
  `spam_policy=negative`; never `1`). This is the positive SMS source in the merged data.
- **Fake jobs:** `fraudulent` `1` -> `1`, `0` -> `0`; other values follow default aliases.
  Source-provided labels; the AI engine has not independently validated them.
- **Generic CSV:** default aliases plus explicit `--label-map` overrides (recorded in the
  report). Do not map a label to `1` without reviewing what it means in your source.

All reports record `label_validation.status = "not_validated_by_ai_engine"`.

## 7. Cleaning, provenance and splitting

For each raw row (single-source, and per source before merging):

1. Message is trimmed; empty/whitespace-only messages are excluded (`empty_message`).
2. Raw label is mapped through the adapter's label map. Empty raw labels are excluded
   (`missing_label`); unmapped labels are excluded (`unmapped_label`) and counted by raw
   value.
3. Exact duplicate messages among label-valid rows are excluded (`duplicate_message`).
   Duplicate key = message after trimming and collapsing internal whitespace runs;
   comparison is case-sensitive. The first occurrence is kept. Duplicates with different
   labels are counted (`duplicate_label_conflicts`) and flagged in warnings and
   `excluded.csv` detail.
4. Categories are trimmed, whitespace-collapsed and lower-cased; empty categories become
   `uncategorized`.

For merged ingestion, after per-source cleaning:

5. Cleaned rows from all sources are concatenated in `--source` order. Exact duplicate
   messages across sources are excluded as `duplicate_message` with
   `exclusion_detail` starting `cross_source_duplicate_of=...;kept_source=...`; label
   conflicts across sources are counted separately in the report. The first source in the
   merge order is kept.

Every excluded row is written to `excluded.csv` with a reason; nothing is silently dropped.
Provenance columns preserved on every cleaned row: `source`, `source_id`, `source_file`,
`raw_label`, plus a deterministic `record_id` (first 16 hex chars of SHA-256 over
`source`, `source_id` and the whitespace-collapsed message).

Splitting:

- Two-step stratified split by `label`: train vs. (val + test), then val vs. test, using
  scikit-learn `train_test_split(shuffle=True, stratify=..., random_state=42)`.
- Defaults: 70% train / 15% validation (`val.csv`) / 15% test. `random_state=42`.
- Deduplication (within source and cross-source) happens **before** splitting, so exact
  duplicates cannot leak across splits.
- Both classes are required in the cleaned data and in every resulting split; otherwise a
  `SplitError` is raised and no output is written.
- Rows within each split preserve cleaned-data order. Repeated runs with the same inputs,
  seed and environment produce byte-identical files and reports.
- `random_state`, ratios and the scikit-learn version are recorded in the quality report.

## 8. Output files and schemas

Output folder: `<output-dir>/<name>/` (default `dataset/processed/<name>/`). Everything
there is git-ignored.

| File | Contents |
| --- | --- |
| `normalized.csv` | All accepted rows with split assignment. Columns: `record_id`, `message`, `label`, `category`, `source`, `source_id`, `raw_label`, `source_file`, `split`. |
| `train.csv`, `val.csv`, `test.csv` | Subsets of `normalized.csv` for each split (same columns, including `split`). `val.csv` is the validation split. |
| `excluded.csv` | Removed rows for audit: `message`, `raw_label`, `category`, `source`, `source_id`, `source_file`, `row_number`, `exclusion_reason`, `exclusion_detail`. |
| `quality_report.json` | Machine-readable data quality report. |
| `quality_report.md` | Human-readable version of the same report. |

Accepted-data columns:

| Column | Type | Meaning |
| --- | --- | --- |
| `record_id` | 16 hex chars | Deterministic ID from `source`, `source_id`, cleaned message. Unique after dedupe. |
| `message` | string | Trimmed source message text (composed from text columns for fake jobs). |
| `label` | integer `0`/`1` | 1 = scam, 0 = legitimate (mapped from source label). |
| `category` | string | Lower-cased category (`uncategorized` if missing; `sms` or `job_posting` in merged runs by default). |
| `source` | string | Adapter source id: `uci_sms`, `india_sms`, `mendeley_phishing`, `fake_jobs`, `generic_csv`. |
| `source_id` | string | Row id within the source (`row:N` or `job_id`). |
| `raw_label` | string | Original source label text, preserved for traceability. |
| `source_file` | string | Basename of the input file. |
| `split` | string | `train`, `val` or `test`. |

Exclusion reasons: `empty_message`, `missing_label`, `unmapped_label`,
`duplicate_message`.

### Quality report contents

Single-source `quality_report.json`:

- `source`: adapter, source, input basename, SHA-256 of the input, rows read.
- `adapter`: full label map used, label notes, adapter metadata (columns, policy, etc.).
- `label_validation`: `not_validated_by_ai_engine` plus explanation.
- `cleaning`: rows read/after cleaning, exclusion counts per reason and total, duplicate
  count, duplicate label conflicts, unmapped raw label counts.
- `dataset`: rows, label counts, positive rate, category/source counts, text-length
  stats (min/median/mean/max characters).
- `splitting`: method, scikit-learn version, random state, ratios, stratified-by,
  per-split rows / label counts / positive rate / category counts, total across splits.
- `warnings`: automatic notes (unmapped labels, duplicates, conflicts, strong imbalance,
  fewer than 100 cleaned rows, uncategorized rows, accounting failure).

Merged reports (`dataset_kind: "merged"`) additionally contain:

- `inputs`: one entry per source with `source`, `adapter`, `file`, `sha256`, `rows_read`,
  `rows_after_cleaning`, `rows_kept_after_merge`, `excluded_counts`, `unmapped_labels`,
  `label_map`, `label_notes`, `metadata`, adapter options and per-source cleaning stats.
- `merge`: `source_order`, `cross_source_duplicates_removed`,
  `cross_source_label_conflicts`, `dedupe_scope`.
- `cleaning.rows_after_cleaning` is the final merged row count, so
  `rows_after_cleaning + excluded_counts.total == rows_read`.
- `dataset.source_counts` / `dataset.source_label_counts` and per-split
  `source_counts` / `source_label_counts` for checking each source's contribution.
- A warning when a merged source contributes only one class, plus a warning about
  cross-source duplicates when any were removed.

Reports contain counts and metadata only and never embed raw message text.

## 9. Phase 2 ? features, model, canonical bundle and verification status

Full evidence is in [`docs/phase2_report.md`](docs/phase2_report.md). Contracts are in
[`docs/model_spec.md`](docs/model_spec.md) and [`docs/weight_format.md`](docs/weight_format.md).

**Real training has NOT been performed.** `docs/dataset_approval.json` records
`approved: false`; no team acceptance of the Phase 1 dataset review exists in the repo.
The gate is enforced in code (`ai_engine/approval.py`, `scripts/train.py`,
`ai_engine/training.py`) and in the Colab notebook. Until a valid approval record exists,
`python scripts/train.py` exits with code `3` and writes no artifacts. No real validation
or test metrics, trained weights or deployed model bundle exist yet.

### 9.1 Feature extraction (`hoaxprotekt-hash-v1`)

- Implemented identically in `ai_engine/features.py` (Python, pure-Python MurmurHash3
  x86-32, no extra runtime dependency) and `client/features.ts` (TypeScript/JavaScript).
- Frozen spec: NFKC + lowercase -> ASCII `[a-z0-9]+` tokens -> unigrams `w1:` and
  adjacent bigrams `w2:` -> `1 + ln(count)` -> MurmurHash3 x86-32 seed 0 ->
  `bucket = h & 0x7FF`, sign `+1` iff `h & 1 == 0` -> double-precision accumulation and
  L2 normalisation -> float32 length 2048.
- `tests/golden/feature_golden_vectors.json`: 16 shared cases (empty, whitespace,
  punctuation, single/repeated/mixed-case tokens, URL/email, numbers/currency, accents,
  emoji, non-Latin zero vector, punctuation-separated bigrams, full-width NFKC, long
  message, same-bucket collision, collision accumulation). Python and JS vectors are
  compared bit-for-bit via float32 SHA-256.
- **Spec inconsistency documented:** because `bucket = h & 0x7FF` includes bit 0 and the
  sign depends only on `h & 1`, every key in a given bucket has the same sign; opposite-
  sign collisions within one bucket are mathematically impossible under v1. Tests use
  same-sign same-bucket collisions (`t40`, `t53`, bucket 748) and the golden metadata
  records `opposite_sign_collision_possible: false`. The algorithm was not changed.
- Golden vectors are regenerated by `scripts/build_golden_vectors.py`.

### 9.2 Model and gated training pipeline

- `ai_engine/model.py`: fixed `Input(shape=(2048,), dtype="float32", name="features")` ->
  `Dense(1, activation="sigmoid", use_bias=True, name="logit")`; kernel `(2048, 1)` +
  bias `(1,)` = **2,049 parameters**. TensorFlow is imported lazily so ingestion, bundle
  validation and Python reference inference work without it.
- `ai_engine/training.py` + `scripts/train.py` + `notebooks/phase2_train_colab.ipynb`:
  1. approval gate first (`docs/dataset_approval.json` must be valid and match the
     dataset `quality_report.json` SHA-256); no output is created when blocked;
  2. processed dataset readiness verification (canonical schema, 0/1 labels, both classes
     per split, unique IDs, no duplicate-message leakage, normalized.csv consistency);
  3. separate `hoaxprotekt-hash-v1` feature matrices for train/val/test;
  4. balanced class weights computed from **train only**;
  5. deterministic training (seed 42, batch 64, Adam lr candidates `0.01` and `0.001`,
     max 30 epochs, early stopping patience 3 on `val_loss`, restore best weights); the
     candidate with the lowest best validation loss is selected;
  6. threshold tuning on **validation only**: highest threshold on the `0.05..0.95`
     grid (step `0.01`) with validation recall >= `0.85` (fallback: highest validation F1,
     tie-break precision then threshold); threshold is frozen;
  7. **test split evaluated once** with the frozen threshold: accuracy, precision, recall,
     F1, ROC-AUC, PR-AUC (average precision), confusion matrix, per-category and
     per-source metrics;
  8. canonical bundle export, reload into a fresh Keras model, prediction diff check on
     test inputs (`<= 1e-5`), disk round-trip check, then report/output files under
     `artifacts/phase2/` (git-ignored).
- Validation/test/evaluation scripts contain no logic that trains on test data or selects
  thresholds using test data. Outputs contain counts, metrics and bundle metadata only ?
  never message text.
- **No real training has been run.** Only a tiny synthetic integration test (40
  hand-written rows in a pytest temp directory with a temporary synthetic approval) was
  executed to verify pipeline mechanics, export and reload. That test is not model-quality
  evidence and does not touch `dataset/processed/merged`.

### 9.3 Canonical JSON bundle, export, reload and inference

- `ai_engine/bundle.py`: builds/validates/saves/loads the canonical bundle and provides a
  pure Python reference `predict_probability`; `client/inference.ts` provides the matching
  JS validator, pure-JS probability and classification rule.
- Canonical order: `format` (`"hoaxprotekt.linear-model"`), `format_version` (1),
  `model_type` (`"logistic_regression"`), `feature_spec_version`
  (`"hoaxprotekt-hash-v1"`), `feature_dim` (2048), `dtype` (`"float32"`), `threshold`,
  `weights` (`kernel` 2048 finite float32-compatible values first, `bias` scalar second),
  `metadata` (`round`, `created_by`, `notes`). No separate model version field.
- Rejects missing/unknown fields, wrong format/version/model/feature spec/dim/dtype,
  invalid thresholds, NaN/Infinity, strings/bools/nulls in weights, wrong kernel length,
  duplicate JSON keys (Python strict parser), non-finite or non-JSON metadata values;
  normalises `-0.0` to `0.0`; never silently repairs malformed bundles.
- `tests/golden/synthetic_test_bundle.json` + `inference_golden_vectors.json` (11 cases,
  threshold 0.535, 6 positive / 5 negative) are **synthetic weight fixtures**, not a
  trained model. They are regenerated by `scripts/build_inference_golden_vectors.py`.
- Isolated TensorFlow.js compatibility (`client/tests/tfjs_inference.test.ts`) passed:
  Python golden vs pure JS vs `@tensorflow/tfjs` `Dense(1, sigmoid)` probabilities agree
  within `1e-5`, labels agree, and malformed bundles are rejected. This does NOT test the
  actual Chrome extension (its code is not in this repository).
- Internal checkpoints (`.keras`/`.h5`/SavedModel) are not produced as distributed
  artifacts and never replace the canonical JSON bundle.

### 9.4 Local verification commands

```powershell
cd ai-engine
python -m pytest -q                                  # 239 passed (145 existing + 94 new)
cd client; npm install; npm test                     # 13 passed (7 feature + 6 TF.js/bundle)
cd ..
python scripts/verify_dataset.py                     # dataset readiness PASS; approval NOT APPROVED
python scripts/train.py                              # exit 3, BLOCKED: no artifacts written
python scripts/predict.py --bundle tests/golden/synthetic_test_bundle.json --sanity
```

`scripts/predict.py --text "..."` runs local Python reference inference on any text
without echoing it; `--sanity` runs the hand-written synthetic examples, which are clearly
labelled as not real dataset evaluation and not evidence of real-world accuracy.

## 10. Tests

Tests use only small **hand-written synthetic fixtures** under `tests/fixtures/` and
synthetic golden vectors/bundles under `tests/golden/`. They are not real dataset records
and are never used as training data. Tests write outputs only to pytest temporary
directories. Real processed data is read only by opt-in local readiness checks (skipped
if the git-ignored `dataset/processed/merged` is absent) and by `scripts/verify_dataset.py`
when run manually.

```powershell
cd ai-engine
python -m pytest -q
```

**Last local run (Windows, Python 3.13.14, TensorFlow-cpu 2.22.1, Keras 3.16.0): 239
passed, 0 failed, 0 skipped** (one third-party `anyio` deprecation warning). The 145
existing Phase 1 tests are preserved unchanged; 94 Phase 2 tests were added:

- `test_features.py` (13): hash reference/cross-check with `mmh3`, tokenization/NFKC,
  shape/dtype/norm/zero vector, manual bucket/sign/sublinear TF, bigrams, collision
  accumulation, 16 golden vectors bit-for-bit, required input families, matrix shape,
  type errors.
- `test_bundle.py` (15): canonical field order and float32 casting, `-0.0` normalisation,
  bad weights/threshold rejection, full validation mutation matrix (format/version/type/
  feature spec/dim/dtype/weights/metadata/unknown fields), no-mutation copy, JSON strict
  parsing (NaN/Infinity/duplicate keys), deterministic save/load round-trip, reference
  probability/matrix, classification threshold, golden inference vectors, synthetic sanity
  examples, no `model_version` field.
- `test_approval.py` (22 collected): missing/unapproved/malformed records, required
  approver/date fields, stale quality-report hash, wrong dataset, revoked approvals,
  relative path resolution, status summaries.
- `test_datasets.py` (11 collected): synthetic processed dataset readiness, cross-split
  and within-split duplicate leakage, duplicate IDs, invalid/missing labels, empty
  messages, missing files, schema/split mismatches, normalized.csv mismatch, error messages
  never leak message text, and a local readiness check for the git-ignored merged dataset
  (22,809 rows, no leakage, expected counts/hash).
- `test_metrics.py` (10): grid, known confusion matrix/metrics, inclusive threshold,
  undefined AUC edge cases, validation-only threshold selection with recall target,
  fallback to best F1, custom candidates, group metrics, input validation.
- `test_model.py` (11): fixed Keras architecture/2,049 parameters/weight order/shapes,
  output range, compile config, architecture rejection of deviations, deterministic seed,
  canonical export, round-trip load, TensorFlow vs reference inference on golden vectors
  (`1e-5`), deterministic predictions.
- `test_training.py` (8): default config, unapproved/missing/stale approval gate with no
  output written, missing-TensorFlow failure with no output, invalid dataset failure with
  no output, `scripts/train.py` exit code 3 when blocked, and one tiny synthetic
  end-to-end training run (temporary approval, 40 synthetic rows, 3 epochs) checking all
  outputs, report contents, class weights, threshold freeze, test metrics consistency,
  canonical bundle, reload verification, synthetic sanity separation and absence of
  message text in artifacts.
- `test_scripts.py` (4): `predict.py --sanity`/`--text` golden behavior and no input echo,
  malformed bundle exit code 2, `verify_dataset.py` output counts/approval status.

Client tests (Node 26.14.0, `@tensorflow/tfjs@4.22.0`): **13 passed** ?
`tests/feature_parity.test.ts` (7 tests, Python/JS golden bit-exact parity, hash checks,
tokenization, zero vectors, collision property, type errors) and
`tests/tfjs_inference.test.ts` (6 tests, synthetic bundle canonical fields, TF.js
architecture/weights, Python golden vs pure JS vs TF.js probabilities within `1e-5`,
threshold inclusivity, feature validation, malformed bundle rejection).

## 11. Reproducibility, privacy and hygiene

- Seeds (`random_state=42` for splits; Python/NumPy/TensorFlow seed 42 for training),
  deterministic CSV/JSON output (UTF-8, LF, fixed field order, sorted labels/groups), no
  timestamps in reports, and no random sampling outside seeded operations. Keras training
  requests deterministic ops where the runtime supports them; exact bitwise repeatability
  across hardware/backend builds is not guaranteed (probabilities are checked to `1e-5`).
- Input file SHA-256, quality report SHA-256 and library versions are recorded in reports.
  The bundle format intentionally has no embedded model version or checksum; report
  SHA-256 and `format_version`/`feature_spec_version`/`metadata.round` identify lineage.
- Real raw datasets and processed outputs are kept out of git: `ai-engine/.gitignore`
  excludes `dataset/raw/*`, `dataset/processed/*` (keeping `.gitkeep`), `artifacts/`,
  `client/node_modules/`, `.env*`, `kaggle.json`, keys, caches, wheels and virtual
  environments.
- No user/dataset message text is placed in logs, reports, errors, predictions CSV or
  bundle metadata. Reports contain counts, metrics and bundle metadata only; synthetic
  sanity examples are hand-written and never dataset rows.
- No synthetic/invented rows are added to `dataset/raw/` or `dataset/processed/`.
- No git commit or push was performed as part of Phase 2 verification.

## 12. Known limitations, statuses and required next step

**Status summary (details in [`docs/phase2_report.md`](docs/phase2_report.md)):**

| Area | Status |
| --- | --- |
| Dataset pipeline | PASS |
| Feature extraction | PASS |
| Model training | BLOCKED ? dataset approval not recorded (pipeline/architecture verified on synthetic data only) |
| Evaluation | BLOCKED ? no real validation/test metrics exist; metric code verified |
| Export | PASS for canonical bundle mechanics on synthetic bundle; real trained-model export BLOCKED |
| Inference | PASS for Python reference, Keras reload and isolated TF.js parity on synthetic bundle |
| Chrome extension compatibility | NOT TESTED ? no extension code in this repository |
| Federated learning readiness | BLOCKED ? no backend/FedAvg implementation or trained global bundle; contract only |

Limitations:

1. **Dataset approval missing (current blocker).** `docs/dataset_approval.json` is
   `approved: false`; no `approved_by` / `approved_at` exists. Per `docs/model_spec.md`,
   training must not start until the team accepts the Phase 1 dataset review. To unblock:
   record `approved: true`, `approved_by`, `approved_at` (ISO date/time) and keep
   `quality_report_sha256` matching the current
   `dataset/processed/merged/quality_report.json`, then run `python scripts/train.py`
   (or the Colab notebook). If the dataset is regenerated, re-review and update the hash.
2. **No real evaluation metrics or trained model bundle exist yet.** Do not cite any
   accuracy/precision/recall for this project until the gated training run produces
   `artifacts/phase2/training_report.json`. The tiny synthetic pytest training run is a
   mechanics check only.
3. **UCI SMS and India SMS are negative-only** under the dataset rules (`spam` excluded
   by default, `ham` only negative); labels are source-provided and not validated by
   `ai-engine/`. Public corpus labels are noisy, domains are shifted, the merged data is
   5.6% positive, and fake-job postings dominate (15,879 rows; median length ~1,868 chars)
   with broad categories (`sms`, `job_posting` only). Per-source/per-category metrics and
   limitations must accompany any future results; internship/course/certification
   subcategories do not exist in the source metadata and were not invented.
4. **Feature spec v1 is ASCII-only.** Non-Latin scripts produce zero/few tokens; no
   URL/phone/payment heuristics yet. Opposite-sign collisions within one bucket cannot
   occur in v1 by construction (bucket parity fixes sign), documented above.
5. **No Chrome extension or backend code is present here.** Chrome extension
   compatibility is NOT TESTED; only isolated TS/TF.js reference tests passed. Federated
   learning readiness is BLOCKED: FastAPI backend, client update flow, FedAvg helper,
   authentication, secure aggregation and differential privacy are not implemented or
   tested in this repository.
6. **TensorFlow dependency footprint.** Training/verification used `tensorflow-cpu`
   2.22.1 installed in user site-packages; on this machine its protobuf upgrade emitted
   dependency-conflict warnings for unrelated pre-installed Google packages
   (`google-ai-generativelanguage`, `grpcio-status`). Use an isolated venv/Colab for
   training to avoid touching other projects' packages.
7. **Raw files are managed locally, not auto-downloaded.** See
   [`dataset/README.md`](dataset/README.md).
