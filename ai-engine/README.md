# Hoaxprotekt AI Engine

AI/ML module for **Hoaxprotekt**, a privacy-preserving student scam detection project.
This folder (`ai-engine/`) is the responsibility of Member 1 (AI/ML development).

**Current status: Phase 0 and Phase 1 complete. Model training has not started.**

- **Phase 0 (done):** clean AI module structure, dependencies, architecture notes, and
  proposed model input/output and weight-format contracts.
- **Phase 1 (done):** dataset ingestion adapters for the four team datasets
  (UCI SMS Spam, India Spam SMS, Mendeley SMS Phishing, Fake Job Postings) plus a generic
  CSV adapter; label normalisation; cleaning/de-duplication; merged multi-source
  ingestion; reproducible stratified splits; data quality reports; synthetic-fixture tests.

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
├── README.md                       # this file
├── requirements.txt                # Phase 1 runtime dependencies (numpy, pandas, scikit-learn)
├── requirements-dev.txt            # + pytest
├── requirements-train.txt          # + TensorFlow for Phase 2 (Colab)
├── pyproject.toml                  # package metadata and pytest configuration
├── .gitignore                      # keeps dataset/raw, dataset/processed, caches and secrets out of git
├── ai_engine/
│   ├── __init__.py
│   ├── __main__.py                 # `python -m ai_engine`
│   ├── cli.py                      # `ingest` and `merge` CLI commands
│   ├── errors.py                   # custom exception types
│   ├── labels.py                   # label aliases, overrides, explicit unmapped `spam`
│   ├── schema.py                   # canonical column names and constants
│   ├── cleaning.py                 # empty/duplicate removal, cross-source merge, provenance
│   ├── splitting.py                # stratified train/val/test split (random_state=42)
│   ├── quality.py                  # JSON + Markdown data quality reports (single + merged)
│   ├── pipeline.py                 # end-to-end single-source and merged orchestration
│   └── adapters/
│       ├── __init__.py             # adapter registry
│       ├── base.py                 # validated file reading, column resolution, raw frame
│       ├── generic_csv.py          # generic message/label/category CSV
│       ├── sms_common.py           # shared SMS spam/ham label policy helpers
│       ├── uci_sms.py              # UCI SMS Spam Collection
│       ├── india_sms.py            # India Spam SMS Classification
│       ├── mendeley_phishing.py    # Mendeley SMS Phishing dataset (smishing = positive)
│       └── fake_jobs.py            # fake-job postings
├── scripts/
│   ├── ingest.py                   # wrapper: `python -m ai_engine.cli ingest ...`
│   └── merge.py                    # wrapper: `python -m ai_engine.cli merge ...`
├── docs/
│   ├── model_spec.md               # proposed model, 2048-d feature spec, training plan
│   └── weight_format.md            # canonical weight bundle JSON, TF.js loading, FedAvg
├── dataset/
│   ├── README.md                   # dataset layout, provenance, label caveats
│   ├── raw/                        # raw source files (git-ignored)
│   │   ├── uci_sms/SMSSpamCollection
│   │   ├── fake_jobs/fake_job_postings.csv
│   │   ├── mendeley_phishing/Dataset_5971.csv
│   │   └── india_sms/spam_ham_india.csv
│   └── processed/                  # generated outputs, one folder per dataset name (git-ignored)
└── tests/
    ├── conftest.py
    ├── fixtures/                   # small SYNTHETIC fixtures only (see fixtures/README.md)
    ├── test_labels.py
    ├── test_cleaning.py
    ├── test_splitting.py
    ├── test_adapters.py
    ├── test_quality.py
    ├── test_pipeline.py
    └── test_cli.py
```

No training scripts or model files exist yet. Phase 2 will add feature extraction, Keras
training in Colab, evaluation and export. The FastAPI backend and browser extension are
other members' modules.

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

- `requirements.txt` - runtime dependencies for Phase 1.
- `requirements-dev.txt` - adds `pytest` for the test suite.
- `requirements-train.txt` - adds `tensorflow` for Phase 2 (normally installed in Google
  Colab, not needed for ingestion). TensorFlow is not installed or tested locally in
  Phase 1.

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

## 9. Proposed model input/output and weight format

Design contracts for Phase 2 are documented separately:

- [`docs/model_spec.md`](docs/model_spec.md) - proposed model: `Dense(1, activation="sigmoid")`
  logistic regression over a 2048-dim float32 input; 2049 parameters; output `p(scam)` with
  default threshold 0.5 (to be calibrated on validation). Includes the full
  `hoaxprotekt-hash-v1` feature spec: NFKC -> lowercase -> ASCII `[a-z0-9]+` tokens ->
  word unigrams/bigrams (`w1:`/`w2:` keys) -> sublinear TF (`1 + ln(count)`) -> signed
  MurmurHash3 x86-32 (seed 0) into 2048 buckets (`bucket = h & 0x7FF`, sign `+1` if
  `h & 1 == 0` else `-1`) -> L2 normalisation -> float32. Also lists planned training
  settings and Python/JavaScript parity test requirements.
- [`docs/weight_format.md`](docs/weight_format.md) - canonical JSON model bundle
  (`format: "hoaxprotekt.linear-model"`, `format_version: 1`, `feature_dim: 2048`,
  `weights.kernel` length 2048, `weights.bias` scalar, `threshold`, metadata), validation
  invariants, Keras weight mapping, illustrative TensorFlow.js loading snippet, and the
  FedAvg client update payload and weighted averaging rule for the Python FastAPI backend.
  Raw messages and feature vectors are explicitly excluded from the payload.

The feature extractor, model, weight export and FedAvg helper are **not yet implemented**;
they are Phase 2 work. This phase defines the contracts so data, extension and backend
can be built against the same interface.

## 10. Tests

Tests use only small **hand-written synthetic fixtures** in `tests/fixtures/` (every
message is prefixed `SYNTHETIC FIXTURE`). They are not real dataset records and must
never be used as training data. Tests write outputs only to pytest temporary directories.

```powershell
cd ai-engine
python -m pytest -q
```

Coverage includes:

- `test_labels.py`: default aliases, case/whitespace handling, `spam` unmapped by
  default, explicit overrides and invalid override rejection.
- `test_cleaning.py`: empty/missing/unmapped handling, exact duplicate removal (first
  kept, whitespace-normalised key, case-sensitive), conflicting duplicate labels,
  provenance, deterministic record ids, input immutability, error cases.
- `test_splitting.py`: default 70/15/15 with seed 42, ratio validation, stratified class
  balance, reproducibility, different seed changes assignment, insufficient/one-class
  datasets raise `SplitError`, row order and input immutability.
- `test_adapters.py`: generic CSV, UCI (headerless TSV + headed CSV), India SMS, Mendeley
  SMS phishing (including `smishing` casing and `spam_policy` exclude vs. negative) and
  fake-job message composition/columns/errors.
- `test_quality.py`: single-source and merged report schema/counts, warnings, JSON and
  Markdown files, no raw messages embedded, deterministic reruns.
- `test_pipeline.py`: end-to-end single-source and merged runs, output files and schemas,
  split integrity, within-source and cross-source duplicate leakage guards, cross-source
  label-conflict accounting, excluded audit file, UCI single-class failure without
  partial output, explicit spam mapping, custom split config, name validation.
- `test_cli.py`: `ingest` and `merge` success paths and summaries, option validation,
  label maps, exit code 2 on errors, argparse rejection, module help and
  `scripts/ingest.py` / `scripts/merge.py` wrappers via subprocess.

Last local run (Windows, Python 3.13.14): **145 passed**.

## 11. Reproducibility, privacy and hygiene

- Seeds (`random_state=42`), deterministic CSV writing (UTF-8, LF, fixed column order),
  deterministic report content (no timestamps), and no random sampling outside
  scikit-learn's seeded split.
- Input file SHA-256 and library versions are recorded in quality reports.
- Real raw datasets and processed outputs are kept out of git: `ai-engine/.gitignore`
  excludes `dataset/raw/*`, `dataset/processed/*` (keeping `.gitkeep`), `.env*`,
  `kaggle.json`, keys, caches and virtual environments. No real dataset files or
  processed rows are part of this repository's committed files.
- Do not include user messages in logs, reports, errors or backend payloads.
- No synthetic/fabricated rows are added to `dataset/raw/` or `dataset/processed/`.

## 12. Known limitations and remaining work (Phase 2+)

1. **No model training yet** (by instruction). Feature extraction (Python + JS), Keras
   training in Colab, threshold calibration, evaluation, weight export and tests against
   golden parity vectors are the next step.
2. **UCI SMS and India SMS are negative-only** under the dataset rules: `spam` is
   ambiguous and excluded by default, and `ham` is only negative. They cannot be ingested
   alone (clear `SplitError`); they contribute negative examples through `merge`.
3. **Label quality is unverified.** No dataset labels have been validated by this module;
   reports state this explicitly. Public corpus labels are noisy and were collected in
   different domains (SMS, job postings) from student opportunity scams; domain shift is
   expected. `fraudulent` job labels and `smishing` labels are source-provided.
4. **Mendeley overlap:** most Mendeley SMS rows duplicate UCI/India messages (only 1,086
   of 5,396 Mendeley rows survive the merged dedupe when UCI is first). Keep this in mind
   when interpreting the merged label distribution and per-source metrics; `smishing` /
   `ham` labels come from that source and were not checked against the other corpora.
5. **Strong class imbalance and source mix in the merged data:** 5.6% positive
   (1,275 / 22,809), and fake-job postings dominate (15,879 of 22,809 rows) with much
   longer text than SMS (median message length is about 1,868 characters). Plan for class
   weights / threshold selection on validation and report per-source metrics in Phase 2.
6. **Categories are broad by default:** merged SMS rows share `sms`, and fake jobs use
   `job_posting` unless `--job-category-column` is given. Per-category evaluation is
   limited by the source metadata.
7. **Feature spec v1 is ASCII-only** (non-Latin scripts produce few/no tokens), has no
   URL/phone/payment heuristics yet, and parity vectors between Python and JavaScript
   must still be created and tested in Phase 2.
8. **Federated learning infrastructure is not implemented here.** The weight format and
   FedAvg rule are proposed; the FastAPI backend (other member), client update flow,
   authentication, secure aggregation and differential privacy remain future work.
9. **Raw files are managed locally, not auto-downloaded.** `dataset/raw/` is populated
   from the team-provided source files; see [`dataset/README.md`](dataset/README.md) for
   the layout and label notes.
