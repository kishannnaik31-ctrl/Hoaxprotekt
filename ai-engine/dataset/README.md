# Dataset directory

No real dataset file or processed output is committed to this repository.
`dataset/raw/*` and `dataset/processed/*` are git-ignored (except for `.gitkeep`)
because the files are large, are subject to source licences/terms, and processed CSVs
contain original message text.

No synthetic, invented or extra records are added here: `dataset/raw/` contains only the
team-provided source files listed below, and `dataset/processed/` is generated from them
by the ingestion CLI.

## Layout

```text
dataset/
├── README.md
├── raw/                              # team-provided source files (git-ignored)
│   ├── uci_sms/
│   │   └── SMSSpamCollection
│   ├── india_sms/
│   │   └── spam_ham_india.csv
│   ├── mendeley_phishing/
│   │   └── Dataset_5971.csv          # extracted from Dataset_5971.zip
│   └── fake_jobs/
│       └── fake_job_postings.csv
└── processed/                        # generated outputs (git-ignored)
    ├── fake_jobs/                    # single-source ingestion
    ├── mendeley_phishing/            # single-source ingestion
    └── merged/                       # all four sources merged
```

## Source datasets

| Raw folder | File | Adapter | Rows | Source labels | Label mapping |
| --- | --- | --- | ---: | --- | --- |
| `uci_sms/` | `SMSSpamCollection` | `uci_sms` | 5,574 | `ham` 4,827; `spam` 747 | `ham` -> 0; `spam` excluded by default (or `0` with `--spam-policy negative`); never `1` |
| `india_sms/` | `spam_ham_india.csv` | `india_sms` | 2,267 | `ham` 1,522; `spam` 745 | `ham` -> 0; `spam` excluded by default (or `0` with `--spam-policy negative`); never `1` |
| `mendeley_phishing/` | `Dataset_5971.csv` | `mendeley_phishing` | 5,971 | `ham` 4,844; `smishing`/`Smishing` 638; `spam`/`Spam` 489 | `ham` -> 0; `smishing` -> 1; `spam` excluded by default (or `0` with `--spam-policy negative`); never `1` |
| `fake_jobs/` | `fake_job_postings.csv` | `fake_jobs` | 17,880 | `fraudulent` 0: 17,014; 1: 866 | `1` -> 1; `0` -> 0 |

### UCI SMS Spam Collection (`dataset/raw/uci_sms/SMSSpamCollection`)

- Copied from `D:\SMSSpamCollection` (documentation: `D:\readme`).
- Headerless, tab-separated file: `label<TAB>message` (the classic `SMSSpamCollection`
  layout). The adapter detects tab/comma delimiter and header presence automatically; it
  also accepts a headed CSV export (`v1,v2` or `label,message`).
- `ham` is a non-spam negative proxy. `spam` mixes ordinary advertising with possibly
  fraudulent messages, so it is **excluded by default** and counted as unmapped; the
  explicit `--spam-policy negative` opt-in maps it to `0`. It is never mapped to `1`.
- Consequence: this corpus contributes only negatives and cannot be ingested alone as a
  trainable binary dataset (`SplitError`: both classes required).

### India Spam SMS Classification (`dataset/raw/india_sms/spam_ham_india.csv`)

- Copied from `D:\india-spam-sms-classification-main\dataset\spam_ham_india.csv`
  (project `india-spam-sms-classification-main`, dataset `spam_ham_india.csv`).
- CSV with `Msg` and `Label` columns (`ham` / `spam`).
- Same label policy as UCI SMS: `ham` -> 0; `spam` excluded by default or `0` with
  `--spam-policy negative`; never `1`. Contributes only negatives, so it is used through
  `merge`.

### Mendeley SMS Phishing (`dataset/raw/mendeley_phishing/Dataset_5971.csv`)

- Extracted from `D:\SMS PHISHING DATASET FOR MACHINE LEARNING AND PATTERN RECOGNITION\Dataset_5971.zip`
  (the archive contains `Dataset_5971.csv`).
- CSV columns: `LABEL`, `TEXT`, `URL`, `EMAIL`, `PHONE`. The canonical `message` is
  `TEXT`; the `URL`, `EMAIL` and `PHONE` indicator columns are not used as features and
  are reported as `ignored_columns` in adapter metadata.
- `smishing` (matched case-insensitively: `smishing`, `Smishing`, `SMISHING`) -> `1`
  (scam positive); `ham` -> `0`; `spam` follows the shared ambiguous policy above
  (excluded by default or `0` with `--spam-policy negative`; never `1`).
- This is the positive SMS source in the merged dataset.

### Fake Job Postings (`dataset/raw/fake_jobs/fake_job_postings.csv`)

- Copied from `D:\fake_job_postings.csv`.
- Kaggle-style `fake_job_postings.csv` layout: one posting per row with `job_id`,
  `title`, `company_profile`, `description`, `requirements`, `benefits`, `industry`,
  `fraudulent` and other metadata columns.
- The canonical `message` joins the non-empty values of `title`, `company_profile`,
  `description`, `requirements` and `benefits` in that order with a blank line. `job_id`
  is preserved as `source_id`.
- Label column `fraudulent`: `1` -> scam (1), `0` -> legitimate (0). Labels are
  source-provided and have **not** been independently validated by the AI engine.
- Default category is `job_posting`; pass `--category-column industry` (single-source) or
  `--job-category-column industry` (`merge`) to use a source column instead.

## How outputs were generated

Run from `ai-engine/`:

```powershell
# Single-source outputs (dataset/processed/fake_jobs, dataset/processed/mendeley_phishing)
python scripts/ingest.py --source fake_jobs --input dataset/raw/fake_jobs/fake_job_postings.csv --name fake_jobs
python scripts/ingest.py --source mendeley_phishing --input dataset/raw/mendeley_phishing/Dataset_5971.csv --name mendeley_phishing

# Merged output (all four sources, first source wins on exact duplicates)
python scripts/merge.py `
  --source uci_sms=dataset/raw/uci_sms/SMSSpamCollection `
  --source fake_jobs=dataset/raw/fake_jobs/fake_job_postings.csv `
  --source mendeley_phishing=dataset/raw/mendeley_phishing/Dataset_5971.csv `
  --source india_sms=dataset/raw/india_sms/spam_ham_india.csv `
  --name merged
```

`uci_sms` and `india_sms` alone raise a `SplitError` by design (no positive class under
the label policy), so no single-source outputs exist for them. Results from the runs
above are recorded in each output folder's `quality_report.json` / `quality_report.md`.

## Phase 2 readiness and approval gate

Run from `ai-engine/` after regenerating the processed outputs:

```powershell
python scripts/verify_dataset.py --dataset-dir dataset/processed/merged
```

This checks the canonical columns, 0/1 labels, both classes present in every split,
non-empty messages, unique record ids, no duplicate-message leakage between splits, and
`normalized.csv` consistency against the split files. The local check on the current
merged dataset passes for 22,809 rows (train 15,966 / val 3,421 / test 3,422; 1,275
positive rows) with no duplicate leakage.

**Dataset approval is separate from readiness and is currently missing.** Phase 2
training requires team acceptance of the Phase 1 dataset review recorded in
`docs/dataset_approval.json` (currently `approved: false`) together with a
`quality_report_sha256` matching this dataset's `quality_report.json`. `verify_dataset.py`
and `scripts/train.py` report/exit as blocked until that record is completed. Do not edit
the approval file or train on `dataset/processed/` without team authorization.

## Privacy reminder

Processed files under `dataset/processed/` contain the original message text of the
source datasets. Keep them local; do not upload them to the backend, extension bundle,
public repository or shared drives. Only model parameters (`kernel`, `bias`) are intended
to leave user devices during federated learning.
