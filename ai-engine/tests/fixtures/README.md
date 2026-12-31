# Test fixtures (synthetic only)

Every file in this directory is **hand-written synthetic test data** created
for unit tests. The messages, labels, categories, job postings and identifiers
are fictional and exist only to exercise the ingestion code paths.

- Files are prefixed with `SYNTHETIC FIXTURE` on purpose.
- They are **not** real dataset records and must never be treated as training
  data, merged into `dataset/raw/`, or used to make claims about real-world data.
- Mocked/adapted structures only imitate the *shape* of the team datasets:
  - `synthetic_uci_sms.tsv`: headerless, tab-separated `label<TAB>text`, like
    the original UCI `SMSSpamCollection` file (labels `ham` / `spam`).
  - `synthetic_india_sms.csv`: `Msg,Label` CSV with `ham` / `spam` labels, like
    the India Spam SMS dataset.
  - `synthetic_mendeley_phishing.csv`: `LABEL,TEXT,URL,EMAIL,PHONE` CSV with
    `ham`, `smishing` (mixed casing) and `spam` labels, like the Mendeley SMS
    phishing dataset.
  - `synthetic_fake_jobs.csv`: job-posting style columns with `fraudulent` 0/1,
    like a fake-job posting dataset.
  - `synthetic_generic.csv`: canonical `message,label,category` CSV.
