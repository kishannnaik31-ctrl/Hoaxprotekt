"""Canonical column schemas shared by adapters, pipeline and tests."""
from __future__ import annotations

SOURCE_GENERIC_CSV = "generic_csv"
SOURCE_UCI_SMS = "uci_sms"
SOURCE_FAKE_JOBS = "fake_jobs"
SOURCE_MENDELEY_PHISHING = "mendeley_phishing"
SOURCE_INDIA_SMS = "india_sms"

DEFAULT_CATEGORY = "uncategorized"

# Raw, pre-cleaning columns produced by every adapter.
RAW_COLUMNS: tuple[str, ...] = (
    "message",
    "raw_label",
    "category",
    "source",
    "source_id",
    "source_file",
    "row_number",
)

# Accepted, label-normalised, de-duplicated columns (before split assignment).
NORMALIZED_VALUE_COLUMNS: tuple[str, ...] = (
    "record_id",
    "message",
    "label",
    "category",
    "source",
    "source_id",
    "raw_label",
    "source_file",
)

# Final normalised schema (also used for train/val/test files).
NORMALIZED_COLUMNS: tuple[str, ...] = NORMALIZED_VALUE_COLUMNS + ("split",)

# Rows removed during cleaning are kept in excluded.csv for auditability.
EXCLUDED_COLUMNS: tuple[str, ...] = (
    "message",
    "raw_label",
    "category",
    "source",
    "source_id",
    "source_file",
    "row_number",
    "exclusion_reason",
    "exclusion_detail",
)

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")

REPORT_SCHEMA_VERSION = "1.0"
LABEL_VALIDATION_STATUS = "not_validated_by_ai_engine"
LABEL_VALIDATION_NOTE = (
    "Labels are taken from the source dataset or CSV as provided. The ingestion "
    "pipeline normalises, maps and filters labels but does not independently "
    "verify their correctness."
)
