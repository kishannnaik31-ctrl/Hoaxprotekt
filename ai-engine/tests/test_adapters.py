"""Adapter tests using synthetic fixtures only."""
from __future__ import annotations

import csv

import pytest

from ai_engine.adapters import get_adapter
from ai_engine.adapters.fake_jobs import DEFAULT_TEXT_COLUMNS, compose_job_message
from ai_engine.cleaning import clean_records
from ai_engine.errors import DataValidationError
from ai_engine.schema import RAW_COLUMNS


def _write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if header is not None:
            writer.writerow(header)
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_returns_adapters_and_rejects_unknown() -> None:
    assert get_adapter("generic_csv").name == "generic_csv"
    assert get_adapter("uci_sms").name == "uci_sms"
    assert get_adapter("fake_jobs").name == "fake_jobs"
    assert get_adapter("mendeley_phishing").name == "mendeley_phishing"
    assert get_adapter("india_sms").name == "india_sms"
    with pytest.raises(DataValidationError, match="Unknown source adapter"):
        get_adapter("no_such_source")


# ---------------------------------------------------------------------------
# Generic CSV adapter
# ---------------------------------------------------------------------------


def test_generic_adapter_loads_synthetic_fixture(generic_fixture) -> None:
    adapter = get_adapter("generic_csv")
    result = adapter.load(generic_fixture)
    assert result.name == "generic_csv"
    assert result.source == "generic_csv"
    assert len(result.raw) == 54
    assert result.input_rows == 54
    assert list(result.raw.columns) == list(RAW_COLUMNS)
    assert result.raw["row_number"].tolist() == list(range(1, 55))
    assert result.raw["source_id"].tolist()[:3] == ["row:1", "row:2", "row:3"]
    assert set(result.raw["source_file"]) == {"synthetic_generic.csv"}
    assert set(result.raw["source"]) == {"generic_csv"}
    assert result.raw.iloc[0]["raw_label"] == "scam"
    assert result.raw.iloc[1]["raw_label"] == "legitimate"
    assert result.raw.iloc[0]["message"].startswith("SYNTHETIC FIXTURE S01")
    assert "spam" not in result.label_map
    assert result.label_map["scam"] == 1
    assert result.label_map["legitimate"] == 0
    assert result.metadata["columns"] == {
        "message": "message",
        "label": "label",
        "category": "category",
    }
    assert "spam" in result.label_notes


def test_generic_adapter_aliases_and_optional_category(tmp_path) -> None:
    path = tmp_path / "aliases.csv"
    _write_csv(
        path,
        ["text", "class"],
        [
            ["SYNTHETIC FIXTURE alias row 1", "scam"],
            ["SYNTHETIC FIXTURE alias row 2", "legit"],
        ],
    )
    result = get_adapter("generic_csv").load(path)
    assert result.metadata["columns"] == {"message": "text", "label": "class", "category": None}
    assert result.raw["category"].tolist() == ["", ""]
    assert result.raw["message"].tolist() == [
        "SYNTHETIC FIXTURE alias row 1",
        "SYNTHETIC FIXTURE alias row 2",
    ]


def test_generic_adapter_explicit_columns_and_overrides(tmp_path) -> None:
    path = tmp_path / "explicit.csv"
    _write_csv(
        path,
        ["Body", "TARGET", "Kind"],
        [
            ["SYNTHETIC FIXTURE explicit row 1", "ordinary_ad", "course"],
            ["SYNTHETIC FIXTURE explicit row 2", "bad", "internship"],
        ],
    )
    result = get_adapter("generic_csv").load(
        path,
        message_column="body",
        label_column="target",
        category_column="kind",
        label_overrides={"ordinary_ad": 0, "bad": 1},
    )
    assert result.metadata["columns"] == {"message": "Body", "label": "TARGET", "category": "Kind"}
    assert result.raw["message"].tolist() == [
        "SYNTHETIC FIXTURE explicit row 1",
        "SYNTHETIC FIXTURE explicit row 2",
    ]
    assert result.label_map["ordinary_ad"] == 0
    assert result.label_map["bad"] == 1
    cleaned = clean_records(result.raw, result.label_map)
    assert cleaned.clean["label"].tolist() == [0, 1]
    assert cleaned.clean["category"].tolist() == ["course", "internship"]
    assert cleaned.clean["raw_label"].tolist() == ["ordinary_ad", "bad"]


@pytest.mark.parametrize("missing_column", ["message", "label"])
def test_generic_adapter_missing_required_column(tmp_path, missing_column) -> None:
    header = ["message", "label", "category"]
    header.remove(missing_column)
    path = tmp_path / "missing.csv"
    _write_csv(path, header, [["x", "y", "z"][: len(header)]])
    with pytest.raises(DataValidationError, match="Could not find"):
        get_adapter("generic_csv").load(path)


def test_generic_adapter_missing_explicit_column_lists_available(tmp_path) -> None:
    path = tmp_path / "cols.csv"
    _write_csv(path, ["message", "label"], [["SYNTHETIC FIXTURE text", "scam"]])
    with pytest.raises(DataValidationError, match="Available columns"):
        get_adapter("generic_csv").load(path, category_column="nope")


def test_generic_adapter_invalid_files(tmp_path) -> None:
    with pytest.raises(DataValidationError, match="not found"):
        get_adapter("generic_csv").load(tmp_path / "absent.csv")
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DataValidationError, match="empty"):
        get_adapter("generic_csv").load(empty)
    header_only = tmp_path / "header_only.csv"
    header_only.write_text("message,label,category\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="no data rows"):
        get_adapter("generic_csv").load(header_only)
    wrong_type = tmp_path / "data.txt"
    wrong_type.write_text("message,label\nSYNTHETIC FIXTURE x,scam\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="Unsupported file type"):
        get_adapter("generic_csv").load(wrong_type)


# ---------------------------------------------------------------------------
# UCI SMS Spam adapter
# ---------------------------------------------------------------------------


def test_uci_adapter_raw_headerless_tsv(uci_fixture) -> None:
    result = get_adapter("uci_sms").load(uci_fixture)
    assert len(result.raw) == 19
    assert result.input_rows == 19
    assert result.metadata["delimiter"] == "tab"
    assert result.metadata["header"] is False
    assert result.metadata["spam_policy"] == "exclude"
    assert result.metadata["ambiguous_labels_excluded"] == ["spam"]
    assert result.label_map["ham"] == 0
    assert "spam" not in result.label_map
    assert set(result.raw["source"]) == {"uci_sms"}
    assert set(result.raw["source_file"]) == {"synthetic_uci_sms.tsv"}
    # Commas and double quotes in raw messages survive untouched.
    assert result.raw.iloc[0]["message"] == (
        "SYNTHETIC FIXTURE SMS-H01: fictional ham-like message, with a comma."
    )
    assert result.raw.iloc[1]["message"] == (
        'SYNTHETIC FIXTURE SMS-H02: fictional ham-like message with "quoted" words.'
    )
    assert "spam" in result.label_notes
    assert "never mapped to 1" in result.label_notes


def test_uci_adapter_spam_policy_exclude_vs_negative(uci_fixture) -> None:
    adapter = get_adapter("uci_sms")
    excluded_result = adapter.load(uci_fixture)
    cleaned = clean_records(excluded_result.raw, excluded_result.label_map)
    assert len(cleaned.clean) == 8
    assert cleaned.clean["label"].tolist() == [0] * 8
    assert cleaned.stats["excluded_counts"] == {
        "empty_message": 1,
        "missing_label": 0,
        "unmapped_label": 9,
        "duplicate_message": 1,
        "total": 11,
    }
    assert cleaned.stats["unmapped_labels"] == {"promo": 1, "spam": 8}

    negative_result = adapter.load(uci_fixture, spam_policy="negative", category="SMS")
    assert negative_result.label_map["spam"] == 0
    assert negative_result.label_map.get("spam") != 1
    assert negative_result.metadata["spam_policy"] == "negative"
    assert negative_result.metadata["ambiguous_labels_excluded"] == []
    cleaned_negative = clean_records(negative_result.raw, negative_result.label_map)
    assert len(cleaned_negative.clean) == 16
    assert cleaned_negative.clean["label"].tolist() == [0] * 16
    assert cleaned_negative.clean["category"].tolist() == ["sms"] * 16
    assert cleaned_negative.stats["excluded_counts"] == {
        "empty_message": 1,
        "missing_label": 0,
        "unmapped_label": 1,
        "duplicate_message": 1,
        "total": 3,
    }
    assert cleaned_negative.stats["unmapped_labels"] == {"promo": 1}


def test_uci_adapter_rejects_invalid_spam_policy(uci_fixture) -> None:
    with pytest.raises(DataValidationError, match="spam_policy"):
        get_adapter("uci_sms").load(uci_fixture, spam_policy="positive")


def test_uci_adapter_csv_with_header(tmp_path, uci_fixture) -> None:
    csv_path = tmp_path / "sms_export.csv"
    rows = [
        ["ham", 'SYNTHETIC FIXTURE CSV-H01: fictional message, with comma and "quotes".'],
        ["spam", "SYNTHETIC FIXTURE CSV-S01: fictional advertisement."],
    ]
    _write_csv(csv_path, ["v1", "v2"], rows)
    result = get_adapter("uci_sms").load(csv_path)
    assert len(result.raw) == 2
    assert result.metadata["delimiter"] == "comma"
    assert result.metadata["header"] is True
    assert result.raw["raw_label"].tolist() == ["ham", "spam"]
    assert result.raw["message"].tolist() == [row[1] for row in rows]
    assert "spam" not in result.label_map

    # A headerless comma-separated export is accepted too.
    plain_path = tmp_path / "sms_plain.csv"
    _write_csv(plain_path, None, [["ham", "SYNTHETIC FIXTURE plain message"]])
    plain = get_adapter("uci_sms").load(plain_path)
    assert plain.metadata["header"] is False
    assert plain.raw["raw_label"].tolist() == ["ham"]


def test_uci_adapter_invalid_files(tmp_path) -> None:
    with pytest.raises(DataValidationError, match="not found"):
        get_adapter("uci_sms").load(tmp_path / "missing.tsv")
    no_delim = tmp_path / "single_column.txt"
    no_delim.write_text("justonelonglinewithoutdelimiter\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="delimiter"):
        get_adapter("uci_sms").load(no_delim)
    bad_cols = tmp_path / "bad_header.csv"
    _write_csv(bad_cols, ["label", "somethingelse"], [["ham", "text"]])
    with pytest.raises(DataValidationError, match="Could not find a message column"):
        get_adapter("uci_sms").load(bad_cols)


# ---------------------------------------------------------------------------
# Fake job adapter
# ---------------------------------------------------------------------------


def test_compose_job_message_skips_empty_fields() -> None:
    message = compose_job_message(
        {"title": " SYNTHETIC FIXTURE title ", "description": "", "requirements": " req "},
        ["title", "description", "requirements"],
    )
    assert message == "SYNTHETIC FIXTURE title\n\nreq"
    assert compose_job_message({}, ["title"]) == ""


def test_fake_job_adapter_loads_synthetic_fixture(fake_job_fixture) -> None:
    result = get_adapter("fake_jobs").load(fake_job_fixture)
    assert len(result.raw) == 36
    assert result.input_rows == 36
    assert list(result.raw.columns) == list(RAW_COLUMNS)
    assert result.metadata["columns"]["label"] == "fraudulent"
    assert result.metadata["columns"]["text"] == list(DEFAULT_TEXT_COLUMNS)
    assert result.metadata["columns"]["category"] is None
    assert result.metadata["default_category"] == "job_posting"
    assert set(result.raw["category"]) == {"job_posting"}
    assert result.raw.iloc[0]["source_id"] == "SYN-JOB-001"
    assert result.raw.iloc[0]["raw_label"] == "1"
    assert result.raw.iloc[16]["raw_label"] == "0"
    first_message = result.raw.iloc[0]["message"]
    assert first_message.split("\n\n") == [
        "SYNTHETIC FIXTURE SYN-JOB-001: fictional test posting title",
        "SYNTHETIC FIXTURE SYN-JOB-001 company profile: fictional text for testing.",
        "SYNTHETIC FIXTURE SYN-JOB-001 description: fictional posting description for adapter tests.",
        "SYNTHETIC FIXTURE SYN-JOB-001 requirements: fictional requirements text.",
        "SYNTHETIC FIXTURE SYN-JOB-001 benefits: fictional benefits text.",
    ]
    # Row 2 has no benefits, so only four non-empty parts are joined.
    assert len(result.raw.iloc[1]["message"].split("\n\n")) == 4
    assert not result.raw.iloc[1]["message"].endswith("\n\n")
    assert result.label_map["1"] == 1
    assert result.label_map["0"] == 0
    assert "spam" not in result.label_map
    assert "not been independently validated" in result.label_notes


def test_fake_job_adapter_cleaning_and_dedup(fake_job_fixture) -> None:
    result = get_adapter("fake_jobs").load(fake_job_fixture)
    cleaned = clean_records(result.raw, result.label_map)
    assert cleaned.stats["rows_read"] == 36
    assert cleaned.stats["rows_after_cleaning"] == 33
    assert cleaned.stats["excluded_counts"] == {
        "empty_message": 1,
        "missing_label": 0,
        "unmapped_label": 1,
        "duplicate_message": 1,
        "total": 3,
    }
    assert cleaned.clean["label"].value_counts().to_dict() == {0: 17, 1: 16}
    assert cleaned.clean["record_id"].is_unique
    excluded = cleaned.excluded.set_index("source_id")
    assert excluded.loc["SYN-JOB-033", "exclusion_reason"] == "duplicate_message"
    assert excluded.loc["SYN-JOB-034", "exclusion_reason"] == "empty_message"
    assert excluded.loc["SYN-JOB-036", "exclusion_reason"] == "unmapped_label"
    # SYN-JOB-035 has only requirements text and is a valid negative record.
    row_035 = cleaned.clean[cleaned.clean["source_id"] == "SYN-JOB-035"].iloc[0]
    assert row_035["label"] == 0
    assert row_035["message"] == (
        "SYNTHETIC FIXTURE SYN-JOB-035: fictional test posting with only requirements text."
    )


def test_fake_job_adapter_custom_columns(fake_job_fixture, tmp_path) -> None:
    adapter = get_adapter("fake_jobs")
    text_only = adapter.load(
        fake_job_fixture, text_columns=["title", "description"], category_column="industry"
    )
    assert text_only.metadata["columns"]["text"] == ["title", "description"]
    assert text_only.metadata["columns"]["category"] == "industry"
    first = text_only.raw.iloc[0]
    assert first["message"] == (
        "SYNTHETIC FIXTURE SYN-JOB-001: fictional test posting title\n\n"
        "SYNTHETIC FIXTURE SYN-JOB-001 description: fictional posting description for adapter tests."
    )
    assert first["category"] == "Fictional Education"
    assert text_only.raw.iloc[1]["category"] == "Fictional Tech"
    cleaned = clean_records(text_only.raw, text_only.label_map)
    assert cleaned.clean["category"].iloc[0] == "fictional education"

    # Custom label column and default category.
    path = tmp_path / "jobs_min.csv"
    _write_csv(
        path,
        ["title", "verdict"],
        [["SYNTHETIC FIXTURE job title", "fake"], ["SYNTHETIC FIXTURE other job", "legit"]],
    )
    custom = adapter.load(path, label_column="verdict", default_category=" Internship ")
    assert custom.metadata["columns"]["label"] == "verdict"
    assert custom.metadata["default_category"] == "Internship"
    assert custom.raw["source_id"].tolist() == ["row:1", "row:2"]
    assert custom.raw["category"].tolist() == ["Internship", "Internship"]
    cleaned_custom = clean_records(custom.raw, custom.label_map)
    assert cleaned_custom.clean["label"].tolist() == [1, 0]
    assert cleaned_custom.clean["category"].tolist() == ["internship", "internship"]


def test_fake_job_adapter_errors(tmp_path, fake_job_fixture) -> None:
    adapter = get_adapter("fake_jobs")
    with pytest.raises(DataValidationError, match="Label column 'nonexistent' not found"):
        adapter.load(fake_job_fixture, label_column="nonexistent")
    with pytest.raises(DataValidationError, match="Text column 'nonexistent' not found"):
        adapter.load(fake_job_fixture, text_columns=["title", "nonexistent"])
    with pytest.raises(DataValidationError, match="at least one column"):
        adapter.load(fake_job_fixture, text_columns=["  "])
    no_text = tmp_path / "no_text.csv"
    _write_csv(no_text, ["alpha", "beta", "fraudulent"], [["a", "b", "1"]])
    with pytest.raises(DataValidationError, match="No default fake-job text columns"):
        adapter.load(no_text)


# ---------------------------------------------------------------------------
# Mendeley SMS phishing adapter
# ---------------------------------------------------------------------------


def test_mendeley_adapter_loads_synthetic_fixture(mendeley_fixture) -> None:
    result = get_adapter("mendeley_phishing").load(mendeley_fixture)
    assert result.name == "mendeley_phishing"
    assert result.source == "mendeley_phishing"
    assert len(result.raw) == 37
    assert result.input_rows == 37
    assert list(result.raw.columns) == list(RAW_COLUMNS)
    assert result.metadata["columns"] == {"label": "LABEL", "message": "TEXT"}
    assert result.metadata["ignored_columns"] == ["URL", "EMAIL", "PHONE"]
    assert result.metadata["spam_policy"] == "exclude"
    assert result.metadata["ambiguous_labels_excluded"] == ["spam"]
    assert result.label_map["ham"] == 0
    assert result.label_map["smishing"] == 1
    assert "spam" not in result.label_map
    assert set(result.raw["source"]) == {"mendeley_phishing"}
    assert set(result.raw["source_file"]) == {"synthetic_mendeley_phishing.csv"}
    assert set(result.raw["source_id"].iloc[:2]) == {"row:1", "row:2"}
    assert result.raw.iloc[0]["message"].startswith("SYNTHETIC FIXTURE MEN-H01")
    assert result.raw.iloc[16]["raw_label"] == "smishing"
    assert "smishing -> 1" in result.label_notes
    assert "never mapped to 1" in result.label_notes


def test_mendeley_adapter_cleaning_and_spam_policy(mendeley_fixture) -> None:
    adapter = get_adapter("mendeley_phishing")
    result = adapter.load(mendeley_fixture)
    cleaned = clean_records(result.raw, result.label_map)
    assert len(cleaned.clean) == 32
    assert cleaned.clean["label"].value_counts().to_dict() == {0: 16, 1: 16}
    assert cleaned.stats["excluded_counts"] == {
        "empty_message": 1,
        "missing_label": 0,
        "unmapped_label": 3,
        "duplicate_message": 1,
        "total": 5,
    }
    assert cleaned.stats["unmapped_labels"] == {"promo": 1, "spam": 2}
    assert set(cleaned.clean["category"]) == {"uncategorized"}

    negative = adapter.load(mendeley_fixture, spam_policy="negative", category="SMS")
    assert negative.label_map["spam"] == 0
    assert negative.label_map.get("spam") != 1
    assert negative.metadata["spam_policy"] == "negative"
    assert negative.metadata["ambiguous_labels_excluded"] == []
    cleaned_negative = clean_records(negative.raw, negative.label_map)
    assert len(cleaned_negative.clean) == 34
    assert cleaned_negative.clean["label"].value_counts().to_dict() == {0: 18, 1: 16}
    assert cleaned_negative.stats["excluded_counts"] == {
        "empty_message": 1,
        "missing_label": 0,
        "unmapped_label": 1,
        "duplicate_message": 1,
        "total": 3,
    }
    assert cleaned_negative.stats["unmapped_labels"] == {"promo": 1}
    assert set(cleaned_negative.clean["category"]) == {"sms"}


def test_mendeley_adapter_errors_and_explicit_columns(tmp_path, mendeley_fixture) -> None:
    adapter = get_adapter("mendeley_phishing")
    with pytest.raises(DataValidationError, match="spam_policy"):
        adapter.load(mendeley_fixture, spam_policy="positive")
    explicit = adapter.load(
        mendeley_fixture, message_column="text", label_column="label", category="sms"
    )
    assert explicit.metadata["columns"] == {"label": "LABEL", "message": "TEXT"}
    with pytest.raises(DataValidationError, match="Message column 'nope' not found"):
        adapter.load(mendeley_fixture, message_column="nope")
    bad = tmp_path / "bad_mendeley.csv"
    _write_csv(bad, ["LABEL", "UNRELATED"], [["ham", "SYNTHETIC FIXTURE text"]])
    with pytest.raises(DataValidationError, match="Could not find a message column"):
        adapter.load(bad)


# ---------------------------------------------------------------------------
# India SMS adapter
# ---------------------------------------------------------------------------


def test_india_adapter_loads_synthetic_fixture(india_fixture) -> None:
    result = get_adapter("india_sms").load(india_fixture)
    assert result.name == "india_sms"
    assert result.source == "india_sms"
    assert len(result.raw) == 35
    assert result.input_rows == 35
    assert list(result.raw.columns) == list(RAW_COLUMNS)
    assert result.metadata["columns"] == {"label": "Label", "message": "Msg"}
    assert result.metadata["spam_policy"] == "exclude"
    assert result.metadata["ambiguous_labels_excluded"] == ["spam"]
    assert result.label_map["ham"] == 0
    assert "spam" not in result.label_map
    assert set(result.raw["source"]) == {"india_sms"}
    assert set(result.raw["source_file"]) == {"synthetic_india_sms.csv"}
    assert result.raw.iloc[0]["message"].startswith("SYNTHETIC FIXTURE IND-H01")
    assert "never mapped to 1" in result.label_notes


def test_india_adapter_cleaning_and_spam_policy(india_fixture) -> None:
    adapter = get_adapter("india_sms")
    result = adapter.load(india_fixture)
    cleaned = clean_records(result.raw, result.label_map)
    assert len(cleaned.clean) == 16
    assert cleaned.clean["label"].tolist() == [0] * 16
    assert cleaned.stats["excluded_counts"] == {
        "empty_message": 1,
        "missing_label": 0,
        "unmapped_label": 17,
        "duplicate_message": 1,
        "total": 19,
    }
    assert cleaned.stats["unmapped_labels"] == {"promo": 1, "spam": 16}

    negative = adapter.load(india_fixture, spam_policy="negative", category="sms")
    assert negative.label_map["spam"] == 0
    cleaned_negative = clean_records(negative.raw, negative.label_map)
    assert len(cleaned_negative.clean) == 32
    assert cleaned_negative.clean["label"].tolist() == [0] * 32
    assert cleaned_negative.stats["excluded_counts"] == {
        "empty_message": 1,
        "missing_label": 0,
        "unmapped_label": 1,
        "duplicate_message": 1,
        "total": 3,
    }
    assert cleaned_negative.stats["unmapped_labels"] == {"promo": 1}
    assert set(cleaned_negative.clean["category"]) == {"sms"}


def test_india_adapter_errors_and_explicit_columns(tmp_path, india_fixture) -> None:
    adapter = get_adapter("india_sms")
    with pytest.raises(DataValidationError, match="spam_policy"):
        adapter.load(india_fixture, spam_policy="positive")
    explicit = adapter.load(india_fixture, message_column="msg", label_column="label")
    assert explicit.input_rows == 35
    with pytest.raises(DataValidationError, match="Label column 'nope' not found"):
        adapter.load(india_fixture, label_column="nope")
    bad = tmp_path / "bad_india.csv"
    _write_csv(bad, ["UNRELATED", "Label"], [["SYNTHETIC FIXTURE text", "ham"]])
    with pytest.raises(DataValidationError, match="Could not find a message column"):
        adapter.load(bad)


def test_sms_common_rejects_spam_override_and_bad_policy() -> None:
    from ai_engine.adapters.sms_common import build_sms_label_map

    with pytest.raises(DataValidationError, match="ambiguous spam label"):
        build_sms_label_map(positive_overrides={"spam": 1})
    with pytest.raises(DataValidationError, match="spam_policy"):
        build_sms_label_map(spam_policy="positive")
    mapping = build_sms_label_map(positive_overrides={"smishing": 1})
    assert mapping["smishing"] == 1
    assert mapping["ham"] == 0
    assert "spam" not in mapping
