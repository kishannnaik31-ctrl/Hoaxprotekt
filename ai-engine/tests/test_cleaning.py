"""Tests for cleaning, de-duplication and provenance (synthetic fixtures only)."""
from __future__ import annotations

import re

import pandas as pd
import pytest

from ai_engine.cleaning import (
    EXCLUSION_REASONS,
    clean_records,
    dedupe_key,
    make_record_id,
    normalize_category,
)
from ai_engine.errors import DataValidationError
from ai_engine.labels import build_label_map
from ai_engine.schema import EXCLUDED_COLUMNS, NORMALIZED_VALUE_COLUMNS


def test_happy_path_preserves_provenance_and_normalises_fields(make_raw) -> None:
    raw = make_raw(
        [
            {
                "message": "  SYNTHETIC FIXTURE scam text  ",
                "raw_label": "  Scam ",
                "category": "  Internship   Program ",
                "source": "demo_source",
                "source_id": "abc-1",
                "source_file": "demo.csv",
                "row_number": 7,
            },
            {
                "message": "SYNTHETIC FIXTURE legit text",
                "raw_label": "ham",
                "category": "",
                "source": "demo_source",
                "source_id": "abc-2",
                "row_number": 8,
            },
        ]
    )
    before = raw.copy(deep=True)
    result = clean_records(raw, build_label_map())

    assert list(result.clean.columns) == list(NORMALIZED_VALUE_COLUMNS)
    assert result.clean["label"].tolist() == [1, 0]
    assert result.clean["message"].tolist() == [
        "SYNTHETIC FIXTURE scam text",
        "SYNTHETIC FIXTURE legit text",
    ]
    assert result.clean["category"].tolist() == ["internship program", "uncategorized"]
    first = result.clean.iloc[0]
    assert first["raw_label"] == "Scam"
    assert first["source"] == "demo_source"
    assert first["source_id"] == "abc-1"
    assert first["source_file"] == "demo.csv"
    assert re.fullmatch(r"[0-9a-f]{16}", first["record_id"])
    assert first["record_id"] == make_record_id("demo_source", "abc-1", "SYNTHETIC FIXTURE scam text")
    assert result.excluded.empty
    assert result.stats["rows_read"] == 2
    assert result.stats["rows_after_cleaning"] == 2
    # Input frame is not mutated.
    pd.testing.assert_frame_equal(raw, before)


def test_category_normalisation_helpers() -> None:
    assert normalize_category("  Course   OFFER ") == "course offer"
    assert normalize_category("") == "uncategorized"
    assert normalize_category(None) == "uncategorized"
    assert dedupe_key(" a  b\tc\n ") == "a b c"


def test_empty_and_whitespace_messages_are_excluded(make_raw) -> None:
    raw = make_raw(
        [
            {"message": ""},
            {"message": "   \n\t "},
            {"message": "SYNTHETIC FIXTURE valid message"},
        ]
    )
    result = clean_records(raw, build_label_map())
    assert len(result.clean) == 1
    assert result.stats["excluded_counts"]["empty_message"] == 2
    assert result.stats["excluded_counts"]["total"] == 2
    assert list(result.excluded.columns) == list(EXCLUDED_COLUMNS)
    assert result.excluded["exclusion_reason"].tolist() == ["empty_message", "empty_message"]
    assert result.excluded["row_number"].tolist() == [1, 2]


def test_missing_labels_are_excluded_separately(make_raw) -> None:
    raw = make_raw(
        [
            {"message": "SYNTHETIC FIXTURE no label", "raw_label": ""},
            {"message": "SYNTHETIC FIXTURE blank label", "raw_label": "   "},
        ]
    )
    result = clean_records(raw, build_label_map())
    assert result.clean.empty
    assert result.stats["excluded_counts"]["missing_label"] == 2
    assert result.stats["unmapped_labels"] == {}


def test_unmapped_labels_are_excluded_and_counted(make_raw) -> None:
    raw = make_raw(
        [
            {"message": "SYNTHETIC FIXTURE ordinary spam 1", "raw_label": "spam"},
            {"message": "SYNTHETIC FIXTURE ordinary spam 2", "raw_label": " SPAM "},
            {"message": "SYNTHETIC FIXTURE unknown", "raw_label": "promo"},
            {"message": "SYNTHETIC FIXTURE valid", "raw_label": "scam"},
        ]
    )
    result = clean_records(raw, build_label_map())
    assert len(result.clean) == 1
    assert result.clean["label"].tolist() == [1]
    assert result.stats["unmapped_labels"] == {"promo": 1, "spam": 2}
    assert result.stats["excluded_counts"]["unmapped_label"] == 3
    excluded = result.excluded
    assert excluded["exclusion_reason"].tolist() == ["unmapped_label"] * 3
    assert excluded["raw_label"].tolist() == ["spam", "SPAM", "promo"]
    assert excluded["exclusion_detail"].tolist() == ["spam", "SPAM", "promo"]


def test_exact_duplicates_removed_first_occurrence_kept(make_raw) -> None:
    raw = make_raw(
        [
            {"message": "SYNTHETIC FIXTURE duplicate text", "category": "internship"},
            {"message": "SYNTHETIC FIXTURE duplicate text", "category": "course"},
            {"message": "  SYNTHETIC FIXTURE   duplicate   text  ", "category": "course"},
        ]
    )
    result = clean_records(raw, build_label_map())
    assert len(result.clean) == 1
    assert result.clean.iloc[0]["category"] == "internship"
    assert result.stats["excluded_counts"]["duplicate_message"] == 2
    assert result.stats["removed_duplicates"] == 2
    assert result.stats["duplicate_label_conflicts"] == 0
    kept_id = result.clean.iloc[0]["record_id"]
    assert result.excluded["exclusion_detail"].tolist() == [
        f"duplicate_of={kept_id}",
        f"duplicate_of={kept_id}",
    ]


def test_duplicate_detection_is_case_sensitive(make_raw) -> None:
    raw = make_raw(
        [
            {"message": "SYNTHETIC FIXTURE Same Text"},
            {"message": "SYNTHETIC FIXTURE same text"},
        ]
    )
    result = clean_records(raw, build_label_map())
    assert len(result.clean) == 2


def test_conflicting_duplicate_labels_are_counted(make_raw) -> None:
    raw = make_raw(
        [
            {"message": "SYNTHETIC FIXTURE conflicting duplicate", "raw_label": "scam"},
            {"message": "SYNTHETIC FIXTURE conflicting duplicate", "raw_label": "legit"},
        ]
    )
    result = clean_records(raw, build_label_map())
    assert len(result.clean) == 1
    assert result.clean["label"].tolist() == [1]
    assert result.stats["duplicate_label_conflicts"] == 1
    detail = result.excluded.iloc[0]["exclusion_detail"]
    assert "label_conflict=true(kept=1,dropped=0)" in detail


def test_unmapped_first_occurrence_does_not_block_valid_duplicate(make_raw) -> None:
    raw = make_raw(
        [
            {"message": "SYNTHETIC FIXTURE repeated text", "raw_label": "spam"},
            {"message": "SYNTHETIC FIXTURE repeated text", "raw_label": "scam"},
        ]
    )
    result = clean_records(raw, build_label_map())
    assert len(result.clean) == 1
    assert result.stats["excluded_counts"]["unmapped_label"] == 1
    assert result.stats["excluded_counts"]["duplicate_message"] == 0


def test_dedupe_key_and_accounting_hold_for_mixed_rows(make_raw) -> None:
    raw = make_raw(
        [
            {"message": ""},
            {"message": "SYNTHETIC FIXTURE row a", "raw_label": "scam"},
            {"message": "SYNTHETIC FIXTURE row a", "raw_label": "scam"},
            {"message": "SYNTHETIC FIXTURE row b", "raw_label": "spam"},
            {"message": "SYNTHETIC FIXTURE row c", "raw_label": ""},
            {"message": "SYNTHETIC FIXTURE row d", "raw_label": "legit"},
        ]
    )
    result = clean_records(raw, build_label_map())
    counts = result.stats["excluded_counts"]
    assert counts == {
        "empty_message": 1,
        "missing_label": 1,
        "unmapped_label": 1,
        "duplicate_message": 1,
        "total": 4,
    }
    assert result.stats["rows_after_cleaning"] == 2
    assert result.stats["rows_after_cleaning"] + counts["total"] == result.stats["rows_read"]
    assert set(result.stats["excluded_counts"]) == set(EXCLUSION_REASONS) | {"total"}


def test_missing_raw_columns_raise(make_raw) -> None:
    raw = make_raw([{"message": "SYNTHETIC FIXTURE text"}]).drop(columns=["raw_label"])
    with pytest.raises(DataValidationError, match="missing required raw columns"):
        clean_records(raw, build_label_map())


def test_invalid_label_map_raises(make_raw) -> None:
    raw = make_raw([{"message": "SYNTHETIC FIXTURE text"}])
    with pytest.raises(DataValidationError):
        clean_records(raw, {})
    with pytest.raises(DataValidationError):
        clean_records(raw, {"scam": 2})


def test_empty_raw_frame_returns_empty_results() -> None:
    from ai_engine.adapters.base import records_to_frame

    raw = records_to_frame([])
    result = clean_records(raw, build_label_map())
    assert result.clean.empty
    assert result.excluded.empty
    assert list(result.clean.columns) == list(NORMALIZED_VALUE_COLUMNS)
    assert result.stats["rows_read"] == 0
