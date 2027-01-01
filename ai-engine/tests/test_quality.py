"""Tests for data quality reports (synthetic fixtures only)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from ai_engine.pipeline import SourceSpec, run_ingestion, run_merged_ingestion, sha256_file


@pytest.fixture
def generic_run(tmp_path, generic_fixture):
    return run_ingestion(
        source="generic_csv",
        input_path=generic_fixture,
        dataset_name="synthetic_generic",
        output_dir=tmp_path,
    )


def test_report_structure_and_counts(generic_run, generic_fixture) -> None:
    report = generic_run.report
    assert report["schema_version"] == "1.0"
    assert report["dataset_name"] == "synthetic_generic"

    source = report["source"]
    assert source["adapter"] == "generic_csv"
    assert source["source"] == "generic_csv"
    assert source["file"] == "synthetic_generic.csv"
    assert source["sha256"] == sha256_file(generic_fixture)
    assert source["rows_read"] == 54

    assert report["label_validation"]["status"] == "not_validated_by_ai_engine"
    assert "does not independently verify" in report["label_validation"]["note"]

    cleaning = report["cleaning"]
    assert cleaning["rows_read"] == 54
    assert cleaning["rows_after_cleaning"] == 48
    assert cleaning["excluded_counts"] == {
        "empty_message": 2,
        "missing_label": 1,
        "unmapped_label": 1,
        "duplicate_message": 2,
        "total": 6,
    }
    assert cleaning["removed_duplicates"] == 2
    assert cleaning["duplicate_label_conflicts"] == 1
    assert cleaning["unmapped_labels"] == {"spam": 1}

    dataset = report["dataset"]
    assert dataset["rows"] == 48
    assert dataset["label_counts"] == {"0": 24, "1": 24}
    assert dataset["positive_rate"] == 0.5
    assert dataset["category_counts"] == {
        "certification": 16,
        "course": 16,
        "internship": 16,
    }
    assert dataset["source_counts"] == {"generic_csv": 48}
    text_stats = dataset["text_length_chars"]
    assert set(text_stats) == {"min", "max", "mean", "median"}
    assert text_stats["min"] > 0
    assert text_stats["max"] >= text_stats["median"] >= text_stats["min"]

    splitting = report["splitting"]
    assert splitting["random_state"] == 42
    assert splitting["ratios"] == {"train": 0.7, "val": 0.15, "test": 0.15}
    assert splitting["stratified_by"] == "label"
    assert splitting["total_across_splits"] == 48
    splits = splitting["splits"]
    assert set(splits) == {"train", "val", "test"}
    assert sum(splits[name]["rows"] for name in splits) == 48
    for summary in splits.values():
        assert summary["label_counts"]["0"] + summary["label_counts"]["1"] == summary["rows"]
        assert summary["label_counts"]["0"] > 0 and summary["label_counts"]["1"] > 0

    assert report["adapter"]["label_map"]["scam"] == 1
    assert report["adapter"]["label_map"]["legitimate"] == 0
    assert "spam" not in report["adapter"]["label_map"]
    assert report["adapter"]["metadata"]["columns"] == {
        "message": "message",
        "label": "label",
        "category": "category",
    }


def test_report_warnings_cover_cleaning_and_small_data_notes(generic_run) -> None:
    warnings = "\n".join(generic_run.report["warnings"]).lower()
    assert "not mapped to scam (1) or legitimate (0)" in warnings
    assert "'spam': 1" in warnings
    assert "duplicate message(s) were removed" in warnings
    assert "conflicting labels" in warnings
    assert "only 48 rows" in warnings
    assert "accounting check failed" not in warnings
    # Accepted generic fixture rows have no uncategorized categories.
    assert "uncategorized" not in warnings


def test_report_files_written_and_json_matches(generic_run) -> None:
    report = generic_run.report
    json_path = generic_run.files["quality_report_json"]
    md_path = generic_run.files["quality_report_md"]
    assert json_path == generic_run.output_dir / "quality_report.json"
    assert md_path == generic_run.output_dir / "quality_report.md"
    assert json.loads(json_path.read_text(encoding="utf-8")) == report
    markdown = md_path.read_text(encoding="utf-8")
    for heading in (
        "# Data Quality Report",
        "## Label policy",
        "## Cleaning funnel",
        "## Class balance",
        "## Splits (random_state=42",
        "## Categories",
        "## Text length",
        "## Warnings",
    ):
        assert heading in markdown
    assert "not_validated_by_ai_engine" in markdown


def test_reports_never_embed_raw_messages(generic_run) -> None:
    json_text = generic_run.files["quality_report_json"].read_text(encoding="utf-8")
    md_text = generic_run.files["quality_report_md"].read_text(encoding="utf-8")
    for text in (json_text, md_text):
        assert "SYNTHETIC FIXTURE S01" not in text
        assert "fictional test message" not in text
        assert "legitimate internship opportunity" not in text


def test_reports_and_csv_outputs_are_deterministic(tmp_path, generic_fixture) -> None:
    run_one = run_ingestion(
        source="generic_csv",
        input_path=generic_fixture,
        dataset_name="repeatable",
        output_dir=tmp_path / "run1",
    )
    run_two = run_ingestion(
        source="generic_csv",
        input_path=generic_fixture,
        dataset_name="repeatable",
        output_dir=tmp_path / "run2",
    )
    for key in (
        "normalized",
        "train",
        "val",
        "test",
        "excluded",
        "quality_report_json",
        "quality_report_md",
    ):
        assert run_one.files[key].read_bytes() == run_two.files[key].read_bytes(), key
    assert run_one.report == run_two.report


def test_merged_quality_report_contents_and_markdown(
    tmp_path, mendeley_fixture, fake_job_fixture, uci_fixture
) -> None:
    output = run_merged_ingestion(
        sources=[
            SourceSpec(
                source="mendeley_phishing",
                input_path=mendeley_fixture,
                adapter_options={"category": "sms"},
            ),
            SourceSpec(source="fake_jobs", input_path=fake_job_fixture),
            SourceSpec(
                source="uci_sms",
                input_path=uci_fixture,
                adapter_options={"category": "sms"},
            ),
        ],
        dataset_name="merged_quality",
        output_dir=tmp_path,
    )
    report = output.report
    assert report["schema_version"] == "1.0"
    assert report["dataset_kind"] == "merged"
    assert report["dataset_name"] == "merged_quality"
    assert report["source"] == {
        "adapter": "merged",
        "source": "merged",
        "file": None,
        "sha256": None,
        "rows_read": 92,
    }
    assert report["label_validation"]["status"] == "not_validated_by_ai_engine"
    assert report["cleaning"]["rows_read"] == 92
    assert report["cleaning"]["rows_after_cleaning"] == 73
    assert report["cleaning"]["excluded_counts"]["total"] == 19
    assert report["dataset"]["rows"] == 73
    assert report["dataset"]["label_counts"] == {"0": 41, "1": 32}
    assert report["dataset"]["source_counts"] == {
        "fake_jobs": 33,
        "mendeley_phishing": 32,
        "uci_sms": 8,
    }
    assert report["dataset"]["source_label_counts"] == {
        "fake_jobs": {"0": 17, "1": 16},
        "mendeley_phishing": {"0": 16, "1": 16},
        "uci_sms": {"0": 8, "1": 0},
    }
    assert report["merge"]["source_order"] == ["mendeley_phishing", "fake_jobs", "uci_sms"]
    assert report["merge"]["cross_source_duplicates_removed"] == 0
    assert report["merge"]["cross_source_label_conflicts"] == 0
    assert report["splitting"]["random_state"] == 42
    assert report["splitting"]["total_across_splits"] == 73
    for name in ("train", "val", "test"):
        split = report["splitting"]["splits"][name]
        assert "source_label_counts" in split
        assert set(split["source_label_counts"]) == {
            "fake_jobs",
            "mendeley_phishing",
            "uci_sms",
        }
    for item in report["inputs"]:
        assert set(item) >= {
            "source",
            "adapter",
            "file",
            "sha256",
            "rows_read",
            "rows_after_cleaning",
            "rows_kept_after_merge",
            "excluded_counts",
            "label_map",
            "label_notes",
        }
        assert item["sha256"] is not None
    warnings = "\n".join(report["warnings"])
    assert "mendeley_phishing: 'promo': 1, 'spam': 2" in warnings
    assert "uci_sms: 'promo': 1, 'spam': 8" in warnings
    assert "fake_jobs: 'unknown': 1" in warnings
    assert "contribute only one class" in warnings
    assert "accounting check failed" not in warnings.lower()

    json_path = output.files["quality_report_json"]
    md_path = output.files["quality_report_md"]
    assert json.loads(json_path.read_text(encoding="utf-8")) == report
    markdown = md_path.read_text(encoding="utf-8")
    for heading in (
        "# Data Quality Report - merged_quality (merged)",
        "## Inputs",
        "## Label policy",
        "## Cleaning funnel (aggregated)",
        "## Merge and de-duplication",
        "## Class balance (merged, cleaned data)",
        "## Splits (random_state=42",
        "## Categories (merged, cleaned data)",
        "## Text length",
        "## Warnings",
    ):
        assert heading in markdown
    assert "not_validated_by_ai_engine" in markdown
    assert "| uci_sms |" in markdown
    assert "kept only from the first source" not in markdown
    for text in (json_path.read_text(encoding="utf-8"), markdown):
        assert "SYNTHETIC FIXTURE" not in text


def test_merged_report_notes_cross_source_duplicates(tmp_path, generic_fixture) -> None:
    import csv as csv_module

    generic = pd.read_csv(generic_fixture, dtype=str, keep_default_na=False)
    first_message = generic[generic["label"] == "scam"].iloc[0]["message"]
    second = tmp_path / "second_source.csv"
    with second.open("w", encoding="utf-8", newline="") as handle:
        writer = csv_module.writer(handle, lineterminator="\n")
        writer.writerow(["LABEL", "TEXT", "URL", "EMAIL", "PHONE"])
        writer.writerow(["ham", first_message, "No", "No", "No"])
        writer.writerow(["smishing", "SYNTHETIC FIXTURE MEN-X02: unique fictional smishing text.", "yes", "No", "No"])
    output = run_merged_ingestion(
        sources=[
            SourceSpec(source="generic_csv", input_path=generic_fixture),
            SourceSpec(source="mendeley_phishing", input_path=second),
        ],
        dataset_name="merged_cross",
        output_dir=tmp_path / "out",
    )
    report = output.report
    assert report["merge"]["cross_source_duplicates_removed"] == 1
    assert report["merge"]["cross_source_label_conflicts"] == 1
    assert report["cleaning"]["duplicate_label_conflicts"] == 2
    warnings = "\n".join(report["warnings"])
    assert "more than one source" in warnings
    assert "conflicting labels" in warnings
    markdown = output.files["quality_report_md"].read_text(encoding="utf-8")
    assert "Cross-source duplicates removed: 1 (label conflicts: 1)" in markdown
    assert "Cross-source duplicates removed: 0" not in markdown
    assert "SYNTHETIC FIXTURE" not in markdown
    assert "SYNTHETIC FIXTURE" not in output.files["quality_report_json"].read_text(encoding="utf-8")
