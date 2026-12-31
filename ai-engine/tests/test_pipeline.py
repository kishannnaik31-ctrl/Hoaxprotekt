"""End-to-end Phase 1 pipeline tests (synthetic fixtures only)."""
from __future__ import annotations

import csv
import json

import pandas as pd
import pytest

from ai_engine.errors import DataValidationError, IngestionError, SplitError
from ai_engine.pipeline import (
    SourceSpec,
    default_dataset_name,
    run_ingestion,
    run_merged_ingestion,
    validate_dataset_name,
)
from ai_engine.schema import (
    EXCLUDED_COLUMNS,
    NORMALIZED_COLUMNS,
    NORMALIZED_VALUE_COLUMNS,
    SPLIT_NAMES,
)
from ai_engine.splitting import SplitConfig


def _read(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def test_generic_pipeline_end_to_end(tmp_path, generic_fixture) -> None:
    output = run_ingestion(
        source="generic_csv",
        input_path=generic_fixture,
        dataset_name="synthetic_generic",
        output_dir=tmp_path,
    )
    out_dir = tmp_path / "synthetic_generic"
    assert output.output_dir == out_dir
    expected_files = {
        "normalized": "normalized.csv",
        "train": "train.csv",
        "val": "val.csv",
        "test": "test.csv",
        "excluded": "excluded.csv",
        "quality_report_json": "quality_report.json",
        "quality_report_md": "quality_report.md",
    }
    assert {key: path.name for key, path in output.files.items()} == expected_files
    for path in output.files.values():
        assert path.is_file() and path.stat().st_size > 0

    normalized = _read(output.files["normalized"])
    assert list(normalized.columns) == list(NORMALIZED_COLUMNS)
    assert len(normalized) == 48
    assert set(normalized["label"]) == {"0", "1"}
    assert normalized["record_id"].is_unique
    assert set(normalized["category"]) == {"internship", "course", "certification"}
    assert set(normalized["source"]) == {"generic_csv"}
    assert set(normalized["source_file"]) == {"synthetic_generic.csv"}
    assert set(normalized["raw_label"]) <= {"scam", "fraud", "1", "legitimate", "0", "safe"}
    assert normalized["label"].value_counts().to_dict() == {"1": 24, "0": 24}

    split_frames = {name: _read(output.files[name]) for name in SPLIT_NAMES}
    combined = pd.concat(split_frames.values())
    assert len(combined) == 48
    assert combined["record_id"].is_unique
    assert set(combined["record_id"]) == set(normalized["record_id"])
    for name, frame in split_frames.items():
        assert list(frame.columns) == list(NORMALIZED_COLUMNS)
        assert set(frame["split"]) == {name}
        expected = normalized[normalized["split"] == name].reset_index(drop=True)
        pd.testing.assert_frame_equal(frame, expected)
        assert len(frame) > 0
        assert set(frame["label"]) == {"0", "1"}
    # Exact duplicate messages never leak across splits.
    message_sets = {name: set(frame["message"]) for name, frame in split_frames.items()}
    assert message_sets["train"].isdisjoint(message_sets["val"])
    assert message_sets["train"].isdisjoint(message_sets["test"])
    assert message_sets["val"].isdisjoint(message_sets["test"])
    assert len(combined["message"]) == combined["message"].nunique()

    excluded = _read(output.files["excluded"])
    assert list(excluded.columns) == list(EXCLUDED_COLUMNS)
    assert len(excluded) == 6
    assert excluded["exclusion_reason"].value_counts().to_dict() == {
        "empty_message": 2,
        "duplicate_message": 2,
        "missing_label": 1,
        "unmapped_label": 1,
    }
    # Excluded rows other than duplicates are not present in the cleaned dataset.
    non_duplicate_excluded = excluded[excluded["exclusion_reason"] != "duplicate_message"]
    assert set(non_duplicate_excluded["message"]).isdisjoint(set(normalized["message"]))
    report = json.loads(output.files["quality_report_json"].read_text(encoding="utf-8"))
    assert report == output.report
    assert report["cleaning"]["rows_after_cleaning"] == 48
    assert report["splitting"]["total_across_splits"] == 48


def test_fake_job_pipeline_end_to_end(tmp_path, fake_job_fixture) -> None:
    output = run_ingestion(
        source="fake_jobs",
        input_path=fake_job_fixture,
        dataset_name="synthetic_fake_jobs",
        output_dir=tmp_path,
    )
    normalized = _read(output.files["normalized"])
    assert len(normalized) == 33
    assert normalized["label"].value_counts().to_dict() == {"0": 17, "1": 16}
    assert set(normalized["category"]) == {"job_posting"}
    assert set(normalized["source"]) == {"fake_jobs"}
    assert normalized["record_id"].is_unique

    # Multi-line composed messages survive a CSV write/read round trip.
    first = normalized[normalized["source_id"] == "SYN-JOB-001"].iloc[0]
    parts = first["message"].split("\n\n")
    assert len(parts) == 5
    assert parts[0].startswith("SYNTHETIC FIXTURE SYN-JOB-001")
    assert normalized[normalized["source_id"] == "SYN-JOB-035"].iloc[0]["message"] == (
        "SYNTHETIC FIXTURE SYN-JOB-035: fictional test posting with only requirements text."
    )

    assert output.cleaning.stats["excluded_counts"] == {
        "empty_message": 1,
        "missing_label": 0,
        "unmapped_label": 1,
        "duplicate_message": 1,
        "total": 3,
    }
    excluded = _read(output.files["excluded"])
    assert excluded.set_index("source_id").loc["SYN-JOB-033", "exclusion_reason"] == "duplicate_message"
    assert excluded.set_index("source_id").loc["SYN-JOB-034", "exclusion_reason"] == "empty_message"
    assert excluded.set_index("source_id").loc["SYN-JOB-036", "exclusion_reason"] == "unmapped_label"

    split_frames = {name: _read(output.files[name]) for name in SPLIT_NAMES}
    assert sum(len(frame) for frame in split_frames.values()) == 33
    for frame in split_frames.values():
        assert set(frame["label"]) == {"0", "1"}
    message_sets = {name: set(frame["message"]) for name, frame in split_frames.items()}
    assert message_sets["train"].isdisjoint(message_sets["val"])
    assert message_sets["train"].isdisjoint(message_sets["test"])
    assert message_sets["val"].isdisjoint(message_sets["test"])

    report = output.report
    assert report["source"]["adapter"] == "fake_jobs"
    assert report["cleaning"]["duplicate_label_conflicts"] == 0
    assert report["adapter"]["metadata"]["columns"]["text"] == [
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits",
    ]


def test_fake_job_pipeline_with_category_column(tmp_path, fake_job_fixture) -> None:
    output = run_ingestion(
        source="fake_jobs",
        input_path=fake_job_fixture,
        dataset_name="synthetic_fake_jobs_industry",
        output_dir=tmp_path,
        adapter_options={"category_column": "industry"},
    )
    normalized = _read(output.files["normalized"])
    assert set(normalized["category"]) == {"fictional education", "fictional tech"}
    assert output.report["dataset"]["category_counts"] == {
        "fictional education": 17,
        "fictional tech": 16,
    }


def test_uci_pipeline_fails_cleanly_without_scam_positives(tmp_path, uci_fixture) -> None:
    """UCI SMS Spam defaults to ham=0 and spam excluded: no positive class exists."""
    output_base = tmp_path / "out"
    with pytest.raises(SplitError, match="requires both classes"):
        run_ingestion(
            source="uci_sms",
            input_path=uci_fixture,
            dataset_name="synthetic_uci",
            output_dir=output_base,
        )
    assert not output_base.exists()


def test_uci_adapter_negative_policy_still_has_no_positives(tmp_path, uci_fixture) -> None:
    with pytest.raises(SplitError, match="requires both classes"):
        run_ingestion(
            source="uci_sms",
            input_path=uci_fixture,
            dataset_name="synthetic_uci_neg",
            output_dir=tmp_path / "out",
            adapter_options={"spam_policy": "negative"},
        )
    assert not (tmp_path / "out").exists()


def test_generic_pipeline_with_explicit_spam_mapping(tmp_path, generic_fixture) -> None:
    output = run_ingestion(
        source="generic_csv",
        input_path=generic_fixture,
        dataset_name="synthetic_generic_spam_negative",
        output_dir=tmp_path,
        adapter_options={"label_overrides": {"spam": 0}},
    )
    normalized = _read(output.files["normalized"])
    assert len(normalized) == 49
    assert normalized["label"].value_counts().to_dict() == {"0": 25, "1": 24}
    assert output.cleaning.stats["unmapped_labels"] == {}
    assert output.cleaning.stats["excluded_counts"]["total"] == 5
    assert output.report["adapter"]["label_map"]["spam"] == 0
    assert output.report["adapter"]["metadata"]["label_overrides"] == {"spam": 0}
    assert sum(len(_read(output.files[name])) for name in SPLIT_NAMES) == 49


def test_pipeline_no_valid_rows_raises_ingestion_error(tmp_path) -> None:
    source = tmp_path / "only_spam.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["message", "label", "category"])
        writer.writerow(["SYNTHETIC FIXTURE ordinary spam advertisement", "spam", "course"])
    output_base = tmp_path / "out"
    with pytest.raises(IngestionError, match="No valid labelled records"):
        run_ingestion(
            source="generic_csv",
            input_path=source,
            dataset_name="empty_after_cleaning",
            output_dir=output_base,
        )
    assert not output_base.exists()


def test_pipeline_missing_input_does_not_create_output(tmp_path) -> None:
    output_base = tmp_path / "out"
    with pytest.raises(DataValidationError, match="not found"):
        run_ingestion(
            source="generic_csv",
            input_path=tmp_path / "absent.csv",
            dataset_name="absent",
            output_dir=output_base,
        )
    assert not output_base.exists()


def test_pipeline_unknown_source_raises(tmp_path, generic_fixture) -> None:
    with pytest.raises(DataValidationError, match="Unknown source adapter"):
        run_ingestion(
            source="unknown",
            input_path=generic_fixture,
            dataset_name="x",
            output_dir=tmp_path,
        )


def test_pipeline_custom_split_config_is_reported(tmp_path, generic_fixture) -> None:
    config = SplitConfig(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, random_state=7)
    output = run_ingestion(
        source="generic_csv",
        input_path=generic_fixture,
        dataset_name="custom_split",
        output_dir=tmp_path,
        split_config=config,
    )
    count_a = output.cleaning.clean
    from ai_engine.splitting import split_dataset

    a = split_dataset(count_a, SplitConfig(random_state=42))
    b = split_dataset(count_a, config)
    assert a.normalized["split"].tolist() != b.normalized["split"].tolist()
    assert output.report["splitting"]["random_state"] == 7
    assert output.report["splitting"]["ratios"] == {"train": 0.6, "val": 0.2, "test": 0.2}
    total = sum(_read(output.files[name]).shape[0] for name in SPLIT_NAMES)
    assert total == 48
    assert output.report["splitting"]["total_across_splits"] == 48


def test_pipeline_is_reproducible_across_runs(tmp_path, generic_fixture) -> None:
    run_one = run_ingestion(
        source="generic_csv",
        input_path=generic_fixture,
        dataset_name="repeat",
        output_dir=tmp_path / "one",
    )
    run_two = run_ingestion(
        source="generic_csv",
        input_path=generic_fixture,
        dataset_name="repeat",
        output_dir=tmp_path / "two",
    )
    for key in ("normalized", "train", "val", "test", "excluded", "quality_report_json", "quality_report_md"):
        assert run_one.files[key].read_bytes() == run_two.files[key].read_bytes()
    assert run_one.report == run_two.report


def test_default_dataset_name_slugifies() -> None:
    assert default_dataset_name("dataset/raw/example.csv") == "example"
    assert default_dataset_name("C:/data/My Data (v2).csv") == "My-Data-v2"
    assert default_dataset_name("SMSSpamCollection") == "SMSSpamCollection"
    assert default_dataset_name("...csv") == "dataset"
    assert len(default_dataset_name("a" * 100 + ".csv")) <= 64


@pytest.mark.parametrize(
    "bad_name",
    ["", "   ", "../evil", "a/b", "a\\b", ".hidden", "-leading", "has space", "x" * 65],
)
def test_validate_dataset_name_rejects_unsafe_names(bad_name) -> None:
    with pytest.raises(DataValidationError):
        validate_dataset_name(bad_name)


def test_validate_dataset_name_accepts_expected_names() -> None:
    for name in ("demo", "demo_1", "demo-set.v2", "A"):
        assert validate_dataset_name(name) == name


# ---------------------------------------------------------------------------
# Mendeley SMS phishing pipeline
# ---------------------------------------------------------------------------


def test_mendeley_pipeline_end_to_end(tmp_path, mendeley_fixture) -> None:
    output = run_ingestion(
        source="mendeley_phishing",
        input_path=mendeley_fixture,
        dataset_name="synthetic_mendeley",
        output_dir=tmp_path,
    )
    normalized = _read(output.files["normalized"])
    assert len(normalized) == 32
    assert normalized["label"].value_counts().to_dict() == {"0": 16, "1": 16}
    assert set(normalized["source"]) == {"mendeley_phishing"}
    assert set(normalized["category"]) == {"uncategorized"}
    assert normalized["record_id"].is_unique
    assert set(normalized["raw_label"]) == {"ham", "smishing", "Smishing"}

    split_frames = {name: _read(output.files[name]) for name in SPLIT_NAMES}
    combined = pd.concat(split_frames.values())
    assert len(combined) == 32
    assert combined["record_id"].is_unique
    for name, frame in split_frames.items():
        assert list(frame.columns) == list(NORMALIZED_COLUMNS)
        assert set(frame["split"]) == {name}
        assert set(frame["label"]) == {"0", "1"}
    message_sets = {name: set(frame["message"]) for name, frame in split_frames.items()}
    assert message_sets["train"].isdisjoint(message_sets["val"])
    assert message_sets["train"].isdisjoint(message_sets["test"])
    assert message_sets["val"].isdisjoint(message_sets["test"])

    report = output.report
    assert report["source"]["adapter"] == "mendeley_phishing"
    assert report["source"]["file"] == "synthetic_mendeley_phishing.csv"
    assert report["adapter"]["label_map"]["smishing"] == 1
    assert report["adapter"]["label_map"]["ham"] == 0
    assert "spam" not in report["adapter"]["label_map"]
    assert report["adapter"]["metadata"]["ignored_columns"] == ["URL", "EMAIL", "PHONE"]
    assert report["cleaning"]["rows_after_cleaning"] == 32
    assert report["cleaning"]["unmapped_labels"] == {"promo": 1, "spam": 2}
    assert report["splitting"]["random_state"] == 42
    assert report["splitting"]["total_across_splits"] == 32


# ---------------------------------------------------------------------------
# Merged pipeline
# ---------------------------------------------------------------------------


def test_merged_pipeline_with_three_synthetic_sources(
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
        dataset_name="synthetic_merged",
        output_dir=tmp_path,
    )
    normalized = _read(output.files["normalized"])
    assert list(normalized.columns) == list(NORMALIZED_COLUMNS)
    assert len(normalized) == 73
    assert normalized["record_id"].is_unique
    assert normalized["label"].value_counts().to_dict() == {"0": 41, "1": 32}
    assert normalized["source"].value_counts().to_dict() == {
        "fake_jobs": 33,
        "mendeley_phishing": 32,
        "uci_sms": 8,
    }
    assert normalized["category"].value_counts().to_dict() == {"sms": 40, "job_posting": 33}
    assert set(normalized["category"]) == {"sms", "job_posting"}

    split_frames = {name: _read(output.files[name]) for name in SPLIT_NAMES}
    combined = pd.concat(split_frames.values())
    assert len(combined) == 73
    assert combined["record_id"].is_unique
    for name, frame in split_frames.items():
        assert list(frame.columns) == list(NORMALIZED_COLUMNS)
        assert set(frame["split"]) == {name}
        assert set(frame["label"]) == {"0", "1"}
    message_sets = {name: set(frame["message"]) for name, frame in split_frames.items()}
    assert message_sets["train"].isdisjoint(message_sets["val"])
    assert message_sets["train"].isdisjoint(message_sets["test"])
    assert message_sets["val"].isdisjoint(message_sets["test"])

    excluded = _read(output.files["excluded"])
    assert list(excluded.columns) == list(EXCLUDED_COLUMNS)
    assert len(excluded) == 19
    assert excluded["exclusion_reason"].value_counts().to_dict() == {
        "unmapped_label": 13,
        "duplicate_message": 3,
        "empty_message": 3,
    }
    assert excluded["source"].value_counts().to_dict() == {
        "uci_sms": 11,
        "mendeley_phishing": 5,
        "fake_jobs": 3,
    }

    report = output.report
    assert report["dataset_kind"] == "merged"
    assert report["source"]["adapter"] == "merged"
    assert report["source"]["rows_read"] == 92
    assert report["cleaning"]["rows_read"] == 92
    assert report["cleaning"]["rows_after_cleaning"] == 73
    assert report["cleaning"]["excluded_counts"] == {
        "empty_message": 3,
        "missing_label": 0,
        "unmapped_label": 13,
        "duplicate_message": 3,
        "total": 19,
    }
    assert report["cleaning"]["duplicate_label_conflicts"] == 0
    assert report["cleaning"]["unmapped_labels"] == {
        "promo": 2,
        "spam": 10,
        "unknown": 1,
    }
    assert [item["source"] for item in report["inputs"]] == [
        "mendeley_phishing",
        "fake_jobs",
        "uci_sms",
    ]
    assert [item["rows_read"] for item in report["inputs"]] == [37, 36, 19]
    assert [item["rows_after_cleaning"] for item in report["inputs"]] == [32, 33, 8]
    assert [item["rows_kept_after_merge"] for item in report["inputs"]] == [32, 33, 8]
    assert report["merge"]["source_order"] == ["mendeley_phishing", "fake_jobs", "uci_sms"]
    assert report["merge"]["cross_source_duplicates_removed"] == 0
    assert report["merge"]["cross_source_label_conflicts"] == 0
    assert report["dataset"]["label_counts"] == {"0": 41, "1": 32}
    assert report["dataset"]["source_label_counts"] == {
        "fake_jobs": {"0": 17, "1": 16},
        "mendeley_phishing": {"0": 16, "1": 16},
        "uci_sms": {"0": 8, "1": 0},
    }
    assert report["splitting"]["total_across_splits"] == 73
    for split_summary in report["splitting"]["splits"].values():
        assert split_summary["source_label_counts"]["uci_sms"]["1"] == 0
        assert split_summary["label_counts"]["0"] > 0
        assert split_summary["label_counts"]["1"] > 0
    warnings = "\n".join(report["warnings"])
    assert "Some merged sources contribute only one class" in warnings
    assert "uci_sms (only label 0)" in warnings
    assert "more than one source" not in warnings
    assert "accounting check failed" not in warnings.lower()
    assert json.loads(output.files["quality_report_json"].read_text(encoding="utf-8")) == report
    assert output.excluded is not None and len(output.excluded) == 19


def test_merged_pipeline_cross_source_duplicates_and_conflicts(tmp_path, generic_fixture) -> None:
    generic = pd.read_csv(generic_fixture, dtype=str, keep_default_na=False)
    first_message = generic[generic["label"] == "scam"].iloc[0]["message"]
    second = tmp_path / "second_source.csv"
    with second.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["LABEL", "TEXT", "URL", "EMAIL", "PHONE"])
        # Exact duplicate of a generic_csv scam message, but labelled ham (negative).
        writer.writerow(["ham", first_message, "No", "No", "No"])
        # Unique smishing message that should survive the merge.
        writer.writerow(
            ["smishing", "SYNTHETIC FIXTURE MEN-X01: unique fictional smishing message.", "yes", "No", "No"]
        )

    output = run_merged_ingestion(
        sources=[
            SourceSpec(source="generic_csv", input_path=generic_fixture),
            SourceSpec(source="mendeley_phishing", input_path=second, adapter_options={"category": "sms"}),
        ],
        dataset_name="cross_source",
        output_dir=tmp_path / "out",
    )
    normalized = _read(output.files["normalized"])
    assert len(normalized) == 49
    assert normalized["label"].value_counts().to_dict() == {"0": 24, "1": 25}
    assert normalized["source"].value_counts().to_dict() == {
        "generic_csv": 48,
        "mendeley_phishing": 1,
    }
    kept = normalized[normalized["message"] == first_message].iloc[0]
    assert kept["source"] == "generic_csv"
    assert kept["label"] == "1"

    excluded = _read(output.files["excluded"])
    assert len(excluded) == 7
    cross = excluded[excluded["source"] == "mendeley_phishing"]
    assert len(cross) == 1
    row = cross.iloc[0]
    assert row["exclusion_reason"] == "duplicate_message"
    assert row["exclusion_detail"].startswith("cross_source_duplicate_of=")
    assert "kept_source=generic_csv" in row["exclusion_detail"]
    assert "label_conflict=true(kept=1,dropped=0)" in row["exclusion_detail"]
    assert row["row_number"] == "1"
    assert row["source_id"] == "row:1"

    report = output.report
    assert report["merge"]["source_order"] == ["generic_csv", "mendeley_phishing"]
    assert report["merge"]["cross_source_duplicates_removed"] == 1
    assert report["merge"]["cross_source_label_conflicts"] == 1
    assert [item["rows_kept_after_merge"] for item in report["inputs"]] == [48, 1]
    assert report["cleaning"]["rows_read"] == 56
    assert report["cleaning"]["rows_after_cleaning"] == 49
    assert report["cleaning"]["excluded_counts"]["duplicate_message"] == 3
    assert report["cleaning"]["excluded_counts"]["total"] == 7
    assert report["cleaning"]["duplicate_label_conflicts"] == 2
    warnings = "\n".join(report["warnings"])
    assert "more than one source" in warnings
    assert "conflicting labels" in warnings


def test_merged_pipeline_negative_spam_policy(
    tmp_path, uci_fixture, mendeley_fixture
) -> None:
    output = run_merged_ingestion(
        sources=[
            SourceSpec(
                source="uci_sms",
                input_path=uci_fixture,
                adapter_options={"spam_policy": "negative", "category": "sms"},
            ),
            SourceSpec(
                source="mendeley_phishing",
                input_path=mendeley_fixture,
                adapter_options={"spam_policy": "negative", "category": "sms"},
            ),
        ],
        dataset_name="merged_negative",
        output_dir=tmp_path,
    )
    normalized = _read(output.files["normalized"])
    assert len(normalized) == 50
    assert normalized["label"].value_counts().to_dict() == {"0": 34, "1": 16}
    assert normalized["source"].value_counts().to_dict() == {
        "mendeley_phishing": 34,
        "uci_sms": 16,
    }
    assert set(normalized["category"]) == {"sms"}
    uci_rows = normalized[normalized["source"] == "uci_sms"]
    assert set(uci_rows["label"]) == {"0"}
    report = output.report
    assert report["cleaning"]["unmapped_labels"] == {"promo": 2}
    assert report["cleaning"]["excluded_counts"]["unmapped_label"] == 2
    for item in report["inputs"]:
        assert item["label_map"]["spam"] == 0
    assert report["splitting"]["total_across_splits"] == 50


def test_merged_pipeline_errors_do_not_create_output(tmp_path, uci_fixture, generic_fixture) -> None:
    output_base = tmp_path / "out"
    with pytest.raises(DataValidationError, match="at least one source"):
        run_merged_ingestion(sources=[], dataset_name="none", output_dir=output_base)
    with pytest.raises(SplitError, match="requires both classes"):
        run_merged_ingestion(
            sources=[SourceSpec(source="uci_sms", input_path=uci_fixture)],
            dataset_name="single_class",
            output_dir=output_base,
        )
    with pytest.raises(DataValidationError, match="appears more than once"):
        run_merged_ingestion(
            sources=[
                SourceSpec(source="generic_csv", input_path=generic_fixture),
                SourceSpec(source="generic_csv", input_path=generic_fixture),
            ],
            dataset_name="duplicate_source",
            output_dir=output_base,
        )
    with pytest.raises(DataValidationError, match="not found"):
        run_merged_ingestion(
            sources=[SourceSpec(source="generic_csv", input_path=tmp_path / "absent.csv")],
            dataset_name="absent",
            output_dir=output_base,
        )
    assert not output_base.exists()

    # A source that yields no valid rows after cleaning is an explicit error.
    only_spam = tmp_path / "only_spam_sms.tsv"
    only_spam.write_text("spam\tSYNTHETIC FIXTURE only ordinary spam\n", encoding="utf-8")
    with pytest.raises(IngestionError, match="produced no valid labelled records"):
        run_merged_ingestion(
            sources=[
                SourceSpec(source="generic_csv", input_path=generic_fixture),
                SourceSpec(source="uci_sms", input_path=only_spam),
            ],
            dataset_name="empty_source",
            output_dir=output_base,
        )
    assert not output_base.exists()


def test_merged_pipeline_reproducible(tmp_path, mendeley_fixture, fake_job_fixture) -> None:
    kwargs = dict(
        sources=[
            SourceSpec(source="mendeley_phishing", input_path=mendeley_fixture, adapter_options={"category": "sms"}),
            SourceSpec(source="fake_jobs", input_path=fake_job_fixture),
        ],
        dataset_name="merged_repeat",
    )
    run_one = run_merged_ingestion(output_dir=tmp_path / "one", **kwargs)
    run_two = run_merged_ingestion(output_dir=tmp_path / "two", **kwargs)
    assert len(run_one.split_result.normalized) == 65
    for key in ("normalized", "train", "val", "test", "excluded", "quality_report_json", "quality_report_md"):
        assert run_one.files[key].read_bytes() == run_two.files[key].read_bytes(), key
    assert run_one.report == run_two.report
