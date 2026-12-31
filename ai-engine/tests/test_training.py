"""Phase 2 training pipeline tests: approval gate and tiny synthetic integration run.

The integration test trains on a tiny hand-written synthetic dataset in a
temporary directory with a temporary recorded approval.  It never reads or
trains on the real processed dataset.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ai_engine.approval import APPROVAL_SCHEMA, sha256_file
from ai_engine.bundle import load_bundle, validate_bundle
from ai_engine.datasets import read_processed_csv
from ai_engine.errors import DatasetApprovalError, DataValidationError, TrainingError
from ai_engine.schema import NORMALIZED_COLUMNS, SPLIT_NAMES
from ai_engine.training import (
    BUNDLE_FILENAME,
    REPORT_JSON_FILENAME,
    REPORT_MD_FILENAME,
    REPORT_SCHEMA,
    SANITY_FILENAME,
    TEST_PREDICTIONS_FILENAME,
    THRESHOLD_CSV_FILENAME,
    TrainingConfig,
    run_training,
)

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_MARKER = "PrivateSyntheticMarkerWord"
SCAM_PHRASE = "urgent pay registration fee limited seats scam offer"
LEGIT_PHRASE = "official university placement portal internship genuine notice"


def _make_synthetic_processed_dataset(root: Path) -> Path:
    """Write a tiny processed dataset (20 train / 10 val / 10 test) to ``root``."""
    import pandas as pd

    dataset_dir = root / "processed" / "synthetic_training"
    dataset_dir.mkdir(parents=True)
    layout = {
        "train": (8, 12),
        "val": (4, 6),
        "test": (4, 6),
    }
    frames = []
    for split in SPLIT_NAMES:
        positives, negatives = layout[split]
        rows = []
        for index in range(positives):
            rows.append(
                {
                    "record_id": f"{split}_pos_{index:03d}",
                    "message": f"{PRIVATE_MARKER} {SCAM_PHRASE} unique scam token s{split}{index}",
                    "label": "1",
                    "category": "sms" if index % 2 == 0 else "job_posting",
                    "source": "uci_sms" if index % 2 == 0 else "fake_jobs",
                    "source_id": f"{split}:pos:{index}",
                    "raw_label": "scam",
                    "source_file": "synthetic.csv",
                    "split": split,
                }
            )
        for index in range(negatives):
            rows.append(
                {
                    "record_id": f"{split}_neg_{index:03d}",
                    "message": f"{PRIVATE_MARKER} {LEGIT_PHRASE} unique legit token n{split}{index}",
                    "label": "0",
                    "category": "sms" if index % 2 == 0 else "job_posting",
                    "source": "uci_sms" if index % 2 == 0 else "fake_jobs",
                    "source_id": f"{split}:neg:{index}",
                    "raw_label": "legit",
                    "source_file": "synthetic.csv",
                    "split": split,
                }
            )
        frame = pd.DataFrame(rows, columns=list(NORMALIZED_COLUMNS))
        frame.to_csv(dataset_dir / f"{split}.csv", index=False, lineterminator="\n")
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(
        dataset_dir / "normalized.csv", index=False, lineterminator="\n"
    )
    (dataset_dir / "quality_report.json").write_text(
        json.dumps({"dataset_name": "synthetic_training", "rows": 40}) + "\n",
        encoding="utf-8",
    )
    return dataset_dir


def _write_approval(dataset_dir: Path, path: Path, *, approved: bool = True) -> Path:
    record = {
        "schema": APPROVAL_SCHEMA,
        "approved": approved,
        "approved_by": "Synthetic Test Reviewer" if approved else None,
        "approved_at": "2026-12-31T12:00:00Z" if approved else None,
        "revoked": False,
        "dataset": str(dataset_dir),
        "quality_report_sha256": sha256_file(dataset_dir / "quality_report.json"),
        "scope": "unit-test synthetic dataset approval",
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


def _strict_json(path: Path) -> dict:
    def reject(constant: str) -> None:
        raise AssertionError(f"non-finite JSON constant in output: {constant}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def test_default_config_matches_phase2_contract() -> None:
    config = TrainingConfig()
    assert config.dataset_dir == Path("dataset/processed/merged")
    assert config.seed == 42
    assert config.batch_size == 64
    assert config.max_epochs == 30
    assert config.patience == 3
    assert config.learning_rates == (0.01, 0.001)
    assert 0.0 < config.target_recall <= 1.0
    assert Path(config.approval_path).name == "dataset_approval.json"


def test_unapproved_dataset_blocks_before_reading_data_or_writing(tmp_path: Path) -> None:
    dataset_dir = _make_synthetic_processed_dataset(tmp_path)
    approval = _write_approval(dataset_dir, tmp_path / "approval.json", approved=False)
    output_dir = tmp_path / "outputs" / "phase2"
    config = TrainingConfig(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        approval_path=approval,
    )
    with pytest.raises(DatasetApprovalError, match="not been recorded"):
        run_training(config)
    assert not output_dir.exists()
    assert not (tmp_path / "outputs").exists()


def test_missing_approval_file_blocks(tmp_path: Path) -> None:
    dataset_dir = _make_synthetic_processed_dataset(tmp_path)
    config = TrainingConfig(
        dataset_dir=dataset_dir,
        output_dir=tmp_path / "out",
        approval_path=tmp_path / "absent.json",
    )
    with pytest.raises(DatasetApprovalError, match="not found"):
        run_training(config)
    assert not (tmp_path / "out").exists()


def test_stale_approval_blocks(tmp_path: Path) -> None:
    dataset_dir = _make_synthetic_processed_dataset(tmp_path)
    approval = _write_approval(dataset_dir, tmp_path / "approval.json")
    (dataset_dir / "quality_report.json").write_text('{"changed": true}\n', encoding="utf-8")
    config = TrainingConfig(
        dataset_dir=dataset_dir,
        output_dir=tmp_path / "out",
        approval_path=approval,
    )
    with pytest.raises(DatasetApprovalError, match="does not match"):
        run_training(config)
    assert not (tmp_path / "out").exists()


def test_approved_but_missing_tensorflow_fails_without_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_engine import training as training_module

    dataset_dir = _make_synthetic_processed_dataset(tmp_path)
    approval = _write_approval(dataset_dir, tmp_path / "approval.json")
    output_dir = tmp_path / "out"
    monkeypatch.setattr(training_module, "tensorflow_available", lambda: False)
    config = TrainingConfig(dataset_dir=dataset_dir, output_dir=output_dir, approval_path=approval)
    with pytest.raises(TrainingError, match="TensorFlow is not installed"):
        run_training(config)
    assert not output_dir.exists()


def test_approved_but_invalid_dataset_fails_without_output(tmp_path: Path) -> None:
    dataset_dir = _make_synthetic_processed_dataset(tmp_path)
    approval = _write_approval(dataset_dir, tmp_path / "approval.json")
    # Corrupt a split CSV after approval (quality report hash is unchanged).
    train_path = dataset_dir / "train.csv"
    frame = read_processed_csv(train_path)
    frame.loc[0, "label"] = "7"
    frame.to_csv(train_path, index=False, lineterminator="\n")
    output_dir = tmp_path / "out"
    config = TrainingConfig(dataset_dir=dataset_dir, output_dir=output_dir, approval_path=approval)
    with pytest.raises(DataValidationError, match="labels other than 0/1"):
        run_training(config)
    assert not output_dir.exists()


def test_train_cli_exits_3_when_blocked(tmp_path: Path) -> None:
    dataset_dir = _make_synthetic_processed_dataset(tmp_path)
    approval = _write_approval(dataset_dir, tmp_path / "approval.json", approved=False)
    output_dir = tmp_path / "cli_out"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train.py"),
            "--dataset-dir",
            str(dataset_dir),
            "--approval-file",
            str(approval),
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 3
    assert "BLOCKED" in completed.stderr
    assert "not been recorded" in completed.stderr
    assert not output_dir.exists()


def test_tiny_synthetic_training_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("tensorflow", reason="TensorFlow not installed; training test NOT TESTED")
    dataset_dir = _make_synthetic_processed_dataset(tmp_path)
    approval = _write_approval(dataset_dir, tmp_path / "approval.json")
    output_dir = tmp_path / "artifacts" / "phase2"
    config = TrainingConfig(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        approval_path=approval,
        batch_size=8,
        max_epochs=3,
        patience=2,
        learning_rates=(0.01, 0.001),
        target_recall=0.8,
    )
    result = run_training(config)
    report = result.report

    # All expected files exist and no extra unexpected artifact types are needed.
    for filename in (
        BUNDLE_FILENAME,
        REPORT_JSON_FILENAME,
        REPORT_MD_FILENAME,
        THRESHOLD_CSV_FILENAME,
        SANITY_FILENAME,
        TEST_PREDICTIONS_FILENAME,
    ):
        assert (output_dir / filename).is_file(), filename
    report_from_disk = _strict_json(output_dir / REPORT_JSON_FILENAME)
    assert report_from_disk == report

    # Report identity, approval and environment.
    assert report["schema"] == REPORT_SCHEMA
    assert report["status"] == "completed"
    assert report["approval"]["approved_by"] == "Synthetic Test Reviewer"
    assert report["approval"]["quality_report_sha256"] == sha256_file(
        dataset_dir / "quality_report.json"
    )
    assert report["environment"]["tensorflow"] not in (None, "not installed")
    assert "python" in report["environment"]

    # Dataset and feature extraction.
    assert report["dataset"]["total_rows"] == 40
    assert report["dataset"]["splits"]["train"]["rows"] == 20
    assert report["dataset"]["splits"]["val"]["rows"] == 10
    assert report["dataset"]["splits"]["test"]["rows"] == 10
    assert report["feature_extraction"]["feature_spec_version"] == "hoaxprotekt-hash-v1"
    assert report["feature_extraction"]["feature_dim"] == 2048
    assert report["feature_extraction"]["dtype"] == "float32"
    assert report["feature_extraction"]["matrix_shapes"] == {
        "train": [20, 2048],
        "val": [10, 2048],
        "test": [10, 2048],
    }
    assert report["feature_extraction"]["matrix_dtypes"] == {
        "train": "float32",
        "val": "float32",
        "test": "float32",
    }

    # Class weights computed from the train split only: n/(K*n_c).
    assert report["class_weight"]["source"] == "train split only"
    assert report["class_weight"]["0"] == pytest.approx(20 / (2 * 12), rel=1e-9)
    assert report["class_weight"]["1"] == pytest.approx(20 / (2 * 8), rel=1e-9)

    # Training contract.
    cfg = report["training_config"]
    assert cfg["seed"] == 42
    assert cfg["batch_size"] == 8
    assert cfg["max_epochs"] == 3
    assert cfg["early_stopping_patience"] == 2
    assert cfg["early_stopping_monitor"] == "val_loss"
    assert cfg["learning_rate_candidates"] == [0.01, 0.001]
    assert cfg["loss"] == "binary_crossentropy"
    assert cfg["optimizer"] == "Adam"
    assert cfg["expected_parameter_count"] == 2049
    assert cfg["test_used_for_training_or_threshold"] is False
    assert len(report["candidates"]) == 2
    for candidate in report["candidates"]:
        assert candidate["learning_rate"] in (0.01, 0.001)
        assert 1 <= candidate["epochs_run"] <= 3
        assert candidate["best_val_loss"] is not None
        assert candidate["valid"] is True
        assert len(candidate["history"]["loss"]) == candidate["epochs_run"]
        assert len(candidate["history"]["val_loss"]) == candidate["epochs_run"]
    valid_losses = [c["best_val_loss"] for c in report["candidates"]]
    assert report["selected_candidate"]["best_val_loss"] == min(valid_losses)
    assert report["selected_candidate"]["learning_rate"] in (0.01, 0.001)

    # Validation-only threshold selection, frozen for test.
    threshold = report["threshold_selection"]["chosen_threshold"]
    assert report["threshold_selection"]["selection_data"] == "validation split only"
    assert 0.0 < threshold < 1.0
    assert report["validation"]["at_chosen_threshold"]["threshold"] == threshold
    assert report["validation"]["at_0_5"]["threshold"] == 0.5
    assert report["test"]["evaluated_once_after_freeze"] is True
    assert report["test"]["threshold_frozen"] == threshold
    assert report["test"]["overall"]["threshold"] == threshold
    assert report["test"]["overall"]["rows"] == 10
    assert set(report["test"]["by_category"]) <= {"sms", "job_posting"}
    assert set(report["test"]["by_source"]) <= {"uci_sms", "fake_jobs"}

    # Threshold analysis table marks exactly one chosen threshold.
    with (output_dir / THRESHOLD_CSV_FILENAME).open(encoding="utf-8", newline="") as handle:
        table_rows = list(csv.DictReader(handle))
    assert len(table_rows) == len(report["threshold_selection"]["table"])
    chosen_rows = [row for row in table_rows if row["chosen"] == "True"]
    assert len(chosen_rows) == 1
    assert float(chosen_rows[0]["threshold"]) == threshold

    # Canonical bundle on disk: valid, canonical order, reload-verified.
    bundle = load_bundle(output_dir / BUNDLE_FILENAME)
    assert bundle == result.bundle
    assert validate_bundle(bundle) == bundle
    assert list(bundle.keys()) == [
        "format",
        "format_version",
        "model_type",
        "feature_spec_version",
        "feature_dim",
        "dtype",
        "threshold",
        "weights",
        "metadata",
    ]
    assert list(bundle["weights"].keys()) == ["kernel", "bias"]
    assert bundle["format"] == "hoaxprotekt.linear-model"
    assert bundle["format_version"] == 1
    assert bundle["model_type"] == "logistic_regression"
    assert bundle["feature_spec_version"] == "hoaxprotekt-hash-v1"
    assert bundle["feature_dim"] == 2048
    assert bundle["dtype"] == "float32"
    assert bundle["threshold"] == threshold
    assert len(bundle["weights"]["kernel"]) == 2048
    assert isinstance(bundle["weights"]["bias"], float)
    assert bundle["metadata"]["round"] == 0
    assert bundle["metadata"]["created_by"] == "training"
    assert "model_version" not in bundle
    assert report["bundle_export"]["sha256"] == sha256_file(output_dir / BUNDLE_FILENAME)
    assert report["bundle_export"]["field_order"] == list(bundle.keys())
    assert report["bundle_export"]["weights_field_order"] == ["kernel", "bias"]
    assert report["bundle_export"]["separate_model_version_field"] is False

    verification = report["reload_verification"]
    assert verification["passed"] is True
    assert verification["tolerance"] == 1e-5
    assert verification["reload_inference_rows"] == 10
    assert verification["max_abs_probability_diff_original_vs_reloaded"] <= 1e-5
    assert verification["max_abs_probability_diff_reloaded_vs_bundle_reference"] <= 1e-5
    assert verification["classification_label_mismatches_original_vs_reloaded"] == 0
    assert verification["reloaded_threshold"] == threshold
    assert verification["max_abs_probability_diff_disk_bundle_vs_original"] <= 1e-5
    assert verification["disk_bundle_classification_matches_original"] is True

    # Predictions CSV is row-aligned with test and has no message text column.
    with (output_dir / TEST_PREDICTIONS_FILENAME).open(encoding="utf-8", newline="") as handle:
        prediction_reader = csv.DictReader(handle)
        assert prediction_reader.fieldnames == [
            "record_id",
            "true_label",
            "probability",
            "predicted_label",
            "category",
            "source",
        ]
        prediction_rows = list(prediction_reader)
    test_frame = read_processed_csv(dataset_dir / "test.csv")
    assert [row["record_id"] for row in prediction_rows] == test_frame["record_id"].tolist()
    assert [int(row["true_label"]) for row in prediction_rows] == test_frame["label"].astype(int).tolist()
    correct = 0
    for row in prediction_rows:
        probability = float(row["probability"])
        assert 0.0 <= probability <= 1.0
        predicted = 1 if probability >= threshold else 0
        assert int(row["predicted_label"]) == predicted
        correct += int(predicted == int(row["true_label"]))
    assert report["test"]["overall"]["accuracy"] == pytest.approx(correct / 10, abs=1e-6)

    # Synthetic sanity predictions are clearly labelled and deterministic.
    sanity = _strict_json(output_dir / SANITY_FILENAME)
    assert "synthetic" in sanity["note"].lower()
    assert "not evidence of real-world accuracy" in sanity["note"].lower()
    assert sanity["examples"] == report["sanity_predictions"]["examples"]
    assert len(sanity["examples"]) >= 10
    for item in sanity["examples"]:
        assert set(item) == {"name", "category", "probability", "threshold", "label"}
        assert item["threshold"] == threshold
        assert item["label"] == (1 if item["probability"] >= threshold else 0)
        assert "text" not in item

    markdown = (output_dir / REPORT_MD_FILENAME).read_text(encoding="utf-8")
    assert "Synthetic sanity predictions" in markdown
    assert "not evidence of real-world accuracy" in markdown
    assert "Only categories present" in markdown or "categories come from" in markdown

    # No dataset message text is written to any output artifact.
    for path in output_dir.iterdir():
        if path.is_file():
            content = path.read_text(encoding="utf-8")
            assert PRIVATE_MARKER not in content, path.name
            assert "unique scam token" not in content, path.name
            assert "unique legit token" not in content, path.name
