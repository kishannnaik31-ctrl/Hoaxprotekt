"""Tests for the reusable Round 0 vs Round 1 evaluation pipeline."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_engine.approval import APPROVAL_SCHEMA, sha256_file
from ai_engine.bundle import build_bundle, load_bundle, save_bundle
from ai_engine.errors import BundleValidationError, DataValidationError
from ai_engine.evaluation import (
    REPORT_JSON_FILENAME,
    REPORT_MD_FILENAME,
    REPORT_SCHEMA,
    compute_metric_delta,
    compute_parameter_delta,
    compute_prediction_flips,
    evaluate_round_comparison,
)
from ai_engine.features import FEATURE_DIM
from ai_engine.metrics import binary_metrics
from ai_engine.schema import NORMALIZED_COLUMNS, SPLIT_NAMES

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_SENTINEL = "SecretRoundComparisonSentinelToken"


def _make_synthetic_dataset(tmp_path: Path) -> tuple[Path, Path]:
    ds_dir = tmp_path / "processed" / "merged"
    ds_dir.mkdir(parents=True)
    layout = {"train": (6, 6), "val": (4, 4), "test": (6, 6)}
    frames = []
    for split, (n_pos, n_neg) in layout.items():
        rows = []
        for i in range(n_pos):
            rows.append(
                {
                    "record_id": f"{split}_pos_{i:02d}",
                    "message": f"{PRIVATE_SENTINEL} urgent pay fee scam offer token{split}{i}",
                    "label": "1",
                    "category": "sms" if i % 2 == 0 else "job_posting",
                    "source": "mendeley_phishing" if i % 2 == 0 else "fake_jobs",
                    "source_id": f"{split}:pos:{i}",
                    "raw_label": "scam",
                    "source_file": "synthetic.csv",
                    "split": split,
                }
            )
        for i in range(n_neg):
            rows.append(
                {
                    "record_id": f"{split}_neg_{i:02d}",
                    "message": f"{PRIVATE_SENTINEL} official campus internship portal notice{split}{i}",
                    "label": "0",
                    "category": "sms" if i % 2 == 0 else "job_posting",
                    "source": "uci_sms" if i % 2 == 0 else "fake_jobs",
                    "source_id": f"{split}:neg:{i}",
                    "raw_label": "legit",
                    "source_file": "synthetic.csv",
                    "split": split,
                }
            )
        frame = pd.DataFrame(rows, columns=list(NORMALIZED_COLUMNS))
        frame.to_csv(ds_dir / f"{split}.csv", index=False, lineterminator="\n")
        frames.append(frame)

    pd.concat(frames, ignore_index=True).to_csv(
        ds_dir / "normalized.csv", index=False, lineterminator="\n"
    )
    (ds_dir / "quality_report.json").write_text(
        json.dumps({"dataset_name": "synthetic_eval"}) + "\n", encoding="utf-8"
    )
    approval_path = tmp_path / "approval.json"
    approval_path.write_text(
        json.dumps(
            {
                "schema": APPROVAL_SCHEMA,
                "approved": True,
                "approved_by": "Eval Test",
                "approved_at": "2026-12-31T12:00:00Z",
                "revoked": False,
                "dataset": str(ds_dir),
                "quality_report_sha256": sha256_file(ds_dir / "quality_report.json"),
                "scope": "unit test",
            }
        ),
        encoding="utf-8",
    )
    return ds_dir, approval_path


def _make_pair_bundles(tmp_path: Path) -> tuple[Path, Path]:
    k0 = np.zeros(FEATURE_DIM, dtype=np.float32)
    k0[0] = 0.5
    k0[1] = -0.25
    b0 = build_bundle(k0, -0.1, threshold=0.22, round=0, created_by="training", notes="r0")

    k1 = k0.copy()
    k1[0] = 0.8
    k1[2] = 0.4
    b1 = build_bundle(k1, 0.2, threshold=0.22, round=1, created_by="fedavg", notes="r1")

    p0 = tmp_path / "round0.json"
    p1 = tmp_path / "round1.json"
    save_bundle(b0, p0)
    save_bundle(b1, p1)
    return p0, p1


def test_parameter_and_metric_delta_calculations() -> None:
    k0 = np.zeros(FEATURE_DIM, dtype=np.float32)
    k0[0] = 3.0
    k1 = np.zeros(FEATURE_DIM, dtype=np.float32)
    k1[0] = 3.0
    k1[1] = 4.0
    b0 = build_bundle(k0, -1.0, threshold=0.22, round=0, created_by="training")
    b1 = build_bundle(k1, -0.5, threshold=0.22, round=1, created_by="fedavg")

    delta = compute_parameter_delta(b0, b1)
    assert delta["kernel_l2_norm"] == pytest.approx(4.0, abs=1e-12)
    assert delta["kernel_max_abs_change"] == pytest.approx(4.0, abs=1e-12)
    assert delta["kernel_cosine_similarity"] == pytest.approx(3.0 / 5.0, abs=1e-12)
    assert delta["bias_signed_change"] == pytest.approx(0.5, abs=1e-12)
    assert delta["bias_abs_change"] == pytest.approx(0.5, abs=1e-12)

    m0 = binary_metrics([0, 0, 0], [0.1, 0.2, 0.3], 0.25)
    m1 = binary_metrics([0, 0, 0], [0.1, 0.2, 0.2], 0.25)
    md = compute_metric_delta(m0, m1)
    assert md["roc_auc"] is None
    assert md["pr_auc"] is None
    assert md["confusion_matrix"] == {"tn": 1, "fp": -1, "fn": 0, "tp": 0}


def test_prediction_flips_breakdown() -> None:
    y = [1, 1, 0, 0]
    p0 = [0.1, 0.9, 0.1, 0.9]  # l0 = [0, 1, 0, 1] -> FN, TP, TN, FP
    p1 = [0.8, 0.2, 0.8, 0.2]  # l1 = [1, 0, 1, 0] -> TP gained, TP lost, FP added, FP resolved
    flips = compute_prediction_flips(y, p0, 0.5, p1, 0.5)
    assert flips["changed_predictions"] == 4
    assert flips["unchanged_predictions"] == 0
    assert flips["label_agreement_rate"] == 0.0
    assert flips["flipped_0_to_1"] == 2
    assert flips["flipped_1_to_0"] == 2
    assert flips["true_positives_gained_fn_to_tp"] == 1
    assert flips["true_positives_lost_tp_to_fn"] == 1
    assert flips["false_positives_added_tn_to_fp"] == 1
    assert flips["false_positives_resolved_fp_to_tn"] == 1
    assert flips["net_tp_change"] == 0
    assert flips["net_fp_change"] == 0


def test_evaluate_round_comparison_end_to_end(tmp_path: Path) -> None:
    ds_dir, approval_path = _make_synthetic_dataset(tmp_path)
    p0, p1 = _make_pair_bundles(tmp_path)
    out_dir = tmp_path / "comparison_out"

    result = evaluate_round_comparison(
        round0_bundle=p0,
        round1_bundle=p1,
        dataset_dir=ds_dir,
        splits=("val", "test"),
        output_dir=out_dir,
        approval_path=approval_path,
    )
    report = result.report
    assert report["schema"] == REPORT_SCHEMA
    assert report["evaluated_splits"] == ["val", "test"]
    assert report["bundles"]["round_delta"] == 1
    assert report["bundles"]["round0"]["sha256"] == sha256_file(p0)
    assert report["bundles"]["round1"]["sha256"] == sha256_file(p1)
    assert report["dataset_approval"]["approved"] is True

    # Outputs exist and never contain raw message text.
    assert (out_dir / REPORT_JSON_FILENAME).is_file()
    assert (out_dir / REPORT_MD_FILENAME).is_file()
    for split in ("val", "test"):
        csv_path = out_dir / f"{split}_comparison_predictions.csv"
        assert csv_path.is_file()
        with csv_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == report["splits"][split]["rows"]
    for file_path in result.files.values():
        assert PRIVATE_SENTINEL not in file_path.read_text(encoding="utf-8")

    # Per-category and per-source slices match expected groups.
    test_split = report["splits"]["test"]
    assert set(test_split["round0"]["by_category"]) == {"job_posting", "sms"}
    assert set(test_split["round0"]["by_source"]) == {"fake_jobs", "mendeley_phishing", "uci_sms"}
    assert test_split["thresholds_match"] is True


def test_different_thresholds_include_round0_threshold_baseline(tmp_path: Path) -> None:
    ds_dir, approval_path = _make_synthetic_dataset(tmp_path)
    p0, p1 = _make_pair_bundles(tmp_path)
    b1 = load_bundle(p1)
    b1["threshold"] = 0.5
    save_bundle(b1, p1)

    result = evaluate_round_comparison(
        round0_bundle=p0,
        round1_bundle=p1,
        dataset_dir=ds_dir,
        splits=("test",),
        output_dir=None,
        approval_path=approval_path,
    )
    sp = result.report["splits"]["test"]
    assert sp["thresholds_match"] is False
    assert "round1_at_round0_threshold" in sp
    assert sp["round1_at_round0_threshold"]["threshold"] == 0.22
    assert result.files == {}


def test_validation_errors_on_bad_inputs(tmp_path: Path) -> None:
    ds_dir, approval_path = _make_synthetic_dataset(tmp_path)
    p0, p1 = _make_pair_bundles(tmp_path)

    with pytest.raises(DataValidationError, match="At least one split"):
        evaluate_round_comparison(
            round0_bundle=p0, round1_bundle=p1, dataset_dir=ds_dir, splits=(), output_dir=None
        )
    with pytest.raises(DataValidationError, match="Unsupported split"):
        evaluate_round_comparison(
            round0_bundle=p0, round1_bundle=p1, dataset_dir=ds_dir, splits=("invalid",), output_dir=None
        )
    with pytest.raises(DataValidationError, match="Duplicate split"):
        evaluate_round_comparison(
            round0_bundle=p0, round1_bundle=p1, dataset_dir=ds_dir, splits=("test", "test"), output_dir=None
        )
    with pytest.raises(BundleValidationError, match="path or mapping"):
        evaluate_round_comparison(
            round0_bundle=123, round1_bundle=p1, dataset_dir=ds_dir, output_dir=None  # type: ignore[arg-type]
        )


def test_compare_rounds_cli(tmp_path: Path) -> None:
    ds_dir, approval_path = _make_synthetic_dataset(tmp_path)
    p0, p1 = _make_pair_bundles(tmp_path)
    out_dir = tmp_path / "cli_out"

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "compare_rounds.py"),
            "--round0-bundle",
            str(p0),
            "--round1-bundle",
            str(p1),
            "--dataset-dir",
            str(ds_dir),
            "--approval-file",
            str(approval_path),
            "--output-dir",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Round comparison PASSED" in completed.stdout
    assert PRIVATE_SENTINEL not in completed.stdout
    assert (out_dir / REPORT_JSON_FILENAME).is_file()
    assert (out_dir / REPORT_MD_FILENAME).is_file()

    bad = tmp_path / "bad_bundle.json"
    bad.write_text('{"bad": true}\n', encoding="utf-8")
    failed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "compare_rounds.py"),
            "--round0-bundle",
            str(p0),
            "--round1-bundle",
            str(bad),
            "--dataset-dir",
            str(ds_dir),
            "--no-write",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert failed.returncode == 2
    assert "error:" in failed.stderr


def test_real_round0_self_comparison_smoke_when_present() -> None:
    bundle_path = ROOT / "artifacts" / "phase2" / "model_bundle.json"
    report_path = ROOT / "artifacts" / "phase2" / "training_report.json"
    dataset_dir = ROOT / "dataset" / "processed" / "merged"
    if not (bundle_path.is_file() and report_path.is_file() and (dataset_dir / "test.csv").is_file()):
        pytest.skip("Real Round 0 bundle or merged dataset not present locally")

    sha_before = sha256_file(bundle_path)
    res = evaluate_round_comparison(
        round0_bundle=bundle_path,
        round1_bundle=bundle_path,
        dataset_dir=dataset_dir,
        splits=("test",),
        output_dir=None,
    )
    assert sha256_file(bundle_path) == sha_before
    pd_info = res.report["parameter_delta"]
    assert pd_info["kernel_l2_norm"] == 0.0
    assert pd_info["kernel_max_abs_change"] == 0.0
    assert pd_info["bias_abs_change"] == 0.0
    test_sp = res.report["splits"]["test"]
    assert test_sp["prediction_flips"]["changed_predictions"] == 0
    assert test_sp["prediction_flips"]["label_agreement_rate"] == 1.0

    # Overall test metrics match the recorded Phase 2 training report.
    training_report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_overall = training_report["test"]["overall"]
    assert test_sp["round0"]["overall"] == expected_overall
    assert test_sp["round1"]["overall"] == expected_overall
