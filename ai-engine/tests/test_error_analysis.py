"""Tests for the Phase 4 Round 0 baseline error-analysis pipeline."""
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
from ai_engine.bundle import build_bundle, save_bundle
from ai_engine.error_analysis import (
    RECORDS_CSV_FILENAME,
    REPORT_JSON_FILENAME,
    REPORT_MD_FILENAME,
    REPORT_SCHEMA,
    run_baseline_error_analysis,
    summarize_distribution,
)
from ai_engine.errors import BundleValidationError, DataValidationError
from ai_engine.features import FEATURE_DIM, extract_features
from ai_engine.schema import NORMALIZED_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_SENTINEL = "SecretErrorAnalysisMessageTextSentinel"
EXPECTED_ROUND0_SHA256 = (
    "77515a3b75d59ba80d96d12e4df3cf21157581702f4ed13b9e514cd8805c9c8e"
)


def _make_synthetic_dataset(tmp_path: Path) -> tuple[Path, Path]:
    ds_dir = tmp_path / "processed" / "merged"
    ds_dir.mkdir(parents=True)

    # Test rows crafted with distinct keywords to exercise TP, FP, FN, TN.
    test_specs = [
        ("test_tp_1", f"{PRIVATE_SENTINEL} scamwin urgent fee", "1", "sms", "mendeley_phishing"),
        ("test_tp_2", f"{PRIVATE_SENTINEL} scamwin job fraud", "1", "job_posting", "fake_jobs"),
        ("test_fn_1", f"{PRIVATE_SENTINEL} safeonly missed scam", "1", "job_posting", "fake_jobs"),
        ("test_fp_1", f"{PRIVATE_SENTINEL} scamwin false alarm sms", "0", "sms", "uci_sms"),
        ("test_fp_2", f"{PRIVATE_SENTINEL} scamwin false alarm job", "0", "job_posting", "fake_jobs"),
        ("test_tn_1", f"{PRIVATE_SENTINEL} safeonly genuine offer", "0", "sms", "india_sms"),
        ("test_tn_2", f"{PRIVATE_SENTINEL} safeonly normal post", "0", "job_posting", "fake_jobs"),
        ("test_tn_zero", "!!! ???", "0", "sms", "uci_sms"),
    ]
    train_rows = [
        {
            "record_id": "tr_0",
            "message": f"{PRIVATE_SENTINEL} train safe",
            "label": "0",
            "category": "sms",
            "source": "uci_sms",
            "source_id": "tr0",
            "raw_label": "ham",
            "source_file": "syn.csv",
            "split": "train",
        },
        {
            "record_id": "tr_1",
            "message": f"{PRIVATE_SENTINEL} train scam",
            "label": "1",
            "category": "job_posting",
            "source": "fake_jobs",
            "source_id": "tr1",
            "raw_label": "1",
            "source_file": "syn.csv",
            "split": "train",
        },
    ]
    val_rows = [
        {**train_rows[0], "record_id": "va_0", "message": f"{PRIVATE_SENTINEL} val safe", "split": "val"},
        {**train_rows[1], "record_id": "va_1", "message": f"{PRIVATE_SENTINEL} val scam", "split": "val"},
    ]
    test_rows = [
        {
            "record_id": rid,
            "message": msg,
            "label": lbl,
            "category": cat,
            "source": src,
            "source_id": rid,
            "raw_label": lbl,
            "source_file": "syn.csv",
            "split": "test",
        }
        for rid, msg, lbl, cat, src in test_specs
    ]

    for split_name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        pd.DataFrame(rows, columns=list(NORMALIZED_COLUMNS)).to_csv(
            ds_dir / f"{split_name}.csv", index=False, lineterminator="\n"
        )
    pd.DataFrame(train_rows + val_rows + test_rows, columns=list(NORMALIZED_COLUMNS)).to_csv(
        ds_dir / "normalized.csv", index=False, lineterminator="\n"
    )
    (ds_dir / "quality_report.json").write_text('{"dataset_name": "syn"}\n', encoding="utf-8")

    approval_path = tmp_path / "approval.json"
    approval_path.write_text(
        json.dumps(
            {
                "schema": APPROVAL_SCHEMA,
                "approved": True,
                "approved_by": "Tester",
                "approved_at": "2026-12-31T12:00:00Z",
                "revoked": False,
                "dataset": str(ds_dir),
                "quality_report_sha256": sha256_file(ds_dir / "quality_report.json"),
                "scope": "test",
            }
        ),
        encoding="utf-8",
    )
    return ds_dir, approval_path


def _make_directional_bundle(tmp_path: Path) -> Path:
    # Push "scamwin" positive and "safeonly" negative so TP/FP/FN/TN all appear at threshold 0.22.
    f_scam = extract_features("scamwin")
    f_safe = extract_features("safeonly")
    kernel = (3.5 * f_scam - 3.5 * f_safe).astype(np.float32)
    bundle = build_bundle(kernel, bias=-2.0, threshold=0.22, round=0, created_by="training", notes="syn")
    path = tmp_path / "bundle.json"
    save_bundle(bundle, path)
    return path


def test_summarize_distribution_handles_empty_and_populated() -> None:
    empty = summarize_distribution([])
    assert empty["count"] == 0 and empty["mean"] is None and empty["median"] is None
    pop = summarize_distribution([0.1, 0.2, 0.3, 0.4, 0.5])
    assert pop["count"] == 5
    assert pop["min"] == pytest.approx(0.1)
    assert pop["median"] == pytest.approx(0.3)
    assert pop["mean"] == pytest.approx(0.3)
    assert pop["max"] == pytest.approx(0.5)


def test_baseline_error_analysis_end_to_end_outcomes_and_privacy(tmp_path: Path) -> None:
    ds_dir, approval_path = _make_synthetic_dataset(tmp_path)
    bundle_path = _make_directional_bundle(tmp_path)
    out_dir = tmp_path / "err_out"
    sha_before = sha256_file(bundle_path)

    res = run_baseline_error_analysis(
        bundle_path=bundle_path,
        dataset_dir=ds_dir,
        split="test",
        output_dir=out_dir,
        approval_path=approval_path,
    )
    assert sha256_file(bundle_path) == sha_before
    rep = res.report
    assert rep["schema"] == REPORT_SCHEMA
    assert rep["bundle"]["threshold"] == 0.22
    assert rep["bundle"]["sha256_unchanged"] is True
    assert rep["split"] == "test"

    summary = rep["summary"]
    assert summary["total_rows"] == 8
    oc = summary["outcomes"]
    assert oc["tp"]["count"] == 2
    assert oc["fp"]["count"] == 2
    assert oc["fn"]["count"] == 1
    assert oc["tn"]["count"] == 3
    assert summary["total_errors"] == 3
    assert summary["total_correct"] == 5
    assert oc["fp"]["pct_of_all_errors"] == pytest.approx(200.0 / 3.0, abs=1e-3)
    assert oc["fn"]["pct_of_all_errors"] == pytest.approx(100.0 / 3.0, abs=1e-3)

    # Category and source breakdowns sum to total errors/rows.
    assert set(rep["by_category"]) == {"job_posting", "sms"}
    assert set(rep["by_source"]) == {"fake_jobs", "india_sms", "mendeley_phishing", "uci_sms"}
    assert sum(v["errors"] for v in rep["by_category"].values()) == summary["total_errors"]
    assert sum(v["errors"] for v in rep["by_source"].values()) == summary["total_errors"]

    # Decile bins & operational bands partition all 8 rows and all 3 errors.
    deciles = rep["confidence_bands"]["decile_bins"]
    bands = rep["confidence_bands"]["operational_bands"]
    assert len(deciles) == 10
    assert sum(b["total_rows"] for b in deciles) == 8
    assert sum(b["errors"] for b in deciles) == 3
    assert sum(b["total_rows"] for b in bands) == 8
    assert sum(b["errors"] for b in bands) == 3
    assert bands[0]["lower"] == 0.0
    assert any(b["lower"] == 0.22 for b in bands)

    # Zero-token TN row is counted in structural stats.
    assert rep["structural_stats_by_outcome"]["tn"]["zero_token_rows"] == 1

    # Output files exist and contain zero raw message text.
    assert (out_dir / REPORT_JSON_FILENAME).is_file()
    assert (out_dir / REPORT_MD_FILENAME).is_file()
    csv_path = out_dir / RECORDS_CSV_FILENAME
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    assert {r["outcome"] for r in rows} == {"tp", "fp", "fn", "tn"}
    for path in res.files.values():
        assert PRIVATE_SENTINEL not in path.read_text(encoding="utf-8")


def test_error_analysis_validation_and_cli(tmp_path: Path) -> None:
    ds_dir, approval_path = _make_synthetic_dataset(tmp_path)
    bundle_path = _make_directional_bundle(tmp_path)

    with pytest.raises(DataValidationError, match="Unsupported split"):
        run_baseline_error_analysis(
            bundle_path=bundle_path, dataset_dir=ds_dir, split="invalid", output_dir=None
        )
    with pytest.raises(BundleValidationError, match="path or mapping"):
        run_baseline_error_analysis(
            bundle_path=123, dataset_dir=ds_dir, split="test", output_dir=None  # type: ignore[arg-type]
        )

    out_dir = tmp_path / "cli_err"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "analyze_errors.py"),
            "--bundle",
            str(bundle_path),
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
    assert "Baseline error analysis PASSED" in completed.stdout
    assert PRIVATE_SENTINEL not in completed.stdout
    assert (out_dir / REPORT_JSON_FILENAME).is_file()
    assert (out_dir / REPORT_MD_FILENAME).is_file()


def test_real_round0_error_analysis_matches_training_report_when_present() -> None:
    bundle_path = ROOT / "artifacts" / "phase2" / "model_bundle.json"
    report_path = ROOT / "artifacts" / "phase2" / "training_report.json"
    dataset_dir = ROOT / "dataset" / "processed" / "merged"
    if not (bundle_path.is_file() and report_path.is_file() and (dataset_dir / "test.csv").is_file()):
        pytest.skip("Real Round 0 bundle or merged dataset not present locally")

    res = run_baseline_error_analysis(
        bundle_path=bundle_path,
        dataset_dir=dataset_dir,
        split="test",
        output_dir=None,
    )
    assert sha256_file(bundle_path) == EXPECTED_ROUND0_SHA256
    rep = res.report
    assert rep["bundle"]["threshold"] == 0.22
    training_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["overall_metrics"] == training_report["test"]["overall"]
    assert rep["summary"]["outcomes"]["tp"]["count"] == 170
    assert rep["summary"]["outcomes"]["fp"]["count"] == 254
    assert rep["summary"]["outcomes"]["fn"]["count"] == 22
    assert rep["summary"]["outcomes"]["tn"]["count"] == 2976
