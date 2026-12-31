"""Unit and integration tests for Phase 3B local-training experiments."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_engine.approval import APPROVAL_SCHEMA, sha256_file
from ai_engine.bundle import build_bundle, load_bundle, save_bundle
from ai_engine.errors import TrainingError
from ai_engine.features import FEATURE_DIM
from ai_engine.local_experiments import (
    EXPERIMENT_SPECS,
    LOCAL_EPOCHS,
    LOCAL_LEARNING_RATE,
    LOCAL_OPTIMIZER,
    ORIGINAL_CLASS_WEIGHTS,
    _build_sgd_model_from_bundle,
    compute_batch_sizes,
    compute_weight_movement,
    run_local_training_experiments,
    stratified_subset_indices,
)
from ai_engine.schema import NORMALIZED_COLUMNS

PRIVATE_SENTINEL = "SecretDoNotLeakInExperimentOutputsToken"


def _make_synthetic_bundle(tmp_path: Path) -> tuple[Path, str, np.ndarray, float]:
    rng = np.random.default_rng(7)
    kernel = rng.normal(0.0, 0.25, size=(FEATURE_DIM,)).astype(np.float32)
    bias = -0.35
    bundle = build_bundle(kernel, bias, threshold=0.22, round=0, created_by="training", notes="test")
    path = tmp_path / "model_bundle.json"
    save_bundle(bundle, path)
    loaded = load_bundle(path)
    return (
        path,
        sha256_file(path),
        np.asarray(loaded["weights"]["kernel"], dtype=np.float32),
        float(np.float32(loaded["weights"]["bias"])),
    )


def _make_synthetic_dataset(tmp_path: Path, n_safe: int = 230, n_scam: int = 30) -> tuple[Path, Path]:
    ds_dir = tmp_path / "processed" / "merged"
    ds_dir.mkdir(parents=True)
    rows = []
    idx = 0
    for i in range(n_safe):
        rows.append(
            {
                "record_id": f"train_safe_{i:04d}",
                "message": f"{PRIVATE_SENTINEL} official safe notice token s{i}",
                "label": "0",
                "category": "sms" if i % 2 == 0 else "job_posting",
                "source": "uci_sms" if i % 2 == 0 else "fake_jobs",
                "source_id": f"s{i}",
                "raw_label": "ham",
                "source_file": "synthetic.csv",
                "split": "train",
            }
        )
        idx += 1
    for i in range(n_scam):
        rows.append(
            {
                "record_id": f"train_scam_{i:04d}",
                "message": f"{PRIVATE_SENTINEL} urgent pay fee scam token p{i}",
                "label": "1",
                "category": "sms" if i % 2 == 0 else "job_posting",
                "source": "mendeley_phishing" if i % 2 == 0 else "fake_jobs",
                "source_id": f"p{i}",
                "raw_label": "scam",
                "source_file": "synthetic.csv",
                "split": "train",
            }
        )
        idx += 1
    train_df = pd.DataFrame(rows, columns=list(NORMALIZED_COLUMNS))
    train_df.to_csv(ds_dir / "train.csv", index=False, lineterminator="\n")

    # Minimal valid val/test splits (never used by local experiments).
    val_rows = [
        {**rows[0], "record_id": "val_0", "message": "val safe unique msg zero", "split": "val"},
        {**rows[-1], "record_id": "val_1", "message": "val scam unique msg one", "split": "val"},
    ]
    test_rows = [
        {**rows[0], "record_id": "test_0", "message": "test safe unique msg zero", "split": "test"},
        {**rows[-1], "record_id": "test_1", "message": "test scam unique msg one", "split": "test"},
    ]
    val_df = pd.DataFrame(val_rows, columns=list(NORMALIZED_COLUMNS))
    test_df = pd.DataFrame(test_rows, columns=list(NORMALIZED_COLUMNS))
    val_df.to_csv(ds_dir / "val.csv", index=False, lineterminator="\n")
    test_df.to_csv(ds_dir / "test.csv", index=False, lineterminator="\n")
    pd.concat([train_df, val_df, test_df], ignore_index=True).to_csv(
        ds_dir / "normalized.csv", index=False, lineterminator="\n"
    )
    (ds_dir / "quality_report.json").write_text('{"dataset_name": "synthetic"}\n', encoding="utf-8")

    approval_path = tmp_path / "approval.json"
    approval_path.write_text(
        json.dumps(
            {
                "schema": APPROVAL_SCHEMA,
                "approved": True,
                "approved_by": "Unit Test",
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


def test_original_class_weights_and_constants() -> None:
    assert ORIGINAL_CLASS_WEIGHTS == {0: 0.5295873689797002, 1: 8.949551569506726}
    assert LOCAL_OPTIMIZER == "SGD"
    assert LOCAL_LEARNING_RATE == 0.01
    assert LOCAL_EPOCHS == 1
    assert len(EXPERIMENT_SPECS) == 6
    assert [(s.experiment_id, s.num_examples, s.batch_size) for s in EXPERIMENT_SPECS] == [
        ("E1", 10, 16),
        ("E2", 10, 32),
        ("E3", 50, 16),
        ("E4", 50, 32),
        ("E5", 200, 16),
        ("E6", 200, 32),
    ]


def test_batch_sizes_keep_incomplete_batches() -> None:
    assert compute_batch_sizes(10, 16) == [10]
    assert compute_batch_sizes(10, 32) == [10]
    assert compute_batch_sizes(50, 16) == [16, 16, 16, 2]
    assert compute_batch_sizes(50, 32) == [32, 18]
    assert compute_batch_sizes(200, 16) == [16] * 12 + [8]
    assert compute_batch_sizes(200, 32) == [32] * 6 + [8]
    for n, bs in [(10, 16), (10, 32), (50, 16), (50, 32), (200, 16), (200, 32)]:
        assert sum(compute_batch_sizes(n, bs)) == n


def test_stratified_reproducible_sampling() -> None:
    labels = np.array([0] * 15074 + [1] * 892, dtype=np.int64)
    for size, expected_scam in [(10, 1), (50, 3), (200, 11)]:
        idx_a = stratified_subset_indices(labels, size, seed=42)
        idx_b = stratified_subset_indices(labels, size, seed=42)
        assert np.array_equal(idx_a, idx_b)
        assert len(idx_a) == size
        assert len(set(idx_a.tolist())) == size
        assert int((labels[idx_a] == 1).sum()) == expected_scam
        assert int((labels[idx_a] == 0).sum()) == size - expected_scam

    with pytest.raises(ValueError, match="Cannot select"):
        stratified_subset_indices(labels, len(labels) + 1, seed=42)
    with pytest.raises(ValueError, match="both classes"):
        stratified_subset_indices(labels, 1, seed=42)


def test_weight_movement_calculations_float64() -> None:
    k0 = np.zeros(FEATURE_DIM, dtype=np.float32)
    k1 = np.zeros(FEATURE_DIM, dtype=np.float32)
    k1[0] = 3.0
    k1[1] = -4.0
    km, bm = compute_weight_movement(k0, -1.5, k1, -1.0)
    assert km["l2_norm"] == pytest.approx(5.0, abs=1e-12)
    assert km["max_abs_change"] == pytest.approx(4.0, abs=1e-12)
    assert km["final_min"] == pytest.approx(-4.0, abs=1e-12)
    assert km["final_max"] == pytest.approx(3.0, abs=1e-12)
    assert km["final_max_abs"] == pytest.approx(4.0, abs=1e-12)
    assert km["exceeds_abs_100"] is False
    assert bm["initial_bias"] == pytest.approx(-1.5, abs=1e-12)
    assert bm["final_bias"] == pytest.approx(-1.0, abs=1e-12)
    assert bm["abs_change"] == pytest.approx(0.5, abs=1e-12)
    assert bm["exceeds_abs_100"] is False

    k_big = k1.copy()
    k_big[2] = -101.0
    km_big, _ = compute_weight_movement(k0, 0.0, k_big, 0.0)
    assert km_big["exceeds_abs_100"] is True


def test_sgd_model_configuration(tmp_path: Path) -> None:
    pytest.importorskip("tensorflow", reason="TensorFlow not installed")
    bundle_path, _, _, _ = _make_synthetic_bundle(tmp_path)
    model = _build_sgd_model_from_bundle(load_bundle(bundle_path), learning_rate=0.01)
    assert model.optimizer.__class__.__name__ == "SGD"
    lr_val = float(model.optimizer.learning_rate.numpy())
    assert lr_val == pytest.approx(0.01, abs=1e-7)
    assert model.count_params() == FEATURE_DIM + 1


def test_run_six_experiments_end_to_end_and_integrity(tmp_path: Path) -> None:
    pytest.importorskip("tensorflow", reason="TensorFlow not installed")
    bundle_path, expected_sha, orig_k, orig_b = _make_synthetic_bundle(tmp_path)
    ds_dir, approval_path = _make_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "phase3b_out"

    summary = run_local_training_experiments(
        dataset_dir=ds_dir,
        bundle_path=bundle_path,
        output_dir=out_dir,
        approval_path=approval_path,
        seed=42,
        expected_bundle_sha256=expected_sha,
    )

    # All 8 expected output files exist and leak no raw messages.
    expected_files = [spec.filename for spec in EXPERIMENT_SPECS] + ["summary.json", "report.md"]
    for name in expected_files:
        fpath = out_dir / name
        assert fpath.is_file(), name
        assert PRIVATE_SENTINEL not in fpath.read_text(encoding="utf-8")

    # Original bundle integrity preserved byte-for-byte.
    assert sha256_file(bundle_path) == expected_sha
    assert summary["round0_integrity"]["unchanged"] is True
    assert summary["round0_integrity"]["all_experiments_matched_round0_start"] is True

    # Six distinct experiments with exact config, class weights, partial batches, and independent starts.
    exps = summary["experiments"]
    assert len(exps) == 6
    assert len({e["experiment_id"] for e in exps}) == 6
    for exp in exps:
        cfg = exp["training_config"]
        assert cfg["optimizer"] == "SGD"
        assert cfg["learning_rate"] == 0.01
        assert cfg["epochs"] == 1
        assert cfg["drop_remainder"] is False
        assert cfg["class_weights"] == {"0": 0.5295873689797002, "1": 8.949551569506726}
        assert exp["metrics"]["epochs_completed"] == 1
        assert exp["metrics"]["actual_examples_processed"] == exp["num_examples"]
        assert exp["initial_weight_verification"]["matches_round0_exact"] is True
        assert exp["bias_movement"]["initial_bias"] == pytest.approx(orig_b, abs=1e-7)
        assert exp["kernel_movement"]["initial_min"] == pytest.approx(float(orig_k.min()), abs=1e-7)
        assert exp["kernel_movement"]["initial_max"] == pytest.approx(float(orig_k.max()), abs=1e-7)
        assert exp["kernel_movement"]["l2_norm"] >= 0.0
        assert exp["bias_movement"]["abs_change"] >= 0.0

    # Batch-size 16 and 32 at same size share identical class counts & initial loss.
    by_pair = {(e["num_examples"], e["training_config"]["batch_size"]): e for e in exps}
    for size in (10, 50, 200):
        e16, e32 = by_pair[(size, 16)], by_pair[(size, 32)]
        assert e16["dataset"] == e32["dataset"]
        assert e16["metrics"]["initial_loss"] == pytest.approx(e32["metrics"]["initial_loss"], abs=1e-12)


def test_bundle_hash_mismatch_raises(tmp_path: Path) -> None:
    bundle_path, _, _, _ = _make_synthetic_bundle(tmp_path)
    ds_dir, approval_path = _make_synthetic_dataset(tmp_path)
    with pytest.raises(TrainingError, match="SHA-256 mismatch"):
        run_local_training_experiments(
            dataset_dir=ds_dir,
            bundle_path=bundle_path,
            output_dir=tmp_path / "should_not_exist",
            approval_path=approval_path,
            expected_bundle_sha256="0" * 64,
        )
    assert not (tmp_path / "should_not_exist").exists()
