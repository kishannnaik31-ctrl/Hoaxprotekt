from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_engine.approval import APPROVAL_SCHEMA, sha256_file
from ai_engine.bundle import build_bundle, save_bundle
from ai_engine.features import FEATURE_DIM, FEATURE_SPEC_VERSION
from ai_engine.local_client import (
    DEFAULT_MAX_CLIENT_EXAMPLES,
    DEFAULT_MIN_CLIENT_EXAMPLES,
    ClientDataset,
    LocalClientTrainingError,
    _build_client_dataset,
    generate_client_update,
    generate_single_csv_client_update,
    generate_three_csv_client_updates,
    generate_three_simulated_client_updates,
    load_client_csv,
    select_stratified_client_subset,
)
from ai_engine.schema import NORMALIZED_COLUMNS
from ai_engine.update_validation import ClientUpdateValidationError, validate_update_payload

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_SENTINEL = "SecretLocalClientMessageSentinel"


def _make_round0_bundle(tmp_path: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(11)
    kernel = rng.normal(0.0, 0.2, size=(FEATURE_DIM,)).astype(np.float32)
    bundle = build_bundle(
        kernel,
        -2.5,
        threshold=0.22,
        round=0,
        created_by="training",
        notes="test round 0",
    )
    bundle_path = tmp_path / "round0_bundle.json"
    save_bundle(bundle, bundle_path)
    return bundle_path, sha256_file(bundle_path)


def _make_approved_dataset(tmp_path: Path, n_safe: int, n_scam: int) -> tuple[Path, Path]:
    ds_dir = tmp_path / "processed" / "merged"
    ds_dir.mkdir(parents=True)
    train_rows = [
        {
            "record_id": f"tr_safe_{i:04d}",
            "message": f"{PRIVATE_SENTINEL} legitimate campus internship notice token s{i}",
            "label": "0",
            "category": "sms" if i % 2 == 0 else "job_posting",
            "source": "uci_sms" if i % 2 == 0 else "fake_jobs",
            "source_id": f"s{i}",
            "raw_label": "ham",
            "source_file": "syn.csv",
            "split": "train",
        }
        for i in range(n_safe)
    ] + [
        {
            "record_id": f"tr_scam_{i:04d}",
            "message": f"{PRIVATE_SENTINEL} urgent pay registration fee scam offer p{i}",
            "label": "1",
            "category": "sms" if i % 2 == 0 else "job_posting",
            "source": "mendeley_phishing" if i % 2 == 0 else "fake_jobs",
            "source_id": f"p{i}",
            "raw_label": "scam",
            "source_file": "syn.csv",
            "split": "train",
        }
        for i in range(n_scam)
    ]
    val_rows = [
        {**train_rows[0], "record_id": "va_0", "message": "val safe msg zero", "split": "val"},
        {**train_rows[-1], "record_id": "va_1", "message": "val scam msg one", "split": "val"},
    ]
    test_rows = [
        {**train_rows[0], "record_id": "te_0", "message": "test safe msg zero", "split": "test"},
        {**train_rows[-1], "record_id": "te_1", "message": "test scam msg one", "split": "test"},
    ]
    for name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        pd.DataFrame(rows, columns=list(NORMALIZED_COLUMNS)).to_csv(
            ds_dir / f"{name}.csv", index=False, lineterminator="\n"
        )
    pd.DataFrame(train_rows + val_rows + test_rows, columns=list(NORMALIZED_COLUMNS)).to_csv(
        ds_dir / "normalized.csv", index=False, lineterminator="\n"
    )
    (ds_dir / "quality_report.json").write_text('{"dataset": "syn"}\n', encoding="utf-8")
    approval_path = tmp_path / "approval.json"
    approval_path.write_text(
        json.dumps(
            {
                "schema": APPROVAL_SCHEMA,
                "approved": True,
                "approved_by": "Unit Test",
                "approved_at": "2027-01-01T00:00:00Z",
                "revoked": False,
                "dataset": str(ds_dir),
                "quality_report_sha256": sha256_file(ds_dir / "quality_report.json"),
                "scope": "unit test",
            }
        ),
        encoding="utf-8",
    )
    return ds_dir, approval_path


def _make_client_csv(path: Path, n_safe: int, n_scam: int, *, prefix: str) -> Path:
    rows = [
        {"message": f"{PRIVATE_SENTINEL} {prefix} safe message {i}", "label": 0}
        for i in range(n_safe)
    ] + [
        {"message": f"{PRIVATE_SENTINEL} {prefix} urgent fee scam {i}", "label": 1}
        for i in range(n_scam)
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_build_client_dataset_counts_labelled_rows_without_exposing_messages():
    data = _build_client_dataset(
        "client-1",
        ["example safe message", "example scam message"],
        [0, 1],
        provenance="unit-test",
        min_examples=2,
    )
    assert data.num_examples == 2
    assert data.labels.tolist() == [0, 1]
    assert "example safe message" not in repr(data.provenance)


def test_rejects_unlabelled_or_invalid_rows():
    with pytest.raises(LocalClientTrainingError):
        _build_client_dataset(
            "client-1", ["message"], ["unknown"], provenance="test", min_examples=1
        )


def test_loads_three_column_client_csv(tmp_path):
    path = tmp_path / "client.csv"
    pd.DataFrame({
        "message": [f"message {i}" for i in range(50)],
        "label": [i % 2 for i in range(50)],
    }).to_csv(path, index=False)
    result = load_client_csv("client-1", path, min_examples=50)
    assert result.num_examples == 50
    assert int((result.labels == 0).sum()) == 25
    assert int((result.labels == 1).sum()) == 25


def test_rejects_csv_with_validation_or_test_rows(tmp_path):
    path = tmp_path / "client.csv"
    pd.DataFrame({
        "message": [f"message {i}" for i in range(50)],
        "label": [i % 2 for i in range(50)],
        "split": ["train"] * 49 + ["test"],
    }).to_csv(path, index=False)
    with pytest.raises(LocalClientTrainingError):
        load_client_csv("client-1", path, min_examples=50)


def test_simulated_partition_is_disjoint_and_uses_every_train_row(tmp_path, monkeypatch):
    from ai_engine.local_client import partition_approved_training_data

    monkeypatch.setattr("ai_engine.local_client.require_dataset_approval", lambda *a, **k: None)
    monkeypatch.setattr("ai_engine.local_client.verify_processed_dataset", lambda *a, **k: None)
    rows = [
        {"message": f"safe message {i}", "label": 0, "split": "train"}
        for i in range(60)
    ] + [
        {"message": f"scam message {i}", "label": 1, "split": "train"}
        for i in range(60)
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "train.csv", index=False)

    clients = partition_approved_training_data(
        dataset_dir=tmp_path,
        approval_path=tmp_path / "approval.json",
        client_ids=("client-1", "client-2", "client-3"),
        seed=17,
        min_examples=20,
    )

    assert [client.num_examples for client in clients] == [40, 40, 40]
    all_messages = [message for client in clients for message in client.messages]
    assert len(all_messages) == 120
    assert len(set(all_messages)) == 120
    for client in clients:
        assert int((client.labels == 0).sum()) == 20
        assert int((client.labels == 1).sum()) == 20


def test_simulated_partition_requires_three_unique_client_ids(tmp_path):
    from ai_engine.local_client import partition_approved_training_data

    with pytest.raises(LocalClientTrainingError):
        partition_approved_training_data(
            dataset_dir=tmp_path,
            approval_path=tmp_path / "approval.json",
            client_ids=("client-1", "client-1", "client-3"),
        )


def test_select_stratified_client_subset_is_deterministic_and_stratified():
    messages = tuple(f"msg {i}" for i in range(1200))
    # 90% safe (1080), 10% scam (120)
    labels = np.array([0] * 1080 + [1] * 120, dtype=np.int64)
    dataset = ClientDataset(
        client_id="client-1",
        messages=messages,
        labels=labels,
        provenance="unit-test",
    )

    sub_a = select_stratified_client_subset(dataset, max_examples=1000, seed=42)
    sub_b = select_stratified_client_subset(dataset, max_examples=1000, seed=42)
    sub_c = select_stratified_client_subset(dataset, max_examples=1000, seed=99)

    assert sub_a.num_examples == 1000
    assert sub_a.messages == sub_b.messages
    assert np.array_equal(sub_a.labels, sub_b.labels)
    assert sub_a.messages != sub_c.messages
    assert int((sub_a.labels == 1).sum()) == 100
    assert int((sub_a.labels == 0).sum()) == 900

    # Datasets at or below max_examples are returned unchanged.
    small = select_stratified_client_subset(sub_a, max_examples=1000, seed=42)
    assert small.num_examples == 1000
    assert small.messages == sub_a.messages


@pytest.mark.parametrize(
    ("min_examples", "max_examples"),
    [
        (49, 1000),
        (0, 1000),
        (50, 1001),
        (50, 49),
        (200, 100),
        (True, 1000),
        (50, False),
    ],
)
def test_rejects_invalid_min_max_example_limits(tmp_path, min_examples, max_examples):
    bundle_path, bundle_sha = _make_round0_bundle(tmp_path)
    dataset = ClientDataset(
        client_id="client-1",
        messages=tuple(f"safe msg {i}" for i in range(55)) + tuple(f"scam msg {i}" for i in range(5)),
        labels=np.array([0] * 55 + [1] * 5, dtype=np.int64),
        provenance="unit-test",
    )
    with pytest.raises(LocalClientTrainingError):
        generate_client_update(
            dataset,
            bundle_path=bundle_path,
            model_id="hoaxprotekt-r0",
            target_round=1,
            output_dir=tmp_path / "out",
            min_examples=min_examples,
            max_examples=max_examples,
            expected_round0_sha256=bundle_sha,
        )


def test_minimum_examples_enforced_below_and_at_50(tmp_path):
    pytest.importorskip("tensorflow", reason="TensorFlow not installed")
    bundle_path, bundle_sha = _make_round0_bundle(tmp_path)
    too_small = ClientDataset(
        client_id="client-1",
        messages=tuple(f"msg {i}" for i in range(49)),
        labels=np.array([0] * 45 + [1] * 4, dtype=np.int64),
        provenance="unit-test",
    )
    with pytest.raises(LocalClientTrainingError, match="at least 50 required"):
        generate_client_update(
            too_small,
            bundle_path=bundle_path,
            model_id="hoaxprotekt-r0",
            target_round=1,
            output_dir=tmp_path / "out_small",
            expected_round0_sha256=bundle_sha,
        )

    exact_min = ClientDataset(
        client_id="client-1",
        messages=tuple(f"{PRIVATE_SENTINEL} msg {i}" for i in range(50)),
        labels=np.array([0] * 45 + [1] * 5, dtype=np.int64),
        provenance="unit-test",
    )
    res = generate_client_update(
        exact_min,
        bundle_path=bundle_path,
        model_id="hoaxprotekt-r0",
        target_round=1,
        output_dir=tmp_path / "out_50",
        expected_round0_sha256=bundle_sha,
    )
    assert res["payload"]["num_examples"] == 50
    assert res["report"]["original_num_examples"] == 50
    assert res["report"]["actual_num_examples"] == 50
    assert res["report"]["sampling_applied"] is False


def test_generate_client_update_caps_above_1000_and_preserves_contract(tmp_path):
    pytest.importorskip("tensorflow", reason="TensorFlow not installed")
    bundle_path, bundle_sha = _make_round0_bundle(tmp_path)
    # 1,200 examples: 1,080 safe, 120 scam -> stratified cap to 1,000 (900 safe, 100 scam)
    big_dataset = ClientDataset(
        client_id="client-big",
        messages=tuple(f"{PRIVATE_SENTINEL} safe offer {i}" for i in range(1080))
        + tuple(f"{PRIVATE_SENTINEL} urgent pay fee scam {i}" for i in range(120)),
        labels=np.array([0] * 1080 + [1] * 120, dtype=np.int64),
        provenance="unit-test-big",
    )
    out_dir = tmp_path / "out_big"
    res = generate_client_update(
        big_dataset,
        bundle_path=bundle_path,
        model_id="hoaxprotekt-round0-v1",
        target_round=1,
        output_dir=out_dir,
        seed=42,
        expected_round0_sha256=bundle_sha,
    )

    payload = validate_update_payload(res["payload"])
    report = res["report"]
    assert DEFAULT_MIN_CLIENT_EXAMPLES == 50
    assert DEFAULT_MAX_CLIENT_EXAMPLES == 1000
    assert payload["model_id"] == "hoaxprotekt-round0-v1"
    assert payload["round"] == 1
    assert payload["feature_spec_version"] == FEATURE_SPEC_VERSION
    assert payload["num_examples"] == 1000
    assert report["original_num_examples"] == 1200
    assert report["original_safe_count"] == 1080
    assert report["original_scam_count"] == 120
    assert report["num_examples"] == 1000
    assert report["actual_num_examples"] == 1000
    assert report["actual_examples_processed"] == 1000
    assert report["safe_count"] == 900
    assert report["scam_count"] == 100
    assert report["sampling_applied"] is True
    assert report["optimizer"] == "SGD"
    assert report["learning_rate"] == 0.01
    assert report["batch_size"] == 16
    assert report["epochs"] == 1
    assert report["network_submission_performed"] is False
    assert report["contains_raw_messages"] is False
    assert PRIVATE_SENTINEL not in res["payload_path"].read_text(encoding="utf-8")
    assert PRIVATE_SENTINEL not in res["report_path"].read_text(encoding="utf-8")
    assert sha256_file(bundle_path) == bundle_sha


def test_simulated_updates_partition_first_then_cap_deterministically(tmp_path):
    pytest.importorskip("tensorflow", reason="TensorFlow not installed")
    bundle_path, bundle_sha = _make_round0_bundle(tmp_path)
    # 3,150 safe + 150 scam = 3,300 train rows -> 1,100 per partition (> 1,000)
    ds_dir, approval_path = _make_approved_dataset(tmp_path, n_safe=3150, n_scam=150)

    out_a = tmp_path / "sim_a"
    out_b = tmp_path / "sim_b"
    out_c = tmp_path / "sim_c"
    res_a = generate_three_simulated_client_updates(
        dataset_dir=ds_dir,
        approval_path=approval_path,
        bundle_path=bundle_path,
        model_id="hoaxprotekt-r0",
        target_round=1,
        output_dir=out_a,
        seed=42,
        expected_round0_sha256=bundle_sha,
    )
    res_b = generate_three_simulated_client_updates(
        dataset_dir=ds_dir,
        approval_path=approval_path,
        bundle_path=bundle_path,
        model_id="hoaxprotekt-r0",
        target_round=1,
        output_dir=out_b,
        seed=42,
        expected_round0_sha256=bundle_sha,
    )
    res_c = generate_three_simulated_client_updates(
        dataset_dir=ds_dir,
        approval_path=approval_path,
        bundle_path=bundle_path,
        model_id="hoaxprotekt-r0",
        target_round=1,
        output_dir=out_c,
        seed=42,
        max_examples=80,
        expected_round0_sha256=bundle_sha,
    )

    assert len(res_a) == 3
    for item_a, item_b in zip(res_a, res_b):
        rep_a = item_a["report"]
        pay_a = item_a["payload"]
        assert rep_a["original_num_examples"] == 1100
        assert rep_a["original_safe_count"] == 1050
        assert rep_a["original_scam_count"] == 50
        assert pay_a["num_examples"] == 1000
        assert rep_a["num_examples"] == 1000
        assert rep_a["actual_num_examples"] == 1000
        assert rep_a["sampling_applied"] is True
        assert rep_a["safe_count"] + rep_a["scam_count"] == 1000
        assert rep_a["scam_count"] >= 1
        assert pay_a == item_b["payload"]

    for item_c in res_c:
        assert item_c["payload"]["num_examples"] == 80
        assert item_c["report"]["original_num_examples"] == 1100
        assert item_c["report"]["actual_num_examples"] == 80
        assert item_c["report"]["scam_count"] >= 1

    assert sha256_file(bundle_path) == bundle_sha


def test_csv_updates_enforce_max_examples_independently(tmp_path):
    pytest.importorskip("tensorflow", reason="TensorFlow not installed")
    bundle_path, bundle_sha = _make_round0_bundle(tmp_path)

    csv1 = _make_client_csv(tmp_path / "c1.csv", n_safe=1140, n_scam=60, prefix="c1")  # 1200 -> 1000
    csv2 = _make_client_csv(tmp_path / "c2.csv", n_safe=950, n_scam=50, prefix="c2")   # 1000 -> 1000
    csv3 = _make_client_csv(tmp_path / "c3.csv", n_safe=54, n_scam=6, prefix="c3")     # 60 -> 60

    results = generate_three_csv_client_updates(
        {"client-a": csv1, "client-b": csv2, "client-c": csv3},
        bundle_path=bundle_path,
        model_id="hoaxprotekt-r0",
        target_round=1,
        output_dir=tmp_path / "csv_out",
        seed=42,
        expected_round0_sha256=bundle_sha,
    )
    by_id = {item["report"]["client_id"]: item for item in results}

    assert by_id["client-a"]["report"]["original_num_examples"] == 1200
    assert by_id["client-a"]["report"]["actual_num_examples"] == 1000
    assert by_id["client-a"]["payload"]["num_examples"] == 1000
    assert by_id["client-a"]["report"]["sampling_applied"] is True
    assert by_id["client-a"]["report"]["scam_count"] == 50

    assert by_id["client-b"]["report"]["original_num_examples"] == 1000
    assert by_id["client-b"]["report"]["actual_num_examples"] == 1000
    assert by_id["client-b"]["payload"]["num_examples"] == 1000
    assert by_id["client-b"]["report"]["sampling_applied"] is False

    assert by_id["client-c"]["report"]["original_num_examples"] == 60
    assert by_id["client-c"]["report"]["actual_num_examples"] == 60
    assert by_id["client-c"]["payload"]["num_examples"] == 60
    assert by_id["client-c"]["report"]["sampling_applied"] is False
    assert sha256_file(bundle_path) == bundle_sha


def test_cli_simulate_and_csv_modes_enforce_max_examples(tmp_path):
    pytest.importorskip("tensorflow", reason="TensorFlow not installed")
    csv1 = _make_client_csv(tmp_path / "cli_c1.csv", n_safe=90, n_scam=10, prefix="cli1")
    csv2 = _make_client_csv(tmp_path / "cli_c2.csv", n_safe=180, n_scam=20, prefix="cli2")
    csv3 = _make_client_csv(tmp_path / "cli_c3.csv", n_safe=50, n_scam=5, prefix="cli3")

    # Invalid limits must fail cleanly with exit code 2 in both modes.
    for bad_max in ("1001", "49", "0"):
        bad_sim = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "generate_client_update.py"),
                "simulate",
                "--model-id",
                "hoaxprotekt-r0",
                "--round",
                "1",
                "--max-examples",
                bad_max,
                "--output-dir",
                str(tmp_path / f"bad_sim_{bad_max}"),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert bad_sim.returncode == 2
        assert "max_examples" in bad_sim.stderr

        bad_csv = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "generate_client_update.py"),
                "csv",
                "--model-id",
                "hoaxprotekt-r0",
                "--round",
                "1",
                "--max-examples",
                bad_max,
                "--client-csv",
                f"c1={csv1}",
                "--client-csv",
                f"c2={csv2}",
                "--client-csv",
                f"c3={csv3}",
                "--output-dir",
                str(tmp_path / f"bad_csv_{bad_max}"),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert bad_csv.returncode == 2
        assert "max_examples" in bad_csv.stderr

    # End-to-end CLI execution on real Round 0 bundle + approved merged dataset when available locally.
    bundle_path = ROOT / "artifacts" / "phase2" / "model_bundle.json"
    ds_dir = ROOT / "dataset" / "processed" / "merged"
    if not (bundle_path.is_file() and (ds_dir / "train.csv").is_file()):
        pytest.skip("Real Round 0 bundle or merged dataset not present locally")

    bundle_sha_before = sha256_file(bundle_path)

    # 1) CLI csv mode with --max-examples 75
    csv_out_dir = tmp_path / "cli_csv_out"
    ok_csv = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "generate_client_update.py"),
            "csv",
            "--model-id",
            "hoaxprotekt-r0",
            "--round",
            "1",
            "--max-examples",
            "75",
            "--client-csv",
            f"c1={csv1}",
            "--client-csv",
            f"c2={csv2}",
            "--client-csv",
            f"c3={csv3}",
            "--output-dir",
            str(csv_out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert ok_csv.returncode == 0, ok_csv.stderr
    csv_stdout = json.loads(ok_csv.stdout)
    assert csv_stdout["network_submission"] is False
    by_cid = {item["client_id"]: item for item in csv_stdout["generated_updates"]}
    assert by_cid["c1"]["original_num_examples"] == 100
    assert by_cid["c1"]["num_examples"] == 75
    assert by_cid["c2"]["original_num_examples"] == 200
    assert by_cid["c2"]["num_examples"] == 75
    assert by_cid["c3"]["original_num_examples"] == 55
    assert by_cid["c3"]["num_examples"] == 55
    assert PRIVATE_SENTINEL not in ok_csv.stdout

    # 2) CLI simulate mode with default --max-examples (1000) on approved train.csv
    sim_out_dir = tmp_path / "cli_sim_out"
    ok_sim = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "generate_client_update.py"),
            "simulate",
            "--model-id",
            "hoaxprotekt-r0",
            "--round",
            "1",
            "--output-dir",
            str(sim_out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert ok_sim.returncode == 0, ok_sim.stderr
    sim_stdout = json.loads(ok_sim.stdout)
    assert len(sim_stdout["generated_updates"]) == 3
    assert [item["original_num_examples"] for item in sim_stdout["generated_updates"]] == [
        5323,
        5322,
        5321,
    ]
    assert sum(item["original_num_examples"] for item in sim_stdout["generated_updates"]) == 15966
    for item in sim_stdout["generated_updates"]:
        assert item["num_examples"] == 1000
        payload = json.loads(Path(item["payload_file"]).read_text(encoding="utf-8"))
        assert payload["num_examples"] == 1000
        validate_update_payload(payload)
        report = json.loads(Path(item["report_file"]).read_text(encoding="utf-8"))
        assert report["original_num_examples"] == item["original_num_examples"]
        assert report["actual_num_examples"] == 1000
        assert report["num_examples"] == 1000

    assert sha256_file(bundle_path) == bundle_sha_before


def test_single_client_helper_deterministic_and_enforces_limits(tmp_path):
    pytest.importorskip("tensorflow", reason="TensorFlow not installed")
    bundle_path, bundle_sha = _make_round0_bundle(tmp_path)

    csv_big = _make_client_csv(tmp_path / "client2_big.csv", n_safe=1045, n_scam=55, prefix="c2big")
    out_a = tmp_path / "single_a"
    out_b = tmp_path / "single_b"
    out_c = tmp_path / "single_c"

    res_a = generate_single_csv_client_update(
        client_id="client-2",
        csv_path=csv_big,
        bundle_path=bundle_path,
        model_id="hoaxprotekt-logreg-v1",
        target_round=0,
        output_dir=out_a,
        seed=42,
        min_examples=50,
        max_examples=1000,
        expected_round0_sha256=bundle_sha,
    )
    res_b = generate_single_csv_client_update(
        client_id="client-2",
        csv_path=csv_big,
        bundle_path=bundle_path,
        model_id="hoaxprotekt-logreg-v1",
        target_round=0,
        output_dir=out_b,
        seed=42,
        min_examples=50,
        max_examples=1000,
        expected_round0_sha256=bundle_sha,
    )
    res_c = generate_single_csv_client_update(
        client_id="client-2",
        csv_path=csv_big,
        bundle_path=bundle_path,
        model_id="hoaxprotekt-logreg-v1",
        target_round=0,
        output_dir=out_c,
        seed=99,
        min_examples=50,
        max_examples=1000,
        expected_round0_sha256=bundle_sha,
    )

    assert sorted(p.name for p in out_a.iterdir()) == [
        "client-2_report.json",
        "client-2_update.json",
    ]
    payload = validate_update_payload(res_a["payload"])
    report = res_a["report"]
    assert payload["client_id"] == "client-2"
    assert payload["model_id"] == "hoaxprotekt-logreg-v1"
    assert payload["round"] == 0
    assert payload["feature_spec_version"] == FEATURE_SPEC_VERSION
    assert payload["num_examples"] == 1000
    assert len(payload["weights"]["kernel"]) == 2048
    assert isinstance(payload["weights"]["bias"], float)
    assert set(payload.keys()) == {
        "format_version",
        "round",
        "client_id",
        "model_id",
        "num_examples",
        "feature_spec_version",
        "weights",
    }

    assert report["original_num_examples"] == 1100
    assert report["num_examples"] == 1000
    assert report["actual_num_examples"] == 1000
    assert report["sampling_applied"] is True
    assert report["sampling_seed"] == 42
    assert report["provenance"] == "independent_client_csv"
    assert report["optimizer"] == "SGD"
    assert report["learning_rate"] == 0.01
    assert report["epochs"] == 1
    assert report["batch_size"] == 16
    assert report["network_submission_performed"] is False
    assert report["contains_raw_messages"] is False
    assert report["payload_sha256"] == sha256_file(res_a["payload_path"])
    assert PRIVATE_SENTINEL not in res_a["payload_path"].read_text(encoding="utf-8")
    assert PRIVATE_SENTINEL not in res_a["report_path"].read_text(encoding="utf-8")

    # Reproducible with same seed; differs under a different seed.
    assert res_a["payload"] == res_b["payload"]
    assert res_a["report"]["payload_sha256"] == res_b["report"]["payload_sha256"]
    assert res_a["payload"]["weights"] != res_c["payload"]["weights"]

    # Minimum boundary: 49 fails, 50 succeeds.
    csv_49 = _make_client_csv(tmp_path / "client2_49.csv", n_safe=44, n_scam=5, prefix="c49")
    with pytest.raises(LocalClientTrainingError, match="at least 50 required"):
        generate_single_csv_client_update(
            client_id="client-2",
            csv_path=csv_49,
            bundle_path=bundle_path,
            model_id="hoaxprotekt-logreg-v1",
            target_round=0,
            output_dir=tmp_path / "out_49",
            expected_round0_sha256=bundle_sha,
        )

    csv_50 = _make_client_csv(tmp_path / "client2_50.csv", n_safe=45, n_scam=5, prefix="c50")
    res_50 = generate_single_csv_client_update(
        client_id="client-2",
        csv_path=csv_50,
        bundle_path=bundle_path,
        model_id="hoaxprotekt-logreg-v1",
        target_round=0,
        output_dir=tmp_path / "out_50",
        expected_round0_sha256=bundle_sha,
    )
    assert res_50["payload"]["num_examples"] == 50
    assert res_50["report"]["sampling_applied"] is False
    assert sha256_file(bundle_path) == bundle_sha


def test_single_client_rejects_bad_client_id_and_malformed_csvs(tmp_path):
    bundle_path, bundle_sha = _make_round0_bundle(tmp_path)
    valid_csv = _make_client_csv(tmp_path / "valid.csv", n_safe=45, n_scam=5, prefix="v")

    for bad_id in ("bad id", "../client", ""):
        with pytest.raises(ClientUpdateValidationError):
            generate_single_csv_client_update(
                client_id=bad_id,
                csv_path=valid_csv,
                bundle_path=bundle_path,
                model_id="hoaxprotekt-logreg-v1",
                target_round=0,
                output_dir=tmp_path / "bad_id",
                expected_round0_sha256=bundle_sha,
            )

    missing_cols = tmp_path / "missing_cols.csv"
    pd.DataFrame({"text": ["hello"] * 50, "label": [0] * 50}).to_csv(missing_cols, index=False)
    with pytest.raises(LocalClientTrainingError, match="missing required column"):
        generate_single_csv_client_update(
            client_id="client-2",
            csv_path=missing_cols,
            bundle_path=bundle_path,
            model_id="hoaxprotekt-logreg-v1",
            target_round=0,
            output_dir=tmp_path / "bad_cols",
            expected_round0_sha256=bundle_sha,
        )

    bad_label = tmp_path / "bad_label.csv"
    pd.DataFrame({"message": [f"m {i}" for i in range(50)], "label": ["0"] * 49 + ["spam"]}).to_csv(
        bad_label, index=False
    )
    with pytest.raises(LocalClientTrainingError, match="must be 0 or 1"):
        generate_single_csv_client_update(
            client_id="client-2",
            csv_path=bad_label,
            bundle_path=bundle_path,
            model_id="hoaxprotekt-logreg-v1",
            target_round=0,
            output_dir=tmp_path / "bad_lbl",
            expected_round0_sha256=bundle_sha,
        )

    empty_msg = tmp_path / "empty_msg.csv"
    pd.DataFrame({"message": [f"m {i}" for i in range(49)] + ["   "], "label": [0] * 50}).to_csv(
        empty_msg, index=False
    )
    with pytest.raises(LocalClientTrainingError, match="non-empty string"):
        generate_single_csv_client_update(
            client_id="client-2",
            csv_path=empty_msg,
            bundle_path=bundle_path,
            model_id="hoaxprotekt-logreg-v1",
            target_round=0,
            output_dir=tmp_path / "bad_msg",
            expected_round0_sha256=bundle_sha,
        )

    non_train_split = tmp_path / "non_train.csv"
    pd.DataFrame(
        {"message": [f"m {i}" for i in range(50)], "label": [0] * 50, "split": ["train"] * 49 + ["val"]}
    ).to_csv(non_train_split, index=False)
    with pytest.raises(LocalClientTrainingError, match="training rows only"):
        generate_single_csv_client_update(
            client_id="client-2",
            csv_path=non_train_split,
            bundle_path=bundle_path,
            model_id="hoaxprotekt-logreg-v1",
            target_round=0,
            output_dir=tmp_path / "bad_split",
            expected_round0_sha256=bundle_sha,
        )


def test_cli_single_client_mode_end_to_end_and_error_cases(tmp_path):
    pytest.importorskip("tensorflow", reason="TensorFlow not installed")
    client_csv = _make_client_csv(tmp_path / "client-2.csv", n_safe=1080, n_scam=120, prefix="cli2")

    # Invalid limits and invalid client ID fail with exit code 2.
    for extra_args in (
        ["--client-id", "client-2", "--max-examples", "1001"],
        ["--client-id", "client-2", "--min-examples", "49"],
        ["--client-id", "bad id!", "--max-examples", "1000"],
    ):
        bad = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "generate_client_update.py"),
                "client",
                "--client-csv",
                str(client_csv),
                "--model-id",
                "hoaxprotekt-logreg-v1",
                "--round",
                "0",
                "--output-dir",
                str(tmp_path / "bad_cli"),
                *extra_args,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert bad.returncode == 2
        assert "error:" in bad.stderr

    bundle_path = ROOT / "artifacts" / "phase2" / "model_bundle.json"
    if not bundle_path.is_file():
        pytest.skip("Real Round 0 bundle not present locally")

    bundle_sha_before = sha256_file(bundle_path)
    out_dir = tmp_path / "client2_round0"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "generate_client_update.py"),
            "client",
            "--client-id",
            "client-2",
            "--client-csv",
            str(client_csv),
            "--model-id",
            "hoaxprotekt-logreg-v1",
            "--round",
            "0",
            "--seed",
            "42",
            "--min-examples",
            "50",
            "--max-examples",
            "1000",
            "--output-dir",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    assert PRIVATE_SENTINEL not in completed.stdout

    stdout_payload = json.loads(completed.stdout)
    assert stdout_payload["network_submission"] is False
    assert len(stdout_payload["generated_updates"]) == 1
    entry = stdout_payload["generated_updates"][0]
    assert entry["client_id"] == "client-2"
    assert entry["original_num_examples"] == 1200
    assert entry["num_examples"] == 1000
    assert entry["kernel_length"] == 2048
    assert entry["bias_count"] == 1

    # Exactly one update JSON and one report JSON created.
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "client-2_report.json",
        "client-2_update.json",
    ]
    update_path = Path(entry["payload_file"])
    report_path = Path(entry["report_file"])
    update_json = validate_update_payload(json.loads(update_path.read_text(encoding="utf-8")))
    report_json = json.loads(report_path.read_text(encoding="utf-8"))

    assert update_json["client_id"] == "client-2"
    assert update_json["model_id"] == "hoaxprotekt-logreg-v1"
    assert update_json["round"] == 0
    assert update_json["num_examples"] == 1000
    assert len(update_json["weights"]["kernel"]) == 2048
    assert isinstance(update_json["weights"]["bias"], float)
    assert report_json["original_num_examples"] == 1200
    assert report_json["actual_num_examples"] == 1000
    assert report_json["provenance"] == "independent_client_csv"
    assert report_json["network_submission_performed"] is False
    assert report_json["payload_sha256"] == sha256_file(update_path) == entry["payload_sha256"]
    assert sha256_file(bundle_path) == bundle_sha_before
