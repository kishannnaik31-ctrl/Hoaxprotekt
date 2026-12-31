"""CLI tests for local prediction and dataset readiness scripts."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "tests" / "golden" / "synthetic_test_bundle.json"
GOLDEN_INFERENCE = ROOT / "tests" / "golden" / "inference_golden_vectors.json"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_predict_cli_sanity_runs_synthetic_examples_without_echoing_text() -> None:
    completed = _run(str(ROOT / "scripts" / "predict.py"), "--bundle", str(BUNDLE), "--sanity", "--json")
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert "synthetic" in payload["note"].lower()
    assert "not evidence of real-world accuracy" in payload["note"].lower()
    assert payload["threshold"] == json.loads(BUNDLE.read_text(encoding="utf-8"))["threshold"]
    assert len(payload["examples"]) >= 10
    names = {item["name"] for item in payload["examples"]}
    assert {"legit_internship", "fake_internship_fee", "empty_message"} <= names
    for item in payload["examples"]:
        assert 0.0 <= item["probability"] <= 1.0
        assert item["label"] in (0, 1)
        assert "text" not in item
    # Hand-written sanity message bodies are not echoed by the CLI.
    assert "Acme Analytics" not in completed.stdout
    assert "student-portal-verify" not in completed.stdout


def test_predict_cli_text_matches_golden_and_does_not_echo_input() -> None:
    golden = json.loads(GOLDEN_INFERENCE.read_text(encoding="utf-8"))
    case = golden["cases"][0]
    secret_marker = "zz_do_not_echo_this_marker"
    text = f"{case['text']} {secret_marker}"
    completed = _run(
        str(ROOT / "scripts" / "predict.py"), "--bundle", str(BUNDLE), "--text", text, "--json"
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert set(payload) == {"probability", "threshold", "label", "note"}
    assert 0.0 <= payload["probability"] <= 1.0
    assert payload["threshold"] == golden["threshold"]
    assert payload["label"] == (1 if payload["probability"] >= payload["threshold"] else 0)
    assert "screening signal" in payload["note"].lower()
    assert secret_marker not in completed.stdout

    # Exact golden case text reproduces the golden probability/label.
    plain = _run(
        str(ROOT / "scripts" / "predict.py"), "--bundle", str(BUNDLE), "--text", case["text"], "--json"
    )
    assert plain.returncode == 0, plain.stderr
    plain_payload = json.loads(plain.stdout)
    assert abs(plain_payload["probability"] - case["expected_probability"]) <= 1e-12
    assert plain_payload["label"] == case["expected_label"]


def test_predict_cli_rejects_malformed_bundle_with_exit_2(tmp_path: Path) -> None:
    bad = tmp_path / "bad_bundle.json"
    draft = json.loads(BUNDLE.read_text(encoding="utf-8"))
    draft["threshold"] = 1.5
    bad.write_text(json.dumps(draft), encoding="utf-8")
    completed = _run(str(ROOT / "scripts" / "predict.py"), "--bundle", str(bad), "--text", "hello")
    assert completed.returncode == 2
    assert "threshold" in completed.stderr.lower()
    assert completed.stdout == ""


def test_verify_dataset_cli_reports_counts_and_approval(tmp_path: Path) -> None:
    # Use the real processed merged dataset when present (local integration check),
    # otherwise just assert the CLI reports a clean error for an absent path.
    merged = ROOT / "dataset" / "processed" / "merged"
    if not (merged / "train.csv").is_file():
        completed = _run(str(ROOT / "scripts" / "verify_dataset.py"), "--dataset-dir", str(tmp_path))
        assert completed.returncode == 2
        assert "not found" in completed.stderr.lower()
        return
    completed = _run(str(ROOT / "scripts" / "verify_dataset.py"))
    assert completed.returncode == 0, completed.stderr
    assert "Dataset verification PASSED" in completed.stdout
    assert "total rows: 22809" in completed.stdout
    assert "duplicate leakage: False" in completed.stdout
    assert "Dataset approval:" in completed.stdout
    # No raw message text in the output.
    assert "SYNTHETIC FIXTURE" not in completed.stdout
    assert len(completed.stdout) < 5000
