"""CLI tests for Phase 1 ingestion (synthetic fixtures only)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ai_engine.cli import main

AI_ENGINE_ROOT = Path(__file__).resolve().parents[1]


def test_cli_ingest_success(tmp_path, generic_fixture, capsys) -> None:
    output_base = tmp_path / "out"
    code = main(
        [
            "ingest",
            "--source",
            "generic_csv",
            "--input",
            str(generic_fixture),
            "--name",
            "cli_generic",
            "--output-dir",
            str(output_base),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "Ingested 'cli_generic'" in captured.out
    assert "train" in captured.out and "val" in captured.out and "test" in captured.out
    assert captured.err == ""
    assert "SYNTHETIC FIXTURE" not in captured.out
    out_dir = output_base / "cli_generic"
    for filename in (
        "normalized.csv",
        "train.csv",
        "val.csv",
        "test.csv",
        "excluded.csv",
        "quality_report.json",
        "quality_report.md",
    ):
        assert (out_dir / filename).is_file(), filename
    report = json.loads((out_dir / "quality_report.json").read_text(encoding="utf-8"))
    assert report["splitting"]["random_state"] == 42
    assert report["source"]["rows_read"] == 54
    assert report["cleaning"]["rows_after_cleaning"] == 48


def test_cli_default_name_is_slugified_input_stem(tmp_path, generic_fixture) -> None:
    output_base = tmp_path / "out"
    code = main(
        [
            "ingest",
            "--source",
            "generic_csv",
            "--input",
            str(generic_fixture),
            "--output-dir",
            str(output_base),
        ]
    )
    assert code == 0
    assert (output_base / "synthetic_generic" / "normalized.csv").is_file()


def test_cli_label_map_accepts_explicit_spam_negative(tmp_path, generic_fixture) -> None:
    output_base = tmp_path / "out"
    code = main(
        [
            "ingest",
            "--source",
            "generic_csv",
            "--input",
            str(generic_fixture),
            "--name",
            "with_label_map",
            "--output-dir",
            str(output_base),
            "--label-map",
            "spam=0",
        ]
    )
    assert code == 0
    report = json.loads(
        (output_base / "with_label_map" / "quality_report.json").read_text(encoding="utf-8")
    )
    assert report["adapter"]["label_map"]["spam"] == 0
    assert report["cleaning"]["rows_after_cleaning"] == 49


def test_cli_fake_jobs_with_category_column(tmp_path, fake_job_fixture) -> None:
    output_base = tmp_path / "out"
    code = main(
        [
            "ingest",
            "--source",
            "fake_jobs",
            "--input",
            str(fake_job_fixture),
            "--name",
            "cli_jobs",
            "--output-dir",
            str(output_base),
            "--category-column",
            "industry",
        ]
    )
    assert code == 0
    report = json.loads((output_base / "cli_jobs" / "quality_report.json").read_text(encoding="utf-8"))
    assert report["source"]["adapter"] == "fake_jobs"
    assert report["cleaning"]["rows_after_cleaning"] == 33
    assert report["adapter"]["metadata"]["columns"]["category"] == "industry"


def test_cli_mendeley_ingest_success(tmp_path, mendeley_fixture, capsys) -> None:
    output_base = tmp_path / "out"
    code = main(
        [
            "ingest",
            "--source",
            "mendeley_phishing",
            "--input",
            str(mendeley_fixture),
            "--name",
            "cli_mendeley",
            "--output-dir",
            str(output_base),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "adapter 'mendeley_phishing'" in captured.out
    assert "SYNTHETIC FIXTURE" not in captured.out
    report = json.loads(
        (output_base / "cli_mendeley" / "quality_report.json").read_text(encoding="utf-8")
    )
    assert report["cleaning"]["rows_after_cleaning"] == 32
    assert report["dataset"]["label_counts"] == {"0": 16, "1": 16}


def test_cli_errors_return_exit_code_2(tmp_path, generic_fixture, uci_fixture, capsys) -> None:
    output_base = tmp_path / "out"
    code = main(
        [
            "ingest",
            "--source",
            "generic_csv",
            "--input",
            str(generic_fixture),
            "--output-dir",
            str(output_base),
            "--train-ratio",
            "0.8",
            "--val-ratio",
            "0.15",
            "--test-ratio",
            "0.15",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "error:" in captured.err
    assert "sum to 1.0" in captured.err
    assert not output_base.exists()

    code = main(
        [
            "ingest",
            "--source",
            "uci_sms",
            "--input",
            str(uci_fixture),
            "--output-dir",
            str(output_base),
            "--label-map",
            "spam=1",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "not supported for uci_sms" in captured.err
    assert not output_base.exists()

    code = main(
        [
            "ingest",
            "--source",
            "generic_csv",
            "--input",
            str(tmp_path / "missing.csv"),
            "--output-dir",
            str(output_base),
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "not found" in captured.err
    assert not output_base.exists()


def test_cli_uci_single_class_error_is_reported(tmp_path, uci_fixture, capsys) -> None:
    output_base = tmp_path / "out"
    code = main(
        [
            "ingest",
            "--source",
            "uci_sms",
            "--input",
            str(uci_fixture),
            "--name",
            "cli_uci",
            "--output-dir",
            str(output_base),
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "requires both classes" in captured.err
    assert not output_base.exists()


def test_cli_validates_bad_dataset_name(tmp_path, generic_fixture, capsys) -> None:
    code = main(
        [
            "ingest",
            "--source",
            "generic_csv",
            "--input",
            str(generic_fixture),
            "--name",
            "../escape",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "Dataset name must be" in captured.err
    assert not (tmp_path / "out").exists()


def test_cli_option_validation_by_source(tmp_path, generic_fixture, uci_fixture, capsys) -> None:
    code = main(
        [
            "ingest",
            "--source",
            "generic_csv",
            "--input",
            str(generic_fixture),
            "--output-dir",
            str(tmp_path / "out"),
            "--text-columns",
            "title,description",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "--text-columns is only supported for fake_jobs" in captured.err

    code = main(
        [
            "ingest",
            "--source",
            "uci_sms",
            "--input",
            str(uci_fixture),
            "--output-dir",
            str(tmp_path / "out"),
            "--spam-policy",
            "negative",
            "--label-map",
            "spam=0",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "not supported for uci_sms" in captured.err

    code = main(
        [
            "ingest",
            "--source",
            "fake_jobs",
            "--input",
            str(generic_fixture),
            "--output-dir",
            str(tmp_path / "out"),
            "--spam-policy",
            "negative",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "--spam-policy is only supported for SMS sources" in captured.err

    code = main(
        [
            "ingest",
            "--source",
            "uci_sms",
            "--input",
            str(uci_fixture),
            "--output-dir",
            str(tmp_path / "out"),
            "--message-column",
            "message",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "--message-column is only supported" in captured.err
    assert not (tmp_path / "out").exists()


def test_cli_argparse_rejects_unknown_source(generic_fixture) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["ingest", "--source", "nope", "--input", str(generic_fixture)])
    assert excinfo.value.code == 2


def test_cli_merge_success(
    tmp_path, mendeley_fixture, fake_job_fixture, uci_fixture, capsys
) -> None:
    output_base = tmp_path / "out"
    code = main(
        [
            "merge",
            "--source",
            f"mendeley_phishing={mendeley_fixture}",
            "--source",
            f"fake_jobs={fake_job_fixture}",
            "--source",
            f"uci_sms={uci_fixture}",
            "--name",
            "cli_merged",
            "--output-dir",
            str(output_base),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "Merged 'cli_merged' from 3 source(s)" in captured.out
    assert "source uci_sms:" in captured.out
    assert "SYNTHETIC FIXTURE" not in captured.out
    out_dir = output_base / "cli_merged"
    report = json.loads((out_dir / "quality_report.json").read_text(encoding="utf-8"))
    assert report["dataset_kind"] == "merged"
    assert report["cleaning"]["rows_after_cleaning"] == 73
    assert report["dataset"]["label_counts"] == {"0": 41, "1": 32}
    assert report["dataset"]["category_counts"] == {"job_posting": 33, "sms": 40}
    assert (out_dir / "train.csv").is_file()
    assert (out_dir / "quality_report.md").is_file()


def test_cli_merge_negative_policy_and_category_flags(
    tmp_path, uci_fixture, mendeley_fixture, capsys
) -> None:
    output_base = tmp_path / "out"
    code = main(
        [
            "merge",
            "--source",
            f"uci_sms={uci_fixture}",
            "--source",
            f"mendeley_phishing={mendeley_fixture}",
            "--name",
            "cli_merged_negative",
            "--output-dir",
            str(output_base),
            "--spam-policy",
            "negative",
            "--sms-category",
            "SMS",
        ]
    )
    assert code == 0
    report = json.loads(
        (output_base / "cli_merged_negative" / "quality_report.json").read_text(encoding="utf-8")
    )
    assert report["cleaning"]["rows_after_cleaning"] == 50
    assert report["dataset"]["label_counts"] == {"0": 34, "1": 16}
    assert report["dataset"]["category_counts"] == {"sms": 50}
    assert report["cleaning"]["excluded_counts"]["unmapped_label"] == 2


def test_cli_merge_validation_errors(
    tmp_path, mendeley_fixture, uci_fixture, capsys
) -> None:
    output_base = tmp_path / "out"

    code = main(["merge", "--source", "not_a_pair", "--output-dir", str(output_base)])
    captured = capsys.readouterr()
    assert code == 2
    assert "expected SOURCE=PATH" in captured.err

    code = main(
        [
            "merge",
            "--source",
            f"mendeley_phishing={mendeley_fixture}",
            "--source",
            f"mendeley_phishing={mendeley_fixture}",
            "--output-dir",
            str(output_base),
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "Duplicate source" in captured.err

    code = main(
        [
            "merge",
            "--source",
            f"mendeley_phishing={mendeley_fixture}",
            "--job-category-column",
            "industry",
            "--output-dir",
            str(output_base),
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "requires a fake_jobs source" in captured.err

    code = main(["merge", "--source", f"uci_sms={uci_fixture}", "--output-dir", str(output_base)])
    captured = capsys.readouterr()
    assert code == 2
    assert "requires both classes" in captured.err

    code = main(
        [
            "merge",
            "--source",
            f"nope={mendeley_fixture}",
            "--output-dir",
            str(output_base),
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "Unknown source adapter" in captured.err
    assert not output_base.exists()


def test_module_help_and_script_wrappers(tmp_path, generic_fixture, mendeley_fixture) -> None:
    help_proc = subprocess.run(
        [sys.executable, "-m", "ai_engine", "--help"],
        cwd=AI_ENGINE_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert help_proc.returncode == 0
    assert "ingest" in help_proc.stdout and "merge" in help_proc.stdout

    output_base = tmp_path / "out"
    run_proc = subprocess.run(
        [
            sys.executable,
            "scripts/ingest.py",
            "--source",
            "generic_csv",
            "--input",
            str(generic_fixture),
            "--name",
            "script_wrapper",
            "--output-dir",
            str(output_base),
        ],
        cwd=AI_ENGINE_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run_proc.returncode == 0, run_proc.stderr
    assert "Ingested 'script_wrapper'" in run_proc.stdout
    assert (output_base / "script_wrapper" / "train.csv").is_file()

    merge_proc = subprocess.run(
        [
            sys.executable,
            "scripts/merge.py",
            "--source",
            f"generic_csv={generic_fixture}",
            "--source",
            f"mendeley_phishing={mendeley_fixture}",
            "--name",
            "script_merge",
            "--output-dir",
            str(output_base),
        ],
        cwd=AI_ENGINE_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert merge_proc.returncode == 0, merge_proc.stderr
    assert "Merged 'script_merge' from 2 source(s)" in merge_proc.stdout
    assert (output_base / "script_merge" / "normalized.csv").is_file()

    fail_proc = subprocess.run(
        [
            sys.executable,
            "scripts/ingest.py",
            "--source",
            "generic_csv",
            "--input",
            str(tmp_path / "missing.csv"),
        ],
        cwd=AI_ENGINE_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert fail_proc.returncode == 2
    assert "error:" in fail_proc.stderr