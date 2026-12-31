"""Shared pytest fixtures. All fixture data is synthetic test data only."""
from __future__ import annotations

from pathlib import Path

import pytest

from ai_engine.adapters.base import records_to_frame

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def generic_fixture() -> Path:
    return FIXTURES_DIR / "synthetic_generic.csv"


@pytest.fixture(scope="session")
def uci_fixture() -> Path:
    return FIXTURES_DIR / "synthetic_uci_sms.tsv"


@pytest.fixture(scope="session")
def fake_job_fixture() -> Path:
    return FIXTURES_DIR / "synthetic_fake_jobs.csv"


@pytest.fixture(scope="session")
def mendeley_fixture() -> Path:
    return FIXTURES_DIR / "synthetic_mendeley_phishing.csv"


@pytest.fixture(scope="session")
def india_fixture() -> Path:
    return FIXTURES_DIR / "synthetic_india_sms.csv"


@pytest.fixture
def make_raw():
    """Build a canonical raw frame for cleaning tests from override dicts."""

    def _make(rows):
        records = []
        for index, overrides in enumerate(rows, start=1):
            record = {
                "message": f"SYNTHETIC FIXTURE test message {index}",
                "raw_label": "scam",
                "category": "internship",
                "source": "test_source",
                "source_id": f"row:{index}",
                "source_file": "synthetic.csv",
                "row_number": index,
            }
            record.update(overrides)
            records.append(record)
        return records_to_frame(records)

    return _make
