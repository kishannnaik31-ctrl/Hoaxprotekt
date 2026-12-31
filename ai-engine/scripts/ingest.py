#!/usr/bin/env python3
"""Convenience wrapper for the Phase 1 ingestion CLI.

Run from anywhere:

    python scripts/ingest.py --source fake_jobs --input dataset/raw/fake_jobs/fake_job_postings.csv --name fake_jobs

This is equivalent to:

    python -m ai_engine.cli ingest --source fake_jobs --input dataset/raw/fake_jobs/fake_job_postings.csv --name fake_jobs
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["ingest", *sys.argv[1:]]))
