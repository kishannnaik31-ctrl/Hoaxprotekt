#!/usr/bin/env python3
"""Convenience wrapper for the Phase 1 merged-dataset ingestion CLI.

Run from anywhere:

    python scripts/merge.py --source uci_sms=dataset/raw/uci_sms/SMSSpamCollection \
        --source fake_jobs=dataset/raw/fake_jobs/fake_job_postings.csv \
        --name merged

This is equivalent to:

    python -m ai_engine.cli merge --source uci_sms=... --source fake_jobs=... --name merged
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["merge", *sys.argv[1:]]))
