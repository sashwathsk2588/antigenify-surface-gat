"""Pins the corpus status of record after the corpus-rerun gate claim was retracted."""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_corpus_rerun_is_retracted():
    assert (REPO_ROOT / "reports/corpus-rerun/RETRACTED.md").exists()
    banner = (REPO_ROOT / "reports/corpus-rerun/SUMMARY.md").read_text().splitlines()[0]
    assert "RETRACTED" in banner.upper()


def test_corpus_status_of_record_is_blocked():
    pilot = json.loads((REPO_ROOT / "reports/corpus-pilot/release.json").read_text())
    assert pilot["status"] == "blocked" and pilot["benchmark_eligible"] is False
    assert pilot["connected_group_count"] == 2
