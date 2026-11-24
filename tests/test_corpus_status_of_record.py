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


# The pins above are of the PILOT artifact (reports/corpus-pilot/release.json),
# not of what the current code would produce: the current strict code has not
# been re-run, so no current-code group count is asserted anywhere.


def test_retraction_names_chemistry_reconciliation_and_no_current_count():
    text = (REPO_ROOT / "reports/corpus-rerun/RETRACTED.md").read_text().lower()
    assert "reconciliation" in text
    assert "not been re-run" in text
    assert "unverified" in text
    # 2 groups is the pilot artifact's status, never the current-code result.
    assert "current strict code yields 2" not in text
    assert "current code yields 2" not in text


def test_summary_banner_names_both_causes():
    summary = (REPO_ROOT / "reports/corpus-rerun/SUMMARY.md").read_text()
    banner = summary.splitlines()[0].lower()
    assert "regulariz" in banner and "reconciliation" in banner
    assert "## Result (RETRACTED): benchmark gate PASSED" in summary


def test_retraction_records_chemistry_reconciliation_as_removed():
    text = (REPO_ROOT / "reports/corpus-rerun/RETRACTED.md").read_text().lower()
    assert "still live" not in text
    assert "under review" not in text
    assert "now rejected" in text and "fix/forbid-chemistry-reconciliation" in text
    # Still no verified current-code count.
    assert "not been re-run" in text and "unverified" in text
    banner = (REPO_ROOT / "reports/corpus-rerun/SUMMARY.md").read_text().splitlines()[0].lower()
    assert "removed" in banner and "reconciliation" in banner


def test_diagnostics_and_training_say_reconciliation_now_rejects():
    diag = (REPO_ROOT / "docs/corpus-expansion-diagnostics.md").read_text()
    assert "currently classifies" not in diag
    assert "under review" not in diag
    assert "now rejects" in diag
    training = (REPO_ROOT / "docs/training.md").read_text()
    assert "under review" not in training
    assert "chemistry reconciliation" in training.lower()


def test_docs_state_legitimate_reconciliation_outcomes_remain_accepted():
    # Only reconstruction and replaced/dropped source hydrogens are rejected;
    # coordinate-preserving renames and provider-added protonation still pass.
    for rel in ("reports/corpus-rerun/RETRACTED.md", "docs/training.md"):
        text = (REPO_ROOT / rel).read_text()
        assert "retained_input_atom" in text, rel
        assert "provider_added_hydrogen" in text, rel
        assert "remain accepted" in text, rel
