"""Guards the governing docs against the stale mesh-regularization claims."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_diagnostics_does_not_claim_regularize_is_off_the_strict_path():
    txt = (REPO_ROOT / "docs/corpus-expansion-diagnostics.md").read_text(encoding="utf-8")
    assert "deliberately off the strict path" not in txt


def test_training_rule_names_mesh_regularization():
    txt = (REPO_ROOT / "docs/training.md").read_text(encoding="utf-8").lower()
    assert "regulariz" in txt  # the rule explicitly covers mesh regularization
