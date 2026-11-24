"""Reachability dry run reuses the repo's eligibility grouping, GPU-free and mmseqs-free.

These tests exercise the pure grouping core (no clustering binary, no GPU): toy rows
and toy alignment hits fed straight through the same data.splits logic the frozen
release uses, so the reported connected-group count is the real eligibility count.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "reachability_dryrun.py"


def _load():
    spec = importlib.util.spec_from_file_location("reachability_dryrun", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _candidates():
    # Two chains of the same antigen (P1) plus two distinct antigens (P2, P3).
    return [
        {"structure_id": "A1", "canonical_protein_id": "UniProt:P1"},
        {"structure_id": "A2", "canonical_protein_id": "UniProt:P1"},
        {"structure_id": "B1", "canonical_protein_id": "UniProt:P2"},
        {"structure_id": "C1", "canonical_protein_id": "UniProt:P3"},
    ]


def _hit(q, t, fident, qcov, tcov):
    return {"query": q, "target": t, "fident": fident, "qcov": qcov, "tcov": tcov}


def test_build_rows_sets_canonical_and_unique_initial_cluster():
    mod = _load()
    rows = mod.build_rows(_candidates())
    assert {r["structure_id"] for r in rows} == {"A1", "A2", "B1", "C1"}
    # Same antigen keeps the same canonical id; initial sequence_cluster is unique
    # so only canonical identity and qualifying alignments drive grouping.
    assert [r["canonical_protein_id"] for r in rows if r["structure_id"] in ("A1", "A2")] == ["UniProt:P1", "UniProt:P1"]
    clusters = [r["sequence_cluster"] for r in rows]
    assert len(set(clusters)) == len(clusters)


def test_same_antigen_collapses_and_no_hits_gives_one_group_per_antigen():
    mod = _load()
    rows = mod.build_rows(_candidates())
    groups = mod.count_connected_groups(rows, [])
    # P1 (A1+A2), P2 (B1), P3 (C1) -> 3 groups; same-antigen chains never split.
    assert len(groups) == 3


def test_qualifying_cross_antigen_hit_merges_two_groups():
    mod = _load()
    rows = mod.build_rows(_candidates())
    hits = [_hit("B1", "C1", 0.35, 0.90, 0.90)]
    groups = mod.count_connected_groups(rows, hits)
    # B1 and C1 merge -> {A1,A2}, {B1,C1} == 2 groups.
    assert len(groups) == 2


def test_hit_at_exact_thresholds_merges():
    mod = _load()
    rows = mod.build_rows(_candidates())
    hits = [_hit("B1", "C1", 0.30, 0.80, 0.80)]
    assert len(mod.count_connected_groups(rows, hits)) == 2


def test_subthreshold_identity_does_not_merge():
    mod = _load()
    rows = mod.build_rows(_candidates())
    hits = [_hit("B1", "C1", 0.29, 0.99, 0.99)]
    assert len(mod.count_connected_groups(rows, hits)) == 3


def test_subthreshold_coverage_does_not_merge():
    mod = _load()
    rows = mod.build_rows(_candidates())
    hits = [_hit("B1", "C1", 0.95, 0.79, 0.99)]
    assert len(mod.count_connected_groups(rows, hits)) == 3


def test_eligibility_thresholds_match_the_frozen_audit():
    mod = _load()
    # The dry run must not invent thresholds: identity .30, query+target coverage .80,
    # identical to scripts/audit_corpus_sequences.py's criteria dict.
    assert mod.ELIGIBILITY == {"identity": 0.30, "qcov": 0.80, "tcov": 0.80}
