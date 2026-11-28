"""Candidate-manifest builder: pure filtering + manifest assembly, no network, no GPU.

Both RCSB calls (Search API, Data API) are injected, so these tests never touch the
network. The manifest must be consumable by the unchanged `build_acquisition_ledger.select_subset`.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _meta(chains=("A",), method="X-RAY DIFFRACTION", res=2.0, nonpoly=0, branched=0):
    return {"method": method, "resolution": res, "nonpolymer_entity_count": nonpoly,
            "branched_entity_count": branched, "auth_asym_ids": list(chains)}


# One passing entry and one failing entry per criterion.
METAS = {
    "1AAA": _meta(),
    "2BBB": _meta(nonpoly=1),                       # not apo (ligand/ion entity)
    "3CCC": _meta(method="SOLUTION NMR"),           # not X-ray
    "4DDD": _meta(res=3.0),                         # worse than 2.5 A
    "5EEE": _meta(chains=("AA",)),                  # no single-character author chain
    "6FFF": _meta(branched=1),                      # branched (glycan) entity present
    "7GGG": _meta(chains=("B",), res=2.5),          # boundary: 2.5 A passes
    "pdb_00008hhh": _meta(),                        # extended id, not 4 characters
    "9III": _meta(chains=("A", "B")),               # more than one author chain: not monomeric
}


def _run(mod, target_n=10, overfetch=10):
    seen = {}

    def search_fn(query):
        seen["query"] = query
        return [f"{e}_1" for e in METAS]

    def meta_fn(entry_ids):
        return {e: METAS[e] for e in entry_ids}

    manifest = mod.build_manifest(search_fn, meta_fn, target_n=target_n, overfetch=overfetch,
                                  now_fn=lambda: "2026-11-28T00:00:00+00:00")
    return manifest, seen


def test_every_candidate_satisfies_apo_xray_resolution_chain_filter():
    mod = _load("build_candidate_manifest")
    manifest, _ = _run(mod)
    assert [c["entry_id"] for c in manifest["candidates"]] == ["1AAA", "7GGG"]
    for c in manifest["candidates"]:
        assert len(c["entry_id"]) == 4
        assert c["method"].upper().startswith("X-RAY")
        assert c["resolution"] <= 2.5
        assert c["nonpolymer_entity_count"] == 0 and c["branched_entity_count"] == 0
        assert len(c["auth_asym_ids"]) == 1 and len(c["auth_asym_ids"][0]) == 1
        assert c["url_pdb"] == f"https://files.rcsb.org/download/{c['entry_id']}.pdb"
        assert c["url_cif"].endswith(f"{c['entry_id']}.cif")


def test_recorded_query_round_trips_into_manifest():
    mod = _load("build_candidate_manifest")
    manifest, seen = _run(mod, overfetch=25)
    # The query sent to the Search API is the recorded one (only the page size is set at call time).
    sent = dict(seen["query"])
    assert sent["request_options"]["paginate"] == {"start": 0, "rows": 25}
    sent["request_options"] = {k: v for k, v in sent["request_options"].items() if k != "paginate"}
    recorded = dict(manifest["query"])
    recorded["request_options"] = {k: v for k, v in recorded["request_options"].items() if k != "paginate"}
    assert sent == recorded
    flat = str(manifest["query"])
    for needle in ("nonpolymer_entity_count", "branched_entity_count", "resolution_combined",
                   "X-RAY DIFFRACTION", "sequence_identity"):
        assert needle in flat


def test_target_n_truncates_and_sizing_arithmetic_is_recorded():
    mod = _load("build_candidate_manifest")
    manifest, _ = _run(mod, target_n=1)
    assert [c["entry_id"] for c in manifest["candidates"]] == ["1AAA"]
    sizing = manifest["criteria"]["sizing"]
    assert sizing["measured_survival"] == 0.02
    assert sizing["required_groups"] == 10 and sizing["margin"] == 2
    assert "N x survival >= ~20" in sizing["arithmetic"]


def test_manifest_is_consumable_by_unchanged_ledger_selection():
    mod = _load("build_candidate_manifest")
    ledger_mod = _load("build_acquisition_ledger")
    manifest, _ = _run(mod)
    rows = ledger_mod.select_subset(manifest["candidates"], per_antigen=10_000)
    assert sorted(r["accession"] for r in rows) == ["1AAA", "7GGG"]
    assert {r["auth_asym_id"] for r in rows} == {"A", "B"}
