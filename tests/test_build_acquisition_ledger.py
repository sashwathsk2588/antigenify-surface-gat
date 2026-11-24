"""Acquisition-ledger builder: pure selection + ledger assembly, no network, no GPU.

The download function is injected, so these tests never touch RCSB. The real
`candidate_selection` is used to prove the subset satisfies the legacy
one-character-chain / model-1 constraint unchanged (option (a)).
"""
from __future__ import annotations

import hashlib
import importlib.util
from datetime import datetime
from pathlib import Path

from antigenify_surface.data.corpus import candidate_selection

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_acquisition_ledger.py"


def _load():
    spec = importlib.util.spec_from_file_location("build_acquisition_ledger", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _c(entry, gene, chains, method="X-ray", res=2.0):
    return {"structure_id": entry + "_1", "entry_id": entry, "antigen_gene": gene,
            "auth_asym_ids": chains, "method": method, "resolution": res}


def test_select_subset_filters_and_picks_chain():
    mod = _load()
    cands = [
        _c("1AAA", "G1", ["B", "A"]),
        _c("2BBB", "G1", ["AA", "BB"]),            # no single-char chain
        _c("3CCC", "G1", ["A"], method="SOLUTION NMR"),
        _c("4DDD", "G1", ["A"], method="ELECTRON MICROSCOPY"),
        _c("5EEEE", "G1", ["A"]),                  # not 4 chars
        _c("6FFF", "G1", ["D", "C"], res=1.0),
    ]
    rows = mod.select_subset(cands, per_antigen=5)
    assert [r["accession"] for r in rows] == ["6FFF", "1AAA"]
    by = {r["accession"]: r for r in rows}
    assert by["1AAA"]["auth_asym_id"] == "A"
    assert by["6FFF"]["auth_asym_id"] == "C"
    assert all(r["model"] == 1 for r in rows)


def test_select_subset_cap_dedupe_and_none_last():
    mod = _load()
    cands = [_c("1AAA", "G1", ["A"], res=None), _c("1AAA", "G1", ["B"], res=None),
             _c("2BBB", "G1", ["A"], res=3.0), _c("3CCC", "G1", ["A"], res=1.5),
             _c("4DDD", "G2", ["A"], res=2.0)]
    rows = mod.select_subset(cands, per_antigen=2)
    assert [r["accession"] for r in rows if r["antigen_gene"] == "G1"] == ["3CCC", "2BBB"]
    assert len([r for r in rows if r["accession"] == "1AAA"]) == 0
    assert [r["accession"] for r in rows if r["antigen_gene"] == "G2"] == ["4DDD"]
    rows = mod.select_subset(cands, per_antigen=5)
    assert len([r for r in rows if r["accession"] == "1AAA"]) == 1


def _fake(fail_pdb_for=()):
    def download(acc, ext):
        if ext == "pdb" and acc in fail_pdb_for:
            raise OSError("404")
        return f"{acc}.{ext}".encode(), f"https://files.rcsb.org/download/{acc}.{ext}"
    return download


def test_build_ledger_files_and_legacy_selection(tmp_path):
    mod = _load()
    sel = mod.select_subset([_c("1AAA", "G1", ["B", "A"]), _c("2BBB", "G2", ["C"])])
    ledger = mod.build_ledger(sel, _fake(), out_dir=tmp_path)
    assert len(ledger["files"]) == 2 * len(ledger["selections"]) == 4
    for acc in ledger["selections"]:
        assert candidate_selection(ledger, acc) == (ledger["selections"][acc]["auth_asym_id"], 1)
    f = {e["file"]: e for e in ledger["files"]}
    assert f["1AAA.pdb"]["sha256"] == hashlib.sha256(b"1AAA.pdb").hexdigest()
    assert f["1AAA.cif"]["url"].endswith("/1AAA.cif")
    datetime.fromisoformat(f["1AAA.pdb"]["local_write_time_utc"])
    assert (tmp_path / "2BBB.cif").read_bytes() == b"2BBB.cif"
    assert ledger["antigen_coverage"] == {"G1": ["1AAA"], "G2": ["2BBB"]}


def test_build_ledger_skips_accession_without_pdb(tmp_path):
    mod = _load()
    sel = mod.select_subset([_c("1AAA", "G1", ["A"]), _c("2BBB", "G2", ["A"])])
    ledger = mod.build_ledger(sel, _fake(fail_pdb_for={"2BBB"}), out_dir=tmp_path)
    assert list(ledger["selections"]) == ["1AAA"]
    assert [s["accession"] for s in ledger["skipped"]] == ["2BBB"]
    assert not (tmp_path / "2BBB.cif").exists()
    assert "G2" not in ledger["antigen_coverage"]
