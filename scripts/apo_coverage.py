"""Apo (HETATM-free) coverage of the candidate connected groups — zero-download.

The strict preparation gate rejects all nonwater HETATM (ligands, ions, glycans,
cryoprotectants), and the cardinal rule forbids stripping them. Sequence-only reachability
cannot see HETATM, so this report measures, per connected group, how many candidate entries
are APO (no non-polymer and no branched entity per the RCSB Data API) and legacy-compatible
(X-ray, 4-char accession, a single-character author chain). It downloads no structure files.

A group is "apo-covered" if it has >=1 apo legacy candidate, and "robust" if it has >=5 — a
margin against mesh/chemistry attrition downstream. This is an UPPER BOUND on surviving groups:
it reflects only the cleanup (HETATM) gate, not the later mesh/strict-chemistry checks.
"""
from __future__ import annotations

import json
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "reports/corpus-candidates/acquisition.json"
REACH = ROOT / "reports/corpus-candidates/reachability.json"
OUT = ROOT / "reports/corpus-candidates/apo-coverage.json"
GRAPHQL = "https://data.rcsb.org/graphql"
ROBUST_MIN = 5


def _post(payload):
    req = urllib.request.Request(GRAPHQL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "apo-coverage/1.0"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode())


def entry_nonpolymer_counts(entry_ids):
    """RCSB Data API per-entry (nonpolymer_entity_count, branched_entity_count)."""
    q = ("query($ids:[String!]!){ entries(entry_ids:$ids){ rcsb_id "
         "rcsb_entry_info{ nonpolymer_entity_count branched_entity_count } } }")
    out = {}
    for i in range(0, len(entry_ids), 100):
        res = _post({"query": q, "variables": {"ids": entry_ids[i:i + 100]}})
        for e in (res.get("data", {}).get("entries") or []):
            ei = e.get("rcsb_entry_info") or {}
            out[e["rcsb_id"]] = (ei.get("nonpolymer_entity_count"), ei.get("branched_entity_count"))
    return out


def _one_char_chain(c):
    singles = [x for x in (c.get("auth_asym_ids") or []) if isinstance(x, str) and len(x) == 1]
    return singles[0] if singles else None


def main():
    cand = json.loads(CAND.read_text())
    reach = json.loads(REACH.read_text())
    acc2gene = {a: g for g, a in cand["antigen_panel"].items() if a}
    cands = cand["candidates"]
    info = entry_nonpolymer_counts(sorted({c["entry_id"] for c in cands}))

    apo_by_gene = defaultdict(set)
    legacy_by_gene = defaultdict(set)
    for c in cands:
        e = c["entry_id"]
        if len(e) != 4 or not (c.get("method") or "").upper().startswith("X-RAY") or _one_char_chain(c) is None:
            continue
        g = c.get("antigen_gene")
        legacy_by_gene[g].add(e)
        nonpoly, branched = info.get(e, (None, None))
        if nonpoly == 0 and branched == 0:
            apo_by_gene[g].add(e)

    per_group = []
    for grp in reach["groups"]:
        genes = sorted({acc2gene.get(a.split(":")[1]) for a in grp["antigens"]} - {None})
        n_apo = sum(len(apo_by_gene.get(g, ())) for g in genes)
        per_group.append({"genes": genes, "apo_entries": n_apo,
                          "apo_covered": n_apo > 0, "robust": n_apo >= ROBUST_MIN})
    per_group.sort(key=lambda d: -d["apo_entries"])

    result = {
        "method": ("apo = RCSB nonpolymer_entity_count == 0 AND branched_entity_count == 0; "
                   "legacy = X-ray + 4-char accession + single-character author chain. "
                   "Cleanup-gate UPPER BOUND; mesh/strict-chemistry cull further."),
        "groups_total": len(reach["groups"]),
        "apo_covered_groups": sum(d["apo_covered"] for d in per_group),
        "robust_groups_ge5_apo": sum(d["robust"] for d in per_group),
        "required_groups": reach.get("required_groups", 10),
        "per_group": per_group,
        "apo_by_antigen": {g: len(v) for g, v in sorted(apo_by_gene.items()) if g},
        "zero_apo_antigens": sorted(g for g in legacy_by_gene if g and not apo_by_gene.get(g)),
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in
                      ("groups_total", "apo_covered_groups", "robust_groups_ge5_apo", "required_groups")}))


if __name__ == "__main__":
    main()
