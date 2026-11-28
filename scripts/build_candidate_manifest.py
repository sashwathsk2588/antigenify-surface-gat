"""Build a metadata-only candidate manifest for the general apo pretraining pool.

Boundary: one RCSB Search API query plus Data API metadata reads, no structure files.
It emits `candidates[]` in the shape `scripts/build_acquisition_ledger.py:select_subset`
already consumes; the sha256 ledger that `scripts/freeze_corpus.py` needs is produced
later, where the files are downloaded (see the `pod_handoff` block in the manifest).
Selection and assembly are pure; both network calls are injected. The manifest records
only which entries matched the recorded metadata criteria, nothing about their biology.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
FILE_URL = "https://files.rcsb.org/download/{accession}.{ext}"
MAX_RESOLUTION = 2.5
MEASURED_SURVIVAL = 0.02  # 1 eligible / 50, reports/corpus-pretrain/DECISION.md (Task-3 calibration)
REQUIRED_GROUPS = 10
MARGIN = 2  # 2x the unchanged >=10-group gate


def _terminal(attribute: str, operator: str, value: Any) -> dict[str, Any]:
    return {"type": "terminal", "service": "text",
            "parameters": {"attribute": attribute, "operator": operator, "value": value}}


# Recorded verbatim from reports/corpus-pretrain/DECISION.md, plus non-redundancy at 30%
# via RCSB's own sequence-identity clustering (representatives only).
QUERY: dict[str, Any] = {
    "query": {"type": "group", "logical_operator": "and", "nodes": [
        _terminal("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        _terminal("rcsb_entry_info.resolution_combined", "less_or_equal", MAX_RESOLUTION),
        _terminal("rcsb_entry_info.nonpolymer_entity_count", "equals", 0),
        _terminal("rcsb_entry_info.branched_entity_count", "equals", 0),
        _terminal("rcsb_entry_info.selected_polymer_entity_types", "exact_match", "Protein (only)"),
        _terminal("rcsb_entry_info.deposited_polymer_entity_instance_count", "equals", 1),
    ]},
    "return_type": "polymer_entity",
    "request_options": {
        "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 30},
        "group_by_return_type": "representatives",
        # Deterministic order, so the first N after filtering is reproducible.
        "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}],
    },
}

GRAPHQL = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id
  exptl{method} rcsb_entry_info{resolution_combined nonpolymer_entity_count branched_entity_count}
  polymer_entities{rcsb_polymer_entity_container_identifiers{auth_asym_ids}}}}"""


def accepts(entry_id: str, meta: dict[str, Any]) -> bool:
    """Re-check the criteria client-side: the server query is not trusted to be the only gate."""
    chains = meta.get("auth_asym_ids") or []
    res = meta.get("resolution")
    return (len(entry_id) == 4  # freeze derives accession = filename[:-4]
            and str(meta.get("method") or "").upper().startswith("X-RAY")
            and res is not None and res <= MAX_RESOLUTION
            and meta.get("nonpolymer_entity_count") == 0 and meta.get("branched_entity_count") == 0
            and len(chains) == 1 and isinstance(chains[0], str) and len(chains[0]) == 1)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_manifest(search_fn: Callable[[dict[str, Any]], list[str]],
                   meta_fn: Callable[[list[str]], dict[str, dict[str, Any]]],
                   target_n: int, overfetch: int, now_fn: Callable[[], str] = _now) -> dict[str, Any]:
    query = json.loads(json.dumps(QUERY))
    # Over-fetch so client-side rejections still leave target_n candidates.
    query["request_options"]["paginate"] = {"start": 0, "rows": overfetch}
    entity_ids = search_fn(query)
    entry_ids = list(dict.fromkeys(e.rsplit("_", 1)[0] for e in entity_ids))
    metas = meta_fn(entry_ids)
    candidates: list[dict[str, Any]] = []
    for entry in entry_ids:
        meta = metas.get(entry)
        if meta is None or not accepts(entry, meta):
            continue
        candidates.append({
            "structure_id": f"{entry}_1", "entry_id": entry, "antigen_gene": None,
            "auth_asym_ids": list(meta["auth_asym_ids"]), "method": meta["method"],
            "resolution": meta["resolution"],
            "nonpolymer_entity_count": meta["nonpolymer_entity_count"],
            "branched_entity_count": meta["branched_entity_count"],
            "url_pdb": FILE_URL.format(accession=entry, ext="pdb"),
            "url_cif": FILE_URL.format(accession=entry, ext="cif"),
        })
        if len(candidates) == target_n:
            break
    return {
        "source": "RCSB Search API + Data API metadata; no structure files downloaded",
        "generated_utc": now_fn(),
        "query": query,
        "criteria": {
            "filters": "X-ray, resolution <= 2.5 A, nonpolymer_entity_count == 0, branched_entity_count == 0, "
                       "protein only, one deposited polymer instance, 4-char accession, one single-character "
                       "author chain; non-redundant at 30% sequence identity (RCSB representatives)",
            "sizing": {
                "measured_survival": MEASURED_SURVIVAL, "required_groups": REQUIRED_GROUPS, "margin": MARGIN,
                "target_n": target_n,
                "arithmetic": f"N x survival >= ~{REQUIRED_GROUPS * MARGIN}: {target_n} x {MEASURED_SURVIVAL} = "
                              f"{target_n * MEASURED_SURVIVAL:.0f} projected strict-prep survivors "
                              "(measured 1/50 in DECISION.md; 4,040 groups available at the recorded query)",
            },
        },
        "pod_handoff": {
            "note": "The sha256 ledger needs the files, so it is built where they are downloaded.",
            "command": "python scripts/build_acquisition_ledger.py --candidates reports/corpus-pretrain/candidates.json "
                       "--per-antigen 100000 --out-dir data/corpus-pretrain/sources "
                       "--report-ledger reports/corpus-pretrain/acquisition.json",
        },
        "candidates": candidates,
    }


def _post(url: str, payload: dict[str, Any]) -> Any:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "corpus-manifest/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def rcsb_search(query: dict[str, Any]) -> list[str]:
    return [h["identifier"] for h in _post(SEARCH_URL, query).get("result_set", [])]


def rcsb_meta(entry_ids: list[str], batch: int = 100) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for i in range(0, len(entry_ids), batch):
        data = _post(GRAPHQL_URL, {"query": GRAPHQL, "variables": {"ids": entry_ids[i:i + batch]}})
        for e in (data.get("data") or {}).get("entries") or []:
            if not e:
                continue
            info, exptl = e.get("rcsb_entry_info") or {}, e.get("exptl") or [{}]
            chains = sorted({c for p in e.get("polymer_entities") or []
                             for c in (p["rcsb_polymer_entity_container_identifiers"].get("auth_asym_ids") or [])})
            res = info.get("resolution_combined") or [None]
            out[e["rcsb_id"]] = {"method": exptl[0].get("method"), "resolution": res[0],
                                 "nonpolymer_entity_count": info.get("nonpolymer_entity_count"),
                                 "branched_entity_count": info.get("branched_entity_count"),
                                 "auth_asym_ids": chains}
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target-n", type=int, default=1000)
    p.add_argument("--overfetch", type=int, default=1500)
    p.add_argument("--out", type=Path, default=ROOT / "reports/corpus-pretrain/candidates.json")
    a = p.parse_args(argv)
    manifest = build_manifest(rcsb_search, rcsb_meta, a.target_n, a.overfetch)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"candidates": len(manifest["candidates"]), "out": str(a.out)}))
    return manifest


if __name__ == "__main__":
    main(sys.argv[1:])

__all__ = ["QUERY", "accepts", "build_manifest", "rcsb_search", "rcsb_meta", "main"]
