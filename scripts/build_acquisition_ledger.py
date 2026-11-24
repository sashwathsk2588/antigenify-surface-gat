"""Build a freeze-compatible acquisition ledger for the GBM candidate pool subset.

Boundary: turns reports/corpus-candidates/acquisition.json into a ledger that
scripts/freeze_corpus.py consumes (`files[]` + `selections{}`), restricted to the
subset the unchanged legacy `candidate_selection` accepts (chain-selection option (a)):
X-ray, 4-character PDB accession, single-character author chain, model 1.
Selection and ledger assembly are pure; network access is injected via `download_fn`.
The ledger records only what was fetched and hashed, nothing about the structures' biology.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # scripts in this repo run with src on the path
    sys.path.insert(0, str(ROOT / "src"))

from antigenify_surface.data.corpus import candidate_selection  # noqa: E402

RCSB_URL = "https://files.rcsb.org/download/{accession}.{ext}"
EXTENSIONS = ("pdb", "cif")


def _single_char_chains(candidate: dict[str, Any]) -> list[str]:
    return sorted(c for c in candidate.get("auth_asym_ids") or [] if isinstance(c, str) and len(c) == 1)


def select_subset(candidates: list[dict[str, Any]], per_antigen: int = 3) -> list[dict[str, Any]]:
    """Deterministic option-(a) subset: best-resolution X-ray entries per antigen gene."""
    kept: dict[str, dict[str, Any]] = {}
    for c in candidates:
        entry = c.get("entry_id") or ""
        chains = _single_char_chains(c)
        # freeze derives accession = filename[:-4], so it must be exactly 4 characters.
        if len(entry) != 4 or not str(c.get("method") or "").upper().startswith("X-RAY") or not chains:
            continue
        row = {"accession": entry, "auth_asym_id": "A" if "A" in chains else chains[0], "model": 1,
               "antigen_gene": c.get("antigen_gene"), "resolution": c.get("resolution")}
        prior = kept.get(entry)
        if prior is None or _order(row) < _order(prior):
            kept[entry] = row
    groups: dict[Any, list[dict[str, Any]]] = {}
    for row in kept.values():
        groups.setdefault(row["antigen_gene"], []).append(row)
    out: list[dict[str, Any]] = []
    for gene in sorted(groups, key=lambda g: (g is None, str(g))):
        out.extend(sorted(groups[gene], key=_order)[:per_antigen])
    return out


def _order(row: dict[str, Any]) -> tuple[bool, float, str]:
    res = row["resolution"]  # None sorts last
    return (res is None, res if res is not None else 0.0, row["accession"])


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_ledger(selections: list[dict[str, Any]], download_fn: Callable[[str, str], tuple[bytes, str]],
                 now_fn: Callable[[], str] = _now, out_dir: Path | None = None,
                 per_antigen: int | None = None) -> dict[str, Any]:
    """Fetch .pdb + .cif per selection, hash them, and assemble the ledger dict."""
    files: list[dict[str, str]] = []
    chosen: dict[str, dict[str, Any]] = {}
    skipped: list[dict[str, str]] = []
    coverage: dict[str, list[str]] = {}
    for sel in selections:
        acc = sel["accession"]
        try:
            fetched = {"pdb": download_fn(acc, "pdb")}
        except Exception as exc:  # freeze needs the legacy .pdb; skip the whole accession
            skipped.append({"accession": acc, "reason": f"no legacy PDB format ({type(exc).__name__}: {exc})"})
            continue
        try:
            fetched["cif"] = download_fn(acc, "cif")
        except Exception as exc:
            skipped.append({"accession": acc, "reason": f"mmCIF fetch failed ({type(exc).__name__}: {exc})"})
            continue
        for ext in EXTENSIONS:
            data, url = fetched[ext]
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"{acc}.{ext}").write_bytes(data)
            files.append({"file": f"{acc}.{ext}", "sha256": hashlib.sha256(data).hexdigest(),
                          "url": url, "local_write_time_utc": now_fn()})
        chosen[acc] = {"auth_asym_id": sel["auth_asym_id"], "model": sel["model"]}
        coverage.setdefault(str(sel["antigen_gene"]), []).append(acc)
    cap = f"; per-antigen cap {per_antigen}" if per_antigen is not None else ""
    return {
        "source": "GBM pool subset for strict preparation, derived from reports/corpus-candidates/acquisition.json",
        "selection_policy": "option (a): X-ray, 4-char PDB accession, single-character author chain, model 1" + cap,
        "files": files, "selections": chosen, "skipped": skipped, "antigen_coverage": coverage,
    }


def validate_ledger(ledger: dict[str, Any]) -> None:
    """The option-(a) proof: the unchanged legacy `candidate_selection` accepts every entry."""
    names = {e["file"] for e in ledger["files"]}
    assert len(ledger["files"]) == 2 * len(ledger["selections"]), "files != 2 x selections"
    for acc, sel in ledger["selections"].items():
        assert {f"{acc}.pdb", f"{acc}.cif"} <= names, f"{acc} missing pdb/cif entry"
        assert candidate_selection(ledger, acc) == (sel["auth_asym_id"], 1)


def rcsb_download(accession: str, ext: str) -> tuple[bytes, str]:
    url = RCSB_URL.format(accession=accession, ext=ext)
    req = urllib.request.Request(url, headers={"User-Agent": "corpus-ledger/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read(), url


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, default=ROOT / "reports/corpus-candidates/acquisition.json")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/corpus-gbm/sources")
    p.add_argument("--per-antigen", type=int, default=3)
    p.add_argument("--report-ledger", type=Path, default=ROOT / "reports/corpus-gbm/acquisition.json")
    a = p.parse_args(argv)

    candidates = json.loads(a.candidates.read_text())["candidates"]
    selections = select_subset(candidates, a.per_antigen)
    ledger = build_ledger(selections, rcsb_download, out_dir=a.out_dir, per_antigen=a.per_antigen)
    validate_ledger(ledger)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = a.out_dir / "acquisition.json"
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    a.report_ledger.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ledger_path, a.report_ledger)
    print(json.dumps({"accessions": len(ledger["selections"]), "files": len(ledger["files"]),
                      "skipped": len(ledger["skipped"]), "antigens_covered": len(ledger["antigen_coverage"])}))
    return ledger


if __name__ == "__main__":
    main()

__all__ = ["select_subset", "build_ledger", "validate_ledger", "rcsb_download", "main"]
