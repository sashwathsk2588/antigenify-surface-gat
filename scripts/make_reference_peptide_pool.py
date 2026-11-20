"""Write an M3a input pool whose sequences are REAL published MHC-I peptides.

Why this exists: `make_synthetic_pool.py` emits single-residue runs
(`WWWWWWWWW`, `YYYYYYYYY`, ...). That is obviously a placeholder, but it also
pins 75 of the 200 scaffold residues to homopolymer tracts, which is a poor
input for a structural test -- the 2026-11-20 A40 run scored every one of its
80 designs between 15.5 and 25.7 A scRMSD against a 2.0 A threshold, with
ESMFold pLDDT of 33-48. This pool exists to vary the one input that was most
obviously unrealistic while holding everything else fixed, so the two runs can
be compared.

The sequences below are canonical, long-published HLA-A*02:01-restricted
9-mers from viral antigens, used here ONLY as amino-acid sequences with
realistic composition and anchor residues. Specifically:

- `NLVPMVATV`  human cytomegalovirus pp65 495-503
- `GILGFVFTL`  influenza A matrix protein M1 58-66
- `GLCTLVAML`  Epstein-Barr virus BMLF1 280-288
- `YLLEMLWRL`  Epstein-Barr virus LMP1 125-133
- `SLYNTVATL`  HIV-1 Gag p17 77-85

WHAT THIS POOL IS NOT. It is not M2 output: no MAF was read, no proteome was
joined, no HLA typing was applied and MHCflurry was never run. It is not
patient-derived and carries no patient, cohort or tumour meaning. The `vaf`,
`score` and `rank` fields are arbitrary numbers needed to satisfy the pool
schema and the layout's ranking, not measurements. Choosing well-characterised
peptides says nothing about whether a scaffold built around them would be
expressed, processed, presented or immunogenic, and nothing here should be read
as targeting the viruses they came from. The file labels itself via
`provenance.origin == "reference-peptides"`.

Lengths are deliberately all 9, matching `make_synthetic_pool.py`, so the
layout comes out at the same 200 residues and -- with the same
`backbone_seed` -- the same FrameDiff backbones. That is what makes a
comparison against the synthetic run a controlled one rather than two
unrelated runs.

Run with: PYTHONPATH=src python scripts/make_reference_peptide_pool.py OUTPUT_PATH
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from antigenify_surface.neoantigen.export import export_patient_pool
from antigenify_surface.scaffold.residues import RESIDUE_ALPHABET

PATIENT_ID = "REFERENCE-PEPTIDES-01"
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "scaffold.json"

# (sequence, source label). Order here is the rank order below; it carries no
# meaning beyond giving `plan_layout` a deterministic ranking to sort on.
PEPTIDES: list[tuple[str, str]] = [
    ("NLVPMVATV", "HCMV-pp65-495-503"),
    ("GILGFVFTL", "IAV-M1-58-66"),
    ("GLCTLVAML", "EBV-BMLF1-280-288"),
    ("YLLEMLWRL", "EBV-LMP1-125-133"),
    ("SLYNTVATL", "HIV1-Gag-p17-77-85"),
]


def build_records(count: int) -> list[dict[str, Any]]:
    if count > len(PEPTIDES):
        raise ValueError(
            f"need {count} peptides but only {len(PEPTIDES)} are listed; add more "
            "rather than repeating one, since duplicate cassettes would make the "
            "layout's epitope positions indistinguishable"
        )
    records = []
    for index, (sequence, source) in enumerate(PEPTIDES[:count]):
        unknown = set(sequence) - set(RESIDUE_ALPHABET)
        if unknown:
            raise ValueError(f"{source}: non-canonical residue(s) {sorted(unknown)}")
        rank = round(0.1 * (index + 1), 10)
        records.append({
            "patient_id": PATIENT_ID,
            "sequence": sequence,
            "length": len(sequence),
            "start": 0,
            # plan_layout reads gene and hgvsp unconditionally
            # (scaffold/layout.py:126-127). These name the published source of the
            # peptide; they are not variant annotations and no variant was called.
            "gene": source,
            "hgvsp": f"p.REF-{index + 1}",
            "vaf": 0.5,
            "best_allele": "HLA-A*02:01",
            "score": round(0.9 - 0.01 * rank, 10),
            "rank": rank,
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="path of the pool JSON to write")
    args = parser.parse_args()

    n_epitopes = json.loads(CONFIG_PATH.read_text())["n_epitopes"]
    provenance = {
        "origin": "reference-peptides",
        "purpose": "M3a structural run with realistic peptide composition",
        "generator": "scripts/make_reference_peptide_pool.py",
        "sources": [source for _, source in PEPTIDES[:n_epitopes]],
        "note": (
            "published HLA-A*02:01 9-mers used as sequence input only; NOT M2 output, "
            "not patient-derived, and no expression, processing, presentation or "
            "immunogenicity claim attaches to them or to any scaffold built from them. "
            "vaf/score/rank are arbitrary schema fillers, not measurements"
        ),
    }
    export_patient_pool(args.output, PATIENT_ID, build_records(n_epitopes), provenance)


if __name__ == "__main__":
    main()
