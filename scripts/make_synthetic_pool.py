"""Write a SYNTHETIC placeholder epitope pool for an M3a smoke run.

Boundary: this pool is synthetic and exists only to drive the M3a structural
stack end to end. Its sequences are placeholder single-residue runs over
RESIDUE_ALPHABET, its ranks and scores are arbitrary numbers, and it carries
no patient, cohort, or immunogenicity meaning. Nothing in it is a scientific
input. The file labels itself via provenance.origin == "synthetic".

Run with: PYTHONPATH=src python scripts/make_synthetic_pool.py OUTPUT_PATH
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from antigenify_surface.neoantigen.export import export_patient_pool
from antigenify_surface.scaffold.residues import RESIDUE_ALPHABET

PATIENT_ID = "SYNTHETIC-SMOKE-01"
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "scaffold.json"
# Brief floor: never fewer than five records, even if the config shrinks.
MIN_RECORDS = 5
# Distinct single-residue runs are obviously placeholders; W, Y, F, H, K first
# to mirror the style of the layout test fixtures.
_RESIDUE_ORDER = "WYFHK" + "".join(r for r in RESIDUE_ALPHABET if r not in "WYFHK")
EPITOPE_LENGTH = 9


def build_records(count: int) -> list[dict[str, Any]]:
    if count > len(_RESIDUE_ORDER):
        raise ValueError(f"cannot make {count} distinct placeholders from {len(_RESIDUE_ORDER)} residues")
    records = []
    for index in range(count):
        # Round to keep the JSON free of float noise such as 0.30000000000000004.
        rank = round(0.1 * (index + 1), 10)
        records.append({
            "patient_id": PATIENT_ID,
            "sequence": _RESIDUE_ORDER[index] * EPITOPE_LENGTH,
            "length": EPITOPE_LENGTH,
            "start": 0,
            # plan_layout reads these two unconditionally (scaffold/layout.py:126-127);
            # placeholders matching the SYNTHETIC- prefix so the labelling stays obvious.
            "gene": "SYNTH",
            "hgvsp": f"p.SYNTH-{index + 1}",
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

    # Read the config so the pool always covers the configured payload size.
    n_epitopes = json.loads(CONFIG_PATH.read_text())["n_epitopes"]
    provenance = {
        "origin": "synthetic",
        "purpose": "M3a smoke run",
        "generator": "scripts/make_synthetic_pool.py",
        "seed": 42,
        "note": "placeholder sequences over RESIDUE_ALPHABET; no patient or immunogenicity meaning",
    }
    export_patient_pool(args.output, PATIENT_ID, build_records(max(n_epitopes, MIN_RECORDS)), provenance)


if __name__ == "__main__":
    main()
