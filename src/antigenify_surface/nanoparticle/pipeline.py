"""Wire the M4 funnel and keep a reconciling ledger.

Gates 1 and 2 are machinery checks: if ProteinMPNN did not honour the fixed
positions, that is a wiring or tool fault and the run raises. Gates 3 and 4 are
design outcomes: a construct fails them, is not accepted, and the batch goes on.

The all-refolds-failed guard exists because an adapter failure must never be
reported as a zero-yield design result. M3a shipped that bug once.
"""

from __future__ import annotations

from typing import Any

from ..scaffold.geometry import ca_coordinates
from .config import NanoparticleConfig
from .graft import graft_construct
from .redesign import redesign_construct
from .subunit import LoadedSubunit
from .validate import (
    epitopes_intact, fold_agreement, interface_intact, particle_geometry,
)


def _new_ledger(patient_id: str) -> dict[str, Any]:
    return {
        "patient_id": patient_id,
        "scaffold_designs_used": 0,
        "constructs_designed": 0,
        "constructs_refolded": 0,
        "refold_failures": 0,
        # Counted apart: these mean the machinery is wrong, not that the design
        # is poor.
        "epitope_failures": 0,
        "interface_failures": 0,
        "fold_gate_failures": 0,
        "clash_failures": 0,
        "constructs_accepted": 0,
    }


def run_nanoparticle_generation(
    source: dict[str, Any],
    subunit: LoadedSubunit,
    config: NanoparticleConfig,
    designer: Any,
    folder: Any,
    provenance: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one patient's fusion-construct generation."""

    patient_id = source["patient_id"]
    ledger = _new_ledger(patient_id)
    constructs: list[dict[str, Any]] = []
    refold_errors: list[str] = []

    for design in source["designs"]:
        ledger["scaffold_designs_used"] += 1
        built = graft_construct(
            source["layout"], design["sequence"], design["backbone_pdb_text"],
            subunit, config,
        )
        for row in redesign_construct(built, designer, config):
            ledger["constructs_designed"] += 1
            sequence = row["sequence"]

            epitopes = epitopes_intact(sequence, built["layout"])
            if not epitopes["preserved"]:
                ledger["epitope_failures"] += 1
                raise RuntimeError(
                    f"construct {design['backbone_id']}/{row['design_index']} "
                    "altered an epitope; the designer did not honour the fixed "
                    f"positions: {epitopes['violations'][0]}"
                )
            interface = interface_intact(
                sequence, built["interface_positions"], subunit,
                built["subunit_slice"][0],
            )
            if not interface["preserved"]:
                ledger["interface_failures"] += 1
                raise RuntimeError(
                    f"construct {design['backbone_id']}/{row['design_index']} "
                    "altered the assembly interface; the designer did not honour "
                    f"the fixed positions: {interface['violations'][0]}"
                )

            record: dict[str, Any] = {
                "patient_id": patient_id,
                "backbone_id": design["backbone_id"],
                "design_index": row["design_index"],
                "sequence": sequence,
                "epitopes_preserved": True,
                "interface_preserved": True,
                "scaffold_scrmsd": None,
                "subunit_scrmsd": None,
                "clash_count": None,
                "plddt": None,
                "accepted": False,
            }

            try:
                refolded = folder(sequence)
            except Exception as error:  # adapter boundary
                ledger["refold_failures"] += 1
                record["refold_error"] = f"{type(error).__name__}: {error}"
                refold_errors.append(record["refold_error"])
                constructs.append(record)
                continue

            ledger["constructs_refolded"] += 1
            fold = fold_agreement(
                refolded["pdb_text"], design["backbone_pdb_text"],
                subunit.pdb_text, built["scaffold_slice"],
                built["subunit_slice"], config,
            )
            record["scaffold_scrmsd"] = fold["scaffold_scrmsd"]
            record["subunit_scrmsd"] = fold["subunit_scrmsd"]
            record["plddt"] = refolded.get("plddt")
            if not fold["passed"]:
                ledger["fold_gate_failures"] += 1
                constructs.append(record)
                continue

            geometry = particle_geometry(
                ca_coordinates(refolded["pdb_text"]), subunit.operators,
                built["layout"]["epitope_positions"], config,
                subunit_reference_ca=ca_coordinates(subunit.pdb_text),
                subunit_slice=built["subunit_slice"],
            )
            record["clash_count"] = geometry["clash_count"]
            record["epitope_accessibility"] = geometry["epitope_accessibility"]
            if not geometry["passed"]:
                ledger["clash_failures"] += 1
                constructs.append(record)
                continue

            record["accepted"] = True
            ledger["constructs_accepted"] += 1
            constructs.append(record)

    if constructs and ledger["constructs_refolded"] == 0:
        raise RuntimeError(
            f"every refold failed ({len(constructs)} constructs); this is an "
            "adapter or environment failure, not a designability outcome: "
            f"{refold_errors[0]}"
        )

    # An input with no accepted M3a designs is the common real case, so it must
    # report cleanly: a rate over zero constructs is undefined, not 0.0, and
    # writing 0.0 would read as "everything failed" rather than "nothing ran".
    ledger["constructs_total"] = len(constructs)
    ledger["acceptance_rate"] = (
        ledger["constructs_accepted"] / len(constructs) if constructs else None
    )
    ledger["provenance"] = provenance
    return constructs, ledger


__all__ = ["run_nanoparticle_generation"]
