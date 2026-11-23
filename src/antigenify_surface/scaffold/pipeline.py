"""Chain the scaffold stages on injected adapters; produce designs and a ledger.

layout -> backbone -> design -> refold -> validate, for one patient. Every GPU
call happens through an injected callable, so this module is GPU-free and fully
unit-tested with the synthetic adapters in `fakes`.

All designs are returned, not just the accepted ones: the funnel counts are the
honest way to report per-patient designable yield.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .backbone import BackboneGenerator, generate_backbones
from .config import ScaffoldConfig
from .design import Designer, design_sequences
from ..geometry import ca_coordinates
from .layout import plan_layout, top_epitopes
from .refold import Folder, refold
from .validate import epitope_preservation, evaluate_design, flanks_preserved


def accepted_designs(designs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The designs that preserved their epitopes and refolded self-consistently."""

    return [design for design in designs if design["accepted"]]


def run_scaffold_generation(
    patient_id: str,
    epitopes: list[dict[str, Any]],
    config: ScaffoldConfig,
    generator: BackboneGenerator,
    designer: Designer,
    folder: Folder,
    provenance: dict[str, Any],
    pdb_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run one patient's scaffold generation; return (layout, designs, ledger)."""

    selected = top_epitopes(epitopes, config.n_epitopes)
    layout = plan_layout(selected, config)

    ledger: dict[str, Any] = {
        "patient_id": patient_id,
        "epitopes_available": len(epitopes),
        "epitopes_used": len(selected),
        "scaffold_length": layout["length"],
        "backbones_generated": 0,
        "sequences_designed": 0,
        "sequences_refolded": 0,
        # A folder that returns a degenerate structure fails one design, not the
        # batch; counted here so sequences_designed == sequences_refolded +
        # refold_failures always holds.
        "refold_failures": 0,
        # Counted apart: an altered epitope is a hard failure of the immutability
        # guarantee, while a high scRMSD is an ordinary designability outcome.
        "epitope_preservation_failures": 0,
        "self_consistency_passes": 0,
        "designs_accepted": 0,
    }

    patient_dir = None
    if pdb_dir is not None:
        patient_dir = Path(pdb_dir) / patient_id
        patient_dir.mkdir(parents=True, exist_ok=True)

    backbones = generate_backbones(
        layout["length"], config.samples_per_length, config.backbone_seed, generator
    )
    ledger["backbones_generated"] = len(backbones)

    designs: list[dict[str, Any]] = []
    for backbone in backbones:
        backbone_ca = ca_coordinates(backbone["pdb_text"])
        backbone_reference = None
        if patient_dir is not None:
            # The unstamped backbone: stamping changes residue names only, and this
            # is the geometry scRMSD is measured against.
            name = f"{backbone['backbone_id']}.pdb"
            (patient_dir / name).write_text(backbone["pdb_text"])
            backbone_reference = f"{patient_id}/{name}"

        for design in design_sequences(backbone, layout, config, designer):
            ledger["sequences_designed"] += 1
            try:
                scored = refold(design["sequence"], backbone_ca, folder)
            except ValueError as error:
                # A degenerate refold (non-finite coordinates, wrong length) must
                # fail this one design, not abort the patient's batch. Record it as
                # a non-accepted refold failure — with scrmsd None, not inf, so the
                # export never carries a non-finite number — so the funnel still
                # reconciles. Epitope preservation is independent of refolding, so
                # it is still reported.
                preservation = epitope_preservation(design["sequence"], layout)
                record = {
                    **design,
                    "patient_id": patient_id,
                    "scrmsd": None,
                    "plddt": None,
                    "epitopes_preserved": preservation["preserved"],
                    "epitope_violations": preservation["violations"],
                    "flanks_preserved": flanks_preserved(design["sequence"], layout),
                    "self_consistent": False,
                    "accepted": False,
                    "refold_error": str(error),
                    "backbone_pdb": backbone_reference,
                    "refolded_pdb": None,
                }
                ledger["refold_failures"] += 1
                if not record["epitopes_preserved"]:
                    ledger["epitope_preservation_failures"] += 1
                designs.append(record)
                continue
            ledger["sequences_refolded"] += 1

            refold_reference = None
            if patient_dir is not None:
                name = f"{backbone['backbone_id']}_d{design['design_index']}.pdb"
                (patient_dir / name).write_text(scored["refolded_pdb"])
                refold_reference = f"{patient_id}/{name}"

            record = evaluate_design(
                design, scored["scrmsd"], layout, config.scrmsd_threshold
            )
            record.update(
                patient_id=patient_id,
                plddt=scored["plddt"],
                backbone_pdb=backbone_reference,
                refolded_pdb=refold_reference,
            )
            if not record["epitopes_preserved"]:
                ledger["epitope_preservation_failures"] += 1
            if record["self_consistent"]:
                ledger["self_consistency_passes"] += 1
            if record["accepted"]:
                ledger["designs_accepted"] += 1
            designs.append(record)

    ledger["provenance"] = provenance
    return layout, designs, ledger


__all__ = ["accepted_designs", "run_scaffold_generation"]
