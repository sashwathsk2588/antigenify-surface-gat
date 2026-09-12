"""Chain the neoantigen stages on frozen inputs; produce pools and a ledger."""

from __future__ import annotations

from typing import Any

from .hla import join_hla
from .peptides import DEFAULT_LENGTHS, build_peptides
from .presentation import predict_presentation
from .selection import select_epitopes


def run_selection(
    variants: list[dict[str, Any]],
    proteome: dict[str, str],
    hla_table: dict[str, list[str]],
    predictor,
    provenance: dict[str, Any],
    lengths: tuple[int, ...] = DEFAULT_LENGTHS,
    rank_threshold: float = 2.0,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Run the pipeline; return (per-patient pools, counts/exclusion ledger)."""

    grouped, excluded = join_hla(variants, hla_table)
    ledger: dict[str, Any] = {
        "variants_in": len(variants),
        "patients_excluded": len(excluded),
        "exclusions": excluded,
        # Reference-residue desync (annotation vs proteome) and missing-transcript
        # (proteome/MAF release coverage gap) are distinct problems, counted apart.
        "variants_rejected_reference_mismatch": 0,
        "variants_rejected_missing_transcript": 0,
        "peptides_built": 0,
        "peptides_scored": 0,
        "epitopes_selected": 0,
        "patients_selected": 0,
    }

    pools: dict[str, list[dict[str, Any]]] = {}
    for patient, payload in grouped.items():
        alleles = payload["alleles"]
        patient_mutant: list[dict[str, Any]] = []
        patient_wildtype: list[dict[str, Any]] = []
        for variant in payload["variants"]:
            try:
                built = build_peptides(variant, proteome, lengths=lengths)
            except KeyError:
                ledger["variants_rejected_missing_transcript"] += 1
                continue
            except ValueError:
                ledger["variants_rejected_reference_mismatch"] += 1
                continue
            patient_mutant.extend(built["mutant"])
            patient_wildtype.extend(built["wildtype"])

        ledger["peptides_built"] += len(patient_mutant)
        if not patient_mutant:
            continue

        peptide_sequences = sorted(
            {p["sequence"] for p in patient_mutant} | {p["sequence"] for p in patient_wildtype}
        )
        scored = predict_presentation(peptide_sequences, alleles, predictor)
        ledger["peptides_scored"] += len(peptide_sequences)
        selected = select_epitopes(
            patient, patient_mutant, patient_wildtype, alleles, scored, proteome,
            rank_threshold=rank_threshold,
        )
        if selected:
            pools[patient] = selected
            ledger["epitopes_selected"] += len(selected)
            ledger["patients_selected"] += 1

    ledger["provenance"] = provenance
    return pools, ledger


__all__ = ["run_selection"]
