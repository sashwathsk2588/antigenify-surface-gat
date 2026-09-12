"""Select neoepitopes by presentation rank, agretopicity, and proteome self-filter."""

from __future__ import annotations

from typing import Any

from .presentation import best_allele


def proteome_contains(peptide: str, proteome: dict[str, str]) -> bool:
    """True if *peptide* occurs as an exact substring of any reference protein."""

    return any(peptide in sequence for sequence in proteome.values())


def _pair_key(peptide: dict[str, Any]) -> tuple[Any, ...]:
    """Identity that pairs a mutant window to its own variant's wild-type window.

    Keying on (start, length) alone collides when a patient has two variants that
    produce windows at the same offset (routine for real cohorts), which would pair
    a mutant against an unrelated variant's wild type. Include the variant identity.
    """

    v = peptide["variant"]
    return (v["transcript"], v["protein_position"], v["ref_aa"], v["alt_aa"],
            peptide["start"], peptide["length"])


def select_epitopes(
    patient_id: str,
    mutant: list[dict[str, Any]],
    wildtype: list[dict[str, Any]],
    alleles: list[str],
    scored: dict[tuple[str, str], dict[str, float]],
    proteome: dict[str, str],
    rank_threshold: float = 2.0,
) -> list[dict[str, Any]]:
    """Return selected epitopes for one patient, ranked best-presentation first."""

    wt_by_key = {_pair_key(w): w for w in wildtype}
    selected: list[dict[str, Any]] = []
    for mut in mutant:
        try:
            allele, record = best_allele(mut["sequence"], alleles, scored)
        except KeyError:
            continue
        if record["rank"] > rank_threshold:
            continue
        wt = wt_by_key.get(_pair_key(mut))
        if wt is None:
            continue
        try:
            _, wt_record = best_allele(wt["sequence"], alleles, scored)
        except KeyError:
            continue
        if not record["rank"] < wt_record["rank"]:
            continue
        if proteome_contains(mut["sequence"], proteome):
            continue
        variant = mut["variant"]
        selected.append(
            {
                "patient_id": patient_id,
                "sequence": mut["sequence"],
                "length": mut["length"],
                "start": mut["start"],
                "gene": variant["gene"],
                "transcript": variant["transcript"],
                "protein_position": variant["protein_position"],
                "hgvsp": variant["hgvsp"],
                "vaf": variant["vaf"],
                "best_allele": allele,
                "score": record["score"],
                "rank": record["rank"],
                "wt_sequence": wt["sequence"],
                "wt_rank": wt_record["rank"],
                "agretopicity": wt_record["rank"] - record["rank"],
            }
        )
    selected.sort(key=lambda item: item["rank"])
    return selected


__all__ = ["proteome_contains", "select_epitopes"]
