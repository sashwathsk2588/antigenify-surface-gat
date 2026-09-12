"""Construct mutant and paired wild-type MHC-I peptide windows for a variant."""

from __future__ import annotations

from typing import Any

DEFAULT_LENGTHS = (8, 9, 10, 11)


def build_peptides(
    variant: dict[str, Any],
    proteome: dict[str, str],
    lengths: tuple[int, ...] = DEFAULT_LENGTHS,
) -> dict[str, list[dict[str, Any]]]:
    """Return {'mutant': [...], 'wildtype': [...]} peptide windows spanning the mutation.

    Windows are every substring of each length in *lengths* that lies fully within
    the protein and includes the mutated position. Raises if the transcript is
    absent or the reference residue disagrees with the MAF annotation.
    """

    protein = proteome[variant["transcript"]]  # KeyError if transcript missing
    m = variant["protein_position"] - 1
    if m < 0 or m >= len(protein):
        raise ValueError(
            f"protein position {variant['protein_position']} outside transcript "
            f"{variant['transcript']} of length {len(protein)}"
        )
    if protein[m] != variant["ref_aa"]:
        raise ValueError(
            f"reference residue mismatch at {variant['transcript']}:"
            f"{variant['protein_position']} expected {variant['ref_aa']} got {protein[m]}"
        )

    mutant_protein = protein[:m] + variant["alt_aa"] + protein[m + 1 :]

    mutant: list[dict[str, Any]] = []
    wildtype: list[dict[str, Any]] = []
    for length in lengths:
        # window [start, start+length) must satisfy start <= m <= start+length-1
        # and 0 <= start <= len(protein) - length
        low = max(0, m - length + 1)
        high = min(m, len(protein) - length)
        for start in range(low, high + 1):
            mutant.append(
                {
                    "sequence": mutant_protein[start : start + length],
                    "length": length,
                    "start": start,
                    "is_mutant": True,
                    "variant": variant,
                }
            )
            wildtype.append(
                {
                    "sequence": protein[start : start + length],
                    "length": length,
                    "start": start,
                    "is_mutant": False,
                    "variant": variant,
                }
            )
    return {"mutant": mutant, "wildtype": wildtype}


__all__ = ["DEFAULT_LENGTHS", "build_peptides"]
