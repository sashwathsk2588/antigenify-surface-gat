"""Parse the MC3 MAF and normalize missense SNVs to variant dicts."""

from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd

_SUBSTITUTION = re.compile(r"^p\.([A-Z])(\d+)([A-Z])$")


def parse_protein_change(hgvsp_short: Any) -> tuple[str, int, str]:
    """Return (ref_aa, 1-based position, alt_aa) from a p.RposA substitution."""

    if not isinstance(hgvsp_short, str):
        raise ValueError(f"protein change must be a string, got {hgvsp_short!r}")
    match = _SUBSTITUTION.match(hgvsp_short)
    if match is None:
        raise ValueError(f"not a single-residue substitution: {hgvsp_short!r}")
    ref, position, alt = match.group(1), int(match.group(2)), match.group(3)
    return ref, position, alt


def patient_id(barcode: str) -> str:
    """TCGA patient id = first three hyphen fields of the sample barcode."""

    parts = str(barcode).split("-")
    if len(parts) < 3:
        raise ValueError(f"malformed TCGA barcode: {barcode!r}")
    return "-".join(parts[:3])


def _vaf(alt_count: Any, depth: Any) -> float:
    try:
        alt = float(alt_count)
        total = float(depth)
    except (TypeError, ValueError):
        return math.nan
    if total <= 0:
        return math.nan
    return alt / total


def missense_snv_variants(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Filter to missense SNVs and return normalized variant dicts."""

    selected = frame[
        (frame["Variant_Classification"] == "Missense_Mutation")
        & (frame["Variant_Type"] == "SNP")
    ]
    variants: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        ref, position, alt = parse_protein_change(row["HGVSp_Short"])
        variants.append(
            {
                "patient_id": patient_id(row["Tumor_Sample_Barcode"]),
                "gene": str(row["Hugo_Symbol"]),
                "transcript": str(row["Transcript_ID"]),
                "protein_position": position,
                "ref_aa": ref,
                "alt_aa": alt,
                "hgvsp": str(row["HGVSp_Short"]),
                "vaf": _vaf(row.get("t_alt_count"), row.get("t_depth")),
            }
        )
    return variants


__all__ = ["missense_snv_variants", "parse_protein_change", "patient_id"]
