"""Normalize HLA class-I alleles and join variants to per-patient alleles."""

from __future__ import annotations

import re
from typing import Any

_COLON = re.compile(r"^(?:HLA-)?([ABC])\*(\d{2}):(\d{2,})$")
_COMPACT = re.compile(r"^(?:HLA-)?([ABC])(\d{2})(\d{2})$")


def normalize_allele(raw: Any) -> str:
    """Return an allele as 'HLA-A*02:01'. Accepts A*02:01, HLA-A*02:01, A0201."""

    if not isinstance(raw, str) or not raw:
        raise ValueError(f"allele must be a non-empty string, got {raw!r}")
    text = raw.strip()
    match = _COLON.match(text) or _COMPACT.match(text)
    if match is None:
        raise ValueError(f"unrecognized HLA class-I allele: {raw!r}")
    gene, group, protein = match.group(1), match.group(2), match.group(3)
    return f"HLA-{gene}*{group}:{protein}"


def join_hla(
    variants: list[dict[str, Any]],
    hla_table: dict[str, list[str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Group variants by patient with normalized alleles; return (grouped, excluded)."""

    by_patient: dict[str, list[dict[str, Any]]] = {}
    for variant in variants:
        by_patient.setdefault(variant["patient_id"], []).append(variant)

    grouped: dict[str, dict[str, Any]] = {}
    excluded: dict[str, dict[str, Any]] = {}
    for patient, patient_variants in by_patient.items():
        raw_alleles = hla_table.get(patient)
        if not raw_alleles:
            excluded[patient] = {"reason": "no HLA typing", "variant_count": len(patient_variants)}
            continue
        alleles: list[str] = []
        for raw in raw_alleles:
            try:
                normalized = normalize_allele(raw)
            except ValueError:
                continue
            if normalized not in alleles:
                alleles.append(normalized)
        if not alleles:
            excluded[patient] = {"reason": "no usable HLA alleles", "variant_count": len(patient_variants)}
            continue
        grouped[patient] = {"alleles": alleles, "variants": patient_variants}
    return grouped, excluded


__all__ = ["join_hla", "normalize_allele"]
