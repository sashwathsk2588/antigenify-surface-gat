"""Versioned per-patient scaffold-design export with provenance.

Mirrors M2's pool export: schema version, patient key, counts, records, provenance.
The full funnel is written, not just the accepted designs, so the designable yield
can be reported honestly from the file alone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .layout import layout_summary

SCHEMA_VERSION = "scaffold-v1"


def export_patient_designs(
    path: Path,
    patient_id: str,
    designs: list[dict[str, Any]],
    layout: dict[str, Any],
    provenance: dict[str, Any],
) -> None:
    """Write one patient's designs as versioned JSON with provenance."""

    for design in designs:
        if design["patient_id"] != patient_id:
            raise ValueError(
                f"design patient {design['patient_id']!r} != export patient {patient_id!r}"
            )
        # Defence in depth: `validate` already refuses to accept a design whose
        # epitopes were altered, so this can only fire if a caller hand-built one.
        if design["accepted"] and not design["epitopes_preserved"]:
            raise ValueError(
                f"design {design['backbone_id']}/{design['design_index']} is marked "
                "accepted but its epitopes are not preserved"
            )
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("provenance must be a non-empty dict")
    document = {
        "schema_version": SCHEMA_VERSION,
        "patient_id": patient_id,
        "design_count": len(designs),
        "accepted_count": sum(1 for design in designs if design["accepted"]),
        "layout": layout_summary(layout),
        "designs": designs,
        "provenance": provenance,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=True matches M2's export, but a NaN/Infinity here would emit the
    # JS-only literals a strict JSON reader rejects. scrmsd cannot be non-finite
    # (Task 6's refold raises on non-finite coordinates before scoring) and plddt
    # is guarded at its source in mean_plddt, so no non-finite value reaches here.
    destination.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )


__all__ = ["SCHEMA_VERSION", "export_patient_designs"]
