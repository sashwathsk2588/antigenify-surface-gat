"""Versioned export of one patient's fusion constructs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..scaffold.layout import layout_summary

SCHEMA_VERSION = "nanoparticle-v1"


def export_patient_constructs(
    path: Path,
    patient_id: str,
    constructs: list[dict[str, Any]],
    layout: dict[str, Any],
    provenance: dict[str, Any],
) -> None:
    """Write constructs as versioned JSON with provenance."""

    for construct in constructs:
        if construct["patient_id"] != patient_id:
            raise ValueError(
                f"construct patient {construct['patient_id']!r} != export "
                f"patient {patient_id!r}"
            )
        # Defence in depth: the pipeline refuses to accept a construct whose
        # epitopes or interface were altered, so these can only fire if a caller
        # hand-built one.
        if construct["accepted"] and not construct["epitopes_preserved"]:
            raise ValueError(
                f"construct {construct['backbone_id']}/"
                f"{construct['design_index']} is marked accepted but its "
                "epitopes are not preserved"
            )
        if construct["accepted"] and not construct.get("interface_preserved", True):
            raise ValueError(
                f"construct {construct['backbone_id']}/"
                f"{construct['design_index']} is marked accepted but its "
                "assembly interface is not preserved"
            )
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("provenance must be a non-empty dict")

    accepted_count = sum(1 for c in constructs if c["accepted"])
    document = {
        "schema_version": SCHEMA_VERSION,
        "patient_id": patient_id,
        "construct_count": len(constructs),
        "accepted_count": accepted_count,
        # Null, not 0.0, when there are no constructs: the rate is undefined.
        "acceptance_rate": accepted_count / len(constructs) if constructs else None,
        "scaffold_layout": layout_summary(layout),
        "constructs": constructs,
        "provenance": provenance,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")


__all__ = ["SCHEMA_VERSION", "export_patient_constructs"]
