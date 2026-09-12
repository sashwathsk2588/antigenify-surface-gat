"""Versioned per-patient neoepitope pool export with provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "neoantigen-v1"


def export_patient_pool(
    path: Path,
    patient_id: str,
    epitopes: list[dict[str, Any]],
    provenance: dict[str, Any],
) -> None:
    """Write one patient's ranked epitope pool as versioned JSON with provenance."""

    for epitope in epitopes:
        if epitope["patient_id"] != patient_id:
            raise ValueError(
                f"epitope patient {epitope['patient_id']!r} != pool patient {patient_id!r}"
            )
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("provenance must be a non-empty dict")
    document = {
        "schema_version": SCHEMA_VERSION,
        "patient_id": patient_id,
        "epitope_count": len(epitopes),
        "epitopes": epitopes,
        "provenance": provenance,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=True) + "\n")


__all__ = ["SCHEMA_VERSION", "export_patient_pool"]
