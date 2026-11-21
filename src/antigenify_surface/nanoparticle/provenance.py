"""Freeze every pinned input of one M4 run.

The record chains back: it carries the M3a export hash AND the epitope pool hash
that export derived from, so patient -> pool -> scaffold design -> particle
construct is auditable from a single record rather than by joining files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..scaffold.provenance import freeze_inputs
from .config import NanoparticleConfig

REQUIRED_INPUTS = ("proteinmpnn_weights", "subunit_structure")
REQUIRED_TOOL_VERSIONS = ("esmfold", "proteinmpnn")
_HEX_DIGITS = set("0123456789abcdefABCDEF")


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in _HEX_DIGITS for char in value)
    )


def freeze_nanoparticle_inputs(
    paths: dict[str, Path],
    versions: dict[str, str],
    config: NanoparticleConfig,
    patient_id: str,
    export_sha256: str,
    pool_sha256: str | None,
    tool_versions: dict[str, str],
) -> dict[str, Any]:
    """Record the hashes, versions and configuration of one M4 run."""

    missing = [name for name in REQUIRED_INPUTS if name not in paths]
    if missing:
        raise ValueError(f"missing required frozen inputs: {', '.join(missing)}")
    for label, digest in (
        ("export_sha256", export_sha256), ("pool_sha256", pool_sha256)
    ):
        # An absent pool hash is recorded as None, never as a placeholder digest.
        if label == "pool_sha256" and digest is None:
            continue
        if not _is_sha256(digest):
            raise ValueError(f"{label} must be a 64-character SHA-256 hex digest")
    missing_tools = [
        name for name in REQUIRED_TOOL_VERSIONS if not tool_versions.get(name)
    ]
    if missing_tools:
        raise ValueError(f"tool_versions must record: {', '.join(missing_tools)}")

    frozen = freeze_inputs(paths, versions)
    return {
        "created_utc": frozen["created_utc"],
        "inputs": frozen["inputs"],
        "patient_id": patient_id,
        "scaffold_export_sha256": export_sha256,
        "pool_sha256": pool_sha256,
        "config": config.as_dict(),
        "tool_versions": dict(tool_versions),
    }


__all__ = [
    "REQUIRED_INPUTS",
    "REQUIRED_TOOL_VERSIONS",
    "freeze_nanoparticle_inputs",
]
