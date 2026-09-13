"""Freeze a scaffold run's inputs so the run is reproducible from the record alone.

Pins the FrameDiff weights, the ProteinMPNN model, the M2 pool, the tool versions,
the full config, and both sampling seeds. File hashing is M2's `freeze_inputs`,
reused rather than re-implemented.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..neoantigen.export import SCHEMA_VERSION as NEO_SCHEMA_VERSION
from ..neoantigen.manifest import freeze_inputs
from .config import ScaffoldConfig

REQUIRED_INPUTS = ("framediff_weights", "proteinmpnn_weights")
# ESMFold is version-recorded rather than hashed (its weights live in a torch hub
# cache with no stable local path — see the plan's Deviations note), so
# tool_versions is the ONLY provenance for the ESMFold model. Make it mandatory,
# so a record can never silently omit which checkpoint refolded the designs.
REQUIRED_TOOL_VERSIONS = ("esmfold",)

_HEX_DIGITS = set("0123456789abcdefABCDEF")


def freeze_scaffold_inputs(
    paths: dict[str, Path],
    versions: dict[str, str],
    config: ScaffoldConfig,
    patient_id: str,
    pool_sha256: str,
    tool_versions: dict[str, str],
) -> dict[str, Any]:
    """Record every pinned input of one scaffold-generation run."""

    missing = [name for name in REQUIRED_INPUTS if name not in paths]
    if missing:
        raise ValueError(f"missing required frozen inputs: {', '.join(missing)}")
    if not (
        isinstance(pool_sha256, str)
        and len(pool_sha256) == 64
        and all(char in _HEX_DIGITS for char in pool_sha256)
    ):
        raise ValueError("pool_sha256 must be a 64-character SHA-256 hex digest")
    frozen = freeze_inputs(paths, versions)
    # After the file hashes are in hand, the record's own completeness contract:
    # the tools that are version-recorded rather than hashed must be present.
    missing_tools = [name for name in REQUIRED_TOOL_VERSIONS if not tool_versions.get(name)]
    if missing_tools:
        raise ValueError(f"tool_versions must record: {', '.join(missing_tools)}")
    return {
        "created_utc": frozen["created_utc"],
        "inputs": frozen["inputs"],
        "epitope_pool": {
            "patient_id": patient_id,
            "schema_version": NEO_SCHEMA_VERSION,
            "sha256": pool_sha256,
        },
        "config": config.as_dict(),
        "seeds": {"backbone": config.backbone_seed, "design": config.design_seed},
        "tool_versions": dict(tool_versions),
    }


__all__ = ["REQUIRED_INPUTS", "REQUIRED_TOOL_VERSIONS", "freeze_scaffold_inputs"]
