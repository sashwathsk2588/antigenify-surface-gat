# src/antigenify_surface/nanoparticle/source.py
"""Load an M3a `scaffold-v1` export and the backbone geometry it references.

M4's input is a file, which is what keeps the milestone boundary clean. Every
precondition is checked here, before any GPU work: a problem found now costs
nothing, and the same problem found after a design run costs an allocation.

Two things about the export are easy to get wrong:

- `backbone_pdb` is a RELATIVE PATH, not PDB text, and it is None when M3a ran
  without `pdb_dir` (scaffold/pipeline.py:78,84). Gate 3 then has no reference
  geometry, so that case is refused here with the remedy named.
- the export's `layout` is a `layout_summary`: length, n_epitopes, flank and
  segments only. The position sets `graft_construct` needs are reconstructed
  from the segments below.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..scaffold.export import SCHEMA_VERSION as SCAFFOLD_SCHEMA_VERSION
from .config import NanoparticleConfig


def _read_document(path: Path) -> tuple[dict[str, Any], bytes]:
    if not path.exists():
        raise ValueError(f"M3a export not found: {path}")
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ValueError(f"cannot read M3a export {path}: {error}") from error
    try:
        return json.loads(raw), raw
    except json.JSONDecodeError as error:
        raise ValueError(
            f"M3a export {path} is not valid JSON ({error}); it may have been "
            "written by an interrupted run. Re-export from M3a."
        ) from error


def _required(document: dict[str, Any], key: str, path: Path) -> Any:
    if key not in document:
        raise ValueError(f"M3a export {path} is missing the {key!r} key")
    return document[key]


def _pool_sha256(provenance: dict[str, Any]) -> str:
    """The M2 pool hash. M3a nests it at epitope_pool.sha256; a flat key is
    accepted too so hand-built exports still load."""
    nested = provenance.get("epitope_pool")
    if isinstance(nested, dict) and nested.get("sha256"):
        return str(nested["sha256"])
    return str(provenance.get("pool_sha256", ""))


def _rebuild_layout(summary: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct plan_layout's full shape from an exported layout_summary."""
    length = summary["length"]
    epitope_positions: list[int] = []
    flank_positions: list[int] = []
    for segment in summary["segments"]:
        epitope_positions.extend(
            range(segment["epitope_start"], segment["epitope_end"])
        )
        if "cassette_start" in segment and "cassette_end" in segment:
            flank_positions.extend(
                range(segment["cassette_start"], segment["epitope_start"])
            )
            flank_positions.extend(
                range(segment["epitope_end"], segment["cassette_end"])
            )
    fixed = frozenset(epitope_positions) | frozenset(flank_positions)
    return {
        **summary,
        "fixed_sequence": fixed,
        "epitope_positions": tuple(epitope_positions),
        "flank_positions": tuple(flank_positions),
        "designable_positions": tuple(
            index for index in range(length) if index not in fixed
        ),
    }


def load_scaffold_export(
    export_path: Path, pdb_root: Path, config: NanoparticleConfig
) -> dict[str, Any]:
    """Read accepted designs plus their reference backbones, fully validated."""

    export_path = Path(export_path)
    pdb_root = Path(pdb_root).resolve()
    document, raw = _read_document(export_path)

    found = _required(document, "schema_version", export_path)
    if found != SCAFFOLD_SCHEMA_VERSION:
        raise ValueError(
            f"M3a export schema_version {found!r} != expected "
            f"{SCAFFOLD_SCHEMA_VERSION!r}"
        )
    patient_id = _required(document, "patient_id", export_path)
    summary = _required(document, "layout", export_path)
    provenance = _required(document, "provenance", export_path)

    accepted = [
        design
        for design in _required(document, "designs", export_path)
        if design.get("accepted")
    ]
    # scRMSD ascending: the best-refolding designs are the ones worth spending a
    # fusion run on. A missing value sorts last so a malformed record cannot win.
    accepted.sort(
        key=lambda design: (design.get("scrmsd") is None, design.get("scrmsd") or 0.0)
    )
    selected = accepted[: config.max_designs]

    for design in selected:
        sequence = design["sequence"]
        if len(sequence) != summary["length"]:
            raise ValueError(
                f"M3a export {export_path} declares layout length "
                f"{summary['length']} but design "
                f"{design['backbone_id']}/{design['design_index']} is a sequence "
                f"of {len(sequence)} residues"
            )
        reference = design.get("backbone_pdb")
        if not reference:
            raise ValueError(
                f"design {design['backbone_id']}/{design['design_index']} has no "
                "backbone_pdb reference, so there is no geometry for the fold "
                "gate to measure against; re-run M3a with pdb_dir set so the "
                "backbones are written out."
            )
        candidate = (pdb_root / reference).resolve()
        if not candidate.is_relative_to(pdb_root):
            raise ValueError(
                f"backbone reference {reference!r} resolves outside the PDB root "
                f"{pdb_root}"
            )
        if not candidate.is_file():
            raise ValueError(
                f"backbone file not found: {candidate} (referenced as "
                f"{reference!r}). Point pdb_root at the directory M3a's pdb_dir "
                "wrote into."
            )
        design["backbone_pdb_text"] = candidate.read_text()

    return {
        "patient_id": patient_id,
        "export_sha256": hashlib.sha256(raw).hexdigest(),
        "pool_sha256": _pool_sha256(provenance),
        "layout": _rebuild_layout(summary),
        "designs": selected,
        "provenance": provenance,
    }


__all__ = ["load_scaffold_export"]
