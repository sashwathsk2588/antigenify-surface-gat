"""Self-consistency refolding behind an injected callable.

scRMSD compares the ESMFold structure of the *designed sequence* to the backbone
that sequence was designed for. It says whether the design refolds to its intended
backbone and nothing else: it is not evidence of expression, of MHC presentation,
or of any epitope adopting a particular structure.

The real ESMFold adapter is added in a later task and is exercised only by the
gated integration test.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .geometry import aligned_rmsd, ca_coordinates

Folder = Callable[[str], dict[str, Any]]

# pLDDT lands in the B-factor field, columns 61-66 (0-based [60:66]), so a record
# shorter than 66 chars cannot hold one.
_BFACTOR_END = 66


def mean_plddt(pdb_text: str) -> float:
    """Mean CA B-factor, which is where ESMFold writes pLDDT (0-100)."""

    values = []
    for line in pdb_text.splitlines():
        if not (line[:6].strip() == "ATOM" and line[12:16].strip() == "CA"):
            continue
        # ca_coordinates only guards to column 54; a record truncated between 54
        # and 66 would otherwise die in float() with an empty string.
        if len(line) < _BFACTOR_END:
            raise ValueError(
                f"ATOM record too short to hold a B-factor ({len(line)} chars, "
                f"need {_BFACTOR_END}): {line!r}"
            )
        values.append(float(line[60:66]))
    if not values:
        raise ValueError("no CA atoms found in PDB text")
    return sum(values) / len(values)


def refold(sequence: str, backbone_ca: np.ndarray, folder: Folder) -> dict[str, Any]:
    """Refold a designed sequence and score self-consistency against its backbone."""

    row = folder(sequence)
    # The folder is an out-of-process GPU adapter, so validate its output at the
    # boundary rather than surfacing a bare KeyError downstream.
    if "pdb_text" not in row:
        raise ValueError("folder returned no 'pdb_text'")
    refolded_ca = ca_coordinates(row["pdb_text"])
    if refolded_ca.shape[0] != backbone_ca.shape[0]:
        raise ValueError(
            f"folder refolded {refolded_ca.shape[0]} residues, backbone has "
            f"{backbone_ca.shape[0]}"
        )
    # ESMFold can return non-finite coordinates for a hard sequence. Left alone
    # those reach aligned_rmsd's SVD as a cryptic LinAlgError; raise a clear error
    # at the boundary so the pipeline (Task 10) records a per-design refold failure
    # instead of aborting the patient's batch.
    if not np.isfinite(refolded_ca).all():
        raise ValueError("folder returned non-finite coordinates")
    return {
        "scrmsd": aligned_rmsd(refolded_ca, backbone_ca),
        "plddt": row.get("plddt"),
        "refolded_pdb": row["pdb_text"],
    }


__all__ = ["Folder", "mean_plddt", "refold"]
