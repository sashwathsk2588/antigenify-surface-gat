"""Load and validate a subunit definition before any expensive work runs.

Every refusal here costs nothing; the same problem found after a GPU design run
costs an allocation. Validation is therefore total and happens at load.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..scaffold.design import residue_letters
from .config import SubunitSpec


@dataclass(frozen=True)
class LoadedSubunit:
    """A validated subunit: its sequence, geometry, interface and operators."""

    sequence: str
    # Chain-filtered ATOM records only, not the file as read: MODEL/TER/REMARK
    # and HETATM lines are gone, so this is not a faithful copy to write back.
    pdb_text: str
    residue_count: int
    interface_positions: tuple[int, ...]
    operators: tuple[np.ndarray, ...]


def _validated_operators(raw: tuple) -> tuple[np.ndarray, ...]:
    operators: list[np.ndarray] = []
    saw_identity = False
    for index, candidate in enumerate(raw):
        matrix = np.asarray(candidate, dtype=float)
        if matrix.shape != (3, 3):
            raise ValueError(
                f"symmetry operator {index} must be 3x3, got shape {matrix.shape}"
            )
        # A proper rotation preserves distances and handedness. A reflection or a
        # skew would silently deform the expanded particle, so every clash
        # measurement taken from it would be meaningless rather than merely wrong.
        orthogonal = np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-6)
        if not orthogonal or not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6):
            raise ValueError(
                f"symmetry operator {index} is not a proper rotation "
                "(must be orthogonal with determinant +1)"
            )
        if np.allclose(matrix, np.eye(3), atol=1e-6):
            saw_identity = True
        operators.append(matrix)
    if not operators:
        raise ValueError("a subunit needs at least one symmetry operator")
    if not saw_identity:
        raise ValueError(
            "symmetry operators must include the identity, or the subunit is "
            "absent from its own expanded particle"
        )
    return tuple(operators)


def _chain_atom_text(pdb_text: str, chain: str, path: Path) -> str:
    """Keep only ATOM records of `chain` (PDB column 22, 0-based index 21).

    Done here, not in `residue_letters`, which is shared M3a code. HETATM is
    dropped so a calcium ion (atom name "CA") is never read as a residue.
    """

    lines = pdb_text.splitlines()
    # Checked on the original text: the ATOM filter below discards MODEL/ENDMDL,
    # which would let a trajectory load as one structure of concatenated length
    # and also blind the later ca_coordinates guard. Refuse rather than pick a
    # frame, since choosing one silently is the same class of error.
    if sum(1 for line in lines if line[:6].strip() == "MODEL") > 1:
        raise ValueError(
            f"subunit structure {path} holds multiple MODEL records; a "
            "single-state structure is required, not a trajectory"
        )
    atoms = [line for line in lines if line[:6].strip() == "ATOM"]
    kept = [line for line in atoms if line[21:22] == chain]
    if atoms and not kept:
        found = ", ".join(sorted({line[21:22] for line in atoms}))
        raise ValueError(
            f"subunit structure {path} has no ATOM records for chain {chain!r}; "
            f"found chains: {found}"
        )
    return "\n".join(kept) + "\n" if kept else ""


def load_subunit(spec: SubunitSpec) -> LoadedSubunit:
    """Read the structure, derive its sequence, and validate every field."""

    path = Path(spec.structure_path)
    if not path.exists():
        raise ValueError(
            f"subunit structure not found: {path}. Stage the subunit coordinates "
            "and point SubunitSpec.structure_path at them."
        )
    pdb_text = _chain_atom_text(path.read_text(), spec.chain, path)
    # residue_letters raises on a CA-free file but its message omits the path;
    # re-raise with the path so a misconfigured subunit is identifiable at load.
    try:
        sequence = residue_letters(pdb_text)
    except ValueError as error:
        raise ValueError(
            f"subunit structure {path} has no readable sequence: {error}"
        ) from error
    count = len(sequence)

    if not spec.interface_residues:
        raise ValueError(
            "a subunit needs at least one interface residue; without one there is "
            "nothing for the assembly-interface gate to check"
        )
    for index in spec.interface_residues:
        if not 0 <= index < count:
            raise ValueError(
                f"interface residue {index} is out of range for a subunit of "
                f"{count} residues"
            )

    return LoadedSubunit(
        sequence=sequence,
        pdb_text=pdb_text,
        residue_count=count,
        interface_positions=tuple(sorted(set(spec.interface_residues))),
        operators=_validated_operators(spec.operators),
    )


__all__ = ["LoadedSubunit", "load_subunit"]
