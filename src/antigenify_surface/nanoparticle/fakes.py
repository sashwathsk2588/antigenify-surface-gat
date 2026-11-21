"""Synthetic stand-ins so the whole M4 funnel is testable with no GPU.

These are not models. They produce well-formed inputs of the right shape so the
pure logic and the wiring can be exercised; nothing they return means anything.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..scaffold.design import residue_letters
from .config import SubunitSpec
from .graft import _ca_pdb
from .subunit import LoadedSubunit, load_subunit

# Identity plus the two 120-degree rotations about z.
_C3 = (
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    [[-0.5, -0.8660254037844387, 0.0], [0.8660254037844387, -0.5, 0.0], [0.0, 0.0, 1.0]],
    [[-0.5, 0.8660254037844387, 0.0], [-0.8660254037844387, -0.5, 0.0], [0.0, 0.0, 1.0]],
)

_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def fake_subunit(
    directory: Path,
    residues: str = "AGSVAGSVAG",
    interface: tuple[int, ...] = (0, 1),
    radius: float = 60.0,
) -> LoadedSubunit:
    """A small synthetic subunit placed off-axis so C3 copies do not overlap."""
    count = len(residues)
    points = np.array([[radius + 3.8 * i, 0.0, 0.0] for i in range(count)])
    path = Path(directory) / "fake_subunit.pdb"
    path.write_text(_ca_pdb(points, residues))
    return load_subunit(
        SubunitSpec(
            structure_path=path,
            interface_residues=interface,
            operators=_C3,
            fusion_terminus="N",
            chain="A",
        )
    )


def fake_construct_designer(
    pdb_text: str, fixed: dict[str, list[int]], seq_per_sample: int, seed: int
) -> list[dict[str, Any]]:
    """Return sequences that honour every fixed position.

    Reads residue identities out of the construct PDB and varies only the
    designable positions, so a fake run exercises the gates truthfully: gates 1
    and 2 pass, exactly as a correctly-behaving ProteinMPNN would make them.
    """
    template = residue_letters(pdb_text)
    locked = {index - 1 for index in fixed.get("A", ())}
    rows = []
    for offset in range(seq_per_sample):
        letters = list(template)
        for position in range(len(letters)):
            if position not in locked:
                letters[position] = _ALPHABET[(position + offset + seed) % len(_ALPHABET)]
        rows.append({"sequence": "".join(letters)})
    return rows


def fake_particle_folder(sequence: str) -> dict[str, Any]:
    """Return a straight-chain 'refold' of the right length, plus a pLDDT."""
    points = np.array([[3.8 * i, 0.0, 0.0] for i in range(len(sequence))])
    return {"pdb_text": _ca_pdb(points, sequence), "plddt": 0.75}


__all__ = ["fake_construct_designer", "fake_particle_folder", "fake_subunit"]
