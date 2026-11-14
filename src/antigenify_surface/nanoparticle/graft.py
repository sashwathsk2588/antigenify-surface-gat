"""Build a fusion construct from an M3a scaffold design and a subunit.

The construct backbone is formed by concatenation, not diffusion: M4 runs no
generative model, so M3a's declined motif-scaffolding decision stands.

The returned layout carries exactly the keys `scaffold.layout.plan_layout`
returns. That is deliberate: `scaffold.validate.epitope_preservation`,
`scaffold.validate.flanks_preserved` and `scaffold.design.fixed_positions` then
work on a construct with no changes at all.

`_ca_pdb` is an intentional package-internal helper shared with sibling modules
(fakes and the gate tests). It is underscore-prefixed and kept out of `__all__`
on purpose: `__all__` is the public surface. Do not rename it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..scaffold.geometry import ca_coordinates
from .config import NanoparticleConfig
from .subunit import LoadedSubunit

# The linker's residues are designed by ProteinMPNN, so its placeholder identity
# is irrelevant to the result. Glycine is used because it is the smallest and so
# the least likely to collide in the pre-design geometry.
LINKER_PLACEHOLDER = "G"

# Along-chain spacing used to place the linker's CA atoms between the two parts.
CA_SPACING = 3.8

_THREE_LETTER = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY",
    "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN",
    "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL",
    "W": "TRP", "Y": "TYR",
}


def _shift_segment(segment: dict[str, Any], offset: int) -> dict[str, Any]:
    shifted = dict(segment)
    for key in ("epitope_start", "epitope_end", "cassette_start", "cassette_end"):
        if key in segment:
            shifted[key] = segment[key] + offset
    return shifted


def _ca_pdb(coordinates: np.ndarray, sequence: str, chain: str = "A") -> str:
    """Render CA-only coordinates as PDB text the scaffold readers accept."""
    lines = []
    for index, (point, letter) in enumerate(zip(coordinates, sequence), start=1):
        lines.append(
            f"ATOM  {index:5d}  CA  {_THREE_LETTER[letter]} {chain}{index:4d}    "
            f"{point[0]:8.3f}{point[1]:8.3f}{point[2]:8.3f}  1.00  0.00           C"
        )
    return "\n".join(lines) + "\n"


def _linker_coordinates(start: np.ndarray, end: np.ndarray, count: int) -> np.ndarray:
    """Place `count` CA atoms on the straight line from `start` toward `end`.

    This is a placeholder geometry, not a prediction. The refold in gate 3 is
    what decides whether the junction is plausible; this only has to be a
    well-formed, non-degenerate chain for ProteinMPNN to read.
    """
    direction = end - start
    norm = float(np.linalg.norm(direction))
    unit = direction / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    return np.array([start + unit * CA_SPACING * (step + 1) for step in range(count)])


def graft_construct(
    scaffold_layout: dict[str, Any],
    scaffold_sequence: str,
    scaffold_pdb_text: str,
    subunit: LoadedSubunit,
    config: NanoparticleConfig,
    fusion_terminus: str = "N",
) -> dict[str, Any]:
    """Concatenate scaffold + linker + subunit into one construct."""

    scaffold_ca = ca_coordinates(scaffold_pdb_text)
    subunit_ca = ca_coordinates(subunit.pdb_text)
    scaffold_length = len(scaffold_sequence)
    if scaffold_ca.shape[0] != scaffold_length:
        raise ValueError(
            f"scaffold backbone has {scaffold_ca.shape[0]} CA atoms but its "
            f"sequence is {scaffold_length} residues"
        )
    if subunit_ca.shape[0] != subunit.residue_count:
        raise ValueError(
            f"subunit backbone has {subunit_ca.shape[0]} CA atoms but its "
            f"sequence is {subunit.residue_count} residues"
        )

    link = config.linker_length
    linker_sequence = LINKER_PLACEHOLDER * link

    if fusion_terminus == "N":
        scaffold_offset, subunit_offset = 0, scaffold_length + link
        linker_start = scaffold_length
        sequence = scaffold_sequence + linker_sequence + subunit.sequence
        linker_ca = _linker_coordinates(scaffold_ca[-1], subunit_ca[0], link)
        coordinates = np.vstack([scaffold_ca, linker_ca, subunit_ca])
    else:
        subunit_offset, scaffold_offset = 0, subunit.residue_count + link
        linker_start = subunit.residue_count
        sequence = subunit.sequence + linker_sequence + scaffold_sequence
        linker_ca = _linker_coordinates(subunit_ca[-1], scaffold_ca[0], link)
        coordinates = np.vstack([subunit_ca, linker_ca, scaffold_ca])

    total = scaffold_length + link + subunit.residue_count
    interface = tuple(
        subunit_offset + index for index in subunit.interface_positions
    )
    subunit_positions = tuple(
        range(subunit_offset, subunit_offset + subunit.residue_count)
    )

    # The entire subunit is fixed, not only its interface: it is a characterized
    # protein, and redesigning its core would risk the fold for no benefit. The
    # interface is tracked separately only because gate 2 checks that subset.
    fixed: set[int] = set(subunit_positions)
    if config.redesign_scaffold_body:
        fixed |= {
            scaffold_offset + index for index in scaffold_layout["fixed_sequence"]
        }
    else:
        fixed |= set(range(scaffold_offset, scaffold_offset + scaffold_length))

    designable = tuple(index for index in range(total) if index not in fixed)
    if not designable:
        raise ValueError(
            "the construct leaves no designable positions; raise linker_length or "
            "set redesign_scaffold_body=True"
        )

    layout = {
        "length": total,
        "n_epitopes": scaffold_layout["n_epitopes"],
        "flank": scaffold_layout["flank"],
        "segments": [
            _shift_segment(segment, scaffold_offset)
            for segment in scaffold_layout["segments"]
        ],
        "fixed_sequence": frozenset(fixed),
        "epitope_positions": tuple(
            scaffold_offset + index
            for index in scaffold_layout["epitope_positions"]
        ),
        "flank_positions": tuple(
            scaffold_offset + index for index in scaffold_layout["flank_positions"]
        ),
        "designable_positions": designable,
    }

    return {
        "layout": layout,
        "sequence": sequence,
        "pdb_text": _ca_pdb(coordinates, sequence),
        "scaffold_slice": (scaffold_offset, scaffold_offset + scaffold_length),
        "subunit_slice": (subunit_offset, subunit_offset + subunit.residue_count),
        "linker_slice": (linker_start, linker_start + link),
        "interface_positions": interface,
    }


__all__ = ["CA_SPACING", "LINKER_PLACEHOLDER", "graft_construct"]
