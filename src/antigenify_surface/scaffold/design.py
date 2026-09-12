"""ProteinMPNN sequence design with the epitope cassettes held fixed.

ProteinMPNN keeps whatever residue identity the input PDB carries at a position it
is told not to design, and FrameDiff writes backbones as poly-alanine, so the
layout's fixed sequence is stamped into the PDB's residue-name column first.
Stamping is how "epitope sequences are immutable" is actually enforced upstream of
the hard check in `validate`.

Index bases cross here: layouts are 0-based, ProteinMPNN's fixed-positions
interface is 1-based and keyed per chain.

Input assumption: single-chain, backbone-only PDB text as FrameDiff writes it,
with residues numbered 1..L. `_ca_lines` accepts ATOM and HETATM, deliberately
wider than `geometry._is_atom` (ATOM only), so that stamping rewrites every atom
of a fixed residue. All-atom or ligand-bearing input is out of scope and fails
loudly rather than being mis-stamped -- a calcium HETATM, whose atom name is also
"CA", trips the residue-count check instead of being read as a residue.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from .config import ScaffoldConfig
from .residues import ONE_LETTER, RESIDUE_ALPHABET, THREE_LETTER

Designer = Callable[[str, dict[str, list[int]], int, int], Iterable[dict[str, Any]]]


def _is_residue_line(line: str) -> bool:
    return line[:6].strip() in {"ATOM", "HETATM"}


def _ca_lines(pdb_text: str) -> list[str]:
    return [
        line
        for line in pdb_text.splitlines()
        if _is_residue_line(line) and line[12:16].strip() == "CA"
    ]


def residue_letters(pdb_text: str) -> str:
    """The single-letter sequence a PDB carries, one residue per CA atom."""

    lines = _ca_lines(pdb_text)
    if not lines:
        raise ValueError("no CA atoms found in PDB text")
    letters = []
    for line in lines:
        name = line[17:20].strip()
        if name not in ONE_LETTER:
            raise ValueError(f"unknown residue name {name!r} in PDB text")
        letters.append(ONE_LETTER[name])
    return "".join(letters)


def stamp_fixed_sequence(pdb_text: str, layout: dict[str, Any]) -> str:
    """Rewrite residue names at the layout's fixed positions, coordinates untouched."""

    lines = _ca_lines(pdb_text)
    numbers = [int(line[22:26]) for line in lines]
    if len(numbers) != layout["length"]:
        raise ValueError(
            f"backbone has {len(numbers)} residues, layout expects {layout['length']}"
        )
    if numbers != list(range(1, layout["length"] + 1)):
        raise ValueError(
            "backbone residues must be numbered 1..L contiguously for the layout's "
            "0-based indices to map onto ProteinMPNN's 1-based positions"
        )
    fixed = layout["fixed_sequence"]
    stamped = []
    for line in pdb_text.splitlines():
        if _is_residue_line(line):
            residue = fixed.get(int(line[22:26]) - 1)
            if residue is not None:
                line = line[:17] + f"{THREE_LETTER[residue]:>3}" + line[20:]
        stamped.append(line)
    return "\n".join(stamped) + "\n"


def fixed_positions(layout: dict[str, Any], chain: str = "A") -> dict[str, list[int]]:
    """Map the layout's fixed 0-based indices onto ProteinMPNN's 1-based interface."""

    return {chain: sorted(index + 1 for index in layout["fixed_sequence"])}


def design_sequences(
    backbone: dict[str, Any],
    layout: dict[str, Any],
    config: ScaffoldConfig,
    designer: Designer,
    chain: str = "A",
) -> list[dict[str, Any]]:
    """Design `seq_per_sample` sequences for one backbone with the cassettes fixed."""

    stamped = stamp_fixed_sequence(backbone["pdb_text"], layout)
    rows = designer(stamped, fixed_positions(layout, chain), config.seq_per_sample,
                    config.design_seed)
    designs: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        sequence = row["sequence"]
        if len(sequence) != layout["length"]:
            raise ValueError(
                f"designed sequence length {len(sequence)} != layout length "
                f"{layout['length']}"
            )
        # The designer is an out-of-process adapter, so its output is validated at
        # the boundary. `validate` only inspects the epitope positions, so without
        # this an 'X'-filled or lowercase body would reach the export as an
        # accepted design with its epitopes intact.
        unknown = sorted(set(sequence) - set(RESIDUE_ALPHABET))
        if unknown:
            raise ValueError(
                f"designed sequence has non-residue characters: {', '.join(unknown)}"
            )
        score = row.get("score")
        designs.append(
            {
                "backbone_id": backbone["backbone_id"],
                "design_index": index,
                "sequence": sequence,
                "mpnn_score": None if score is None else float(score),
            }
        )
    return designs


__all__ = [
    "Designer",
    "design_sequences",
    "fixed_positions",
    "residue_letters",
    "stamp_fixed_sequence",
]
