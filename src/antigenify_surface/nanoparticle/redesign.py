"""Apply ProteinMPNN to a fusion construct with both fixed sets in place.

Imports nothing heavy. The designer is injected, matching
`scaffold.design.Designer`: (pdb_text, fixed_positions, seq_per_sample, seed).
The construct layout is shaped so `scaffold.design.fixed_positions` maps it
without modification.
"""

from __future__ import annotations

from typing import Any

from ..scaffold.design import fixed_positions
from ..scaffold.residues import RESIDUE_ALPHABET
from .config import NanoparticleConfig


def redesign_construct(
    construct: dict[str, Any],
    designer: Any,
    config: NanoparticleConfig,
    chain: str = "A",
) -> list[dict[str, Any]]:
    """Return `seq_per_graft` designed sequences for one construct."""

    mapped = fixed_positions(construct["layout"], chain=chain)
    expected_length = construct["layout"]["length"]
    rows = list(
        designer(
            construct["pdb_text"], mapped, config.seq_per_graft, config.design_seed
        )
    )
    if len(rows) != config.seq_per_graft:
        raise ValueError(
            f"designer returned {len(rows)} sequences, expected "
            f"{config.seq_per_graft}"
        )
    designed: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        # The designer is an out-of-process adapter, so validate at the boundary
        # rather than letting a bad row surface deep inside a gate.
        if "sequence" not in row:
            raise ValueError(f"designed row {index} has no 'sequence'")
        sequence = row["sequence"]
        if len(sequence) != expected_length:
            raise ValueError(
                f"designed row {index} is a sequence of {len(sequence)} residues, "
                f"expected {expected_length}"
            )
        # The gates inspect only epitope and interface positions, so without this
        # an 'X'-filled or lowercase body (ProteinMPNN can sample 'X') would be
        # accepted with its fixed positions intact. Same set as the scaffold.
        unknown = sorted(set(sequence) - set(RESIDUE_ALPHABET))
        if unknown:
            raise ValueError(
                f"designed row {index} has non-residue characters: "
                f"{', '.join(unknown)}"
            )
        designed.append({"sequence": sequence, "design_index": index})
    return designed


__all__ = ["redesign_construct"]
