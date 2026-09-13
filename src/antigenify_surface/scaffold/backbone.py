"""Unconditional FrameDiff backbone generation behind an injected callable.

The backbone carries no knowledge of the epitopes; they enter only at the design
step as fixed sequence positions. That is the deliberate M3a limitation, not an
oversight: nothing here constrains epitope geometry.

The real FrameDiff adapter is added in a later task and is exercised only by the
gated integration test.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from .geometry import ca_coordinates

BackboneGenerator = Callable[[int, int, int], Iterable[dict[str, Any]]]


def generate_backbones(
    length: int,
    samples: int,
    seed: int,
    generator: BackboneGenerator,
) -> list[dict[str, Any]]:
    """Generate `samples` backbones of `length` residues, validating every row."""

    rows = list(generator(length, samples, seed))
    if len(rows) != samples:
        raise ValueError(f"generator returned {len(rows)} backbones, expected {samples}")
    backbones: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        # The generator is an out-of-process GPU adapter, so name the offending
        # backbone rather than surfacing a bare KeyError from inside a batch.
        if "pdb_text" not in row:
            raise ValueError(f"backbone {index} is missing the 'pdb_text' key")
        pdb_text = row["pdb_text"]
        # Prefer the generator's own id in errors: that is what a log grep uses,
        # whereas the ordinal is only a position within this batch.
        identifier = row.get("backbone_id") or f"backbone_{index}"
        residues = int(ca_coordinates(pdb_text).shape[0])
        if residues != length:
            raise ValueError(
                f"backbone {identifier} has {residues} residues, expected {length}"
            )
        backbones.append({"backbone_id": identifier, "pdb_text": pdb_text})
    return backbones


__all__ = ["BackboneGenerator", "generate_backbones"]
