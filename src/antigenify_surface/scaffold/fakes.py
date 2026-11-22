"""Deterministic synthetic stand-ins for the three GPU adapters.

These carry no biological meaning whatsoever: coordinates trace an arbitrary
synthetic helix and designed positions are filled with a single placeholder
residue. They exist so the layout, design, refold, validation, and pipeline
wiring can be tested with no GPU and none of the vendored tools, mirroring
`antigenify_surface.fixtures` for the M1 graph units.

`fake_designer` deliberately reproduces ProteinMPNN's contract: positions listed
as fixed keep the residue identity the input PDB carries.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .design import Designer, residue_letters

PLACEHOLDER_RESIDUE = "G"


def fake_backbone_pdb(length: int, jitter: float = 0.0) -> str:
    """A single-chain poly-alanine PDB with `length` CA atoms on a synthetic helix.

    `jitter` displaces alternating residues along y. That displacement is not a
    rigid motion, so it survives superposition and shows up as scRMSD.
    """

    if length < 1:
        raise ValueError("length must be >= 1")
    lines = []
    for index in range(length):
        angle = 0.5 * index
        x = 2.3 * math.cos(angle)
        y = 2.3 * math.sin(angle) + (jitter if index % 2 == 0 else -jitter)
        z = 1.5 * index
        lines.append(
            f"ATOM  {index + 1:>5}  CA  ALA A{index + 1:>4}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 85.00           C"
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


def fake_backbone_generator(length: int, samples: int, seed: int) -> list[dict[str, Any]]:
    """Return `samples` synthetic backbones of `length` residues."""

    return [
        {"backbone_id": f"fake_bb_{seed}_{index}", "pdb_text": fake_backbone_pdb(length)}
        for index in range(samples)
    ]


def fake_designer(
    pdb_text: str,
    fixed_positions: dict[str, list[int]],
    num_sequences: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Keep the residues the PDB carries at the fixed positions; fill the rest with G."""

    native = residue_letters(pdb_text)
    fixed = {position - 1 for positions in fixed_positions.values() for position in positions}
    sequence = "".join(
        native[index] if index in fixed else PLACEHOLDER_RESIDUE
        for index in range(len(native))
    )
    return [
        {"sequence": sequence, "score": 1.0 + 0.01 * (seed % 10) + 0.001 * index}
        for index in range(num_sequences)
    ]


def breaking_designer(index: int) -> Designer:
    """Build a designer that corrupts residue `index`, to exercise the hard check."""

    def design(pdb_text, fixed_positions, num_sequences, seed):
        broken = []
        for row in fake_designer(pdb_text, fixed_positions, num_sequences, seed):
            sequence = row["sequence"]
            replacement = "W" if sequence[index] != "W" else "F"
            broken.append(
                {**row, "sequence": sequence[:index] + replacement + sequence[index + 1:]}
            )
        return broken

    return design


def fake_folder(sequence: str) -> dict[str, Any]:
    """Refold onto the same synthetic helix, so scRMSD against a fake backbone is ~0."""

    return {"pdb_text": fake_backbone_pdb(len(sequence)), "plddt": 85.0}


def noisy_folder(jitter: float):
    """Build a folder whose refold is the synthetic helix displaced by `jitter`."""

    def fold(sequence: str) -> dict[str, Any]:
        return {"pdb_text": fake_backbone_pdb(len(sequence), jitter=jitter), "plddt": 40.0}

    return fold


FAKE_CONFIG_HASH = "fake-config-hash"
FAKE_CHECKPOINT_HASH = "fake-checkpoint-hash"
FAKE_SCHEMA_VERSION = "fake-schema-v0"


def fake_fingerprint(
    vector: Any,
    *,
    config_hash: str = FAKE_CONFIG_HASH,
    checkpoint_hash: str = FAKE_CHECKPOINT_HASH,
    schema_version: str = FAKE_SCHEMA_VERSION,
) -> dict[str, Any]:
    """A synthetic fingerprint shaped like the M1 export manifest plus its array.

    The vector is arbitrary numbers; it is not the output of any encoder.
    """

    return {
        "global_fingerprint": np.asarray(vector, dtype=float),
        "config_hash": config_hash,
        "checkpoint_hash": checkpoint_hash,
        "graph_schema": {"version": schema_version},
    }


def fake_fingerprinter(vector_key: str = "vec", **identity: str):
    """Build a fingerprinter reading a vector from `design[vector_key]`; None if absent."""

    def fingerprint(design: dict[str, Any]) -> dict[str, Any] | None:
        vector = design.get(vector_key)
        return None if vector is None else fake_fingerprint(vector, **identity)

    return fingerprint


__all__ = [
    "PLACEHOLDER_RESIDUE",
    "FAKE_CHECKPOINT_HASH",
    "FAKE_CONFIG_HASH",
    "FAKE_SCHEMA_VERSION",
    "breaking_designer",
    "fake_backbone_generator",
    "fake_backbone_pdb",
    "fake_designer",
    "fake_fingerprint",
    "fake_fingerprinter",
    "fake_folder",
    "noisy_folder",
]
