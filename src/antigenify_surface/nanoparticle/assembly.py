"""Expand a monomer into particle coordinates by applying symmetry operators.

This is deterministic geometry and nothing more. It places copies; it says
nothing about whether they associate. The operators are validated as proper
rotations when the subunit is loaded, so expansion itself cannot deform a copy.
"""

from __future__ import annotations

import numpy as np


def expand_particle(
    monomer_ca: np.ndarray, operators: tuple[np.ndarray, ...]
) -> np.ndarray:
    """Return shape (copies, residues, 3): one rotated copy per operator."""

    coordinates = np.asarray(monomer_ca, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[0] == 0 or coordinates.shape[1] != 3:
        raise ValueError(
            "monomer coordinates must be a non-empty (residues, 3) array, got "
            f"shape {coordinates.shape}"
        )
    if not operators:
        raise ValueError("at least one symmetry operator is required")
    # Right-multiplying by the transpose applies each rotation to every row.
    return np.stack([coordinates @ operator.T for operator in operators])


__all__ = ["expand_particle"]
