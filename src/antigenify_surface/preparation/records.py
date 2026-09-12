"""Validated prepared-atom records shared by scientific providers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


def record_is_hydrogen(record: Mapping[str, Any]) -> bool:
    """Return whether an atom record is a hydrogen by element or by atom name.

    Either signal is sufficient. The name fallback covers records whose element
    column is absent or inconsistent (PQR lines carry no element column, and PDB
    v2 hydrogen names may start with a digit). Chemistry and reconciliation must
    agree on this answer, so both import it from here rather than defining it.
    """

    element = str(record.get("element", "")).strip().upper()
    name = str(record.get("atom_name", "")).strip().lstrip("0123456789").upper()
    return element == "H" or name.startswith("H")


@dataclass
class PreparedAtoms:
    """Coordinates, physical parameters, and stable identities for prepared atoms."""

    ids: list[str]
    xyz: NDArray[np.floating]
    radii: NDArray[np.floating]
    charges: NDArray[np.floating]
    residue_index: NDArray[np.integer]
    provenance: dict

    def validate(self) -> None:
        """Reject inconsistent, nonfinite, or physically invalid atom records."""

        count = len(self.ids)
        if self.xyz.shape != (count, 3):
            raise ValueError(
                f"xyz shape {self.xyz.shape} does not match {count} ids and three coordinates"
            )
        for name, values in (
            ("radii", self.radii),
            ("charges", self.charges),
            ("residue_index", self.residue_index),
        ):
            if values.shape != (count,):
                raise ValueError(f"{name} length does not match {count} ids")
        for name, values in (
            ("xyz", self.xyz),
            ("radii", self.radii),
            ("charges", self.charges),
        ):
            if not np.isfinite(values).all():
                raise ValueError(f"{name} contains nonfinite values")
        if np.any(self.radii <= 0):
            raise ValueError("radii must be positive")
