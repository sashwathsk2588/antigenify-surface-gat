"""Validated prepared-atom records shared by scientific providers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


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
