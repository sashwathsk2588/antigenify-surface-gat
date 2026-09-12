"""Principal curvatures and shape index.

Shape index follows Koenderink and van Doorn (1992) as implemented in MaSIF
(LPDI-EPFL/masif, Apache 2.0), source/masif_modules/read_data_from_surface.py:46-47.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

UMBILIC_TOLERANCE = 1e-12


def principal_curvatures(curvature: NDArray[np.floating]) -> NDArray[np.float64]:
    """Return k1 >= k2 from signed mean and Gaussian curvature columns."""

    curvature = np.asarray(curvature, dtype=np.float64)
    if curvature.ndim != 2 or curvature.shape[1] != 2:
        raise ValueError("curvature must have shape (V, 2) of mean and Gaussian columns")
    if not np.isfinite(curvature).all():
        raise ValueError("curvature must be finite")

    mean = curvature[:, 0]
    gaussian = curvature[:, 1]
    discriminant = mean * mean - gaussian
    if np.any(discriminant < -1e-9):
        raise ValueError("mean/Gaussian curvature pair is not realizable")

    root = np.sqrt(np.clip(discriminant, 0.0, None))
    return np.column_stack((mean + root, mean - root))


def shape_index(curvature: NDArray[np.floating]) -> NDArray[np.float64]:
    """Return the shape index in [-1, 1], one value per vertex."""

    k = principal_curvatures(curvature)
    k1 = k[:, 0]
    k2 = k[:, 1]
    spread = k1 - k2

    # At umbilic points the ratio diverges and the limit is sign(k1 + k2),
    # which is the analytic value for a spherical cap or cup.
    umbilic = spread <= UMBILIC_TOLERANCE
    si = np.empty_like(k1)
    si[umbilic] = np.sign(k1[umbilic] + k2[umbilic])
    regular = ~umbilic
    si[regular] = np.arctan(
        (k1[regular] + k2[regular]) / spread[regular]
    ) * (2.0 / np.pi)
    return si


__all__ = ["principal_curvatures", "shape_index", "UMBILIC_TOLERANCE"]
