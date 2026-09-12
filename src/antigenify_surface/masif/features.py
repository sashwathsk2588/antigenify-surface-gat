"""Patch-relative MaSIF input features.

Distance-dependent curvature follows Yin et al., PNAS 2009, as implemented in
MaSIF (LPDI-EPFL/masif, Apache 2.0),
source/masif_modules/read_data_from_surface.py:274-304. Modified: vectorized
over all patches, and the centre mean normal is computed from the padded
patch representation rather than a ragged neighbour list.

Channel order is fixed by upstream and must not be reordered:
    0 shape index
    1 distance-dependent curvature
    2 hydrogen-bond donor/acceptor
    3 electrostatic potential
    4 hydrophobicity
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .geodesic import Patches

CENTRE_NORMAL_RADIUS_ANGSTROM = 2.5
DDC_CLIP = 0.7
N_CHANNELS = 5


def _centre_mean_normals(patches: Patches, normals: NDArray[np.float64]) -> NDArray[np.float64]:
    """Mean normal within CENTRE_NORMAL_RADIUS_ANGSTROM of each patch centre."""

    near = patches.mask & (patches.rho <= CENTRE_NORMAL_RADIUS_ANGSTROM)
    member_normals = normals[patches.members]
    summed = np.einsum("pmc,pm->pc", member_normals, near.astype(np.float64))
    lengths = np.linalg.norm(summed, axis=1)
    if np.any(lengths <= 0):
        raise ValueError("patch centre mean normal is undefined")
    return summed / lengths[:, None]


def distance_dependent_curvature(
    patches: Patches,
    vertices: NDArray[np.floating],
    normals: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Return signed DDC per (patch, member), zero in padded slots."""

    vertices = np.asarray(vertices, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)

    centres = np.arange(len(patches.members))
    r_centre = vertices[centres][:, None, :]
    n_centre = _centre_mean_normals(patches, normals)[:, None, :]

    r = vertices[patches.members]
    n = normals[patches.members]

    dij = np.linalg.norm(r - r_centre, axis=2)
    # Sign from the step function of Yin et al.: whether the offset surface
    # point moves away from or toward the patch centre's offset point.
    sf = np.linalg.norm((r + n) - (n_centre + r_centre), axis=2) - dij
    sign = np.sign(sf)

    safe = np.where(dij == 0.0, 1e-8, dij)
    kij = sign * (np.linalg.norm(n - n_centre, axis=2) / safe)

    # Upstream discards out-of-range curvature rather than clamping it.
    kij = np.where(np.abs(kij) > DDC_CLIP, 0.0, kij)
    return np.where(patches.mask, kij, 0.0)


def patch_features(
    patches: Patches,
    vertices: NDArray[np.floating],
    normals: NDArray[np.floating],
    shape_index: NDArray[np.floating],
    potential: NDArray[np.floating],
    hydrophobicity: NDArray[np.floating],
    hbond: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Return the [patches, members, 5] MaSIF input tensor."""

    per_vertex = {
        "shape_index": np.asarray(shape_index, dtype=np.float64),
        "potential": np.asarray(potential, dtype=np.float64),
        "hydrophobicity": np.asarray(hydrophobicity, dtype=np.float64),
        "hbond": np.asarray(hbond, dtype=np.float64),
    }
    n_vertices = len(vertices)
    for name, values in per_vertex.items():
        if values.shape != (n_vertices,):
            raise ValueError(f"{name} must have one value per vertex")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must be finite")

    shape = (*patches.members.shape, N_CHANNELS)
    features = np.zeros(shape, dtype=np.float64)
    features[..., 0] = per_vertex["shape_index"][patches.members]
    features[..., 1] = distance_dependent_curvature(patches, vertices, normals)
    features[..., 2] = per_vertex["hbond"][patches.members]
    features[..., 3] = per_vertex["potential"][patches.members]
    features[..., 4] = per_vertex["hydrophobicity"][patches.members]
    return np.where(patches.mask[..., None], features, 0.0)


__all__ = [
    "CENTRE_NORMAL_RADIUS_ANGSTROM",
    "DDC_CLIP",
    "N_CHANNELS",
    "distance_dependent_curvature",
    "patch_features",
]
