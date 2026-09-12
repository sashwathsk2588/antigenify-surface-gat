"""Geodesic patch extraction and polar coordinates.

Adapted from MaSIF (LPDI-EPFL/masif, Apache 2.0),
source/geometry/compute_polar_coordinates.py. Modified: shortest-path
distances use scipy.sparse.csgraph rather than PyMesh, and angular
coordinates use tangent-plane projection rather than multidimensional
scaling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


@dataclass(frozen=True)
class Patches:
    """Fixed-width geodesic patches, one row per surface vertex."""

    members: NDArray[np.int64]   # [V, M] vertex indices, padded with 0
    rho: NDArray[np.float64]     # [V, M] geodesic distance, padded with 0
    theta: NDArray[np.float64]   # [V, M] angle in [0, 2*pi), padded with 0
    mask: NDArray[np.bool_]      # [V, M] True where the slot is a real member
    max_rho: float


def vertex_normals(
    vertices: NDArray[np.floating], faces: NDArray[np.integer]
) -> NDArray[np.float64]:
    """Return area-weighted outward unit vertex normals."""

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    triangles = vertices[faces]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normals = np.zeros_like(vertices)
    np.add.at(normals, faces.ravel(), np.repeat(cross, 3, axis=0))
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= 0):
        raise ValueError("mesh has an undefined vertex normal")
    return normals / lengths[:, None]


def _edge_graph(
    vertices: NDArray[np.float64], faces: NDArray[np.int64]
) -> coo_matrix:
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    # Each interior edge is listed once per adjacent triangle; canonicalize
    # direction and drop duplicates so it contributes its length only once.
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    if np.any(lengths <= 0):
        raise ValueError("mesh contains a zero-length edge")
    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    cols = np.concatenate((edges[:, 1], edges[:, 0]))
    data = np.concatenate((lengths, lengths))
    n = len(vertices)
    return coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()


def _tangent_frame(normal: NDArray[np.float64]) -> tuple[NDArray, NDArray]:
    """Return two orthonormal vectors spanning the plane orthogonal to *normal*."""

    # Choose the least-aligned axis so the cross product is well conditioned.
    axis = np.zeros(3)
    axis[int(np.argmin(np.abs(normal)))] = 1.0
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    return u, v


def geodesic_patches(
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    normals: NDArray[np.floating],
    max_rho: float,
    max_patch_size: int,
) -> Patches:
    """Extract one geodesic patch per vertex with polar coordinates."""

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    normals = np.asarray(normals, dtype=np.float64)
    if not np.isfinite(max_rho) or max_rho <= 0:
        raise ValueError("max_rho must be positive and finite")
    if max_patch_size < 1:
        raise ValueError("max_patch_size must be at least one")
    if normals.shape != vertices.shape:
        raise ValueError("normals must have one entry per vertex")

    n = len(vertices)
    graph = _edge_graph(vertices, faces)
    distances = dijkstra(graph, directed=False, limit=max_rho)

    members = np.zeros((n, max_patch_size), dtype=np.int64)
    rho = np.zeros((n, max_patch_size), dtype=np.float64)
    theta = np.zeros((n, max_patch_size), dtype=np.float64)
    mask = np.zeros((n, max_patch_size), dtype=bool)

    for centre in range(n):
        row = distances[centre]
        reachable = np.nonzero(np.isfinite(row))[0]
        # Sort by distance so truncation keeps the nearest members.
        reachable = reachable[np.argsort(row[reachable], kind="stable")]
        keep = reachable[:max_patch_size]

        u, v = _tangent_frame(normals[centre])
        offsets = vertices[keep] - vertices[centre]
        angles = np.arctan2(offsets @ v, offsets @ u) % (2.0 * np.pi)

        count = len(keep)
        members[centre, :count] = keep
        rho[centre, :count] = row[keep]
        theta[centre, :count] = angles
        mask[centre, :count] = True

    return Patches(members=members, rho=rho, theta=theta, mask=mask, max_rho=float(max_rho))


__all__ = ["Patches", "geodesic_patches", "vertex_normals"]
