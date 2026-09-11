"""Regularize MSMS surface meshes into validated manifolds."""

from __future__ import annotations

from typing import Any

import numpy as np
import trimesh
from numpy.typing import NDArray

MERGE_TOLERANCE_ANGSTROM = 1e-3


def regularize_mesh(
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
) -> tuple[NDArray[np.float64], NDArray[np.int64], dict[str, Any]]:
    """Return a cleaned mesh and a provenance record describing what changed."""

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (V, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if not np.isfinite(vertices).all():
        raise ValueError("mesh vertices must be finite")

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=3)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()

    out_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    out_faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(out_vertices) < 4 or len(out_faces) < 4:
        raise ValueError("mesh regularization removed too much geometry")
    if not mesh.is_watertight:
        raise ValueError("regularized mesh is not closed")
    if not mesh.is_winding_consistent:
        raise ValueError("regularized mesh does not have a consistent orientation")

    tree = trimesh.proximity.ProximityQuery(mesh)
    displacement = float(np.abs(tree.signed_distance(vertices)).max()) if len(vertices) else 0.0

    provenance = {
        "input_vertices": int(len(vertices)),
        "input_faces": int(len(faces)),
        "output_vertices": int(len(out_vertices)),
        "output_faces": int(len(out_faces)),
        "removed_vertices": int(len(vertices) - len(out_vertices)),
        "removed_degenerate_faces": int(len(faces) - len(out_faces)),
        "max_vertex_displacement_angstrom": displacement,
        "surface_area_angstrom2": float(mesh.area),
        "merge_tolerance_angstrom": MERGE_TOLERANCE_ANGSTROM,
        "trimesh_version": trimesh.__version__,
    }
    return out_vertices, out_faces, provenance


__all__ = ["regularize_mesh"]
