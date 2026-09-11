"""Geometry and atom aggregation for triangulated molecular surfaces."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .regularize import regularize_mesh


def parse_msms_mesh(
    vert_path: Path, face_path: Path
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Parse MSMS geometry and return explicit one-based closest-sphere IDs."""

    vert_lines = Path(vert_path).read_text().splitlines()
    face_lines = Path(face_path).read_text().splitlines()
    if len(vert_lines) < 4 or len(face_lines) < 4:
        raise ValueError("MSMS mesh must contain three header lines and data")
    try:
        vertex_header = vert_lines[2].split()
        face_header = face_lines[2].split()
        vertex_count, vertex_spheres = int(vertex_header[0]), int(vertex_header[1])
        face_count, face_spheres = int(face_header[0]), int(face_header[1])
    except (IndexError, ValueError) as error:
        raise ValueError("MSMS mesh count header is malformed") from error
    if vertex_count <= 0 or face_count <= 0 or vertex_spheres <= 0 or face_spheres != vertex_spheres:
        raise ValueError("MSMS mesh declares inconsistent or empty counts")
    vertex_rows = [line.split() for line in vert_lines[3:] if line.strip()]
    face_rows = [line.split() for line in face_lines[3:] if line.strip()]
    if len(vertex_rows) != vertex_count or len(face_rows) != face_count:
        raise ValueError("MSMS mesh declared counts do not match data rows")
    if any(len(row) < 9 for row in vertex_rows):
        raise ValueError("MSMS vertex row is malformed")
    if any(len(row) < 3 for row in face_rows):
        raise ValueError("MSMS face row is malformed")
    try:
        geometry = np.asarray([[float(value) for value in row[:6]] for row in vertex_rows])
        closest_spheres = np.asarray([int(row[7]) for row in vertex_rows], dtype=np.int64)
        faces = np.asarray([[int(value) for value in row[:3]] for row in face_rows], dtype=np.int64)
    except ValueError as error:
        raise ValueError("MSMS mesh contains a malformed numeric field") from error
    if not np.isfinite(geometry).all():
        raise ValueError("MSMS vertex geometry must be finite")
    if np.any(closest_spheres < 1) or np.any(closest_spheres > vertex_spheres):
        raise ValueError("MSMS closest-sphere ID is outside the declared sphere table")
    if np.any(faces < 1) or np.any(faces > vertex_count):
        raise ValueError("MSMS face vertex index is out of range")
    return geometry[:, :3], faces - 1, closest_spheres


def _record_is_hydrogen(record: Mapping[str, Any]) -> bool:
    name = str(record.get("atom_name", "")).lstrip("0123456789").upper()
    return (
        record.get("origin") == "provider_added_hydrogen"
        or str(record.get("element", "")).upper() == "H"
        or name.startswith("H")
    )


def map_msms_owners(
    closest_spheres: NDArray[np.integer],
    sphere_identities: Sequence[Mapping[str, Any]],
    atom_records: Sequence[Mapping[str, Any]],
    heavy_atom_ids: Sequence[str],
) -> NDArray[np.int64]:
    """Map MSMS sphere ownership to stable heavy-atom output indices."""

    closest_raw = np.asarray(closest_spheres)
    if closest_raw.ndim != 1 or not np.issubdtype(closest_raw.dtype, np.integer):
        raise ValueError("closest_spheres must be a one-dimensional integer array")
    closest = closest_raw.astype(np.int64, copy=False)
    heavy_ids = list(heavy_atom_ids)
    if len(set(heavy_ids)) != len(heavy_ids):
        raise ValueError("heavy atom stable IDs must be unique")
    output_index = {stable_id: index for index, stable_id in enumerate(heavy_ids)}

    records: dict[str, Mapping[str, Any]] = {}
    for record in atom_records:
        stable_id = record.get("stable_id")
        if not isinstance(stable_id, str) or not stable_id or stable_id in records:
            raise ValueError("atom records require unique explicit stable IDs")
        records[stable_id] = record
    for stable_id in heavy_ids:
        if stable_id not in records or _record_is_hydrogen(records[stable_id]):
            raise ValueError(f"heavy atom output ID is missing or identifies hydrogen: {stable_id}")

    sphere_to_stable: dict[int, str] = {}
    sphere_stable_ids: set[str] = set()
    for identity in sphere_identities:
        sphere_id = identity.get("sphere_index_1based")
        stable_id = identity.get("stable_id")
        if (
            not isinstance(sphere_id, int)
            or sphere_id < 1
            or sphere_id in sphere_to_stable
            or not isinstance(stable_id, str)
            or stable_id in sphere_stable_ids
            or stable_id not in records
        ):
            raise ValueError("sphere identities require unique explicit sphere and stable IDs")
        sphere_to_stable[sphere_id] = stable_id
        sphere_stable_ids.add(stable_id)

    sphere_to_owner: dict[int, int] = {}
    for sphere_id, stable_id in sphere_to_stable.items():
        record = records[stable_id]
        target_id = stable_id
        if _record_is_hydrogen(record):
            parent = record.get("parent_heavy_atom_id")
            if not isinstance(parent, str) or parent not in output_index:
                raise ValueError(f"hydrogen {stable_id} has no mapped parent heavy atom ID")
            target_id = parent
        if target_id not in output_index:
            raise ValueError(f"sphere owner {stable_id} is absent from heavy atom output IDs")
        sphere_to_owner[sphere_id] = output_index[target_id]
    missing = sorted(set(closest.tolist()) - sphere_to_owner.keys())
    if missing:
        raise ValueError(f"MSMS closest-sphere IDs are missing from the identity table: {missing[:10]}")
    return np.fromiter((sphere_to_owner[int(value)] for value in closest), dtype=np.int64)


def _validated_mesh(
    vertices: NDArray[np.floating], faces: NDArray[np.integer]
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]:
    vertices = np.asarray(vertices, dtype=np.float64)
    raw_faces = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 4:
        raise ValueError("vertices must have shape (V, 3) with at least four vertices")
    if raw_faces.ndim != 2 or raw_faces.shape[1] != 3 or raw_faces.shape[0] < 4:
        raise ValueError("faces must have shape (F, 3) with at least four triangles")
    if not np.issubdtype(raw_faces.dtype, np.integer):
        raise ValueError("face indices must be integers")
    faces = raw_faces.astype(np.int64, copy=False)
    if not np.isfinite(vertices).all():
        raise ValueError("mesh vertices must be finite")
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("face vertex index is out of range")
    if np.any(
        (faces[:, 0] == faces[:, 1])
        | (faces[:, 1] == faces[:, 2])
        | (faces[:, 2] == faces[:, 0])
    ):
        raise ValueError("mesh contains a degenerate triangle")

    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    scale = max(float(np.ptp(vertices, axis=0).max()), 1.0)
    if np.any(double_area <= np.finfo(np.float64).eps * scale * scale * 16):
        raise ValueError("mesh contains a degenerate triangle")

    directed: dict[tuple[int, int], int] = {}
    undirected: dict[tuple[int, int], int] = {}
    adjacency: list[list[int]] = [[] for _ in range(len(vertices))]
    links: list[dict[int, set[int]]] = [{} for _ in range(len(vertices))]
    for a, b, c in faces.tolist():
        for left, right in ((a, b), (b, c), (c, a)):
            directed[(left, right)] = directed.get((left, right), 0) + 1
            edge = (min(left, right), max(left, right))
            undirected[edge] = undirected.get(edge, 0) + 1
            adjacency[left].append(right)
            adjacency[right].append(left)
        for vertex, left, right in ((a, b, c), (b, c, a), (c, a, b)):
            links[vertex].setdefault(left, set()).add(right)
            links[vertex].setdefault(right, set()).add(left)
    edge_counts = np.fromiter(undirected.values(), dtype=np.int64)
    if np.any(edge_counts > 2):
        raise ValueError("mesh is non-manifold: an edge has more than two incident faces")
    if np.any(edge_counts < 2):
        raise ValueError("mesh is not closed: a boundary edge has one incident face")
    if any(directed.get((b, a), 0) != 1 for a, b in undirected):
        raise ValueError("mesh faces do not have a consistent orientation")
    for link in links:
        if not link:
            continue
        if any(len(neighbors) != 2 for neighbors in link.values()):
            raise ValueError("mesh is non-manifold: a vertex link is not a cycle")
        unseen_link = set(link)
        stack = [unseen_link.pop()]
        while stack:
            unseen_neighbors = link[stack.pop()].intersection(unseen_link)
            unseen_link.difference_update(unseen_neighbors)
            stack.extend(unseen_neighbors)
        if unseen_link:
            raise ValueError("mesh is non-manifold: a vertex link has disconnected cycles")

    # Every connected closed component must enclose positive signed volume.
    unseen = set(np.unique(faces).tolist())
    component_of = np.full(len(vertices), -1, dtype=np.int64)
    component = 0
    while unseen:
        stack = [unseen.pop()]
        while stack:
            vertex = stack.pop()
            component_of[vertex] = component
            for neighbor in adjacency[vertex]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        component += 1
    face_components = component_of[faces[:, 0]]
    signed_tetrahedra = np.einsum(
        "ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])
    ) / 6.0
    volumes = np.bincount(face_components, weights=signed_tetrahedra, minlength=component)
    if np.any(volumes <= 0):
        raise ValueError("mesh faces must have outward orientation")
    return vertices, faces, cross


def mesh_descriptors(
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    *,
    provenance: dict[str, Any] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return signed mean/Gaussian curvature and barycentric vertex areas.

    The mesh is regularized (near-duplicate vertices merged, degenerate and
    duplicated triangles removed, orientation normalized) before validation,
    since MSMS routinely emits both defect classes. Pass a dict via
    `provenance` to record what regularization changed for this structure.
    """

    vertices, faces, regularization = regularize_mesh(vertices, faces)
    if provenance is not None:
        provenance.update(regularization)
    vertices, faces, face_cross = _validated_mesh(vertices, faces)
    n_vertices = len(vertices)
    double_area = np.linalg.norm(face_cross, axis=1)
    areas = np.zeros(n_vertices, dtype=np.float64)
    np.add.at(areas, faces.ravel(), np.repeat(double_area / 6.0, 3))
    if np.any(areas <= 0) or not np.isfinite(areas).all():
        raise ValueError("mesh vertex areas must be finite and positive")

    angle_sums = np.zeros(n_vertices, dtype=np.float64)
    edge_weights: dict[tuple[int, int], float] = {}
    for local_vertex, opposite in ((0, (1, 2)), (1, (2, 0)), (2, (0, 1))):
        u = vertices[faces[:, opposite[0]]] - vertices[faces[:, local_vertex]]
        v = vertices[faces[:, opposite[1]]] - vertices[faces[:, local_vertex]]
        dot = np.einsum("ij,ij->i", u, v)
        cross_norm = np.linalg.norm(np.cross(u, v), axis=1)
        angles = np.arctan2(cross_norm, dot)
        np.add.at(angle_sums, faces[:, local_vertex], angles)
        cotangents = dot / cross_norm
        for left, right, cotangent in zip(
            faces[:, opposite[0]], faces[:, opposite[1]], cotangents, strict=True
        ):
            edge = (min(int(left), int(right)), max(int(left), int(right)))
            edge_weights[edge] = edge_weights.get(edge, 0.0) + float(cotangent)

    mean_vector = np.zeros((n_vertices, 3), dtype=np.float64)
    for (left, right), weight in edge_weights.items():
        contribution = weight * (vertices[left] - vertices[right])
        mean_vector[left] += contribution
        mean_vector[right] -= contribution
    mean_vector /= 2.0 * areas[:, None]

    vertex_normals = np.zeros((n_vertices, 3), dtype=np.float64)
    np.add.at(vertex_normals, faces.ravel(), np.repeat(face_cross, 3, axis=0))
    normal_lengths = np.linalg.norm(vertex_normals, axis=1)
    if np.any(normal_lengths <= 0):
        raise ValueError("mesh has an undefined vertex normal")
    vertex_normals /= normal_lengths[:, None]
    mean = 0.5 * np.einsum("ij,ij->i", mean_vector, vertex_normals)
    gaussian = (2.0 * np.pi - angle_sums) / areas
    curvature = np.column_stack((mean, gaussian))
    if not np.isfinite(curvature).all():
        raise ValueError("mesh curvature is nonfinite")
    return curvature, areas


def map_vertices(
    values: NDArray[np.floating],
    areas: NDArray[np.floating],
    owner: NDArray[np.integer],
    n_atoms: int,
) -> tuple[NDArray[np.floating], NDArray[np.bool_]]:
    """Compute area-weighted atom descriptors and their observation mask."""

    values = np.asarray(values, dtype=np.float64)
    areas = np.asarray(areas, dtype=np.float64)
    owner = np.asarray(owner, dtype=np.int64)
    if values.ndim != 2:
        raise ValueError("values must have shape (vertices, descriptors)")
    if values.shape[0] == 0:
        raise ValueError("surface vertex mapping cannot aggregate an empty surface")
    if areas.shape != (values.shape[0],) or owner.shape != (values.shape[0],):
        raise ValueError("areas and owner must have one entry per vertex")
    if n_atoms < 0 or np.any(owner < 0) or np.any(owner >= n_atoms):
        raise ValueError("owner index is outside the atom output")
    if not np.isfinite(values).all() or not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError("vertex values must be finite and areas must be finite and positive")

    sums = np.zeros((n_atoms, values.shape[1]), dtype=np.float64)
    weights = np.zeros(n_atoms, dtype=np.float64)
    np.add.at(sums, owner, values * areas[:, None])
    np.add.at(weights, owner, areas)
    valid = np.broadcast_to(weights[:, None] > 0, sums.shape).copy()
    output = np.divide(
        sums,
        weights[:, None],
        out=np.zeros_like(sums),
        where=weights[:, None] > 0,
    )
    return output, valid


__all__ = ["map_msms_owners", "map_vertices", "mesh_descriptors", "parse_msms_mesh"]
