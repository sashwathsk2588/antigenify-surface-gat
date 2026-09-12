"""Deterministic GrASP-compatible surface graph assembly."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
import torch
from torch_geometric.data import Data

from antigenify_surface.preparation import PreparedAtoms
from antigenify_surface.schema import feature_schema, validate_graph


def radius_edges(xyz: NDArray[np.floating], cutoff: float) -> NDArray[np.int64]:
    """Return sorted bidirectional radius edges, excluding self/coincident pairs."""

    coordinates = np.asarray(xyz)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(f"xyz must have shape [N, 3], got {coordinates.shape}")
    if not np.isfinite(coordinates).all():
        raise ValueError("xyz contains nonfinite coordinates")
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be finite and positive")
    candidate_pairs = sorted(cKDTree(coordinates).query_pairs(cutoff))
    coincident = [
        (first, second)
        for first, second in candidate_pairs
        if np.linalg.norm(coordinates[first] - coordinates[second]) == 0
    ]
    if coincident:
        raise ValueError(f"xyz contains coincident distinct atoms: {coincident[0]}")
    pairs = candidate_pairs
    directed = sorted(pairs + [(second, first) for first, second in pairs])
    return np.asarray(directed, dtype=np.int64).reshape(-1, 2).T


def bind_legacy_features(
    atoms: PreparedAtoms,
    legacy: NDArray[np.floating],
    legacy_schema: dict[str, Any],
) -> tuple[PreparedAtoms, NDArray[np.floating]]:
    """Join legacy rows to a heavy view by stable ID and record the binding.

    Production callers must pass the schema returned beside ``legacy_features``.
    The returned atoms and matrix form the only positional input accepted by
    :func:`build_graph`.
    """

    atoms.validate()
    values = np.asarray(legacy)
    source_ids = legacy_schema.get("atom_ids")
    if not isinstance(source_ids, list) or any(not isinstance(item, str) for item in source_ids):
        raise ValueError("legacy schema.atom_ids must be a list of stable IDs")
    if values.shape != (len(source_ids), 59):
        raise ValueError(
            f"legacy features must have shape ({len(source_ids)}, 59), got {values.shape}"
        )
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("legacy schema.atom_ids must be unique")
    if set(source_ids) != set(atoms.ids):
        raise ValueError("legacy schema.atom_ids do not match the heavy atom view")
    positions = {atom_id: index for index, atom_id in enumerate(source_ids)}
    aligned = values[[positions[atom_id] for atom_id in atoms.ids]].copy()
    provenance = deepcopy(atoms.provenance)
    provenance["legacy_atom_ids"] = list(atoms.ids)
    bound = PreparedAtoms(
        list(atoms.ids), atoms.xyz.copy(), atoms.radii.copy(), atoms.charges.copy(),
        atoms.residue_index.copy(), provenance,
    )
    bound.validate()
    return bound, aligned


def _validated_inputs(
    atoms: PreparedAtoms,
    legacy: NDArray[np.floating],
    descriptors: NDArray[np.floating],
    valid: NDArray[np.bool_],
    feature_hash: str,
    sasa_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    atoms.validate()
    count = len(atoms.ids)
    if len(set(atoms.ids)) != count or atoms.ids != sorted(atoms.ids):
        raise ValueError("heavy atom IDs must be unique and sorted")
    if atoms.provenance.get("legacy_atom_ids") != atoms.ids:
        raise ValueError("legacy_atom_ids must explicitly match the heavy atom view")
    legacy_values = np.asarray(legacy)
    targets = np.asarray(descriptors)
    target_valid = np.asarray(valid)
    if legacy_values.shape != (count, 59):
        raise ValueError(f"legacy must have shape ({count}, 59), got {legacy_values.shape}")
    if targets.shape != (count, 5):
        raise ValueError(f"descriptors must have shape ({count}, 5), got {targets.shape}")
    if target_valid.shape != (count, 5) or target_valid.dtype != np.bool_:
        raise ValueError(f"valid must be a boolean array with shape ({count}, 5)")
    if not np.isfinite(legacy_values).all():
        raise ValueError("legacy contains nonfinite features")
    if not np.isfinite(targets[target_valid]).all():
        raise ValueError("descriptors contain nonfinite valid targets")
    if not isinstance(feature_hash, str) or not feature_hash:
        raise ValueError("feature_hash must be a non-empty string")
    if not np.isfinite(sasa_threshold) or sasa_threshold < 0:
        raise ValueError("sasa_threshold must be finite and nonnegative")
    return legacy_values, targets, target_valid


def _normalized_bonds(
    bonds: dict[tuple[int, int], int], count: int
) -> dict[tuple[int, int], int]:
    if not isinstance(bonds, dict):
        raise ValueError("bonds must be a dictionary")
    normalized: dict[tuple[int, int], int] = {}
    for endpoints, category in bonds.items():
        if (
            not isinstance(endpoints, tuple) or len(endpoints) != 2
            or any(isinstance(index, bool) or not isinstance(index, (int, np.integer)) for index in endpoints)
        ):
            raise ValueError("bond keys must be pairs of atom indices")
        first, second = map(int, endpoints)
        if min(first, second) < 0 or max(first, second) >= count:
            raise ValueError(f"invalid bond endpoints {endpoints}")
        if isinstance(category, bool) or not isinstance(category, (int, np.integer)) or not 0 <= int(category) <= 5:
            raise ValueError(f"invalid bond category {category}")
        if (first == second) != (int(category) == 5):
            raise ValueError("self-loop category 5 must correspond exactly to identical endpoints")
        key = tuple(sorted((first, second)))
        if key in normalized and normalized[key] != int(category):
            raise ValueError(f"conflicting bond categories for {key}")
        normalized[key] = int(category)
    return normalized


def build_graph(
    atoms: PreparedAtoms,
    legacy: NDArray[np.floating],
    descriptors: NDArray[np.floating],
    valid: NDArray[np.bool_],
    bonds: dict[tuple[int, int], int],
    feature_hash: str,
    cutoff: float = 5.0,
    sasa_threshold: float = 0.01,
) -> Data:
    """Build and validate the one-hop legacy-SASA surface graph."""

    legacy_values, targets, target_valid = _validated_inputs(
        atoms, legacy, descriptors, valid, feature_hash, sasa_threshold
    )
    structure_id = atoms.provenance.get("structure_id")
    if not isinstance(structure_id, str) or not structure_id:
        raise ValueError("PreparedAtoms provenance requires a non-empty structure_id")
    normalized_bonds = _normalized_bonds(bonds, len(atoms.ids))
    full_edges = radius_edges(atoms.xyz, cutoff)
    degree = np.bincount(full_edges[0], minlength=len(atoms.ids)).astype(np.float64)

    schema = feature_schema()
    legacy_sasa_index = next(
        entry["index"] for entry in schema["upstream"] if entry["name"] == "sasa"
    )
    full_surface = legacy_values[:, legacy_sasa_index] > sasa_threshold
    if not full_surface.any():
        raise ValueError("legacy SASA threshold selects no surface atoms")
    retained_mask = full_surface.copy()
    if full_edges.shape[1]:
        retained_mask[full_edges[1, full_surface[full_edges[0]]]] = True
    retained = np.flatnonzero(retained_mask)
    if retained.size < 2:
        raise ValueError("surface neighborhood retains fewer than two nodes")

    old_to_new = np.full(len(atoms.ids), -1, dtype=np.int64)
    old_to_new[retained] = np.arange(retained.size, dtype=np.int64)
    keep_edge = retained_mask[full_edges[0]] & retained_mask[full_edges[1]]
    selected_full_edges = full_edges[:, keep_edge]
    selected_edges = old_to_new[selected_full_edges]

    edge_features = np.zeros((selected_edges.shape[1], 7), dtype=np.float64)
    for edge_number, (first, second) in enumerate(selected_full_edges.T):
        distance = np.linalg.norm(atoms.xyz[first] - atoms.xyz[second])
        edge_features[edge_number, 0] = 1.0 - distance / cutoff
        category = normalized_bonds.get(tuple(sorted((int(first), int(second)))), 4)
        edge_features[edge_number, 1 + category] = 1.0

    model_targets = targets.copy()
    model_targets[~target_valid] = 0.0
    features = np.column_stack(
        (
            legacy_values,
            degree,
            model_targets,
            target_valid.astype(np.float64),
            np.zeros_like(model_targets),
        )
    )[retained]
    original_residue_index = np.asarray(atoms.residue_index, dtype=np.int64)[retained]
    residue_ids = sorted(set(original_residue_index.tolist()))
    residue_mapping = {source: dense for dense, source in enumerate(residue_ids)}
    dense_residue_index = np.asarray(
        [residue_mapping[source] for source in original_residue_index], dtype=np.int64
    )
    graph = Data(
        x=torch.as_tensor(features, dtype=torch.float32),
        edge_index=torch.as_tensor(selected_edges, dtype=torch.int64),
        edge_attr=torch.as_tensor(edge_features, dtype=torch.float32),
        pos=torch.as_tensor(np.asarray(atoms.xyz)[retained], dtype=torch.float32),
        y=torch.as_tensor(targets[retained], dtype=torch.float32),
        target_valid=torch.as_tensor(target_valid[retained], dtype=torch.bool),
        surf_mask=torch.as_tensor(full_surface[retained], dtype=torch.bool),
        residue_index=torch.as_tensor(dense_residue_index, dtype=torch.int64),
        source_residue_index=torch.as_tensor(original_residue_index, dtype=torch.int64),
        source_atom_index=torch.as_tensor(retained, dtype=torch.int64),
        num_residues=len(residue_ids),
        atom_ids=[atoms.ids[index] for index in retained],
        structure_id=structure_id,
        feature_hash=feature_hash,
    )
    validate_graph(graph)
    return graph


__all__ = ["bind_legacy_features", "build_graph", "radius_edges"]
