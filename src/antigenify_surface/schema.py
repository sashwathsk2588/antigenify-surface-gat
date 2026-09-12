"""Versioned feature metadata and validation for surface atom graphs."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
from torch_geometric.data import Data


_RESIDUES = (
    "ala", "arg", "asn", "asp", "cys", "gln", "glu", "gly", "his", "ile",
    "leu", "lys", "met", "phe", "pro", "ser", "thr", "trp", "tyr", "val",
)


def _channel(name: str, group: str, meaning: str, unit: str, kind: str) -> dict[str, Any]:
    return {"name": name, "group": group, "meaning": meaning, "unit": unit, "kind": kind}


_UPSTREAM = tuple(
    [_channel(f"residue_{name}", "residue_identity", f"Residue is {name.upper()}", "1", "binary") for name in _RESIDUES]
    + [
        _channel("residue_polar", "residue_polarity", "Upstream polar-residue indicator", "1", "binary"),
        _channel("residue_nonpolar", "residue_polarity", "Upstream nonpolar-residue indicator", "1", "binary"),
        _channel("residue_acidic", "residue_acid_base", "Upstream acidic-residue indicator", "1", "binary"),
        _channel("residue_basic", "residue_acid_base", "Upstream basic-residue indicator", "1", "binary"),
        _channel("residue_neutral", "residue_acid_base", "Upstream neutral-residue indicator", "1", "binary"),
        _channel("residue_charge_positive", "residue_charge", "Upstream positive-residue indicator", "1", "binary"),
        _channel("residue_charge_negative", "residue_charge", "Upstream negative-residue indicator", "1", "binary"),
        _channel("residue_charge_neutral", "residue_charge", "Upstream neutral-charge residue indicator", "1", "binary"),
        _channel("element_c", "element", "Atom element is carbon", "1", "binary"),
        _channel("element_n", "element", "Atom element is nitrogen", "1", "binary"),
        _channel("element_o", "element", "Atom element is oxygen", "1", "binary"),
        _channel("element_s", "element", "Atom element is sulfur", "1", "binary"),
    ]
    + [
        _channel(
            f"radial_density_{radius}_angstrom",
            "radial_density",
            f"Cumulative neighboring-atom density inside a {radius} angstrom sphere",
            "atoms/angstrom^3",
            "continuous",
        )
        for radius in range(2, 11)
    ]
    + [
        _channel(
            "sasa",
            "geometry",
            "GrASP hydrogen-aggregated MDTraj atomic solvent-accessible surface area, converted from upstream nm^2",
            "angstrom^2",
            "continuous",
        ),
        _channel("formal_charge", "chemistry", "RDKit formal charge", "elementary_charge", "continuous"),
        _channel("heavy_atom_degree", "chemistry", "Number of bonds to heavy atoms", "count", "continuous"),
        _channel("in_ring", "ring_membership", "Atom is in a ring", "1", "binary"),
        _channel("not_in_ring", "ring_membership", "Atom is not in a ring", "1", "binary"),
        _channel("aromatic", "aromaticity", "Atom is aromatic", "1", "binary"),
        _channel("not_aromatic", "aromaticity", "Atom is not aromatic", "1", "binary"),
        _channel("atomic_mass", "chemistry", "RDKit atomic mass", "dalton", "continuous"),
        _channel("hybridization_sp2", "hybridization", "RDKit SP2 hybridization", "1", "binary"),
        _channel("hybridization_sp3", "hybridization", "RDKit SP3 hybridization", "1", "binary"),
        _channel("acceptor", "acceptor", "RDKit hydrogen-bond acceptor", "1", "binary"),
        _channel("not_acceptor", "acceptor", "Not an RDKit hydrogen-bond acceptor", "1", "binary"),
        _channel("donor", "donor", "RDKit hydrogen-bond donor", "1", "binary"),
        _channel("not_donor", "donor", "Not an RDKit hydrogen-bond donor", "1", "binary"),
        _channel("hydrophobe", "hydrophobe", "RDKit hydrophobe feature", "1", "binary"),
        _channel("not_hydrophobe", "hydrophobe", "Not an RDKit hydrophobe feature", "1", "binary"),
        _channel("lumped_hydrophobe", "lumped_hydrophobe", "RDKit lumped-hydrophobe feature", "1", "binary"),
        _channel("not_lumped_hydrophobe", "lumped_hydrophobe", "Not an RDKit lumped-hydrophobe feature", "1", "binary"),
        _channel("graph_degree", "topology", "Degree before surface-subgraph extraction", "count", "continuous"),
    ]
)

_DESCRIPTORS = (
    _channel("mean_curvature", "descriptor", "Area-weighted mean curvature on the oriented solvent-excluded surface", "angstrom^-1", "continuous"),
    _channel("gaussian_curvature", "descriptor", "Area-weighted Gaussian curvature on the solvent-excluded surface", "angstrom^-2", "continuous"),
    _channel("electrostatic_potential", "descriptor", "Electrostatic potential sampled on the solvent-excluded surface", "provider_native", "continuous"),
    _channel("sasa", "descriptor", "Atomic solvent-accessible surface area", "angstrom^2", "continuous"),
    _channel("residue_hydropathy", "descriptor", "Residue hydropathy from the configured versioned scale", "scale_native", "continuous"),
)

_VALIDITY = tuple(
    _channel(f"{entry['name']}_valid", "validity", f"Whether {entry['name']} is observed", "1", "binary")
    for entry in _DESCRIPTORS
)
_CORRUPTION = tuple(
    _channel(f"{entry['name']}_corrupted", "corruption", f"Whether {entry['name']} was hidden for training", "1", "binary")
    for entry in _DESCRIPTORS
)


def _indexed(entries: tuple[dict[str, Any], ...], start: int) -> list[dict[str, Any]]:
    return [dict(entry, index=start + offset) for offset, entry in enumerate(entries)]


_SCHEMA = {
    "version": "grasp-masif-surface-v2",
    "source": {
        "name": "GrASP",
        "commit": "0a0125147aa8b5e8501155b7be57dcd2e887ae6e",
        "layout": "59 featurize_protein.py channels followed by pre-subgraph graph degree",
    },
    "upstream": _indexed(_UPSTREAM, 0),
    "descriptors": _indexed(_DESCRIPTORS, 60),
    "validity": _indexed(_VALIDITY, 65),
    "corruption": _indexed(_CORRUPTION, 70),
    "duplicate_channels": [
        "sasa",
        "hydrophobe",
        "not_hydrophobe",
        "lumped_hydrophobe",
        "not_lumped_hydrophobe",
    ],
    "edge_channels": [
        {"index": 0, "name": "distance_proximity", "meaning": "(cutoff - distance) / cutoff", "unit": "1"},
        {"index": 1, "name": "single_bond", "meaning": "Single-bond indicator", "unit": "1"},
        {"index": 2, "name": "double_bond", "meaning": "Double-bond indicator", "unit": "1"},
        {"index": 3, "name": "aromatic_bond", "meaning": "Aromatic-bond indicator", "unit": "1"},
        {"index": 4, "name": "amide_bond", "meaning": "Amide-bond indicator", "unit": "1"},
        {"index": 5, "name": "unknown_or_nonbonded", "meaning": "Unknown or nonbonded edge indicator", "unit": "1"},
        {"index": 6, "name": "self_loop", "meaning": "Self-loop edge indicator", "unit": "1"},
    ],
}
_SCHEMA["channels"] = _SCHEMA["upstream"] + _SCHEMA["descriptors"] + _SCHEMA["validity"] + _SCHEMA["corruption"]


def feature_schema() -> dict[str, Any]:
    """Return an independent copy of the versioned 75-channel feature schema."""
    return deepcopy(_SCHEMA)


def _label(g: Any) -> str:
    structure_id = getattr(g, "structure_id", None)
    return structure_id if isinstance(structure_id, str) and structure_id else "<unknown structure>"


def _fail(g: Any, field: str, detail: str) -> None:
    raise ValueError(f"{_label(g)}: {field} {detail}")


def _tensor(g: Any, field: str) -> torch.Tensor:
    value = getattr(g, field, None)
    if not isinstance(value, torch.Tensor):
        _fail(g, field, "must be a torch.Tensor")
    return value


def _shape_dtype(
    g: Any,
    field: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    display_field: str | None = None,
) -> torch.Tensor:
    value = _tensor(g, field)
    error_field = display_field or field
    if tuple(value.shape) != shape:
        _fail(g, error_field, f"must have shape {shape}, got {tuple(value.shape)}")
    if value.dtype != dtype:
        _fail(g, error_field, f"must have dtype {dtype}, got {value.dtype}")
    return value


def validate_graph(g: Data) -> None:
    """Raise ``ValueError`` unless *g* satisfies the surface graph contract."""
    if not isinstance(g, Data):
        _fail(g, "graph", "must be torch_geometric.data.Data")

    structure_id = getattr(g, "structure_id", None)
    if not isinstance(structure_id, str) or not structure_id:
        _fail(g, "structure_id", "must be a non-empty string")
    feature_hash = getattr(g, "feature_hash", None)
    if not isinstance(feature_hash, str) or not feature_hash:
        _fail(g, "feature_hash", "must be a non-empty string")

    x = _tensor(g, "x")
    if x.ndim != 2 or x.shape[1] != 75 or x.shape[0] < 1:
        _fail(g, "x", f"must have shape [N, 75] with N >= 1, got {tuple(x.shape)}")
    if x.dtype != torch.float32:
        _fail(g, "x", f"must have dtype torch.float32, got {x.dtype}")
    num_nodes = x.shape[0]

    edge_index = _tensor(g, "edge_index")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        _fail(g, "edge_index", f"must have shape [2, E], got {tuple(edge_index.shape)}")
    if edge_index.dtype != torch.int64:
        _fail(g, "edge_index", f"must have dtype torch.int64, got {edge_index.dtype}")
    edge_attr = _shape_dtype(g, "edge_attr", (edge_index.shape[1], 7), torch.float32)
    pos = _shape_dtype(g, "pos", (num_nodes, 3), torch.float32, display_field="pos coordinates")
    y = _shape_dtype(g, "y", (num_nodes, 5), torch.float32)
    target_valid = _shape_dtype(g, "target_valid", (num_nodes, 5), torch.bool)
    surf_mask = _shape_dtype(g, "surf_mask", (num_nodes,), torch.bool)
    residue_index = _shape_dtype(g, "residue_index", (num_nodes,), torch.int64)

    if edge_index.numel() and ((edge_index < 0).any() or (edge_index >= num_nodes).any()):
        _fail(g, "edge_index", f"contains node indices outside [0, {num_nodes})")
    if not torch.isfinite(edge_attr).all():
        _fail(g, "edge_attr", "contains nonfinite observed features")
    if not torch.isfinite(pos).all():
        _fail(g, "pos coordinates", "must be finite")
    if not surf_mask.any():
        _fail(g, "surf_mask", "must select at least one surface atom")

    atom_ids = getattr(g, "atom_ids", None)
    if not isinstance(atom_ids, list) or len(atom_ids) != num_nodes:
        _fail(g, "atom_ids", f"must be a list of {num_nodes} strings")
    if any(not isinstance(atom_id, str) or not atom_id for atom_id in atom_ids):
        _fail(g, "atom_ids", "must contain non-empty strings")
    if len(set(atom_ids)) != len(atom_ids):
        _fail(g, "atom_ids", "must be unique")

    num_residues = getattr(g, "num_residues", None)
    if isinstance(num_residues, bool) or not isinstance(num_residues, int) or num_residues < 1:
        _fail(g, "num_residues", "must be a positive integer")
    if (residue_index < 0).any():
        _fail(g, "residue_index", "must be nonnegative")
    present_residues = torch.unique(residue_index).cpu().tolist()
    if present_residues != list(range(len(present_residues))):
        _fail(g, "residue_index", "must be dense from zero")
    if len(present_residues) != num_residues:
        _fail(g, "num_residues", f"declares {num_residues}, but residue_index contains {len(present_residues)} residues")

    validity_channels = x[:, 65:70]
    corruption_channels = x[:, 70:75]
    if not torch.logical_or(validity_channels == 0, validity_channels == 1).all():
        _fail(g, "x validity indicators", "must be binary")
    if not torch.equal(validity_channels.bool(), target_valid):
        _fail(g, "x validity indicators", "must match target_valid")
    if not torch.logical_or(corruption_channels == 0, corruption_channels == 1).all():
        _fail(g, "x corruption indicators", "must be binary")

    if not torch.isfinite(x).all():
        _fail(g, "x", "must contain only finite model features")
    if not torch.isfinite(y[target_valid]).all():
        _fail(g, "y", "contains nonfinite valid targets")
