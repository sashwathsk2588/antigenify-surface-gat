"""Portable surface fingerprint export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Data

from .schema import feature_schema, validate_graph


_OUTPUT_KEYS = (
    "descriptor_predictions",
    "reconstruction",
    "atom_embeddings",
    "residue_embeddings",
    "residue_valid",
    "global_fingerprint",
)

# Present only when the encoder was built with a MaSIF branch. Exported when
# present and non-None; otherwise export behaves exactly as before fusion.
_OPTIONAL_FUSION_KEYS = (
    "grasp_fingerprint",
    "masif_fingerprint",
    "vertex_descriptors",
)


def _validate_metadata(metadata: dict[str, Any]) -> None:
    for field in ("config_hash", "checkpoint_hash"):
        value = metadata.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"metadata {field} must be a non-empty string")
    if not isinstance(metadata.get("provenance"), dict):
        raise ValueError("metadata provenance must be a dictionary")


def _validate_output(graph: Data, output: dict[str, Tensor]) -> None:
    missing = set(_OUTPUT_KEYS) - set(output)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"output is missing tensor(s): {names}")
    if any(not isinstance(output[name], Tensor) for name in _OUTPUT_KEYS):
        raise ValueError("all exported outputs must be torch.Tensor values")

    atom_embeddings = output["atom_embeddings"]
    hidden_dim = atom_embeddings.shape[1] if atom_embeddings.ndim == 2 else -1
    expected_shapes = {
        "descriptor_predictions": (graph.num_nodes, 5),
        "reconstruction": (graph.num_nodes, 75),
        "atom_embeddings": (graph.num_nodes, hidden_dim),
        "residue_embeddings": (graph.num_residues, hidden_dim),
        "residue_valid": (graph.num_residues,),
    }
    for name, expected in expected_shapes.items():
        if tuple(output[name].shape) != expected:
            raise ValueError(
                f"output {name} must have shape {expected}, got {tuple(output[name].shape)}"
            )
    if output["residue_valid"].dtype != torch.bool:
        raise ValueError("output residue_valid must have dtype torch.bool")

    global_fingerprint_shape = tuple(output["global_fingerprint"].shape)
    grasp_only_shape = (2 * hidden_dim,)
    fused_shape = (2 * hidden_dim + 160,)
    if global_fingerprint_shape not in (grasp_only_shape, fused_shape):
        raise ValueError(
            "output global_fingerprint must have shape "
            f"{grasp_only_shape} or {fused_shape}, got {global_fingerprint_shape}"
        )


def export_fingerprint(
    path: Path,
    graph: Data,
    output: dict[str, Tensor],
    metadata: dict[str, Any],
) -> None:
    """Write numeric tensors to NPZ and identities/provenance to JSON."""
    destination = Path(path)
    if destination.suffix != ".npz":
        raise ValueError("export path must end in .npz")
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a dictionary")

    validate_graph(graph)
    _validate_metadata(metadata)
    _validate_output(graph, output)

    manifest = {
        **metadata,
        "graph_schema": feature_schema(),
        "structure_id": graph.structure_id,
        "feature_hash": graph.feature_hash,
        "atom_ids": list(graph.atom_ids),
        "num_residues": graph.num_residues,
        "surf_mask": graph.surf_mask.detach().cpu().tolist(),
        "target_valid": graph.target_valid.detach().cpu().tolist(),
        "residue_index": graph.residue_index.detach().cpu().tolist(),
        "residue_valid": output["residue_valid"].detach().cpu().tolist(),
    }
    fused = isinstance(output.get("masif_fingerprint"), Tensor)
    if "masif_fingerprint" in output:
        manifest["masif_fused"] = fused
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True)

    arrays = {
        name: output[name].detach().cpu().numpy() for name in _OUTPUT_KEYS
    }
    for name in _OPTIONAL_FUSION_KEYS:
        value = output.get(name)
        if isinstance(value, Tensor):
            arrays[name] = value.detach().cpu().numpy()
    arrays.update(
        surf_mask=graph.surf_mask.detach().cpu().numpy(),
        target_valid=graph.target_valid.detach().cpu().numpy(),
        residue_index=graph.residue_index.detach().cpu().numpy(),
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    destination.with_suffix(".json").write_text(manifest_text + "\n", encoding="utf-8")
