"""Per-graph surface encoding and pooling."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from .grasp_core import GAT_model
from .schema import validate_graph


DEFAULT_CONFIG: dict[str, Any] = {
    "hidden_dim": 64,
    "group_layers": 12,
    "GAT_heads": 4,
    "drop_prob": 0.1,
    "weight_groups": 1,
    "GAT_aggr": "mean",
}


class SurfaceEncoder(nn.Module):
    """Encode validated atom graphs independently and pool their surfaces."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        unknown = set(config) - set(DEFAULT_CONFIG)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown encoder config field(s): {names}")
        self.config = {**DEFAULT_CONFIG, **config}
        self.core = GAT_model(input_dim=75, output_dim=5, **self.config)

    def forward(self, graphs: list[Data]) -> list[dict[str, Tensor]]:
        outputs: list[dict[str, Tensor]] = []
        for graph in graphs:
            validate_graph(graph)
            predictions, reconstruction, messages = self.core(graph)

            visible = messages[graph.surf_mask]
            fingerprint = torch.cat((visible.mean(0), visible.max(0).values))
            residue_embeddings = messages.new_zeros(
                (graph.num_residues, messages.shape[1])
            )
            residue_valid = torch.zeros(
                graph.num_residues,
                dtype=torch.bool,
                device=messages.device,
            )
            for residue_number in range(graph.num_residues):
                take = graph.surf_mask & (graph.residue_index == residue_number)
                if take.any():
                    residue_embeddings[residue_number] = messages[take].mean(0)
                    residue_valid[residue_number] = True

            outputs.append(
                {
                    "descriptor_predictions": predictions,
                    "reconstruction": reconstruction,
                    "atom_embeddings": messages,
                    "residue_embeddings": residue_embeddings,
                    "residue_valid": residue_valid,
                    "global_fingerprint": fingerprint,
                }
            )
        return outputs
