"""Per-graph surface encoding and pooling."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from .grasp_core import GAT_model
from .masif.branch import MasifBranch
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

    def __init__(self, config: dict[str, Any], masif_config: dict[str, Any] | None = None):
        super().__init__()
        unknown = set(config) - set(DEFAULT_CONFIG)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown encoder config field(s): {names}")
        self.config = {**DEFAULT_CONFIG, **config}
        self.core = GAT_model(input_dim=75, output_dim=5, **self.config)
        self.masif = MasifBranch(masif_config) if masif_config is not None else None

    def forward(
        self, graphs: list[Data], masif: list[dict[str, Tensor]] | None = None
    ) -> list[dict[str, Tensor]]:
        if masif is not None:
            if len(masif) != len(graphs):
                raise ValueError("expected one MaSIF input per graph")
            if self.masif is None:
                raise ValueError("encoder was built without a MaSIF branch")

        outputs: list[dict[str, Tensor]] = []
        for position, graph in enumerate(graphs):
            validate_graph(graph)
            predictions, reconstruction, messages = self.core(graph)

            visible = messages[graph.surf_mask]
            grasp_fingerprint = torch.cat((visible.mean(0), visible.max(0).values))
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

            output = {
                "descriptor_predictions": predictions,
                "reconstruction": reconstruction,
                "atom_embeddings": messages,
                "residue_embeddings": residue_embeddings,
                "residue_valid": residue_valid,
                "global_fingerprint": grasp_fingerprint,
            }

            # The three fusion keys are only added when this encoder was built
            # with a MaSIF branch (masif_config was given to __init__). This
            # keeps encoders built without masif_config byte-for-byte
            # identical to the pre-fusion contract (same keys, same
            # global_fingerprint value) so every existing test that checks an
            # exact output key set keeps passing unmodified.
            if self.masif is not None:
                if masif is not None:
                    masif_output = self.masif(**masif[position])
                    masif_fingerprint = masif_output["masif_fingerprint"]
                    vertex_descriptors = masif_output["vertex_descriptors"]
                    global_fingerprint = torch.cat(
                        (grasp_fingerprint, masif_fingerprint)
                    )
                else:
                    masif_fingerprint = None
                    vertex_descriptors = None
                    global_fingerprint = grasp_fingerprint

                output["grasp_fingerprint"] = grasp_fingerprint
                output["masif_fingerprint"] = masif_fingerprint
                output["vertex_descriptors"] = vertex_descriptors
                output["global_fingerprint"] = global_fingerprint

            outputs.append(output)
        return outputs
