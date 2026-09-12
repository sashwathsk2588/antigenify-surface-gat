"""Spatially contiguous masking across the GrASP and MaSIF branches.

Random atom masking leaks: three of the five descriptor targets are supplied
to the MaSIF branch as inputs, and geodesic patches make a masked value
interpolable from its neighbours. Masking a contiguous geodesic region in both
branches at once removes both leaks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data


@dataclass(frozen=True)
class MaskedView:
    graph: Data
    atom_mask: Tensor
    vertex_mask: Tensor
    target_mask: Tensor
    reconstruction_mask: Tensor
    seed_vertex: int
    masif_features: Tensor | None


def _hidden_indices(schema: dict[str, Any]) -> list[int]:
    indices = [entry["index"] for entry in schema["descriptors"]]
    by_name = {entry["name"]: entry["index"] for entry in schema["channels"]}
    for name in schema.get("duplicate_channels", []):
        if name not in by_name:
            raise ValueError(f"duplicate channel {name!r} is absent from the schema")
        if by_name[name] not in indices:
            indices.append(by_name[name])
    return indices


def mask_contiguous_patch(
    g: Data,
    schema: dict[str, Any],
    *,
    vertex_owner: Tensor,
    vertex_rho: Tensor,
    generator: torch.Generator,
    mask_radius: float,
    masif_features: Tensor | None = None,
) -> MaskedView:
    """Hide one contiguous geodesic region in both branches simultaneously."""

    if not isinstance(g, Data):
        raise TypeError("g must be torch_geometric.data.Data")
    if not math.isfinite(mask_radius) or mask_radius <= 0:
        raise ValueError("mask_radius must be positive and finite")

    n_vertices = vertex_owner.shape[0]
    if vertex_rho.shape != (n_vertices, n_vertices):
        raise ValueError("vertex_rho must be a square geodesic distance matrix")

    num_atoms, width = g.x.shape
    if int(vertex_owner.max()) >= num_atoms or int(vertex_owner.min()) < 0:
        raise ValueError("vertex_owner index is outside the atom set")

    seed = int(torch.randint(n_vertices, (1,), generator=generator).item())
    vertex_mask = vertex_rho[seed] <= mask_radius

    atom_mask = torch.zeros(num_atoms, dtype=torch.bool)
    atom_mask[vertex_owner[vertex_mask]] = True
    if bool(atom_mask.all()):
        raise ValueError("no unmasked atoms remain; reduce mask_radius")

    # An atom is masked if it owns any masked vertex, so every vertex it owns
    # must also be masked; otherwise the MaSIF branch still sees the target.
    vertex_mask = vertex_mask | atom_mask[vertex_owner]

    hidden = torch.tensor(_hidden_indices(schema), dtype=torch.long, device=g.x.device)
    corruption = torch.tensor(
        [entry["index"] for entry in schema["corruption"]],
        dtype=torch.long,
        device=g.x.device,
    )

    corrupt = g.clone()
    rows = torch.nonzero(atom_mask, as_tuple=False).flatten().to(g.x.device)
    reconstruction_mask = torch.zeros((num_atoms, width), dtype=torch.bool, device=g.x.device)
    reconstruction_mask[rows[:, None], hidden[None, :]] = True
    corrupt.x[rows[:, None], hidden[None, :]] = 0
    corrupt.x[rows[:, None], corruption[None, :]] = 1

    target_width = g.target_valid.shape[1]
    target_mask = atom_mask.to(g.x.device)[:, None].expand(-1, target_width).clone()
    if not bool((target_mask & g.target_valid).any()):
        raise ValueError("masked region contains no valid descriptor target")

    masked_features = None
    if masif_features is not None:
        masked_features = masif_features.clone()
        masked_features[vertex_mask] = 0

    return MaskedView(
        graph=corrupt,
        atom_mask=atom_mask,
        vertex_mask=vertex_mask,
        target_mask=target_mask,
        reconstruction_mask=reconstruction_mask,
        seed_vertex=seed,
        masif_features=masked_features,
    )


__all__ = ["MaskedView", "mask_contiguous_patch"]
