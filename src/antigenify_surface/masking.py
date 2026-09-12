"""Deterministic corruption of observed surface descriptors.

Retained for the random-masking leakage-measurement ablation (spec section
7.3, ablation 6); it is not the primary training objective — see
``patch_masking.py`` for the contiguous geodesic masker used for that.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
from torch_geometric.data import Data


def _channel_entries(schema: dict[str, Any]) -> list[dict[str, Any]]:
    entries = schema.get("channels", [])
    return [entry for entry in entries if isinstance(entry, dict)]


def _resolve_indices(
    specifications: Iterable[Any],
    schema: dict[str, Any],
    width: int,
) -> list[int]:
    entries = _channel_entries(schema)
    resolved: list[int] = []
    for specification in specifications:
        if isinstance(specification, int) and not isinstance(specification, bool):
            candidates = [specification]
        elif isinstance(specification, str):
            candidates = [entry["index"] for entry in entries if entry.get("name") == specification]
        elif isinstance(specification, dict) and isinstance(specification.get("index"), int):
            candidates = [specification["index"]]
        elif isinstance(specification, dict) and isinstance(specification.get("name"), str):
            candidates = [entry["index"] for entry in entries if entry.get("name") == specification["name"]]
        else:
            raise ValueError(f"invalid channel specification: {specification!r}")
        if not candidates:
            raise ValueError(f"unknown channel specification: {specification!r}")
        for index in candidates:
            if not 0 <= index < width:
                raise ValueError(f"channel index {index} is outside feature width {width}")
            if index not in resolved:
                resolved.append(index)
    return resolved


def _descriptor_indices(schema: dict[str, Any], width: int, target_width: int) -> list[int]:
    descriptors = schema.get("descriptors")
    if descriptors is not None:
        indices = _resolve_indices(descriptors, schema, width)
    else:
        continuous = _resolve_indices(schema.get("continuous", []), schema, width)
        if len(continuous) < target_width:
            raise ValueError("schema does not identify all descriptor channels")
        indices = continuous[-target_width:]
    if len(indices) != target_width:
        raise ValueError(f"schema must identify {target_width} descriptor channels, got {len(indices)}")
    return indices


def _duplicate_indices(
    schema: dict[str, Any],
    descriptor_indices: list[int],
    width: int,
) -> list[int]:
    explicit = schema.get("duplicate_channels")
    if explicit is not None:
        return _resolve_indices(explicit, schema, width)

    entries = _channel_entries(schema)
    names_by_index = {entry.get("index"): entry.get("name") for entry in entries}
    descriptor_names = {names_by_index.get(index) for index in descriptor_indices}
    return [
        entry["index"]
        for entry in entries
        if entry.get("name") in descriptor_names and entry.get("index") not in descriptor_indices
    ]


def _indicator_indices(
    schema: dict[str, Any],
    section: str,
    width: int,
    target_width: int,
    *,
    infer_flat_corruption: bool = False,
) -> list[int]:
    specifications = schema.get(section)
    if specifications is not None:
        indices = _resolve_indices(specifications, schema, width)
    elif section == "corruption" and infer_flat_corruption:
        indices = list(range(width - target_width, width))
    else:
        indices = []
    if section == "corruption" and infer_flat_corruption and len(indices) != target_width:
        raise ValueError(f"schema must identify {target_width} corruption channels, got {len(indices)}")
    return indices


def mask_graph(
    g: Data,
    schema: dict[str, Any],
    generator: torch.Generator,
    rate: float = 0.15,
) -> tuple[Data, torch.Tensor, torch.Tensor]:
    """Clone *g* and hide target-bearing channels on sampled surface atoms."""
    if not isinstance(g, Data):
        raise TypeError("g must be torch_geometric.data.Data")
    if not isinstance(generator, torch.Generator):
        raise TypeError("generator must be a torch.Generator")
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or not 0 <= rate <= 1:
        raise ValueError("rate must be finite and between 0 and 1")
    if not isinstance(getattr(g, "x", None), torch.Tensor) or g.x.ndim != 2:
        raise ValueError("g.x must have shape [N, C]")
    num_nodes, width = g.x.shape
    target_valid = getattr(g, "target_valid", None)
    surf_mask = getattr(g, "surf_mask", None)
    if not isinstance(target_valid, torch.Tensor) or target_valid.dtype != torch.bool or target_valid.ndim != 2:
        raise ValueError("g.target_valid must be a boolean tensor with shape [N, T]")
    if target_valid.shape[0] != num_nodes:
        raise ValueError("g.target_valid must have the same node count as g.x")
    if not isinstance(surf_mask, torch.Tensor) or surf_mask.dtype != torch.bool or surf_mask.shape != (num_nodes,):
        raise ValueError("g.surf_mask must be a boolean tensor with shape [N]")

    eligible = (surf_mask & target_valid.any(dim=1)).detach().cpu()
    eligible_indices = torch.nonzero(eligible, as_tuple=False).flatten()
    if eligible_indices.numel() == 0:
        raise ValueError("graph has no eligible surface atom with a valid target")

    sampled = torch.rand(eligible_indices.numel(), generator=generator) < float(rate)
    if not sampled.any():
        forced = torch.randint(eligible_indices.numel(), (1,), generator=generator)
        sampled[forced] = True
    selected_cpu = eligible_indices[sampled]
    selected = torch.zeros(num_nodes, dtype=torch.bool, device=g.x.device)
    selected[selected_cpu.to(device=g.x.device)] = True

    target_width = target_valid.shape[1]
    descriptor_indices = _descriptor_indices(schema, width, target_width)
    duplicate_indices = _duplicate_indices(schema, descriptor_indices, width)
    hidden_indices = list(dict.fromkeys([*descriptor_indices, *duplicate_indices]))
    corruption_indices = _indicator_indices(
        schema,
        "corruption",
        width,
        target_width,
        infer_flat_corruption=True,
    )

    corrupt = g.clone()
    reconstruction_mask = torch.zeros((num_nodes, width), dtype=torch.bool, device=g.x.device)
    row_indices = torch.nonzero(selected, as_tuple=False).flatten()
    hidden = torch.tensor(hidden_indices, dtype=torch.long, device=g.x.device)
    corruption = torch.tensor(corruption_indices, dtype=torch.long, device=g.x.device)
    reconstruction_mask[row_indices[:, None], hidden[None, :]] = True
    corrupt.x[row_indices[:, None], hidden[None, :]] = 0
    corrupt.x[row_indices[:, None], corruption[None, :]] = 1

    target_mask = selected[:, None].expand(-1, target_width).clone()
    return corrupt, target_mask, reconstruction_mask


__all__ = ["mask_graph"]
