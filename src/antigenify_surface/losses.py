"""Typed objectives for masked surface representation learning."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F
from torch_geometric.data import Data

from .masking import _channel_entries, _descriptor_indices, _indicator_indices, _resolve_indices


def _categorical_groups(schema: dict[str, Any], width: int) -> list[list[int]]:
    groups: list[list[int]] = []
    entries = _channel_entries(schema)
    for specification in schema.get("categorical_groups", []):
        if isinstance(specification, str):
            indices = [entry["index"] for entry in entries if entry.get("group") == specification]
            if not indices:
                raise ValueError(f"unknown categorical group: {specification!r}")
        elif isinstance(specification, dict) and "channels" in specification:
            indices = _resolve_indices(specification["channels"], schema, width)
        else:
            indices = _resolve_indices(specification, schema, width)
        if len(indices) < 2:
            raise ValueError("categorical groups must contain at least two channels")
        groups.append(indices)
    return groups


def _binary_indices(schema: dict[str, Any], width: int) -> set[int]:
    if "binary" in schema:
        return set(_resolve_indices(schema["binary"], schema, width))
    return {
        entry["index"]
        for entry in _channel_entries(schema)
        if entry.get("kind") == "binary" and 0 <= entry.get("index", -1) < width
    }


def _target_names(schema: dict[str, Any], width: int, target_width: int) -> list[str]:
    descriptors = schema.get("descriptors")
    if descriptors is None:
        return [f"target_{index}" for index in range(target_width)]
    indices = _descriptor_indices(schema, width, target_width)
    names_by_index = {
        entry["index"]: entry["name"]
        for entry in _channel_entries(schema)
        if isinstance(entry.get("index"), int) and isinstance(entry.get("name"), str)
    }
    names = []
    for target_index, (index, specification) in enumerate(zip(indices, descriptors)):
        if isinstance(specification, dict) and isinstance(specification.get("name"), str):
            name = specification["name"]
        elif isinstance(specification, str):
            name = specification
        else:
            name = names_by_index.get(index, f"target_{target_index}")
        names.append(name)
    return names


def surface_loss(
    pred: torch.Tensor,
    recon: torch.Tensor,
    clean: Data,
    target_mask: torch.Tensor,
    reconstruction_mask: torch.Tensor,
    schema: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Return equally weighted target losses plus typed reconstruction loss."""
    if not isinstance(getattr(clean, "x", None), torch.Tensor) or clean.x.ndim != 2:
        raise ValueError("clean.x must have shape [N, C]")
    if not isinstance(getattr(clean, "y", None), torch.Tensor) or clean.y.ndim != 2:
        raise ValueError("clean.y must have shape [N, T]")
    if not isinstance(getattr(clean, "target_valid", None), torch.Tensor):
        raise ValueError("clean.target_valid must be a tensor")
    num_nodes, width = clean.x.shape
    target_width = clean.y.shape[1]
    expected_target_shape = (num_nodes, target_width)
    if pred.shape != expected_target_shape:
        raise ValueError(f"pred must have shape {expected_target_shape}")
    if clean.target_valid.dtype != torch.bool or clean.target_valid.shape != expected_target_shape:
        raise ValueError(f"clean.target_valid must be boolean with shape {expected_target_shape}")
    if target_mask.dtype != torch.bool or target_mask.shape != expected_target_shape:
        raise ValueError(f"target_mask must be boolean with shape {expected_target_shape}")
    if recon.shape != (num_nodes, width):
        raise ValueError(f"recon must have shape {(num_nodes, width)}")
    if reconstruction_mask.dtype != torch.bool or reconstruction_mask.shape != (num_nodes, width):
        raise ValueError(f"reconstruction_mask must be boolean with shape {(num_nodes, width)}")

    target_losses: list[torch.Tensor] = []
    result: dict[str, torch.Tensor] = {}
    for index, name in enumerate(_target_names(schema, width, target_width)):
        active = target_mask[:, index] & clean.target_valid[:, index]
        if active.any():
            loss = (pred[active, index] - clean.y[active, index]).square().mean()
            target_losses.append(loss)
        else:
            loss = pred[:, index].sum() * 0
        result[name] = loss
    if not target_losses:
        raise ValueError("no valid masked targets")
    primary = torch.stack(target_losses).mean()

    active_reconstruction = reconstruction_mask.clone()
    validity_indices = _indicator_indices(schema, "validity", width, target_width)
    corruption_indices = _indicator_indices(schema, "corruption", width, target_width)
    active_reconstruction[:, [*validity_indices, *corruption_indices]] = False
    for target_index, descriptor_index in enumerate(
        _descriptor_indices(schema, width, target_width)
    ):
        active_reconstruction[:, descriptor_index] &= clean.target_valid[:, target_index]

    categorical_groups = _categorical_groups(schema, width)
    categorical_indices = {index for group in categorical_groups for index in group}
    binary_indices = _binary_indices(schema, width) - categorical_indices
    auxiliary_terms: list[torch.Tensor] = []

    for group in categorical_groups:
        group_mask = active_reconstruction[:, group].any(dim=1)
        if group_mask.any():
            target = clean.x[group_mask][:, group].argmax(dim=1)
            auxiliary_terms.append(F.cross_entropy(recon[group_mask][:, group], target))
        active_reconstruction[:, group] = False

    if binary_indices:
        binary = sorted(binary_indices)
        binary_mask = active_reconstruction[:, binary]
        if binary_mask.any():
            auxiliary_terms.append(
                F.binary_cross_entropy_with_logits(
                    recon[:, binary][binary_mask],
                    clean.x[:, binary][binary_mask],
                )
            )
        active_reconstruction[:, binary] = False

    if active_reconstruction.any():
        auxiliary_terms.append(
            (recon[active_reconstruction] - clean.x[active_reconstruction]).square().mean()
        )

    auxiliary = torch.stack(auxiliary_terms).mean() if auxiliary_terms else recon.sum() * 0
    result.update(primary=primary, auxiliary=auxiliary, total=primary + 0.1 * auxiliary)
    return result


__all__ = ["surface_loss"]
