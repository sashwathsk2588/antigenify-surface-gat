"""MaSIF geodesic branch and surface pooling."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from .layers import GeodesicConv

DEFAULT_MASIF_CONFIG: dict[str, Any] = {
    "in_channels": 5,
    "descriptor_dim": 80,
    "n_thetas": 16,
    "n_rhos": 5,
    "max_rho": 9.0,
    "n_rotations": 16,
}


class MasifBranch(nn.Module):
    """Encode geodesic patches and pool them into a surface fingerprint."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        unknown = set(config) - set(DEFAULT_MASIF_CONFIG)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown MaSIF config field(s): {names}")
        self.config = {**DEFAULT_MASIF_CONFIG, **config}
        self.conv = GeodesicConv(
            in_channels=self.config["in_channels"],
            out_channels=self.config["descriptor_dim"],
            n_thetas=self.config["n_thetas"],
            n_rhos=self.config["n_rhos"],
            max_rho=self.config["max_rho"],
            n_rotations=self.config["n_rotations"],
        )

    def forward(
        self,
        features: Tensor,
        rho: Tensor,
        theta: Tensor,
        mask: Tensor,
        vertex_valid: Tensor,
    ) -> dict[str, Tensor]:
        if vertex_valid.dtype != torch.bool or vertex_valid.shape != features.shape[:1]:
            raise ValueError("vertex_valid must be a boolean tensor with shape [P]")
        if not bool(vertex_valid.any()):
            raise ValueError("no valid surface: cannot pool an empty vertex set")

        descriptors = self.conv(features, rho, theta, mask)
        visible = descriptors[vertex_valid]
        fingerprint = torch.cat((visible.mean(0), visible.max(0).values))
        return {
            "vertex_descriptors": descriptors,
            "vertex_valid": vertex_valid,
            "masif_fingerprint": fingerprint,
        }


__all__ = ["DEFAULT_MASIF_CONFIG", "MasifBranch"]
