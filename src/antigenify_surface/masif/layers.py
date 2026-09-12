"""Rotation-invariant geodesic convolution.

Adapted from MaSIF (LPDI-EPFL/masif, Apache 2.0),
source/masif_modules/MaSIF_site.py:38-150. Modified: reimplemented in PyTorch
rather than TensorFlow 1.x, and the angular rotation sweep is vectorized
instead of looped.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class GeodesicConv(nn.Module):
    """Map padded geodesic patches to a fixed-width descriptor per patch."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_thetas: int = 16,
        n_rhos: int = 5,
        max_rho: float = 9.0,
        n_rotations: int = 16,
    ) -> None:
        super().__init__()
        if min(in_channels, out_channels, n_thetas, n_rhos, n_rotations) < 1:
            raise ValueError("layer dimensions must be positive")
        if not math.isfinite(max_rho) or max_rho <= 0:
            raise ValueError("max_rho must be positive and finite")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_thetas = n_thetas
        self.n_rhos = n_rhos
        self.max_rho = float(max_rho)
        self.n_rotations = n_rotations

        # Gaussian bin centres are initialized on a regular polar grid and
        # then learned, following upstream.
        theta_centres = torch.arange(n_thetas) * (2 * math.pi / n_thetas)
        rho_centres = torch.linspace(0.0, max_rho, n_rhos + 1)[1:]
        self.mu_theta = nn.Parameter(theta_centres.clone())
        self.mu_rho = nn.Parameter(rho_centres.clone())
        self.sigma_theta = nn.Parameter(torch.full((n_thetas,), 2 * math.pi / n_thetas))
        self.sigma_rho = nn.Parameter(torch.full((n_rhos,), max_rho / n_rhos))
        self.project = nn.Linear(n_thetas * n_rhos * in_channels, out_channels)

    def forward(self, features: Tensor, rho: Tensor, theta: Tensor, mask: Tensor) -> Tensor:
        if features.ndim != 3 or features.shape[2] != self.in_channels:
            raise ValueError("features must have shape [P, M, in_channels]")
        if rho.shape != features.shape[:2] or theta.shape != features.shape[:2]:
            raise ValueError("rho and theta must have shape [P, M]")
        if mask.shape != features.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("mask must be a boolean tensor with shape [P, M]")
        if not mask.any(dim=1).all():
            raise ValueError("empty patch: every patch needs at least one member")

        eps = 1e-8
        weight = mask.to(features.dtype)

        # Radial response is shared across rotations. [P, M, n_rhos]
        rho_term = (rho[..., None] - self.mu_rho) / (self.sigma_rho.abs() + eps)
        radial = torch.exp(-0.5 * rho_term.pow(2))

        offsets = torch.arange(
            self.n_rotations, device=features.device, dtype=features.dtype
        ) * (2 * math.pi / self.n_rotations)
        # [R, P, M, n_thetas]
        shifted = theta[None, ..., None] + offsets[:, None, None, None]
        angle = shifted - self.mu_theta
        # Wrap into [-pi, pi] so the Gaussian is periodic on the circle.
        angle = torch.remainder(angle + math.pi, 2 * math.pi) - math.pi
        angular = torch.exp(-0.5 * (angle / (self.sigma_theta.abs() + eps)).pow(2))

        # Outer product over the polar grid, summed over patch members.
        # [R, P, n_thetas, n_rhos, C]
        grid = torch.einsum(
            "rpmt,pms,pmc,pm->rptsc", angular, radial, features, weight
        )
        flat = grid.reshape(self.n_rotations, features.shape[0], -1)
        responses = self.project(flat)
        return responses.max(dim=0).values


__all__ = ["GeodesicConv"]
