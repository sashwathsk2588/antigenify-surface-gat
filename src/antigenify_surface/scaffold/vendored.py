"""Locate the vendored, unmodified SE(3)-diffusion / ProteinMPNN snapshot.

Nothing here imports the snapshot; it only resolves paths and turns an absent tool
into an actionable error, so the gated adapters fail loudly instead of skipping.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SE3_ROOT = REPO_ROOT / "vendor" / "se3_diffusion"
PROTEINMPNN_ROOT = SE3_ROOT / "ProteinMPNN"
DEFAULT_WEIGHTS = SE3_ROOT / "weights" / "best_weights.pth"


def require(path: Path) -> Path:
    """Return `path`, or raise with an actionable message when it is absent."""

    resolved = Path(path)
    if not resolved.exists():
        raise RuntimeError(
            f"vendored tool path not found: {resolved}. The GPU path needs the "
            "unmodified SE(3)-diffusion snapshot and its weights; run this on the "
            "HPC cluster with the snapshot present."
        )
    return resolved


def ensure_importable() -> Path:
    """Put the vendored snapshot on sys.path so its modules import unmodified.

    Call this only after the cheap path checks have passed. The snapshot has
    top-level `data`, `model`, `config`, `analysis`, and `experiments` packages, so
    prepending it can shadow same-named third-party modules; keep the window small.
    """

    root = require(SE3_ROOT)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


__all__ = [
    "DEFAULT_WEIGHTS",
    "PROTEINMPNN_ROOT",
    "REPO_ROOT",
    "SE3_ROOT",
    "ensure_importable",
    "require",
]
