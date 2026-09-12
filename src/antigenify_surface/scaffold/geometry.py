"""Backbone coordinate helpers: CA extraction from PDB text and aligned RMSD.

Column offsets follow the fixed-width PDB ATOM record: atom name 13-16,
residue name 18-20, residue number 23-26, x/y/z 31-38/39-46/47-54 (1-based).
"""

from __future__ import annotations

import numpy as np


# x/y/z occupy columns 31-54, so a record shorter than this cannot hold them.
_COORDINATE_END = 54


def _is_atom(line: str) -> bool:
    return line[:6].strip() == "ATOM"


def ca_coordinates(pdb_text: str) -> np.ndarray:
    """Return the (L, 3) array of CA coordinates in residue order.

    Single-state text only. The vendored writer emits one MODEL record per frame
    (`vendor/se3_diffusion/data/protein.py:179`), and FrameDiff's `save_traj`
    writes a multi-model trajectory beside the single-state sample, so a
    trajectory reaching here would otherwise parse as one silently concatenated
    structure of the wrong length rather than failing.
    """

    lines = pdb_text.splitlines()
    if sum(1 for line in lines if line[:6].strip() == "MODEL") > 1:
        raise ValueError(
            "PDB text holds multiple MODEL records; pass a single-state "
            "structure, not a trajectory"
        )
    coords = []
    for line in lines:
        if not (_is_atom(line) and line[12:16].strip() == "CA"):
            continue
        # A job killed mid-write leaves a truncated record; say so rather than
        # failing later inside float() with an empty string.
        if len(line) < _COORDINATE_END:
            raise ValueError(
                f"ATOM record too short to hold coordinates ({len(line)} chars, "
                f"need {_COORDINATE_END}): {line!r}"
            )
        coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not coords:
        raise ValueError("no CA atoms found in PDB text")
    return np.asarray(coords, dtype=float)


def aligned_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """Root-mean-square deviation after optimal rigid superposition (Kabsch).

    This is a true RMSD: the square root of the mean squared per-atom deviation.
    The vendored `analysis/metrics.calc_aligned_rmsd` reports the *mean distance*
    instead, so numbers from the two are not interchangeable.
    """

    a = np.asarray(mobile, dtype=float)
    b = np.asarray(target, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or a.shape != b.shape:
        raise ValueError(f"coordinate shape mismatch: {a.shape} vs {b.shape}")
    centered_a = a - a.mean(axis=0)
    centered_b = b - b.mean(axis=0)
    u, _, vt = np.linalg.svd(centered_a.T @ centered_b)
    # Flip the least-significant axis when the naive fit would be a reflection,
    # so the superposition stays a proper rotation.
    chirality = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, chirality]) @ u.T
    deviation = centered_a @ rotation.T - centered_b
    return float(np.sqrt(np.mean(np.sum(deviation**2, axis=1))))


__all__ = ["aligned_rmsd", "ca_coordinates"]
