"""OpenDX electrostatic-potential sampling."""

from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np
from numpy.typing import NDArray


_COUNTS = re.compile(r"^\s*object\s+\S+\s+class\s+gridpositions\s+counts\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
_ITEMS = re.compile(r"\bitems\s+(\d+)\s+data\s+follows\b")


def _parse_dx(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    lines = Path(path).read_text().splitlines()
    counts_match = next((_COUNTS.match(line) for line in lines if _COUNTS.match(line)), None)
    if counts_match is None:
        raise ValueError("OpenDX grid counts are missing or malformed")
    counts = np.asarray([int(counts_match.group(i)) for i in range(1, 4)], dtype=np.int64)
    if np.any(counts < 2):
        raise ValueError("OpenDX grid counts must be at least two in every dimension")

    origin_rows = [line.split()[1:] for line in lines if line.lstrip().startswith("origin ")]
    delta_rows = [line.split()[1:] for line in lines if line.lstrip().startswith("delta ")]
    if len(origin_rows) != 1 or len(origin_rows[0]) != 3 or len(delta_rows) != 3:
        raise ValueError("OpenDX origin and three delta vectors are required")
    try:
        origin = np.asarray(origin_rows[0], dtype=np.float64)
        basis = np.asarray(delta_rows, dtype=np.float64)
    except ValueError as error:
        raise ValueError("OpenDX origin or delta is malformed") from error
    if not np.isfinite(origin).all() or not np.isfinite(basis).all():
        raise ValueError("OpenDX origin and deltas must be finite")
    if not np.isfinite(np.linalg.det(basis)) or np.linalg.matrix_rank(basis) != 3:
        raise ValueError("OpenDX grid basis must be nonsingular")

    data_index = None
    item_count = None
    for index, line in enumerate(lines):
        match = _ITEMS.search(line)
        if match:
            data_index = index
            item_count = int(match.group(1))
            break
    if data_index is None or item_count is None:
        raise ValueError("OpenDX scalar data declaration is missing")
    expected = math.prod(counts.tolist())
    values: list[float] = []
    try:
        for line in lines[data_index + 1 :]:
            stripped = line.lstrip()
            if stripped.startswith(("attribute ", "object ", "component ")):
                break
            values.extend(float(token) for token in line.split())
    except ValueError as error:
        raise ValueError("OpenDX scalar data contains a malformed value") from error
    if item_count != expected or len(values) != expected:
        raise ValueError(
            f"OpenDX value count does not match grid: declared {item_count}, parsed {len(values)}, expected {expected}"
        )
    grid = np.asarray(values, dtype=np.float64).reshape(tuple(counts))
    if not np.isfinite(grid).all():
        raise ValueError("OpenDX scalar values must be finite")
    return origin, basis, grid


def sample_dx(path: Path, points: NDArray[np.floating]) -> NDArray[np.float64]:
    """Sample a regular OpenDX scalar grid at world coordinates by trilinear interpolation."""

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if not np.isfinite(points).all():
        raise ValueError("sample points must be finite")
    origin, basis, grid = _parse_dx(Path(path))
    fractional = np.linalg.solve(basis.T, (points - origin).T).T
    upper = np.asarray(grid.shape, dtype=np.float64) - 1.0
    tolerance = 1e-10
    if np.any(fractional < -tolerance) or np.any(fractional > upper + tolerance):
        raise ValueError("sample point is outside the OpenDX grid bounds")
    fractional = np.clip(fractional, 0.0, upper)
    lower = np.floor(fractional).astype(np.int64)
    lower = np.minimum(lower, np.asarray(grid.shape, dtype=np.int64) - 2)
    offset = fractional - lower

    output = np.zeros(len(points), dtype=np.float64)
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                weight = (
                    (offset[:, 0] if di else 1.0 - offset[:, 0])
                    * (offset[:, 1] if dj else 1.0 - offset[:, 1])
                    * (offset[:, 2] if dk else 1.0 - offset[:, 2])
                )
                output += weight * grid[
                    lower[:, 0] + di,
                    lower[:, 1] + dj,
                    lower[:, 2] + dk,
                ]
    return output


__all__ = ["sample_dx"]
