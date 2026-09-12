"""Held-out metrics for the surface descriptor benchmark.

These are representation-learning metrics (error against held-out
descriptor targets, cluster-level uncertainty, embedding effective
rank). None of them are, or should be described as, evidence of
expression, MHC presentation, or immunogenicity.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def per_target_metrics(
    predictions: NDArray[np.floating],
    targets: NDArray[np.floating],
    valid: NDArray[np.bool_],
) -> list[dict[str, float]]:
    """Return MAE, RMSE, Pearson r and count for each target column."""

    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if predictions.shape != targets.shape or predictions.shape != valid.shape:
        raise ValueError("predictions, targets and valid must have the same shape")

    metrics: list[dict[str, float]] = []
    for column in range(predictions.shape[1]):
        take = valid[:, column]
        count = int(take.sum())
        if count == 0:
            metrics.append({"mae": np.nan, "rmse": np.nan, "pearson": np.nan, "n": 0})
            continue
        error = predictions[take, column] - targets[take, column]
        if count > 1 and np.std(predictions[take, column]) > 0 and np.std(targets[take, column]) > 0:
            pearson = float(np.corrcoef(predictions[take, column], targets[take, column])[0, 1])
        else:
            pearson = np.nan
        metrics.append(
            {
                "mae": float(np.abs(error).mean()),
                "rmse": float(np.sqrt((error**2).mean())),
                "pearson": pearson,
                "n": count,
            }
        )
    return metrics


def cluster_confidence_interval(
    values: NDArray[np.floating], z: float = 1.96
) -> tuple[float, float, float]:
    """Return a normal-approximation interval over per-cluster values."""

    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("values must be a non-empty one-dimensional array")
    mean = float(values.mean())
    if values.size < 2:
        return np.nan, mean, np.nan
    half = z * float(values.std(ddof=1)) / np.sqrt(values.size)
    return mean - half, mean, mean + half


def effective_rank(embeddings: NDArray[np.floating]) -> float:
    """Return the entropy-based effective rank, detecting embedding collapse."""

    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        raise ValueError("embeddings must have shape (samples, features) with 2+ samples")
    spectrum = np.linalg.svd(embeddings - embeddings.mean(0), compute_uv=False)
    total = spectrum.sum()
    if total <= 0:
        return 0.0
    p = spectrum / total
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


__all__ = ["cluster_confidence_interval", "effective_rank", "per_target_metrics"]
