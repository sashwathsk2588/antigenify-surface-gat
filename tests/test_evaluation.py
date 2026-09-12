import numpy as np
import pytest

from antigenify_surface.evaluation import (
    cluster_confidence_interval,
    effective_rank,
    per_target_metrics,
)


def test_per_target_metrics_ignores_invalid_entries():
    predictions = np.array([[1.0, 9.0], [2.0, 9.0]])
    targets = np.array([[1.0, 0.0], [4.0, 0.0]])
    valid = np.array([[True, False], [True, False]])

    metrics = per_target_metrics(predictions, targets, valid)

    assert metrics[0]["mae"] == pytest.approx(1.0)
    assert metrics[0]["rmse"] == pytest.approx(np.sqrt(2.0))
    assert metrics[1]["n"] == 0
    assert np.isnan(metrics[1]["mae"])


def test_confidence_interval_is_symmetric_about_the_mean():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    low, mean, high = cluster_confidence_interval(values)

    assert mean == pytest.approx(2.5)
    assert mean - low == pytest.approx(high - mean)


def test_single_cluster_has_undefined_interval():
    low, mean, high = cluster_confidence_interval(np.array([2.0]))

    assert mean == pytest.approx(2.0)
    assert np.isnan(low) and np.isnan(high)


def test_effective_rank_detects_collapse():
    rng = np.random.default_rng(0)
    direction = rng.normal(size=(1, 8))
    collapsed = rng.normal(size=(200, 1)) * direction  # rank-1 up to float noise
    isotropic = rng.normal(size=(200, 8))

    assert effective_rank(collapsed) < 1.5
    assert effective_rank(isotropic) > 4.0
