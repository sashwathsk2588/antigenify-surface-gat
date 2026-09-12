import numpy as np
import pytest

from antigenify_surface.masif.curvature import principal_curvatures, shape_index


def test_sphere_is_umbilic():
    radius = 2.0
    mean = np.full(4, 1.0 / radius)
    gaussian = np.full(4, 1.0 / radius**2)
    k = principal_curvatures(np.column_stack((mean, gaussian)))

    assert k[:, 0] == pytest.approx(1.0 / radius)
    assert k[:, 1] == pytest.approx(1.0 / radius)


def test_sphere_shape_index_is_unit_magnitude():
    radius = 2.0
    curvature = np.column_stack((np.full(4, 1.0 / radius), np.full(4, 1.0 / radius**2)))
    si = shape_index(curvature)

    assert np.abs(np.abs(si) - 1.0).max() < 1e-9
    assert len(set(np.sign(si))) == 1


def test_saddle_shape_index_is_zero():
    # k1 = +1, k2 = -1 gives H = 0, K = -1 and a symmetric saddle.
    curvature = np.array([[0.0, -1.0]])
    assert shape_index(curvature)[0] == pytest.approx(0.0)


def test_cylinder_shape_index_is_half():
    # k1 = 1, k2 = 0 gives H = 0.5, K = 0 and si = 0.5.
    curvature = np.array([[0.5, 0.0]])
    assert shape_index(curvature)[0] == pytest.approx(0.5)


def test_unrealizable_curvature_is_rejected():
    with pytest.raises(ValueError, match="realizable"):
        principal_curvatures(np.array([[0.0, 1.0]]))


def test_shape_index_is_bounded():
    rng = np.random.default_rng(0)
    mean = rng.normal(size=256)
    gaussian = mean**2 - rng.random(256)
    si = shape_index(np.column_stack((mean, gaussian)))

    assert np.isfinite(si).all()
    assert si.min() >= -1.0 - 1e-12
    assert si.max() <= 1.0 + 1e-12
