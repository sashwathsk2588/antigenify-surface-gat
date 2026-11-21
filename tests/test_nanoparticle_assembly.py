from __future__ import annotations

import numpy as np
import pytest

from antigenify_surface.nanoparticle.assembly import expand_particle


def _c3() -> tuple[np.ndarray, ...]:
    """Identity plus 120 and 240 degree rotations about z."""
    operators = []
    for turns in range(3):
        angle = 2.0 * np.pi * turns / 3.0
        cos, sin = np.cos(angle), np.sin(angle)
        operators.append(
            np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
        )
    return tuple(operators)


def test_expansion_shape_is_copies_by_residues_by_three():
    monomer = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert expand_particle(monomer, _c3()).shape == (3, 2, 3)


def test_c3_rotation_matches_the_analytic_result_exactly():
    # A point on +x at radius 1, rotated 120 degrees, lands at (-1/2, sqrt(3)/2).
    monomer = np.array([[1.0, 0.0, 0.0]])
    expanded = expand_particle(monomer, _c3())
    assert np.allclose(expanded[0][0], [1.0, 0.0, 0.0])
    assert np.allclose(expanded[1][0], [-0.5, np.sqrt(3) / 2, 0.0])
    assert np.allclose(expanded[2][0], [-0.5, -np.sqrt(3) / 2, 0.0])


def test_expansion_preserves_intra_copy_distances():
    monomer = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 1.0, 0.0]])
    expanded = expand_particle(monomer, _c3())
    reference = np.linalg.norm(monomer[1] - monomer[0])
    for copy in expanded:
        assert np.isclose(np.linalg.norm(copy[1] - copy[0]), reference)


def test_the_identity_copy_is_the_original_monomer():
    monomer = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    expanded = expand_particle(monomer, _c3())
    assert np.allclose(expanded[0], monomer)


def test_a_wrongly_shaped_monomer_is_refused():
    with pytest.raises(ValueError, match="monomer coordinates must be"):
        expand_particle(np.array([1.0, 2.0, 3.0]), _c3())


def test_an_empty_monomer_is_refused():
    with pytest.raises(ValueError, match="monomer coordinates must be"):
        expand_particle(np.zeros((0, 3)), _c3())


def test_no_operators_is_refused():
    with pytest.raises(ValueError, match="at least one symmetry operator"):
        expand_particle(np.array([[1.0, 0.0, 0.0]]), ())
