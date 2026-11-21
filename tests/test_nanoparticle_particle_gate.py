from __future__ import annotations

import numpy as np
import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.validate import particle_geometry, superposition_transform


def _c2() -> tuple[np.ndarray, ...]:
    return (
        np.eye(3),
        np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
    )


def _config(**kwargs) -> NanoparticleConfig:
    base = dict(clash_distance=3.0)
    base.update(kwargs)
    return NanoparticleConfig(**base)


def _gate(monomer, operators, epitopes, config):
    # The monomer is its own reference here, so the superposition is the identity
    # and these tests exercise the clash/accessibility logic alone.
    return particle_geometry(
        monomer, operators, epitopes, config,
        subunit_reference_ca=monomer, subunit_slice=(0, len(monomer)),
    )


def test_well_separated_copies_pass_with_no_clashes():
    # Far from the origin, so the C2 partner is ~200 A away.
    monomer = np.array([[100.0, 0.0, 0.0], [103.8, 0.0, 0.0]])
    report = _gate(monomer, _c2(), (0,), _config())
    assert report["clash_count"] == 0
    assert report["passed"] is True
    assert report["min_inter_copy_distance"] > 100.0


def test_copies_that_overlap_near_the_origin_are_a_clash():
    monomer = np.array([[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
    report = _gate(monomer, _c2(), (0,), _config())
    assert report["clash_count"] > 0
    assert report["passed"] is False


def test_the_clash_cutoff_is_honoured():
    monomer = np.array([[2.0, 0.0, 0.0]])  # partner at (-2,0,0): 4 A apart
    assert _gate(monomer, _c2(), (0,), _config(clash_distance=3.0))["passed"]
    assert not _gate(
        monomer, _c2(), (0,), _config(clash_distance=5.0)
    )["passed"]


def test_accessibility_is_reported_but_never_gates():
    # The epitope has a neighbour within the accessibility radius (8 A to its
    # C2 partner) yet nothing clashes (cutoff 3 A): accessibility is reported
    # as "crowded" while the gate still passes.
    monomer = np.array([[4.0, 0.0, 0.0]])
    report = _gate(monomer, _c2(), (0,), _config())
    assert report["epitope_accessibility"]["mean_neighbour_count"] >= 1.0
    assert report["epitope_min_distance"] == pytest.approx(8.0)
    assert report["clash_count"] == 0
    assert report["passed"] is True


def _rz(degrees: float) -> np.ndarray:
    t = np.radians(degrees)
    return np.array(
        [[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]]
    )


def test_clash_between_two_non_reference_copies_is_detected():
    # Operators are proper rotations with identity but do not form a closed
    # group; copies 1 and 2 land ~0.44 A apart while both are ~100 A from copy 0.
    monomer = np.array([[50.0, 0.0, 0.0]])
    operators = (np.eye(3), _rz(180.0), _rz(179.5))
    report = _gate(monomer, operators, (0,), _config())
    assert report["clash_count"] > 0
    assert report["passed"] is False
    assert report["min_inter_copy_distance"] == pytest.approx(0.436, abs=0.01)


def test_an_epitope_position_outside_the_monomer_is_refused():
    monomer = np.array([[100.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="epitope position 9"):
        _gate(monomer, _c2(), (9,), _config())


def test_no_epitope_positions_reports_null_distance():
    monomer = np.array([[100.0, 0.0, 0.0], [103.8, 0.0, 0.0]])
    report = _gate(monomer, _c2(), (), _config())
    assert report["epitope_min_distance"] is None
    assert report["passed"] is True


def test_a_single_operator_particle_has_no_inter_copy_distance():
    monomer = np.array([[1.0, 0.0, 0.0], [4.8, 0.0, 0.0]])
    report = _gate(monomer, (np.eye(3),), (0,), _config())
    assert report["clash_count"] == 0
    assert report["min_inter_copy_distance"] is None
    assert report["passed"] is True


def _random_rigid(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q, rng.normal(scale=40.0, size=3)


def _construct_ca() -> np.ndarray:
    # 6 scaffold residues then a 6-residue subunit region, off-axis so the C2
    # copy neither coincides with nor trivially clears the original.
    rng = np.random.default_rng(3)
    scaffold = np.cumsum(rng.normal(scale=2.0, size=(6, 3)), axis=0) + [12.0, 3.0, 1.0]
    subunit = np.cumsum(rng.normal(scale=2.0, size=(6, 3)), axis=0) + [8.0, -2.0, 0.5]
    return np.vstack([scaffold, subunit])


def test_gate_four_is_invariant_to_the_refolded_frame():
    construct = _construct_ca()
    reference = construct[6:]
    slice_ = (6, 12)
    base = particle_geometry(
        construct, _c2(), (0, 1), _config(clash_distance=30.0),
        subunit_reference_ca=reference, subunit_slice=slice_,
    )
    for seed in (1, 2, 3):
        rotation, shift = _random_rigid(seed)
        moved = construct @ rotation.T + shift
        again = particle_geometry(
            moved, _c2(), (0, 1), _config(clash_distance=30.0),
            subunit_reference_ca=reference, subunit_slice=slice_,
        )
        assert base["clash_count"] > 0  # the check is not vacuous
        assert again["clash_count"] == base["clash_count"]
        assert again["passed"] == base["passed"]
        assert again["min_inter_copy_distance"] == pytest.approx(
            base["min_inter_copy_distance"]
        )


def test_superposition_transform_recovers_a_known_rigid_motion():
    points = _construct_ca()
    rotation, shift = _random_rigid(5)
    moved = points @ rotation.T + shift
    found_r, found_t = superposition_transform(moved, points)
    assert np.allclose(moved @ found_r.T + found_t, points, atol=1e-8)
