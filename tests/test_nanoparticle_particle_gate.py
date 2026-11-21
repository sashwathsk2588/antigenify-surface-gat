from __future__ import annotations

import numpy as np
import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.validate import particle_geometry


def _c2() -> tuple[np.ndarray, ...]:
    return (
        np.eye(3),
        np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
    )


def _config(**kwargs) -> NanoparticleConfig:
    base = dict(clash_distance=3.0)
    base.update(kwargs)
    return NanoparticleConfig(**base)


def test_well_separated_copies_pass_with_no_clashes():
    # Far from the origin, so the C2 partner is ~200 A away.
    monomer = np.array([[100.0, 0.0, 0.0], [103.8, 0.0, 0.0]])
    report = particle_geometry(monomer, _c2(), (0,), _config())
    assert report["clash_count"] == 0
    assert report["passed"] is True
    assert report["min_inter_copy_distance"] > 100.0


def test_copies_that_overlap_near_the_origin_are_a_clash():
    monomer = np.array([[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
    report = particle_geometry(monomer, _c2(), (0,), _config())
    assert report["clash_count"] > 0
    assert report["passed"] is False


def test_the_clash_cutoff_is_honoured():
    monomer = np.array([[2.0, 0.0, 0.0]])  # partner at (-2,0,0): 4 A apart
    assert particle_geometry(monomer, _c2(), (0,), _config(clash_distance=3.0))["passed"]
    assert not particle_geometry(
        monomer, _c2(), (0,), _config(clash_distance=5.0)
    )["passed"]


def test_accessibility_is_reported_but_never_gates():
    # A buried epitope must still pass if nothing clashes.
    monomer = np.array([[20.0, 0.0, 0.0], [60.0, 0.0, 0.0]])
    report = particle_geometry(monomer, _c2(), (0,), _config())
    assert report["passed"] is True
    assert report["epitope_min_distance"] is not None
    assert "mean_neighbour_count" in report["epitope_accessibility"]


def test_an_epitope_position_outside_the_monomer_is_refused():
    monomer = np.array([[100.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="epitope position 9"):
        particle_geometry(monomer, _c2(), (9,), _config())


def test_no_epitope_positions_reports_null_distance():
    monomer = np.array([[100.0, 0.0, 0.0], [103.8, 0.0, 0.0]])
    report = particle_geometry(monomer, _c2(), (), _config())
    assert report["epitope_min_distance"] is None
    assert report["passed"] is True


def test_a_single_operator_particle_has_no_inter_copy_distance():
    monomer = np.array([[1.0, 0.0, 0.0], [4.8, 0.0, 0.0]])
    report = particle_geometry(monomer, (np.eye(3),), (0,), _config())
    assert report["clash_count"] == 0
    assert report["min_inter_copy_distance"] is None
    assert report["passed"] is True
