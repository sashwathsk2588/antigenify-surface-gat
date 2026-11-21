from __future__ import annotations

import numpy as np
import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.graft import _ca_pdb
from antigenify_surface.nanoparticle.validate import fold_agreement


def _line(count: int, offset: float = 0.0, jitter: float = 0.0) -> np.ndarray:
    points = np.array([[3.8 * i + offset, 0.0, 0.0] for i in range(count)])
    if jitter:
        # Displace alternate residues so the deviation survives superposition.
        points[::2, 1] += jitter
    return points


def _pdb_of(points: np.ndarray) -> str:
    return _ca_pdb(points, "G" * points.shape[0])


def _config(**kwargs) -> NanoparticleConfig:
    base = dict(scaffold_scrmsd_threshold=2.0, subunit_scrmsd_threshold=1.0)
    base.update(kwargs)
    return NanoparticleConfig(**base)


def test_an_identical_refold_passes_both_halves():
    scaffold, subunit = _line(10), _line(6)
    construct = np.vstack([scaffold, _line(3, offset=100.0), subunit])
    report = fold_agreement(
        _pdb_of(construct), _pdb_of(scaffold), _pdb_of(subunit),
        (0, 10), (13, 19), _config(),
    )
    assert report["scaffold_scrmsd"] == pytest.approx(0.0, abs=1e-6)
    assert report["subunit_scrmsd"] == pytest.approx(0.0, abs=1e-6)
    assert report["passed"] is True


def test_a_distorted_subunit_fails_even_when_the_scaffold_is_perfect():
    # The case a single whole-construct measurement would hide.
    scaffold, subunit = _line(10), _line(6)
    construct = np.vstack([scaffold, _line(3, offset=100.0), _line(6, jitter=5.0)])
    report = fold_agreement(
        _pdb_of(construct), _pdb_of(scaffold), _pdb_of(subunit),
        (0, 10), (13, 19), _config(),
    )
    assert report["scaffold_pass"] is True
    assert report["subunit_pass"] is False
    assert report["passed"] is False


def test_a_distorted_scaffold_fails_even_when_the_subunit_is_perfect():
    scaffold, subunit = _line(10), _line(6)
    construct = np.vstack([_line(10, jitter=9.0), _line(3, offset=100.0), subunit])
    report = fold_agreement(
        _pdb_of(construct), _pdb_of(scaffold), _pdb_of(subunit),
        (0, 10), (13, 19), _config(),
    )
    assert report["scaffold_pass"] is False
    assert report["subunit_pass"] is True
    assert report["passed"] is False


def test_the_two_thresholds_are_applied_independently():
    scaffold, subunit = _line(10), _line(6)
    construct = np.vstack([scaffold, _line(3, offset=100.0), _line(6, jitter=3.0)])
    strict = fold_agreement(
        _pdb_of(construct), _pdb_of(scaffold), _pdb_of(subunit),
        (0, 10), (13, 19), _config(),
    )
    lenient = fold_agreement(
        _pdb_of(construct), _pdb_of(scaffold), _pdb_of(subunit),
        (0, 10), (13, 19),
        _config(scaffold_scrmsd_threshold=4.0, subunit_scrmsd_threshold=3.0),
    )
    assert strict["subunit_pass"] is False
    assert lenient["subunit_pass"] is True


def test_a_slice_outside_the_refolded_construct_is_refused():
    scaffold, subunit = _line(10), _line(6)
    construct = np.vstack([scaffold, subunit])
    with pytest.raises(ValueError, match="subunit slice"):
        fold_agreement(
            _pdb_of(construct), _pdb_of(scaffold), _pdb_of(subunit),
            (0, 10), (50, 56), _config(),
        )


def test_a_reference_of_the_wrong_length_is_refused():
    scaffold, subunit = _line(10), _line(6)
    construct = np.vstack([scaffold, _line(3, offset=100.0), subunit])
    with pytest.raises(ValueError, match="scaffold reference has 4 residues"):
        fold_agreement(
            _pdb_of(construct), _pdb_of(_line(4)), _pdb_of(subunit),
            (0, 10), (13, 19), _config(),
        )
