from __future__ import annotations

import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.graft import graft_construct
from antigenify_surface.nanoparticle.validate import epitopes_intact, interface_intact

from test_nanoparticle_graft import (
    _scaffold_layout, _scaffold_sequence, _subunit,
)
from test_nanoparticle_subunit import _pdb


def _construct(tmp_path, **kwargs):
    return graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path, **kwargs), NanoparticleConfig(linker_length=3),
    )


def test_an_untouched_construct_passes_gate_one(tmp_path):
    built = _construct(tmp_path)
    assert epitopes_intact(built["sequence"], built["layout"])["preserved"] is True


def test_a_single_altered_epitope_residue_fails_gate_one(tmp_path):
    built = _construct(tmp_path)
    broken = list(built["sequence"])
    broken[3] = "W"  # first epitope residue
    report = epitopes_intact("".join(broken), built["layout"])
    assert report["preserved"] is False
    assert report["violations"][0]["epitope_start"] == 3


def test_an_untouched_construct_passes_gate_two(tmp_path):
    built = _construct(tmp_path)
    report = interface_intact(
        built["sequence"], built["interface_positions"], _subunit(tmp_path),
        built["subunit_slice"][0],
    )
    assert report["preserved"] is True
    assert report["violations"] == []


def test_a_mutated_interface_residue_fails_gate_two(tmp_path):
    built = _construct(tmp_path)
    broken = list(built["sequence"])
    broken[built["interface_positions"][0]] = "W"
    report = interface_intact(
        "".join(broken), built["interface_positions"], _subunit(tmp_path),
        built["subunit_slice"][0],
    )
    assert report["preserved"] is False
    violation = report["violations"][0]
    assert violation["construct_position"] == built["interface_positions"][0]
    assert violation["expected"] == "A"
    assert violation["observed"] == "W"


def test_a_mutation_outside_the_interface_does_not_fail_gate_two(tmp_path):
    # Gate 2 checks the interface subset specifically; a non-interface subunit
    # change is caught by gate 3's subunit scRMSD, not here.
    built = _construct(tmp_path, interface=(0,))
    broken = list(built["sequence"])
    broken[built["subunit_slice"][0] + 3] = "W"
    report = interface_intact(
        "".join(broken), built["interface_positions"],
        _subunit(tmp_path, interface=(0,)), built["subunit_slice"][0],
    )
    assert report["preserved"] is True


def test_gate_two_refuses_a_sequence_that_ends_before_the_subunit(tmp_path):
    built = _construct(tmp_path)
    with pytest.raises(ValueError, match="construct sequence is 5 residues"):
        interface_intact(
            "AAAAA", built["interface_positions"], _subunit(tmp_path),
            built["subunit_slice"][0],
        )


def test_gate_two_refuses_an_offset_that_maps_a_position_before_the_subunit(tmp_path):
    built = _construct(tmp_path)
    # Pad so the length check passes and only the index bound can object.
    with pytest.raises(ValueError, match="outside"):
        interface_intact(
            built["sequence"] + "G" * 5, built["interface_positions"],
            _subunit(tmp_path), built["subunit_slice"][0] + 1,
        )
