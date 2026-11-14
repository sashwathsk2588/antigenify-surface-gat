from __future__ import annotations

import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig, SubunitSpec
from antigenify_surface.nanoparticle.graft import graft_construct
from antigenify_surface.nanoparticle.subunit import load_subunit
from antigenify_surface.scaffold.design import fixed_positions
from antigenify_surface.scaffold.validate import epitope_preservation

from test_nanoparticle_subunit import _identity_and_c2, _pdb


def _scaffold_layout() -> dict:
    """A two-cassette scaffold of 20 residues, flank 'A'."""
    segments = [
        {"index": 0, "sequence": "SIIN", "epitope_start": 3, "epitope_end": 7,
         "cassette_start": 2, "cassette_end": 8},
        {"index": 1, "sequence": "GGVV", "epitope_start": 13, "epitope_end": 17,
         "cassette_start": 12, "cassette_end": 18},
    ]
    fixed = {2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17, 18}
    return {
        "length": 20,
        "n_epitopes": 2,
        "flank": "A",
        "segments": segments,
        "fixed_sequence": frozenset(fixed),
        "epitope_positions": tuple(range(3, 7)) + tuple(range(13, 17)),
        "flank_positions": (2, 7, 8, 12, 18),
        "designable_positions": tuple(i for i in range(20) if i not in fixed),
    }


def _scaffold_sequence() -> str:
    seq = list("G" * 20)
    seq[3:7] = list("SIIN")
    seq[13:17] = list("GGVV")
    return "".join(seq)


def _subunit(tmp_path, residues="AGSVAG", interface=(0, 1)):
    path = tmp_path / "su.pdb"
    path.write_text(_pdb(residues))
    return load_subunit(
        SubunitSpec(
            structure_path=path,
            interface_residues=tuple(interface),
            operators=tuple(_identity_and_c2()),
            fusion_terminus="N",
            chain="A",
        )
    )


def test_n_terminal_fusion_puts_the_scaffold_first_and_keeps_epitope_indices(tmp_path):
    config = NanoparticleConfig(linker_length=3)
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), config,
    )
    assert result["scaffold_slice"] == (0, 20)
    assert result["linker_slice"] == (20, 23)
    assert result["subunit_slice"] == (23, 29)
    assert result["layout"]["length"] == 29
    # Scaffold-first means epitope indices are unchanged.
    assert result["layout"]["segments"][0]["epitope_start"] == 3
    assert result["layout"]["segments"][1]["epitope_start"] == 13


def test_c_terminal_fusion_shifts_epitope_indices_by_subunit_and_linker(tmp_path):
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
        fusion_terminus="C",
    )
    assert result["subunit_slice"] == (0, 6)
    assert result["linker_slice"] == (6, 9)
    assert result["scaffold_slice"] == (9, 29)
    # Subunit-first means every epitope index shifts by 6 + 3.
    assert result["layout"]["segments"][0]["epitope_start"] == 12
    assert result["layout"]["segments"][1]["epitope_start"] == 22


def test_the_whole_subunit_is_fixed_not_only_its_interface(tmp_path):
    # Leaving the subunit's non-interface residues designable would let
    # ProteinMPNN redesign the core of a known-good protein.
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )
    fixed = result["layout"]["fixed_sequence"]
    for position in range(23, 29):
        assert position in fixed, f"subunit position {position} must be fixed"


def test_the_linker_is_designable(tmp_path):
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )
    fixed = result["layout"]["fixed_sequence"]
    for position in range(20, 23):
        assert position not in fixed
        assert position in result["layout"]["designable_positions"]


def test_interface_positions_are_construct_indexed(tmp_path):
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path, interface=(0, 2)), NanoparticleConfig(linker_length=3),
    )
    # Subunit starts at 23, so its residues 0 and 2 are construct 23 and 25.
    assert result["interface_positions"] == (23, 25)


def test_the_construct_sequence_carries_scaffold_and_subunit_verbatim(tmp_path):
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )
    assert result["sequence"][0:20] == _scaffold_sequence()
    assert result["sequence"][23:29] == "AGSVAG"
    assert len(result["sequence"]) == 29


def test_the_construct_layout_works_with_m3a_epitope_preservation(tmp_path):
    # The whole point of matching plan_layout's keys.
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )
    report = epitope_preservation(result["sequence"], result["layout"])
    assert report["preserved"] is True


def test_the_construct_layout_works_with_m3a_fixed_positions(tmp_path):
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )
    mapped = fixed_positions(result["layout"], chain="A")
    # fixed_positions emits 1-based indices.
    assert 24 in mapped["A"]  # construct position 23, the first subunit residue
    assert 21 not in mapped["A"]  # construct position 20, a linker residue


def test_the_concatenated_backbone_has_one_ca_per_construct_residue(tmp_path):
    from antigenify_surface.scaffold.geometry import ca_coordinates

    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )
    assert ca_coordinates(result["pdb_text"]).shape[0] == 29


def test_redesign_scaffold_body_false_fixes_the_whole_scaffold(tmp_path):
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path),
        NanoparticleConfig(linker_length=3, redesign_scaffold_body=False),
    )
    fixed = result["layout"]["fixed_sequence"]
    for position in range(0, 20):
        assert position in fixed
    # The linker stays designable even then.
    assert 20 not in fixed


def test_a_backbone_whose_length_disagrees_with_its_sequence_is_refused(tmp_path):
    with pytest.raises(ValueError, match="scaffold backbone has 5 CA atoms"):
        graft_construct(
            _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 5),
            _subunit(tmp_path), NanoparticleConfig(linker_length=3),
        )
