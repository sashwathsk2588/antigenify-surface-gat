from __future__ import annotations

import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.graft import graft_construct
from antigenify_surface.nanoparticle.redesign import redesign_construct

from test_nanoparticle_graft import _scaffold_layout, _scaffold_sequence, _subunit
from test_nanoparticle_subunit import _pdb


def _construct(tmp_path):
    return graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )


def test_the_designer_receives_the_construct_pdb_and_both_fixed_sets(tmp_path):
    built = _construct(tmp_path)
    seen = {}

    def designer(pdb_text, fixed, seq_per_sample, seed):
        seen.update(pdb=pdb_text, fixed=fixed, n=seq_per_sample, seed=seed)
        return [{"sequence": built["sequence"]} for _ in range(seq_per_sample)]

    redesign_construct(
        built, designer, NanoparticleConfig(seq_per_graft=2, design_seed=7)
    )
    assert seen["pdb"] == built["pdb_text"]
    assert seen["n"] == 2
    assert seen["seed"] == 7
    # 1-based, and the subunit's first residue (construct 23) must be fixed.
    assert 24 in seen["fixed"]["A"]
    # An epitope cassette position (0-based) is fixed too, shown 1-based.
    epitope_position = built["layout"]["epitope_positions"][0]
    assert epitope_position + 1 in seen["fixed"]["A"]


def test_rows_are_indexed_and_carry_their_sequence(tmp_path):
    built = _construct(tmp_path)

    def designer(pdb_text, fixed, seq_per_sample, seed):
        return [{"sequence": built["sequence"]} for _ in range(seq_per_sample)]

    rows = redesign_construct(built, designer, NanoparticleConfig(seq_per_graft=3))
    assert [row["design_index"] for row in rows] == [0, 1, 2]
    assert all(row["sequence"] == built["sequence"] for row in rows)


def test_a_designer_returning_the_wrong_count_is_refused(tmp_path):
    built = _construct(tmp_path)

    def designer(pdb_text, fixed, seq_per_sample, seed):
        return [{"sequence": built["sequence"]}]

    with pytest.raises(ValueError, match="returned 1 sequences, expected 2"):
        redesign_construct(built, designer, NanoparticleConfig(seq_per_graft=2))


def test_a_designer_returning_a_wrong_length_sequence_is_refused(tmp_path):
    built = _construct(tmp_path)

    def designer(pdb_text, fixed, seq_per_sample, seed):
        return [{"sequence": "AAA"} for _ in range(seq_per_sample)]

    with pytest.raises(ValueError, match="sequence of 3 residues"):
        redesign_construct(built, designer, NanoparticleConfig(seq_per_graft=1))


def test_a_designer_row_without_a_sequence_is_refused(tmp_path):
    built = _construct(tmp_path)

    def designer(pdb_text, fixed, seq_per_sample, seed):
        return [{} for _ in range(seq_per_sample)]

    with pytest.raises(ValueError, match="row 0 has no 'sequence'"):
        redesign_construct(built, designer, NanoparticleConfig(seq_per_graft=1))


def test_the_fake_designer_honours_every_fixed_position(tmp_path):
    # If the fake broke a fixed position, every downstream gate test would be
    # testing the fake rather than the gate.
    from antigenify_surface.nanoparticle.fakes import fake_construct_designer
    from antigenify_surface.nanoparticle.validate import epitopes_intact

    built = _construct(tmp_path)
    rows = redesign_construct(
        built, fake_construct_designer, NanoparticleConfig(seq_per_graft=3)
    )
    for row in rows:
        assert epitopes_intact(row["sequence"], built["layout"])["preserved"] is True
        assert row["sequence"][23:29] == "AGSVAG"


def test_a_designed_body_with_a_non_canonical_residue_is_refused(tmp_path):
    # The gates inspect only epitope and interface positions, so an 'X' sampled
    # at a designable body position would otherwise pass unnoticed.
    built = _construct(tmp_path)
    free = built["layout"]["designable_positions"][0]
    letters = list(built["sequence"])
    letters[free] = "X"

    def designer(pdb_text, fixed, seq_per_sample, seed):
        return [{"sequence": "".join(letters)} for _ in range(seq_per_sample)]

    with pytest.raises(ValueError, match="non-residue characters: X"):
        redesign_construct(built, designer, NanoparticleConfig(seq_per_graft=1))
