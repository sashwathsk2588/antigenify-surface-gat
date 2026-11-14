from __future__ import annotations

import numpy as np
import pytest

from antigenify_surface.nanoparticle.config import SubunitSpec
from antigenify_surface.nanoparticle.subunit import load_subunit


def _pdb(residues: str) -> str:
    """One CA line per residue, 3.8 A apart along x."""
    three = {"A": "ALA", "G": "GLY", "S": "SER", "V": "VAL"}
    lines = []
    for index, letter in enumerate(residues, start=1):
        x = 3.8 * index
        lines.append(
            f"ATOM  {index:5d}  CA  {three[letter]} A{index:4d}    "
            f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C"
        )
    return "\n".join(lines) + "\n"


def _identity_and_c2() -> list[list[list[float]]]:
    return [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
    ]


def _spec(tmp_path, residues="AGSVAG", interface=(0, 1), operators=None):
    path = tmp_path / "subunit.pdb"
    path.write_text(_pdb(residues))
    return SubunitSpec(
        structure_path=path,
        interface_residues=tuple(interface),
        operators=tuple(operators if operators is not None else _identity_and_c2()),
        fusion_terminus="N",
        chain="A",
    )


def test_a_valid_subunit_loads_with_its_sequence_and_operators(tmp_path):
    loaded = load_subunit(_spec(tmp_path))
    assert loaded.sequence == "AGSVAG"
    assert loaded.residue_count == 6
    assert loaded.interface_positions == (0, 1)
    assert len(loaded.operators) == 2
    assert loaded.operators[0].shape == (3, 3)


def test_an_interface_index_out_of_range_is_refused(tmp_path):
    spec = _spec(tmp_path, residues="AGS", interface=(0, 7))
    with pytest.raises(ValueError, match="interface residue 7.*3 residues"):
        load_subunit(spec)


def test_a_negative_interface_index_is_refused(tmp_path):
    with pytest.raises(ValueError, match="interface residue -1"):
        load_subunit(_spec(tmp_path, interface=(-1,)))


def test_an_empty_interface_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at least one interface residue"):
        load_subunit(_spec(tmp_path, interface=()))


def test_an_operator_that_is_not_a_proper_rotation_is_refused(tmp_path):
    # Determinant -1: a reflection. Expanding with it would mirror the subunit
    # and make every clash measurement meaningless.
    reflection = [[[1, 0, 0], [0, 1, 0], [0, 0, -1]]]
    with pytest.raises(ValueError, match="operator 0 is not a proper rotation"):
        load_subunit(_spec(tmp_path, operators=reflection))


def test_a_non_orthogonal_operator_is_refused(tmp_path):
    skew = [[[1, 0.5, 0], [0, 1, 0], [0, 0, 1]]]
    with pytest.raises(ValueError, match="operator 0 is not a proper rotation"):
        load_subunit(_spec(tmp_path, operators=skew))


def test_the_identity_operator_must_be_present(tmp_path):
    # Without identity the original subunit is absent from its own particle.
    c2_only = [[[-1, 0, 0], [0, -1, 0], [0, 0, 1]]]
    with pytest.raises(ValueError, match="must include the identity"):
        load_subunit(_spec(tmp_path, operators=c2_only))


def test_a_badly_shaped_operator_is_refused(tmp_path):
    with pytest.raises(ValueError, match="operator 0 must be 3x3"):
        load_subunit(_spec(tmp_path, operators=[[[1, 0], [0, 1]]]))


def test_a_missing_structure_file_names_the_path(tmp_path):
    spec = SubunitSpec(
        structure_path=tmp_path / "absent.pdb",
        interface_residues=(0,),
        operators=tuple(_identity_and_c2()),
        fusion_terminus="N",
        chain="A",
    )
    with pytest.raises(ValueError, match="absent.pdb"):
        load_subunit(spec)


def test_a_structure_without_ca_atoms_is_refused_naming_the_path(tmp_path):
    path = tmp_path / "no_ca.pdb"
    path.write_text("REMARK no coordinates here\n")
    spec = SubunitSpec(
        structure_path=path,
        interface_residues=(0,),
        operators=tuple(_identity_and_c2()),
        fusion_terminus="N",
        chain="A",
    )
    with pytest.raises(ValueError, match="no_ca.pdb.*no readable sequence"):
        load_subunit(spec)


def _chain_line(serial: int, name: str, residue: str, chain: str, number: int,
                record: str = "ATOM  ") -> str:
    return (
        f"{record}{serial:5d} {name:<4s} {residue:>3s} {chain}{number:4d}    "
        f"{3.8 * number:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C"
    )


def _spec_from_lines(tmp_path, lines, chain):
    path = tmp_path / "multi.pdb"
    path.write_text("\n".join(lines) + "\n")
    return SubunitSpec(
        structure_path=path,
        interface_residues=(0,),
        operators=tuple(_identity_and_c2()),
        fusion_terminus="N",
        chain=chain,
    )


def test_only_the_configured_chain_is_read(tmp_path):
    lines = [
        _chain_line(1, " CA ", "ALA", "A", 1),
        _chain_line(2, " CA ", "GLY", "A", 2),
        _chain_line(3, " CA ", "SER", "B", 1),
        _chain_line(4, " CA ", "VAL", "B", 2),
        _chain_line(5, " CA ", "VAL", "B", 3),
    ]
    loaded = load_subunit(_spec_from_lines(tmp_path, lines, "B"))
    assert loaded.sequence == "SVV"
    assert loaded.residue_count == 3
    assert "ALA" not in loaded.pdb_text


def test_an_absent_chain_is_refused_naming_it_and_the_chains_found(tmp_path):
    lines = [_chain_line(1, " CA ", "ALA", "A", 1), _chain_line(2, " CA ", "GLY", "C", 1)]
    with pytest.raises(ValueError, match="chain 'B'.*found chains: A, C"):
        load_subunit(_spec_from_lines(tmp_path, lines, "B"))


def test_a_hetatm_calcium_ion_is_not_counted_as_a_residue(tmp_path):
    lines = [
        _chain_line(1, " CA ", "ALA", "A", 1),
        _chain_line(2, " CA ", "GLY", "A", 2),
        _chain_line(3, "CA  ", " CA", "A", 3, record="HETATM"),
    ]
    loaded = load_subunit(_spec_from_lines(tmp_path, lines, "A"))
    assert loaded.sequence == "AG"
    assert loaded.residue_count == 2


def test_a_multi_model_structure_is_refused_naming_the_path(tmp_path):
    # A FrameDiff trajectory file has one MODEL per frame. Filtering to ATOM
    # records would otherwise drop the MODEL markers and load 2x residues as if
    # it were one structure, defeating the downstream multi-MODEL guard.
    spec = _spec(tmp_path, residues="AGS", interface=(0,))
    block = _pdb("AGS")
    spec.structure_path.write_text(
        f"MODEL        1\n{block}ENDMDL\nMODEL        2\n{block}ENDMDL\n"
    )
    with pytest.raises(ValueError, match="subunit.pdb.*single-state"):
        load_subunit(spec)
