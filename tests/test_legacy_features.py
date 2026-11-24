import json

import numpy as np
import pytest

from antigenify_surface.preparation.chemistry import (
    _canonicalize_mol2,
    _canonicalize_pdb,
    _map_prepared_records,
    _pdb_record,
    stable_atom_id,
)
from antigenify_surface.preparation.legacy_features import (
    LEGACY_FEATURE_NAMES,
    RESIDUE_FEATURES,
    _parse_mol2,
)


def test_identity_keeps_chain_and_insertion_code():
    assert stable_atom_id("A", 10, "", "CA") != stable_atom_id("B", 10, "", "CA")
    assert stable_atom_id("A", 10, "A", "CA") != stable_atom_id("A", 10, "", "CA")


def test_identity_is_compact_json_tuple():
    assert stable_atom_id("A", 10, "B", "CA") == '["A",10,"B","CA"]'


def _pdb_line(serial, name, altloc, resname, chain, resid, insertion, occupancy, xyz):
    element = name.lstrip("0123456789")[0]
    return (
        f"ATOM  {serial:5d} {name:^4s}{altloc:1s}{resname:>3s} {chain:1s}"
        f"{resid:4d}{insertion:1s}   {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
        f"{occupancy:6.2f}{10.0:6.2f}          {element:>2s}"
    )


def test_canonicalization_prefers_occupancy_then_blank_altloc(tmp_path):
    source = tmp_path / "input.pdb"
    source.write_text(
        "\n".join(
            [
                _pdb_line(1, "CA", "A", "ALA", "A", 7, "", 0.60, (1, 0, 0)),
                _pdb_line(2, "CA", "", "ALA", "A", 7, "", 0.60, (2, 0, 0)),
                _pdb_line(3, "CB", "B", "ALA", "A", 7, "", 0.70, (3, 0, 0)),
                _pdb_line(4, "CB", "A", "ALA", "A", 7, "", 0.80, (4, 0, 0)),
                "END",
            ]
        )
        + "\n"
    )

    records = _canonicalize_pdb(source, tmp_path / "canonical.pdb")

    assert [record["serial"] for record in records] == [2, 4]
    assert [entry["discarded_altloc"] for entry in records.provenance["dropped_alternates"]] == ["A", "B"]


def test_prepared_mapping_uses_biological_residue_and_rejects_heavy_changes():
    source = [
        {
            "serial": 1,
            "atom_name": "CB",
            "residue_name": "CYS",
            "chain": "A",
            "residue_number": 3,
            "insertion_code": "",
            "element": "C",
            "xyz_angstrom": [1.0, 2.0, 3.0],
        }
    ]
    provider = [
        {
            "serial": 8,
            "atom_name": "1CB",
            "residue_name": "ISU",
            "chain": "A",
            "residue_number": 3,
            "insertion_code": "",
            "element": "C",
            "xyz_angstrom": [1.0, 2.0, 3.0],
            "charge": 0.1,
            "radius_angstrom": 1.7,
        },
        {
            "serial": 9,
            "atom_name": "HB1",
            "residue_name": "ISU",
            "chain": "A",
            "residue_number": 3,
            "insertion_code": "",
            "element": "H",
            "xyz_angstrom": [1.2, 2.0, 3.0],
            "charge": 0.0,
            "radius_angstrom": 1.0,
        },
    ]

    atoms, records = _map_prepared_records(source, provider)

    assert atoms.residue_index.tolist() == [0, 0]
    assert records[0]["source_residue_name"] == records[1]["source_residue_name"] == "CYS"
    assert records[0]["source_atom_name"] == "CB"
    assert records[1]["origin"] == "provider_added_hydrogen"
    assert json.loads(atoms.ids[0]) == ["A", 3, "", "CB"]
    assert np.isfinite(atoms.xyz).all()


def test_legacy_feature_order_has_59_named_channels_and_retains_upstream_encodings():
    assert len(LEGACY_FEATURE_NAMES) == 59
    assert LEGACY_FEATURE_NAMES[32:41] == tuple(
        f"radial_density_{radius}_angstrom" for radius in range(2, 11)
    )
    assert LEGACY_FEATURE_NAMES[41:45] == (
        "sasa",
        "formal_charge",
        "heavy_atom_degree",
        "in_ring",
    )
    assert LEGACY_FEATURE_NAMES[-4:] == (
        "hydrophobe",
        "not_hydrophobe",
        "lumped_hydrophobe",
        "not_lumped_hydrophobe",
    )

    # These counterintuitive values are copied unchanged from pinned GrASP.
    assert RESIDUE_FEATURES["CYS"][22:28] == (1, 0, 0, 0, 0, 1)
    assert RESIDUE_FEATURES["GLU"][20:28] == (0, 0, 1, 0, 0, 0, 1, 0)
    assert RESIDUE_FEATURES["TYR"][20:28] == (1, 0, 1, 0, 0, 0, 0, 1)


def test_mol2_canonicalization_rejoins_forcefield_patch_labels(tmp_path):
    raw = tmp_path / "protein-forcefield.mol2"
    canonical = tmp_path / "protein.mol2"
    raw.write_text(
        """@<TRIPOS>MOLECULE
protein
2 1 0 0 0
SMALL
USER_CHARGES

@<TRIPOS>ATOM
      1  CB         1.0000    2.0000    3.0000 C.3     3  ISU3        0.1000
      2  C          2.0000    2.0000    3.0000 C.2     3  CYS3        0.2000
@<TRIPOS>BOND
     1    1    2    1
"""
    )
    mapped = [
        {
            "atom_name": "CB",
            "residue_number": 3,
            "xyz_angstrom": [1.0, 2.0, 3.0],
            "source_residue_name": "CYS",
        },
        {
            "atom_name": "C",
            "residue_number": 3,
            "xyz_angstrom": [2.0, 2.0, 3.0],
            "source_residue_name": "CYS",
        },
    ]

    evidence = _canonicalize_mol2(raw, canonical, mapped)

    assert "ISU3" in raw.read_text()
    assert "ISU3" not in canonical.read_text()
    assert canonical.read_text().count("CYS3") == 2
    assert evidence[0]["forcefield_residue_name"] == "ISU3"
    assert evidence[0]["biological_residue_name"] == "CYS"


def test_canonicalization_rejects_unsupported_hetero_residue(tmp_path):
    source = tmp_path / "input.pdb"
    source.write_text(
        _pdb_line(1, "CA", "", "ALA", "A", 1, "", 1.0, (1, 0, 0))
        + "\n"
        + _pdb_line(2, "SE", "", "MSE", "A", 2, "", 1.0, (2, 0, 0)).replace("ATOM  ", "HETATM")
        + "\nEND\n"
    )

    with pytest.raises(ValueError, match="unsupported HETATM residue.*MSE"):
        _canonicalize_pdb(source, tmp_path / "canonical.pdb")


def test_mol2_bonds_resolve_sparse_out_of_order_atom_ids(tmp_path):
    mol2 = tmp_path / "sparse.mol2"
    mol2.write_text(
        """@<TRIPOS>MOLECULE
protein
2 1 0 0 0
SMALL
USER_CHARGES

@<TRIPOS>ATOM
     30  C          1.0000    2.0000    3.0000 C.3     1  ALA1        0.1000
     10  H          2.0000    2.0000    3.0000 H       1  ALA1        0.0000
@<TRIPOS>BOND
      8  10  30  1
"""
    )

    records, bonds = _parse_mol2(mol2)

    assert [record["mol2_id"] for record in records] == [30, 10]
    assert bonds == [(1, 0, "1")]


def test_mol2_rejects_duplicate_and_unknown_atom_ids(tmp_path):
    duplicate = tmp_path / "duplicate.mol2"
    duplicate.write_text(
        """@<TRIPOS>MOLECULE
protein
2 0 0 0 0
SMALL
USER_CHARGES
@<TRIPOS>ATOM
      7 C 0 0 0 C.3 1 ALA1 0
      7 H 1 0 0 H   1 ALA1 0
"""
    )
    with pytest.raises(ValueError, match="duplicate MOL2 atom id 7"):
        _parse_mol2(duplicate)

    unknown = tmp_path / "unknown.mol2"
    unknown.write_text(
        """@<TRIPOS>MOLECULE
protein
1 1 0 0 0
SMALL
USER_CHARGES
@<TRIPOS>ATOM
      7 C 0 0 0 C.3 1 ALA1 0
@<TRIPOS>BOND
      1 7 99 1
"""
    )
    with pytest.raises(ValueError, match="unknown MOL2 atom id 99"):
        _parse_mol2(unknown)


def _mapping_atom(serial, name, element, xyz, *, charge=None, radius=None):
    record = {
        "serial": serial,
        "atom_name": name,
        "residue_name": "ALA",
        "chain": "A",
        "residue_number": 1,
        "insertion_code": "",
        "element": element,
        "xyz_angstrom": list(xyz),
    }
    if charge is not None:
        record["charge"] = charge
    if radius is not None:
        record["radius_angstrom"] = radius
    return record


def test_prepared_mapping_retains_source_hydrogen_identity():
    source = [
        _mapping_atom(1, "CA", "C", (0, 0, 0)),
        _mapping_atom(2, "HA", "H", (1, 0, 0)),
    ]
    provider = [
        _mapping_atom(8, "CA", "C", (0, 0, 0), charge=0.1, radius=1.7),
        _mapping_atom(9, "HA", "H", (1, 0, 0), charge=0.0, radius=1.0),
    ]

    atoms, records = _map_prepared_records(source, provider)

    assert records[1]["origin"] == "retained_input_atom"
    assert records[1]["source_atom_name"] == "HA"
    assert atoms.provenance["added_hydrogens"] == 0
    assert atoms.provenance["retained_input_hydrogens"] == 1


def test_prepared_mapping_rejects_dropped_source_hydrogen():
    # PDB2PQR re-protonates, so a source hydrogen it does not re-emit was replaced.
    # Accepting that is hydrogen stripping, which the cardinal rule forbids.
    source = [
        _mapping_atom(1, "CA", "C", (0, 0, 0)),
        _mapping_atom(2, "HA", "H", (1, 0, 0)),
    ]
    provider = [_mapping_atom(8, "CA", "C", (0, 0, 0), charge=0.1, radius=1.7)]

    with pytest.raises(RuntimeError, match="replaced source hydrogen.*HA"):
        _map_prepared_records(source, provider)


def test_prepared_mapping_rejects_reconstructed_dropped_and_ambiguous_heavy_atoms():
    # An unmatched provider heavy atom is reconstruction, which the cardinal
    # rule forbids; it is rejected rather than accepted and flagged.
    source = [_mapping_atom(1, "CA", "C", (0, 0, 0))]
    added = [
        _mapping_atom(7, "CA", "C", (0, 0, 0), charge=0.1, radius=1.7),
        _mapping_atom(8, "CB", "C", (4, 0, 0), charge=0.1, radius=1.7),
    ]
    with pytest.raises(RuntimeError, match="reconstructed heavy atom.*CB"):
        _map_prepared_records(source, added)

    # A source heavy atom no provider atom maps to at all is genuine loss and
    # still rejects.
    dropped_source = [
        _mapping_atom(1, "CA", "C", (0, 0, 0)),
        _mapping_atom(2, "CB", "C", (1, 0, 0)),
    ]
    retained = [_mapping_atom(8, "CA", "C", (0, 0, 0), charge=0.1, radius=1.7)]
    with pytest.raises(RuntimeError, match="dropped input heavy atom.*CB"):
        _map_prepared_records(dropped_source, retained)

    # Two same-coordinate heavy candidates with no name match are still ambiguous.
    ambiguous_source = [
        _mapping_atom(1, "CA", "C", (0, 0, 0)),
        _mapping_atom(2, "CB", "C", (0, 0, 0)),
    ]
    ambiguous = [_mapping_atom(8, "CX", "C", (0, 0, 0), charge=0.1, radius=1.7)]
    with pytest.raises(RuntimeError, match="coordinate mapping is ambiguous"):
        _map_prepared_records(ambiguous_source, ambiguous)


def test_explicit_unsupported_element_is_preserved_for_rejection():
    selenium = _pdb_line(1, "SE", "", "ALA", "A", 1, "", 1.0, (0, 0, 0))
    selenium = selenium[:-2] + "SE"
    record = _pdb_record(selenium)

    assert record["element"] == "SE"
    provider = [{**record, "charge": 0.0, "radius_angstrom": 1.9}]
    with pytest.raises(ValueError, match="unsupported protein elements.*SE"):
        _map_prepared_records([record], provider)


def test_malformed_legacy_element_field_still_infers_from_atom_name():
    legacy = _pdb_line(1, "SG", "", "CYS", "A", 1, "", 1.0, (0, 0, 0))
    legacy = legacy[:-2] + " 3"

    assert _pdb_record(legacy)["element"] == "S"


def test_prepared_mapping_clean_set_survives_without_dead_reconciliation_provenance():
    # Retained atom + provider-added hydrogen survive. Reconstruction and
    # replacement are rejected upstream, so their counters no longer exist.
    source = [_mapping_atom(1, "CA", "C", (0, 0, 0))]
    provider = [
        _mapping_atom(7, "CA", "C", (0, 0, 0), charge=0.1, radius=1.7),
        _mapping_atom(8, "HA", "H", (1, 0, 0), charge=0.1, radius=1.0),
    ]
    atoms, records = _map_prepared_records(source, provider)
    assert [r["origin"] for r in records] == ["retained_input_atom", "provider_added_hydrogen"]
    assert atoms.provenance["added_hydrogens"] == 1
    assert "added_heavy_atoms" not in atoms.provenance
    assert "dropped_protein_atoms" not in atoms.provenance
