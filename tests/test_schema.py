from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from antigenify_surface.fixtures import toy_graph
from antigenify_surface.schema import feature_schema, validate_graph


def test_graph_contract_and_invalid_coordinates():
    g = toy_graph()
    validate_graph(g)
    assert g.x.shape == (8, 75)
    assert g.edge_attr.shape[1] == 7
    g.pos[0, 0] = float("nan")
    with pytest.raises(ValueError, match=r"synthetic-0.*coordinates"):
        validate_graph(g)


def test_toy_graph_is_seeded_and_uses_declared_dtypes():
    first = toy_graph(seed=17)
    second = toy_graph(seed=17)
    other = toy_graph(seed=29)

    assert torch.equal(first.x, second.x)
    assert not torch.equal(first.x, other.x)
    assert first.x.dtype == first.edge_attr.dtype == first.pos.dtype == first.y.dtype == torch.float32
    assert first.edge_index.dtype == first.residue_index.dtype == torch.int64
    assert first.target_valid.dtype == first.surf_mask.dtype == torch.bool
    assert torch.equal(first.y, first.x[:, 60:65])


def test_feature_schema_names_all_channels_and_units():
    schema = feature_schema()

    assert schema["version"] == "grasp-masif-surface-v2"
    assert len(schema["channels"]) == 75
    assert [entry["index"] for entry in schema["channels"]] == list(range(75))
    assert [entry["name"] for entry in schema["upstream"]] == [
        "residue_ala",
        "residue_arg",
        "residue_asn",
        "residue_asp",
        "residue_cys",
        "residue_gln",
        "residue_glu",
        "residue_gly",
        "residue_his",
        "residue_ile",
        "residue_leu",
        "residue_lys",
        "residue_met",
        "residue_phe",
        "residue_pro",
        "residue_ser",
        "residue_thr",
        "residue_trp",
        "residue_tyr",
        "residue_val",
        "residue_polar",
        "residue_nonpolar",
        "residue_acidic",
        "residue_basic",
        "residue_neutral",
        "residue_charge_positive",
        "residue_charge_negative",
        "residue_charge_neutral",
        "element_c",
        "element_n",
        "element_o",
        "element_s",
        "radial_density_2_angstrom",
        "radial_density_3_angstrom",
        "radial_density_4_angstrom",
        "radial_density_5_angstrom",
        "radial_density_6_angstrom",
        "radial_density_7_angstrom",
        "radial_density_8_angstrom",
        "radial_density_9_angstrom",
        "radial_density_10_angstrom",
        "sasa",
        "formal_charge",
        "heavy_atom_degree",
        "in_ring",
        "not_in_ring",
        "aromatic",
        "not_aromatic",
        "atomic_mass",
        "hybridization_sp2",
        "hybridization_sp3",
        "acceptor",
        "not_acceptor",
        "donor",
        "not_donor",
        "hydrophobe",
        "not_hydrophobe",
        "lumped_hydrophobe",
        "not_lumped_hydrophobe",
        "graph_degree",
    ]
    assert schema["upstream"][41]["unit"] == "angstrom^2"
    assert schema["duplicate_channels"] == [
        "sasa",
        "hydrophobe",
        "not_hydrophobe",
        "lumped_hydrophobe",
        "not_lumped_hydrophobe",
    ]
    assert [(entry["name"], entry["unit"]) for entry in schema["descriptors"]] == [
        ("mean_curvature", "angstrom^-1"),
        ("gaussian_curvature", "angstrom^-2"),
        ("electrostatic_potential", "provider_native"),
        ("sasa", "angstrom^2"),
        ("residue_hydropathy", "scale_native"),
    ]
    assert [entry["name"] for entry in schema["validity"]] == [
        "mean_curvature_valid",
        "gaussian_curvature_valid",
        "electrostatic_potential_valid",
        "sasa_valid",
        "residue_hydropathy_valid",
    ]
    assert [entry["name"] for entry in schema["corruption"]] == [
        "mean_curvature_corrupted",
        "gaussian_curvature_corrupted",
        "electrostatic_potential_corrupted",
        "sasa_corrupted",
        "residue_hydropathy_corrupted",
    ]
    assert all(entry["meaning"] and entry["unit"] for entry in schema["channels"])


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("x", torch.zeros(8, 74, dtype=torch.float32), "x"),
        ("edge_index", torch.zeros(3, 2, dtype=torch.int64), "edge_index"),
        ("edge_attr", torch.zeros(14, 6, dtype=torch.float32), "edge_attr"),
        ("pos", torch.zeros(8, 2, dtype=torch.float32), "coordinates"),
        ("y", torch.zeros(8, 4, dtype=torch.float32), "y"),
        ("target_valid", torch.ones(8, 4, dtype=torch.bool), "target_valid"),
        ("surf_mask", torch.ones(7, dtype=torch.bool), "surf_mask"),
        ("residue_index", torch.arange(7, dtype=torch.int64), "residue_index"),
    ],
)
def test_validate_graph_rejects_declared_shape_violations(field, replacement, message):
    g = toy_graph()
    setattr(g, field, replacement)

    with pytest.raises(ValueError, match=rf"synthetic-0.*{message}"):
        validate_graph(g)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("x", torch.zeros(8, 75, dtype=torch.float64)),
        ("edge_index", torch.zeros(2, 14, dtype=torch.int32)),
        ("edge_attr", torch.zeros(14, 7, dtype=torch.float64)),
        ("pos", torch.zeros(8, 3, dtype=torch.float64)),
        ("y", torch.zeros(8, 5, dtype=torch.float64)),
        ("target_valid", torch.ones(8, 5, dtype=torch.int64)),
        ("surf_mask", torch.ones(8, dtype=torch.int64)),
        ("residue_index", torch.arange(8, dtype=torch.int32)),
    ],
)
def test_validate_graph_rejects_declared_dtype_violations(field, replacement):
    g = toy_graph()
    setattr(g, field, replacement)

    with pytest.raises(ValueError, match=rf"synthetic-0.*{field}"):
        validate_graph(g)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda g: g.edge_index.__setitem__((0, 0), 8), "edge_index"),
        (lambda g: g.edge_index.__setitem__((0, 0), -1), "edge_index"),
        (lambda g: g.atom_ids.__setitem__(1, g.atom_ids[0]), "atom_ids"),
        (lambda g: setattr(g, "atom_ids", g.atom_ids[:-1]), "atom_ids"),
        (lambda g: g.surf_mask.fill_(False), "surf_mask"),
        (lambda g: g.residue_index.__setitem__(0, -1), "residue_index"),
        (lambda g: g.residue_index.__setitem__(slice(None), torch.arange(8) // 3), "num_residues"),
        (lambda g: setattr(g, "num_residues", 5), "num_residues"),
        (lambda g: setattr(g, "structure_id", ""), "structure_id"),
        (lambda g: setattr(g, "feature_hash", ""), "feature_hash"),
    ],
)
def test_validate_graph_rejects_identity_topology_and_surface_violations(mutate, message):
    g = toy_graph()
    mutate(g)

    with pytest.raises(ValueError, match=message):
        validate_graph(g)


def test_validate_graph_requires_dense_residue_indices():
    g = toy_graph()
    g.residue_index = torch.tensor([0, 0, 2, 2, 3, 3, 3, 3], dtype=torch.int64)

    with pytest.raises(ValueError, match=r"synthetic-0.*residue_index.*dense"):
        validate_graph(g)


def test_validate_graph_allows_nonfinite_missing_targets_but_requires_finite_model_features():
    g = toy_graph()
    g.target_valid[0, 0] = False
    g.x[0, 65] = 0
    g.y[0, 0] = float("nan")
    g.x[0, 60] = 0
    validate_graph(g)

    g.x[0, 60] = float("nan")
    with pytest.raises(ValueError, match=r"synthetic-0.*x.*finite"):
        validate_graph(g)


def test_validate_graph_rejects_nonfinite_valid_target_and_invalid_mask_channels():
    g = toy_graph()
    g.y[0, 0] = float("nan")
    with pytest.raises(ValueError, match=r"synthetic-0.*y.*valid"):
        validate_graph(g)

    g = toy_graph()
    g.x[0, 65] = 0.5
    with pytest.raises(ValueError, match=r"synthetic-0.*validity"):
        validate_graph(g)

    g = toy_graph()
    g.x[0, 70] = 2.0
    with pytest.raises(ValueError, match=r"synthetic-0.*corruption"):
        validate_graph(g)


def test_feature_schema_returns_independent_values():
    first = feature_schema()
    pristine = deepcopy(first)
    first["channels"][0]["name"] = "changed"

    assert feature_schema() == pristine
