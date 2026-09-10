import numpy as np
import pytest
import torch

from antigenify_surface.graph import bind_legacy_features, build_graph, radius_edges
from antigenify_surface.preparation import PreparedAtoms
from antigenify_surface.schema import validate_graph


def test_radius_edges_are_bidirectional_without_self_loops():
    edges = radius_edges(
        np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        5.0,
    )

    assert {tuple(edge) for edge in edges.T} == {(0, 1), (1, 0)}


def test_radius_edges_include_cutoff_boundary_and_reject_coincident_atoms():
    edges = radius_edges(np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]), 5.0)
    np.testing.assert_array_equal(edges, [[0, 1], [1, 0]])

    with pytest.raises(ValueError, match="coincident"):
        radius_edges(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), 5.0)


def _inputs():
    ids = ["a", "b", "c", "d", "e"]
    atoms = PreparedAtoms(
        ids=ids,
        xyz=np.array(
            [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0],
             [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
        ),
        radii=np.ones(5),
        charges=np.zeros(5),
        residue_index=np.array([10, 10, 20, 30, 40]),
        provenance={"structure_id": "hand-checked"},
    )
    legacy = np.zeros((5, 59), dtype=np.float64)
    legacy[:, 0] = np.arange(10.0, 15.0)
    # The graph surface is legacy hydrogen-aggregated SASA, independent of
    # descriptor availability and SES ownership metadata.
    legacy[0, 41] = 0.02
    descriptors = np.arange(25.0).reshape(5, 5)
    valid = np.ones((5, 5), dtype=bool)
    valid[1, 2] = False
    descriptors[1, 2] = np.nan
    valid[3, [0, 4]] = False
    descriptors[3, [0, 4]] = np.nan
    return atoms, legacy, descriptors, valid


def test_bind_legacy_features_joins_schema_atom_ids_and_records_the_binding():
    atoms, legacy, _, _ = _inputs()
    order = [2, 0, 4, 1, 3]
    schema = {"atom_ids": [atoms.ids[index] for index in order]}

    bound, aligned = bind_legacy_features(atoms, legacy[order], schema)

    np.testing.assert_array_equal(aligned[:, 0], [10, 11, 12, 13, 14])
    assert bound.ids == atoms.ids
    assert bound.provenance["legacy_atom_ids"] == atoms.ids
    assert "legacy_atom_ids" not in atoms.provenance


def test_build_graph_selects_surface_neighbors_and_remaps_atoms_and_edges():
    atoms, legacy, descriptors, valid = _inputs()
    atoms.provenance["legacy_atom_ids"] = atoms.ids.copy()

    graph = build_graph(
        atoms,
        legacy,
        descriptors,
        valid,
        bonds={(0, 0): 5, (0, 1): 0, (1, 3): 2},
        feature_hash="feature-v1",
    )

    validate_graph(graph)
    assert graph.atom_ids == ["a", "b", "d"]
    assert graph.structure_id == "hand-checked"
    assert graph.feature_hash == "feature-v1"
    assert graph.source_atom_index.tolist() == [0, 1, 3]
    assert graph.source_residue_index.tolist() == [10, 10, 30]
    assert graph.residue_index.tolist() == [0, 0, 1]
    assert graph.num_residues == 2
    assert graph.surf_mask.tolist() == [True, False, False]
    np.testing.assert_allclose(
        graph.y.numpy(),
        [[0, 1, 2, 3, 4], [5, 6, np.nan, 8, 9], [np.nan, 16, 17, 18, np.nan]],
        equal_nan=True,
    )
    assert graph.target_valid.tolist() == [
        [True, True, True, True, True],
        [True, True, False, True, True],
        [False, True, True, True, False],
    ]
    assert torch.isnan(graph.y[1, 2])
    assert graph.x[1, 62].item() == 0.0

    np.testing.assert_array_equal(
        graph.edge_index.numpy(),
        [[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]],
    )
    # Degree is measured on the full radius graph before subgraph extraction.
    np.testing.assert_array_equal(graph.x[:, 59].numpy(), [2.0, 3.0, 4.0])
    np.testing.assert_allclose(graph.edge_attr[0].numpy(), [0.2, 1, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(graph.edge_attr[1].numpy(), [0.0, 0, 0, 0, 0, 1, 0])
    np.testing.assert_allclose(graph.edge_attr[3].numpy(), [0.8, 0, 0, 1, 0, 0, 0])
    assert not graph.edge_attr[:, 6].any()


def test_build_graph_requires_bound_legacy_ids_and_usable_surface_graph():
    atoms, legacy, descriptors, valid = _inputs()
    with pytest.raises(ValueError, match="legacy_atom_ids"):
        build_graph(atoms, legacy, descriptors, valid, {}, "hash")

    atoms.provenance["legacy_atom_ids"] = list(reversed(atoms.ids))
    with pytest.raises(ValueError, match="legacy_atom_ids"):
        build_graph(atoms, legacy, descriptors, valid, {}, "hash")

    atoms.provenance["legacy_atom_ids"] = atoms.ids.copy()
    legacy[:, 41] = 0.0
    with pytest.raises(ValueError, match="surface"):
        build_graph(atoms, legacy, descriptors, valid, {}, "hash")

    legacy[4, 41] = 0.02
    atoms.xyz[4, 0] = 20.0
    with pytest.raises(ValueError, match="fewer than two"):
        build_graph(atoms, legacy, descriptors, valid, {}, "hash")
