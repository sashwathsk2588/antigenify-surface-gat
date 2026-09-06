from __future__ import annotations

from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from antigenify_surface.encoder import SurfaceEncoder
from antigenify_surface.export import export_fingerprint
from antigenify_surface.fixtures import toy_graph
from antigenify_surface.schema import feature_schema


def _encoder(**config: object) -> SurfaceEncoder:
    torch.manual_seed(7)
    return SurfaceEncoder(config).eval()


def _permuted_graph(graph, permutation: torch.Tensor):
    permuted = deepcopy(graph)
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(permutation.numel())
    for field in ("x", "pos", "y", "target_valid", "surf_mask", "residue_index"):
        setattr(permuted, field, getattr(graph, field)[permutation])
    permuted.edge_index = inverse[graph.edge_index]
    permuted.atom_ids = [graph.atom_ids[index] for index in permutation.tolist()]
    return permuted


def test_batch_independence_and_pooling():
    model = _encoder(
        hidden_dim=64,
        group_layers=12,
        GAT_heads=4,
        drop_prob=0.1,
        weight_groups=1,
        GAT_aggr="mean",
    )
    first, second = toy_graph(1), toy_graph(2)

    one = model([first])[0]
    two = model([first, second])[0]

    assert set(one) == {
        "descriptor_predictions",
        "reconstruction",
        "atom_embeddings",
        "residue_embeddings",
        "residue_valid",
        "global_fingerprint",
    }
    torch.testing.assert_close(
        one["global_fingerprint"],
        two["global_fingerprint"],
        rtol=1e-4,
        atol=1e-5,
    )
    assert one["global_fingerprint"].shape == (128,)
    assert one["residue_embeddings"].shape == (4, 64)
    assert one["residue_valid"].dtype == torch.bool

    visible = one["atom_embeddings"][first.surf_mask]
    expected_fingerprint = torch.cat((visible.mean(0), visible.max(0).values))
    torch.testing.assert_close(one["global_fingerprint"], expected_fingerprint)
    for residue_index in range(first.num_residues):
        take = first.surf_mask & (first.residue_index == residue_index)
        torch.testing.assert_close(
            one["residue_embeddings"][residue_index],
            one["atom_embeddings"][take].mean(0),
        )


def test_partial_config_merges_explicit_defaults():
    model = _encoder(hidden_dim=32)
    output = model([toy_graph()])[0]

    assert len(model.core.message_layers) == 12
    assert model.core.weight_groups == 1
    assert model.core.message_layers[0].GAT.heads == 4
    assert model.core.message_layers[0].GAT.dropout == 0.1
    assert output["descriptor_predictions"].shape == (8, 5)
    assert output["reconstruction"].shape == (8, 75)
    assert output["atom_embeddings"].shape == (8, 32)
    assert output["global_fingerprint"].shape == (64,)


def test_residue_without_surface_atoms_is_zero_and_invalid():
    graph = toy_graph()
    graph.surf_mask[2:4] = False

    output = _encoder(group_layers=1)([graph])[0]

    assert output["residue_valid"].tolist() == [True, False, True, True]
    torch.testing.assert_close(
        output["residue_embeddings"][1],
        torch.zeros(64),
    )


def test_embeddings_are_rigid_transform_invariant():
    graph = toy_graph(17)
    transformed = deepcopy(graph)
    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    transformed.pos = graph.pos @ rotation.T + torch.tensor([11.0, -3.0, 5.0])
    model = _encoder(group_layers=2)

    original_output, transformed_output = model([graph, transformed])

    for key in original_output:
        torch.testing.assert_close(
            original_output[key],
            transformed_output[key],
            rtol=1e-4,
            atol=1e-5,
        )


def test_embeddings_follow_node_permutation():
    graph = toy_graph(29)
    permutation = torch.tensor([5, 2, 7, 0, 3, 6, 1, 4])
    permuted = _permuted_graph(graph, permutation)
    model = _encoder(group_layers=2)

    original_output, permuted_output = model([graph, permuted])

    for key in ("descriptor_predictions", "reconstruction", "atom_embeddings"):
        torch.testing.assert_close(
            permuted_output[key],
            original_output[key][permutation],
            rtol=1e-4,
            atol=1e-5,
        )
    for key in ("residue_embeddings", "residue_valid", "global_fingerprint"):
        torch.testing.assert_close(
            permuted_output[key],
            original_output[key],
            rtol=1e-4,
            atol=1e-5,
        )


def test_empty_surface_is_rejected_before_pooling():
    graph = toy_graph()
    graph.surf_mask.fill_(False)

    with pytest.raises(ValueError, match=r"synthetic-0.*surf_mask.*surface atom"):
        _encoder(group_layers=1)([graph])


def test_export_round_trip_is_portable_and_self_describing(tmp_path):
    graph = toy_graph(43)
    output = _encoder(group_layers=1)([graph])[0]
    destination = tmp_path / "nested" / "fingerprint.npz"
    metadata = {
        "config_hash": "sha256:config-123",
        "checkpoint_hash": "sha256:checkpoint-456",
        "provenance": {"tool": "unit-test", "version": "1"},
    }

    export_fingerprint(destination, graph, output, metadata)

    assert destination.is_file()
    manifest_path = destination.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["graph_schema"] == feature_schema()
    assert manifest["structure_id"] == graph.structure_id
    assert manifest["feature_hash"] == graph.feature_hash
    assert manifest["atom_ids"] == graph.atom_ids
    assert manifest["num_residues"] == graph.num_residues
    assert manifest["surf_mask"] == graph.surf_mask.tolist()
    assert manifest["target_valid"] == graph.target_valid.tolist()
    assert manifest["residue_index"] == graph.residue_index.tolist()
    assert manifest["residue_valid"] == output["residue_valid"].tolist()
    assert manifest["config_hash"] == metadata["config_hash"]
    assert manifest["checkpoint_hash"] == metadata["checkpoint_hash"]
    assert manifest["provenance"] == metadata["provenance"]

    with np.load(destination, allow_pickle=False) as archive:
        assert set(archive.files) == {
            "descriptor_predictions",
            "reconstruction",
            "atom_embeddings",
            "residue_embeddings",
            "residue_valid",
            "global_fingerprint",
            "surf_mask",
            "target_valid",
            "residue_index",
        }
        assert all(archive[name].dtype != object for name in archive.files)
        np.testing.assert_allclose(
            archive["global_fingerprint"],
            output["global_fingerprint"].detach().cpu().numpy(),
        )


@pytest.mark.parametrize(
    ("destination", "metadata", "message"),
    [
        ("fingerprint.npy", {"config_hash": "a", "checkpoint_hash": "b", "provenance": {}}, "\\.npz"),
        ("fingerprint.npz", {"checkpoint_hash": "b", "provenance": {}}, "config_hash"),
        ("fingerprint.npz", {"config_hash": "a", "provenance": {}}, "checkpoint_hash"),
        ("fingerprint.npz", {"config_hash": "a", "checkpoint_hash": "b"}, "provenance"),
    ],
)
def test_export_rejects_ambiguous_path_or_incomplete_metadata(
    tmp_path, destination, metadata, message
):
    graph = toy_graph()
    output = _encoder(group_layers=1)([graph])[0]

    with pytest.raises(ValueError, match=message):
        export_fingerprint(tmp_path / destination, graph, output, metadata)
