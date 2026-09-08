from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional as F
from torch_geometric.data import Data

from antigenify_surface.fixtures import toy_graph
from antigenify_surface.losses import surface_loss
from antigenify_surface.masking import mask_graph
from antigenify_surface.schema import feature_schema


def test_masking_hides_named_descriptors_and_duplicate_without_mutation():
    graph = toy_graph(seed=17)
    clean_x = graph.x.clone()
    clean_y = graph.y.clone()
    schema = feature_schema()

    corrupt, target_mask, reconstruction_mask = mask_graph(
        graph,
        schema,
        torch.Generator().manual_seed(17),
        rate=1.0,
    )

    assert target_mask.all()
    assert not corrupt.x[:, 41].any()  # upstream SASA duplicates the named target
    assert not corrupt.x[:, 55:59].any()  # named hydrophobic duplicates of hydropathy
    assert not corrupt.x[:, 60:65].any()
    assert corrupt.x[:, 70:75].eq(1).all()
    assert reconstruction_mask[:, [41, 55, 56, 57, 58, 60, 61, 62, 63, 64]].all()
    assert not reconstruction_mask[:, 65:75].any()
    assert torch.equal(graph.x, clean_x)
    assert torch.equal(graph.y, clean_y)


def test_masking_is_seeded_and_forces_one_eligible_surface_atom_at_zero_rate():
    graph = toy_graph(seed=29)
    graph.surf_mask[0] = False
    graph.target_valid[1] = False
    graph.x[1, 65:70] = 0
    schema = feature_schema()

    first = mask_graph(graph, schema, torch.Generator().manual_seed(7), rate=0.0)
    second = mask_graph(graph, schema, torch.Generator().manual_seed(7), rate=0.0)
    corrupt, target_mask, reconstruction_mask = first

    assert torch.equal(first[0].x, second[0].x)
    assert torch.equal(first[1], second[1])
    assert torch.equal(first[2], second[2])
    assert target_mask.any(dim=1).sum() == 1
    assert not target_mask[0].any()
    assert not target_mask[1].any()
    selected = target_mask.any(dim=1)
    assert target_mask[selected].all()
    assert reconstruction_mask[selected, 60:65].all()
    assert corrupt.x[selected, 70:75].eq(1).all()


def test_masking_rejects_graph_without_an_eligible_surface_atom():
    graph = toy_graph()
    graph.target_valid[:] = False
    graph.x[:, 65:70] = 0

    with pytest.raises(ValueError, match="eligible surface atom"):
        mask_graph(graph, feature_schema(), torch.Generator().manual_seed(0))


def test_masking_supports_fixture_style_flat_schema_without_hardcoded_duplicates():
    graph = toy_graph()
    schema = {
        "duplicate_channels": [42, 56, 57],
        "continuous": list(range(65)),
        "binary": [56, 57],
        "categorical_groups": [],
    }

    corrupt, target_mask, reconstruction_mask = mask_graph(
        graph,
        schema,
        torch.Generator().manual_seed(17),
        rate=1.0,
    )

    assert target_mask.all()
    assert corrupt.x[:, [42, 56, 57, 60, 61, 62, 63, 64]].eq(0).all()
    assert corrupt.x[:, 70:75].eq(1).all()
    assert reconstruction_mask[:, [42, 56, 57, 60, 61, 62, 63, 64]].all()


def test_surface_loss_excludes_invalid_targets_and_averages_active_targets_equally():
    graph = toy_graph()
    graph.target_valid[:] = False
    graph.x[:, 65:70] = 0
    graph.y[:] = float("nan")
    graph.target_valid[0, 0] = True
    graph.target_valid[1, 0] = True
    graph.target_valid[0, 1] = True
    graph.x[0, 65] = graph.x[1, 65] = graph.x[0, 66] = 1
    graph.y[0, 0], graph.y[1, 0], graph.y[0, 1] = 1.0, 3.0, 2.0
    pred = torch.zeros(8, 5, requires_grad=True)
    recon = torch.randn(8, 75, requires_grad=True)
    target_mask = torch.zeros(8, 5, dtype=torch.bool)
    target_mask[:2] = True
    reconstruction_mask = torch.zeros(8, 75, dtype=torch.bool)

    losses = surface_loss(
        pred,
        recon,
        graph,
        target_mask,
        reconstruction_mask,
        feature_schema(),
    )

    assert losses["mean_curvature"].item() == pytest.approx(5.0)
    assert losses["gaussian_curvature"].item() == pytest.approx(4.0)
    assert losses["primary"].item() == pytest.approx(4.5)
    assert losses["auxiliary"].item() == 0.0
    assert losses["total"].item() == pytest.approx(4.5)
    losses["total"].backward()
    assert torch.isfinite(pred.grad).all()
    assert torch.isfinite(recon.grad).all()
    assert recon.grad.eq(0).all()


def test_surface_loss_uses_binary_categorical_and_continuous_objectives():
    clean = Data(
        x=torch.tensor([[2.0, 1.0, 0.0, 0.0, 1.0]]),
        y=torch.zeros(1, 5),
        target_valid=torch.ones(1, 5, dtype=torch.bool),
    )
    pred = torch.zeros(1, 5, requires_grad=True)
    recon = torch.tensor([[5.0, 0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    target_mask = torch.ones(1, 5, dtype=torch.bool)
    reconstruction_mask = torch.ones(1, 5, dtype=torch.bool)
    schema = {
        "descriptors": [
            {"name": "target_a", "index": 0},
            {"name": "target_b", "index": 1},
            {"name": "target_c", "index": 2},
            {"name": "target_d", "index": 3},
            {"name": "target_e", "index": 4},
        ],
        "continuous": [0],
        "binary": [1],
        "categorical_groups": [[2, 3, 4]],
    }

    losses = surface_loss(pred, recon, clean, target_mask, reconstruction_mask, schema)

    expected = (torch.tensor(9.0) + F.binary_cross_entropy_with_logits(torch.tensor(0.0), torch.tensor(1.0)) + math.log(3)) / 3
    assert losses["primary"].item() == 0.0
    assert losses["auxiliary"].item() == pytest.approx(expected.item())
    assert losses["total"].item() == pytest.approx(0.1 * expected.item())
    losses["total"].backward()
    assert torch.isfinite(pred.grad).all()
    assert torch.isfinite(recon.grad).all()


def test_surface_loss_never_reconstructs_validity_or_corruption_indicators():
    graph = toy_graph()
    pred = graph.y.clone().requires_grad_()
    recon = torch.randn_like(graph.x, requires_grad=True)
    target_mask = torch.ones_like(graph.target_valid)
    reconstruction_mask = torch.zeros_like(graph.x, dtype=torch.bool)
    reconstruction_mask[:, 65:75] = True

    losses = surface_loss(
        pred,
        recon,
        graph,
        target_mask,
        reconstruction_mask,
        feature_schema(),
    )

    assert losses["auxiliary"].item() == 0.0
    losses["total"].backward()
    assert torch.isfinite(recon.grad).all()
    assert recon.grad.eq(0).all()


def test_surface_loss_does_not_reconstruct_a_missing_descriptor_value():
    graph = toy_graph()
    graph.target_valid[0, 0] = False
    graph.x[0, 65] = 0
    graph.y[0, 0] = float("nan")
    pred = graph.y.nan_to_num().clone().requires_grad_()
    recon = torch.zeros_like(graph.x, requires_grad=True)
    target_mask = torch.ones_like(graph.target_valid)
    reconstruction_mask = torch.zeros_like(graph.x, dtype=torch.bool)
    reconstruction_mask[0, 60] = True

    losses = surface_loss(
        pred,
        recon,
        graph,
        target_mask,
        reconstruction_mask,
        feature_schema(),
    )

    assert losses["auxiliary"].item() == 0.0
    losses["total"].backward()
    assert torch.isfinite(recon.grad).all()
    assert recon.grad.eq(0).all()


def test_surface_loss_rejects_a_batch_without_valid_masked_targets():
    graph = toy_graph()
    graph.target_valid[:] = False
    graph.x[:, 65:70] = 0
    pred = torch.zeros(8, 5)
    recon = torch.zeros(8, 75)

    with pytest.raises(ValueError, match="no valid masked targets"):
        surface_loss(
            pred,
            recon,
            graph,
            torch.ones(8, 5, dtype=torch.bool),
            torch.zeros(8, 75, dtype=torch.bool),
            feature_schema(),
        )
