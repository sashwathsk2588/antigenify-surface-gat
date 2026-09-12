import pytest
import torch

from antigenify_surface.encoder import SurfaceEncoder
from antigenify_surface.fixtures import toy_graph


def masif_inputs(patches, members=16, channels=5, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {
        "features": torch.rand(patches, members, channels, generator=generator),
        "rho": torch.rand(patches, members, generator=generator) * 9.0,
        "theta": torch.rand(patches, members, generator=generator) * 2 * torch.pi,
        "mask": torch.ones(patches, members, dtype=torch.bool),
        "vertex_valid": torch.ones(patches, dtype=torch.bool),
    }


def test_fused_fingerprint_is_288_dimensional():
    encoder = SurfaceEncoder({}, masif_config={})
    graph = toy_graph()
    out = encoder([graph], masif=[masif_inputs(patches=8)])[0]
    assert out["global_fingerprint"].shape == (288,)
    assert out["grasp_fingerprint"].shape == (128,)
    assert out["masif_fingerprint"].shape == (160,)


def test_fused_fingerprint_is_the_concatenation():
    encoder = SurfaceEncoder({}, masif_config={})
    encoder.eval()
    graph = toy_graph()
    with torch.no_grad():
        out = encoder([graph], masif=[masif_inputs(patches=8)])[0]
    torch.testing.assert_close(
        out["global_fingerprint"],
        torch.cat((out["grasp_fingerprint"], out["masif_fingerprint"])),
    )


def test_grasp_branch_runs_without_masif_inputs():
    encoder = SurfaceEncoder({}, masif_config={})
    graph = toy_graph()
    out = encoder([graph], masif=None)[0]
    assert out["grasp_fingerprint"].shape == (128,)
    assert out["masif_fingerprint"] is None
    assert out["global_fingerprint"].shape == (128,)


def test_mismatched_masif_input_count_is_rejected():
    encoder = SurfaceEncoder({}, masif_config={})
    graph = toy_graph()
    with pytest.raises(ValueError, match="one MaSIF input per graph"):
        encoder([graph, graph], masif=[masif_inputs(patches=8)])


def test_encoder_without_masif_branch_rejects_masif_inputs():
    encoder = SurfaceEncoder({})  # no masif_config → no branch
    graph = toy_graph()
    with pytest.raises(ValueError, match="without a MaSIF branch"):
        encoder([graph], masif=[masif_inputs(patches=8)])
