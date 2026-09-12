import pytest
import torch

from antigenify_surface.masif.branch import MasifBranch, DEFAULT_MASIF_CONFIG


def sample_inputs(patches=12, members=32, channels=5, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {
        "features": torch.rand(patches, members, channels, generator=generator),
        "rho": torch.rand(patches, members, generator=generator) * 9.0,
        "theta": torch.rand(patches, members, generator=generator) * 2 * torch.pi,
        "mask": torch.ones(patches, members, dtype=torch.bool),
        "vertex_valid": torch.ones(patches, dtype=torch.bool),
    }


def test_matching_max_rho_is_accepted():
    branch = MasifBranch(DEFAULT_MASIF_CONFIG)  # max_rho 9.0
    out = branch(**sample_inputs(), max_rho=9.0)
    assert out["masif_fingerprint"].shape == (160,)


def test_mismatched_max_rho_is_rejected():
    branch = MasifBranch(DEFAULT_MASIF_CONFIG)  # max_rho 9.0
    with pytest.raises(ValueError, match="max_rho"):
        branch(**sample_inputs(), max_rho=2.0)


def test_descriptor_and_fingerprint_shapes():
    branch = MasifBranch(DEFAULT_MASIF_CONFIG)
    out = branch(**sample_inputs())

    assert out["vertex_descriptors"].shape == (12, 80)
    assert out["masif_fingerprint"].shape == (160,)


def test_invalid_vertices_are_excluded_from_pooling():
    branch = MasifBranch(DEFAULT_MASIF_CONFIG)
    branch.eval()
    inputs = sample_inputs()

    with torch.no_grad():
        full = branch(**inputs)
        subset = dict(inputs)
        subset["vertex_valid"] = inputs["vertex_valid"].clone()
        subset["vertex_valid"][-1] = False
        partial = branch(**subset)

    assert not torch.allclose(full["masif_fingerprint"], partial["masif_fingerprint"])


def test_fingerprint_is_mean_then_max():
    branch = MasifBranch(DEFAULT_MASIF_CONFIG)
    branch.eval()
    inputs = sample_inputs()

    with torch.no_grad():
        out = branch(**inputs)

    descriptors = out["vertex_descriptors"]
    torch.testing.assert_close(out["masif_fingerprint"][:80], descriptors.mean(0))
    torch.testing.assert_close(out["masif_fingerprint"][80:], descriptors.max(0).values)


def test_empty_surface_is_rejected():
    branch = MasifBranch(DEFAULT_MASIF_CONFIG)
    inputs = sample_inputs()
    inputs["vertex_valid"] = torch.zeros(12, dtype=torch.bool)

    with pytest.raises(ValueError, match="no valid surface"):
        branch(**inputs)


def test_unknown_config_field_is_rejected():
    with pytest.raises(ValueError, match="unknown"):
        MasifBranch({"nonsense": 1})
