import torch

from antigenify_surface.masif.layers import GeodesicConv


def sample_patch(seed=0, patches=3, members=32, channels=5):
    generator = torch.Generator().manual_seed(seed)
    features = torch.rand(patches, members, channels, generator=generator)
    rho = torch.rand(patches, members, generator=generator) * 9.0
    theta = torch.rand(patches, members, generator=generator) * 2 * torch.pi
    mask = torch.ones(patches, members, dtype=torch.bool)
    return features, rho, theta, mask


def test_output_shape():
    layer = GeodesicConv(in_channels=5, out_channels=80)
    features, rho, theta, mask = sample_patch()

    assert layer(features, rho, theta, mask).shape == (3, 80)


def test_rotating_theta_does_not_change_output():
    layer = GeodesicConv(in_channels=5, out_channels=80, n_rotations=16)
    layer.eval()
    features, rho, theta, mask = sample_patch()

    with torch.no_grad():
        base = layer(features, rho, theta, mask)
        rotated = layer(features, rho, (theta + 2 * torch.pi / 16) % (2 * torch.pi), mask)

    torch.testing.assert_close(base, rotated, rtol=1e-4, atol=1e-5)


def test_masked_members_do_not_contribute():
    layer = GeodesicConv(in_channels=5, out_channels=80)
    layer.eval()
    features, rho, theta, mask = sample_patch()

    padded_features = torch.cat([features, torch.randn(3, 8, 5)], dim=1)
    padded_rho = torch.cat([rho, torch.rand(3, 8) * 9.0], dim=1)
    padded_theta = torch.cat([theta, torch.rand(3, 8) * 2 * torch.pi], dim=1)
    padded_mask = torch.cat([mask, torch.zeros(3, 8, dtype=torch.bool)], dim=1)

    with torch.no_grad():
        base = layer(features, rho, theta, mask)
        padded = layer(padded_features, padded_rho, padded_theta, padded_mask)

    torch.testing.assert_close(base, padded, rtol=1e-4, atol=1e-5)


def test_empty_patch_is_rejected():
    import pytest

    layer = GeodesicConv(in_channels=5, out_channels=80)
    features, rho, theta, mask = sample_patch()
    mask[1] = False

    with pytest.raises(ValueError, match="empty patch"):
        layer(features, rho, theta, mask)


def test_gradients_flow():
    layer = GeodesicConv(in_channels=5, out_channels=80)
    features, rho, theta, mask = sample_patch()
    features.requires_grad_(True)

    layer(features, rho, theta, mask).sum().backward()

    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
