import numpy as np
import pytest

from antigenify_surface.masif.features import patch_features
from antigenify_surface.masif.geodesic import geodesic_patches, vertex_normals
from test_geodesic import grid_mesh


def test_flat_plane_has_zero_ddc():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=64)

    n = len(vertices)
    features = patch_features(
        patches=patches,
        vertices=vertices,
        normals=normals,
        shape_index=np.zeros(n),
        potential=np.zeros(n),
        hydrophobicity=np.zeros(n),
        hbond=np.zeros(n),
    )

    ddc = features[..., 1]
    assert np.abs(ddc[patches.mask]).max() < 1e-9


def test_feature_channel_order_matches_masif():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=16)

    n = len(vertices)
    features = patch_features(
        patches=patches,
        vertices=vertices,
        normals=normals,
        shape_index=np.full(n, 0.1),
        potential=np.full(n, 0.3),
        hydrophobicity=np.full(n, 0.4),
        hbond=np.full(n, 0.2),
    )

    valid = patches.mask
    assert features[..., 0][valid] == pytest.approx(0.1)
    assert features[..., 2][valid] == pytest.approx(0.2)
    assert features[..., 3][valid] == pytest.approx(0.3)
    assert features[..., 4][valid] == pytest.approx(0.4)


def test_padded_slots_are_zero():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=1.5, max_patch_size=64)

    n = len(vertices)
    features = patch_features(
        patches=patches,
        vertices=vertices,
        normals=normals,
        shape_index=np.full(n, 0.7),
        potential=np.full(n, 0.7),
        hydrophobicity=np.full(n, 0.7),
        hbond=np.full(n, 0.7),
    )

    assert np.abs(features[~patches.mask]).max() == 0.0


def test_ddc_is_clipped_to_the_masif_range():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=64)

    n = len(vertices)
    features = patch_features(
        patches=patches,
        vertices=vertices,
        normals=normals,
        shape_index=np.zeros(n),
        potential=np.zeros(n),
        hydrophobicity=np.zeros(n),
        hbond=np.zeros(n),
    )

    assert np.abs(features[..., 1]).max() <= 0.7
