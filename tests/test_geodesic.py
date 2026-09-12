import numpy as np
import pytest

from antigenify_surface.masif.geodesic import geodesic_patches, vertex_normals


def grid_mesh(n=11, spacing=1.0):
    """A flat square grid in the z = 0 plane, so geodesic distance is Euclidean.

    Each cell is split along whichever diagonal alternates in a checkerboard
    pattern (rather than always the same diagonal). A single fixed diagonal
    direction makes the mesh-edge graph anisotropic: vertices offset along
    the *other* diagonal (e.g. (-1, +1) from a centre) have no direct edge
    and must detour through two orthogonal edges, so their graph distance
    overshoots the Euclidean distance by far more than a "fine grid"
    approximation should. Alternating the split direction keeps both
    diagonals available across the mesh so geodesic distance tracks
    Euclidean distance closely in every direction, which is what this
    fixture is meant to exercise.
    """
    xs, ys = np.meshgrid(np.arange(n) * spacing, np.arange(n) * spacing, indexing="ij")
    vertices = np.column_stack((xs.ravel(), ys.ravel(), np.zeros(n * n)))
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            if (i + j) % 2 == 0:
                faces.append([a, b, d])
                faces.append([a, d, c])
            else:
                faces.append([a, b, c])
                faces.append([b, d, c])
    return vertices, np.asarray(faces, dtype=np.int64)


def test_rho_matches_euclidean_distance_on_a_plane():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=64)

    centre = 5 * 11 + 5
    members = patches.members[centre]
    valid = patches.mask[centre]
    exact = np.linalg.norm(vertices[members[valid]] - vertices[centre], axis=1)

    # Dijkstra on a triangulated grid overestimates straight-line distance,
    # but never underestimates it and stays close on a fine grid.
    assert np.all(patches.rho[centre][valid] >= exact - 1e-9)
    assert np.max(patches.rho[centre][valid] - exact) < 0.5


def test_rho_never_exceeds_max():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=64)

    assert patches.rho[patches.mask].max() <= 3.0 + 1e-9


def test_theta_spans_the_circle():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=64)

    centre = 5 * 11 + 5
    theta = patches.theta[centre][patches.mask[centre]]

    assert theta.min() >= 0.0
    assert theta.max() < 2.0 * np.pi
    # A symmetric neighbourhood on a plane should cover all four quadrants.
    quadrants = np.unique((theta / (np.pi / 2)).astype(int))
    assert len(quadrants) == 4


def test_centre_is_its_own_first_member_at_zero_distance():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=64)

    centre = 5 * 11 + 5
    assert patches.members[centre][0] == centre
    assert patches.rho[centre][0] == pytest.approx(0.0)


def test_patch_size_is_capped():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=100.0, max_patch_size=8)

    assert patches.members.shape[1] == 8
    assert patches.mask.sum(axis=1).max() <= 8
