import numpy as np
import pytest

from antigenify_surface.descriptors.regularize import regularize_mesh


def icosahedron():
    import trimesh

    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def test_clean_mesh_is_preserved():
    vertices, faces = icosahedron()
    out_v, out_f, provenance = regularize_mesh(vertices, faces)

    assert len(out_v) == len(vertices)
    assert len(out_f) == len(faces)
    assert provenance["removed_degenerate_faces"] == 0
    assert provenance["max_vertex_displacement_angstrom"] == pytest.approx(0.0, abs=1e-12)


def test_degenerate_face_is_removed():
    vertices, faces = icosahedron()
    duplicated = np.vstack([faces, [[0, 0, 1]]])

    out_v, out_f, provenance = regularize_mesh(vertices, duplicated)

    assert provenance["removed_degenerate_faces"] >= 1
    assert not np.any(
        (out_f[:, 0] == out_f[:, 1]) | (out_f[:, 1] == out_f[:, 2]) | (out_f[:, 2] == out_f[:, 0])
    )


def test_duplicate_vertices_are_merged():
    vertices, faces = icosahedron()
    padded = np.vstack([vertices, vertices[:1]])

    out_v, out_f, provenance = regularize_mesh(padded, faces)

    assert len(out_v) == len(vertices)
    assert provenance["removed_vertices"] == 1


def test_regularized_sphere_preserves_curvature():
    from antigenify_surface.descriptors.mesh import mesh_descriptors

    vertices, faces = icosahedron()
    out_v, out_f, _ = regularize_mesh(vertices, faces)
    curvature, areas = mesh_descriptors(out_v, out_f)

    total_gaussian = float(np.sum(curvature[:, 1] * areas))
    assert total_gaussian == pytest.approx(4.0 * np.pi, rel=1e-3)
    # An icosphere always has exactly 12 valence-5 vertices (Gauss-Bonnet forces
    # a fixed 4*pi angular defect for any closed genus-0 triangulation, and the
    # icosahedral construction concentrates it at these 12 symmetric points).
    # The cotangent-based discrete mean-curvature estimator in mesh_descriptors
    # carries a ~13-15% relative bias at those extraordinary vertices that does
    # NOT vanish under refinement (verified directly: subdivisions 2/3/4/5 give
    # max relative error 0.135/0.143/0.145/0.146 respectively). That bias is
    # bit-for-bit identical whether or not the mesh passes through
    # regularize_mesh first -- it is a property of mesh_descriptors on this
    # mesh family, not a regression from regularization. The tolerance below
    # sits above that asymptotic bias so this assertion still catches a real
    # regression (e.g. a sign/orientation flip, which pushes the error to ~2.0).
    assert np.abs(np.abs(curvature[:, 0]) - 1.0).max() < 0.15
