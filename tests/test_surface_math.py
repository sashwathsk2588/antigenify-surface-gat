import numpy as np
import pytest

from antigenify_surface.descriptors.mesh import (
    map_msms_owners,
    map_vertices,
    mesh_descriptors,
    parse_msms_mesh,
)
from antigenify_surface.descriptors.potential import sample_dx
from antigenify_surface.descriptors.regularize import regularize_mesh


def test_surface_mapping_weights_area_and_marks_missing():
    values, valid = map_vertices(
        np.array([[2.0], [8.0]]),
        np.array([2.0, 1.0]),
        np.array([0, 0]),
        2,
    )

    np.testing.assert_allclose(values[0], [4.0])
    assert valid[0, 0] and not valid[1, 0]


def test_surface_mapping_rejects_an_empty_surface():
    with pytest.raises(ValueError, match="empty"):
        map_vertices(np.empty((0, 1)), np.empty(0), np.empty(0, dtype=int), 2)


def _sphere_mesh(refinements: int, radius: float = 2.5):
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    vertices = [
        (-1, golden, 0), (1, golden, 0), (-1, -golden, 0), (1, -golden, 0),
        (0, -1, golden), (0, 1, golden), (0, -1, -golden), (0, 1, -golden),
        (golden, 0, -1), (golden, 0, 1), (-golden, 0, -1), (-golden, 0, 1),
    ]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    vertices = [radius * np.asarray(vertex) / np.linalg.norm(vertex) for vertex in vertices]
    for _ in range(refinements):
        midpoint_cache = {}
        refined = []

        def midpoint(left, right):
            edge = tuple(sorted((left, right)))
            if edge not in midpoint_cache:
                point = vertices[left] + vertices[right]
                midpoint_cache[edge] = len(vertices)
                vertices.append(radius * point / np.linalg.norm(point))
            return midpoint_cache[edge]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            refined.extend(((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)))
        faces = refined
    return np.asarray(vertices), np.asarray(faces)


def test_refined_sphere_curvature_converges_to_analytic_values():
    radius = 2.5
    errors = []
    for refinement in (1, 2):
        vertices, faces = _sphere_mesh(refinement, radius)
        curvature, areas = mesh_descriptors(vertices, faces)
        mean_error = float(np.mean(np.abs(curvature[:, 0] - 1.0 / radius)))
        gaussian_error = float(np.mean(np.abs(curvature[:, 1] - 1.0 / radius**2)))
        errors.append((mean_error, gaussian_error))
        assert abs(np.dot(curvature[:, 1], areas) - 4.0 * np.pi) < 1e-9

    assert errors[1][0] < errors[0][0]
    assert errors[1][1] < errors[0][1]
    assert errors[1][0] < 0.015
    assert errors[1][1] < 0.02


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda faces: faces[:-1], "closed"),
    ],
)
def test_mesh_descriptors_rejects_invalid_surface_topology(mutate, message):
    vertices, faces = _sphere_mesh(1)
    with pytest.raises(ValueError, match=message):
        mesh_descriptors(vertices, mutate(faces))


def test_regularize_then_describe_recovers_globally_inverted_orientation():
    """regularize_mesh (via trimesh's fix_normals) auto-corrects a purely global

    winding inversion, which mesh_descriptors alone rejects as a fatal
    "outward orientation" error. A pure global flip is a lossless, unambiguous
    defect (no geometry changes, only per-face winding direction), so recovery
    is correctness-preserving: verified below against the untouched mesh run
    through the same regularize-then-describe pipeline compute_descriptors uses.
    """
    vertices, faces = _sphere_mesh(1)
    inverted = np.column_stack((faces[:, 0], faces[:, 2], faces[:, 1]))

    bv, bf, _ = regularize_mesh(vertices, faces)
    baseline_curvature, baseline_areas = mesh_descriptors(bv, bf)
    rv, rf, _ = regularize_mesh(vertices, inverted)
    curvature, areas = mesh_descriptors(rv, rf)

    assert np.all(curvature[:, 0] > 0), "recovered mesh must have outward (positive) mean curvature"
    np.testing.assert_allclose(curvature, baseline_curvature, atol=1e-9)
    np.testing.assert_allclose(areas, baseline_areas, atol=1e-9)


def test_regularize_then_describe_recovers_duplicated_face():
    """A duplicated face (all three vertices shared with another face) is one

    of the two MSMS defect classes this pipeline exists to tolerate.
    mesh_descriptors alone rejects it as non-manifold; regularize_mesh's
    duplicate-face removal recovers the original mesh exactly, verified below
    against the untouched baseline run through the same pipeline.
    """
    vertices, faces = _sphere_mesh(1)
    duplicated = np.vstack((faces, faces[0]))

    bv, bf, _ = regularize_mesh(vertices, faces)
    baseline_curvature, baseline_areas = mesh_descriptors(bv, bf)
    rv, rf, _ = regularize_mesh(vertices, duplicated)
    curvature, areas = mesh_descriptors(rv, rf)

    np.testing.assert_allclose(curvature, baseline_curvature, atol=1e-12)
    np.testing.assert_allclose(areas, baseline_areas, atol=1e-12)


def test_mesh_descriptors_rejects_closed_shells_with_a_shared_vertex():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ]
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3],
            [0, 4, 5], [0, 6, 4], [4, 6, 5], [5, 6, 0],
        ]
    )

    with pytest.raises(ValueError, match="manifold"):
        mesh_descriptors(vertices, faces)


def test_sample_dx_interpolates_affine_field_in_nonsingular_grid_basis(tmp_path):
    origin = np.array([0.25, -1.0, 2.0])
    basis = np.array([[1.0, 0.2, 0.0], [0.0, 1.5, 0.1], [0.3, 0.0, 2.0]])
    grid_points = np.array(
        [origin + np.array([i, j, k]) @ basis for i in range(2) for j in range(2) for k in range(2)]
    )
    grid_values = grid_points[:, 0] + 2.0 * grid_points[:, 1] - 3.0 * grid_points[:, 2]
    path = tmp_path / "affine.dx"
    path.write_text(
        "object 1 class gridpositions counts 2 2 2\n"
        + "origin " + " ".join(map(str, origin)) + "\n"
        + "".join("delta " + " ".join(map(str, row)) + "\n" for row in basis)
        + "object 2 class gridconnections counts 2 2 2\n"
        + "object 3 class array type double rank 0 items 8 data follows\n"
        + " ".join(map(str, grid_values)) + "\n"
        + 'attribute "dep" string "positions"\n'
    )
    fractional = np.array([[0.2, 0.4, 0.7], [0.85, 0.1, 0.35]])
    points = origin + fractional @ basis
    expected = points[:, 0] + 2.0 * points[:, 1] - 3.0 * points[:, 2]

    np.testing.assert_allclose(sample_dx(path, points), expected, atol=1e-6, rtol=0)


def test_sample_dx_rejects_outside_points_and_malformed_value_count(tmp_path):
    path = tmp_path / "bad.dx"
    path.write_text(
        "object 1 class gridpositions counts 2 2 2\n"
        "origin 0 0 0\n"
        "delta 1 0 0\n"
        "delta 0 1 0\n"
        "delta 0 0 1\n"
        "object 3 class array type double rank 0 items 8 data follows\n"
        "0 1 2 3 4 5 6\n"
    )
    with pytest.raises(ValueError, match="value count"):
        sample_dx(path, np.array([[0.5, 0.5, 0.5]]))

    path.write_text(path.read_text().replace("0 1 2 3 4 5 6", "0 1 2 3 4 5 6 7"))
    with pytest.raises(ValueError, match="outside"):
        sample_dx(path, np.array([[1.01, 0.5, 0.5]]))


def test_msms_parser_and_owner_adapter_use_explicit_stable_ids(tmp_path):
    vert = tmp_path / "surface.vert"
    face = tmp_path / "surface.face"
    vert.write_text(
        "# header\n# header\n4 3 1.0 1.4\n"
        "0 0 0 0 0 -1 0 2 1\n"
        "1 0 0 0 -1 0 0 1 1\n"
        "0 1 0 -1 0 0 0 3 1\n"
        "0 0 1 1 1 1 0 2 1\n"
    )
    face.write_text(
        "# header\n# header\n4 3 1.0 1.4\n"
        "1 3 2 0 0\n1 2 4 0 0\n2 3 4 0 0\n3 1 4 0 0\n"
    )
    vertices, faces, closest_spheres = parse_msms_mesh(vert, face)
    np.testing.assert_array_equal(closest_spheres, [2, 1, 3, 2])
    assert vertices.shape == (4, 3) and faces.shape == (4, 3)

    # Sidecar order is intentionally unrelated to sphere ID or output atom order.
    sphere_identities = [
        {"sphere_index_1based": 3, "stable_id": "H-child"},
        {"sphere_index_1based": 1, "stable_id": "heavy-B"},
        {"sphere_index_1based": 2, "stable_id": "heavy-A"},
    ]
    atom_records = [
        {"stable_id": "H-child", "origin": "provider_added_hydrogen", "parent_heavy_atom_id": "heavy-B"},
        {"stable_id": "heavy-A", "origin": "retained_input_atom"},
        {"stable_id": "heavy-B", "origin": "retained_input_atom"},
    ]
    owners = map_msms_owners(
        closest_spheres,
        sphere_identities,
        atom_records,
        heavy_atom_ids=["heavy-B", "heavy-A"],
    )
    np.testing.assert_array_equal(owners, [1, 0, 0, 1])


def test_msms_owner_adapter_requires_hydrogen_parent_mapping():
    with pytest.raises(ValueError, match="parent"):
        map_msms_owners(
            np.array([1]),
            [{"sphere_index_1based": 1, "stable_id": "H-orphan"}],
            [
                {"stable_id": "H-orphan", "origin": "provider_added_hydrogen"},
                {"stable_id": "heavy", "origin": "retained_input_atom"},
            ],
            heavy_atom_ids=["heavy"],
        )


def test_msms_owner_adapter_rejects_duplicate_sphere_stable_ids():
    with pytest.raises(ValueError, match="unique.*stable"):
        map_msms_owners(
            np.array([1, 2]),
            [
                {"sphere_index_1based": 1, "stable_id": "heavy"},
                {"sphere_index_1based": 2, "stable_id": "heavy"},
            ],
            [{"stable_id": "heavy", "origin": "retained_input_atom"}],
            heavy_atom_ids=["heavy"],
        )
