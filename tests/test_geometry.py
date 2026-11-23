import numpy as np
import pytest

from antigenify_surface.geometry import aligned_rmsd, ca_coordinates

PDB_TWO_RESIDUES = (
    "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
    "ATOM      2  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C\n"
    "ATOM      3  C   ALA A   1       2.000   0.000   0.000  1.00  0.00           C\n"
    "ATOM      4  CA  GLY A   2       4.000   5.000   6.000  1.00  0.00           C\n"
    "END\n"
)


def test_ca_coordinates_reads_only_ca_atoms_in_order():
    coords = ca_coordinates(PDB_TWO_RESIDUES)
    assert coords.shape == (2, 3)
    assert np.allclose(coords[0], [1.0, 2.0, 3.0])
    assert np.allclose(coords[1], [4.0, 5.0, 6.0])


def test_ca_coordinates_rejects_a_pdb_with_no_ca_atoms():
    with pytest.raises(ValueError, match="no CA atoms"):
        ca_coordinates("ATOM      1  N   ALA A   1       0.000   0.000   0.000\n")


def test_ca_coordinates_parses_negative_coordinates():
    # Column-sliced parsing must not clip a minus sign; whitespace splitting
    # would hide an off-by-one here that negative values expose.
    line = "ATOM      1  CA  ALA A   1     -12.345  -0.500  -7.000  1.00  0.00           C\n"
    assert np.allclose(ca_coordinates(line)[0], [-12.345, -0.5, -7.0])


def test_ca_coordinates_accepts_single_model_text():
    single = (
        "MODEL     1\n"
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C\n"
        "ENDMDL\n"
    )
    assert ca_coordinates(single).shape == (1, 3)


def test_ca_coordinates_rejects_multi_model_trajectory_text():
    # FrameDiff's save_traj writes a multi-model trajectory beside the single
    # state; concatenating its frames would silently yield the wrong length.
    trajectory = (
        "MODEL     1\n"
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C\n"
        "ENDMDL\n"
        "MODEL     2\n"
        "ATOM      1  CA  ALA A   1       9.000   9.000   9.000  1.00  0.00           C\n"
        "ENDMDL\n"
    )
    with pytest.raises(ValueError, match="multiple MODEL records"):
        ca_coordinates(trajectory)


def test_ca_coordinates_rejects_a_truncated_atom_record():
    with pytest.raises(ValueError, match="too short"):
        ca_coordinates("ATOM      2  CA  ALA A   1\n")


def test_identical_structures_have_zero_rmsd():
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    assert aligned_rmsd(coords, coords) == pytest.approx(0.0, abs=1e-9)


def test_rigid_rotation_and_translation_are_removed():
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    # 90 degrees about z, then translate.
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moved = coords @ rotation.T + np.array([10.0, -5.0, 2.0])
    assert aligned_rmsd(moved, coords) == pytest.approx(0.0, abs=1e-9)


def test_reflection_is_not_used_to_fake_a_fit():
    # A mirrored structure is genuinely different; a proper-rotation-only fit must say so.
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mirrored = coords * np.array([1.0, 1.0, -1.0])
    assert aligned_rmsd(mirrored, coords) > 0.1


def test_known_displacement_gives_the_expected_rmsd():
    target = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [3.0, 3.0, 0.0]])
    # A saddle: dz flips sign along both diagonals, so it is orthogonal to every
    # translation and every first-order rotation and no rigid motion can absorb
    # any of it. RMSD is therefore exactly the 1.0 displacement magnitude.
    # NOT (+1, -1, +1, -1): on these four points that pattern is exactly linear
    # in x, i.e. a rotation about y, which Kabsch correctly removes down to 0.3028.
    mobile = target + np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
                                [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    assert aligned_rmsd(mobile, target) == pytest.approx(1.0, abs=1e-9)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        aligned_rmsd(np.zeros((4, 3)), np.zeros((5, 3)))


def test_scaffold_package_still_reexports_geometry():
    from antigenify_surface.scaffold import ca_coordinates, aligned_rmsd  # noqa: F401


def test_neutral_module_is_the_source():
    import antigenify_surface.geometry as g

    assert set(g.__all__) == {"aligned_rmsd", "ca_coordinates"}
    assert "_is_atom" not in g.__all__  # stays private, not promoted by the move
