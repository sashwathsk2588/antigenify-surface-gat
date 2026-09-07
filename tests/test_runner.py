import sys

import pytest
import numpy as np

from antigenify_surface.preparation.pilot import (
    _biological_residue_indices,
    _run_producing_outputs,
)
from antigenify_surface.preparation.records import PreparedAtoms
from antigenify_surface.preparation.runner import run_checked


def test_failed_provider_is_not_accepted(tmp_path):
    with pytest.raises(RuntimeError, match="exit=7"):
        run_checked([sys.executable, "-c", "raise SystemExit(7)"], tmp_path)


def test_run_checked_passes_argv_without_shell_interpolation(tmp_path):
    stdout = run_checked(
        [sys.executable, "-c", "import sys; print(sys.argv[1])", "$(false)"],
        tmp_path,
    )
    assert stdout == "$(false)\n"


def test_provider_exit_zero_cannot_reuse_stale_output(tmp_path):
    stale = tmp_path / "provider.out"
    stale.write_text("old result\n")
    commands = []

    with pytest.raises(RuntimeError, match="output missing or empty"):
        _run_producing_outputs(
            [sys.executable, "-c", "raise SystemExit(0)"],
            tmp_path,
            commands,
            [(stale, "fake provider")],
        )

    assert not stale.exists()
    assert commands[-1]["exit_code"] == 0


def test_forcefield_patch_name_does_not_split_biological_residue_index():
    atoms = [
        {"chain": "A", "residue_number": 1, "insertion_code": "", "residue_name": "THR"},
        {"chain": "A", "residue_number": 1, "insertion_code": "", "residue_name": "TER"},
        {"chain": "A", "residue_number": 2, "insertion_code": "A", "residue_name": "ASN"},
    ]

    assert _biological_residue_indices(atoms) == [0, 0, 1]


def test_prepared_atoms_accepts_consistent_finite_arrays():
    atoms = PreparedAtoms(
        ids=["A:1:.:GLY:CA:1"],
        xyz=np.array([[1.0, 2.0, 3.0]]),
        radii=np.array([1.7]),
        charges=np.array([0.1]),
        residue_index=np.array([0]),
        provenance={"provider": "fixture"},
    )
    atoms.validate()


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("ids", [], "ids"),
        ("xyz", np.array([[np.nan, 2.0, 3.0]]), "nonfinite"),
        ("radii", np.array([0.0]), "positive"),
        ("charges", np.array([np.inf]), "nonfinite"),
        ("residue_index", np.array([], dtype=int), "residue_index"),
    ],
)
def test_prepared_atoms_rejects_invalid_data(field, value, match):
    kwargs = {
        "ids": ["A:1:.:GLY:CA:1"],
        "xyz": np.array([[1.0, 2.0, 3.0]]),
        "radii": np.array([1.7]),
        "charges": np.array([0.1]),
        "residue_index": np.array([0]),
        "provenance": {},
    }
    kwargs[field] = value
    with pytest.raises(ValueError, match=match):
        PreparedAtoms(**kwargs).validate()
