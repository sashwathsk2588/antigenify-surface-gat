import sys

import pytest
import numpy as np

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
