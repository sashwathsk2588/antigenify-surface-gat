from __future__ import annotations

import json
import os
import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from antigenify_surface.preparation.chemistry import prepare_structure
from antigenify_surface.preparation.legacy_features import legacy_features
from antigenify_surface.preparation.legacy_features import LEGACY_FEATURE_NAMES


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _run_upstream(reference: Path, provider_env: Path, mol2: Path, scratch: Path) -> tuple[np.ndarray, Path]:
    upstream = scratch / "upstream"
    (upstream / "MDA_fix").mkdir(parents=True)
    (upstream / "input").mkdir()
    (upstream / "output" / "raw").mkdir(parents=True)
    (upstream / "output" / "mol2").mkdir()
    for name in ("featurize_protein.py", "fast_distance_computation.pyx"):
        shutil.copy2(reference / name, upstream / name)
    for name in ("MOL2Parser.py", "base.py"):
        shutil.copy2(reference / "MDA_fix" / name, upstream / "MDA_fix" / name)
    shutil.copy2(mol2, upstream / "input" / "protein.mol2")

    compile_result = subprocess.run(
        [str(provider_env / "bin" / "cythonize"), "-i", "fast_distance_computation.pyx"],
        cwd=upstream,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if compile_result.returncode != 0:
        pytest.fail(f"exact upstream distance extension failed to compile: {compile_result.stderr[-3000:]}")
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(upstream)!r}); "
        "from featurize_protein import process_system; "
        f"result=process_system({str(upstream / 'input')!r}, "
        f"save_directory={str(upstream / 'output')!r}, parse_ligands=False); "
        "assert result is None, result"
    )
    run_result = subprocess.run(
        [str(provider_env / "bin" / "python"), "-c", code],
        cwd=upstream,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if run_result.returncode != 0:
        pytest.fail(f"exact upstream extractor failed: {(run_result.stderr or run_result.stdout)[-4000:]}")
    extension = next(upstream.glob("fast_distance_computation*.so"))
    archive = upstream / "output" / "raw" / "input.npz"
    with np.load(archive, allow_pickle=True) as saved:
        return saved["feature_matrix"].copy(), extension


def test_real_1crn_preparation_and_legacy_features(request, tmp_path):
    if not request.config.getoption("--run-providers"):
        pytest.skip("real chemistry providers require --run-providers")
    provider_env = os.environ.get("ANTIGENIFY_PROVIDER_ENV")
    source = os.environ.get("ANTIGENIFY_PROVIDER_SOURCE_PDB")
    if not provider_env or not source:
        pytest.fail(
            "--run-providers requires ANTIGENIFY_PROVIDER_ENV and "
            "ANTIGENIFY_PROVIDER_SOURCE_PDB"
        )
    settings = json.loads(Path("configs/preparation.json").read_text())
    settings["provider_environment"] = provider_env
    settings["timeout_seconds"] = 60

    atoms = prepare_structure(Path(source), tmp_path, settings)
    features, schema = legacy_features(tmp_path / "protein.mol2", atoms)
    records = atoms.provenance["atom_records"]

    assert len(atoms.ids) == 642
    assert atoms.provenance["added_hydrogens"] == 315
    assert atoms.provenance["retained_input_hydrogens"] == 0
    assert atoms.provenance["added_heavy_atoms"] == 0
    assert atoms.provenance["dropped_protein_atoms"] == 0
    assert len(set(atoms.residue_index.tolist())) == 46
    assert features.shape == (327, 59)
    assert np.isfinite(features).all()
    assert len(schema["atom_ids"]) == 327
    assert schema["channels"][41]["unit"] == "angstrom^2"
    assert np.allclose(
        features[:, 41],
        schema["legacy_hydrogen_aggregated_sasa_angstrom2"],
        rtol=0,
        atol=0,
    )
    assert np.all(schema["strict_heavy_atom_sasa_angstrom2"] <= features[:, 41] + 1e-12)
    assert "ISU3" in (tmp_path / "protein-forcefield.mol2").read_text()
    assert "ISU3" not in (tmp_path / "protein.mol2").read_text()

    reference = Path(os.environ.get("ANTIGENIFY_GRASP_REFERENCE", "/Users/sashwathselvakumar/GrASP"))
    if not reference.is_dir():
        pytest.skip("full pinned GrASP checkout is unavailable for exact parity")
    upstream, compiled_extension = _run_upstream(
        reference, Path(provider_env), tmp_path / "protein.mol2", tmp_path
    )
    assert upstream.shape == features.shape
    upstream[:, 41] *= 100.0

    columns = []
    for index, name in enumerate(LEGACY_FEATURE_NAMES):
        absolute = np.abs(upstream[:, index] - features[:, index])
        meaningful = np.abs(upstream[:, index]) > 1e-5
        max_relative = float(
            np.max(absolute[meaningful] / np.abs(upstream[meaningful, index]))
        ) if meaningful.any() else 0.0
        passing = bool(np.allclose(upstream[:, index], features[:, index], rtol=1e-4, atol=1e-5))
        columns.append(
            {
                "index": index,
                "name": name,
                "max_absolute_difference": float(absolute.max(initial=0.0)),
                "max_relative_difference_where_reference_gt_atol": max_relative,
                "passing": passing,
            }
        )
    assert all(column["passing"] for column in columns), [
        column for column in columns if not column["passing"]
    ]

    report_path = os.environ.get("ANTIGENIFY_PARITY_REPORT")
    regression_path = os.environ.get("ANTIGENIFY_PARITY_REGRESSION")
    if regression_path:
        np.savez_compressed(
            regression_path,
            features=features,
            strict_heavy_atom_sasa_angstrom2=schema["strict_heavy_atom_sasa_angstrom2"],
            legacy_hydrogen_aggregated_sasa_angstrom2=schema["legacy_hydrogen_aggregated_sasa_angstrom2"],
            atom_ids=np.asarray(schema["atom_ids"]),
        )
    if report_path:
        report = {
            "status": "pass",
            "structure": "1CRN",
            "rows": int(features.shape[0]),
            "legacy_feature_columns": int(features.shape[1]),
            "rtol": 1e-4,
            "atol": 1e-5,
            "sasa_conversion": {"upstream_unit": "nm^2", "compared_unit": "angstrom^2", "factor": 100.0},
            "global_max_absolute_difference": float(np.max(np.abs(upstream - features))),
            "upstream": {
                "commit": "0a0125147aa8b5e8501155b7be57dcd2e887ae6e",
                "featurize_protein_sha256": _sha256(reference / "featurize_protein.py"),
                "fast_distance_computation_pyx_sha256": _sha256(reference / "fast_distance_computation.pyx"),
                "compiled_arm64_extension_sha256": _sha256(compiled_extension),
                "cython_version": "3.3.0",
            },
            "canonical_mol2_sha256": _sha256(tmp_path / "protein.mol2"),
            "numeric_regression": (
                {
                    "path": str(Path(regression_path)),
                    "sha256": _sha256(Path(regression_path)),
                    "arrays": [
                        "features",
                        "strict_heavy_atom_sasa_angstrom2",
                        "legacy_hydrogen_aggregated_sasa_angstrom2",
                        "atom_ids",
                    ],
                }
                if regression_path
                else None
            ),
            "definitions": {
                "legacy_sasa": "heavy-atom SASA plus directly bonded hydrogen SASA",
                "strict_heavy_atom_sasa": "heavy atom's own MDTraj atomic SASA without hydrogen aggregation",
            },
            "duplicate_channels": schema["duplicate_channels"],
            "columns": columns,
        }
        Path(report_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
