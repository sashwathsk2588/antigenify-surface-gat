from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest


def test_real_provider_pilot(request, tmp_path):
    if not request.config.getoption("--run-providers"):
        pytest.skip("external providers run only when --run-providers is requested")

    provider_env = os.environ.get("ANTIGENIFY_PROVIDER_ENV")
    msms = os.environ.get("ANTIGENIFY_MSMS")
    missing = [
        name
        for name, value in (
            ("ANTIGENIFY_PROVIDER_ENV", provider_env),
            ("ANTIGENIFY_MSMS", msms),
        )
        if not value
    ]
    if missing:
        pytest.fail(
            "--run-providers requires provider paths; missing environment variables: "
            + ", ".join(missing),
            pytrace=False,
        )

    from antigenify_surface.preparation.pilot import run_provider_pilot

    root = Path(__file__).resolve().parents[2]
    source_pdb = Path(
        os.environ.get(
            "ANTIGENIFY_PROVIDER_SOURCE_PDB",
            str(root / "vendor/se3_diffusion/ProteinMPNN/inputs/PDB_monomers/pdbs/5L33.pdb"),
        )
    )
    evidence_dir = Path(
        os.environ.get("ANTIGENIFY_PROVIDER_EVIDENCE_DIR", str(tmp_path))
    )
    summary_path = Path(
        os.environ.get(
            "ANTIGENIFY_PROVIDER_SUMMARY",
            str(tmp_path / "published-provider-feasibility.json"),
        )
    )
    report = run_provider_pilot(
        source_pdb=source_pdb,
        evidence_dir=evidence_dir,
        provider_env=Path(provider_env),
        msms=Path(msms),
        settings_path=root / "configs/preparation.json",
        summary_path=summary_path,
    )

    assert report["status"] == "passed"
    assert json.loads(summary_path.read_text())["status"] == "passed"
    assert report["canonicalization"]["canonical_atom_records"] > 0
    assert report["preparation"]["parameterization"] == "CHARMM"
    assert report["preparation"]["rejected_amber_probe"]["nonpositive_radius_count"] > 0

    ses = report["outputs"]["ses"]
    assert ses["vertex_count"] > 0
    assert ses["face_count"] > 0
    assert ses["area_atom_count"] == report["identity_mapping"]["prepared_atom_count"]
    assert ses["unmapped_vertex_count"] == 0
    assert ses["closed_manifold"] is True
    assert ses["mesh_to_analytical_area_relative_difference"] < 0.05
    assert "-no_rest" in next(
        command["argv"]
        for command in report["commands"]
        if "pilot-ses" in command["argv"]
    )

    potential = report["outputs"]["potential"]
    assert potential["item_count"] == math.prod(potential["counts"])
    assert math.isfinite(potential["minimum"])
    assert math.isfinite(potential["maximum"])

    sasa = report["outputs"]["sasa"]
    assert sasa["shape"] == [1, report["identity_mapping"]["prepared_atom_count"]]
    assert sasa["mapped_atom_count"] == report["identity_mapping"]["prepared_atom_count"]
    assert sasa["sum_nm2"] > 0

    mapping = report["identity_mapping"]
    assert mapping["retained_input_atoms"] == report["canonicalization"]["canonical_atom_records"]
    assert mapping["unmapped_original_atoms"] == 0
    assert mapping["unmapped_sasa_atoms"] == 0
    assert mapping["added_hydrogens_with_parent"] == mapping["added_hydrogens"]
    assert mapping["source_residue_count"] == 46
    assert mapping["prepared_residue_count"] == 46
    reconciliation = mapping["provider_residue_reconciliation"]
    assert reconciliation["all_assignments_resolved"] is True
    assert reconciliation["all_providers_cover_all_source_residues"] is True
    assert {
        name: provider["biological_residue_count"]
        for name, provider in reconciliation["providers"].items()
    } == {"mdtraj": 46, "msms": 46, "openbabel": 46, "pdb2pqr": 46}
    assert {
        name: provider["raw_provider_residue_count"]
        for name, provider in reconciliation["providers"].items()
    } == {"mdtraj": 55, "msms": 54, "openbabel": 46, "pdb2pqr": 54}
    assert report["outputs"]["ses"]["face_count"] > 0
    assert report["outputs"]["potential"]["item_count"] > 0
    assert report["outputs"]["sasa"]["atom_count"] > 0
    assert report["identity_mapping"]["prepared_atom_count"] > 0
    assert report["identity_mapping"]["unmapped_ses_vertices"] == 0
    assert report["identity_mapping"]["unmapped_sasa_atoms"] == 0
