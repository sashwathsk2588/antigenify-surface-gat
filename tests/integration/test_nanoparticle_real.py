from __future__ import annotations

import json
import os
from pathlib import Path

import pytest


def test_the_real_proteinmpnn_and_esmfold_path(tmp_path):
    """Gated: needs the vendored ProteinMPNN snapshot, ESMFold, and a GPU.

    Fails loudly (never skips) once RUN_NANOPARTICLE=1 says the stack was
    requested.
    """
    if os.environ.get("RUN_NANOPARTICLE") != "1":
        pytest.skip("set RUN_NANOPARTICLE=1 to run the real ProteinMPNN/ESMFold path")

    export = os.environ.get("ANTIGENIFY_M3A_EXPORT")
    pdb_root = os.environ.get("ANTIGENIFY_M3A_PDB_ROOT")
    subunit_pdb = os.environ.get("ANTIGENIFY_SUBUNIT_PDB")
    spec_json = os.environ.get("ANTIGENIFY_SUBUNIT_SPEC")
    missing = [
        name for name, value in (
            ("ANTIGENIFY_M3A_EXPORT", export),
            ("ANTIGENIFY_M3A_PDB_ROOT", pdb_root),
            ("ANTIGENIFY_SUBUNIT_PDB", subunit_pdb),
            ("ANTIGENIFY_SUBUNIT_SPEC", spec_json),
        ) if not value
    ]
    if missing:
        pytest.fail(
            "RUN_NANOPARTICLE=1 but these are unset: " + ", ".join(missing),
            pytrace=False,
        )

    from antigenify_surface.nanoparticle.config import NanoparticleConfig, SubunitSpec
    from antigenify_surface.nanoparticle.driver import run_nanoparticle_driver
    from antigenify_surface.nanoparticle.subunit import load_subunit
    from antigenify_surface.scaffold.vendored import PROTEINMPNN_ROOT

    # Interface residues and operators are subunit-specific; they come from the
    # operator, never guessed here.
    fields = json.loads(spec_json)
    try:
        subunit = load_subunit(
            SubunitSpec(
                structure_path=Path(subunit_pdb),
                interface_residues=tuple(fields["interface_residues"]),
                operators=tuple(fields["operators"]),
                fusion_terminus=fields.get("fusion_terminus", "N"),
            )
        )
    except (KeyError, ValueError) as error:
        pytest.fail(
            f"RUN_NANOPARTICLE=1 but the subunit spec is unusable: {error}",
            pytrace=False,
        )

    weights = PROTEINMPNN_ROOT / "vanilla_model_weights" / "v_48_020.pt"
    report = run_nanoparticle_driver(
        export_path=Path(export), pdb_root=Path(pdb_root), out_dir=tmp_path,
        subunit=subunit,
        config=NanoparticleConfig(seq_per_graft=2, max_designs=1),
        paths={
            "proteinmpnn_weights": weights,
            "subunit_structure": Path(subunit_pdb),
        },
        versions={"proteinmpnn_weights": "v_48_020", "subunit_structure": "operator"},
        adapters="real", cache_dir=tmp_path / "torch_hub", gpu_id=0,
        mpnn_timeout=1800.0,
    )

    # Software guarantees only: the funnel ran and the fixed positions held.
    assert report["ledger"]["epitope_failures"] == 0
    assert report["ledger"]["interface_failures"] == 0
    assert report["ledger"]["constructs_designed"] > 0
    # Yield is reported, not asserted at a fixed level.
    print(report["yield"])
    print(report["scrmsd"])
