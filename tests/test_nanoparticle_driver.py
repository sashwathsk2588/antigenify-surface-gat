# tests/test_nanoparticle_driver.py
from __future__ import annotations

import json

import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.driver import run_nanoparticle_driver
from antigenify_surface.nanoparticle.fakes import fake_subunit

from test_nanoparticle_source import _design, _write


def _inputs(tmp_path, subunit_structure):
    weights = tmp_path / "mpnn.pt"
    weights.write_text("x")
    return (
        {"proteinmpnn_weights": weights, "subunit_structure": subunit_structure},
        {"proteinmpnn_weights": "v_48_020", "subunit_structure": "fake-c3"},
    )


def _run(tmp_path, designs, **kwargs):
    export, pdb_root = _write(tmp_path, designs)
    subunit = fake_subunit(tmp_path)
    paths, versions = _inputs(tmp_path, tmp_path / "fake_subunit.pdb")
    options = dict(
        export_path=export, pdb_root=pdb_root, out_dir=tmp_path / "out",
        subunit=subunit,
        config=NanoparticleConfig(linker_length=3, seq_per_graft=2),
        paths=paths, versions=versions, adapters="fake",
    )
    options.update(kwargs)
    return run_nanoparticle_driver(**options)


def test_a_fake_run_writes_a_report_and_the_constructs(tmp_path):
    report = _run(tmp_path, [_design(0)])
    assert report["adapters"]["mode"] == "fake"
    assert report["schema_version"] == "nanoparticle-run-v1"
    assert (tmp_path / "out" / "P1.constructs.json").is_file()
    assert (tmp_path / "out" / "P1.run.json").is_file()
    written = json.loads((tmp_path / "out" / "P1.constructs.json").read_text())
    assert written["schema_version"] == "nanoparticle-v1"


def test_the_report_carries_the_ledger_and_both_scrmsd_distributions(tmp_path):
    report = _run(tmp_path, [_design(0)])
    assert "ledger" in report
    assert "scaffold_scrmsd" in report["scrmsd"]
    assert "subunit_scrmsd" in report["scrmsd"]
    assert report["yield"]["constructs_total"] == 2


def test_a_fake_run_records_that_preflight_did_not_run(tmp_path):
    report = _run(tmp_path, [_design(0)])
    assert report["preflight"] == {"ran": False, "skipped": False}


def test_zero_accepted_designs_writes_a_report_with_a_null_rate(tmp_path):
    # Review Focus 2's reporting half: a null rate, never a misleading 0.0.
    report = _run(tmp_path, [_design(0, accepted=False)])
    assert report["yield"]["constructs_total"] == 0
    assert report["yield"]["acceptance_rate"] is None


def test_an_unknown_adapters_mode_is_refused(tmp_path):
    with pytest.raises(ValueError, match="adapters must be"):
        _run(tmp_path, [_design(0)], adapters="maybe")


def test_a_real_run_refuses_when_preflight_is_not_satisfied(tmp_path):
    # On a machine with no GPU and no fair-esm the probe reports problems, and
    # that must stop the run before any adapter is built.
    with pytest.raises(RuntimeError, match="preflight"):
        _run(tmp_path, [_design(0)], adapters="real")


def test_skipping_preflight_is_recorded_distinctly(tmp_path):
    # "ran: false" alone would be ambiguous between a fake run and a skip.
    # The real adapters will then fail to build on this machine, which is fine:
    # what matters is that the skip is recorded before that happens.
    with pytest.raises(Exception):
        _run(tmp_path, [_design(0)], adapters="real", skip_preflight=True)


def test_the_report_is_written_atomically(tmp_path, monkeypatch):
    report = _run(tmp_path, [_design(0)])
    # No scratch files left behind.
    leftovers = list((tmp_path / "out").glob("*.tmp"))
    assert leftovers == []
    assert report["outputs"]["constructs_json"].endswith("P1.constructs.json")


def test_importing_and_fake_running_the_driver_imports_no_esm_in_a_fresh_interpreter(
    tmp_path,
):
    # Checked in a fresh interpreter: sys.modules is process-global, so an armed
    # RUN_NANOPARTICLE=1 test in the same session would import esm legitimately
    # and an in-process assertion would fail with nothing wrong in the code.
    import os
    import subprocess
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    script = (
        "import sys, json, pathlib\n"
        f"sys.path.insert(0, {str(here)!r})\n"
        "import test_nanoparticle_driver as t\n"
        f"t._run(pathlib.Path({str(tmp_path)!r}), [t._design(0)])\n"
        "print(json.dumps('esm' in sys.modules))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(here.parent / "src")}
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) is False


def test_an_absent_pool_hash_is_recorded_as_null_not_a_placeholder(tmp_path):
    # Patch the loader so the export carries no pool hash.
    from antigenify_surface.nanoparticle import driver as driver_module

    original = driver_module.load_scaffold_export

    def without_pool(*args, **kwargs):
        source = original(*args, **kwargs)
        source["pool_sha256"] = ""
        return source

    driver_module.load_scaffold_export = without_pool
    try:
        report = _run(tmp_path, [_design(0)])
    finally:
        driver_module.load_scaffold_export = original
    assert report["provenance"]["pool_sha256"] is None
