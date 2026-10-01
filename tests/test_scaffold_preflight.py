import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from antigenify_surface.neoantigen.export import SCHEMA_VERSION as NEO_SCHEMA_VERSION
from antigenify_surface.scaffold import preflight as preflight_module
from antigenify_surface.scaffold.preflight import (
    Finding,
    PreflightReport,
    run_preflight,
)

ALL_MODULES = {name for name, _ in preflight_module._REQUIRED_MODULES}


def stage_snapshot(root, weights=True, mpnn=True, mpnn_script=True, openfold=True):
    """Lay out a fake vendored snapshot under `root` and return it."""

    root.mkdir(parents=True, exist_ok=True)
    if weights:
        (root / "weights").mkdir()
        (root / "weights" / "best_weights.pth").write_bytes(b"w")
    if openfold:
        (root / "openfold").mkdir()
    if mpnn:
        (root / "ProteinMPNN").mkdir()
        if mpnn_script:
            (root / "ProteinMPNN" / "protein_mpnn_run.py").write_text("")
    return root


def write_pool(path, **overrides):
    document = {"schema_version": NEO_SCHEMA_VERSION, "patient_id": "P1", "epitopes": [{}, {}]}
    document.update(overrides)
    path.write_text(json.dumps(document))
    return path


def finder_with(available):
    return lambda name: object() if name in available else None


def always_gpu():
    return True


def never_gpu():
    return False


def checks(report):
    return {finding.check for finding in report.findings}


def test_a_complete_environment_is_ok_with_no_findings(tmp_path):
    root = stage_snapshot(tmp_path / "se3")
    pool = write_pool(tmp_path / "pool.json")
    report = run_preflight(
        pool, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=always_gpu
    )
    assert report.ok
    assert report.findings == ()
    assert {"framediff-weights", "gpu", "epitope-pool"} <= set(report.passed)


def test_an_empty_environment_reports_every_missing_item_without_raising(tmp_path):
    report = run_preflight(
        tmp_path / "absent.json",
        se3_root=tmp_path / "nothing",
        module_finder=finder_with(set()),
        gpu_probe=never_gpu,
    )
    assert not report.ok
    assert report.passed == ()
    # An absent snapshot root is one root cause: its weights, openfold, and
    # ProteinMPNN are not reported separately.
    expected = {"vendored-snapshot", "gpu", "epitope-pool"} | {
        f"python-module:{name}" for name in ALL_MODULES
    }
    assert checks(report) == expected


def test_overrides_are_still_checked_when_the_snapshot_root_is_absent(tmp_path):
    report = run_preflight(
        None,
        se3_root=tmp_path / "nothing",
        weights_path=tmp_path / "w.pth",
        mpnn_dir=tmp_path / "mpnn",
        module_finder=finder_with(ALL_MODULES),
        gpu_probe=always_gpu,
    )
    assert checks(report) == {"vendored-snapshot", "framediff-weights", "proteinmpnn"}


def test_default_locations_follow_the_vendored_constants(tmp_path, monkeypatch):
    # Rename-proofing: a snapshot laid out by vendored's own constants is accepted.
    root = tmp_path / "se3"
    monkeypatch.setattr(preflight_module.vendored, "SE3_ROOT", root)
    monkeypatch.setattr(preflight_module.vendored, "DEFAULT_WEIGHTS", root / "w" / "x.pth")
    monkeypatch.setattr(preflight_module.vendored, "PROTEINMPNN_ROOT", root / "mpnn")
    (root / "w").mkdir(parents=True)
    (root / "w" / "x.pth").write_bytes(b"w")
    (root / "openfold").mkdir()
    (root / "mpnn").mkdir()
    (root / "mpnn" / "protein_mpnn_run.py").write_text("")
    report = run_preflight(None, module_finder=finder_with(ALL_MODULES), gpu_probe=always_gpu)
    assert report.ok


def test_every_finding_carries_detail_and_a_remediation(tmp_path):
    report = run_preflight(
        tmp_path / "absent.json",
        se3_root=tmp_path / "nothing",
        module_finder=finder_with(set()),
        gpu_probe=never_gpu,
    )
    assert report.findings
    for finding in report.findings:
        assert isinstance(finding, Finding)
        assert finding.detail.strip()
        assert finding.remediation.strip()


def test_missing_weights_alone_is_named_with_the_staging_fix(tmp_path):
    root = stage_snapshot(tmp_path / "se3", weights=False)
    report = run_preflight(
        None, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=always_gpu
    )
    assert checks(report) == {"framediff-weights"}
    (finding,) = report.findings
    assert "best_weights.pth" in finding.detail
    assert "weights" in finding.remediation


def test_weights_path_override_is_honoured(tmp_path):
    root = stage_snapshot(tmp_path / "se3", weights=False)
    custom = tmp_path / "custom.pth"
    custom.write_bytes(b"w")
    report = run_preflight(
        None,
        se3_root=root,
        weights_path=custom,
        module_finder=finder_with(ALL_MODULES),
        gpu_probe=always_gpu,
    )
    assert report.ok


def test_proteinmpnn_dir_present_but_script_missing_is_a_finding(tmp_path):
    root = stage_snapshot(tmp_path / "se3", mpnn_script=False)
    report = run_preflight(
        None, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=always_gpu
    )
    assert checks(report) == {"proteinmpnn"}
    assert "protein_mpnn_run.py" in report.findings[0].detail


def test_mpnn_dir_override_is_honoured(tmp_path):
    root = stage_snapshot(tmp_path / "se3", mpnn=False)
    other = tmp_path / "mpnn"
    other.mkdir()
    (other / "protein_mpnn_run.py").write_text("")
    report = run_preflight(
        None,
        se3_root=root,
        mpnn_dir=other,
        module_finder=finder_with(ALL_MODULES),
        gpu_probe=always_gpu,
    )
    assert report.ok


def test_missing_vendored_openfold_is_a_finding(tmp_path):
    root = stage_snapshot(tmp_path / "se3", openfold=False)
    report = run_preflight(
        None, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=always_gpu
    )
    assert checks(report) == {"vendored-openfold"}


def test_missing_python_modules_are_each_named_with_an_install_fix(tmp_path):
    root = stage_snapshot(tmp_path / "se3")
    report = run_preflight(
        None,
        se3_root=root,
        module_finder=finder_with(ALL_MODULES - {"esm", "GPUtil"}),
        gpu_probe=always_gpu,
    )
    assert checks(report) == {"python-module:esm", "python-module:GPUtil"}
    by_check = {finding.check: finding for finding in report.findings}
    assert "fair-esm" in by_check["python-module:esm"].remediation
    assert "se3.yml" in by_check["python-module:GPUtil"].remediation


def test_a_finder_that_raises_counts_as_missing_rather_than_crashing(tmp_path):
    root = stage_snapshot(tmp_path / "se3")

    def broken(name):
        raise ValueError("bad spec")

    report = run_preflight(None, se3_root=root, module_finder=broken, gpu_probe=always_gpu)
    assert {f"python-module:{name}" for name in ALL_MODULES} == checks(report)


def test_no_visible_gpu_is_a_finding_with_a_scheduler_hint(tmp_path):
    root = stage_snapshot(tmp_path / "se3")
    report = run_preflight(
        None, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=never_gpu
    )
    assert checks(report) == {"gpu"}
    assert "GPU" in report.findings[0].remediation


def test_a_gpu_probe_that_raises_counts_as_no_gpu(tmp_path):
    root = stage_snapshot(tmp_path / "se3")

    def broken():
        raise OSError("no driver")

    report = run_preflight(
        None, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=broken
    )
    assert checks(report) == {"gpu"}


def test_pool_path_none_skips_the_pool_check(tmp_path):
    root = stage_snapshot(tmp_path / "se3")
    report = run_preflight(
        None, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=always_gpu
    )
    assert "epitope-pool" not in report.passed
    assert "epitope-pool" not in checks(report)


def test_an_absent_pool_is_reported_as_not_found(tmp_path):
    root = stage_snapshot(tmp_path / "se3")
    report = run_preflight(
        tmp_path / "absent.json",
        se3_root=root,
        module_finder=finder_with(ALL_MODULES),
        gpu_probe=always_gpu,
    )
    assert checks(report) == {"epitope-pool"}
    assert "not found" in report.findings[0].detail


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        json.dumps({"schema_version": "other", "patient_id": "P1", "epitopes": []}),
        json.dumps({"schema_version": NEO_SCHEMA_VERSION, "epitopes": []}),
        json.dumps([1, 2, 3]),
    ],
)
def test_a_present_but_malformed_pool_is_a_finding_not_an_exception(tmp_path, content):
    root = stage_snapshot(tmp_path / "se3")
    pool = tmp_path / "pool.json"
    pool.write_text(content)
    report = run_preflight(
        pool, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=always_gpu
    )
    assert checks(report) == {"epitope-pool"}
    assert "not found" not in report.findings[0].detail
    assert "M2" in report.findings[0].remediation


def test_a_valid_pool_passes(tmp_path):
    root = stage_snapshot(tmp_path / "se3")
    pool = write_pool(tmp_path / "pool.json")
    report = run_preflight(
        pool, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=always_gpu
    )
    assert "epitope-pool" in report.passed


def test_format_names_every_finding_and_its_fix(tmp_path):
    report = run_preflight(
        None,
        se3_root=tmp_path / "nothing",
        module_finder=finder_with(set()),
        gpu_probe=never_gpu,
    )
    text = report.format()
    for finding in report.findings:
        assert finding.check in text
        assert finding.remediation in text


def test_format_of_a_clean_report_says_ready():
    report = PreflightReport(passed=("gpu",), findings=())
    assert "ready" in report.format().lower()


def test_default_probes_run_on_this_machine_without_raising(tmp_path):
    report = run_preflight(None, se3_root=tmp_path / "nothing")
    assert isinstance(report, PreflightReport)


def test_probing_does_not_import_the_heavy_tools(tmp_path):
    before = {name for name in ("torch", "esm", "hydra") if name in sys.modules}
    run_preflight(None, se3_root=tmp_path / "nothing")
    after = {name for name in ("torch", "esm", "hydra") if name in sys.modules}
    assert after == before


def test_gpu_hidden_by_cuda_visible_devices_is_not_visible(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert preflight_module.gpu_visible() is False


def test_no_nvidia_smi_means_no_gpu(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(preflight_module.shutil, "which", lambda name: None)
    assert preflight_module.gpu_visible() is False


def test_real_default_finder_reports_an_absent_module_as_absent():
    assert preflight_module._module_available("definitely_not_a_real_module_xyz") is None


def test_every_probed_module_can_be_reported_missing_by_the_real_defaults():
    # Regression guard for probing a module the package itself hard-imports: such a
    # check can never fire, because import fails before the probe runs. Block every
    # probed module in a fresh interpreter, import the probe, and run it with the
    # real default finder; each module must be reported, and nothing may raise.
    source = Path(__file__).resolve().parents[1] / "src"
    names = sorted(ALL_MODULES)
    script = (
        "import json, sys\n"
        f"for name in {names!r}:\n"
        "    sys.modules[name] = None\n"
        "from antigenify_surface.scaffold.preflight import run_preflight\n"
        "report = run_preflight()\n"
        "print(json.dumps(sorted(f.check for f in report.findings)))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(source)}
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=120
    )
    assert result.returncode == 0, result.stderr
    reported = json.loads(result.stdout.strip().splitlines()[-1])
    for name in names:
        assert f"python-module:{name}" in reported
