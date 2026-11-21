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
)
from antigenify_surface.scaffold.preflight import run_preflight as _run_preflight

ALL_MODULES = {name for name, _ in preflight_module._REQUIRED_MODULES}


def stage_snapshot(
    root, weights=True, mpnn=True, mpnn_script=True, mpnn_checkpoint=True, openfold=True
):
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
        if mpnn_checkpoint:
            checkpoint = root / "ProteinMPNN" / "vanilla_model_weights"
            checkpoint.mkdir()
            (checkpoint / "v_48_020.pt").write_bytes(b"w")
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


def run_preflight(*args, **kwargs):
    """The real probe, with torch assumed CUDA-capable unless a test says otherwise.

    The default torch probe asks the torch installed on this machine, which on a
    laptop is CPU-only; tests of every other check must not depend on that.
    """

    kwargs.setdefault("torch_cuda_probe", always_gpu)
    return _run_preflight(*args, **kwargs)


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
    assert {"framediff-weights", "gpu", "epitope-pool"} <= set(report.passed_checks)


def test_an_empty_environment_reports_every_missing_item_without_raising(tmp_path):
    report = run_preflight(
        tmp_path / "absent.json",
        se3_root=tmp_path / "nothing",
        module_finder=finder_with(set()),
        gpu_probe=never_gpu,
        torch_cuda_probe=never_gpu,
    )
    assert not report.ok
    assert report.passed_checks == ()
    # An absent snapshot root is one root cause: its weights, openfold, and
    # ProteinMPNN are not reported separately.
    expected = {"vendored-snapshot", "gpu", "torch-cuda", "epitope-pool"} | {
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
    (root / "mpnn" / "vanilla_model_weights").mkdir()
    (root / "mpnn" / "vanilla_model_weights" / "v_48_020.pt").write_bytes(b"w")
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
    (other / "vanilla_model_weights").mkdir()
    (other / "vanilla_model_weights" / "v_48_020.pt").write_bytes(b"w")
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
    assert "environment.yml" in by_check["python-module:GPUtil"].remediation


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


def test_a_cpu_only_torch_is_a_finding_even_when_the_driver_sees_a_gpu(tmp_path):
    # The `gpu` check asks nvidia-smi; a CPU-only wheel on a GPU node passes it and
    # still cannot use the device. The two findings together say node versus wheel.
    root = stage_snapshot(tmp_path / "se3")
    report = run_preflight(
        None,
        se3_root=root,
        module_finder=finder_with(ALL_MODULES),
        gpu_probe=always_gpu,
        torch_cuda_probe=never_gpu,
    )
    assert checks(report) == {"torch-cuda"}
    assert "gpu" in report.passed_checks
    finding = report.findings[0]
    assert "pytorch-cuda" in finding.remediation
    assert "environment.yml" in finding.remediation
    assert "scaffold-hpc-runbook" in finding.remediation
    # The remediation names pytorch-cuda only to warn that the pin is inert. The
    # 2026-11-10 A40 run measured torch resolving to a cu118 build while pytorch-cuda
    # said 12.1, so the old advice -- match that pin to `nvidia-smi` and re-create --
    # costs pod time and changes nothing. Guard against it coming back.
    assert "nvidia-smi" not in finding.remediation


def test_a_torch_cuda_probe_that_raises_is_reported_as_unconfirmed(tmp_path):
    root = stage_snapshot(tmp_path / "se3")

    def broken():
        raise RuntimeError("CUDA driver initialization failed")

    report = run_preflight(
        None,
        se3_root=root,
        module_finder=finder_with(ALL_MODULES),
        gpu_probe=always_gpu,
        torch_cuda_probe=broken,
    )
    assert checks(report) == {"torch-cuda"}
    finding = report.findings[0]
    assert "could not determine" in finding.detail
    assert "CUDA driver initialization failed" in finding.detail
    assert finding.remediation.strip()


def test_torch_cuda_and_gpu_fail_independently(tmp_path):
    root = stage_snapshot(tmp_path / "se3")
    report = run_preflight(
        None,
        se3_root=root,
        module_finder=finder_with(ALL_MODULES),
        gpu_probe=never_gpu,
        torch_cuda_probe=always_gpu,
    )
    assert checks(report) == {"gpu"}
    assert "torch-cuda" in report.passed_checks


def test_the_default_torch_probe_answers_without_raising():
    assert isinstance(preflight_module.torch_cuda_available(), bool)


def test_pool_path_none_skips_the_pool_check(tmp_path):
    root = stage_snapshot(tmp_path / "se3")
    report = run_preflight(
        None, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=always_gpu
    )
    assert "epitope-pool" not in report.passed_checks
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
    assert "epitope-pool" in report.passed_checks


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
    report = PreflightReport(passed_checks=("gpu",), findings=())
    assert "ready" in report.format().lower()


def test_default_probes_run_on_this_machine_without_raising(tmp_path):
    report = run_preflight(None, se3_root=tmp_path / "nothing")
    assert isinstance(report, PreflightReport)


def test_probing_does_not_import_the_heavy_tools():
    # The package's hardest constraint, checked in a fresh interpreter so the test
    # module's own imports cannot mask a module-level `import esm` in preflight.py.
    source = Path(__file__).resolve().parents[1] / "src"
    script = (
        "import json, sys\n"
        f"heavy = {sorted(ALL_MODULES)!r}\n"
        "import antigenify_surface.scaffold.preflight as preflight\n"
        "after_import = sorted(n for n in heavy if n in sys.modules)\n"
        "preflight.run_preflight()\n"
        "after_run = sorted(n for n in heavy if n in sys.modules)\n"
        "print(json.dumps([after_import, after_run]))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(source)}
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=120
    )
    assert result.returncode == 0, result.stderr
    after_import, after_run = json.loads(result.stdout.strip().splitlines()[-1])
    assert after_import == []
    assert after_run == []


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


class FakeCompleted:
    def __init__(self, returncode, stdout):
        self.returncode = returncode
        self.stdout = stdout


def stub_nvidia_smi(monkeypatch, run):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(preflight_module.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(preflight_module.subprocess, "run", run)


def test_nvidia_smi_listing_a_gpu_is_visible(monkeypatch):
    stub_nvidia_smi(
        monkeypatch,
        lambda *a, **k: FakeCompleted(0, "GPU 0: NVIDIA A100-SXM4-40GB (UUID: GPU-abc)\n"),
    )
    assert preflight_module.gpu_visible() is True


def test_nvidia_smi_is_run_as_list_with_a_timeout(monkeypatch):
    seen = {}

    def run(argv, **kwargs):
        seen["argv"] = argv
        seen["timeout"] = kwargs.get("timeout")
        return FakeCompleted(0, "GPU 0: NVIDIA A100 (UUID: GPU-abc)\n")

    stub_nvidia_smi(monkeypatch, run)
    preflight_module.gpu_visible()
    assert seen["argv"] == ["nvidia-smi", "-L"]
    assert seen["timeout"] == 10


def test_nvidia_smi_reporting_no_devices_is_not_visible(monkeypatch):
    stub_nvidia_smi(
        monkeypatch, lambda *a, **k: FakeCompleted(0, "No devices were found\n")
    )
    assert preflight_module.gpu_visible() is False


def test_nvidia_smi_failing_is_not_visible(monkeypatch):
    stub_nvidia_smi(
        monkeypatch, lambda *a, **k: FakeCompleted(9, "GPU 0: NVIDIA A100 (UUID: GPU-abc)\n")
    )
    assert preflight_module.gpu_visible() is False


def test_nvidia_smi_timing_out_is_not_visible(monkeypatch):
    def hang(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=10)

    stub_nvidia_smi(monkeypatch, hang)
    assert preflight_module.gpu_visible() is False


def test_nvidia_smi_failing_to_launch_is_not_visible(monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("exec format error")

    stub_nvidia_smi(monkeypatch, broken)
    assert preflight_module.gpu_visible() is False


def test_missing_proteinmpnn_checkpoint_is_a_finding(tmp_path):
    root = stage_snapshot(tmp_path / "se3", mpnn_checkpoint=False)
    report = run_preflight(
        None, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=always_gpu
    )
    assert checks(report) == {"proteinmpnn"}
    assert "v_48_020.pt" in report.findings[0].detail
    assert "v_48_020.pt" in report.findings[0].remediation


def test_proteinmpnn_names_every_missing_file_in_one_finding(tmp_path):
    root = stage_snapshot(tmp_path / "se3", mpnn_script=False, mpnn_checkpoint=False)
    report = run_preflight(
        None, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=always_gpu
    )
    (finding,) = report.findings
    mpnn = root / "ProteinMPNN"
    assert str(mpnn / "protein_mpnn_run.py") in finding.detail
    assert str(mpnn / "vanilla_model_weights" / "v_48_020.pt") in finding.detail
    # Grouped detail lists the paths, not one copy of require's boilerplate per path.
    assert finding.detail.count("vendored tool path not found") == 0
    assert len(finding.detail) < 400


def test_a_directory_staged_where_the_weights_file_belongs_is_named_as_such(tmp_path):
    root = stage_snapshot(tmp_path / "se3", weights=False)
    (root / "weights" / "best_weights.pth").mkdir(parents=True)
    report = run_preflight(
        None, se3_root=root, module_finder=finder_with(ALL_MODULES), gpu_probe=always_gpu
    )
    assert checks(report) == {"framediff-weights"}
    assert "expected a file" in report.findings[0].detail


def test_an_empty_epitope_list_is_a_finding(tmp_path):
    pool = write_pool(tmp_path / "pool.json", epitopes=[])
    finding = preflight_module._check_pool(pool)
    assert finding is not None
    assert "non-empty" in finding.detail


@pytest.mark.parametrize("epitopes", ["WCDEFGHIK", {"a": 1}, None, 7])
def test_an_epitopes_value_that_is_not_a_list_is_a_finding(tmp_path, epitopes):
    pool = write_pool(tmp_path / "pool.json", epitopes=epitopes)
    finding = preflight_module._check_pool(pool)
    assert finding is not None
    assert finding.remediation


def test_a_loader_failure_of_any_type_becomes_a_finding(tmp_path, monkeypatch):
    import antigenify_surface.scaffold.layout as layout

    def explode(path):
        raise TypeError("unhashable")

    monkeypatch.setattr(layout, "load_epitope_pool", explode)
    finding = preflight_module._check_pool(write_pool(tmp_path / "pool.json"))
    assert finding is not None
    assert "TypeError" in finding.detail


def test_check_helpers_return_a_finding_or_none_on_their_own(tmp_path):
    present = tmp_path / "f"
    present.write_text("")
    assert preflight_module._check_path(present, "x", "fix", kind="file") is None
    missing = preflight_module._check_path(tmp_path / "gone", "x", "fix", kind="file")
    assert missing is not None and missing.remediation == "fix"
    assert preflight_module._check_module("a", "fix", lambda name: object()) is None
    absent = preflight_module._check_module("a", "fix", lambda name: None)
    assert absent is not None and absent.check == "python-module:a"


def test_the_se3_only_modules_the_backbone_reaches_are_probed():
    # experiments.inference_se3_diffusion reaches these transitively (metrics.py,
    # train_se3_diffusion.py, pdb_data_loader.py); all are in se3.yml.
    assert {"mdtraj", "tmtools", "sklearn", "wandb"} <= ALL_MODULES
    remediation = dict(preflight_module._REQUIRED_MODULES)["sklearn"]
    assert "scikit-learn" in remediation


def test_the_relax_tail_and_esmfold_imports_are_probed():
    # Reached at module scope, so importing is enough to fail even though M3a never
    # calls relaxation: openfold/np/relax/__init__.py glob-imports its directory and
    # analysis/metrics.py imports amber_minimize. simtk stays separate from openmm.
    assert {
        "absl", "openmm", "simtk", "pdbfixer", "ml_collections", "einops", "deepspeed"
    } <= ALL_MODULES
    assert "pydantic" not in ALL_MODULES  # pulled in and declared by deepspeed itself
    for name in ("absl", "openmm", "simtk", "pdbfixer", "ml_collections", "einops", "deepspeed"):
        assert "environment.yml" in dict(preflight_module._REQUIRED_MODULES)[name]


def test_format_pluralizes_a_single_problem():
    one = PreflightReport(passed_checks=(), findings=(Finding("gpu", "d", "r"),))
    two = PreflightReport(
        passed_checks=(), findings=(Finding("gpu", "d", "r"), Finding("x", "d", "r"))
    )
    assert "1 problem," in one.format()
    assert "1 problems" not in one.format()
    assert "2 problems," in two.format()


def test_scipy_and_biopython_are_probed_with_installable_names():
    # Declared project dependencies the package itself never imports, so a missing
    # one would otherwise pass preflight and fail inside the snapshot.
    remediations = dict(preflight_module._REQUIRED_MODULES)
    assert {"scipy", "Bio"} <= ALL_MODULES
    assert "biopython" in remediations["Bio"]
    assert "scipy" in remediations["scipy"]
    assert not {"torch", "numpy", "pandas"} & ALL_MODULES


def test_remediation_text_targets_runpod_not_a_generic_hpc_cluster():
    # The operator runbook was retargeted from a generic HPC cluster to Runpod; user-facing
    # remediation must not send the operator to an "HPC environment" that the runbook says
    # does not exist. (The runbook's filename keeps "hpc" and is deliberately not checked.)
    source = Path(preflight_module.__file__).read_text()
    remediation_text = source.replace("scaffold-hpc-runbook", "")
    assert "HPC" not in remediation_text
    assert "cluster" not in remediation_text.lower()


# Scheduler-era vocabulary that has no meaning on a Runpod pod. Matched against the
# strings an operator is actually shown, not the whole source file: internal comments
# legitimately mention multi-GPU nodes and allocations.
_SCHEDULER_TERMS = (
    "hpc",
    "cluster",
    "scheduler",
    "sbatch",
    "srun",
    "module load",
    "gpu node",
    "gpu allocation",
)


def test_user_facing_findings_use_no_scheduler_vocabulary(tmp_path):
    missing_everything = run_preflight(
        tmp_path / "absent.json",
        se3_root=tmp_path / "nothing",
        module_finder=finder_with(set()),
        gpu_probe=never_gpu,
        torch_cuda_probe=never_gpu,
    )
    # A visible GPU with a CPU-only torch reaches the other torch-cuda remediation branch.
    cpu_only_torch = run_preflight(
        None,
        se3_root=stage_snapshot(tmp_path / "se3"),
        module_finder=finder_with(ALL_MODULES),
        gpu_probe=always_gpu,
        torch_cuda_probe=never_gpu,
    )
    findings = missing_everything.findings + cpu_only_torch.findings
    assert {"gpu", "torch-cuda"} <= {finding.check for finding in findings}
    for finding in findings:
        # The runbook's filename keeps "hpc"; that path is a link, not scheduler wording.
        shown = f"{finding.detail} {finding.remediation}".replace("scaffold-hpc-runbook", "")
        for term in _SCHEDULER_TERMS:
            assert term not in shown.lower(), (finding.check, term)


def test_subunit_path_adds_a_finding_only_when_given_and_absent(tmp_path):
    kwargs = dict(
        se3_root=stage_snapshot(tmp_path / "se3"),
        module_finder=finder_with(ALL_MODULES),
        gpu_probe=always_gpu,
        torch_cuda_probe=always_gpu,
    )
    omitted = run_preflight(None, **kwargs)
    absent = run_preflight(None, subunit_path=tmp_path / "absent.pdb", **kwargs)
    present_file = tmp_path / "subunit.pdb"
    present_file.write_text("")
    present = run_preflight(None, subunit_path=present_file, **kwargs)

    assert "subunit-structure" not in checks(omitted)
    assert checks(absent) == {"subunit-structure"}
    assert "SubunitSpec.structure_path" in absent.findings[0].remediation
    assert present.ok and "subunit-structure" in present.passed_checks
