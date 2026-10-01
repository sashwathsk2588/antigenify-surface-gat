"""Fail-fast environment probe for the real (GPU) scaffold path.

Reports what the FrameDiff / ProteinMPNN / ESMFold run needs and does not have, so
a missing weights file or dependency surfaces up front with its fix instead of
twenty minutes into an adapter. Nothing here imports the heavy tools: modules are
located with `find_spec` (which does not execute them), the vendored snapshot is
checked by path, and the GPU is looked for through `nvidia-smi`. It runs on a CPU-only
laptop, where it simply reports the GPU path as unavailable. The probe only reports;
it never installs, downloads, or stages anything.

Deliberately not probed: torch, numpy, and pandas (nor scipy and Bio, which are
declared project dependencies too). They are import-time prerequisites of the
`antigenify_surface` package itself (`schema.py`, `geometry.py`, and the M2
`neoantigen` package hard-import them), so their absence already fails fast as
Python's own ImportError before this module can run; a check here could only ever
pass. Do not re-add them to `_REQUIRED_MODULES`.

Operator notes (the Phase 3 runbook is their permanent home):
- On the cluster, torch must be a CUDA-enabled build matching the node's CUDA
  version. A CPU-only wheel installs fine but cannot use the GPU.
- Caveat: `gpu_visible` only asks the driver (`nvidia-smi`). It cannot see a CPU-only
  torch wheel on a GPU node, because `torch.cuda.is_available()` would require
  importing torch, which this probe must not do. Such a machine passes every check
  here and still fails at runtime, so confirm the torch build when setting up the
  environment.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import vendored
from .vendored import require

# None means "not found", as `importlib.util.find_spec` returns it.
ModuleFinder = Callable[[str], object]
GpuProbe = Callable[[], bool]

_SCAFFOLD_EXTRA = (
    "install the 'scaffold' extra in the HPC environment (pip install -e '.[scaffold]')"
)
_SE3_ENV = (
    "create the vendored se3_diffusion environment from vendor/se3_diffusion/se3.yml "
    "(the 'scaffold' pip extra alone does not provide it)"
)

# Top-level modules the real path imports, with the fix for each. torch, numpy and
# pandas are omitted on purpose (see the module docstring), as are scipy and Bio,
# which are declared project dependencies. The vendored snapshot's own `openfold`,
# `data`, `model`, ... packages are checked by path, not here. The tail of the list
# is what `experiments.inference_se3_diffusion` reaches transitively (metrics.py,
# train_se3_diffusion.py, pdb_data_loader.py). Hardcoded for now: the Phase 3
# environment.yml is meant to become the single source of truth this list derives from.
_REQUIRED_MODULES: tuple[tuple[str, str], ...] = (
    ("esm", f"fair-esm provides it; {_SCAFFOLD_EXTRA}"),
    ("omegaconf", _SCAFFOLD_EXTRA),
    ("hydra", f"hydra-core provides it; {_SCAFFOLD_EXTRA}"),
    ("tree", f"dm-tree provides it; {_SE3_ENV}"),
    ("biotite", _SE3_ENV),
    ("GPUtil", _SE3_ENV),
    ("mdtraj", _SE3_ENV),
    ("tmtools", _SE3_ENV),
    ("sklearn", f"scikit-learn provides it; {_SE3_ENV}"),
    ("wandb", _SE3_ENV),
)

_SNAPSHOT_FIX = (
    "stage the unmodified SE(3)-diffusion snapshot under vendor/se3_diffusion "
    "(see vendor/se3_diffusion.provenance.json)"
)
_MPNN_SCRIPT = "protein_mpnn_run.py"
# The checkpoint the designer's ProteinMPNN CLI loads by default (--model_name).
_MPNN_CHECKPOINT = Path("vanilla_model_weights") / "v_48_020.pt"


@dataclass(frozen=True)
class Finding:
    """One missing or invalid item, with how to fix it."""

    check: str
    detail: str
    remediation: str


@dataclass(frozen=True)
class PreflightReport:
    """Names of the checks that passed, and a finding for each that did not."""

    passed_checks: tuple[str, ...]
    findings: tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        """Render the report for an operator, one problem and its fix per entry."""

        if self.ok:
            return f"preflight: ready ({len(self.passed_checks)} checks passed)"
        lines = [
            f"preflight: NOT ready ({len(self.findings)} problems, "
            f"{len(self.passed_checks)} checks passed)"
        ]
        for finding in self.findings:
            lines.append(f"- {finding.check}: {finding.detail}")
            lines.append(f"    fix: {finding.remediation}")
        return "\n".join(lines)


def _module_available(name: str) -> object:
    """Locate a top-level module without importing it; None when it is absent."""

    return importlib.util.find_spec(name)


def gpu_visible() -> bool:
    """True when `nvidia-smi` lists at least one GPU on this node.

    A driver-level check: `nvidia-smi -L` ignores `CUDA_VISIBLE_DEVICES`, so a mask
    that selects a nonexistent device (`CUDA_VISIBLE_DEVICES=3` on a one-GPU node)
    still reads as visible; only the empty and `-1` masks are honoured here. It also
    cannot tell a CUDA torch build from a CPU-only one (see the module docstring).
    """

    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        return False
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    # `-L` prints one "GPU <n>: <name> (UUID: ...)" line per device and, on a node
    # with no allocation, "No devices were found"; that string match is the contract.
    return result.returncode == 0 and "GPU" in result.stdout


def _check_path(
    path: Path, check: str, remediation: str, *, kind: str | None = None
) -> Finding | None:
    """Return a finding when `path` is absent, or is not the `kind` expected.

    Existence reuses `vendored.require`'s message; `kind` ("file" or "dir") also
    catches a mis-staged path of the wrong type, which `require` alone would accept.
    """

    try:
        require(path)
    except RuntimeError as error:
        return Finding(check, str(error), remediation)
    if kind == "file" and not path.is_file():
        return Finding(check, f"expected a file but found a directory: {path}", remediation)
    if kind == "dir" and not path.is_dir():
        return Finding(check, f"expected a directory but found a file: {path}", remediation)
    return None


def _check_module(name: str, remediation: str, finder: ModuleFinder) -> Finding | None:
    try:
        present = finder(name) is not None
    except (ImportError, ValueError):
        present = False
    if present:
        return None
    return Finding(
        f"python-module:{name}", f"python module {name!r} is not importable", remediation
    )


def _check_proteinmpnn(mpnn_root: Path) -> Finding | None:
    """One check: the directory, the script the designer runs, and its checkpoint.

    A missing directory is reported alone (the files inside it cannot exist either);
    otherwise every missing file is named so one re-staging fixes them all.
    """

    check = "proteinmpnn"
    remediation = (
        f"stage the vendored ProteinMPNN (with {_MPNN_SCRIPT} and "
        f"{_MPNN_CHECKPOINT.as_posix()}) under the snapshot, or pass mpnn_dir to the designer"
    )
    missing_dir = _check_path(mpnn_root, check, remediation, kind="dir")
    if missing_dir is not None:
        return missing_dir
    details = [
        finding.detail
        for finding in (
            _check_path(mpnn_root / _MPNN_SCRIPT, check, remediation, kind="file"),
            _check_path(mpnn_root / _MPNN_CHECKPOINT, check, remediation, kind="file"),
        )
        if finding is not None
    ]
    return Finding(check, "; ".join(details), remediation) if details else None


def _check_pool(pool_path: Path) -> Finding | None:
    # Deferred so this module stays importable standalone should the package
    # __init__ ever be slimmed; today the package already imports `.layout`.
    from .layout import load_epitope_pool

    check = "epitope-pool"
    remediation = "re-export the pool with the M2 neoantigen selection step for this patient"
    if not pool_path.exists():
        return Finding(check, f"epitope pool not found: {pool_path}", remediation)
    try:
        _, epitopes, _ = load_epitope_pool(pool_path)
    except Exception as error:  # this probe's contract is to turn anything into a finding
        return Finding(
            check,
            f"epitope pool {pool_path} is not a valid M2 export: "
            f"{type(error).__name__}: {error}",
            remediation,
        )
    # An empty list passes the loader and then dies in `top_epitopes`.
    if not isinstance(epitopes, list) or not epitopes:
        return Finding(
            check,
            f"epitope pool {pool_path} has no usable epitopes (expected a non-empty list)",
            remediation,
        )
    return None


def run_preflight(
    pool_path: Path | None = None,
    *,
    se3_root: Path | None = None,
    weights_path: Path | None = None,
    mpnn_dir: Path | None = None,
    module_finder: ModuleFinder = _module_available,
    gpu_probe: GpuProbe = gpu_visible,
) -> PreflightReport:
    """Probe the environment for the real scaffold path and report every gap.

    Never raises on a missing item and never imports a heavy tool. `pool_path` is
    optional; when given it must be a loadable M2 pool export. `se3_root`,
    `weights_path`, and `mpnn_dir` override the vendored defaults the same way the
    builders' own arguments do; `module_finder` and `gpu_probe` are seams for tests.
    """

    # Defaults derive from vendored's constants, re-rooted under `se3_root` when given.
    root = Path(se3_root) if se3_root is not None else vendored.SE3_ROOT
    weights = Path(weights_path) if weights_path is not None else (
        root / vendored.DEFAULT_WEIGHTS.relative_to(vendored.SE3_ROOT)
    )
    mpnn_root = Path(mpnn_dir) if mpnn_dir is not None else (
        root / vendored.PROTEINMPNN_ROOT.relative_to(vendored.SE3_ROOT)
    )

    found: list[str] = []
    problems: list[Finding] = []

    def record(check: str, finding: Finding | None) -> bool:
        """File the outcome of one check; True when it passed."""

        if finding is None:
            found.append(check)
        else:
            problems.append(finding)
        return finding is None

    # The snapshot's weights, openfold, and ProteinMPNN all live inside its root, so
    # when the root is absent that is one root cause, reported once. An explicit
    # override pointing elsewhere is still checked on its own.
    root_present = record(
        "vendored-snapshot",
        _check_path(
            root,
            "vendored-snapshot",
            f"{_SNAPSHOT_FIX}; its weights, openfold, and ProteinMPNN are checked once "
            "it exists",
            kind="dir",
        ),
    )
    if root_present or weights_path is not None:
        record(
            "framediff-weights",
            _check_path(
                weights,
                "framediff-weights",
                "stage best_weights.pth in the snapshot's weights/ directory, or pass "
                "weights_path to the backbone builder",
                kind="file",
            ),
        )
    if root_present:
        record(
            "vendored-openfold",
            _check_path(root / "openfold", "vendored-openfold", _SNAPSHOT_FIX, kind="dir"),
        )
    if root_present or mpnn_dir is not None:
        record("proteinmpnn", _check_proteinmpnn(mpnn_root))

    for name, remediation in _REQUIRED_MODULES:
        record(f"python-module:{name}", _check_module(name, remediation, module_finder))

    try:
        has_gpu = gpu_probe()
    except Exception:  # a broken driver stack must read as "no GPU", not crash the probe
        has_gpu = False
    record(
        "gpu",
        None
        if has_gpu
        else Finding(
            "gpu",
            "no CUDA GPU is visible to this process",
            "run on a GPU node (request a GPU allocation from the scheduler) and "
            "check CUDA_VISIBLE_DEVICES is not hiding it",
        ),
    )

    if pool_path is not None:
        record("epitope-pool", _check_pool(Path(pool_path)))

    return PreflightReport(passed_checks=tuple(found), findings=tuple(problems))


__all__ = [
    "Finding",
    "PreflightReport",
    "gpu_visible",
    "run_preflight",
]
