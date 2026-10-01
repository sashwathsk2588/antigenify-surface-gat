"""Fail-fast environment probe for the real (GPU) scaffold path.

Reports what the FrameDiff / ProteinMPNN / ESMFold run needs and does not have, so
a missing weights file or dependency surfaces up front with its fix instead of
twenty minutes into an adapter. Nothing here imports the heavy tools: modules are
located with `find_spec` (which does not execute them), the vendored snapshot is
checked by path, and the GPU is looked for through `nvidia-smi`. It runs on a CPU-only
laptop, where it simply reports the GPU path as unavailable. The probe only reports;
it never installs, downloads, or stages anything.

Deliberately not probed: torch, numpy, and pandas. They are import-time prerequisites
of the `antigenify_surface` package itself (`schema.py`, `geometry.py`, and the M2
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

ModuleFinder = Callable[[str], object | None]
GpuProbe = Callable[[], bool]

_SCAFFOLD_EXTRA = "install the 'scaffold' extra in the HPC environment (pip install -e '.[scaffold]')"
_SE3_ENV = (
    "create the vendored se3_diffusion environment from vendor/se3_diffusion/se3.yml "
    "(the 'scaffold' pip extra alone does not provide it)"
)

# Top-level modules the real path imports, with the fix for each. torch, numpy and
# pandas are omitted on purpose (see the module docstring). The vendored
# snapshot's own `openfold`, `data`, `model`, ... packages are checked by path, not here.
_REQUIRED_MODULES: tuple[tuple[str, str], ...] = (
    ("esm", f"fair-esm provides it; {_SCAFFOLD_EXTRA}"),
    ("omegaconf", _SCAFFOLD_EXTRA),
    ("hydra", f"hydra-core provides it; {_SCAFFOLD_EXTRA}"),
    ("tree", f"dm-tree provides it; {_SE3_ENV}"),
    ("biotite", _SE3_ENV),
    ("GPUtil", _SE3_ENV),
)

_SNAPSHOT_FIX = (
    "stage the unmodified SE(3)-diffusion snapshot under vendor/se3_diffusion "
    "(see vendor/se3_diffusion.provenance.json)"
)


@dataclass(frozen=True)
class Finding:
    """One missing or invalid item, with how to fix it."""

    check: str
    detail: str
    remediation: str


@dataclass(frozen=True)
class PreflightReport:
    """Names of the checks that passed, and a finding for each that did not."""

    passed: tuple[str, ...]
    findings: tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        """Render the report for an operator, one problem and its fix per entry."""

        if self.ok:
            return f"preflight: ready ({len(self.passed)} checks passed)"
        lines = [
            f"preflight: NOT ready ({len(self.findings)} problems, "
            f"{len(self.passed)} checks passed)"
        ]
        for finding in self.findings:
            lines.append(f"- {finding.check}: {finding.detail}")
            lines.append(f"    fix: {finding.remediation}")
        return "\n".join(lines)


def _module_available(name: str) -> object | None:
    """Locate a top-level module without importing it."""

    return importlib.util.find_spec(name)


def gpu_visible() -> bool:
    """True when `nvidia-smi` lists at least one GPU this process may use.

    This is a driver-level check; it cannot tell a CUDA torch build from a CPU-only
    one (see the module docstring).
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
    return result.returncode == 0 and "GPU" in result.stdout


def _check_path(
    path: Path, check: str, remediation: str, found: list[str], problems: list[Finding]
) -> bool:
    """Record whether `path` exists, reusing `vendored.require`'s error message."""

    try:
        require(path)
    except RuntimeError as error:
        problems.append(Finding(check, str(error), remediation))
        return False
    found.append(check)
    return True


def _check_modules(finder: ModuleFinder, found: list[str], problems: list[Finding]) -> None:
    for name, remediation in _REQUIRED_MODULES:
        check = f"python-module:{name}"
        try:
            present = finder(name) is not None
        except (ImportError, ValueError):
            present = False
        if present:
            found.append(check)
        else:
            problems.append(
                Finding(check, f"python module {name!r} is not importable", remediation)
            )


def _check_pool(pool_path: Path, found: list[str], problems: list[Finding]) -> None:
    from .layout import load_epitope_pool  # deferred: pulls in the M2 package

    check = "epitope-pool"
    remediation = "re-export the pool with the M2 neoantigen selection step for this patient"
    if not pool_path.exists():
        problems.append(Finding(check, f"epitope pool not found: {pool_path}", remediation))
        return
    try:
        load_epitope_pool(pool_path)
    except (OSError, ValueError, AttributeError) as error:
        # JSONDecodeError and UnicodeDecodeError are ValueErrors; a non-object JSON
        # document surfaces as an AttributeError from the loader's `.get`.
        problems.append(
            Finding(check, f"epitope pool {pool_path} is not a valid M2 export: {error}", remediation)
        )
        return
    found.append(check)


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

    # The snapshot's weights, openfold, and ProteinMPNN all live inside its root, so
    # when the root is absent that is one root cause, reported once. An explicit
    # override pointing elsewhere is still checked on its own.
    root_present = _check_path(
        root,
        "vendored-snapshot",
        f"{_SNAPSHOT_FIX}; its weights, openfold, and ProteinMPNN are checked once it exists",
        found,
        problems,
    )
    if root_present or weights_path is not None:
        _check_path(
            weights,
            "framediff-weights",
            "stage best_weights.pth in the snapshot's weights/ directory, or pass "
            "weights_path to the backbone builder",
            found,
            problems,
        )
    if root_present:
        _check_path(root / "openfold", "vendored-openfold", _SNAPSHOT_FIX, found, problems)
    if root_present or mpnn_dir is not None:
        # One check: the directory must exist, and the script the designer shells out
        # to must be inside it. Naming the deepest missing path keeps the detail precise.
        mpnn_target = mpnn_root / "protein_mpnn_run.py" if mpnn_root.exists() else mpnn_root
        _check_path(
            mpnn_target,
            "proteinmpnn",
            "stage the vendored ProteinMPNN (with protein_mpnn_run.py) under the snapshot, "
            "or pass mpnn_dir to the designer",
            found,
            problems,
        )

    _check_modules(module_finder, found, problems)

    try:
        has_gpu = gpu_probe()
    except Exception:  # a broken driver stack must read as "no GPU", not crash the probe
        has_gpu = False
    if has_gpu:
        found.append("gpu")
    else:
        problems.append(
            Finding(
                "gpu",
                "no CUDA GPU is visible to this process",
                "run on a GPU node (request a GPU allocation from the scheduler) and "
                "check CUDA_VISIBLE_DEVICES is not hiding it",
            )
        )

    if pool_path is not None:
        _check_pool(Path(pool_path), found, problems)

    return PreflightReport(passed=tuple(found), findings=tuple(problems))


__all__ = [
    "Finding",
    "PreflightReport",
    "gpu_visible",
    "run_preflight",
]
