"""Fail-fast environment probe for the real (GPU) scaffold path.

Reports what the FrameDiff / ProteinMPNN / ESMFold run needs and does not have, so
a missing weights file or dependency surfaces up front with its fix instead of
twenty minutes into an adapter. Nothing here imports the heavy tools: modules are
located with `find_spec` (which does not execute them), the vendored snapshot is
checked by path, and the GPU is looked for through `nvidia-smi` and through torch
(see the last paragraph). It runs on a CPU-only laptop, where it simply reports the
GPU path as unavailable. The probe only reports; it never installs, downloads, or
stages anything.

Deliberately not probed: torch, numpy, and pandas. They are import-time
prerequisites of the `antigenify_surface` package itself (`schema.py`, `geometry.py`,
and the M2 `neoantigen` package hard-import them), so their absence already fails
fast as Python's own ImportError before this module can run; a check here could only
ever pass. Do not re-add them to `_REQUIRED_MODULES`.

Probed despite being declared project dependencies: scipy and Bio (biopython). Unlike
the three above, the scaffold path never imports them, so a missing one would pass
every other check and then fail inside the vendored snapshot on the first backbone
call. A reinstall of the project's own dependencies provides them.

Two GPU checks, answering different questions. `gpu` asks the driver (`nvidia-smi -L`):
does this node have an allocated device? `torch-cuda` asks torch
(`torch.cuda.is_available()`): can the torch installed here use one? A CPU-only torch
wheel installs cleanly, passes every module check, and then silently runs on the CPU;
only `torch-cuda` catches it. Read together: `gpu` failing is a node problem (request a
GPU allocation); `gpu` passing with `torch-cuda` failing is a wheel, driver-match, or
`CUDA_VISIBLE_DEVICES` problem. Referencing torch here costs no import: the
`antigenify_surface` package already imports it at module scope (`schema.py`), so it is
in `sys.modules` before this module can run. `torch-cuda` therefore does not break the
no-heavy-imports rule above; torch is the only heavy module it touches, and it touches
it only inside `torch_cuda_available`. What a pass proves is narrow: torch reports a
usable CUDA device in this process. It does not prove that kernels run on that device
(a build whose architectures omit the GPU still reports available), that it has enough
memory, or that deepspeed or the other tools work against it.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import vendored
from .vendored import require

# None means "not found", as `importlib.util.find_spec` returns it.
ModuleFinder = Callable[[str], object]
GpuProbe = Callable[[], bool]
TorchCudaProbe = Callable[[], bool]

_SCAFFOLD_EXTRA = (
    "install the 'scaffold' extra in the Runpod pod's environment (pip install -e '.[scaffold]')"
)
_SE3_ENV = (
    "create the environment from environment.yml (conda env create -f environment.yml; "
    "see docs/scaffold-hpc-runbook.md); the 'scaffold' pip extra alone does not provide it"
)

# scipy and Bio are declared in pyproject.toml, so reinstalling the project provides them.
_PROJECT_DEPS = "a declared project dependency; reinstall the project (pip install -e .)"

# Top-level modules the real path imports, with the fix for each. torch, numpy and
# pandas are omitted on purpose: the package itself hard-imports them, so a check
# could never fire (see the module docstring). scipy and Bio are the opposite case,
# declared dependencies the package never imports, so they are probed. The vendored
# snapshot's own `openfold`, `data`, `model`, ... packages are checked by path, not
# here. The mdtraj/tmtools/sklearn/wandb tail is what
# `experiments.inference_se3_diffusion` reaches transitively (metrics.py,
# train_se3_diffusion.py, pdb_data_loader.py).
#
# The absl/openmm/simtk/pdbfixer tail is the relax code, and it is NOT dead weight:
# it looks unused because M3a never calls relaxation, but importing it is enough to
# fail. `analysis/metrics.py` does `from openfold.np.relax import amber_minimize`, and
# `openfold/np/relax/__init__.py` glob-imports every module in its directory
# (amber_minimize.py: absl, openmm; cleanup.py: pdbfixer, and the legacy `simtk.openmm`
# namespace; utils.py: openmm). Do not delete these as unused. `simtk` stays its own
# entry, not folded into `openmm`: it is a separate import, and the one that breaks
# when OpenMM is upgraded past its compatibility shim (hence environment.yml's
# openmm=8.0.0 pin). ml_collections is reached from both paths (openfold/config.py,
# openfold/utils/loss.py); einops from ESMFold (esm/esmfold/v1/misc.py); deepspeed from
# ESMFold through openfold/model/primitives.py and utils/checkpointing.py, both
# unconditionally.
#
# pydantic is deliberately NOT here. Neither the snapshot nor `esm` imports it
# directly; deepspeed declares and pulls it in, so pip guarantees it whenever
# deepspeed is present. environment.yml pins >=1.10.27,<2, but that ceiling is NOT
# known to be load-bearing: deepspeed 0.14.4 declares a bare `pydantic` and ships
# deepspeed/pydantic_v1.py, which falls back to `pydantic.v1`, so it works under
# pydantic 2 as well. The pin records what the 2026-11-10 sweep ran against, not a
# measured incompatibility; see the pydantic entry in environment.yml before relying
# on it either way.
#
# Rule for additions: never probe a module the `antigenify_surface` package itself
# hard-imports, since its absence fails before this probe can run (checked for every
# entry below). Hardcoded for now: environment.yml is meant to become the single
# source of truth this list derives from, with its `# import:` tags as the join key.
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
    ("absl", f"absl-py provides it; {_SE3_ENV}"),
    ("openmm", _SE3_ENV),
    ("simtk", f"the legacy OpenMM namespace; keep openmm=8.0.0 from environment.yml; {_SE3_ENV}"),
    ("pdbfixer", _SE3_ENV),
    ("ml_collections", f"ml-collections provides it; {_SE3_ENV}"),
    ("einops", _SE3_ENV),
    ("deepspeed", _SE3_ENV),
    ("scipy", f"scipy is {_PROJECT_DEPS}"),
    ("Bio", f"biopython provides it and is {_PROJECT_DEPS}"),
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
            f"preflight: NOT ready ({len(self.findings)} "
            f"{'problem' if len(self.findings) == 1 else 'problems'}, "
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


def torch_cuda_available() -> bool:
    """True when torch in this process reports a usable CUDA device.

    Unlike `gpu_visible`, this honours `CUDA_VISIBLE_DEVICES` and distinguishes a CUDA
    torch build from a CPU-only one. The import is free: the package already imported
    torch (see the module docstring). May raise (a broken CUDA runtime can); the
    caller turns that into a finding.
    """

    import torch

    return bool(torch.cuda.is_available())


def _check_path(
    path: Path, check: str, remediation: str, *, kind: Literal["file", "dir"]
) -> Finding | None:
    """Return a finding when `path` is absent, or is not the `kind` expected.

    Existence reuses `vendored.require`'s message; `kind` also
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
    problems = [
        (path, finding)
        for path in (mpnn_root / _MPNN_SCRIPT, mpnn_root / _MPNN_CHECKPOINT)
        if (finding := _check_path(path, check, remediation, kind="file")) is not None
    ]
    if len(problems) == 1:
        return problems[0][1]  # keep `require`'s own message for the single-path case
    if problems:
        # Both files: name the paths themselves rather than repeating the boilerplate.
        paths = ", ".join(str(path) for path, _ in problems)
        return Finding(check, f"missing or mis-staged ProteinMPNN files: {paths}", remediation)
    return None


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
    torch_cuda_probe: TorchCudaProbe = torch_cuda_available,
    subunit_path: Path | None = None,
) -> PreflightReport:
    """Probe the environment for the real scaffold path and report every gap.

    Never raises on a missing item and never imports a heavy tool. `pool_path` is
    optional; when given it must be a loadable M2 pool export. `se3_root`,
    `weights_path`, and `mpnn_dir` override the vendored defaults the same way the
    builders' own arguments do; `module_finder`, `gpu_probe`, and `torch_cuda_probe` are seams for tests.
    `subunit_path` is the M4 nanoparticle path's one addition: when given, the subunit
    structure file must exist. It is last so existing callers are unaffected.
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
            "run on a GPU pod and check CUDA_VISIBLE_DEVICES is not hiding it",
        ),
    )

    torch_cuda_error: Exception | None = None
    try:
        torch_cuda = torch_cuda_probe()
    except Exception as error:  # cannot confirm CUDA from torch: report it, never crash
        torch_cuda = False
        torch_cuda_error = error
    record(
        "torch-cuda",
        None
        if torch_cuda
        else Finding(
            "torch-cuda",
            "could not determine whether torch can use CUDA: "
            f"{type(torch_cuda_error).__name__}: {torch_cuda_error}"
            if torch_cuda_error is not None
            else "torch.cuda.is_available() is False: torch cannot use a CUDA device",
            "if the 'gpu' check passed, the installed torch is a CPU-only build: you "
            "need a CUDA build of torch itself. Editing the pytorch-cuda line of "
            "environment.yml will NOT achieve that -- that pin is inert and does not "
            "select the torch CUDA build; the lever is the build string conda resolves "
            "for pytorch (e.g. pytorch=*=cuda12*) or channel priority "
            "(docs/scaffold-hpc-runbook.md, sections 1.2-1.3); if 'gpu' failed too, fix "
            "the node first. Also check CUDA_VISIBLE_DEVICES is not hiding the device",
        ),
    )

    if pool_path is not None:
        record("epitope-pool", _check_pool(Path(pool_path)))

    if subunit_path is not None:
        record(
            "subunit-structure",
            _check_path(
                Path(subunit_path),
                "subunit-structure",
                "point SubunitSpec.structure_path at the subunit's PDB file",
                kind="file",
            ),
        )

    return PreflightReport(passed_checks=tuple(found), findings=tuple(problems))


__all__ = [
    "Finding",
    "PreflightReport",
    "gpu_visible",
    "run_preflight",
    "torch_cuda_available",
]
