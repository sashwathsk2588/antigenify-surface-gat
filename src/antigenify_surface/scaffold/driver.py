"""One patient, end to end: load -> freeze -> run -> export, plus a run report.

The composition spec section 4.7 left to the caller, for a single patient. Adapters
are chosen by `adapters="fake"` or `adapters="real"` (or injected directly), so the
whole path is tested GPU-free with the synthetic stand-ins in `fakes` and swaps to
the vendored tools on the cluster. One patient per invocation: cohort scheduling is
out of scope.

Backbone generation and refolding can run as two separate invocations
(`step="backbones"` then `step="designs"`), handing off through a versioned manifest
of backbone PDBs on disk. That is worth doing on a tight single GPU card because the
vendored FrameDiff `Sampler.__init__` loads an ESMFold model of its own that M3a
never calls (see `backbone.framediff_generator`); the designs step never constructs a
`Sampler`, so that model does not exist in the refolding process. The dead load
itself is not removed by anything here -- only by modifying the snapshot, which this
project does not do, or by stubbing `esm.pretrained.esmfold_v1` around the `Sampler`
construction, which has to be validated on a GPU node.

A single-process `step="all"` run gets the same separation without the manifest: the
driver builds the designer (which loads no model, only validates paths, so a
mis-staged ProteinMPNN fails before any GPU time is spent), generates the backbones
itself, drops the generator, and only then builds the folder, replaying the backbones
into the pipeline through its ordinary generator seam. Adapters are therefore always
constructed by the driver and never inside the pipeline's per-design loop, which is what keeps an adapter that cannot be
built -- no fair-esm, a blocked hub download, an out-of-memory model load -- a loud
environment failure instead of a run that quietly reports nothing as designable.

Nothing here claims anything about expression, presentation, or immunogenicity. The
report's counts and scRMSD summary say that designs refolded to the backbones they
were designed for and carry their epitope sequences verbatim, and nothing more.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.metadata
import json
import os
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from .backbone import BackboneGenerator, framediff_generator, generate_backbones
from .config import ScaffoldConfig
from .design import Designer, proteinmpnn_designer
from .export import export_patient_designs
from .fakes import fake_backbone_generator, fake_designer, fake_folder
from .layout import load_epitope_pool, plan_layout, top_epitopes
from .pipeline import run_scaffold_generation
from .preflight import run_preflight
from .provenance import freeze_scaffold_inputs
from .refold import Folder, esmfold_folder
from .vendored import REPO_ROOT

RUN_SCHEMA_VERSION = "scaffold-run-v1"
BACKBONE_SCHEMA_VERSION = "scaffold-backbones-v2"

ADAPTER_MODES = ("fake", "real")
STEPS = ("all", "backbones", "designs")
_FREEZING_STEPS = ("all", "backbones")

# FrameDiff's own default number of diffusion timesteps. It changes the backbones
# materially and is not part of `ScaffoldConfig`, so it is recorded in the manifest
# and the run report rather than left implicit.
DEFAULT_NUM_T = 500

# `REQUIRED_TOOL_VERSIONS` makes an esmfold entry mandatory, and ESMFold's version
# cannot be read without importing `esm`. This records what our own call site asks
# for (`refold.esmfold_folder` calls `esm.pretrained.esmfold_v1()`); it is not an
# introspected version, and a caller with better information should override it.
# Read-only, because a module-level dict a caller could mutate would silently
# rewrite the provenance of every later run in the process.
DEFAULT_TOOL_VERSIONS: Mapping[str, str] = MappingProxyType({"esmfold": "esmfold_v1"})

_UNKNOWN_VERSION = "unknown"


@dataclass(frozen=True)
class AdapterBuilders:
    """Thunks that construct the three GPU adapters, one per stage.

    Named fields rather than a dict: a stage asks for the adapter it needs by
    attribute, so a typo or a generator/folder swap is a type error here instead of
    a surprise on the GPU node. Construction stays behind a thunk so a step builds
    only the adapters it actually uses.
    """

    generator: Callable[[], BackboneGenerator]
    designer: Callable[[], Designer]
    folder: Callable[[], Folder]


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _file_record(path: Path) -> dict[str, str]:
    """Hash a finalized output at its absolute path."""

    resolved = Path(path).resolve()
    return {"path": str(resolved), "sha256": _sha256(resolved)}


def _git_sha() -> str:
    """The checked-out commit, or "unknown" when this is not a git checkout."""

    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return _UNKNOWN_VERSION
    return result.stdout.strip() if result.returncode == 0 else _UNKNOWN_VERSION


@lru_cache(maxsize=1)
def _code_version_items() -> tuple[tuple[str, str], ...]:
    """The code identity, resolved once: it cannot change inside one process."""

    try:
        package_version = importlib.metadata.version("antigenify-surface")
    except importlib.metadata.PackageNotFoundError:
        package_version = _UNKNOWN_VERSION
    return (("package_version", package_version), ("git_sha", _git_sha()))


def _code_version() -> dict[str, str]:
    """Identify the code producing a handoff, so the two steps cannot disagree.

    The schema versions and the config only catch changes someone remembered to
    version. What this catches is the silent case: a `git pull` between the two
    submissions that changes layout planning without changing the scaffold length,
    which would stamp different fixed positions into the same backbones. It
    identifies a commit, not a working tree, so uncommitted edits between the two
    steps still slip through.
    """

    return dict(_code_version_items())


def _write_json(path: Path, document: dict[str, Any]) -> None:
    """Write JSON atomically, so a killed job cannot leave a torn file behind.

    The handoff manifest is read by a second process, possibly a second scheduler
    job; a partial write there is the one failure that would be read as data. A
    write that dies part way has its scratch file removed on the way out; one that is
    killed outright leaves it behind, where nothing reads it.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False: every number written here is finite by construction, so a NaN
    # is a bug worth failing on rather than a literal a strict JSON reader rejects.
    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    # A per-call suffix: two writers of the same path (two scheduler jobs pointed at
    # one output directory, or two threads) must not interleave into one scratch file.
    # The pid alone would not separate threads, so a random token is added to it.
    scratch = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        scratch.write_text(text)
        os.replace(scratch, path)
    except BaseException:
        with suppress(OSError):
            scratch.unlink()
        raise


def _read_json(path: Path, fix: str) -> dict[str, Any]:
    """Read a JSON document, naming the file and the fix when it will not parse."""

    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise RuntimeError(f"{path} is not valid JSON ({error}); {fix}") from error


def _required(document: dict[str, Any], key: str, path: Path, fix: str) -> Any:
    """Read a required key, naming the key and the file rather than raising KeyError."""

    if key not in document:
        raise RuntimeError(f"{path} is missing the {key!r} key; {fix}")
    return document[key]


def _fake_builders() -> AdapterBuilders:
    """The synthetic stand-ins; no GPU, no vendored tools, no network."""

    return AdapterBuilders(
        generator=lambda: fake_backbone_generator,
        designer=lambda: fake_designer,
        folder=lambda: fake_folder,
    )


def _real_builders(
    *,
    weights_path: Path | None = None,
    mpnn_dir: Path | None = None,
    cache_dir: Path | None = None,
    gpu_id: int | None = None,
    num_t: int = DEFAULT_NUM_T,
    mpnn_timeout: float | None = None,
) -> AdapterBuilders:
    """The vendored FrameDiff / ProteinMPNN / ESMFold adapters, behind thunks.

    Returning thunks rather than adapters is the point: no heavy dependency is
    imported until a step actually calls one, so this function is safe to reach on a
    laptop and a fake run never touches it at all.
    """

    return AdapterBuilders(
        generator=lambda: framediff_generator(
            weights_path=weights_path, gpu_id=gpu_id, num_t=num_t
        ),
        designer=lambda: proteinmpnn_designer(
            mpnn_dir=mpnn_dir,
            device=0 if gpu_id is None else gpu_id,
            timeout=mpnn_timeout,
        ),
        folder=lambda: esmfold_folder(gpu_id=gpu_id, cache_dir=cache_dir),
    )


class _StepLog:
    """Per-step wall-clock recording, with budgets checked at step boundaries.

    The budgets do not interrupt a running step, and cannot: these steps are
    in-process Python calls, and cancelling one would need signals (main-thread only,
    and a handler does not run while a native call holds the interpreter) or threads
    (which cannot be killed). `preparation/runner.py`'s enforced timeouts work only
    because they wrap a subprocess; the one scaffold stage with a real subprocess is
    ProteinMPNN, whose own `timeout` the driver passes through. So both budgets here
    are checked *before entering* the next step, which is enough to stop a run from
    starting work it has no time left to finish, and a step that overruns as the last
    step of a run is recorded rather than aborted.
    """

    def __init__(
        self,
        clock: Callable[[], float],
        step_deadline: float | None,
        run_deadline: float | None,
    ) -> None:
        for name, value in (("step_deadline", step_deadline), ("run_deadline", run_deadline)):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive when given, not {value!r}")
        self._clock = clock
        self._step_deadline = step_deadline
        self._run_deadline = run_deadline
        self._started = clock()
        self.records: list[dict[str, Any]] = []
        self.overran: list[str] = []

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        """Time one step, refusing to enter it when a budget has already gone."""

        now = self._clock()
        if self.overran:
            # The overrunning step is always the one just recorded: the next
            # boundary refuses before another step can be timed.
            previous = self.records[-1]
            raise RuntimeError(
                f"step {previous['name']!r} took {previous['wall_seconds']}s, over its "
                f"{self._step_deadline}s budget; aborting before step {name!r} rather "
                "than starting work this run cannot finish"
            )
        if self._run_deadline is not None and now - self._started >= self._run_deadline:
            raise RuntimeError(
                f"run deadline of {self._run_deadline}s exceeded after "
                f"{round(now - self._started, 6)}s; aborting before step {name!r}"
            )
        yield
        # Recorded on the way out, so a step that raised is absent from the report
        # rather than recorded as having completed.
        elapsed = round(self._clock() - now, 6)
        self.records.append({"name": name, "wall_seconds": elapsed, "status": "ok"})
        if self._step_deadline is not None and elapsed > self._step_deadline:
            self.overran.append(name)


def _summary(values: list[float]) -> dict[str, float | None]:
    """Order statistics of a list of measurements; all null when it is empty."""

    keys = ("min", "p25", "median", "p75", "max", "mean")
    if not values:
        return {key: None for key in keys}
    array = np.asarray(values, dtype=float)
    return {
        "min": float(array.min()),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def _scrmsd_summary(designs: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """Distribution of the scRMSD of each design against its own backbone.

    A design whose refold failed has no scRMSD, so it is counted as unscored rather
    than folded into the distribution; `n_scored + n_unscored` is every design.
    """

    values = [
        float(design["scrmsd"]) for design in designs if design.get("scrmsd") is not None
    ]
    return {
        "n_scored": len(values),
        "n_unscored": len(designs) - len(values),
        "threshold": threshold,
        "n_at_or_below_threshold": sum(1 for value in values if value <= threshold),
        **_summary(values),
    }


def _plddt_summary(designs: list[dict[str, Any]]) -> dict[str, Any]:
    """The refolds' mean-pLDDT values, recorded and not interpreted."""

    values = [float(design["plddt"]) for design in designs if design.get("plddt") is not None]
    stats = _summary(values)
    return {
        "n_scored": len(values),
        "min": stats["min"],
        "median": stats["median"],
        "max": stats["max"],
    }


def _yield_summary(designs: list[dict[str, Any]]) -> dict[str, Any]:
    """How many designs came out of the funnel and how many were accepted."""

    accepted = sum(1 for design in designs if design["accepted"])
    return {
        "designs_total": len(designs),
        "designs_accepted": accepted,
        "acceptance_rate": (accepted / len(designs)) if designs else None,
    }


def _refold_errors(designs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The distinct refold failures and how many designs each one cost.

    In the report so a partial folder failure is visible without opening the designs
    file: a handful of hard sequences and a folder that is failing on everything look
    identical in the accepted count, and not at all alike here.
    """

    counts: dict[str, int] = {}
    for design in designs:
        error = design.get("refold_error")
        if error:
            counts[error] = counts.get(error, 0) + 1
    return [
        {"error": error, "count": count}
        for error, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]


def _verify_frozen_inputs(provenance: dict[str, Any]) -> None:
    """Re-hash every pinned input before reusing a frozen record.

    The designs step is the one that actually runs ProteinMPNN, but the hashes it
    exports were taken by the backbones step, possibly in another job on another day.
    Re-hashing here is M2's `load_manifest` discipline: a record is only worth
    exporting if it still describes the files this run is using.
    """

    for name, record in provenance.get("inputs", {}).items():
        path = Path(record["path"])
        if not path.is_file():
            raise ValueError(
                f"pinned input {name!r} recorded at {path} is missing; it was hashed "
                "by the backbones step and must still be present for the designs step"
            )
        if _sha256(path) != record["sha256"]:
            raise ValueError(
                f"pinned input {name!r} at {path} no longer matches the hash frozen by "
                "the backbones step; it was re-staged or replaced, so re-run the "
                "backbones step rather than exporting a record that is not true"
            )


def _plan(epitopes: list[dict[str, Any]], config: ScaffoldConfig) -> dict[str, Any]:
    """The layout for this patient: pure in (epitopes, config), so both steps agree."""

    return plan_layout(top_epitopes(epitopes, config.n_epitopes), config)


def _replay_generator(backbones: list[dict[str, Any]]) -> BackboneGenerator:
    """A backbone generator that replays backbones already in hand.

    It satisfies `BackboneGenerator` exactly, so `run_scaffold_generation` needs no
    change to run on pre-generated backbones, and `generate_backbones` still checks
    the row count, the `pdb_text` key, and the residue count against the layout
    length -- which makes backbones from a different layout fail loudly rather than
    produce designs for the wrong scaffold.
    """

    def generate(length: int, samples: int, seed: int) -> list[dict[str, Any]]:
        return list(backbones)

    return generate


def _freeze(
    paths: dict[str, Path] | None,
    versions: dict[str, str] | None,
    config: ScaffoldConfig,
    patient_id: str,
    pool_sha256: str,
    tool_versions: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Pin this run's inputs; the argument check already guaranteed the paths."""

    return freeze_scaffold_inputs(
        dict(paths or {}),
        dict(versions or {}),
        config,
        patient_id,
        pool_sha256,
        dict(tool_versions if tool_versions is not None else DEFAULT_TOOL_VERSIONS),
    )


def _write_backbone_manifest(
    path: Path,
    patient_id: str,
    layout: dict[str, Any],
    config: ScaffoldConfig,
    pool_sha256: str,
    num_t: int,
    adapter_mode: str,
    provenance: dict[str, Any],
    backbones: list[dict[str, Any]],
) -> dict[str, str]:
    """Write the backbones and the manifest the designs step reads them back from."""

    directory = path.parent / patient_id
    # Creates the manifest's own directory on the way, so a run that never reaches
    # the handoff leaves no empty directory behind.
    directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for backbone in backbones:
        pdb_path = directory / f"{backbone['backbone_id']}.pdb"
        pdb_path.write_text(backbone["pdb_text"])
        rows.append(
            {
                "backbone_id": backbone["backbone_id"],
                # Relative to the manifest, so the handoff survives being moved or
                # staged from a scratch filesystem to a shared one between steps.
                "pdb": pdb_path.relative_to(path.parent).as_posix(),
                "sha256": _sha256(pdb_path),
            }
        )
    # The manifest is written last, after every PDB it lists: a job killed partway
    # leaves an older consistent manifest or none at all, never one that promises
    # files that are not there.
    _write_json(
        path,
        {
            "schema_version": BACKBONE_SCHEMA_VERSION,
            "patient_id": patient_id,
            "scaffold_length": layout["length"],
            "samples": len(rows),
            "backbone_seed": config.backbone_seed,
            "num_t": num_t,
            # Which kind of adapters made these backbones. The designs step refuses a
            # different kind, so synthetic backbones can never be scored by a run
            # labelled real (or the reverse).
            "adapter_mode": adapter_mode,
            "config": config.as_dict(),
            "pool_sha256": pool_sha256,
            "code_version": _code_version(),
            # The designs step reuses this verbatim rather than re-freezing, so both
            # halves of the run carry one identical record of the pinned inputs.
            "provenance": provenance,
            "backbones": rows,
        },
    )
    return _file_record(path)


def _load_backbone_manifest(
    path: Path,
    patient_id: str,
    config: ScaffoldConfig,
    pool_sha256: str,
    adapter_mode: str,
    *,
    allow_code_version_mismatch: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read a handoff manifest back, refusing any drift since it was written."""

    fix = "re-run the backbones step for this patient"
    if not path.exists():
        raise RuntimeError(
            f"no backbone manifest at {path}; run the driver with step='backbones' "
            "for this patient first"
        )
    document = _read_json(path, fix)
    found = document.get("schema_version")
    if found != BACKBONE_SCHEMA_VERSION:
        raise ValueError(
            f"backbone manifest schema_version {found!r} != expected "
            f"{BACKBONE_SCHEMA_VERSION!r}"
        )
    # Defence in depth: the manifest's filename is derived from the patient id, so
    # `run_driver` cannot reach this; only a hand-copied manifest can.
    if _required(document, "patient_id", path, fix) != patient_id:
        raise ValueError(
            f"backbone manifest is for patient {document['patient_id']!r}, not {patient_id!r}"
        )
    # Synthetic backbones are nonsense geometry; a real ProteinMPNN + ESMFold pass
    # scored against them would report `real adapters ... ok` on a meaningless result.
    # Refused in both directions and with no override: a mixed run is never intended,
    # and an operator who really wants one can re-run the backbones step.
    if _required(document, "adapter_mode", path, fix) != adapter_mode:
        raise ValueError(
            f"this step is running with {adapter_mode!r} adapters but the backbone "
            f"manifest was written by a run with {document['adapter_mode']!r} adapters; "
            "backbones from one kind of adapter cannot be designed and refolded by the "
            f"other, so {fix} with the same adapters"
        )
    # The two steps must describe the same run. The pool hash, the config and the
    # code determine the layout and the sampling, so a change in any of them means
    # these backbones belong to a different run and the designs would be mislabelled.
    if _required(document, "pool_sha256", path, fix) != pool_sha256:
        raise ValueError(
            f"pool_sha256 {pool_sha256} does not match the backbone manifest's "
            f"{document['pool_sha256']}; the epitope pool changed after the backbones "
            f"were generated, so {fix}"
        )
    if _required(document, "config", path, fix) != config.as_dict():
        raise ValueError(
            "config does not match the backbone manifest's config; the two steps of a "
            f"run must use the same config, so {fix}"
        )
    recorded_code = _required(document, "code_version", path, fix)
    if recorded_code != _code_version() and not allow_code_version_mismatch:
        raise ValueError(
            f"code version {_code_version()} does not match the backbone manifest's "
            f"{recorded_code}; layout planning may have changed between the two steps "
            f"without changing the scaffold length, so {fix} -- or pass "
            "allow_code_version_mismatch=True if the change is known to be irrelevant"
        )
    rows = _required(document, "backbones", path, fix)
    if len(rows) != document.get("samples") or len(rows) != config.samples_per_length:
        raise ValueError(
            f"backbone manifest lists {len(rows)} backbones (samples="
            f"{document.get('samples')!r}) but the config asks for "
            f"{config.samples_per_length}; {fix}"
        )
    root = path.parent.resolve()
    backbones: list[dict[str, Any]] = []
    for row in rows:
        pdb_path = (path.parent / row["pdb"]).resolve()
        # The manifest is data, not instructions: a path in it may not reach outside
        # the handoff directory it was written into.
        if not pdb_path.is_relative_to(root):
            raise ValueError(
                f"backbone {row['backbone_id']} points outside the manifest's "
                f"directory: {row['pdb']}"
            )
        if not pdb_path.is_file():
            raise RuntimeError(
                f"backbone {row['backbone_id']} listed in {path} is missing: {pdb_path}"
            )
        data = pdb_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(
                f"backbone {row['backbone_id']} changed on disk since the manifest was "
                f"written: {pdb_path}"
            )
        backbones.append({"backbone_id": row["backbone_id"], "pdb_text": data.decode()})
    return document, backbones


def _preflight_gate(
    *,
    pool_path: Path,
    weights_path: Path | None,
    mpnn_dir: Path | None,
    skip_preflight: bool,
    log: _StepLog,
) -> dict[str, Any]:
    """Probe the environment for a real run and refuse before anything is built.

    A missing weights file or module should cost a second, not the first GPU
    minutes of the run.
    """

    if skip_preflight:
        # Distinguishable from a fake run, which also does not probe: only one of
        # the two was asked for real adapters and told not to check them.
        return {"ran": False, "skipped": True}
    with log.step("preflight"):
        probe = run_preflight(Path(pool_path), weights_path=weights_path, mpnn_dir=mpnn_dir)
    if not probe.ok:
        raise RuntimeError(probe.format())
    return {"ran": True, "ok": True, "passed_checks": len(probe.passed_checks)}


def _load_handoff(
    *,
    manifest_path: Path,
    patient_id: str,
    config: ScaffoldConfig,
    pool_sha256: str,
    adapter_mode: str,
    num_t: int | None,
    allow_code_version_mismatch: bool,
    log: _StepLog,
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    """Read the backbones step's handoff; return (provenance, backbones, num_t)."""

    with log.step("load_manifest"):
        manifest, backbones = _load_backbone_manifest(
            manifest_path,
            patient_id,
            config,
            pool_sha256,
            adapter_mode,
            allow_code_version_mismatch=allow_code_version_mismatch,
        )
        provenance = manifest["provenance"]
        _verify_frozen_inputs(provenance)
        recorded_num_t = manifest.get("num_t", DEFAULT_NUM_T)
        if num_t is not None and num_t != recorded_num_t:
            raise ValueError(
                f"num_t={num_t} contradicts the backbone manifest's "
                f"num_t={recorded_num_t}; it shaped the backbones this step is "
                "replaying, so it cannot be changed between the steps"
            )
    # The manifest's value is authoritative: it describes the backbones being
    # replayed, not anything this step does.
    return provenance, backbones, recorded_num_t


def _run_backbones_step(
    *,
    patient_id: str,
    epitopes: list[dict[str, Any]],
    config: ScaffoldConfig,
    pool_sha256: str,
    provenance: dict[str, Any],
    builders: AdapterBuilders,
    manifest_path: Path,
    num_t: int,
    adapter_mode: str,
    log: _StepLog,
) -> dict[str, Any]:
    """Generate this patient's backbones and write the handoff; build nothing else."""

    with log.step("generate_backbones"):
        # `_plan` is re-run here only to learn the scaffold length the generator must
        # produce. It is a pure function of (pool, config), both of which the
        # manifest pins, so the designs step recomputes the same layout -- and
        # `generate_backbones` rejects any backbone whose residue count disagrees.
        layout = _plan(epitopes, config)
        backbones = generate_backbones(
            layout["length"],
            config.samples_per_length,
            config.backbone_seed,
            builders.generator(),
        )
    with log.step("write_manifest"):
        record = _write_backbone_manifest(
            manifest_path,
            patient_id,
            layout,
            config,
            pool_sha256,
            num_t,
            adapter_mode,
            provenance,
            backbones,
        )
    return {"backbone_manifest": record}


def _run_designs_step(
    *,
    patient_id: str,
    epitopes: list[dict[str, Any]],
    config: ScaffoldConfig,
    provenance: dict[str, Any],
    builders: AdapterBuilders,
    backbones: list[dict[str, Any]] | None,
    out_path: Path,
    log: _StepLog,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Design, refold, validate and export; return (designs, ledger, outputs)."""

    # Every adapter is constructed here, by the driver, and never inside the
    # pipeline's per-design loop -- which is what keeps a model that will not load a
    # loud failure instead of a batch of refold failures that read as a null result.
    #
    # The designer is built first: it loads no model, it only validates the
    # ProteinMPNN paths, so building it ahead of backbone generation means a
    # mis-staged ProteinMPNN fails in a second rather than after a full generation run.
    with log.step("build_designer"):
        designer = builders.designer()
    if backbones is None:
        with log.step("generate_backbones"):
            layout = _plan(epitopes, config)
            backbones = generate_backbones(
                layout["length"],
                config.samples_per_length,
                config.backbone_seed,
                builders.generator(),
            )
    # The folder must stay after generation: it is the ESMFold load. The generator,
    # and the FrameDiff sampler it built, are out of scope by now, so the two ESMFold
    # models are never resident at the same time.
    with log.step("build_folder"):
        folder = builders.folder()

    pdb_dir = out_path / "pdb"
    with log.step("scaffold_generation"):
        layout, designs, ledger = run_scaffold_generation(
            patient_id,
            epitopes,
            config,
            _replay_generator(backbones),
            designer,
            folder,
            provenance,
            pdb_dir=pdb_dir,
        )

    if designs and ledger["sequences_refolded"] == 0:
        # Not a scientific result. Every design failing to refold means the folder
        # never worked, and reporting that as 0/N accepted would read as "these
        # backbones are not designable" when nothing was ever folded.
        # The default covers a folder that raised `ValueError("")`: the refold boundary
        # passes an empty message through unchanged, and a bare StopIteration here
        # would replace this guard's own message.
        first = next(
            (design["refold_error"] for design in designs if design.get("refold_error")),
            "<no message recorded>",
        )
        raise RuntimeError(
            f"every refold failed ({len(designs)} designs); this is an adapter or "
            f"environment failure, not a designability outcome: {first}"
        )

    designs_path = out_path / f"{patient_id}.designs.json"
    with log.step("export"):
        export_patient_designs(designs_path, patient_id, designs, layout, provenance)
    outputs = {
        "designs_json": _file_record(designs_path),
        "pdb_dir": str(pdb_dir.resolve()),
    }
    return designs, ledger, outputs


def _build_report(
    *,
    status: str,
    patient_id: str | None,
    adapters: str,
    step: str,
    preflight: dict[str, Any],
    runtime: dict[str, Any],
    log: _StepLog,
    step_deadline: float | None,
    run_deadline: float | None,
    designs: list[dict[str, Any]] | None,
    ledger: dict[str, Any] | None,
    provenance: dict[str, Any] | None,
    outputs: dict[str, Any],
    config: ScaffoldConfig,
    error: BaseException | None = None,
) -> dict[str, Any]:
    """Assemble the run report; the same shape whether the run finished or failed."""

    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "status": status,
        "patient_id": patient_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "adapters": {"mode": adapters, "step": step},
        "preflight": preflight,
        "runtime": runtime,
        "code_version": _code_version(),
        "steps": log.records,
        "deadlines": {
            "step_deadline": step_deadline,
            "run_deadline": run_deadline,
            "overran": log.overran,
        },
        "yield": None if designs is None else _yield_summary(designs),
        "scrmsd": (
            None if designs is None else _scrmsd_summary(designs, config.scrmsd_threshold)
        ),
        "plddt": None if designs is None else _plddt_summary(designs),
        "refold_errors": None if designs is None else _refold_errors(designs),
        # The pipeline's ledger carries its own copy of the provenance; strip it so
        # the report records the pinned inputs exactly once.
        "ledger": (
            None
            if ledger is None
            else {key: value for key, value in ledger.items() if key != "provenance"}
        ),
        "provenance": provenance,
        "outputs": outputs,
        "error": (
            None
            if error is None
            else {"type": type(error).__name__, "message": str(error)}
        ),
    }


def format_run_report(report: dict[str, Any]) -> str:
    """Render a run report for an operator, leading with which adapters ran."""

    adapters = report["adapters"]
    marker = (
        "FAKE ADAPTERS - synthetic stand-ins, not a real run"
        if adapters["mode"] == "fake"
        else "real adapters"
    )
    headline = f"scaffold run: {report['patient_id']} [{marker}] step={adapters['step']}"
    if report["status"] != "ok":
        headline += " -- FAILED"
    lines = [headline]
    if report["error"] is not None:
        lines.append(f"error: {report['error']['type']}: {report['error']['message']}")
    totals = report["yield"]
    if totals is None:
        lines.append("designs: none (this step did not design any)")
    else:
        rate = totals["acceptance_rate"]
        lines.append(
            f"designs accepted: {totals['designs_accepted']}/{totals['designs_total']}"
            + ("" if rate is None else f" ({rate:.3f})")
        )
        scrmsd = report["scrmsd"]
        if scrmsd["n_scored"]:
            lines.append(
                f"scRMSD of the design against its own backbone (n={scrmsd['n_scored']}, "
                f"{scrmsd['n_unscored']} unscored): median {scrmsd['median']:.2f}, "
                f"max {scrmsd['max']:.2f}, at or below {scrmsd['threshold']}: "
                f"{scrmsd['n_at_or_below_threshold']}"
            )
        else:
            lines.append(f"scRMSD: nothing scored ({scrmsd['n_unscored']} unscored)")
        for row in report["refold_errors"]:
            lines.append(f"refold failure x{row['count']}: {row['error']}")
    timings = ", ".join(
        f"{record['name']} {record['wall_seconds']}s" for record in report["steps"]
    )
    lines.append(f"steps: {timings}")
    if report["deadlines"]["overran"]:
        lines.append("over budget: " + ", ".join(report["deadlines"]["overran"]))
    return "\n".join(lines)


def run_driver(
    pool_path: Path,
    out_dir: Path,
    config: ScaffoldConfig,
    paths: dict[str, Path] | None = None,
    versions: dict[str, str] | None = None,
    *,
    adapters: str = "fake",
    step: str = "all",
    builders: AdapterBuilders | None = None,
    tool_versions: Mapping[str, str] | None = None,
    weights_path: Path | None = None,
    mpnn_dir: Path | None = None,
    cache_dir: Path | None = None,
    gpu_id: int | None = None,
    num_t: int | None = None,
    mpnn_timeout: float | None = None,
    step_deadline: float | None = None,
    run_deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    skip_preflight: bool = False,
    allow_code_version_mismatch: bool = False,
) -> dict[str, Any]:
    """Run one patient end to end and write the run report; return the report.

    `step` selects how much of the run this invocation does:

    - `"all"`: the whole funnel in one process. The driver builds the designer (no
      model, only a path check), generates the backbones, drops the generator, then
      builds the folder, so the two ESMFold models are never resident together.
    - `"backbones"`: generate and freeze only, writing `<out_dir>/backbones/
      <patient>.backbones.json` and the backbone PDBs beside it. No designer or
      folder is built, so no ESMFold is loaded in this process.
    - `"designs"`: replay that manifest and design, refold, validate and export. No
      backbone generator is built, so the vendored sampler -- and the dead ESMFold it
      loads -- never exists in this process. `paths` and `versions` are not needed:
      the provenance frozen by the backbones step is reused verbatim, after every
      file it pins has been re-hashed.

    `paths` and `versions` pin the FrameDiff and ProteinMPNN inputs and are hashed by
    `freeze_scaffold_inputs`, so they must name files that exist; they are required
    for every step that freezes provenance. The driver never manufactures provenance,
    so a fake run records the genuine hashes of whatever files it was pointed at and
    `adapters.mode` in the report is what says the run used the synthetic adapters.

    `builders` injects the three adapters directly, which is how the GPU-free tests
    drive the real-shaped path; `adapters` still records which kind of adapters the
    caller says these are. Without it, `adapters` selects the fakes or the vendored
    tools.

    `step_deadline` and `run_deadline` are budgets in seconds, checked at step
    boundaries only: neither interrupts a running step (see `_StepLog`). The real
    enforced timeout is `mpnn_timeout`, which bounds each ProteinMPNN subprocess.
    """

    if adapters not in ADAPTER_MODES:
        raise ValueError(f"adapters must be one of {ADAPTER_MODES}, not {adapters!r}")
    if step not in STEPS:
        raise ValueError(f"step must be one of {STEPS}, not {step!r}")
    freezes_provenance = step in _FREEZING_STEPS
    if freezes_provenance and not (paths and versions):
        raise ValueError(
            f"step {step!r} freezes provenance, so paths and versions are required "
            "(they name the FrameDiff and ProteinMPNN files to hash)"
        )

    out_path = Path(out_dir)
    log = _StepLog(clock, step_deadline, run_deadline)
    patient_id: str | None = None
    provenance: dict[str, Any] | None = None
    designs: list[dict[str, Any]] | None = None
    ledger: dict[str, Any] | None = None
    outputs: dict[str, Any] = {}
    preflight: dict[str, Any] = {"ran": False}
    resolved_num_t = DEFAULT_NUM_T if num_t is None else num_t

    def emit(status: str, error: BaseException | None = None) -> dict[str, Any]:
        """Build this run's report from whatever is known so far, and write it."""

        report = _build_report(
            status=status,
            patient_id=patient_id,
            adapters=adapters,
            step=step,
            preflight=preflight,
            runtime={
                "num_t": resolved_num_t,
                "gpu_id": gpu_id,
                "cache_dir": None if cache_dir is None else str(cache_dir),
                "mpnn_timeout": mpnn_timeout,
            },
            log=log,
            step_deadline=step_deadline,
            run_deadline=run_deadline,
            designs=designs,
            ledger=ledger,
            provenance=provenance,
            outputs=outputs,
            config=config,
            error=error,
        )
        name = "unknown-patient" if patient_id is None else patient_id
        suffix = "backbones-run" if step == "backbones" else "run"
        path = out_path / f"{name}.{suffix}.json"
        report["outputs"]["run_report_path"] = str(path.resolve())
        _write_json(path, report)
        return report

    try:
        with log.step("load_pool"):
            patient_id, epitopes, pool_sha256 = load_epitope_pool(Path(pool_path))
        manifest_path = out_path / "backbones" / f"{patient_id}.backbones.json"

        if adapters == "real":
            preflight = _preflight_gate(
                pool_path=Path(pool_path),
                weights_path=weights_path,
                mpnn_dir=mpnn_dir,
                skip_preflight=skip_preflight,
                log=log,
            )

        chosen = builders if builders is not None else (
            _fake_builders()
            if adapters == "fake"
            else _real_builders(
                weights_path=weights_path,
                mpnn_dir=mpnn_dir,
                cache_dir=cache_dir,
                gpu_id=gpu_id,
                num_t=resolved_num_t,
                mpnn_timeout=mpnn_timeout,
            )
        )

        if freezes_provenance:
            with log.step("freeze_inputs"):
                provenance = _freeze(
                    paths, versions, config, patient_id, pool_sha256, tool_versions
                )

        if step == "backbones":
            # Not reachable as None: every step in `_FREEZING_STEPS` assigned it in
            # the `freeze_inputs` block above. This narrows the type for the checker
            # and fails loudly, rather than writing a manifest with no provenance, if
            # that invariant is ever broken by a restructure.
            assert provenance is not None, "backbones step reached without frozen inputs"
            outputs = _run_backbones_step(
                patient_id=patient_id,
                epitopes=epitopes,
                config=config,
                pool_sha256=pool_sha256,
                provenance=provenance,
                builders=chosen,
                manifest_path=manifest_path,
                num_t=resolved_num_t,
                adapter_mode=adapters,
                log=log,
            )
        else:
            replayed: list[dict[str, Any]] | None = None
            if step == "designs":
                provenance, replayed, resolved_num_t = _load_handoff(
                    manifest_path=manifest_path,
                    patient_id=patient_id,
                    config=config,
                    pool_sha256=pool_sha256,
                    adapter_mode=adapters,
                    num_t=num_t,
                    allow_code_version_mismatch=allow_code_version_mismatch,
                    log=log,
                )
            # Not reachable as None: "all" froze it above and "designs" took it from the
            # handoff. Same guard as the backbones branch.
            assert provenance is not None, "designs step reached without provenance"
            designs, ledger, outputs = _run_designs_step(
                patient_id=patient_id,
                epitopes=epitopes,
                config=config,
                provenance=provenance,
                builders=chosen,
                backbones=replayed,
                out_path=out_path,
                log=log,
            )
            if step == "designs":
                outputs["backbone_manifest"] = _file_record(manifest_path)
    except BaseException as error:
        # A run that dies after hours of GPU time should leave more than a traceback
        # in a scheduler log: the same report, marked failed, with the timings of the
        # steps that did complete. A failure to write it must not replace the error.
        with suppress(Exception):
            emit("failed", error)
        raise

    return emit("ok")


__all__ = [
    "BACKBONE_SCHEMA_VERSION",
    "DEFAULT_NUM_T",
    "DEFAULT_TOOL_VERSIONS",
    "RUN_SCHEMA_VERSION",
    "AdapterBuilders",
    "format_run_report",
    "run_driver",
]
