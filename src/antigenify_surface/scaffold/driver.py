"""One patient, end to end: load -> freeze -> run -> export, plus a run report.

The composition spec section 4.7 left to the caller, for a single patient. Adapters
are chosen by `adapters="fake"` or `adapters="real"`, so the whole path is tested
GPU-free with the synthetic stand-ins in `fakes` and swaps to the vendored tools on
the cluster. One patient per invocation: cohort scheduling is out of scope.

Backbone generation and refolding can run as two separate invocations
(`step="backbones"` then `step="designs"`), handing off through a versioned manifest
of backbone PDBs on disk. That is worth doing on a tight single GPU card because the
vendored FrameDiff `Sampler.__init__` loads an ESMFold model of its own that M3a
never calls (see `backbone.framediff_generator`); the designs step never constructs a
`Sampler`, so that model does not exist in the refolding process. The dead load
itself is not removed by anything here -- only by modifying the snapshot, which this
project does not do, or by stubbing `esm.pretrained.esmfold_v1` around the `Sampler`
construction, which has to be validated on a GPU node. For a single-process
`step="all"` run the folder is built lazily instead, on its first call, so the real
ESMFold is not resident while backbones are being generated.

Nothing here claims anything about expression, presentation, or immunogenicity. The
report's counts and scRMSD summary say that designs refolded to the backbones they
were designed for and carry their epitope sequences verbatim, and nothing more.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from .backbone import BackboneGenerator, framediff_generator, generate_backbones
from .config import ScaffoldConfig
from .design import proteinmpnn_designer
from .export import export_patient_designs
from .fakes import fake_backbone_generator, fake_designer, fake_folder
from .layout import load_epitope_pool, plan_layout, top_epitopes
from .pipeline import run_scaffold_generation
from .preflight import run_preflight
from .provenance import freeze_scaffold_inputs
from .refold import esmfold_folder

RUN_SCHEMA_VERSION = "scaffold-run-v1"
BACKBONE_SCHEMA_VERSION = "scaffold-backbones-v1"

ADAPTER_MODES = ("fake", "real")
STEPS = ("all", "backbones", "designs")
_FREEZING_STEPS = ("all", "backbones")

# `REQUIRED_TOOL_VERSIONS` makes an esmfold entry mandatory, and ESMFold's version
# cannot be read without importing `esm`. This records what our own call site asks
# for (`refold.esmfold_folder` calls `esm.pretrained.esmfold_v1()`); it is not an
# introspected version, and a caller with better information should override it.
DEFAULT_TOOL_VERSIONS = {"esmfold": "esmfold_v1"}

# A builder thunk: called with no arguments, it constructs one GPU adapter. Keeping
# construction behind a thunk is what lets a step build only the adapters it needs.
AdapterBuilders = dict[str, Callable[[], Any]]


def _file_record(path: Path) -> dict[str, str]:
    """Hash a finalized output at its absolute path."""

    resolved = Path(path).resolve()
    return {"path": str(resolved), "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest()}


def _lazy(build: Callable[[], Any]) -> Callable[..., Any]:
    """Wrap an adapter so it is constructed on its first call, not up front."""

    built: list[Any] = []

    def call(*args: Any, **kwargs: Any) -> Any:
        if not built:
            built.append(build())
        return built[0](*args, **kwargs)

    return call


def _fake_builders() -> AdapterBuilders:
    """The synthetic stand-ins; no GPU, no vendored tools, no network."""

    return {
        "generator": lambda: fake_backbone_generator,
        "designer": lambda: fake_designer,
        "folder": lambda: fake_folder,
    }


def _real_builders(
    *,
    weights_path: Path | None = None,
    mpnn_dir: Path | None = None,
    cache_dir: Path | None = None,
    gpu_id: int | None = None,
    num_t: int = 500,
    mpnn_timeout: float | None = None,
) -> AdapterBuilders:
    """The vendored FrameDiff / ProteinMPNN / ESMFold adapters, behind thunks.

    Returning thunks rather than adapters is the point: no heavy dependency is
    imported until a step actually calls one, so this function is safe to reach on a
    laptop and a fake run never touches it at all.
    """

    return {
        "generator": lambda: framediff_generator(
            weights_path=weights_path, gpu_id=gpu_id, num_t=num_t
        ),
        "designer": lambda: proteinmpnn_designer(
            mpnn_dir=mpnn_dir,
            device=0 if gpu_id is None else gpu_id,
            timeout=mpnn_timeout,
        ),
        "folder": lambda: esmfold_folder(gpu_id=gpu_id, cache_dir=cache_dir),
    }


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


def _write_backbone_manifest(
    path: Path,
    patient_id: str,
    layout: dict[str, Any],
    config: ScaffoldConfig,
    pool_sha256: str,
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
                "sha256": hashlib.sha256(pdb_path.read_bytes()).hexdigest(),
            }
        )
    document = {
        "schema_version": BACKBONE_SCHEMA_VERSION,
        "patient_id": patient_id,
        "scaffold_length": layout["length"],
        "samples": len(rows),
        "backbone_seed": config.backbone_seed,
        "config": config.as_dict(),
        "pool_sha256": pool_sha256,
        # The designs step reuses this verbatim rather than re-freezing, so both
        # halves of the run carry one identical record of the pinned inputs.
        "provenance": provenance,
        "backbones": rows,
    }
    path.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return _file_record(path)


def _load_backbone_manifest(
    path: Path, patient_id: str, config: ScaffoldConfig, pool_sha256: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read a handoff manifest back, refusing any drift since it was written."""

    if not path.exists():
        raise RuntimeError(
            f"no backbone manifest at {path}; run the driver with step='backbones' "
            "for this patient first"
        )
    document = json.loads(path.read_text())
    found = document.get("schema_version")
    if found != BACKBONE_SCHEMA_VERSION:
        raise ValueError(
            f"backbone manifest schema_version {found!r} != expected "
            f"{BACKBONE_SCHEMA_VERSION!r}"
        )
    if document["patient_id"] != patient_id:
        raise ValueError(
            f"backbone manifest is for patient {document['patient_id']!r}, not {patient_id!r}"
        )
    # The two steps must describe the same run. The pool hash and the config are what
    # determine the layout and the sampling, so a change in either means these
    # backbones belong to a different run and the designs would be mislabelled.
    if document["pool_sha256"] != pool_sha256:
        raise ValueError(
            f"pool_sha256 {pool_sha256} does not match the backbone manifest's "
            f"{document['pool_sha256']}; the epitope pool changed after the backbones "
            "were generated, so re-run the backbones step"
        )
    if document["config"] != config.as_dict():
        raise ValueError(
            "config does not match the backbone manifest's config; the two steps of a "
            "run must use the same config, so re-run the backbones step"
        )
    backbones: list[dict[str, Any]] = []
    for row in document["backbones"]:
        pdb_path = path.parent / row["pdb"]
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
        backbones.append(
            {"backbone_id": row["backbone_id"], "pdb_text": data.decode()}
        )
    return document, backbones


def _replay_generator(backbones: list[dict[str, Any]]) -> BackboneGenerator:
    """A backbone generator that replays backbones already on disk.

    It satisfies `BackboneGenerator` exactly, so `run_scaffold_generation` needs no
    change to run on pre-generated backbones, and `generate_backbones` still checks
    the row count, the `pdb_text` key, and the residue count against the layout
    length -- which makes a manifest from a different layout fail loudly here rather
    than produce designs for the wrong scaffold.
    """

    def generate(length: int, samples: int, seed: int) -> list[dict[str, Any]]:
        return list(backbones)

    return generate


def format_run_report(report: dict[str, Any]) -> str:
    """Render a run report for an operator, leading with which adapters ran."""

    adapters = report["adapters"]
    marker = (
        "FAKE ADAPTERS - synthetic stand-ins, not a real run"
        if adapters["mode"] == "fake"
        else "real adapters"
    )
    lines = [f"scaffold run: {report['patient_id']} [{marker}] step={adapters['step']}"]
    totals = report["yield"]
    if totals is None:
        lines.append("designs: none (this step only generated backbones)")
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
    tool_versions: dict[str, str] | None = None,
    weights_path: Path | None = None,
    mpnn_dir: Path | None = None,
    cache_dir: Path | None = None,
    gpu_id: int | None = None,
    num_t: int = 500,
    mpnn_timeout: float | None = None,
    step_deadline: float | None = None,
    run_deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    skip_preflight: bool = False,
) -> dict[str, Any]:
    """Run one patient end to end and write the run report; return the report.

    `step` selects how much of the run this invocation does:

    - `"all"`: the whole funnel in one process, with the folder built lazily.
    - `"backbones"`: generate and freeze only, writing `<out_dir>/backbones/
      <patient>.backbones.json` and the backbone PDBs beside it. No designer or
      folder is built, so no ESMFold is loaded in this process.
    - `"designs"`: replay that manifest and design, refold, validate and export. No
      backbone generator is built, so the vendored sampler -- and the dead ESMFold it
      loads -- never exists in this process. `paths` and `versions` are not needed:
      the provenance frozen by the backbones step is reused verbatim.

    `paths` and `versions` pin the FrameDiff and ProteinMPNN inputs and are hashed by
    `freeze_scaffold_inputs`, so they must name files that exist; they are required
    for every step that freezes provenance. The driver never manufactures provenance,
    so a fake run records the genuine hashes of whatever files it was pointed at and
    `adapters.mode` in the report is what says the run used the synthetic adapters.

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
    pdb_dir = out_path / "pdb"
    log = _StepLog(clock, step_deadline, run_deadline)

    with log.step("load_pool"):
        patient_id, epitopes, pool_sha256 = load_epitope_pool(Path(pool_path))
    manifest_path = out_path / "backbones" / f"{patient_id}.backbones.json"

    preflight: dict[str, Any] = {"ran": False}
    if adapters == "real" and not skip_preflight:
        with log.step("preflight"):
            probe = run_preflight(
                Path(pool_path), weights_path=weights_path, mpnn_dir=mpnn_dir
            )
        # Refuse before a single adapter is built: a missing weights file or module
        # should cost a second, not the first GPU minutes of the run.
        if not probe.ok:
            raise RuntimeError(probe.format())
        preflight = {"ran": True, "ok": True, "passed_checks": len(probe.passed_checks)}

    builders = (
        _fake_builders()
        if adapters == "fake"
        else _real_builders(
            weights_path=weights_path,
            mpnn_dir=mpnn_dir,
            cache_dir=cache_dir,
            gpu_id=gpu_id,
            num_t=num_t,
            mpnn_timeout=mpnn_timeout,
        )
    )

    designs: list[dict[str, Any]] | None = None
    ledger: dict[str, Any] | None = None
    outputs: dict[str, Any] = {}

    if step == "backbones":
        with log.step("freeze_inputs"):
            provenance = freeze_scaffold_inputs(
                paths or {},
                versions or {},
                config,
                patient_id,
                pool_sha256,
                tool_versions or DEFAULT_TOOL_VERSIONS,
            )
        with log.step("generate_backbones"):
            # `plan_layout` is re-run here only to learn the scaffold length the
            # generator must produce. It is a pure function of (pool, config), both
            # of which the manifest pins, so the designs step recomputes the same
            # layout -- and `generate_backbones` rejects any backbone whose residue
            # count disagrees with it.
            layout = plan_layout(top_epitopes(epitopes, config.n_epitopes), config)
            backbones = generate_backbones(
                layout["length"],
                config.samples_per_length,
                config.backbone_seed,
                builders["generator"](),
            )
        with log.step("write_manifest"):
            outputs["backbone_manifest"] = _write_backbone_manifest(
                manifest_path,
                patient_id,
                layout,
                config,
                pool_sha256,
                provenance,
                backbones,
            )
    else:
        if step == "designs":
            with log.step("load_manifest"):
                manifest, backbones = _load_backbone_manifest(
                    manifest_path, patient_id, config, pool_sha256
                )
            provenance = manifest["provenance"]
            generator = _replay_generator(backbones)
        else:
            with log.step("freeze_inputs"):
                provenance = freeze_scaffold_inputs(
                    paths or {},
                    versions or {},
                    config,
                    patient_id,
                    pool_sha256,
                    tool_versions or DEFAULT_TOOL_VERSIONS,
                )
            generator = builders["generator"]()

        designer = builders["designer"]()
        # The folder alone is deferred: it is the adapter that loads a model at build
        # time, and nothing refolds until every backbone exists.
        folder = _lazy(builders["folder"])

        with log.step("scaffold_generation"):
            layout, designs, ledger = run_scaffold_generation(
                patient_id,
                epitopes,
                config,
                generator,
                designer,
                folder,
                provenance,
                pdb_dir=pdb_dir,
            )

        designs_path = out_path / f"{patient_id}.designs.json"
        with log.step("export"):
            export_patient_designs(designs_path, patient_id, designs, layout, provenance)
        outputs["designs_json"] = _file_record(designs_path)
        outputs["pdb_dir"] = str(pdb_dir.resolve())
        if step == "designs":
            outputs["backbone_manifest"] = _file_record(manifest_path)

    report: dict[str, Any] = {
        "schema_version": RUN_SCHEMA_VERSION,
        "patient_id": patient_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "adapters": {"mode": adapters, "step": step},
        "preflight": preflight,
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
        # The pipeline's ledger carries its own copy of the provenance; strip it so
        # the report records the pinned inputs exactly once.
        "ledger": (
            None
            if ledger is None
            else {key: value for key, value in ledger.items() if key != "provenance"}
        ),
        "provenance": provenance,
        "outputs": outputs,
    }
    report_name = (
        f"{patient_id}.backbones-run.json" if step == "backbones" else f"{patient_id}.run.json"
    )
    report_path = out_path / report_name
    report["outputs"]["run_report_path"] = str(report_path.resolve())
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False: every number here is finite by construction, so a NaN would be
    # a bug worth failing on rather than writing a literal a strict reader rejects.
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return report


__all__ = [
    "BACKBONE_SCHEMA_VERSION",
    "DEFAULT_TOOL_VERSIONS",
    "RUN_SCHEMA_VERSION",
    "format_run_report",
    "run_driver",
]
