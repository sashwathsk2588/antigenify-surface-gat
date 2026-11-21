"""Per-patient entrypoint for M4, driven from an M3a export file.

Adapters are built in their own step before any per-construct work, so a missing
or unloadable tool raises immediately instead of surfacing as a design outcome.
"""

from __future__ import annotations

import json
import os
import statistics
import uuid
from pathlib import Path
from typing import Any

from .config import NanoparticleConfig
from .export import export_patient_constructs
from .pipeline import run_nanoparticle_generation
from .provenance import freeze_nanoparticle_inputs
from .source import load_scaffold_export
from .subunit import LoadedSubunit

RUN_SCHEMA_VERSION = "nanoparticle-run-v1"
DEFAULT_TOOL_VERSIONS = {"esmfold": "esmfold_v1", "proteinmpnn": "vendored-snapshot"}


def _write_json(path: Path, document: dict[str, Any]) -> None:
    """Write atomically so an interrupted run cannot leave a torn file.

    The scratch name carries a pid and a uuid so two concurrent writers of the
    same path cannot interleave into one scratch file before the rename.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        scratch.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
        os.replace(scratch, path)
    except BaseException:
        scratch.unlink(missing_ok=True)
        raise


def _distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None, "mean": None}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "min": ordered[0],
        "median": statistics.median(ordered),
        "max": ordered[-1],
        "mean": statistics.fmean(ordered),
    }


def _fake_builders() -> dict[str, Any]:
    from .fakes import fake_construct_designer, fake_particle_folder

    return {
        "designer": lambda: fake_construct_designer,
        "folder": lambda: fake_particle_folder,
    }


def _real_builders(
    *,
    mpnn_dir: Path | None,
    cache_dir: Path | None,
    gpu_id: int | None,
    mpnn_timeout: float | None,
) -> dict[str, Any]:
    """Thunks only. Nothing heavy is imported until one is called."""

    def designer() -> Any:
        from ..scaffold.design import proteinmpnn_designer

        return proteinmpnn_designer(mpnn_dir=mpnn_dir, timeout=mpnn_timeout)

    def folder() -> Any:
        from ..scaffold.refold import esmfold_folder

        return esmfold_folder(cache_dir=cache_dir, gpu_id=gpu_id)

    return {"designer": designer, "folder": folder}


def run_nanoparticle_driver(
    *,
    export_path: Path,
    pdb_root: Path,
    out_dir: Path,
    subunit: LoadedSubunit,
    config: NanoparticleConfig,
    paths: dict[str, Path],
    versions: dict[str, str],
    adapters: str = "fake",
    tool_versions: dict[str, str] | None = None,
    mpnn_dir: Path | None = None,
    cache_dir: Path | None = None,
    gpu_id: int | None = None,
    mpnn_timeout: float | None = None,
    skip_preflight: bool = False,
) -> dict[str, Any]:
    """Run one patient end to end and return the run report it writes."""

    if adapters not in ("fake", "real"):
        raise ValueError(f"adapters must be 'fake' or 'real', got {adapters!r}")
    if "subunit_structure" not in paths:
        raise ValueError(
            "paths must include 'subunit_structure' so the subunit coordinates "
            "are hashed into provenance"
        )

    preflight_record: dict[str, Any] = {"ran": False, "skipped": False}
    if adapters == "real":
        if skip_preflight:
            preflight_record = {"ran": False, "skipped": True}
        else:
            from ..scaffold.preflight import run_preflight

            probe = run_preflight(
                mpnn_dir=mpnn_dir, subunit_path=paths["subunit_structure"]
            )
            preflight_record = {
                "ran": True,
                "skipped": False,
                "ok": probe.ok,
                "passed_checks": len(probe.passed_checks),
            }
            if not probe.ok:
                raise RuntimeError(
                    "preflight is not satisfied, so the real adapters were not "
                    f"built:\n{probe.format()}"
                )

    source = load_scaffold_export(export_path, pdb_root, config)
    frozen = freeze_nanoparticle_inputs(
        paths, versions, config, source["patient_id"], source["export_sha256"],
        source["pool_sha256"] or "0" * 64,
        tool_versions or DEFAULT_TOOL_VERSIONS,
    )

    builders = (
        _fake_builders()
        if adapters == "fake"
        else _real_builders(
            mpnn_dir=mpnn_dir, cache_dir=cache_dir, gpu_id=gpu_id,
            mpnn_timeout=mpnn_timeout,
        )
    )
    designer = builders["designer"]()
    folder = builders["folder"]()

    constructs, ledger = run_nanoparticle_generation(
        source, subunit, config, designer, folder, frozen
    )

    out = Path(out_dir)
    constructs_path = out / f"{source['patient_id']}.constructs.json"
    export_patient_constructs(
        constructs_path, source["patient_id"], constructs, source["layout"], frozen
    )

    accepted = sum(1 for c in constructs if c["accepted"])
    report = {
        "schema_version": RUN_SCHEMA_VERSION,
        "patient_id": source["patient_id"],
        "adapters": {"mode": adapters},
        "preflight": preflight_record,
        "yield": {
            "constructs_total": len(constructs),
            "constructs_accepted": accepted,
            # None, not 0.0: with no constructs there is no rate to report.
            "acceptance_rate": (accepted / len(constructs)) if constructs else None,
        },
        "scrmsd": {
            "scaffold_scrmsd": _distribution(
                [c["scaffold_scrmsd"] for c in constructs
                 if c.get("scaffold_scrmsd") is not None]
            ),
            "subunit_scrmsd": _distribution(
                [c["subunit_scrmsd"] for c in constructs
                 if c.get("subunit_scrmsd") is not None]
            ),
            "scaffold_threshold": config.scaffold_scrmsd_threshold,
            "subunit_threshold": config.subunit_scrmsd_threshold,
        },
        "ledger": {k: v for k, v in ledger.items() if k != "provenance"},
        "provenance": frozen,
        "outputs": {"constructs_json": str(constructs_path)},
    }
    _write_json(out / f"{source['patient_id']}.run.json", report)
    return report


__all__ = ["DEFAULT_TOOL_VERSIONS", "RUN_SCHEMA_VERSION", "run_nanoparticle_driver"]
