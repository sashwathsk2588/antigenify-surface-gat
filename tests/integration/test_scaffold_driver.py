"""Per-patient driver: load -> freeze -> run -> export, with the fake adapters.

Every test here is GPU-free. Adapters are injected through the public
`builders` argument rather than by patching module internals; the real builders
are only ever asked for paths that do not exist, so no heavy dependency is
imported. The real-adapter path proper is exercised by the gated test at the
bottom, which fails loudly rather than skipping once RUN_SCAFFOLD=1 says the
stack was requested.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from antigenify_surface.neoantigen.export import SCHEMA_VERSION as NEO_SCHEMA_VERSION
from antigenify_surface.scaffold import driver as driver_module
from antigenify_surface.scaffold.config import ScaffoldConfig
from antigenify_surface.scaffold.driver import (
    BACKBONE_SCHEMA_VERSION,
    RUN_SCHEMA_VERSION,
    AdapterBuilders,
    format_run_report,
    run_driver,
)
from antigenify_surface.scaffold.fakes import (
    fake_backbone_generator,
    fake_backbone_pdb,
    fake_designer,
    fake_folder,
)
from antigenify_surface.scaffold.preflight import Finding, PreflightReport


def epitope(sequence, rank):
    return {"patient_id": "P1", "sequence": sequence, "length": len(sequence), "start": 0,
            "gene": "G", "transcript": "T", "protein_position": 5, "hgvsp": "p.A5W",
            "vaf": 0.5, "best_allele": "HLA-A*02:01", "score": 0.9, "rank": rank,
            "wt_sequence": "A" * len(sequence), "wt_rank": rank + 2.0, "agretopicity": 2.0}


def pool():
    return [epitope("WCDEFGHIK", 0.1), epitope("YLMNPQRST", 0.2), epitope("FVWYACDEG", 0.9)]


def write_pool(path, epitopes=None, patient_id="P1"):
    document = {
        "schema_version": NEO_SCHEMA_VERSION,
        "patient_id": patient_id,
        "epitopes": pool() if epitopes is None else epitopes,
    }
    path.write_text(json.dumps(document))
    return path


def small_config(**overrides):
    defaults = dict(n_epitopes=2, flank="AAY", body_per_epitope=25,
                    samples_per_length=2, seq_per_sample=3, scrmsd_threshold=2.0)
    return ScaffoldConfig(**{**defaults, **overrides})


VERSIONS = {"framediff_weights": "stand-in", "proteinmpnn_weights": "stand-in"}


def fake_builders(generator=None, designer=None, folder=None):
    """Inject the synthetic adapters through the driver's public seam."""

    return AdapterBuilders(
        generator=generator or (lambda: fake_backbone_generator),
        designer=designer or (lambda: fake_designer),
        folder=folder or (lambda: fake_folder),
    )


def stand_in_paths(tmp_path):
    """Two real files for `freeze_scaffold_inputs` to hash.

    The driver never manufactures provenance, so even a fake run records genuine
    hashes of whatever files it was pointed at; `adapters.mode` is what says the
    run used the synthetic adapters.
    """

    directory = tmp_path / "stand_in"
    directory.mkdir(parents=True, exist_ok=True)
    framediff = directory / "best_weights.pth"
    mpnn = directory / "v_48_020.pt"
    # Written once and left alone afterwards, so a test that tampers with one
    # between two steps is not quietly undone by the next call.
    for path, content in ((framediff, b"stand-in framediff"), (mpnn, b"stand-in mpnn")):
        if not path.exists():
            path.write_bytes(content)
    return {"framediff_weights": framediff, "proteinmpnn_weights": mpnn}


def fake_run(tmp_path, out_name="out", **overrides):
    out_dir = tmp_path / out_name
    arguments = dict(
        pool_path=write_pool(tmp_path / f"{out_name}-pool.json"),
        out_dir=out_dir,
        config=small_config(),
        paths=stand_in_paths(tmp_path),
        versions=VERSIONS,
        builders=fake_builders(),
    )
    arguments.update(overrides)
    return run_driver(**arguments)


def manifest_path(tmp_path, out_name="out"):
    return tmp_path / out_name / "backbones" / "P1.backbones.json"


def edit_manifest(tmp_path, out_name="out", **changes):
    path = manifest_path(tmp_path, out_name)
    document = json.loads(path.read_text())
    document.update(changes)
    path.write_text(json.dumps(document))
    return path


def advancing_clock(delta):
    """A clock that jumps `delta` seconds on every read."""

    state = {"now": 0.0}

    def clock():
        now = state["now"]
        state["now"] = now + delta
        return now

    return clock


def ok_preflight(*args, **kwargs):
    return PreflightReport(passed_checks=("gpu",), findings=())


def failing_preflight(*args, **kwargs):
    return PreflightReport(
        passed_checks=(),
        findings=(Finding("gpu", "no CUDA GPU is visible to this process", "use a GPU node"),),
    )


def truncating_folder(sequence):
    """Refold one residue short, so `refold` rejects every design it folds."""

    return {"pdb_text": fake_backbone_pdb(len(sequence) - 1), "plddt": 85.0}


def flaky_folder(fail_first):
    """A folder whose first `fail_first` refolds are degenerate and the rest fine."""

    state = {"calls": 0}

    def fold(sequence):
        state["calls"] += 1
        if state["calls"] <= fail_first:
            return truncating_folder(sequence)
        return fake_folder(sequence)

    return fold


# --------------------------------------------------------------------------- run


def test_a_fake_run_completes_and_writes_the_run_report(tmp_path):
    report = fake_run(tmp_path)

    run_report = json.loads((tmp_path / "out" / "P1.run.json").read_text())
    assert run_report == report
    assert report["schema_version"] == RUN_SCHEMA_VERSION
    assert report["status"] == "ok"
    assert report["error"] is None
    assert report["patient_id"] == "P1"
    assert report["adapters"] == {"mode": "fake", "step": "all"}
    assert report["preflight"] == {"ran": False}
    assert report["yield"] == {
        "designs_total": 6,
        "designs_accepted": 6,
        "acceptance_rate": 1.0,
    }
    assert report["scrmsd"]["n_scored"] == 6
    assert report["scrmsd"]["n_unscored"] == 0
    assert report["scrmsd"]["threshold"] == 2.0
    assert report["scrmsd"]["n_at_or_below_threshold"] == 6
    assert report["refold_errors"] == []
    assert report["ledger"]["sequences_designed"] == 6
    # The ledger's own provenance copy is stripped: the report carries it once.
    assert "provenance" not in report["ledger"]
    assert report["provenance"]["epitope_pool"]["patient_id"] == "P1"
    assert [record["name"] for record in report["steps"]] == [
        "load_pool", "freeze_inputs", "build_designer", "generate_backbones",
        "build_folder", "scaffold_generation", "export",
    ]
    assert all(record["status"] == "ok" for record in report["steps"])
    assert all(record["wall_seconds"] >= 0 for record in report["steps"])


def test_the_report_records_the_run_shaping_knobs(tmp_path):
    report = fake_run(tmp_path, num_t=120, gpu_id=3, mpnn_timeout=900.0,
                      cache_dir=tmp_path / "hub")

    assert report["runtime"] == {
        "num_t": 120,
        "gpu_id": 3,
        "cache_dir": str(tmp_path / "hub"),
        "mpnn_timeout": 900.0,
    }


def test_the_report_records_the_code_version(tmp_path):
    report = fake_run(tmp_path)

    assert set(report["code_version"]) == {"package_version", "git_sha"}


def test_the_exported_designs_are_hashed_in_the_report(tmp_path):
    report = fake_run(tmp_path)

    designs_path = tmp_path / "out" / "P1.designs.json"
    recorded = report["outputs"]["designs_json"]
    assert recorded["path"] == str(designs_path.resolve())
    assert recorded["sha256"] == hashlib.sha256(designs_path.read_bytes()).hexdigest()
    data = json.loads(designs_path.read_text())
    assert data["patient_id"] == "P1"
    assert data["design_count"] == 6


# ------------------------------------------------------------------ the handoff


def test_the_backbones_step_writes_a_versioned_manifest_and_no_designs(tmp_path):
    report = fake_run(tmp_path, step="backbones")

    manifest = json.loads(manifest_path(tmp_path).read_text())
    assert manifest["schema_version"] == BACKBONE_SCHEMA_VERSION
    assert manifest["patient_id"] == "P1"
    assert manifest["scaffold_length"] == 100
    assert manifest["samples"] == 2
    assert manifest["num_t"] == driver_module.DEFAULT_NUM_T
    assert manifest["config"] == small_config().as_dict()
    assert manifest["code_version"] == report["code_version"]
    assert len(manifest["backbones"]) == 2
    for row in manifest["backbones"]:
        pdb_path = manifest_path(tmp_path).parent / row["pdb"]
        assert row["sha256"] == hashlib.sha256(pdb_path.read_bytes()).hexdigest()
    assert report["adapters"]["step"] == "backbones"
    assert report["yield"] is None
    assert report["scrmsd"] is None
    assert report["ledger"] is None
    assert not (tmp_path / "out" / "P1.designs.json").exists()


def test_the_two_step_run_produces_the_same_designs_as_one_step(tmp_path):
    fake_run(tmp_path, out_name="one")
    fake_run(tmp_path, out_name="two", step="backbones")
    fake_run(tmp_path, out_name="two", step="designs")

    one = json.loads((tmp_path / "one" / "P1.designs.json").read_text())
    two = json.loads((tmp_path / "two" / "P1.designs.json").read_text())
    assert two["designs"] == one["designs"]
    assert two["accepted_count"] == one["accepted_count"]


def test_the_designs_step_reuses_the_provenance_frozen_by_the_backbones_step(tmp_path):
    first = fake_run(tmp_path, step="backbones")
    second = fake_run(tmp_path, step="designs")

    assert second["provenance"] == first["provenance"]
    exported = json.loads((tmp_path / "out" / "P1.designs.json").read_text())
    assert exported["provenance"] == first["provenance"]


def test_the_designs_step_reports_the_backbone_steps_num_t(tmp_path):
    fake_run(tmp_path, step="backbones", num_t=77)

    report = fake_run(tmp_path, step="designs")

    assert report["runtime"]["num_t"] == 77


def test_the_designs_step_refuses_a_num_t_that_contradicts_the_manifest(tmp_path):
    fake_run(tmp_path, step="backbones", num_t=77)

    with pytest.raises(ValueError, match="num_t"):
        fake_run(tmp_path, step="designs", num_t=500)


# ------------------------------------------------------------- refusing drift


def test_a_changed_config_between_steps_is_refused(tmp_path):
    fake_run(tmp_path, step="backbones")

    with pytest.raises(ValueError, match="config"):
        fake_run(tmp_path, step="designs", config=small_config(seq_per_sample=4))


def test_a_changed_pool_between_steps_is_refused(tmp_path):
    fake_run(tmp_path, step="backbones")
    # The top two epitopes are untouched, so the layout is identical and only the
    # pool's hash moves: exactly the drift the recorded sha256 exists to catch.
    changed = write_pool(
        tmp_path / "changed-pool.json", epitopes=pool() + [epitope("CCCCCCCCC", 5.0)]
    )

    with pytest.raises(ValueError, match="pool_sha256"):
        fake_run(tmp_path, step="designs", pool_path=changed)


def test_a_changed_code_version_between_steps_is_refused(tmp_path):
    fake_run(tmp_path, step="backbones")
    edit_manifest(tmp_path, code_version={"package_version": "0.0.1", "git_sha": "deadbeef"})

    with pytest.raises(ValueError, match="code version"):
        fake_run(tmp_path, step="designs")


def test_a_changed_code_version_can_be_overridden_deliberately(tmp_path):
    fake_run(tmp_path, step="backbones")
    edit_manifest(tmp_path, code_version={"package_version": "0.0.1", "git_sha": "deadbeef"})

    report = fake_run(tmp_path, step="designs", allow_code_version_mismatch=True)

    assert report["ledger"]["designs_accepted"] == 6


def test_the_backbones_manifest_records_which_adapters_made_it(tmp_path):
    fake_run(tmp_path, step="backbones")

    assert json.loads(manifest_path(tmp_path).read_text())["adapter_mode"] == "fake"


def test_synthetic_backbones_cannot_be_consumed_by_a_real_designs_step(tmp_path):
    # A leftover smoke-test manifest in out/ must not be scored by a run labelled real.
    fake_run(tmp_path, step="backbones", adapters="fake")

    with pytest.raises(ValueError, match="'real' adapters.*'fake' adapters"):
        fake_run(tmp_path, step="designs", adapters="real", skip_preflight=True)
    run_report = json.loads((tmp_path / "out" / "P1.run.json").read_text())
    assert run_report["status"] == "failed"
    assert run_report["yield"] is None  # nothing was designed or scored


def test_real_backbones_cannot_be_consumed_by_a_fake_designs_step(tmp_path):
    fake_run(tmp_path, step="backbones", adapters="real", skip_preflight=True)

    with pytest.raises(ValueError, match="'fake' adapters.*'real' adapters"):
        fake_run(tmp_path, step="designs", adapters="fake")


def test_matching_adapter_modes_hand_off_normally(tmp_path):
    fake_run(tmp_path, step="backbones", adapters="real", skip_preflight=True)

    report = fake_run(tmp_path, step="designs", adapters="real", skip_preflight=True)

    assert report["status"] == "ok"


def test_a_manifest_without_an_adapter_mode_is_refused_by_name(tmp_path):
    fake_run(tmp_path, step="backbones")
    document = json.loads(manifest_path(tmp_path).read_text())
    del document["adapter_mode"]
    manifest_path(tmp_path).write_text(json.dumps(document))

    with pytest.raises(RuntimeError, match="adapter_mode"):
        fake_run(tmp_path, step="designs")


def test_a_changed_pinned_input_is_refused_before_the_designs_step_runs(tmp_path):
    fake_run(tmp_path, step="backbones")
    # The designs step is the one that actually runs ProteinMPNN, so it re-hashes
    # what the backbones step pinned rather than trusting the recorded digest.
    (tmp_path / "stand_in" / "v_48_020.pt").write_bytes(b"a different checkpoint")

    with pytest.raises(ValueError, match="proteinmpnn_weights"):
        fake_run(tmp_path, step="designs")


def test_a_backbone_changed_on_disk_is_refused(tmp_path):
    fake_run(tmp_path, step="backbones")
    backbone = next((manifest_path(tmp_path).parent / "P1").glob("*.pdb"))
    backbone.write_text(fake_backbone_pdb(100, jitter=1.0))

    with pytest.raises(ValueError, match="changed on disk"):
        fake_run(tmp_path, step="designs")


def test_a_missing_backbone_file_is_refused(tmp_path):
    fake_run(tmp_path, step="backbones")
    next((manifest_path(tmp_path).parent / "P1").glob("*.pdb")).unlink()

    with pytest.raises(RuntimeError, match="is missing"):
        fake_run(tmp_path, step="designs")


def test_a_backbone_path_outside_the_manifest_directory_is_refused(tmp_path):
    fake_run(tmp_path, step="backbones")
    document = json.loads(manifest_path(tmp_path).read_text())
    document["backbones"][0]["pdb"] = "../../escape.pdb"
    manifest_path(tmp_path).write_text(json.dumps(document))

    with pytest.raises(ValueError, match="outside"):
        fake_run(tmp_path, step="designs")


def test_a_manifest_with_the_wrong_schema_version_is_refused(tmp_path):
    fake_run(tmp_path, step="backbones")
    edit_manifest(tmp_path, schema_version="scaffold-backbones-v0")

    with pytest.raises(ValueError, match="schema_version"):
        fake_run(tmp_path, step="designs")


def test_a_manifest_for_another_patient_is_refused(tmp_path):
    # Defence in depth: the manifest's filename is derived from the patient id, so
    # a mismatch is unreachable through `run_driver` and only a hand-edited or
    # hand-copied manifest can produce one.
    fake_run(tmp_path, step="backbones")
    edit_manifest(tmp_path, patient_id="P2")

    with pytest.raises(ValueError, match="P2"):
        fake_run(tmp_path, step="designs")


def test_a_manifest_with_the_wrong_number_of_backbones_is_refused(tmp_path):
    fake_run(tmp_path, step="backbones")
    edit_manifest(tmp_path, backbones=[], samples=0)

    with pytest.raises(ValueError, match="manifest lists 0 backbones"):
        fake_run(tmp_path, step="designs")


def test_a_crash_part_way_through_a_write_leaves_the_previous_file_intact(
    tmp_path, monkeypatch
):
    # The handoff manifest is read by a second process, so a half-written one is
    # the single failure that would be read as data rather than as an error.
    path = tmp_path / "doc.json"
    driver_module._write_json(path, {"generation": 1})
    real_write_text = Path.write_text

    def torn_write(self, text, *args, **kwargs):
        real_write_text(self, text[: len(text) // 2])
        raise OSError("no space left on device")

    monkeypatch.setattr(Path, "write_text", torn_write)

    with pytest.raises(OSError):
        driver_module._write_json(path, {"generation": 2})

    monkeypatch.undo()
    assert json.loads(path.read_text()) == {"generation": 1}


def test_a_torn_manifest_names_the_file_and_the_fix(tmp_path):
    fake_run(tmp_path, step="backbones")
    path = manifest_path(tmp_path)
    path.write_text(path.read_text()[:120])

    with pytest.raises(RuntimeError, match="backbones step"):
        fake_run(tmp_path, step="designs")


def test_a_manifest_missing_a_required_key_names_the_key_and_the_file(tmp_path):
    fake_run(tmp_path, step="backbones")
    document = json.loads(manifest_path(tmp_path).read_text())
    del document["pool_sha256"]
    manifest_path(tmp_path).write_text(json.dumps(document))

    with pytest.raises(RuntimeError, match="pool_sha256"):
        fake_run(tmp_path, step="designs")


def test_the_designs_step_refuses_a_missing_manifest(tmp_path):
    with pytest.raises(RuntimeError, match="backbone manifest"):
        fake_run(tmp_path, step="designs")


# ------------------------------------------------------- which adapters are built


def test_the_designs_step_builds_no_backbone_generator(tmp_path):
    fake_run(tmp_path, step="backbones")

    def no_generator():
        raise AssertionError("the designs step must not build a backbone generator")

    report = fake_run(
        tmp_path, step="designs", builders=fake_builders(generator=no_generator)
    )

    assert report["ledger"]["backbones_generated"] == 2


def test_the_backbones_step_builds_no_designer_and_no_folder(tmp_path):
    # The central claim of the two-step split: nothing that loads ESMFold is
    # constructed in the process that holds the FrameDiff sampler.
    def forbidden(name):
        def build():
            raise AssertionError(f"the backbones step must not build a {name}")

        return build

    report = fake_run(
        tmp_path,
        step="backbones",
        builders=fake_builders(designer=forbidden("designer"), folder=forbidden("folder")),
    )

    assert report["outputs"]["backbone_manifest"]["sha256"]


def test_the_folder_is_not_built_until_the_last_backbone_is_generated(tmp_path):
    events = []

    def recording_generator(length, samples, seed):
        events.append("generate")
        return fake_backbone_generator(length, samples, seed)

    def build_folder():
        events.append("build_folder")

        def fold(sequence):
            events.append("fold")
            return fake_folder(sequence)

        return fold

    fake_run(
        tmp_path,
        builders=fake_builders(generator=lambda: recording_generator, folder=build_folder),
    )

    assert events[0] == "generate"
    assert events[1] == "build_folder"
    assert events.count("build_folder") == 1
    assert events.index("build_folder") > max(
        index for index, name in enumerate(events) if name == "generate"
    )


def test_the_designer_is_built_before_any_backbone_is_generated(tmp_path):
    # The designer loads no model, so building it first makes a mis-staged
    # ProteinMPNN cost nothing; the folder (the ESMFold load) still comes last.
    events = []

    def recording_generator(length, samples, seed):
        events.append("generate")
        return fake_backbone_generator(length, samples, seed)

    def build_designer():
        events.append("build_designer")
        return fake_designer

    def build_folder():
        events.append("build_folder")
        return fake_folder

    fake_run(
        tmp_path,
        builders=fake_builders(
            generator=lambda: recording_generator, designer=build_designer, folder=build_folder
        ),
    )

    assert events == ["build_designer", "generate", "build_folder"]


def test_a_designer_that_cannot_be_built_fails_before_any_backbone_is_generated(tmp_path):
    def build_generator():
        raise AssertionError("a mis-staged designer must fail before generation starts")

    def build_designer():
        raise RuntimeError("ProteinMPNN is not staged here")

    with pytest.raises(RuntimeError, match="not staged"):
        fake_run(
            tmp_path,
            builders=fake_builders(generator=build_generator, designer=build_designer),
        )


def test_a_folder_that_cannot_be_built_fails_the_run_not_every_design(tmp_path):
    # The failure mode this guards: fair-esm missing, a blocked hub download or a
    # CUDA OOM at model load must not be recorded as six undesignable designs.
    def build_folder():
        raise RuntimeError("fair-esm and torch are required for ESMFold refolding")

    with pytest.raises(RuntimeError, match="fair-esm"):
        fake_run(tmp_path, builders=fake_builders(folder=build_folder))

    assert not (tmp_path / "out" / "P1.designs.json").exists()


def test_every_refold_failing_is_an_environment_failure_not_a_null_result(tmp_path):
    with pytest.raises(RuntimeError, match="not a designability outcome"):
        fake_run(tmp_path, builders=fake_builders(folder=lambda: truncating_folder))

    failed = json.loads((tmp_path / "out" / "P1.run.json").read_text())
    assert failed["status"] == "failed"
    assert "designability" in failed["error"]["message"]


def test_partial_refold_failures_are_summarised_in_the_report(tmp_path):
    report = fake_run(tmp_path, builders=fake_builders(folder=lambda: flaky_folder(2)))

    assert report["ledger"]["refold_failures"] == 2
    assert report["scrmsd"]["n_scored"] == 4
    assert report["scrmsd"]["n_unscored"] == 2
    assert [row["count"] for row in report["refold_errors"]] == [2]
    assert "99 residues" in report["refold_errors"][0]["error"]


def test_the_scrmsd_summary_is_null_when_nothing_was_scored():
    # Unreachable through `run_driver`, which refuses a run where every refold
    # failed, so the empty case is pinned on the summary itself.
    summary = driver_module._scrmsd_summary([], 2.0)

    assert summary["n_scored"] == 0
    assert summary["median"] is None
    assert summary["min"] is None
    assert summary["max"] is None
    assert summary["n_at_or_below_threshold"] == 0


# ------------------------------------------------------------- budgets and clocks


def test_a_run_deadline_aborts_before_the_next_step(tmp_path):
    with pytest.raises(RuntimeError, match="run deadline"):
        fake_run(tmp_path, run_deadline=15.0, clock=advancing_clock(10.0))

    # Aborted at a boundary, so the step that was running finished and the run
    # never reached its export.
    assert not (tmp_path / "out" / "P1.designs.json").exists()


def test_a_step_that_overran_its_budget_aborts_before_the_next_step(tmp_path):
    with pytest.raises(RuntimeError, match="load_pool"):
        fake_run(tmp_path, step_deadline=5.0, clock=advancing_clock(10.0))


def test_the_report_records_the_deadlines_and_any_overrun(tmp_path):
    report = fake_run(tmp_path, step_deadline=1000.0, run_deadline=2000.0)

    assert report["deadlines"] == {
        "step_deadline": 1000.0,
        "run_deadline": 2000.0,
        "overran": [],
    }


@pytest.mark.parametrize("budget", ["step_deadline", "run_deadline"])
def test_a_non_positive_budget_is_refused(tmp_path, budget):
    with pytest.raises(ValueError, match=budget):
        fake_run(tmp_path, **{budget: 0.0})


def test_a_step_that_overruns_as_the_last_step_is_recorded_not_aborted():
    # Documented behaviour: a budget is checked before the *next* step, so the last
    # step of a run can only be reported as over budget, never stopped.
    log = driver_module._StepLog(advancing_clock(10.0), 5.0, None)

    with log.step("only"):
        pass

    assert log.overran == ["only"]
    assert log.records == [{"name": "only", "wall_seconds": 10.0, "status": "ok"}]


def test_an_overrun_of_the_last_step_reaches_the_written_report(tmp_path):
    # Wiring test: `_StepLog.overran` -> the report dict -> the file on disk -> the
    # rendering. Only a run's *last* step can overrun and still produce a report (any
    # earlier overrun aborts at the next boundary), so the jump is the final clock read,
    # which is the end of the export step.
    counted = []
    fake_run(tmp_path, "counted", clock=lambda: counted.append(None) or 0.0)
    total_reads = len(counted)
    reads = 0

    def jump_on_the_last_read():
        nonlocal reads
        reads += 1
        return 100.0 if reads == total_reads else 0.0

    fake_run(tmp_path, "scripted", step_deadline=5.0, clock=jump_on_the_last_read)

    written = json.loads((tmp_path / "scripted" / "P1.run.json").read_text())
    assert written["deadlines"]["overran"] == ["export"]
    assert "over budget: export" in format_run_report(written)


def test_a_failed_run_leaves_a_report_with_its_partial_timings(tmp_path):
    def build_designer():
        raise RuntimeError("ProteinMPNN is not staged here")

    with pytest.raises(RuntimeError, match="not staged"):
        fake_run(tmp_path, builders=fake_builders(designer=build_designer))

    report = json.loads((tmp_path / "out" / "P1.run.json").read_text())
    assert report["status"] == "failed"
    assert report["error"]["type"] == "RuntimeError"
    assert "not staged" in report["error"]["message"]
    # The designer is built before generation, so a mis-staged one leaves no
    # generate_backbones step behind it: nothing GPU-expensive had been done.
    assert [record["name"] for record in report["steps"]] == [
        "load_pool", "freeze_inputs",
    ]


# -------------------------------------------------------------- adapter selection


def test_the_real_builders_are_lazy_and_name_the_missing_tool(tmp_path):
    builders = driver_module._real_builders(
        weights_path=tmp_path / "missing.pth", mpnn_dir=tmp_path / "missing"
    )

    for name in ("generator", "designer"):
        with pytest.raises(RuntimeError, match="vendored tool path not found"):
            getattr(builders, name)()
    # The folder thunk is left uncalled on purpose: here it would raise the
    # fair-esm message, but on a node that has fair-esm it would start loading a
    # model, and this test must not depend on which machine it runs on.
    #
    # The "imports no esm" half of this guarantee lives in
    # test_no_esm_import_in_a_fresh_interpreter below, not here: `sys.modules` is
    # process-global, so an armed RUN_SCAFFOLD=1 gated test in the same session
    # imports `esm` legitimately (runbook 6) and an in-process assertion fails
    # with nothing wrong in the code under test. That is what happened on the
    # 2026-11-20 pod run.


def test_the_real_flag_selects_the_real_builders(tmp_path):
    # No injection and no patching: asking for real adapters against paths that do
    # not exist must fail in the vendored builder, which only the real path reaches.
    with pytest.raises(RuntimeError, match="vendored tool path not found"):
        fake_run(
            tmp_path,
            adapters="real",
            skip_preflight=True,
            builders=None,
            weights_path=tmp_path / "missing.pth",
            mpnn_dir=tmp_path / "missing",
        )


def test_no_esm_import_in_a_fresh_interpreter(tmp_path):
    # The package's GPU-free guarantee for this module: neither building the real
    # adapters nor running a whole fake run may import `esm`.
    #
    # Checked in a fresh interpreter, mirroring
    # test_scaffold_preflight.test_probing_does_not_import_the_heavy_tools
    # (runbook 8.3). In-process this cannot be asserted honestly: `sys.modules` is
    # process-global, and an armed RUN_SCAFFOLD=1 gated test in the same pytest
    # session imports `esm` for real, which made the old in-process assertions
    # fail on the 2026-11-20 pod run while the code was behaving correctly. A
    # subprocess has no such history, so `not in sys.modules` means what it says.
    #
    # Only `esm` is checked: hydra-core registers a pytest11 plugin that imports
    # omegaconf into every pytest session, so omegaconf's presence says nothing
    # about this code and asserting on it would be a false guarantee.
    root = Path(__file__).resolve().parents[2]
    # Loaded by path, not imported: tests/integration is not a package, so
    # `import tests.integration...` does not resolve.
    script = (
        "import importlib.util, json, sys\n"
        f"spec = importlib.util.spec_from_file_location('t', {str(Path(__file__).resolve())!r})\n"
        "t = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(t)\n"
        "import pathlib\n"
        f"work = pathlib.Path({str(tmp_path)!r})\n"
        "from antigenify_surface.scaffold import driver as d\n"
        "builders = d._real_builders("
        "weights_path=work / 'missing.pth', mpnn_dir=work / 'missing')\n"
        "for name in ('generator', 'designer'):\n"
        "    try:\n"
        "        getattr(builders, name)()\n"
        "    except RuntimeError:\n"
        "        pass\n"
        "after_builders = 'esm' in sys.modules\n"
        "t.fake_run(work)\n"
        "after_fake_run = 'esm' in sys.modules\n"
        "print(json.dumps([after_builders, after_fake_run]))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=120
    )

    assert result.returncode == 0, result.stderr
    after_builders, after_fake_run = json.loads(result.stdout.strip().splitlines()[-1])
    assert after_builders is False, "building the real adapters imported esm"
    assert after_fake_run is False, "a fake run imported esm"


def test_preflight_refuses_a_real_run_before_any_adapter_is_built(tmp_path, monkeypatch):
    monkeypatch.setattr(driver_module, "run_preflight", failing_preflight)

    def forbidden():
        raise AssertionError("no adapter may be built when preflight has failed")

    with pytest.raises(RuntimeError, match="preflight: NOT ready"):
        fake_run(
            tmp_path,
            adapters="real",
            builders=fake_builders(generator=forbidden, designer=forbidden, folder=forbidden),
        )


def test_a_passing_preflight_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(driver_module, "run_preflight", ok_preflight)

    report = fake_run(tmp_path, adapters="real")

    assert report["adapters"]["mode"] == "real"
    assert report["preflight"] == {"ran": True, "ok": True, "passed_checks": 1}


def test_skip_preflight_is_distinguishable_from_a_fake_run(tmp_path, monkeypatch):
    def no_preflight(*args, **kwargs):
        raise AssertionError("preflight must not run when it is skipped")

    monkeypatch.setattr(driver_module, "run_preflight", no_preflight)

    report = fake_run(tmp_path, adapters="real", skip_preflight=True)

    assert report["preflight"] == {"ran": False, "skipped": True}


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"adapters": "maybe"}, "adapters"),
        ({"step": "sideways"}, "step"),
    ],
)
def test_an_unknown_mode_or_step_is_refused(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        fake_run(tmp_path, **overrides)


@pytest.mark.parametrize("step", ["all", "backbones"])
def test_a_step_that_freezes_provenance_requires_the_pinned_paths(tmp_path, step):
    with pytest.raises(ValueError, match="paths"):
        fake_run(tmp_path, step=step, paths=None)


def test_the_designs_step_does_not_need_the_pinned_paths(tmp_path):
    fake_run(tmp_path, step="backbones")

    report = fake_run(tmp_path, step="designs", paths=None, versions=None)

    assert report["ledger"]["designs_accepted"] == 6


# ----------------------------------------------------------------- the rendering


def test_the_report_names_the_fake_adapters_prominently(tmp_path):
    report = fake_run(tmp_path)

    rendered = format_run_report(report)
    assert "FAKE ADAPTERS" in rendered
    assert rendered.splitlines()[0].startswith("scaffold run: P1")


def test_the_rendering_of_a_backbones_only_run_says_there_are_no_designs(tmp_path):
    rendered = format_run_report(fake_run(tmp_path, step="backbones"))

    assert "designs: none" in rendered


def test_the_rendering_names_a_step_that_went_over_budget(tmp_path):
    report = fake_run(tmp_path)
    # Only a run's *last* step can overrun and still produce a report: any earlier
    # overrun aborts at the next boundary, which is what the budget is for.
    report["deadlines"]["overran"] = ["export"]

    assert "over budget: export" in format_run_report(report)


def test_the_rendering_of_a_failed_run_says_so(tmp_path):
    def build_designer():
        raise RuntimeError("ProteinMPNN is not staged here")

    with pytest.raises(RuntimeError):
        fake_run(tmp_path, builders=fake_builders(designer=build_designer))

    report = json.loads((tmp_path / "out" / "P1.run.json").read_text())
    assert "FAILED" in format_run_report(report)


@pytest.mark.integration
def test_the_driver_two_step_run_with_the_real_vendored_stack(tmp_path):
    """Gated: needs the vendored FrameDiff/ProteinMPNN snapshot, ESMFold, and a GPU.

    Runs backbone generation and refolding as two separate invocations, which is the
    configuration a tight single-GPU card needs. Fails loudly (never skips) once
    RUN_SCAFFOLD=1 says the stack was requested.
    """
    import os
    from pathlib import Path

    if os.environ.get("RUN_SCAFFOLD") != "1":
        pytest.skip("set RUN_SCAFFOLD=1 to run the real FrameDiff/ProteinMPNN/ESMFold path")

    from antigenify_surface.scaffold.vendored import (
        DEFAULT_WEIGHTS,
        PROTEINMPNN_ROOT,
        SE3_ROOT,
    )

    weights = Path(os.environ.get("ANTIGENIFY_FRAMEDIFF_WEIGHTS", str(DEFAULT_WEIGHTS)))
    mpnn_weights = PROTEINMPNN_ROOT / "vanilla_model_weights" / "v_48_020.pt"
    missing = [
        str(p) for p in (SE3_ROOT, PROTEINMPNN_ROOT, weights, mpnn_weights) if not p.exists()
    ]
    if missing:
        pytest.fail(
            "RUN_SCAFFOLD=1 but the vendored stack is missing: " + ", ".join(missing),
            pytrace=False,
        )

    config = small_config(samples_per_length=1, seq_per_sample=2)
    arguments = dict(
        pool_path=write_pool(tmp_path / "pool.json"),
        out_dir=tmp_path / "out",
        config=config,
        paths={"framediff_weights": weights, "proteinmpnn_weights": mpnn_weights},
        versions={
            "framediff_weights": "vendored-best_weights",
            "proteinmpnn_weights": "v_48_020",
        },
        adapters="real",
        weights_path=weights,
        cache_dir=tmp_path / "torch_hub",
    )

    try:
        run_driver(**arguments, step="backbones")
        report = run_driver(**arguments, step="designs")
    except RuntimeError as error:
        pytest.fail(f"RUN_SCAFFOLD=1 but the real stack is unusable: {error}", pytrace=False)

    # Software guarantees only: the funnel ran as two steps and ProteinMPNN honoured
    # every fixed position, so no epitope was altered.
    assert report["adapters"] == {"mode": "real", "step": "designs"}
    assert report["ledger"]["backbones_generated"] == 1
    assert report["ledger"]["sequences_designed"] == 2
    assert report["ledger"]["epitope_preservation_failures"] == 0

    # The designable yield is a scientific outcome of the run, reported and not
    # asserted at a fixed level; a 2-sequence smoke run cannot establish one.
    print(format_run_report(report))
