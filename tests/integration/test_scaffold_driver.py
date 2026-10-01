"""Per-patient driver: load -> freeze -> run -> export, with the fake adapters.

Every test here is GPU-free. The real-adapter path is exercised only by the gated
test at the bottom, which fails loudly rather than skipping once RUN_SCAFFOLD=1
says the stack was requested.
"""

import hashlib
import json
import sys

import pytest

from antigenify_surface.neoantigen.export import SCHEMA_VERSION as NEO_SCHEMA_VERSION
from antigenify_surface.scaffold import driver as driver_module
from antigenify_surface.scaffold.config import ScaffoldConfig
from antigenify_surface.scaffold.driver import (
    BACKBONE_SCHEMA_VERSION,
    RUN_SCHEMA_VERSION,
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


def stand_in_paths(tmp_path):
    """Two real files for `freeze_scaffold_inputs` to hash.

    The driver never manufactures provenance, so even a fake run records genuine
    hashes of whatever files it was pointed at; `adapters.mode` is what says the
    run used the synthetic adapters.
    """

    directory = tmp_path / "stand_in"
    directory.mkdir(parents=True, exist_ok=True)
    framediff = directory / "best_weights.pth"
    framediff.write_bytes(b"stand-in framediff weights")
    mpnn = directory / "v_48_020.pt"
    mpnn.write_bytes(b"stand-in proteinmpnn weights")
    return {"framediff_weights": framediff, "proteinmpnn_weights": mpnn}


def fake_run(tmp_path, out_name="out", **overrides):
    out_dir = tmp_path / out_name
    arguments = dict(
        pool_path=write_pool(tmp_path / f"{out_name}-pool.json"),
        out_dir=out_dir,
        config=small_config(),
        paths=stand_in_paths(tmp_path),
        versions=VERSIONS,
    )
    arguments.update(overrides)
    return run_driver(**arguments)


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


def exploding_builders(*args, **kwargs):
    raise AssertionError("the real builders must not be reached")


def test_a_fake_run_completes_and_writes_the_run_report(tmp_path):
    report = fake_run(tmp_path)

    run_report = json.loads((tmp_path / "out" / "P1.run.json").read_text())
    assert run_report == report
    assert report["schema_version"] == RUN_SCHEMA_VERSION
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
    assert report["ledger"]["sequences_designed"] == 6
    # The ledger's own provenance copy is stripped: the report carries it once.
    assert "provenance" not in report["ledger"]
    assert report["provenance"]["epitope_pool"]["patient_id"] == "P1"
    assert [record["name"] for record in report["steps"]] == [
        "load_pool", "freeze_inputs", "scaffold_generation", "export",
    ]
    assert all(record["status"] == "ok" for record in report["steps"])
    assert all(record["wall_seconds"] >= 0 for record in report["steps"])


def test_the_exported_designs_are_hashed_in_the_report(tmp_path):
    report = fake_run(tmp_path)

    designs_path = tmp_path / "out" / "P1.designs.json"
    recorded = report["outputs"]["designs_json"]
    assert recorded["path"] == str(designs_path.resolve())
    assert recorded["sha256"] == hashlib.sha256(designs_path.read_bytes()).hexdigest()
    data = json.loads(designs_path.read_text())
    assert data["patient_id"] == "P1"
    assert data["design_count"] == 6


def test_the_report_names_the_fake_adapters_prominently(tmp_path):
    report = fake_run(tmp_path)

    rendered = format_run_report(report)
    assert "FAKE ADAPTERS" in rendered
    assert rendered.splitlines()[0].startswith("scaffold run: P1")


def test_the_backbones_step_writes_a_versioned_manifest_and_no_designs(tmp_path):
    report = fake_run(tmp_path, step="backbones")

    manifest_path = tmp_path / "out" / "backbones" / "P1.backbones.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["schema_version"] == BACKBONE_SCHEMA_VERSION
    assert manifest["patient_id"] == "P1"
    assert manifest["scaffold_length"] == 100
    assert manifest["samples"] == 2
    assert manifest["config"] == small_config().as_dict()
    assert len(manifest["backbones"]) == 2
    for row in manifest["backbones"]:
        pdb_path = manifest_path.parent / row["pdb"]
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


def test_the_designs_step_never_builds_a_backbone_generator(tmp_path, monkeypatch):
    fake_run(tmp_path, step="backbones")

    def no_generator():
        raise AssertionError("the designs step must not build a backbone generator")

    monkeypatch.setattr(
        driver_module,
        "_fake_builders",
        lambda: {"generator": no_generator, "designer": lambda: fake_designer,
                 "folder": lambda: fake_folder},
    )

    report = fake_run(tmp_path, step="designs")

    assert report["ledger"]["backbones_generated"] == 2


def test_the_folder_is_not_built_until_the_last_backbone_is_generated(tmp_path, monkeypatch):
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

    monkeypatch.setattr(
        driver_module,
        "_fake_builders",
        lambda: {"generator": lambda: recording_generator,
                 "designer": lambda: fake_designer, "folder": build_folder},
    )

    fake_run(tmp_path)

    assert events[0] == "generate"
    assert events[1] == "build_folder"
    assert events.count("build_folder") == 1
    assert events.index("build_folder") > max(
        index for index, name in enumerate(events) if name == "generate"
    )


def test_a_run_deadline_aborts_before_the_next_step(tmp_path):
    with pytest.raises(RuntimeError, match="run deadline"):
        fake_run(tmp_path, run_deadline=15.0, clock=advancing_clock(10.0))

    # Aborted at a boundary, so the step that was running finished and the run
    # never reached its export.
    assert not (tmp_path / "out" / "P1.designs.json").exists()
    assert not (tmp_path / "out" / "P1.run.json").exists()


def test_a_step_that_overran_its_budget_aborts_before_the_next_step(tmp_path):
    with pytest.raises(RuntimeError, match="load_pool"):
        fake_run(tmp_path, step_deadline=5.0, clock=advancing_clock(10.0))

    assert not (tmp_path / "out" / "P1.run.json").exists()


def test_the_report_records_the_deadlines_and_any_overrun(tmp_path):
    report = fake_run(tmp_path, step_deadline=1000.0, run_deadline=2000.0)

    assert report["deadlines"] == {
        "step_deadline": 1000.0,
        "run_deadline": 2000.0,
        "overran": [],
    }


def test_the_scrmsd_summary_is_null_when_nothing_refolded(tmp_path, monkeypatch):
    def truncating_folder(sequence):
        # One residue short, so `refold` rejects it and every design is recorded
        # as a refold failure with no scRMSD.
        return {"pdb_text": fake_backbone_pdb(len(sequence) - 1), "plddt": 85.0}

    monkeypatch.setattr(
        driver_module,
        "_fake_builders",
        lambda: {"generator": lambda: fake_backbone_generator,
                 "designer": lambda: fake_designer, "folder": lambda: truncating_folder},
    )

    report = fake_run(tmp_path)

    assert report["ledger"]["refold_failures"] == 6
    assert report["scrmsd"]["n_scored"] == 0
    assert report["scrmsd"]["n_unscored"] == 6
    assert report["scrmsd"]["median"] is None
    assert report["scrmsd"]["min"] is None
    assert report["scrmsd"]["max"] is None
    assert report["scrmsd"]["n_at_or_below_threshold"] == 0
    assert report["plddt"]["n_scored"] == 0
    assert report["plddt"]["median"] is None
    assert report["yield"]["acceptance_rate"] == 0.0


def test_preflight_refuses_a_real_run_before_any_adapter_is_built(tmp_path, monkeypatch):
    monkeypatch.setattr(driver_module, "run_preflight", failing_preflight)
    monkeypatch.setattr(driver_module, "_real_builders", exploding_builders)

    with pytest.raises(RuntimeError, match="preflight: NOT ready"):
        fake_run(tmp_path, adapters="real")


def test_the_real_flag_selects_the_real_builders(tmp_path, monkeypatch):
    calls = []

    def recording_real_builders(**kwargs):
        calls.append(kwargs)
        return {"generator": lambda: fake_backbone_generator,
                "designer": lambda: fake_designer, "folder": lambda: fake_folder}

    monkeypatch.setattr(driver_module, "run_preflight", ok_preflight)
    monkeypatch.setattr(driver_module, "_real_builders", recording_real_builders)

    report = fake_run(tmp_path, adapters="real", mpnn_timeout=120.0)

    assert len(calls) == 1
    assert calls[0]["mpnn_timeout"] == 120.0
    assert report["adapters"]["mode"] == "real"
    assert report["preflight"] == {"ran": True, "ok": True, "passed_checks": 1}


def test_a_fake_run_imports_no_heavy_dependency(tmp_path, monkeypatch):
    monkeypatch.setattr(driver_module, "_real_builders", exploding_builders)

    fake_run(tmp_path)

    # Only `esm` is checked: hydra-core registers a pytest11 plugin that imports
    # omegaconf into every pytest session, so omegaconf's presence says nothing
    # about this code and asserting on it would be a false guarantee.
    assert "esm" not in sys.modules


def test_skip_preflight_bypasses_the_probe_in_real_mode(tmp_path, monkeypatch):
    def no_preflight(*args, **kwargs):
        raise AssertionError("preflight must not run when it is skipped")

    monkeypatch.setattr(driver_module, "run_preflight", no_preflight)
    monkeypatch.setattr(
        driver_module,
        "_real_builders",
        lambda **kwargs: {"generator": lambda: fake_backbone_generator,
                          "designer": lambda: fake_designer, "folder": lambda: fake_folder},
    )

    report = fake_run(tmp_path, adapters="real", skip_preflight=True)

    assert report["preflight"] == {"ran": False}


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


def test_the_designs_step_refuses_a_missing_manifest(tmp_path):
    with pytest.raises(RuntimeError, match="backbone manifest"):
        fake_run(tmp_path, step="designs")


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
