import json

import pytest

from antigenify_surface.scaffold.config import ScaffoldConfig
from antigenify_surface.scaffold.export import export_patient_designs
from antigenify_surface.scaffold.fakes import (
    breaking_designer,
    fake_backbone_generator,
    fake_designer,
    fake_folder,
    noisy_folder,
)
from antigenify_surface.scaffold.layout import plan_layout, top_epitopes
from antigenify_surface.scaffold.pipeline import accepted_designs, run_scaffold_generation


def epitope(sequence, rank):
    return {"patient_id": "P1", "sequence": sequence, "length": len(sequence), "start": 0,
            "gene": "G", "transcript": "T", "protein_position": 5, "hgvsp": "p.A5W",
            "vaf": 0.5, "best_allele": "HLA-A*02:01", "score": 0.9, "rank": rank,
            "wt_sequence": "A" * len(sequence), "wt_rank": rank + 2.0, "agretopicity": 2.0}


def pool():
    return [epitope("WCDEFGHIK", 0.1), epitope("YLMNPQRST", 0.2), epitope("FVWYACDEG", 0.9)]


def small_config(**overrides):
    defaults = dict(n_epitopes=2, flank="AAY", body_per_epitope=25,
                    samples_per_length=2, seq_per_sample=3, scrmsd_threshold=2.0)
    return ScaffoldConfig(**{**defaults, **overrides})


PROVENANCE = {"inputs": {"framediff_weights": {"sha256": "a" * 64}}}


def test_pipeline_runs_the_whole_funnel_with_fake_adapters():
    config = small_config()

    layout, designs, ledger = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, fake_folder, PROVENANCE,
    )

    assert layout["length"] == 100
    assert ledger["patient_id"] == "P1"
    assert ledger["epitopes_available"] == 3
    assert ledger["epitopes_used"] == 2
    assert ledger["scaffold_length"] == 100
    assert ledger["backbones_generated"] == 2
    assert ledger["sequences_designed"] == 6
    assert ledger["sequences_refolded"] == 6
    assert ledger["refold_failures"] == 0
    assert ledger["epitope_preservation_failures"] == 0
    assert ledger["self_consistency_passes"] == 6
    assert ledger["designs_accepted"] == 6
    assert ledger["provenance"] == PROVENANCE
    assert len(designs) == 6
    assert len(accepted_designs(designs)) == 6
    # The funnel reconciles: every designed sequence either refolded or failed.
    assert (
        ledger["sequences_designed"]
        == ledger["sequences_refolded"] + ledger["refold_failures"]
    )


def test_every_accepted_design_carries_its_epitopes_verbatim():
    config = small_config()

    layout, designs, _ = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, fake_folder, PROVENANCE,
    )

    for design in accepted_designs(designs):
        for segment in layout["segments"]:
            start, end = segment["epitope_start"], segment["epitope_end"]
            assert design["sequence"][start:end] == segment["sequence"]


def test_the_patient_key_is_on_every_design():
    _, designs, _ = run_scaffold_generation(
        "P1", pool(), small_config(), fake_backbone_generator, fake_designer, fake_folder,
        PROVENANCE,
    )
    assert {d["patient_id"] for d in designs} == {"P1"}


def test_designs_are_keyed_by_backbone_and_design_index():
    _, designs, _ = run_scaffold_generation(
        "P1", pool(), small_config(), fake_backbone_generator, fake_designer, fake_folder,
        PROVENANCE,
    )
    keys = {(d["backbone_id"], d["design_index"]) for d in designs}
    assert len(keys) == 6


def test_a_poorly_refolding_design_is_counted_but_not_accepted():
    config = small_config()

    _, designs, ledger = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, noisy_folder(4.0),
        PROVENANCE,
    )

    assert ledger["sequences_refolded"] == 6
    assert ledger["self_consistency_passes"] == 0
    assert ledger["designs_accepted"] == 0
    assert ledger["epitope_preservation_failures"] == 0
    assert accepted_designs(designs) == []
    assert all(d["scrmsd"] > config.scrmsd_threshold for d in designs)


def test_an_altered_epitope_residue_is_counted_and_never_accepted():
    config = small_config()
    layout = plan_layout(top_epitopes(pool(), config.n_epitopes), config)
    corrupt_at = layout["segments"][0]["epitope_start"] + 2

    _, designs, ledger = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, breaking_designer(corrupt_at),
        fake_folder, PROVENANCE,
    )

    assert ledger["epitope_preservation_failures"] == 6
    assert ledger["self_consistency_passes"] == 6
    assert ledger["designs_accepted"] == 0
    assert accepted_designs(designs) == []
    assert designs[0]["epitope_violations"][0]["index"] == 0


def test_a_refold_failure_is_recorded_not_aborted():
    # On the real path ESMFold can produce a degenerate structure; refold() then
    # raises. One such design must be recorded as a non-accepted refold failure,
    # not abort the whole patient's batch, and the funnel must still reconcile.
    config = small_config(samples_per_length=1, seq_per_sample=2)

    def failing_folder(sequence):
        raise ValueError("simulated ESMFold failure")

    _, designs, ledger = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, failing_folder,
        PROVENANCE,
    )

    assert ledger["sequences_designed"] == 2
    assert ledger["sequences_refolded"] == 0
    assert ledger["refold_failures"] == 2
    assert ledger["designs_accepted"] == 0
    assert accepted_designs(designs) == []
    assert len(designs) == 2  # the whole funnel is still recorded
    assert designs[0]["scrmsd"] is None
    assert designs[0]["accepted"] is False
    assert designs[0]["epitopes_preserved"] is True  # preservation is independent of refold
    assert "simulated ESMFold failure" in designs[0]["refold_error"]
    # fake_designer preserves the epitopes, so a refold failure is not a
    # preservation failure.
    assert ledger["epitope_preservation_failures"] == 0


def test_a_mixed_batch_reconciles_across_all_three_outcomes():
    # accept + scRMSD-reject + refold-failure in one run: the per-design continue
    # and the ledger increments must interact correctly, not just in all-pass or
    # all-fail runs. fake_designer produces identical sequences, so the folder is
    # stateful (keyed on call order) to give each design a different outcome.
    config = small_config(samples_per_length=1, seq_per_sample=3)
    calls = {"n": 0}

    def mixed_folder(sequence):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("simulated ESMFold failure")
        if calls["n"] == 2:
            return noisy_folder(4.0)(sequence)
        return fake_folder(sequence)

    _, designs, ledger = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, mixed_folder, PROVENANCE,
    )

    assert ledger["sequences_designed"] == 3
    assert ledger["sequences_refolded"] == 2
    assert ledger["refold_failures"] == 1
    assert ledger["self_consistency_passes"] == 1
    assert ledger["designs_accepted"] == 1
    assert ledger["sequences_designed"] == ledger["sequences_refolded"] + ledger["refold_failures"]
    assert len(designs) == 3
    assert len(accepted_designs(designs)) == 1


def test_refold_failure_and_normal_records_share_a_key_set():
    # The two record-construction paths (evaluate_design vs the failure literal)
    # must not drift: the export and any consumer iterate designs uniformly.
    config = small_config(samples_per_length=1, seq_per_sample=1)
    _, normal, _ = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, fake_folder, PROVENANCE,
    )

    def failing_folder(sequence):
        raise ValueError("simulated ESMFold failure")

    _, failed, _ = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, failing_folder, PROVENANCE,
    )
    assert set(failed[0]) - set(normal[0]) == {"refold_error"}
    assert set(normal[0]) - set(failed[0]) == set()


def test_a_refold_failure_still_references_its_backbone_pdb(tmp_path):
    config = small_config(samples_per_length=1, seq_per_sample=1)

    def failing_folder(sequence):
        raise ValueError("simulated ESMFold failure")

    _, designs, _ = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, failing_folder,
        PROVENANCE, pdb_dir=tmp_path,
    )
    design = designs[0]
    assert design["backbone_pdb"] is not None
    assert (tmp_path / design["backbone_pdb"]).exists()
    assert design["refolded_pdb"] is None


def test_pdbs_are_written_and_referenced_when_a_directory_is_given(tmp_path):
    _, designs, _ = run_scaffold_generation(
        "P1", pool(), small_config(samples_per_length=1, seq_per_sample=1),
        fake_backbone_generator, fake_designer, fake_folder, PROVENANCE, pdb_dir=tmp_path,
    )

    design = designs[0]
    assert (tmp_path / design["backbone_pdb"]).exists()
    assert (tmp_path / design["refolded_pdb"]).exists()
    assert design["backbone_pdb"].startswith("P1/")


def test_no_pdbs_are_written_without_a_directory():
    _, designs, _ = run_scaffold_generation(
        "P1", pool(), small_config(), fake_backbone_generator, fake_designer, fake_folder,
        PROVENANCE,
    )
    assert designs[0]["backbone_pdb"] is None
    assert designs[0]["refolded_pdb"] is None


def test_a_pool_smaller_than_n_fails_before_any_gpu_work():
    def exploding_generator(length, samples, seed):
        raise AssertionError("the generator must not be called for an unusable pool")

    with pytest.raises(ValueError, match="needs 5"):
        run_scaffold_generation(
            "P1", pool(), small_config(n_epitopes=5), exploding_generator, fake_designer,
            fake_folder, PROVENANCE,
        )


def test_the_pipeline_output_exports_cleanly(tmp_path):
    layout, designs, _ = run_scaffold_generation(
        "P1", pool(), small_config(), fake_backbone_generator, fake_designer, fake_folder,
        PROVENANCE,
    )
    path = tmp_path / "P1.json"

    export_patient_designs(path, "P1", designs, layout, PROVENANCE)

    data = json.loads(path.read_text())
    assert data["design_count"] == 6
    assert data["accepted_count"] == 6


@pytest.mark.integration
def test_scaffold_generation_with_the_real_vendored_stack(tmp_path):
    """Gated: needs the vendored FrameDiff/ProteinMPNN snapshot, ESMFold, and a GPU.

    Fails loudly (never skips) once RUN_SCAFFOLD=1 says the stack was requested.
    """
    import os
    from pathlib import Path

    if os.environ.get("RUN_SCAFFOLD") != "1":
        pytest.skip("set RUN_SCAFFOLD=1 to run the real FrameDiff/ProteinMPNN/ESMFold path")

    from antigenify_surface.scaffold.backbone import framediff_generator
    from antigenify_surface.scaffold.design import proteinmpnn_designer
    from antigenify_surface.scaffold.provenance import freeze_scaffold_inputs
    from antigenify_surface.scaffold.refold import esmfold_folder
    from antigenify_surface.scaffold.vendored import (
        DEFAULT_WEIGHTS,
        PROTEINMPNN_ROOT,
        SE3_ROOT,
    )

    weights = Path(os.environ.get("ANTIGENIFY_FRAMEDIFF_WEIGHTS", str(DEFAULT_WEIGHTS)))
    missing = [str(p) for p in (SE3_ROOT, PROTEINMPNN_ROOT, weights) if not p.exists()]
    if missing:
        pytest.fail(
            "RUN_SCAFFOLD=1 but the vendored stack is missing: " + ", ".join(missing),
            pytrace=False,
        )

    try:
        generator = framediff_generator(weights_path=weights, num_t=100)
        designer = proteinmpnn_designer()
        folder = esmfold_folder(cache_dir=tmp_path / "torch_hub")
    except RuntimeError as error:
        pytest.fail(f"RUN_SCAFFOLD=1 but the real stack is unusable: {error}", pytrace=False)

    mpnn_weights = PROTEINMPNN_ROOT / "vanilla_model_weights" / "v_48_020.pt"
    provenance = freeze_scaffold_inputs(
        {"framediff_weights": weights, "proteinmpnn_weights": mpnn_weights},
        {"framediff_weights": "vendored-best_weights", "proteinmpnn_weights": "v_48_020"},
        small_config(samples_per_length=1, seq_per_sample=2),
        patient_id="P1",
        pool_sha256="0" * 64,
        tool_versions={"esmfold": "esmfold_v1", "proteinmpnn": "vendored-snapshot"},
    )

    config = small_config(samples_per_length=1, seq_per_sample=2)
    layout, designs, ledger = run_scaffold_generation(
        "P1", pool(), config, generator, designer, folder, provenance, pdb_dir=tmp_path,
    )

    # Software guarantees: the funnel ran, and ProteinMPNN honoured every fixed
    # position, so no epitope was altered.
    assert ledger["backbones_generated"] == 1
    assert ledger["sequences_designed"] == 2
    assert ledger["sequences_refolded"] == 2
    assert ledger["epitope_preservation_failures"] == 0
    for design in designs:
        for segment in layout["segments"]:
            start, end = segment["epitope_start"], segment["epitope_end"]
            assert design["sequence"][start:end] == segment["sequence"]

    # The designable yield is a scientific outcome of the run, reported and not
    # asserted at a fixed level; a 2-sequence smoke run cannot establish one.
    print(
        f"real-stack yield: {ledger['designs_accepted']}/{ledger['sequences_designed']} "
        f"accepted at scRMSD <= {config.scrmsd_threshold}; "
        f"scRMSD values {[round(d['scrmsd'], 2) for d in designs]}"
    )
