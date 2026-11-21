# tests/test_nanoparticle_pipeline.py
from __future__ import annotations

import json

import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.export import (
    SCHEMA_VERSION, export_patient_constructs,
)
from antigenify_surface.nanoparticle.fakes import (
    fake_construct_designer, fake_particle_folder, fake_subunit,
)
from antigenify_surface.nanoparticle.pipeline import run_nanoparticle_generation
from antigenify_surface.nanoparticle.provenance import freeze_nanoparticle_inputs

from test_nanoparticle_graft import _scaffold_layout, _scaffold_sequence
from test_nanoparticle_subunit import _pdb


def _source(count=2):
    designs = [
        {
            "patient_id": "P1", "backbone_id": f"b{i}", "design_index": i,
            "sequence": _scaffold_sequence(), "accepted": True,
            "epitopes_preserved": True, "scrmsd": 0.5 + i, "plddt": 0.8,
            "backbone_pdb": f"P1/b{i}.pdb",
            "backbone_pdb_text": _pdb("G" * 20),
        }
        for i in range(count)
    ]
    return {
        "patient_id": "P1",
        "export_sha256": "b" * 64,
        "pool_sha256": "a" * 64,
        "layout": _scaffold_layout(),
        "designs": designs,
        "provenance": {"pool_sha256": "a" * 64},
    }


def _provenance(tmp_path):
    weights = tmp_path / "mpnn.pt"
    weights.write_text("x")
    structure = tmp_path / "su_ref.pdb"
    structure.write_text("y")
    return freeze_nanoparticle_inputs(
        {"proteinmpnn_weights": weights, "subunit_structure": structure},
        {"proteinmpnn_weights": "v_48_020", "subunit_structure": "fake-c3"},
        NanoparticleConfig(), "P1", "b" * 64, "a" * 64,
        {"esmfold": "esmfold_v1", "proteinmpnn": "vendored-snapshot"},
    )


def test_a_full_fake_run_produces_constructs_and_a_reconciling_ledger(tmp_path):
    config = NanoparticleConfig(linker_length=3, seq_per_graft=2, max_designs=2)
    constructs, ledger = run_nanoparticle_generation(
        _source(), fake_subunit(tmp_path), config,
        fake_construct_designer, fake_particle_folder, _provenance(tmp_path),
    )
    assert ledger["scaffold_designs_used"] == 2
    assert ledger["constructs_designed"] == 4
    assert ledger["constructs_refolded"] + ledger["refold_failures"] == 4
    assert len(constructs) == 4
    # Gates 1 and 2 are machinery checks; a correct fake must never trip them.
    assert ledger["epitope_failures"] == 0
    assert ledger["interface_failures"] == 0


def test_zero_accepted_designs_reports_cleanly(tmp_path):
    # Review Focus 2: must not crash or divide by zero.
    constructs, ledger = run_nanoparticle_generation(
        _source(count=0), fake_subunit(tmp_path),
        NanoparticleConfig(linker_length=3),
        fake_construct_designer, fake_particle_folder, _provenance(tmp_path),
    )
    assert constructs == []
    assert ledger["scaffold_designs_used"] == 0
    assert ledger["constructs_designed"] == 0
    assert ledger["constructs_accepted"] == 0


def test_every_refold_failing_raises_rather_than_reporting_zero_yield(tmp_path):
    # The M3a lesson: an adapter failure must never read as a design outcome.
    def broken_folder(sequence):
        raise ValueError("cuda out of memory")

    with pytest.raises(RuntimeError, match="every refold failed"):
        run_nanoparticle_generation(
            _source(1), fake_subunit(tmp_path),
            NanoparticleConfig(linker_length=3, seq_per_graft=2),
            fake_construct_designer, broken_folder, _provenance(tmp_path),
        )


def test_an_epitope_breaking_designer_is_a_hard_failure(tmp_path):
    def breaking_designer(pdb_text, fixed, seq_per_sample, seed):
        rows = fake_construct_designer(pdb_text, fixed, seq_per_sample, seed)
        for row in rows:
            letters = list(row["sequence"])
            letters[3] = "W"  # inside the first epitope
            row["sequence"] = "".join(letters)
        return rows

    with pytest.raises(RuntimeError, match="altered an epitope"):
        run_nanoparticle_generation(
            _source(1), fake_subunit(tmp_path),
            NanoparticleConfig(linker_length=3, seq_per_graft=1),
            breaking_designer, fake_particle_folder, _provenance(tmp_path),
        )


def test_an_interface_breaking_designer_is_a_hard_failure(tmp_path):
    subunit = fake_subunit(tmp_path)

    def breaking_designer(pdb_text, fixed, seq_per_sample, seed):
        rows = fake_construct_designer(pdb_text, fixed, seq_per_sample, seed)
        for row in rows:
            letters = list(row["sequence"])
            letters[20 + 3] = "W"  # scaffold 20 + linker 3 -> first subunit residue
            row["sequence"] = "".join(letters)
        return rows

    with pytest.raises(RuntimeError, match="altered the assembly interface"):
        run_nanoparticle_generation(
            _source(1), subunit,
            NanoparticleConfig(linker_length=3, seq_per_graft=1),
            breaking_designer, fake_particle_folder, _provenance(tmp_path),
        )


def test_the_export_is_versioned_and_round_trips(tmp_path):
    config = NanoparticleConfig(linker_length=3, seq_per_graft=1, max_designs=1)
    provenance = _provenance(tmp_path)
    constructs, _ = run_nanoparticle_generation(
        _source(1), fake_subunit(tmp_path), config,
        fake_construct_designer, fake_particle_folder, provenance,
    )
    path = tmp_path / "out.json"
    export_patient_constructs(path, "P1", constructs, _scaffold_layout(), provenance)
    document = json.loads(path.read_text())
    assert document["schema_version"] == SCHEMA_VERSION == "nanoparticle-v1"
    assert document["patient_id"] == "P1"
    assert document["construct_count"] == len(constructs)
    assert document["provenance"]["pool_sha256"] == "a" * 64


def test_provenance_requires_the_subunit_structure(tmp_path):
    weights = tmp_path / "mpnn.pt"
    weights.write_text("x")
    with pytest.raises(ValueError, match="subunit_structure"):
        freeze_nanoparticle_inputs(
            {"proteinmpnn_weights": weights}, {"proteinmpnn_weights": "v"},
            NanoparticleConfig(), "P1", "b" * 64, "a" * 64,
            {"esmfold": "esmfold_v1", "proteinmpnn": "snap"},
        )


def test_provenance_chains_the_export_and_pool_hashes(tmp_path):
    record = _provenance(tmp_path)
    assert record["scaffold_export_sha256"] == "b" * 64
    assert record["pool_sha256"] == "a" * 64


def test_provenance_refuses_a_malformed_digest(tmp_path):
    weights = tmp_path / "mpnn.pt"
    weights.write_text("x")
    structure = tmp_path / "su_ref.pdb"
    structure.write_text("y")
    with pytest.raises(ValueError, match="export_sha256"):
        freeze_nanoparticle_inputs(
            {"proteinmpnn_weights": weights, "subunit_structure": structure},
            {"proteinmpnn_weights": "v", "subunit_structure": "s"},
            NanoparticleConfig(), "P1", "not-a-digest", "a" * 64,
            {"esmfold": "esmfold_v1", "proteinmpnn": "snap"},
        )


def test_the_export_rejects_an_accepted_construct_without_preserved_epitopes(tmp_path):
    bad = [{
        "patient_id": "P1", "backbone_id": "b0", "design_index": 0,
        "sequence": "A" * 29, "accepted": True, "epitopes_preserved": False,
        "interface_preserved": True,
    }]
    with pytest.raises(ValueError, match="accepted but its epitopes"):
        export_patient_constructs(
            tmp_path / "bad.json", "P1", bad, _scaffold_layout(), {"x": 1}
        )


def test_zero_accepted_designs_yields_a_valid_report_with_a_null_rate(tmp_path):
    # Review Focus 2: the common real case. No 0/0, no crash, rate is null.
    constructs, ledger = run_nanoparticle_generation(
        _source(count=0), fake_subunit(tmp_path),
        NanoparticleConfig(linker_length=3),
        fake_construct_designer, fake_particle_folder, _provenance(tmp_path),
    )
    assert ledger["constructs_total"] == 0
    assert ledger["acceptance_rate"] is None
    path = tmp_path / "empty.json"
    export_patient_constructs(path, "P1", constructs, _scaffold_layout(), _provenance(tmp_path))
    document = json.loads(path.read_text())
    assert document["construct_count"] == 0
    assert document["accepted_count"] == 0
    assert document["acceptance_rate"] is None
    json.dumps(ledger)  # the report must be serialisable


def test_a_nonzero_run_reports_a_numeric_acceptance_rate(tmp_path):
    constructs, ledger = run_nanoparticle_generation(
        _source(1), fake_subunit(tmp_path),
        NanoparticleConfig(linker_length=3, seq_per_graft=2),
        fake_construct_designer, fake_particle_folder, _provenance(tmp_path),
    )
    assert ledger["constructs_total"] == len(constructs) == 2
    assert ledger["acceptance_rate"] == ledger["constructs_accepted"] / 2


def test_provenance_records_an_absent_pool_hash_as_null(tmp_path):
    weights = tmp_path / "mpnn.pt"
    weights.write_text("x")
    structure = tmp_path / "su_ref.pdb"
    structure.write_text("y")
    record = freeze_nanoparticle_inputs(
        {"proteinmpnn_weights": weights, "subunit_structure": structure},
        {"proteinmpnn_weights": "v", "subunit_structure": "s"},
        NanoparticleConfig(), "P1", "b" * 64, None,
        {"esmfold": "esmfold_v1", "proteinmpnn": "snap"},
    )
    assert record["pool_sha256"] is None


def test_provenance_accepts_uppercase_hex_digests(tmp_path):
    weights = tmp_path / "mpnn.pt"
    weights.write_text("x")
    structure = tmp_path / "su_ref.pdb"
    structure.write_text("y")
    record = freeze_nanoparticle_inputs(
        {"proteinmpnn_weights": weights, "subunit_structure": structure},
        {"proteinmpnn_weights": "v", "subunit_structure": "s"},
        NanoparticleConfig(), "P1", "AB" * 32, "CD" * 32,
        {"esmfold": "esmfold_v1", "proteinmpnn": "snap"},
    )
    assert record["scaffold_export_sha256"] == "AB" * 32
