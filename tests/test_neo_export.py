import json
import pytest

from antigenify_surface.neoantigen.export import export_patient_pool, SCHEMA_VERSION


def sample_epitope():
    return {"patient_id": "P1", "sequence": "WCDEFGHIK", "length": 9, "start": 0,
            "gene": "G", "transcript": "T", "protein_position": 5, "hgvsp": "p.A5W",
            "vaf": 0.5, "best_allele": "HLA-A*02:01", "score": 0.8, "rank": 0.5,
            "wt_sequence": "ACDEFGHIK", "wt_rank": 3.0, "agretopicity": 2.5}


def test_export_writes_schema_provenance_and_epitopes(tmp_path):
    provenance = {"maf": {"version": "MC3", "sha256": "a" * 64}}
    path = tmp_path / "P1.json"

    export_patient_pool(path, "P1", [sample_epitope()], provenance)

    data = json.loads(path.read_text())
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["patient_id"] == "P1"
    assert data["provenance"] == provenance
    assert data["epitopes"][0]["sequence"] == "WCDEFGHIK"
    assert data["epitope_count"] == 1


def test_export_requires_matching_patient(tmp_path):
    wrong = dict(sample_epitope(), patient_id="OTHER")
    with pytest.raises(ValueError, match="patient"):
        export_patient_pool(tmp_path / "P1.json", "P1", [wrong], {})


def test_export_rejects_empty_provenance(tmp_path):
    with pytest.raises(ValueError, match="provenance"):
        export_patient_pool(tmp_path / "P1.json", "P1", [sample_epitope()], None)
