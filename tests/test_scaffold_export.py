import json

import pytest

from antigenify_surface.scaffold.config import ScaffoldConfig
from antigenify_surface.scaffold.export import SCHEMA_VERSION, export_patient_designs
from antigenify_surface.scaffold.layout import plan_layout, top_epitopes


def epitope(sequence, rank):
    return {"patient_id": "P1", "sequence": sequence, "length": len(sequence), "start": 0,
            "gene": "G", "transcript": "T", "protein_position": 5, "hgvsp": "p.A5W",
            "vaf": 0.5, "best_allele": "HLA-A*02:01", "score": 0.9, "rank": rank,
            "wt_sequence": "A" * len(sequence), "wt_rank": rank + 2.0, "agretopicity": 2.0}


@pytest.fixture
def layout():
    config = ScaffoldConfig(n_epitopes=2, flank="AAY", body_per_epitope=25)
    return plan_layout(top_epitopes([epitope("WCDEFGHIK", 0.1), epitope("YLMNPQRST", 0.2)], 2),
                       config)


def design(layout, patient_id="P1", accepted=True):
    return {"patient_id": patient_id, "backbone_id": "bb0", "design_index": 0,
            "sequence": "".join(layout["fixed_sequence"].get(i, "G")
                                for i in range(layout["length"])),
            "mpnn_score": 1.4, "plddt": 85.0, "scrmsd": 1.1,
            "epitopes_preserved": True, "epitope_violations": [], "flanks_preserved": True,
            "self_consistent": accepted, "accepted": accepted,
            "backbone_pdb": "P1/bb0.pdb", "refolded_pdb": "P1/bb0_d0.pdb"}


def test_export_writes_schema_layout_designs_and_provenance(tmp_path, layout):
    provenance = {"inputs": {"framediff_weights": {"sha256": "a" * 64}}}
    path = tmp_path / "P1.json"

    export_patient_designs(path, "P1", [design(layout)], layout, provenance)

    data = json.loads(path.read_text())
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["patient_id"] == "P1"
    assert data["design_count"] == 1
    assert data["accepted_count"] == 1
    assert data["provenance"] == provenance
    assert data["layout"]["length"] == layout["length"]
    assert data["layout"]["segments"][0]["sequence"] == "WCDEFGHIK"
    assert data["designs"][0]["scrmsd"] == 1.1


def test_export_omits_the_non_json_layout_internals(tmp_path, layout):
    path = tmp_path / "P1.json"
    export_patient_designs(path, "P1", [design(layout)], layout, {"ok": True})

    data = json.loads(path.read_text())
    assert "fixed_sequence" not in data["layout"]
    assert "designable_positions" not in data["layout"]


def test_export_counts_only_accepted_designs_as_accepted(tmp_path, layout):
    path = tmp_path / "P1.json"
    designs = [design(layout), design(layout, accepted=False)]

    export_patient_designs(path, "P1", designs, layout, {"ok": True})

    data = json.loads(path.read_text())
    assert data["design_count"] == 2
    assert data["accepted_count"] == 1


def test_export_requires_matching_patient(tmp_path, layout):
    with pytest.raises(ValueError, match="patient"):
        export_patient_designs(tmp_path / "P1.json", "P1",
                               [design(layout, patient_id="OTHER")], layout, {"ok": True})


def test_export_catches_a_foreign_patient_beyond_the_first_design(tmp_path, layout):
    # No cross-patient pooling: the guard must scan every design, not just the
    # first, or a foreign design could ride along in a mixed batch.
    designs = [design(layout), design(layout, patient_id="OTHER")]
    with pytest.raises(ValueError, match="OTHER"):
        export_patient_designs(tmp_path / "P1.json", "P1", designs, layout, {"ok": True})


def test_export_rejects_empty_provenance(tmp_path, layout):
    with pytest.raises(ValueError, match="provenance"):
        export_patient_designs(tmp_path / "P1.json", "P1", [design(layout)], layout, None)


def test_export_rejects_an_accepted_design_whose_epitopes_are_not_preserved(tmp_path, layout):
    broken = dict(design(layout), epitopes_preserved=False)
    with pytest.raises(ValueError, match="preserved"):
        export_patient_designs(tmp_path / "P1.json", "P1", [broken], layout, {"ok": True})


def test_export_creates_missing_parent_directories(tmp_path, layout):
    path = tmp_path / "nested" / "deeper" / "P1.json"
    export_patient_designs(path, "P1", [design(layout)], layout, {"ok": True})
    assert path.exists()


def test_export_accepts_an_empty_design_list(tmp_path, layout):
    path = tmp_path / "P1.json"
    export_patient_designs(path, "P1", [], layout, {"ok": True})

    data = json.loads(path.read_text())
    assert data["design_count"] == 0
    assert data["accepted_count"] == 0
