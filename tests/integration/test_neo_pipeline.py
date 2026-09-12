import pytest

from antigenify_surface.neoantigen.pipeline import run_selection


def fake_predictor(peptides, alleles):
    rows = []
    for pep in peptides:
        for allele in alleles:
            rank = 0.5 if "W" in pep else 3.0
            rows.append({"peptide": pep, "allele": allele,
                         "presentation_score": 1.0 - rank, "presentation_percentile": rank})
    return rows


def test_run_selection_end_to_end_with_fake_predictor():
    protein = "ACDEFGHIKA" + "LMNPQRSTVY"
    proteome = {"ENST1": protein}
    variants = [{
        "patient_id": "TCGA-02-0001", "gene": "IDH1", "transcript": "ENST1",
        "protein_position": 10, "ref_aa": "A", "alt_aa": "W", "hgvsp": "p.A10W", "vaf": 0.4,
    }]
    hla = {"TCGA-02-0001": ["A*02:01"]}
    provenance = {"maf": {"version": "test", "sha256": "0" * 64}}

    pools, ledger = run_selection(
        variants, proteome, hla, fake_predictor, provenance,
        lengths=(9,), rank_threshold=2.0,
    )

    assert "TCGA-02-0001" in pools
    assert len(pools["TCGA-02-0001"]) >= 1
    assert all(ep["patient_id"] == "TCGA-02-0001" for ep in pools["TCGA-02-0001"])
    assert ledger["variants_in"] == 1
    assert ledger["peptides_built"] == 9
    assert ledger["patients_selected"] == 1
    assert ledger["patients_excluded"] == 0


def test_run_selection_records_reference_mismatch_in_ledger():
    proteome = {"ENST1": "ACDEFGHIKLMNPQRSTVWY"}
    variants = [{
        "patient_id": "P1", "gene": "G", "transcript": "ENST1",
        "protein_position": 2, "ref_aa": "Z", "alt_aa": "W", "hgvsp": "p.Z2W", "vaf": 0.5,
    }]
    pools, ledger = run_selection(variants, proteome, {"P1": ["A*02:01"]}, fake_predictor,
                                  {"maf": {"version": "t", "sha256": "0"*64}}, lengths=(9,))
    assert ledger["variants_rejected_reference_mismatch"] == 1
    assert pools.get("P1", []) == []


def test_run_selection_excludes_patient_without_hla():
    proteome = {"ENST1": "ACDEFGHIKLMNPQRSTVWY"}
    variants = [{
        "patient_id": "P1", "gene": "G", "transcript": "ENST1",
        "protein_position": 10, "ref_aa": "L", "alt_aa": "W", "hgvsp": "p.L10W", "vaf": 0.5,
    }]
    pools, ledger = run_selection(variants, proteome, {}, fake_predictor,
                                  {"maf": {"version": "t", "sha256": "0"*64}}, lengths=(9,))
    assert ledger["patients_excluded"] == 1


@pytest.mark.integration
def test_run_selection_with_real_mhcflurry():
    """Gated: requires MHCflurry. Fails loudly (not skips) when explicitly requested."""
    import os

    if os.environ.get("RUN_MHCFLURRY") != "1":
        pytest.skip("set RUN_MHCFLURRY=1 to run the real MHCflurry integration test")

    from antigenify_surface.neoantigen.presentation import mhcflurry_predictor

    predictor = mhcflurry_predictor()
    protein = "ACDEFGHIKA" + "LMNPQRSTVY"
    proteome = {"ENST1": protein}
    variants = [{
        "patient_id": "TCGA-02-0001", "gene": "IDH1", "transcript": "ENST1",
        "protein_position": 10, "ref_aa": "A", "alt_aa": "W", "hgvsp": "p.A10W", "vaf": 0.4,
    }]
    pools, ledger = run_selection(variants, proteome, {"TCGA-02-0001": ["A*02:01"]},
                                  predictor, {"maf": {"version": "real", "sha256": "0"*64}})
    assert ledger["variants_in"] == 1


def test_run_selection_separates_missing_transcript_from_mismatch():
    # transcript absent from the proteome -> counted as missing_transcript, not mismatch
    variants = [{
        "patient_id": "P1", "gene": "G", "transcript": "ABSENT",
        "protein_position": 10, "ref_aa": "L", "alt_aa": "W", "hgvsp": "p.L10W", "vaf": 0.5,
    }]
    pools, ledger = run_selection(variants, {"ENST1": "ACDEFGHIKLMNPQRSTVWY"}, {"P1": ["A*02:01"]},
                                  fake_predictor, {"maf": {"version": "t", "sha256": "0"*64}}, lengths=(9,))
    assert ledger["variants_rejected_missing_transcript"] == 1
    assert ledger["variants_rejected_reference_mismatch"] == 0
    assert pools.get("P1", []) == []
