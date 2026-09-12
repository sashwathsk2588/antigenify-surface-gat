import pytest

from antigenify_surface.neoantigen.hla import normalize_allele, join_hla


def test_normalize_allele_variants():
    assert normalize_allele("A*02:01") == "HLA-A*02:01"
    assert normalize_allele("HLA-A*02:01") == "HLA-A*02:01"
    assert normalize_allele("A0201") == "HLA-A*02:01"


def test_normalize_allele_rejects_garbage():
    for bad in ("", "xyz", "A*02"):
        with pytest.raises(ValueError):
            normalize_allele(bad)


def test_join_groups_variants_with_patient_alleles():
    variants = [
        {"patient_id": "TCGA-02-0001", "gene": "IDH1"},
        {"patient_id": "TCGA-02-0001", "gene": "TP53"},
        {"patient_id": "TCGA-02-0002", "gene": "EGFR"},
    ]
    hla = {"TCGA-02-0001": ["A*02:01", "B*07:02"]}

    grouped, excluded = join_hla(variants, hla)

    assert set(grouped) == {"TCGA-02-0001"}
    assert grouped["TCGA-02-0001"]["alleles"] == ["HLA-A*02:01", "HLA-B*07:02"]
    assert len(grouped["TCGA-02-0001"]["variants"]) == 2
    assert excluded["TCGA-02-0002"]["reason"] == "no HLA typing"


def test_join_excludes_patient_with_no_valid_alleles():
    variants = [{"patient_id": "P1", "gene": "G"}]
    grouped, excluded = join_hla(variants, {"P1": ["garbage"]})
    assert grouped == {}
    assert "no usable HLA" in excluded["P1"]["reason"]
