import pandas as pd
import pytest

from antigenify_surface.neoantigen.maf import parse_protein_change, patient_id, missense_snv_variants


def test_parse_protein_change():
    assert parse_protein_change("p.R132H") == ("R", 132, "H")
    assert parse_protein_change("p.A5T") == ("A", 5, "T")


def test_parse_protein_change_rejects_non_substitution():
    for bad in ("p.R132*", "p.=", "p.M1?", "", None, "p.R132fs"):
        with pytest.raises(ValueError):
            parse_protein_change(bad)


def test_patient_id_from_barcode():
    assert patient_id("TCGA-02-0001-01A-01D-1490-08") == "TCGA-02-0001"


def test_missense_snv_variants_filters_and_normalizes():
    frame = pd.DataFrame(
        {
            "Hugo_Symbol": ["IDH1", "TP53", "EGFR"],
            "Variant_Classification": ["Missense_Mutation", "Nonsense_Mutation", "Missense_Mutation"],
            "Variant_Type": ["SNP", "SNP", "DEL"],
            "Transcript_ID": ["ENST1", "ENST2", "ENST3"],
            "HGVSp_Short": ["p.R132H", "p.R306*", "p.E746del"],
            "Tumor_Sample_Barcode": ["TCGA-02-0001-01A", "TCGA-02-0002-01A", "TCGA-02-0003-01A"],
            "t_alt_count": [30, 10, 5],
            "t_depth": [100, 50, 25],
        }
    )

    variants = missense_snv_variants(frame)

    assert len(variants) == 1
    v = variants[0]
    assert v["gene"] == "IDH1"
    assert v["transcript"] == "ENST1"
    assert (v["ref_aa"], v["protein_position"], v["alt_aa"]) == ("R", 132, "H")
    assert v["patient_id"] == "TCGA-02-0001"
    assert v["vaf"] == pytest.approx(0.30)


def test_missense_variant_missing_depth_gets_nan_vaf():
    frame = pd.DataFrame(
        {
            "Hugo_Symbol": ["IDH1"], "Variant_Classification": ["Missense_Mutation"],
            "Variant_Type": ["SNP"], "Transcript_ID": ["ENST1"], "HGVSp_Short": ["p.R132H"],
            "Tumor_Sample_Barcode": ["TCGA-02-0001-01A"], "t_alt_count": [0], "t_depth": [0],
        }
    )
    v = missense_snv_variants(frame)[0]
    assert v["vaf"] != v["vaf"]  # NaN


def test_public_api_is_importable():
    from antigenify_surface.neoantigen import (
        run_selection, build_peptides, select_epitopes, export_patient_pool, freeze_inputs,
    )
    assert callable(run_selection)
    assert callable(build_peptides)
    assert callable(select_epitopes)
    assert callable(export_patient_pool)
    assert callable(freeze_inputs)
