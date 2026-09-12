import pytest

from antigenify_surface.neoantigen.selection import proteome_contains, select_epitopes


def mk(seq, start, is_mut):
    return {"sequence": seq, "length": len(seq), "start": start, "is_mutant": is_mut,
            "variant": {"patient_id": "P1", "gene": "G", "transcript": "T",
                        "protein_position": 5, "ref_aa": "A", "alt_aa": "W",
                        "hgvsp": "p.A5W", "vaf": 0.5}}


def test_proteome_contains_exact_substring():
    proteome = {"T1": "ACDEFGHIKLMNPQRSTVWY"}
    assert proteome_contains("DEFGH", proteome) is True
    assert proteome_contains("WWWWW", proteome) is False


def test_select_applies_all_three_filters():
    mutant = [mk("WCDEFGHIK", 0, True)]
    wildtype = [mk("ACDEFGHIK", 0, False)]
    scored = {
        ("WCDEFGHIK", "HLA-A*02:01"): {"score": 0.8, "rank": 0.5},
        ("ACDEFGHIK", "HLA-A*02:01"): {"score": 0.2, "rank": 3.0},
    }
    proteome = {"T1": "MMMMMMMMMMMMMMMM"}

    selected = select_epitopes("P1", mutant, wildtype, ["HLA-A*02:01"], scored, proteome, rank_threshold=2.0)

    assert len(selected) == 1
    assert selected[0]["sequence"] == "WCDEFGHIK"
    assert selected[0]["best_allele"] == "HLA-A*02:01"
    assert selected[0]["rank"] == 0.5
    assert selected[0]["wt_rank"] == 3.0
    assert selected[0]["agretopicity"] == pytest.approx(3.0 - 0.5)


def test_rank_above_threshold_is_rejected():
    mutant = [mk("WCDEFGHIK", 0, True)]
    wildtype = [mk("ACDEFGHIK", 0, False)]
    scored = {("WCDEFGHIK", "A"): {"score": 0.1, "rank": 5.0},
              ("ACDEFGHIK", "A"): {"score": 0.0, "rank": 9.0}}
    assert select_epitopes("P1", mutant, wildtype, ["A"], scored, {"T": "M"*20}, rank_threshold=2.0) == []


def test_non_agretopic_is_rejected():
    mutant = [mk("WCDEFGHIK", 0, True)]
    wildtype = [mk("ACDEFGHIK", 0, False)]
    scored = {("WCDEFGHIK", "A"): {"score": 0.7, "rank": 1.0},
              ("ACDEFGHIK", "A"): {"score": 0.9, "rank": 0.2}}
    assert select_epitopes("P1", mutant, wildtype, ["A"], scored, {"T": "M"*20}, rank_threshold=2.0) == []


def test_self_peptide_is_rejected():
    mutant = [mk("WCDEFGHIK", 0, True)]
    wildtype = [mk("ACDEFGHIK", 0, False)]
    scored = {("WCDEFGHIK", "A"): {"score": 0.8, "rank": 0.5},
              ("ACDEFGHIK", "A"): {"score": 0.2, "rank": 3.0}}
    proteome = {"T1": "XXXWCDEFGHIKXXX"}
    assert select_epitopes("P1", mutant, wildtype, ["A"], scored, proteome, rank_threshold=2.0) == []


def test_wt_pairing_is_scoped_per_variant_not_just_offset():
    # Two variants in one patient produce windows at the same (start, length).
    # A mutant must be paired with its OWN variant's wild type, not another's.
    def pep(seq, start, var, is_mut):
        return {"sequence": seq, "length": 9, "start": start, "is_mutant": is_mut, "variant": var}

    var_a = {"patient_id": "P1", "gene": "A", "transcript": "TA", "protein_position": 5,
             "ref_aa": "A", "alt_aa": "W", "hgvsp": "p.A5W", "vaf": 0.5}
    var_b = {"patient_id": "P1", "gene": "B", "transcript": "TB", "protein_position": 5,
             "ref_aa": "A", "alt_aa": "D", "hgvsp": "p.A5D", "vaf": 0.5}

    mutant = [pep("WCDEFGHIK", 0, var_a, True)]
    # var_b's WT is listed AFTER var_a's WT; both share (start=0, length=9)
    wildtype = [pep("ACDEFGHIK", 0, var_a, False), pep("DCDEFGHIK", 0, var_b, False)]
    scored = {
        ("WCDEFGHIK", "A"): {"score": 0.8, "rank": 0.5},
        ("ACDEFGHIK", "A"): {"score": 0.2, "rank": 3.0},  # variant A's own WT: mutant beats it
        ("DCDEFGHIK", "A"): {"score": 0.9, "rank": 0.1},  # variant B's WT: would wrongly block A
    }

    selected = select_epitopes("P1", mutant, wildtype, ["A"], scored, {"T": "M" * 30}, rank_threshold=2.0)

    assert len(selected) == 1  # paired with its own WT (rank 3.0), so agretopic and selected
    assert selected[0]["wt_sequence"] == "ACDEFGHIK"
    assert selected[0]["wt_rank"] == 3.0
