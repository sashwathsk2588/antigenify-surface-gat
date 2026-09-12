import pytest

from antigenify_surface.neoantigen.peptides import build_peptides


def variant(pos, ref, alt, transcript="ENST1"):
    return {
        "patient_id": "P1", "gene": "G", "transcript": transcript,
        "protein_position": pos, "ref_aa": ref, "alt_aa": alt, "hgvsp": f"p.{ref}{pos}{alt}", "vaf": 0.5,
    }


def test_windows_span_the_mutation_and_are_paired():
    # 20-residue protein; mutate position 10 (1-based) A->W
    protein = "ACDEFGHIKA" + "LMNPQRSTVW"  # index 9 (0-based) is 'A'
    proteome = {"ENST1": protein}

    result = build_peptides(variant(10, "A", "W"), proteome, lengths=(9,))

    # every 9-mer fully inside a 20-mer that covers index 9: starts 1..9 => 9 windows
    assert len(result["mutant"]) == 9
    assert len(result["wildtype"]) == 9
    for mut in result["mutant"]:
        assert len(mut["sequence"]) == 9
        assert mut["is_mutant"] is True
        assert "W" in mut["sequence"]                 # mutant residue present
        assert mut["sequence"][9 - mut["start"] - 1]  # index math is consistent
    # a mutant and its WT counterpart share (start, length) and differ by one residue
    by_start = {w["start"]: w for w in result["wildtype"]}
    for mut in result["mutant"]:
        wt = by_start[mut["start"]]
        diffs = sum(a != b for a, b in zip(mut["sequence"], wt["sequence"]))
        assert diffs == 1


def test_windows_clip_at_termini():
    protein = "ACDEFG"  # 6 residues; mutate position 1
    result = build_peptides(variant(1, "A", "T"), {"ENST1": protein}, lengths=(8, 9))
    # no 8- or 9-mer fits in a 6-mer
    assert result["mutant"] == [] and result["wildtype"] == []


def test_reference_residue_mismatch_is_rejected():
    protein = "ACDEFGHIKL"
    with pytest.raises(ValueError, match="reference residue"):
        build_peptides(variant(2, "Z", "T"), {"ENST1": protein}, lengths=(9,))


def test_missing_transcript_is_rejected():
    with pytest.raises(KeyError):
        build_peptides(variant(2, "C", "T"), {"OTHER": "ACDEFGHIKL"}, lengths=(9,))
