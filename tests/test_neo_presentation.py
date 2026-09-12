import pytest

from antigenify_surface.neoantigen.presentation import predict_presentation, best_allele


def fake_predictor(peptides, alleles):
    rows = []
    for pep in peptides:
        for i, allele in enumerate(alleles):
            score = 0.9 - 0.1 * i - 0.01 * len(pep)
            rows.append({"peptide": pep, "allele": allele,
                         "presentation_score": score, "presentation_percentile": (1 - score) * 10})
    return rows


def test_predict_returns_score_and_rank_per_pair():
    out = predict_presentation(["SIINFEKL"], ["HLA-A*02:01", "HLA-B*07:02"], fake_predictor)
    assert set(out) == {("SIINFEKL", "HLA-A*02:01"), ("SIINFEKL", "HLA-B*07:02")}
    assert "score" in out[("SIINFEKL", "HLA-A*02:01")]
    assert "rank" in out[("SIINFEKL", "HLA-A*02:01")]


def test_best_allele_picks_lowest_rank():
    scored = predict_presentation(["SIINFEKL"], ["HLA-A*02:01", "HLA-B*07:02"], fake_predictor)
    allele, record = best_allele("SIINFEKL", ["HLA-A*02:01", "HLA-B*07:02"], scored)
    assert allele == "HLA-A*02:01"  # index 0 has higher score => lower rank


def test_empty_peptides_returns_empty():
    assert predict_presentation([], ["HLA-A*02:01"], fake_predictor) == {}


def test_gate_raises_when_mhcflurry_missing(monkeypatch):
    import antigenify_surface.neoantigen.presentation as mod
    monkeypatch.setattr(mod, "_import_mhcflurry", lambda: (_ for _ in ()).throw(ImportError("no mhcflurry")))
    with pytest.raises(RuntimeError, match="mhcflurry"):
        mod.mhcflurry_predictor()
