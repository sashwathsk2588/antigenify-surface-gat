"""MHCflurry 2.0 presentation adapter with an explicit availability gate.

The predictor is injected as a callable so unit tests run without MHCflurry.
`mhcflurry_predictor()` builds the real one and is exercised only by the gated
integration test.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

Predictor = Callable[[list[str], list[str]], Iterable[dict[str, Any]]]


def predict_presentation(
    peptides: list[str],
    alleles: list[str],
    predictor: Predictor,
) -> dict[tuple[str, str], dict[str, float]]:
    """Return {(peptide, allele): {'score', 'rank'}} from a predictor callable."""

    if not peptides:
        return {}
    scored: dict[tuple[str, str], dict[str, float]] = {}
    for row in predictor(list(peptides), list(alleles)):
        key = (row["peptide"], row["allele"])
        scored[key] = {
            "score": float(row["presentation_score"]),
            "rank": float(row["presentation_percentile"]),
        }
    return scored


def best_allele(
    peptide: str,
    alleles: list[str],
    scored: dict[tuple[str, str], dict[str, float]],
) -> tuple[str, dict[str, float]]:
    """Return the (allele, record) with the lowest %rank for a peptide."""

    candidates = [(a, scored[(peptide, a)]) for a in alleles if (peptide, a) in scored]
    if not candidates:
        raise KeyError(f"no presentation score for peptide {peptide!r}")
    return min(candidates, key=lambda item: item[1]["rank"])


def _import_mhcflurry():
    import mhcflurry  # noqa: F401

    return mhcflurry


def mhcflurry_predictor() -> Predictor:
    """Build a predictor backed by MHCflurry's presentation predictor (gated)."""

    try:
        mhcflurry = _import_mhcflurry()
    except ImportError as error:
        raise RuntimeError(
            "mhcflurry is required for real presentation prediction; install the "
            "'neoantigen' extra"
        ) from error

    predictor = mhcflurry.Class1PresentationPredictor.load()

    def run(peptides: list[str], alleles: list[str]) -> list[dict[str, Any]]:
        frame = predictor.predict(peptides=peptides, alleles=alleles, verbose=0)
        return [
            {
                "peptide": row["peptide"],
                "allele": row["best_allele"] if "best_allele" in row else row["allele"],
                "presentation_score": row["presentation_score"],
                "presentation_percentile": row["presentation_percentile"],
            }
            for row in frame.to_dict("records")
        ]

    return run


__all__ = ["Predictor", "best_allele", "mhcflurry_predictor", "predict_presentation"]
