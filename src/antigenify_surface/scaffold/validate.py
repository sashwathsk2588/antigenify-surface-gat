"""The two acceptance checks for a designed scaffold.

(a) Epitope preservation: every fixed epitope residue appears verbatim at its
    assigned position. This is a hard failure — never repaired, never softened to
    a warning, and never outweighed by a good scRMSD.
(b) Self-consistency: scRMSD at or below the configured threshold.

A design passing both is "accepted", meaning a self-consistent, designable
scaffold that carries the epitope sequences. Nothing stronger is claimed: this is
not evidence of expression, presentation, or immunogenicity.
"""

from __future__ import annotations

from typing import Any


def _require_length(sequence: str, layout: dict[str, Any]) -> None:
    if len(sequence) != layout["length"]:
        raise ValueError(
            f"design length {len(sequence)} != layout length {layout['length']}"
        )


def epitope_preservation(sequence: str, layout: dict[str, Any]) -> dict[str, Any]:
    """Check every epitope segment appears verbatim at its assigned position."""

    _require_length(sequence, layout)
    violations = []
    for segment in layout["segments"]:
        observed = sequence[segment["epitope_start"]:segment["epitope_end"]]
        if observed != segment["sequence"]:
            violations.append(
                {
                    "index": segment["index"],
                    "expected": segment["sequence"],
                    "observed": observed,
                    "epitope_start": segment["epitope_start"],
                }
            )
    return {"preserved": not violations, "violations": violations}


def flanks_preserved(sequence: str, layout: dict[str, Any]) -> bool:
    """Check the fixed flanks survived design too.

    Reported separately from epitope preservation: a broken flank is an adapter
    bug worth seeing, but it is not the immutable-epitope guarantee.
    """

    _require_length(sequence, layout)
    return all(
        sequence[index] == layout["fixed_sequence"][index]
        for index in layout["flank_positions"]
    )


def evaluate_design(
    design: dict[str, Any],
    scrmsd: float,
    layout: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    """Merge the two acceptance checks into one design record."""

    preservation = epitope_preservation(design["sequence"], layout)
    self_consistent = float(scrmsd) <= float(threshold)
    return {
        **design,
        "scrmsd": float(scrmsd),
        "epitopes_preserved": preservation["preserved"],
        "epitope_violations": preservation["violations"],
        "flanks_preserved": flanks_preserved(design["sequence"], layout),
        "self_consistent": self_consistent,
        "accepted": preservation["preserved"] and self_consistent,
    }


__all__ = ["epitope_preservation", "evaluate_design", "flanks_preserved"]
