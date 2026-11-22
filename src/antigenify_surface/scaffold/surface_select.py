"""M3b surface scoring and ranking of accepted scaffold designs.

Boundary: pure numpy logic over already-computed fingerprints. A surface score
here is only the cosine similarity between two `global_fingerprint` vectors in
the M1 encoder's embedding space. It is a ranking signal and carries no other
meaning: it is not evidence of expression, proteasomal cleavage, MHC
presentation, binding, immunogenicity, or function, and a higher rank (rank 1 =
highest cosine similarity to the target fingerprint) does not mean a design is
more native or more likely to work. Computing a fingerprint from a design (M1
preparation + encoder) is injected as a callable and lives outside this module;
nothing heavy is imported.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

# design -> fingerprint dict, or None when the design could not be fingerprinted.
Fingerprinter = Callable[[dict[str, Any]], "dict[str, Any] | None"]


@dataclass(frozen=True)
class SurfaceSelectConfig:
    """Knobs of one ranking run; frozen so it can be recorded in provenance."""

    # Per-residue scoring needs a caller-aligned reference (spec section 4); it is
    # accepted as a flag but not implemented, and refuses loudly rather than being ignored.
    per_residue: bool = False
    # When set, designs scoring below it are marked, never dropped.
    min_cosine: float | None = None

    def __post_init__(self) -> None:
        if self.min_cosine is not None and not -1.0 <= self.min_cosine <= 1.0:
            raise ValueError("min_cosine must lie in [-1, 1]")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _identity(fingerprint: dict[str, Any]) -> tuple[Any, Any, Any]:
    # Mirrors the export manifest: config_hash / checkpoint_hash at top level,
    # schema version under graph_schema.
    schema = fingerprint.get("graph_schema") or {}
    return (
        fingerprint.get("config_hash"),
        fingerprint.get("checkpoint_hash"),
        schema.get("version"),
    )


def _unit_vector(fingerprint: dict[str, Any], label: str) -> np.ndarray:
    vector = np.asarray(fingerprint["global_fingerprint"], dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{label} global_fingerprint must be 1-D, got shape {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{label} global_fingerprint contains non-finite values")
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError(f"{label} global_fingerprint is zero-norm; cosine is undefined")
    return vector / norm


def score_surface(
    design_fingerprint: dict[str, Any],
    target_fingerprint: dict[str, Any],
    config: SurfaceSelectConfig,
) -> dict[str, Any]:
    """Cosine similarity of two global fingerprints, refusing incomparable pairs."""

    if config.per_residue:
        raise NotImplementedError("per-residue scoring is not implemented")
    design_id, target_id = _identity(design_fingerprint), _identity(target_fingerprint)
    if design_id != target_id:
        raise ValueError(
            "fingerprint identity mismatch (config_hash, checkpoint_hash, schema version): "
            f"design {design_id} vs target {target_id}; embeddings from different "
            "encoders or feature sets are not comparable"
        )
    design_vec = _unit_vector(design_fingerprint, "design")
    target_vec = _unit_vector(target_fingerprint, "target")
    if design_vec.shape != target_vec.shape:
        raise ValueError(
            f"global_fingerprint length mismatch: {design_vec.shape} vs {target_vec.shape}"
        )
    return {"cosine": float(np.dot(design_vec, target_vec)), "compatible": True}


def _stable_id(design: dict[str, Any]) -> tuple[str, ...]:
    # Prefer an explicit id; else the M3a pair (backbone_id, design_index); else the sequence.
    if "design_id" in design:
        return (str(design["design_id"]),)
    if "backbone_id" in design:
        return (str(design["backbone_id"]), f"{int(design.get('design_index', 0)):09d}")
    return (str(design.get("sequence", "")),)


def rank_designs(
    accepted_designs: list[dict[str, Any]],
    target_fingerprint: dict[str, Any],
    fingerprinter: Fingerprinter,
    config: SurfaceSelectConfig,
) -> list[dict[str, Any]]:
    """Annotate each design with `surface_score` and `surface_rank`; keep every design.

    Designs the fingerprinter returns None for keep `surface_score=None` and sort
    last. Ties and nulls break by the design's stable id. Inputs are not mutated.
    """

    annotated: list[dict[str, Any]] = []
    for design in accepted_designs:
        fingerprint = fingerprinter(design)
        score = None if fingerprint is None else score_surface(fingerprint, target_fingerprint, config)
        cosine = None if score is None else score["cosine"]
        below = None
        if cosine is not None and config.min_cosine is not None:
            below = cosine < config.min_cosine
        annotated.append({**design, "surface_score": cosine, "below_min_cosine": below})

    annotated.sort(
        key=lambda d: (
            d["surface_score"] is None,
            0.0 if d["surface_score"] is None else -d["surface_score"],
            _stable_id(d),
        )
    )
    for rank, design in enumerate(annotated, start=1):
        design["surface_rank"] = rank
    return annotated


__all__ = ["Fingerprinter", "SurfaceSelectConfig", "rank_designs", "score_surface"]
