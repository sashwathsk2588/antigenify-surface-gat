"""Plan the residue layout: top-N epitope cassettes, evenly spaced, rest designable.

Pure logic. The layout is the single source of truth for which residues are
immutable (epitope + flank) and which ProteinMPNN may design.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..neoantigen.export import SCHEMA_VERSION as NEO_SCHEMA_VERSION
from .config import ScaffoldConfig
from .residues import RESIDUE_ALPHABET


def load_epitope_pool(path: Path) -> tuple[str, list[dict[str, Any]], str]:
    """Return (patient_id, epitopes, sha256) from an M2 pool export."""

    raw = Path(path).read_bytes()
    document = json.loads(raw)
    found = document.get("schema_version")
    if found != NEO_SCHEMA_VERSION:
        raise ValueError(
            f"pool schema_version {found!r} != expected {NEO_SCHEMA_VERSION!r}"
        )
    # A cohort run loads one pool per patient, so name the offending file and key
    # rather than surfacing a bare KeyError from hundreds of iterations in.
    for key in ("patient_id", "epitopes"):
        if key not in document:
            raise ValueError(f"pool {Path(path)} is missing the {key!r} key")
    return document["patient_id"], document["epitopes"], hashlib.sha256(raw).hexdigest()


def top_epitopes(epitopes: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Return the n best-ranked epitopes, best (lowest predicted binding %rank) first.

    M2 already writes its pools rank-ascending; re-sorting keeps the layout correct
    for any caller that hands over an unsorted list. Sequence breaks rank ties so
    the layout is deterministic.
    """

    ranked = sorted(epitopes, key=lambda item: (item["rank"], item["sequence"]))
    if len(ranked) < n:
        # n_epitopes is a cohort-wide config value, not a per-patient knob, so the
        # caller has to decide what to do about this patient explicitly.
        raise ValueError(
            f"pool has {len(ranked)} epitopes but the config needs {n}; this patient "
            "cannot fill the configured payload, so skip or re-run them deliberately "
            "rather than padding it"
        )
    return ranked[:n]


def _even_gaps(total: int, slots: int) -> list[int]:
    """Split `total` designable residues across `slots` gaps as evenly as possible."""

    base, remainder = divmod(total, slots)
    return [base + (1 if index < remainder else 0) for index in range(slots)]


def plan_layout(epitopes: list[dict[str, Any]], config: ScaffoldConfig) -> dict[str, Any]:
    """Compute the scaffold length and the fixed-position map for one patient."""

    # The layout is the pipeline's source of truth for which residues are immutable,
    # and the config is what gets frozen into provenance. If the two disagree the
    # export would describe a scaffold that was never built, so refuse rather than
    # quietly laying out a different number of epitopes than was configured.
    if len(epitopes) != config.n_epitopes:
        raise ValueError(
            f"got {len(epitopes)} epitopes but the config asks for {config.n_epitopes}; "
            "select with top_epitopes(pool, config.n_epitopes) so the layout cannot "
            "silently disagree with the recorded config"
        )

    flank = config.flank
    cassettes: list[str] = []
    for index, item in enumerate(epitopes):
        sequence = item["sequence"]
        if not sequence:
            raise ValueError(f"epitope {index} has an empty sequence")
        unknown = sorted(set(sequence) - set(RESIDUE_ALPHABET))
        if unknown:
            raise ValueError(
                f"epitope {index} has non-residue characters: {', '.join(unknown)}"
            )
        cassettes.append(flank + sequence + flank)

    payload = sum(len(cassette) for cassette in cassettes)
    if payload > config.max_length:
        raise ValueError(
            f"epitope payload of {payload} residues exceeds the length clamp of "
            f"{config.max_length}; lower n_epitopes rather than truncating an epitope"
        )
    requested = payload + len(cassettes) * config.body_per_epitope
    # Clamping shrinks the designable body only; no epitope or flank residue is ever
    # dropped, and a payload that cannot fit has already been rejected above.
    length = min(max(requested, config.min_length), config.max_length)

    gaps = _even_gaps(length - payload, len(cassettes) + 1)
    segments: list[dict[str, Any]] = []
    fixed_sequence: dict[int, str] = {}
    epitope_positions: list[int] = []
    flank_positions: list[int] = []

    cursor = 0
    for index, (item, cassette) in enumerate(zip(epitopes, cassettes)):
        cursor += gaps[index]
        cassette_start = cursor
        for offset, residue in enumerate(cassette):
            fixed_sequence[cassette_start + offset] = residue
        epitope_start = cassette_start + len(flank)
        epitope_end = epitope_start + len(item["sequence"])
        cassette_end = cassette_start + len(cassette)
        epitope_positions.extend(range(epitope_start, epitope_end))
        flank_positions.extend(range(cassette_start, epitope_start))
        flank_positions.extend(range(epitope_end, cassette_end))
        segments.append(
            {
                "index": index,
                "sequence": item["sequence"],
                "rank": item["rank"],
                "best_allele": item["best_allele"],
                "gene": item["gene"],
                "hgvsp": item["hgvsp"],
                "epitope_start": epitope_start,
                "epitope_end": epitope_end,
                "cassette_start": cassette_start,
                "cassette_end": cassette_end,
                "flank": flank,
            }
        )
        cursor = cassette_end

    if cursor + gaps[-1] != length:
        raise RuntimeError(
            f"layout invariant broken: cassettes and gaps span {cursor + gaps[-1]} "
            f"residues, expected {length}"
        )

    designable = tuple(index for index in range(length) if index not in fixed_sequence)
    # Reachable with ordinary inputs: seven 9-mers with body_per_epitope=0 gives a
    # 105-residue payload at or above min_length, leaving nothing to design. That
    # scaffold would sail through design (ProteinMPNN returns the fixed residues)
    # and through validation (the epitopes are trivially preserved), and would then
    # be reported as a "designable scaffold" when nothing was designed. Refuse here,
    # before any GPU time is spent.
    if not designable:
        raise ValueError(
            f"layout of {length} residues leaves no designable positions; raise "
            "body_per_epitope or lower n_epitopes so there is a scaffold body to design"
        )

    return {
        "length": length,
        "n_epitopes": len(cassettes),
        "flank": flank,
        "segments": segments,
        "fixed_sequence": fixed_sequence,
        "epitope_positions": tuple(epitope_positions),
        "flank_positions": tuple(flank_positions),
        "designable_positions": designable,
    }


def layout_summary(layout: dict[str, Any]) -> dict[str, Any]:
    """The JSON-safe part of a layout: no int-keyed maps, no per-residue index lists."""

    return {
        "length": layout["length"],
        "n_epitopes": layout["n_epitopes"],
        "flank": layout["flank"],
        "segments": layout["segments"],
    }


__all__ = ["layout_summary", "load_epitope_pool", "plan_layout", "top_epitopes"]
