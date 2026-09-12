"""Configuration contract for M3a polyepitope scaffold generation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from .residues import RESIDUE_ALPHABET

# FrameDiff's vendored weights were trained on 100-500 residue monomers. Generating
# outside that window takes the weights out of distribution, so the clamp is a hard
# bound on the configurable clamp, not a default.
FRAMEDIFF_MIN_LENGTH = 100
FRAMEDIFF_MAX_LENGTH = 500


@dataclass(frozen=True)
class ScaffoldConfig:
    """Every knob of one scaffold-generation run; frozen so it can be hashed into provenance."""

    n_epitopes: int = 5
    flank: str = "AAY"
    body_per_epitope: int = 25
    min_length: int = FRAMEDIFF_MIN_LENGTH
    max_length: int = FRAMEDIFF_MAX_LENGTH
    samples_per_length: int = 10
    seq_per_sample: int = 8
    scrmsd_threshold: float = 2.0
    backbone_seed: int = 123
    design_seed: int = 38

    def __post_init__(self) -> None:
        if self.n_epitopes < 1:
            raise ValueError("n_epitopes must be >= 1")
        # An empty flank is legal: the spec makes both the flank sequence and its
        # length configurable, and zero-length is the "no flank" end of that range.
        if any(residue not in RESIDUE_ALPHABET for residue in self.flank):
            raise ValueError(
                f"flank {self.flank!r} must use uppercase single-letter residue codes"
            )
        if self.body_per_epitope < 0:
            raise ValueError("body_per_epitope must be >= 0")
        if not (
            FRAMEDIFF_MIN_LENGTH <= self.min_length <= self.max_length <= FRAMEDIFF_MAX_LENGTH
        ):
            raise ValueError(
                "length clamp must satisfy "
                f"{FRAMEDIFF_MIN_LENGTH} <= min_length <= max_length <= {FRAMEDIFF_MAX_LENGTH}"
            )
        if self.samples_per_length < 1:
            raise ValueError("samples_per_length must be >= 1")
        if self.seq_per_sample < 1:
            raise ValueError("seq_per_sample must be >= 1")
        if self.scrmsd_threshold <= 0:
            raise ValueError("scrmsd_threshold must be > 0")

    def as_dict(self) -> dict[str, Any]:
        """The config as a plain JSON-safe dict, for provenance and export."""

        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ScaffoldConfig":
        """Build a config from a dict, rejecting unknown keys rather than ignoring them."""

        known = {field.name for field in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")
        return cls(**values)


def load_config(path: Path) -> ScaffoldConfig:
    """Load a scaffold config from JSON."""

    return ScaffoldConfig.from_dict(json.loads(Path(path).read_text()))


__all__ = [
    "FRAMEDIFF_MAX_LENGTH",
    "FRAMEDIFF_MIN_LENGTH",
    "ScaffoldConfig",
    "load_config",
]
