"""Configuration for M4 nanoparticle fusion construct generation.

Nothing here imports a heavy tool. `SubunitSpec` describes a self-assembling
subunit as data so that a different particle is a configuration change rather
than a code change.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FUSION_TERMINI = ("N", "C")


@dataclass(frozen=True)
class SubunitSpec:
    """A self-assembling subunit, described as data.

    `interface_residues` are 0-based indices into the subunit's own sequence.
    `operators` are 3x3 rotation matrices as nested lists (JSON-safe); the
    identity must be among them so the subunit appears in its own particle.
    `fusion_terminus` says which terminus of the SUBUNIT the scaffold attaches
    to: "N" puts the scaffold first in the construct, "C" puts it last.
    """

    structure_path: Path
    interface_residues: tuple[int, ...]
    operators: tuple[Any, ...]
    fusion_terminus: str
    chain: str = "A"

    def __post_init__(self) -> None:
        if self.fusion_terminus not in FUSION_TERMINI:
            raise ValueError(
                f"fusion_terminus must be one of {FUSION_TERMINI}, "
                f"got {self.fusion_terminus!r}"
            )


@dataclass(frozen=True)
class NanoparticleConfig:
    """Every knob of one M4 run; frozen so it can be hashed into provenance."""

    linker_length: int = 12
    scaffold_scrmsd_threshold: float = 2.5
    subunit_scrmsd_threshold: float = 1.5
    clash_distance: float = 3.0
    seq_per_graft: int = 4
    max_designs: int = 8
    design_seed: int = 41
    redesign_scaffold_body: bool = True

    def __post_init__(self) -> None:
        if self.linker_length < 1:
            raise ValueError("linker_length must be >= 1")
        # NaN compares False against everything, so it would slip past every
        # bound below and later reject every design silently. Refuse it here.
        for name in (
            "scaffold_scrmsd_threshold",
            "subunit_scrmsd_threshold",
            "clash_distance",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)!r}")
        if self.scaffold_scrmsd_threshold <= 0 or self.subunit_scrmsd_threshold <= 0:
            raise ValueError("scRMSD thresholds must be positive")
        # The subunit is a known structure, so its refold must agree more
        # closely than the scaffold's. A looser subunit threshold would let
        # interface distortion pass as ordinary scaffold flexibility.
        if self.subunit_scrmsd_threshold > self.scaffold_scrmsd_threshold:
            raise ValueError(
                "subunit_scrmsd_threshold must be <= scaffold_scrmsd_threshold; "
                "the subunit is a known structure and must be held tighter"
            )
        if self.clash_distance <= 0:
            raise ValueError("clash_distance must be positive")
        if self.seq_per_graft < 1:
            raise ValueError("seq_per_graft must be >= 1")
        if self.max_designs < 1:
            raise ValueError("max_designs must be >= 1")

    def as_dict(self) -> dict[str, Any]:
        """JSON-safe view, for provenance and the run report."""
        return {
            "linker_length": self.linker_length,
            "scaffold_scrmsd_threshold": self.scaffold_scrmsd_threshold,
            "subunit_scrmsd_threshold": self.subunit_scrmsd_threshold,
            "clash_distance": self.clash_distance,
            "seq_per_graft": self.seq_per_graft,
            "max_designs": self.max_designs,
            "design_seed": self.design_seed,
            "redesign_scaffold_body": self.redesign_scaffold_body,
        }


def load_config(path: Path) -> NanoparticleConfig:
    """Read a config file, rejecting unknown keys rather than ignoring them."""

    document = json.loads(Path(path).read_text())
    known = set(NanoparticleConfig().as_dict())
    unknown = sorted(set(document) - known)
    if unknown:
        raise ValueError(
            f"unknown config keys in {Path(path)}: {', '.join(unknown)}"
        )
    return NanoparticleConfig(**document)


__all__ = ["FUSION_TERMINI", "NanoparticleConfig", "SubunitSpec", "load_config"]
