"""The quality-control gates for an M4 fusion construct (gates 1 to 3 so far).

Gates 1 and 2 are machinery checks: if they fail, ProteinMPNN did not honour the
fixed positions or the offsets are mis-mapped. Gates 3 and 4 are design
outcomes: a construct can legitimately fail them and the batch continues.

An intact gate means only that residues are present verbatim at the given
construct positions. It says nothing about expression, presentation or
immunogenicity. Likewise a passing gate 3 means only that CA coordinates agree
with the references within a threshold.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..scaffold.geometry import aligned_rmsd, ca_coordinates
from ..scaffold.validate import epitope_preservation
from .config import NanoparticleConfig
from .subunit import LoadedSubunit


def epitopes_intact(sequence: str, layout: dict[str, Any]) -> dict[str, Any]:
    """Gate 1: every epitope residue verbatim at its construct position.

    Delegates to M3a, which the construct layout is shaped to accept unchanged.
    """
    return epitope_preservation(sequence, layout)


def interface_intact(
    sequence: str,
    interface_positions: tuple[int, ...],
    subunit: LoadedSubunit,
    subunit_offset: int,
) -> dict[str, Any]:
    """Gate 2: every interface residue identical to the reference subunit."""

    expected_length = subunit_offset + subunit.residue_count
    if len(sequence) < expected_length:
        raise ValueError(
            f"construct sequence is {len(sequence)} residues but the subunit "
            f"ends at position {expected_length}"
        )
    violations: list[dict[str, Any]] = []
    for position in interface_positions:
        reference_index = position - subunit_offset
        expected = subunit.sequence[reference_index]
        observed = sequence[position]
        if observed != expected:
            violations.append(
                {
                    "construct_position": position,
                    "subunit_position": reference_index,
                    "expected": expected,
                    "observed": observed,
                }
            )
    return {"preserved": not violations, "violations": violations}


def _region(coordinates: np.ndarray, bounds: tuple[int, int], name: str) -> np.ndarray:
    start, end = bounds
    if not 0 <= start < end <= coordinates.shape[0]:
        raise ValueError(
            f"{name} slice {bounds} is outside a refolded construct of "
            f"{coordinates.shape[0]} residues"
        )
    return coordinates[start:end]


def fold_agreement(
    refolded_pdb_text: str,
    scaffold_reference_pdb_text: str,
    subunit_reference_pdb_text: str,
    scaffold_slice: tuple[int, int],
    subunit_slice: tuple[int, int],
    config: NanoparticleConfig,
) -> dict[str, Any]:
    """Gate 3: two independent scRMSD measurements, two independent thresholds.

    A single whole-construct value would conflate scaffold flexibility with
    interface distortion: a floppy scaffold could mask a disturbed interface, or
    a rigid one could hide it. The references differ too - the scaffold is
    compared against the backbone it was designed on, the subunit against its
    characterized structure.
    """

    refolded = ca_coordinates(refolded_pdb_text)
    scaffold_reference = ca_coordinates(scaffold_reference_pdb_text)
    subunit_reference = ca_coordinates(subunit_reference_pdb_text)

    scaffold_region = _region(refolded, scaffold_slice, "scaffold")
    subunit_region = _region(refolded, subunit_slice, "subunit")

    if scaffold_reference.shape[0] != scaffold_region.shape[0]:
        raise ValueError(
            f"scaffold reference has {scaffold_reference.shape[0]} residues but "
            f"its construct region has {scaffold_region.shape[0]}"
        )
    if subunit_reference.shape[0] != subunit_region.shape[0]:
        raise ValueError(
            f"subunit reference has {subunit_reference.shape[0]} residues but "
            f"its construct region has {subunit_region.shape[0]}"
        )

    scaffold_scrmsd = aligned_rmsd(scaffold_region, scaffold_reference)
    subunit_scrmsd = aligned_rmsd(subunit_region, subunit_reference)
    scaffold_pass = scaffold_scrmsd <= config.scaffold_scrmsd_threshold
    subunit_pass = subunit_scrmsd <= config.subunit_scrmsd_threshold
    return {
        "scaffold_scrmsd": scaffold_scrmsd,
        "subunit_scrmsd": subunit_scrmsd,
        "scaffold_pass": scaffold_pass,
        "subunit_pass": subunit_pass,
        "passed": scaffold_pass and subunit_pass,
    }


__all__ = ["epitopes_intact", "fold_agreement", "interface_intact"]
