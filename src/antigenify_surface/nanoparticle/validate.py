"""The quality-control gates for an M4 fusion construct (gates 1 to 4).

Gates 1 and 2 are machinery checks: if they fail, ProteinMPNN did not honour the
fixed positions or the offsets are mis-mapped. Gates 3 and 4 are design
outcomes: a construct can legitimately fail them and the batch continues.

An intact gate means only that residues are present verbatim at the given
construct positions. It says nothing about expression, presentation or
immunogenicity. Likewise a passing gate 3 means only that CA coordinates agree
with the references within a threshold. A passing gate 4 means only that no two
copies have CA atoms closer than the clash cutoff; accessibility is a reported
CA distance, not a statement about any biological process.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..scaffold.geometry import aligned_rmsd, ca_coordinates
from ..scaffold.validate import epitope_preservation
from .assembly import expand_particle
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
        # A negative index would silently wrap to the subunit's tail.
        if not 0 <= reference_index < subunit.residue_count:
            raise ValueError(
                f"interface position {position} maps to subunit index "
                f"{reference_index}, outside [0, {subunit.residue_count})"
            )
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



def superposition_transform(
    mobile: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rigid transform (R, t) such that ``x @ R.T + t`` carries mobile onto target.

    Same centering and SVD construction as `aligned_rmsd` (including the
    reflection guard), but returning the transform instead of the scalar.
    """

    a = np.asarray(mobile, dtype=float)
    b = np.asarray(target, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or a.shape != b.shape:
        raise ValueError(f"coordinate shape mismatch: {a.shape} vs {b.shape}")
    mean_a = a.mean(axis=0)
    mean_b = b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - mean_a).T @ (b - mean_b))
    chirality = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, chirality]) @ u.T
    return rotation, mean_b - rotation @ mean_a


# The radius used for the reported accessibility proxy. It is a description, not
# a criterion: nothing gates on it.
ACCESSIBILITY_RADIUS = 10.0


def particle_geometry(
    monomer_ca: np.ndarray,
    operators: tuple[np.ndarray, ...],
    epitope_positions: tuple[int, ...],
    config: NanoparticleConfig,
    *,
    subunit_reference_ca: np.ndarray,
    subunit_slice: tuple[int, int],
) -> dict[str, Any]:
    """Gate 4: inter-copy clash (gating) and epitope CA distances (reported).

    The symmetry operators are rotations about the origin of the reference
    subunit's particle frame, whereas a refolded construct arrives in an
    arbitrary frame. So the construct's subunit-region CA atoms are first
    superposed onto `subunit_reference_ca`, and that same rigid transform is
    applied to every construct CA before expansion; the result is then
    independent of the refolded construct's absolute placement.

    Geometric only. A pass means the construct is not geometrically excluded; it
    is not evidence that the particle forms, which this check cannot assess.

    Accessibility is reported and never gated: it is a continuous quantity with
    no principled cutoff, so turning it into a pass/fail would invent a result.
    """

    coordinates = np.asarray(monomer_ca, dtype=float)
    residues = coordinates.shape[0]
    for position in epitope_positions:
        if not 0 <= position < residues:
            raise ValueError(
                f"epitope position {position} is outside a monomer of "
                f"{residues} residues"
            )

    region = _region(coordinates, subunit_slice, "subunit")
    rotation, translation = superposition_transform(region, subunit_reference_ca)
    coordinates = coordinates @ rotation.T + translation

    expanded = expand_particle(coordinates, operators)
    reference = expanded[0]

    # All unordered copy pairs, not just reference-vs-others: group closure is
    # not enforced on the operators, so a non-reference pair can clash even when
    # every pair involving the reference is clear. Intra-copy pairs are skipped.
    clash_count = 0
    minimum: float | None = None
    for first in range(len(expanded)):
        for second in range(first + 1, len(expanded)):
            deltas = expanded[first][:, None, :] - expanded[second][None, :, :]
            distances = np.linalg.norm(deltas, axis=-1)
            clash_count += int(np.sum(distances < config.clash_distance))
            pair_minimum = float(distances.min())
            minimum = pair_minimum if minimum is None else min(minimum, pair_minimum)

    epitope_min: float | None = None
    neighbours = 0.0
    if epitope_positions and len(expanded) > 1:
        epitope_points = reference[list(epitope_positions)]
        others = np.vstack(list(expanded[1:]))
        deltas = epitope_points[:, None, :] - others[None, :, :]
        epitope_distances = np.linalg.norm(deltas, axis=-1)
        epitope_min = float(epitope_distances.min())
        neighbours = float(
            np.mean(np.sum(epitope_distances < ACCESSIBILITY_RADIUS, axis=1))
        )

    return {
        "clash_count": clash_count,
        "min_inter_copy_distance": minimum,
        "passed": clash_count == 0,
        "epitope_min_distance": epitope_min,
        "epitope_accessibility": {
            "mean_neighbour_count": neighbours,
            "radius": ACCESSIBILITY_RADIUS,
            "note": "reported, not gated; no principled cutoff exists",
        },
    }


__all__ = [
    "ACCESSIBILITY_RADIUS",
    "epitopes_intact",
    "fold_agreement",
    "interface_intact",
    "particle_geometry",
    "superposition_transform",
]
