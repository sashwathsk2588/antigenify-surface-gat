"""Classify prepared-structure provider atoms against their source records."""

from __future__ import annotations

import enum
from typing import Any, NoReturn

import numpy as np

from .records import record_is_hydrogen as _is_hydrogen

COORDINATE_TOLERANCE_ANGSTROM = 1e-3


class Outcome(enum.Enum):
    RETAINED = "retained_input_atom"
    RECONSTRUCTED = "provider_reconstructed_heavy_atom"
    ADDED_HYDROGEN = "provider_added_hydrogen"
    HYDROGEN_REPLACED = "source_hydrogen_replaced"


def classify_provider_atom(
    provider: dict[str, Any],
    candidates: list[dict[str, Any]],
    candidate_indices: list[int],
) -> tuple[Outcome, int | None]:
    """Return the outcome for one provider atom and the source index it maps to."""

    if len(candidates) != len(candidate_indices):
        raise ValueError("candidates and candidate_indices must have equal length")

    provider_is_hydrogen = _is_hydrogen(provider)
    same_kind = [
        (index, candidate)
        for index, candidate in zip(candidate_indices, candidates, strict=True)
        if _is_hydrogen(candidate) == provider_is_hydrogen
    ]

    name = provider["atom_name"]
    exact = [index for index, candidate in same_kind if candidate["atom_name"] == name]
    if len(exact) > 1:
        raise RuntimeError(f"provider atom name mapping is ambiguous: {name}")
    if len(exact) == 1:
        return Outcome.RETAINED, exact[0]

    # A provider rename that does not move the atom (C-terminal O to OT1) is
    # resolved here by position. No name-alias table is needed; see spec 4.1.
    coordinate = np.asarray(provider["xyz_angstrom"], dtype=np.float64)
    matches = [
        index
        for index, candidate in same_kind
        if np.allclose(
            np.asarray(candidate["xyz_angstrom"], dtype=np.float64),
            coordinate,
            rtol=0,
            atol=COORDINATE_TOLERANCE_ANGSTROM,
        )
    ]
    if len(matches) > 1:
        raise RuntimeError(f"provider coordinate mapping is ambiguous: {name}")
    if len(matches) == 1:
        return Outcome.RETAINED, matches[0]

    if provider_is_hydrogen:
        return Outcome.ADDED_HYDROGEN, None
    # Accepting a provider-invented heavy atom would be reconstruction, which the
    # cardinal rule forbids. Outcome.RECONSTRUCTED stays defined for now only
    # because other modules still reference it.
    raise RuntimeError(
        f"provider reconstructed heavy atom: {name!r} - forbidden under the cardinal rule"
    )


def classify_dropped_atom(source: dict[str, Any]) -> NoReturn:
    """Reject any source atom the provider did not emit.

    PDB2PQR always re-protonates, so a dropped source hydrogen means the
    provider replaced it; accepting that is hydrogen stripping, which the
    cardinal rule forbids. A dropped heavy atom is rejected likewise.
    """

    if _is_hydrogen(source):
        raise RuntimeError(
            f"provider replaced source hydrogen: {source.get('atom_name')!r} - forbidden"
        )
    raise RuntimeError(
        f"provider dropped input heavy atom: {source.get('atom_name')!r}"
    )


__all__ = ["Outcome", "classify_dropped_atom", "classify_provider_atom"]
