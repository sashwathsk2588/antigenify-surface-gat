"""The quality-control gates for an M4 fusion construct (gates 1 and 2 so far).

Gates 1 and 2 are machinery checks: if they fail, ProteinMPNN did not honour the
fixed positions or the offsets are mis-mapped. Gates 3 and 4 are design
outcomes: a construct can legitimately fail them and the batch continues.

An intact gate means only that residues are present verbatim at the given
construct positions. It says nothing about expression, presentation or
immunogenicity.
"""

from __future__ import annotations

from typing import Any

from ..scaffold.validate import epitope_preservation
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


__all__ = ["epitopes_intact", "interface_intact"]
