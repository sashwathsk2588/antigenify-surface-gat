"""Standing guard: provider chemistry reconciliation stays forbidden.

Behavior-based on purpose: the guard asserts that reconstruction and hydrogen
replacement raise, not that any particular enum member or string exists, so a
revert to classify-and-keep fails regardless of naming.
"""
from __future__ import annotations

import pytest

from antigenify_surface.preparation.reconciliation import (
    Outcome,
    classify_dropped_atom,
    classify_provider_atom,
)


def _atom(name, element="C", xyz=(0.0, 0.0, 0.0)):
    return {"atom_name": name, "element": element, "xyz_angstrom": list(xyz)}


def test_provider_heavy_atom_without_name_or_coordinate_match_raises():
    with pytest.raises(RuntimeError):
        classify_provider_atom(
            provider=_atom("CG", xyz=(5.0, 5.0, 5.0)),
            candidates=[_atom("CA")],
            candidate_indices=[0],
        )


def test_dropped_source_hydrogen_raises():
    with pytest.raises(RuntimeError):
        classify_dropped_atom(_atom("HG", element="H"))


def test_dropped_source_heavy_atom_raises():
    with pytest.raises(RuntimeError):
        classify_dropped_atom(_atom("CB"))


def test_positive_control_coordinate_preserving_rename_is_retained():
    outcome, index = classify_provider_atom(
        provider=_atom("OT1", element="O", xyz=(1.0, 2.0, 3.0)),
        candidates=[_atom("O", element="O", xyz=(1.0, 2.0, 3.0))],
        candidate_indices=[0],
    )
    assert outcome is Outcome.RETAINED and index == 0


def test_positive_control_provider_only_hydrogen_is_added():
    outcome, index = classify_provider_atom(
        provider=_atom("HB1", element="H", xyz=(9.0, 9.0, 9.0)),
        candidates=[_atom("CA")],
        candidate_indices=[0],
    )
    assert outcome is Outcome.ADDED_HYDROGEN and index is None
