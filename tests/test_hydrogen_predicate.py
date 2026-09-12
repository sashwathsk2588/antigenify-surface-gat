"""Pin the single hydrogen predicate shared by chemistry and reconciliation."""

import pytest

from antigenify_surface.preparation import chemistry, reconciliation
from antigenify_surface.preparation.records import record_is_hydrogen


def record(name, element):
    return {"atom_name": name, "element": element, "xyz_angstrom": [0.0, 0.0, 0.0]}


@pytest.mark.parametrize(
    ("name", "element", "expected"),
    [
        ("H", "H", True),
        ("HG", "H", True),
        ("1HB", "H", True),  # leading digit is a PDB v2 hydrogen name
        ("h", "h", True),  # case-insensitive
        ("CA", "C", False),
        ("OT1", "O", False),
        ("SG", "S", False),
        # Inconsistent element/name pairs: either signal is enough to call the
        # atom a hydrogen, so the wider net wins and both callers agree.
        ("HG", "C", True),
        ("CA", "H", True),
        # Missing fields are tolerated and read as "not hydrogen".
        ("CA", "", False),
        ("", "", False),
    ],
)
def test_record_is_hydrogen(name, element, expected):
    assert record_is_hydrogen(record(name, element)) is expected


def test_missing_keys_are_not_hydrogen():
    assert record_is_hydrogen({}) is False
    assert record_is_hydrogen({"atom_name": "CA"}) is False
    assert record_is_hydrogen({"element": "H"}) is True


def test_chemistry_and_reconciliation_share_one_predicate():
    assert chemistry._is_hydrogen is record_is_hydrogen
    assert reconciliation._is_hydrogen is record_is_hydrogen


def test_inconsistent_source_element_is_still_matched_by_kind():
    # A source atom named HG but declared as element C is treated as a hydrogen
    # by the shared predicate, so a provider hydrogen at the same name resolves
    # to it instead of being silently classified as an added hydrogen.
    outcome, index = reconciliation.classify_provider_atom(
        provider=record("HG", "H"),
        candidates=[record("HG", "C")],
        candidate_indices=[0],
    )
    assert outcome is reconciliation.Outcome.RETAINED
    assert index == 0
