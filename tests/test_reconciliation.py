import pytest

from antigenify_surface.preparation.reconciliation import (
    Outcome,
    classify_provider_atom,
    classify_dropped_atom,
)


def source(name, element="C", xyz=(0.0, 0.0, 0.0)):
    return {"atom_name": name, "element": element, "xyz_angstrom": list(xyz)}


def test_exact_name_match_is_retained():
    outcome, index = classify_provider_atom(
        provider=source("CA"), candidates=[source("CA")], candidate_indices=[0]
    )
    assert outcome is Outcome.RETAINED
    assert index == 0


def test_reconstructed_heavy_atom_is_rejected():
    # No name match and no coordinate match: the provider invented the atom.
    with pytest.raises(RuntimeError, match="reconstructed heavy atom: 'CG'"):
        classify_provider_atom(
            provider=source("CG", xyz=(5.0, 5.0, 5.0)),
            candidates=[source("CA")],
            candidate_indices=[0],
        )


def test_provider_only_hydrogen_is_still_accepted_as_added():
    outcome, index = classify_provider_atom(
        provider=source("HB1", element="H", xyz=(9.0, 9.0, 9.0)),
        candidates=[source("CA")],
        candidate_indices=[0],
    )
    assert outcome is Outcome.ADDED_HYDROGEN
    assert index is None


def test_coordinate_match_retains_a_renamed_atom():
    # PDB2PQR renames the C-terminal O to OT1 without moving it. The
    # coordinate fallback resolves this without any name-alias table.
    outcome, index = classify_provider_atom(
        provider=source("OT1", element="O", xyz=(1.0, 2.0, 3.0)),
        candidates=[source("O", element="O", xyz=(1.0, 2.0, 3.0))],
        candidate_indices=[0],
    )
    assert outcome is Outcome.RETAINED
    assert index == 0


def test_ambiguous_match_is_rejected():
    with pytest.raises(RuntimeError, match="ambiguous"):
        classify_provider_atom(
            provider=source("CA"),
            candidates=[source("CA"), source("CA")],
            candidate_indices=[0, 1],
        )


def test_replaced_source_hydrogen_is_rejected():
    with pytest.raises(RuntimeError, match="replaced source hydrogen: 'HG'"):
        classify_dropped_atom(source("HG", element="H"))


def test_dropped_heavy_atom_is_rejected():
    with pytest.raises(RuntimeError, match="heavy atom"):
        classify_dropped_atom(source("CB"))
