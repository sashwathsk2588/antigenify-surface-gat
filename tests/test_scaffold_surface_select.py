"""GPU-free tests for surface-select scoring and ranking (embedding cosine only)."""

from __future__ import annotations

import pytest

from antigenify_surface.scaffold.fakes import fake_fingerprint, fake_fingerprinter
from antigenify_surface.scaffold.surface_select import (
    SurfaceSelectConfig,
    rank_designs,
    score_surface,
)

CFG = SurfaceSelectConfig()


def test_identical_fingerprints_have_cosine_one():
    fp = fake_fingerprint([1.0, 2.0, 3.0])
    result = score_surface(fp, fake_fingerprint([1.0, 2.0, 3.0]), CFG)
    assert result["cosine"] == pytest.approx(1.0)
    assert result["compatible"] is True


def test_orthogonal_fingerprints_have_cosine_zero():
    result = score_surface(fake_fingerprint([1, 0]), fake_fingerprint([0, 1]), CFG)
    assert result["cosine"] == pytest.approx(0.0, abs=1e-9)


def test_cosine_is_scale_invariant():
    result = score_surface(fake_fingerprint([2, 0]), fake_fingerprint([9, 0]), CFG)
    assert result["cosine"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "override", [{"config_hash": "other"}, {"checkpoint_hash": "other"}, {"schema_version": "other"}]
)
def test_mismatched_identity_is_refused(override):
    with pytest.raises(ValueError, match="mismatch"):
        score_surface(fake_fingerprint([1, 0]), fake_fingerprint([1, 0], **override), CFG)


def test_zero_norm_is_refused():
    with pytest.raises(ValueError, match="zero-norm"):
        score_surface(fake_fingerprint([0, 0]), fake_fingerprint([1, 0]), CFG)


def test_non_finite_fingerprint_is_refused():
    with pytest.raises(ValueError, match="non-finite"):
        score_surface(fake_fingerprint([float("nan"), 1.0]), fake_fingerprint([1.0, 0.0]), CFG)


def test_length_mismatch_is_refused():
    with pytest.raises(ValueError, match="length mismatch"):
        score_surface(fake_fingerprint([1.0, 0.0]), fake_fingerprint([1.0, 0.0, 0.0]), CFG)


def _designs():
    return [
        {"backbone_id": "b", "design_index": 0, "vec": [0, 1]},
        {"backbone_id": "b", "design_index": 1, "vec": [1, 0]},
        {"backbone_id": "b", "design_index": 2, "vec": None},
        {"backbone_id": "b", "design_index": 3, "vec": [1, 0]},
    ]


def test_rank_orders_by_descending_cosine_nulls_last_and_retained():
    target = fake_fingerprint([1, 0])
    ranked = rank_designs(_designs(), target, fake_fingerprinter(), CFG)
    assert len(ranked) == 4
    assert [d["design_index"] for d in ranked] == [1, 3, 0, 2]
    assert [d["surface_rank"] for d in ranked] == [1, 2, 3, 4]
    assert ranked[-1]["surface_score"] is None
    assert ranked[0]["surface_score"] == pytest.approx(1.0)


def test_rank_is_deterministic_under_input_order():
    target = fake_fingerprint([1, 0])
    forward = rank_designs(_designs(), target, fake_fingerprinter(), CFG)
    backward = rank_designs(list(reversed(_designs())), target, fake_fingerprinter(), CFG)
    assert [d["design_index"] for d in forward] == [d["design_index"] for d in backward]


def test_min_cosine_marks_but_does_not_drop():
    target = fake_fingerprint([1, 0])
    ranked = rank_designs(
        _designs(), target, fake_fingerprinter(), SurfaceSelectConfig(min_cosine=0.5)
    )
    assert len(ranked) == 4
    assert {d["design_index"]: d["below_min_cosine"] for d in ranked} == {
        0: True, 1: False, 2: None, 3: False,
    }


def test_inputs_are_not_mutated():
    designs = _designs()
    rank_designs(designs, fake_fingerprint([1, 0]), fake_fingerprinter(), CFG)
    assert all("surface_rank" not in d for d in designs)


def test_per_residue_flag_is_not_implemented_loudly():
    with pytest.raises(NotImplementedError):
        score_surface(
            fake_fingerprint([1, 0]), fake_fingerprint([1, 0]), SurfaceSelectConfig(per_residue=True)
        )


def test_config_rejects_bad_threshold():
    with pytest.raises(ValueError):
        SurfaceSelectConfig(min_cosine=2.0)
