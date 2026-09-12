import json

import pytest

from antigenify_surface.neoantigen.export import SCHEMA_VERSION as NEO_SCHEMA_VERSION
from antigenify_surface.scaffold.config import ScaffoldConfig
from antigenify_surface.scaffold.layout import (
    layout_summary,
    load_epitope_pool,
    plan_layout,
    top_epitopes,
)


def epitope(sequence, rank):
    return {"patient_id": "P1", "sequence": sequence, "length": len(sequence), "start": 0,
            "gene": "G", "transcript": "T", "protein_position": 5, "hgvsp": "p.A5W",
            "vaf": 0.5, "best_allele": "HLA-A*02:01", "score": 0.9, "rank": rank,
            "wt_sequence": "A" * len(sequence), "wt_rank": rank + 2.0, "agretopicity": 2.0}


def five_epitopes():
    return [
        epitope("WCDEFGHIK", 0.1),
        epitope("YLMNPQRST", 0.2),
        epitope("FVWYACDEG", 0.3),
        epitope("HIKLMNPQR", 0.4),
        epitope("STVWYACDE", 0.5),
    ]


def test_top_epitopes_takes_the_best_ranked_first():
    pool = [epitope("AAAAAAAAA", 3.0), epitope("WWWWWWWWW", 0.5), epitope("YYYYYYYYY", 1.0)]
    picked = top_epitopes(pool, 2)
    assert [e["sequence"] for e in picked] == ["WWWWWWWWW", "YYYYYYYYY"]


def test_top_epitopes_fails_explicitly_when_the_pool_is_too_small():
    with pytest.raises(ValueError, match="needs 5"):
        top_epitopes([epitope("WCDEFGHIK", 0.1)], 5)


def test_length_is_payload_plus_body_budget():
    config = ScaffoldConfig(n_epitopes=5, flank="AAY", body_per_epitope=25)
    layout = plan_layout(top_epitopes(five_epitopes(), 5), config)
    # 5 cassettes of 3 + 9 + 3 = 75 fixed residues, plus 5 * 25 designable body.
    assert layout["length"] == 200
    assert len(layout["fixed_sequence"]) == 75
    assert len(layout["designable_positions"]) == 125


def test_short_payloads_are_raised_to_the_minimum_length():
    config = ScaffoldConfig(n_epitopes=2, flank="AAY", body_per_epitope=5)
    layout = plan_layout(top_epitopes(five_epitopes(), 2), config)
    # 30 fixed + 10 requested body = 40, below FrameDiff's trained minimum.
    assert layout["length"] == 100


def test_over_budget_requests_are_clamped_to_the_maximum_length():
    config = ScaffoldConfig(n_epitopes=5, flank="AAY", body_per_epitope=200)
    layout = plan_layout(top_epitopes(five_epitopes(), 5), config)
    assert layout["length"] == 500


def test_payload_that_cannot_fit_fails_instead_of_truncating():
    long_epitopes = [epitope("W" * 120, 0.1 * i) for i in range(1, 6)]
    config = ScaffoldConfig(n_epitopes=5, flank="AAY")
    with pytest.raises(ValueError, match="exceeds the length clamp"):
        plan_layout(long_epitopes, config)


def test_epitope_residues_sit_verbatim_at_their_assigned_positions():
    config = ScaffoldConfig(n_epitopes=5, flank="AAY", body_per_epitope=25)
    epitopes = top_epitopes(five_epitopes(), 5)
    layout = plan_layout(epitopes, config)
    for segment in layout["segments"]:
        placed = "".join(
            layout["fixed_sequence"][index]
            for index in range(segment["epitope_start"], segment["epitope_end"])
        )
        assert placed == segment["sequence"]


def test_flanks_wrap_every_epitope_on_both_sides():
    config = ScaffoldConfig(n_epitopes=5, flank="AAY", body_per_epitope=25)
    layout = plan_layout(top_epitopes(five_epitopes(), 5), config)
    for segment in layout["segments"]:
        leading = "".join(
            layout["fixed_sequence"][i]
            for i in range(segment["cassette_start"], segment["epitope_start"])
        )
        trailing = "".join(
            layout["fixed_sequence"][i]
            for i in range(segment["epitope_end"], segment["cassette_end"])
        )
        assert leading == "AAY"
        assert trailing == "AAY"


def test_cassettes_are_evenly_spaced_and_ordered_by_rank():
    config = ScaffoldConfig(n_epitopes=5, flank="AAY", body_per_epitope=25)
    layout = plan_layout(top_epitopes(five_epitopes(), 5), config)
    segments = layout["segments"]
    assert [s["rank"] for s in segments] == sorted(s["rank"] for s in segments)
    gaps = [segments[0]["cassette_start"]]
    gaps += [
        segments[i + 1]["cassette_start"] - segments[i]["cassette_end"]
        for i in range(len(segments) - 1)
    ]
    gaps.append(layout["length"] - segments[-1]["cassette_end"])
    assert sum(gaps) == 125
    assert max(gaps) - min(gaps) <= 1


def test_position_sets_partition_the_scaffold():
    config = ScaffoldConfig(n_epitopes=5, flank="AAY", body_per_epitope=25)
    layout = plan_layout(top_epitopes(five_epitopes(), 5), config)
    fixed = set(layout["epitope_positions"]) | set(layout["flank_positions"])
    designable = set(layout["designable_positions"])
    assert fixed == set(layout["fixed_sequence"])
    assert fixed.isdisjoint(designable)
    assert fixed | designable == set(range(layout["length"]))


def test_empty_epitope_sequence_is_rejected():
    config = ScaffoldConfig(n_epitopes=1)
    with pytest.raises(ValueError, match="empty sequence"):
        plan_layout([epitope("", 0.1)], config)


def test_non_residue_epitope_sequence_is_rejected():
    config = ScaffoldConfig(n_epitopes=1)
    with pytest.raises(ValueError, match="residue"):
        plan_layout([epitope("WCDEFGHIX", 0.1)], config)


def test_layout_rejects_an_epitope_count_that_disagrees_with_the_config():
    # Verified: before this guard, config.n_epitopes=2 with five epitopes silently
    # produced a 200-residue layout carrying all five.
    config = ScaffoldConfig(n_epitopes=2, flank="AAY", body_per_epitope=25)
    with pytest.raises(ValueError, match="asks for 2"):
        plan_layout(top_epitopes(five_epitopes(), 5), config)


def test_an_empty_flank_still_partitions_the_scaffold():
    config = ScaffoldConfig(n_epitopes=5, flank="", body_per_epitope=25)
    layout = plan_layout(top_epitopes(five_epitopes(), 5), config)
    # 5 bare 9-mers = 45 fixed, plus 5 * 25 body = 170.
    assert layout["length"] == 170
    assert layout["flank_positions"] == ()
    assert len(layout["epitope_positions"]) == 45
    assert len(layout["designable_positions"]) == 125
    assert set(layout["epitope_positions"]).isdisjoint(layout["designable_positions"])


def test_a_zero_body_budget_is_floored_to_the_minimum_length():
    config = ScaffoldConfig(n_epitopes=5, flank="AAY", body_per_epitope=0)
    layout = plan_layout(top_epitopes(five_epitopes(), 5), config)
    # 75 fixed with no body budget is below the 100-residue floor, so the floor
    # wins and the difference lands in the gaps as designable body.
    assert layout["length"] == 100
    assert len(layout["designable_positions"]) == 25


def test_a_layout_with_nothing_to_design_is_rejected():
    # Seven real 9-mers with no body budget: payload 105 is already past the
    # 100-residue floor, so there would be no designable positions at all.
    seven = [epitope("WCDEFGHIK", 0.1 * index) for index in range(1, 8)]
    config = ScaffoldConfig(n_epitopes=7, flank="AAY", body_per_epitope=0)
    with pytest.raises(ValueError, match="no designable positions"):
        plan_layout(seven, config)


def test_a_single_epitope_sits_between_two_balanced_gaps():
    config = ScaffoldConfig(n_epitopes=1, flank="AAY", body_per_epitope=25)
    layout = plan_layout(top_epitopes(five_epitopes(), 1), config)
    assert layout["length"] == 100
    segment = layout["segments"][0]
    leading = segment["cassette_start"]
    trailing = layout["length"] - segment["cassette_end"]
    assert abs(leading - trailing) <= 1


def test_duplicate_epitope_sequences_lay_out_deterministically():
    # The same peptide can arise from two different variants, so equal rank AND
    # equal sequence is a real case; the layout must not depend on input order.
    pool = [epitope("WCDEFGHIK", 0.2), epitope("WCDEFGHIK", 0.2), epitope("YLMNPQRST", 0.1)]
    config = ScaffoldConfig(n_epitopes=3, flank="AAY", body_per_epitope=25)
    forward = plan_layout(top_epitopes(pool, 3), config)
    backward = plan_layout(top_epitopes(list(reversed(pool)), 3), config)
    assert [s["sequence"] for s in forward["segments"]] == ["YLMNPQRST", "WCDEFGHIK", "WCDEFGHIK"]
    assert [s["sequence"] for s in forward["segments"]] == [
        s["sequence"] for s in backward["segments"]
    ]


def test_load_epitope_pool_rejects_a_pool_missing_required_keys(tmp_path):
    path = tmp_path / "P1.json"
    path.write_text(json.dumps({"schema_version": NEO_SCHEMA_VERSION, "epitopes": []}))
    with pytest.raises(ValueError, match="patient_id"):
        load_epitope_pool(path)


def test_load_epitope_pool_returns_patient_epitopes_and_hash(tmp_path):
    path = tmp_path / "P1.json"
    path.write_text(json.dumps({
        "schema_version": NEO_SCHEMA_VERSION,
        "patient_id": "P1",
        "epitope_count": 1,
        "epitopes": [epitope("WCDEFGHIK", 0.1)],
        "provenance": {"maf": {"version": "MC3", "sha256": "a" * 64}},
    }))

    patient_id, epitopes, digest = load_epitope_pool(path)

    assert patient_id == "P1"
    assert epitopes[0]["sequence"] == "WCDEFGHIK"
    assert len(digest) == 64


def test_load_epitope_pool_rejects_a_foreign_schema(tmp_path):
    path = tmp_path / "P1.json"
    path.write_text(json.dumps({"schema_version": "something-else", "patient_id": "P1",
                                "epitopes": [], "provenance": {}}))
    with pytest.raises(ValueError, match="schema_version"):
        load_epitope_pool(path)


def test_layout_summary_is_json_safe():
    config = ScaffoldConfig(n_epitopes=2, flank="AAY", body_per_epitope=25)
    layout = plan_layout(top_epitopes(five_epitopes(), 2), config)
    summary = layout_summary(layout)
    assert json.loads(json.dumps(summary, sort_keys=True))["length"] == layout["length"]
    assert "fixed_sequence" not in summary
