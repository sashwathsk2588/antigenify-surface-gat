import pytest

from antigenify_surface.scaffold.config import ScaffoldConfig
from antigenify_surface.scaffold.layout import plan_layout, top_epitopes
from antigenify_surface.scaffold.validate import (
    epitope_preservation,
    evaluate_design,
    flanks_preserved,
)


def epitope(sequence, rank):
    return {"patient_id": "P1", "sequence": sequence, "length": len(sequence), "start": 0,
            "gene": "G", "transcript": "T", "protein_position": 5, "hgvsp": "p.A5W",
            "vaf": 0.5, "best_allele": "HLA-A*02:01", "score": 0.9, "rank": rank,
            "wt_sequence": "A" * len(sequence), "wt_rank": rank + 2.0, "agretopicity": 2.0}


@pytest.fixture
def layout():
    config = ScaffoldConfig(n_epitopes=2, flank="AAY", body_per_epitope=25)
    pool = [epitope("WCDEFGHIK", 0.1), epitope("YLMNPQRST", 0.2)]
    return plan_layout(top_epitopes(pool, 2), config)


def faithful_sequence(layout):
    """A design that carries every fixed residue verbatim, G everywhere else."""
    return "".join(
        layout["fixed_sequence"].get(index, "G") for index in range(layout["length"])
    )


def mutate(sequence, index, residue):
    return sequence[:index] + residue + sequence[index + 1:]


def test_a_verbatim_design_passes_preservation(layout):
    result = epitope_preservation(faithful_sequence(layout), layout)

    assert result["preserved"] is True
    assert result["violations"] == []


def test_a_single_altered_epitope_residue_is_caught(layout):
    segment = layout["segments"][0]
    index = segment["epitope_start"] + 3
    broken = mutate(faithful_sequence(layout), index, "P")

    result = epitope_preservation(broken, layout)

    assert result["preserved"] is False
    assert len(result["violations"]) == 1
    violation = result["violations"][0]
    assert violation["index"] == 0
    assert violation["expected"] == segment["sequence"]
    assert violation["observed"] != segment["sequence"]
    assert violation["observed"][3] == "P"


def test_every_epitope_position_is_checked(layout):
    segment = layout["segments"][1]
    broken = mutate(faithful_sequence(layout), segment["epitope_end"] - 1, "P")

    result = epitope_preservation(broken, layout)

    assert result["preserved"] is False
    assert [v["index"] for v in result["violations"]] == [1]


def test_a_wrong_length_design_is_rejected_not_sliced(layout):
    with pytest.raises(ValueError, match="!= layout length"):
        epitope_preservation("G" * (layout["length"] - 1), layout)


def test_all_altered_epitopes_are_recorded_in_segment_order(layout):
    # epitope_violations is what the export carries and a researcher reads on
    # rejection, so a design that breaks two epitopes must record both, in order.
    seg0, seg1 = layout["segments"][0], layout["segments"][1]
    broken = faithful_sequence(layout)
    broken = mutate(broken, seg0["epitope_start"] + 1, "P")
    broken = mutate(broken, seg1["epitope_start"] + 1, "P")

    result = epitope_preservation(broken, layout)

    assert result["preserved"] is False
    assert [v["index"] for v in result["violations"]] == [0, 1]
    assert result["violations"][0]["expected"] == seg0["sequence"]
    assert result["violations"][1]["expected"] == seg1["sequence"]
    assert all(v["observed"] != v["expected"] for v in result["violations"])


def test_an_altered_flank_does_not_hide_as_an_epitope_failure(layout):
    segment = layout["segments"][0]
    broken = mutate(faithful_sequence(layout), segment["cassette_start"], "P")

    assert epitope_preservation(broken, layout)["preserved"] is True
    assert flanks_preserved(broken, layout) is False


def test_flanks_are_preserved_in_a_faithful_design(layout):
    assert flanks_preserved(faithful_sequence(layout), layout) is True


def design_record(layout):
    return {"backbone_id": "bb0", "design_index": 2, "mpnn_score": 1.5,
            "sequence": faithful_sequence(layout)}


def test_a_preserved_and_self_consistent_design_is_accepted(layout):
    record = evaluate_design(design_record(layout), 1.2, layout, threshold=2.0)

    assert record["accepted"] is True
    assert record["epitopes_preserved"] is True
    assert record["self_consistent"] is True
    assert record["scrmsd"] == 1.2
    # The design fields survive the merge.
    assert record["backbone_id"] == "bb0"
    assert record["design_index"] == 2
    assert record["mpnn_score"] == 1.5


def test_the_threshold_is_inclusive(layout):
    record = evaluate_design(design_record(layout), 2.0, layout, threshold=2.0)
    assert record["self_consistent"] is True


def test_a_design_above_the_threshold_is_not_accepted(layout):
    record = evaluate_design(design_record(layout), 2.5, layout, threshold=2.0)

    assert record["self_consistent"] is False
    assert record["accepted"] is False
    assert record["epitopes_preserved"] is True


def test_a_preservation_failure_is_never_accepted_however_good_the_scrmsd(layout):
    segment = layout["segments"][0]
    broken = dict(
        design_record(layout),
        sequence=mutate(faithful_sequence(layout), segment["epitope_start"], "P"),
    )

    record = evaluate_design(broken, 0.1, layout, threshold=2.0)

    assert record["self_consistent"] is True
    assert record["epitopes_preserved"] is False
    assert record["accepted"] is False
