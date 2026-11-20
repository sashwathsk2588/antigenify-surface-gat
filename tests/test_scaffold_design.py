from pathlib import Path

import pytest

from antigenify_surface.scaffold.config import ScaffoldConfig
from antigenify_surface.scaffold.design import (
    design_sequences,
    fixed_positions,
    residue_letters,
    stamp_fixed_sequence,
)
from antigenify_surface.scaffold.fakes import (
    fake_backbone_pdb,
    fake_designer,
)
from antigenify_surface.scaffold.geometry import ca_coordinates
from antigenify_surface.scaffold.layout import plan_layout, top_epitopes


def epitope(sequence, rank):
    return {"patient_id": "P1", "sequence": sequence, "length": len(sequence), "start": 0,
            "gene": "G", "transcript": "T", "protein_position": 5, "hgvsp": "p.A5W",
            "vaf": 0.5, "best_allele": "HLA-A*02:01", "score": 0.9, "rank": rank,
            "wt_sequence": "A" * len(sequence), "wt_rank": rank + 2.0, "agretopicity": 2.0}


@pytest.fixture
def layout():
    config = ScaffoldConfig(n_epitopes=2, flank="AAY", body_per_epitope=25)
    pool = [epitope("WCDEFGHIK", 0.1), epitope("YLMNPQRST", 0.2), epitope("FVWYACDEG", 0.3)]
    return plan_layout(top_epitopes(pool, 2), config)


@pytest.fixture
def long_layout():
    """A 200-residue layout, matching the real backbone fixture's length.

    configs/scaffold.json's five 9-mers, AAY flanks and body_per_epitope=25 give
    5*(3+9+3) + 5*25 = 200, which is why the committed backbone is bb_len200.
    """

    config = ScaffoldConfig(n_epitopes=5, flank="AAY", body_per_epitope=25)
    pool = [
        epitope("WCDEFGHIK", 0.1),
        epitope("YLMNPQRST", 0.2),
        epitope("FVWYACDEG", 0.3),
        epitope("HKRDENQST", 0.4),
        epitope("KMFPSTWYV", 0.5),
    ]
    return plan_layout(top_epitopes(pool, 5), config)


@pytest.fixture
def real_framediff_backbone():
    """A real FrameDiff backbone from the 2026-11-20 A40 run, committed as evidence.

    GPU-free: this is a text file in the repository, not a generated structure. It
    is here so the real residue numbering is exercised by the suite; the fakes
    cannot supply that, which is how the numbering defect reached a pod.
    """

    path = (
        Path(__file__).resolve().parents[1]
        / "docs/evidence/2026-11-20-a40/out/backbones"
        / "SYNTHETIC-SMOKE-01/bb_len200_seed123_0.pdb"
    )
    return path.read_text()


def test_residue_letters_reads_the_sequence_a_pdb_carries():
    assert residue_letters(fake_backbone_pdb(4)) == "AAAA"


def test_residue_letters_rejects_an_unknown_residue_name():
    bad = fake_backbone_pdb(1).replace("ALA", "XXX")
    with pytest.raises(ValueError, match="unknown residue name"):
        residue_letters(bad)


def test_stamping_writes_the_fixed_residues_and_leaves_the_rest_alone(layout):
    stamped = stamp_fixed_sequence(fake_backbone_pdb(layout["length"]), layout)

    sequence = residue_letters(stamped)
    assert len(sequence) == layout["length"]
    for index, residue in layout["fixed_sequence"].items():
        assert sequence[index] == residue
    for index in layout["designable_positions"]:
        assert sequence[index] == "A"


def test_stamping_puts_each_epitope_verbatim_at_its_position(layout):
    sequence = residue_letters(stamp_fixed_sequence(fake_backbone_pdb(layout["length"]), layout))
    for segment in layout["segments"]:
        assert sequence[segment["epitope_start"]:segment["epitope_end"]] == segment["sequence"]


def test_stamping_does_not_disturb_coordinates(layout):
    pdb = fake_backbone_pdb(layout["length"])
    before = ca_coordinates(pdb)
    after = ca_coordinates(stamp_fixed_sequence(pdb, layout))
    assert before.shape == after.shape
    assert (before == after).all()


def test_stamping_rejects_a_backbone_of_the_wrong_length(layout):
    with pytest.raises(ValueError, match="layout expects"):
        stamp_fixed_sequence(fake_backbone_pdb(layout["length"] - 1), layout)


def renumber(pdb_text, start):
    """Rewrite every residue line's number so the chain begins at `start`."""

    lines = []
    for line in pdb_text.splitlines():
        if line[:6].strip() in {"ATOM", "HETATM"}:
            current = int(line[22:26])
            line = line[:22] + f"{current - 1 + start:>4}" + line[26:]
        lines.append(line)
    return "\n".join(lines) + "\n"


def test_stamping_accepts_the_zero_based_numbering_framediff_writes(layout):
    # FrameDiff's save_traj numbers residues 0..L-1, not 1..L. The 2026-11-20 pod
    # run failed here (docs/evidence/2026-11-20-a40), and no fake caught it because
    # fake_backbone_pdb numbers from 1.
    pdb = renumber(fake_backbone_pdb(layout["length"]), 0)

    sequence = residue_letters(stamp_fixed_sequence(pdb, layout))
    for segment in layout["segments"]:
        assert sequence[segment["epitope_start"]:segment["epitope_end"]] == segment["sequence"]
    for index in layout["designable_positions"]:
        assert sequence[index] == "A"


def test_stamping_accepts_an_arbitrary_contiguous_start(layout):
    # The offset is read from the backbone, so any contiguous ascending run works:
    # ProteinMPNN indexes fixed positions from the first residue present, not by
    # the residue number itself (protein_mpnn_utils.py:103,290).
    pdb = renumber(fake_backbone_pdb(layout["length"]), 57)

    sequence = residue_letters(stamp_fixed_sequence(pdb, layout))
    for segment in layout["segments"]:
        assert sequence[segment["epitope_start"]:segment["epitope_end"]] == segment["sequence"]


def test_stamping_rejects_a_gap_in_the_residue_numbering(layout):
    # Load-bearing: a gap makes ProteinMPNN insert a GAP residue and shift every
    # later fixed position, so this cannot be relaxed along with the start offset.
    pdb = fake_backbone_pdb(layout["length"])
    lines = pdb.splitlines()
    lines[0] = lines[0][:22] + "9999" + lines[0][26:]
    with pytest.raises(ValueError, match="contiguously"):
        stamp_fixed_sequence("\n".join(lines) + "\n", layout)


def test_stamping_rejects_descending_residue_numbering(layout):
    pdb = fake_backbone_pdb(layout["length"])
    reversed_lines = list(reversed(pdb.splitlines()))
    with pytest.raises(ValueError, match="contiguously"):
        stamp_fixed_sequence("\n".join(reversed_lines) + "\n", layout)


def test_stamping_maps_a_real_framediff_backbone(real_framediff_backbone, long_layout):
    # The regression this file exists to prevent: a stand-in that satisfies an
    # invariant the real tool violates. This reads the actual backbone the
    # 2026-11-20 A40 run produced, so the real numbering is in the loop.
    numbers = [
        int(line[22:26])
        for line in real_framediff_backbone.splitlines()
        if line[:6].strip() == "ATOM" and line[12:16].strip() == "CA"
    ]
    assert numbers == list(range(0, long_layout["length"])), "fixture is not 0-based"

    sequence = residue_letters(stamp_fixed_sequence(real_framediff_backbone, long_layout))
    assert len(sequence) == long_layout["length"]
    for segment in long_layout["segments"]:
        assert sequence[segment["epitope_start"]:segment["epitope_end"]] == segment["sequence"]


def test_fixed_positions_are_one_based_and_per_chain(layout):
    mapped = fixed_positions(layout)
    assert set(mapped) == {"A"}
    assert mapped["A"] == sorted(index + 1 for index in layout["fixed_sequence"])
    assert min(mapped["A"]) >= 1
    assert max(mapped["A"]) <= layout["length"]


def test_fixed_positions_honours_the_chain_letter(layout):
    assert set(fixed_positions(layout, chain="B")) == {"B"}


def test_design_sequences_passes_the_stamped_pdb_and_fixed_positions(layout):
    seen = {}

    def recording_designer(pdb_text, fixed, num_sequences, seed):
        seen.update(pdb_text=pdb_text, fixed=fixed, num_sequences=num_sequences, seed=seed)
        return [{"sequence": residue_letters(pdb_text), "score": 1.25}]

    config = ScaffoldConfig(n_epitopes=2, seq_per_sample=1, design_seed=7)
    backbone = {"backbone_id": "bb0", "pdb_text": fake_backbone_pdb(layout["length"])}

    designs = design_sequences(backbone, layout, config, recording_designer)

    assert seen["num_sequences"] == 1
    assert seen["seed"] == 7
    assert seen["fixed"] == fixed_positions(layout)
    assert residue_letters(seen["pdb_text"])[layout["segments"][0]["epitope_start"]] == "W"
    assert designs[0]["backbone_id"] == "bb0"
    assert designs[0]["design_index"] == 0
    assert designs[0]["mpnn_score"] == 1.25


def test_design_sequences_returns_one_record_per_requested_sequence(layout):
    config = ScaffoldConfig(n_epitopes=2, seq_per_sample=3)
    backbone = {"backbone_id": "bb0", "pdb_text": fake_backbone_pdb(layout["length"])}

    designs = design_sequences(backbone, layout, config, fake_designer)

    assert [d["design_index"] for d in designs] == [0, 1, 2]
    assert all(len(d["sequence"]) == layout["length"] for d in designs)


def test_design_sequences_rejects_a_sequence_of_the_wrong_length(layout):
    def short_designer(pdb_text, fixed, num_sequences, seed):
        return [{"sequence": "ACDEF"}]

    config = ScaffoldConfig(n_epitopes=2, seq_per_sample=1)
    backbone = {"backbone_id": "bb0", "pdb_text": fake_backbone_pdb(layout["length"])}
    with pytest.raises(ValueError, match="!= layout length"):
        design_sequences(backbone, layout, config, short_designer)


def test_design_sequences_tolerates_a_designer_without_scores(layout):
    def scoreless_designer(pdb_text, fixed, num_sequences, seed):
        return [{"sequence": residue_letters(pdb_text)}]

    config = ScaffoldConfig(n_epitopes=2, seq_per_sample=1)
    backbone = {"backbone_id": "bb0", "pdb_text": fake_backbone_pdb(layout["length"])}
    assert design_sequences(backbone, layout, config, scoreless_designer)[0]["mpnn_score"] is None


def test_design_sequences_rejects_a_non_canonical_sequence(layout):
    # Verified: without this check a body of 'X' with the epitopes intact was
    # accepted, and would have reached the export as an accepted design.
    def garbage_designer(pdb_text, fixed, num_sequences, seed):
        return [{"sequence": "".join(
            layout["fixed_sequence"].get(index, "X")
            for index in range(layout["length"])
        )}]

    config = ScaffoldConfig(n_epitopes=2, seq_per_sample=1)
    backbone = {"backbone_id": "bb0", "pdb_text": fake_backbone_pdb(layout["length"])}
    with pytest.raises(ValueError, match="non-residue characters"):
        design_sequences(backbone, layout, config, garbage_designer)


def test_the_fake_designer_honours_fixed_positions_like_proteinmpnn(layout):
    config = ScaffoldConfig(n_epitopes=2, seq_per_sample=1)
    backbone = {"backbone_id": "bb0", "pdb_text": fake_backbone_pdb(layout["length"])}

    sequence = design_sequences(backbone, layout, config, fake_designer)[0]["sequence"]

    for segment in layout["segments"]:
        assert sequence[segment["epitope_start"]:segment["epitope_end"]] == segment["sequence"]
    for index in layout["designable_positions"]:
        assert sequence[index] == "G"


def test_stamping_rejects_a_ligand_bearing_pdb():
    """Task 11 is where real all-atom PDBs could first reach the stamper.

    A calcium ion's HETATM record carries atom name "CA" too, so it would be
    read as a residue. `design.py` documents all-atom input as out of scope;
    this pins that it fails loudly instead of mis-stamping.
    """
    config = ScaffoldConfig(n_epitopes=2, flank="AAY", body_per_epitope=25)
    pool = [epitope("WCDEFGHIK", 0.1), epitope("YLMNPQRST", 0.2)]
    layout = plan_layout(top_epitopes(pool, 2), config)
    pdb = fake_backbone_pdb(layout["length"])
    ion = (
        "HETATM  999 CA    CA A 999      10.000  10.000  10.000  1.00  0.00          CA"
    )
    with pytest.raises(ValueError):
        stamp_fixed_sequence(pdb + ion + "\n", layout)


MPNN_FASTA = """>backbone, score=1.0184, global_score=1.0184, fixed_chains=[], designed_chains=['A'], model_name=v_48_020, git_hash=abc, seed=38
AAAWCDEFGHIKAAA
>T=0.1, sample=1, score=0.8123, global_score=0.9001, seq_recovery=0.3333
GGGWCDEFGHIKGGG
>T=0.1, sample=2, score=0.7456, global_score=0.8500, seq_recovery=0.4000
GGAWCDEFGHIKAGG
"""


def test_parse_mpnn_fasta_drops_the_native_record_and_keeps_the_designs():
    from antigenify_surface.scaffold.design import parse_mpnn_fasta

    designs = parse_mpnn_fasta(MPNN_FASTA)

    assert [d["sequence"] for d in designs] == ["GGGWCDEFGHIKGGG", "GGAWCDEFGHIKAGG"]
    assert designs[0]["score"] == pytest.approx(0.8123)
    assert designs[1]["score"] == pytest.approx(0.7456)


def test_parse_mpnn_fasta_strips_chain_break_markers():
    from antigenify_surface.scaffold.design import parse_mpnn_fasta

    text = MPNN_FASTA.replace("GGGWCDEFGHIKGGG", "GGGWCDEF/GHIKGGG")
    assert parse_mpnn_fasta(text)[0]["sequence"] == "GGGWCDEFGHIKGGG"


def test_parse_mpnn_fasta_rejects_a_fasta_with_no_designs():
    from antigenify_surface.scaffold.design import parse_mpnn_fasta

    with pytest.raises(ValueError, match="no designed sequences"):
        parse_mpnn_fasta(">backbone, score=1.0\nAAAWCDEFGHIKAAA\n")


def test_proteinmpnn_designer_names_the_missing_script(tmp_path):
    from antigenify_surface.scaffold.design import proteinmpnn_designer

    with pytest.raises(RuntimeError, match="protein_mpnn_run.py"):
        proteinmpnn_designer(mpnn_dir=tmp_path)


def staged_mpnn_dir(tmp_path):
    """The two paths `proteinmpnn_designer` checks, so the builder can be exercised.

    Nothing here is ProteinMPNN: the subprocess call itself is replaced in the tests
    below, which are about the timeout plumbing and never run the real tool.
    """

    (tmp_path / "protein_mpnn_run.py").write_text("")
    return tmp_path


def test_proteinmpnn_designer_passes_its_timeout_to_the_subprocess(tmp_path, monkeypatch):
    import subprocess

    from antigenify_surface.scaffold import design as design_module
    from antigenify_surface.scaffold.design import proteinmpnn_designer

    recorded = {}

    def fake_run(command, **kwargs):
        recorded.update(kwargs)
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(design_module.subprocess, "run", fake_run)
    designer = proteinmpnn_designer(mpnn_dir=staged_mpnn_dir(tmp_path), timeout=12.0)

    with pytest.raises(RuntimeError):
        designer("ATOM\n", {"A": [1]}, 1, 0)

    assert recorded["timeout"] == 12.0


def test_proteinmpnn_designer_defaults_to_no_timeout(tmp_path, monkeypatch):
    from antigenify_surface.scaffold import design as design_module
    from antigenify_surface.scaffold.design import proteinmpnn_designer

    recorded = {}

    def fake_run(command, **kwargs):
        recorded.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr(design_module.subprocess, "run", fake_run)
    designer = proteinmpnn_designer(mpnn_dir=staged_mpnn_dir(tmp_path))

    with pytest.raises(RuntimeError, match="stop here"):
        designer("ATOM\n", {"A": [1]}, 1, 0)

    assert recorded["timeout"] is None


def test_proteinmpnn_designer_names_proteinmpnn_and_the_budget_on_a_timeout(
    tmp_path, monkeypatch
):
    import subprocess

    from antigenify_surface.scaffold import design as design_module
    from antigenify_surface.scaffold.design import proteinmpnn_designer

    def fake_run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(design_module.subprocess, "run", fake_run)
    designer = proteinmpnn_designer(mpnn_dir=staged_mpnn_dir(tmp_path), timeout=7.5)

    with pytest.raises(RuntimeError, match="ProteinMPNN timed out after 7.5s"):
        designer("ATOM\n", {"A": [1]}, 1, 0)


def test_proteinmpnn_designer_keeps_the_output_of_a_timed_out_call(tmp_path, monkeypatch):
    # Whatever the tool managed to say before the budget ran out is the only
    # evidence of why it wedged, so it must survive, as it does for a bad exit.
    import subprocess

    from antigenify_surface.scaffold import design as design_module
    from antigenify_surface.scaffold.design import proteinmpnn_designer

    def fake_run(command, **kwargs):
        raise subprocess.TimeoutExpired(
            command, kwargs["timeout"], output="loading model", stderr="CUDA out of memory"
        )

    monkeypatch.setattr(design_module.subprocess, "run", fake_run)
    designer = proteinmpnn_designer(mpnn_dir=staged_mpnn_dir(tmp_path), timeout=1.0)

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        designer("ATOM\n", {"A": [1]}, 1, 0)


def test_design_sequences_rejects_a_row_without_a_sequence(layout):
    # A real designer row that omits 'sequence' must fail with a named error at the
    # boundary, like the other adapter boundaries, not a bare KeyError.
    def keyless_designer(pdb_text, fixed, num_sequences, seed):
        return [{"score": 1.0}]

    config = ScaffoldConfig(n_epitopes=2, seq_per_sample=1)
    backbone = {"backbone_id": "bb0", "pdb_text": fake_backbone_pdb(layout["length"])}
    with pytest.raises(ValueError, match="no 'sequence'"):
        design_sequences(backbone, layout, config, keyless_designer)
