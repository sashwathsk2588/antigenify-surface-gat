"""ProteinMPNN sequence design with the epitope cassettes held fixed.

ProteinMPNN keeps whatever residue identity the input PDB carries at a position it
is told not to design, and FrameDiff writes backbones as poly-alanine, so the
layout's fixed sequence is stamped into the PDB's residue-name column first.
Stamping is how "epitope sequences are immutable" is actually enforced upstream of
the hard check in `validate`.

Index bases cross here: layouts are 0-based, ProteinMPNN's fixed-positions
interface is 1-based and keyed per chain.

Input assumption: single-chain, backbone-only PDB text as FrameDiff writes it,
with residues numbered contiguously and ascending from any start -- FrameDiff
itself starts at 0, not 1. `_ca_lines` accepts ATOM and HETATM, deliberately
wider than `geometry._is_atom` (ATOM only), so that stamping rewrites every atom
of a fixed residue. All-atom or ligand-bearing input is out of scope and fails
loudly rather than being mis-stamped -- a calcium HETATM, whose atom name is also
"CA", trips the residue-count check instead of being read as a residue.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable

from .config import ScaffoldConfig
from .residues import ONE_LETTER, RESIDUE_ALPHABET, THREE_LETTER
from .vendored import PROTEINMPNN_ROOT, require

Designer = Callable[[str, dict[str, list[int]], int, int], Iterable[dict[str, Any]]]


def _is_residue_line(line: str) -> bool:
    return line[:6].strip() in {"ATOM", "HETATM"}


def _ca_lines(pdb_text: str) -> list[str]:
    return [
        line
        for line in pdb_text.splitlines()
        if _is_residue_line(line) and line[12:16].strip() == "CA"
    ]


def residue_letters(pdb_text: str) -> str:
    """The single-letter sequence a PDB carries, one residue per CA atom."""

    lines = _ca_lines(pdb_text)
    if not lines:
        raise ValueError("no CA atoms found in PDB text")
    letters = []
    for line in lines:
        name = line[17:20].strip()
        if name not in ONE_LETTER:
            raise ValueError(f"unknown residue name {name!r} in PDB text")
        letters.append(ONE_LETTER[name])
    return "".join(letters)


def stamp_fixed_sequence(pdb_text: str, layout: dict[str, Any]) -> str:
    """Rewrite residue names at the layout's fixed positions, coordinates untouched."""

    lines = _ca_lines(pdb_text)
    numbers = [int(line[22:26]) for line in lines]
    if len(numbers) != layout["length"]:
        raise ValueError(
            f"backbone has {len(numbers)} residues, layout expects {layout['length']}"
        )
    # The start is read from the backbone, not assumed: FrameDiff's save_traj numbers
    # from 0 (see docs/evidence/2026-11-20-a40), and ProteinMPNN does not care what the
    # number is -- it masks fixed positions by order from the first residue present
    # (protein_mpnn_utils.py:103 builds the chain over range(min_resn, max_resn+1), and
    # :290 indexes that array), so `fixed_positions`' 1-based ordinals stay correct.
    first = numbers[0]
    if numbers != list(range(first, first + layout["length"])):
        raise ValueError(
            "backbone residues must be numbered contiguously and ascending for the "
            "layout's 0-based indices to map onto ProteinMPNN's positions; a gap makes "
            "ProteinMPNN insert a GAP residue and shift every later fixed position"
        )
    fixed = layout["fixed_sequence"]
    stamped = []
    for line in pdb_text.splitlines():
        if _is_residue_line(line):
            residue = fixed.get(int(line[22:26]) - first)
            if residue is not None:
                line = line[:17] + f"{THREE_LETTER[residue]:>3}" + line[20:]
        stamped.append(line)
    return "\n".join(stamped) + "\n"


def fixed_positions(layout: dict[str, Any], chain: str = "A") -> dict[str, list[int]]:
    """Map the layout's fixed 0-based indices onto ProteinMPNN's 1-based interface."""

    return {chain: sorted(index + 1 for index in layout["fixed_sequence"])}


def design_sequences(
    backbone: dict[str, Any],
    layout: dict[str, Any],
    config: ScaffoldConfig,
    designer: Designer,
    chain: str = "A",
) -> list[dict[str, Any]]:
    """Design `seq_per_sample` sequences for one backbone with the cassettes fixed."""

    stamped = stamp_fixed_sequence(backbone["pdb_text"], layout)
    rows = designer(stamped, fixed_positions(layout, chain), config.seq_per_sample,
                    config.design_seed)
    designs: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if "sequence" not in row:
            raise ValueError(f"designed row {index} has no 'sequence'")
        sequence = row["sequence"]
        if len(sequence) != layout["length"]:
            raise ValueError(
                f"designed sequence length {len(sequence)} != layout length "
                f"{layout['length']}"
            )
        # The designer is an out-of-process adapter, so its output is validated at
        # the boundary. `validate` only inspects the epitope positions, so without
        # this an 'X'-filled or lowercase body would reach the export as an
        # accepted design with its epitopes intact.
        unknown = sorted(set(sequence) - set(RESIDUE_ALPHABET))
        if unknown:
            raise ValueError(
                f"designed sequence has non-residue characters: {', '.join(unknown)}"
            )
        score = row.get("score")
        designs.append(
            {
                "backbone_id": backbone["backbone_id"],
                "design_index": index,
                "sequence": sequence,
                "mpnn_score": None if score is None else float(score),
            }
        )
    return designs


def parse_mpnn_fasta(text: str) -> list[dict[str, Any]]:
    """Parse ProteinMPNN's FASTA output, dropping the native record it writes first."""

    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        if line.startswith(">"):
            records.append({"header": line[1:], "sequence": ""})
        elif line.strip() and records:
            # '/' marks a chain break in multi-chain output; single-chain scaffolds
            # have none, but strip it so a stray marker cannot skew the length check.
            records[-1]["sequence"] += line.strip().replace("/", "")
    designs = []
    for record in records[1:]:  # record 0 is the input backbone's native sequence
        score = None
        for field in record["header"].split(","):
            key, _, value = field.partition("=")
            if key.strip() == "score":
                score = float(value)
        designs.append({"sequence": record["sequence"], "score": score})
    if not designs:
        raise ValueError("ProteinMPNN output contained no designed sequences")
    return designs


def proteinmpnn_designer(
    mpnn_dir: Path | None = None,
    sampling_temp: float = 0.1,
    device: int | None = 0,
    timeout: float | None = None,
) -> Designer:
    """Build a designer that shells out to the vendored ProteinMPNN (gated).

    A subprocess, not an import: the snapshot is used exactly as vendored.

    `device` defaults to 0, not None: omitting `--device` falls back to
    ProteinMPNN's own CLI default of cuda:1 (`protein_mpnn_run.py:386`), which
    fails on the common single-GPU allocation where only cuda:0 is visible. Pass a
    different index for a multi-GPU node.

    `timeout` bounds each ProteinMPNN call, in seconds. It defaults to None, which
    keeps the historical behaviour of leaving a wedged call to be reaped by the HPC
    job walltime. Because the design step is a real subprocess, this is the one
    stage of the scaffold path where a budget can actually be enforced rather than
    only recorded: the in-process backbone and refold calls cannot be interrupted.
    On expiry `subprocess.run` kills the direct child only, so any further processes
    ProteinMPNN started itself are left to the scheduler to reap.
    """

    root = require(Path(mpnn_dir) if mpnn_dir else PROTEINMPNN_ROOT)
    script = require(root / "protein_mpnn_run.py")

    def design(
        pdb_text: str,
        fixed: dict[str, list[int]],
        num_sequences: int,
        seed: int,
    ) -> list[dict[str, Any]]:
        with tempfile.TemporaryDirectory() as scratch:
            work = Path(scratch)
            name = "backbone"
            (work / f"{name}.pdb").write_text(pdb_text)
            # ProteinMPNN keys its fixed-position dict by the PDB basename.
            fixed_path = work / "fixed_positions.jsonl"
            fixed_path.write_text(json.dumps({name: fixed}) + "\n")

            # Deliberately no --omit_AAs: ProteinMPNN's sampling alphabet is
            # "ACDEFGHIKLMNPQRSTVWYX" (21 symbols -- X is a real sampleable class),
            # and its CLI default omits X. `design_sequences` rejects any residue
            # outside the canonical 20, so if a future change passes --omit_AAs it
            # MUST keep X in the omit set or valid output will be refused.
            command = [
                sys.executable,
                str(script),
                "--pdb_path", str(work / f"{name}.pdb"),
                "--pdb_path_chains", " ".join(sorted(fixed)),
                "--fixed_positions_jsonl", str(fixed_path),
                "--out_folder", str(work),
                "--num_seq_per_target", str(num_sequences),
                "--sampling_temp", str(sampling_temp),
                "--seed", str(seed),
                "--batch_size", "1",
            ]
            if device is not None:
                command += ["--device", str(device)]
            try:
                result = subprocess.run(
                    command, capture_output=True, text=True, timeout=timeout
                )
            except subprocess.TimeoutExpired as error:
                # Keep whatever it managed to emit, as the non-zero-exit branch
                # below does: on a wedged call that output is the only evidence of
                # why. TimeoutExpired carries bytes unless the call was in text mode.
                captured = error.stderr or error.output or b""
                if isinstance(captured, bytes):
                    captured = captured.decode(errors="replace")
                raise RuntimeError(
                    f"ProteinMPNN timed out after {timeout}s: {script}: "
                    f"{captured.strip()[-2000:]}"
                ) from error
            if result.returncode != 0:
                raise RuntimeError(
                    f"ProteinMPNN failed with exit code {result.returncode}: "
                    f"{result.stderr.strip()[-2000:]}"
                )
            fasta = work / "seqs" / f"{name}.fa"
            if not fasta.exists():
                raise RuntimeError(f"ProteinMPNN wrote no sequences to {fasta}")
            return parse_mpnn_fasta(fasta.read_text())

    return design


__all__ = [
    "Designer",
    "design_sequences",
    "fixed_positions",
    "parse_mpnn_fasta",
    "proteinmpnn_designer",
    "residue_letters",
    "stamp_fixed_sequence",
]
