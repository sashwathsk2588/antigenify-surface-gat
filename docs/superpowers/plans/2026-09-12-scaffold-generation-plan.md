# Polyepitope Scaffold Generation (M3a) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For each patient, pack their top-N M2-ranked neoepitopes as immutable fixed sequences into unconditionally generated protein backbones, design the rest of the sequence, refold it, and export the self-consistent designs with full provenance.

**Architecture:** A one-directional pipeline in a new `src/antigenify_surface/scaffold/` subpackage: load an M2 pool → plan a residue layout (epitope cassettes evenly spaced, everything else designable) → generate FrameDiff backbones of that length → design sequences with the cassettes held fixed in ProteinMPNN → refold with ESMFold and score scRMSD → validate epitope preservation + self-consistency → export per-design records with a counts ledger. The three GPU tools are injected as plain callables, so every pure unit and the whole wiring layer are unit-tested on the laptop with no GPU and no vendored tools; the real adapters sit behind an integration gate.

**Tech Stack:** Python 3.11+, numpy (Kabsch superposition, coordinates). GPU path (HPC only, gated): vendored FrameDiff (`vendor/se3_diffusion`, `weights/best_weights.pth`), vendored ProteinMPNN (`vendor/se3_diffusion/ProteinMPNN`, invoked as a subprocess), ESMFold via `fair-esm`. No new training.

---

## Specification

Implements `docs/superpowers/specs/2026-09-12-scaffold-generation-design.md`. Read it before starting. Where plan and spec disagree, the spec wins.

## Execution context

M3a is new code in a new subpackage. It reads M2's export format and reuses M2's hash-freezing helper, but modifies nothing outside `scaffold/`. Per subagent-driven-development, do NOT implement on `main` without consent — start by creating a branch (and worktree if used):

```bash
git checkout -b feat/scaffold-generation
```

Run tests with `python -m pytest` from the repo root (pytest config already sets `pythonpath=["src"]` and `testpaths=["tests"]`). Every unit test must pass on the 8 GB M2 laptop with no GPU, no `fair-esm`, and no network. The one real FrameDiff/ProteinMPNN/ESMFold test is an integration gate behind `RUN_SCAFFOLD=1` and must fail loudly when the stack is requested but absent, never skip silently.

## Global constraints

- Do not modify any `src/antigenify_surface/` module outside the new `scaffold/` subpackage. In particular never touch `grasp_core.py` (source-retention audit) or the M1 surface pipeline.
- Do not modify anything under `vendor/`. The SE(3)/ProteinMPNN snapshot is used as-is and unmodified; the adapters import it or shell out to it.
- **Epitope sequences are immutable.** Every fixed epitope residue must appear verbatim at its assigned position. This is a hard acceptance check, never a warning, never repaired silently.
- **No overclaiming.** In code, docstrings, comments, and reports, a passing design is a "self-consistent, designable scaffold carrying the epitope sequences" — never "epitopes displayed", "presented", or "immunogenic". scRMSD measures refolding agreement only.
- Carry `patient_id` through every stage and into the export. No pooling across patients.
- FrameDiff's vendored weights were trained on 100-500 residue monomers; never generate outside that clamp.
- DRY, YAGNI, TDD, frequent commits.

## Data contracts (used across tasks — keep these exact)

An **epitope** dict, as M2 writes it into a pool export (`neoantigen-v1`):
```python
{"patient_id": str, "sequence": str, "length": int, "start": int,
 "gene": str, "transcript": str, "protein_position": int, "hgvsp": str, "vaf": float,
 "best_allele": str, "score": float, "rank": float,   # rank is %rank; lower is better
 "wt_sequence": str, "wt_rank": float, "agretopicity": float}
```

A **layout** dict (what `plan_layout` returns; in-memory only, not JSON-safe):
```python
{"length": int,                       # total scaffold residues, within the clamp
 "n_epitopes": int,
 "flank": str,
 "segments": list[dict],              # one per epitope, JSON-safe, see below
 "fixed_sequence": dict[int, str],    # 0-based residue index -> single-letter residue
 "epitope_positions": tuple[int, ...],    # 0-based, epitope residues only
 "flank_positions": tuple[int, ...],      # 0-based, flank residues only
 "designable_positions": tuple[int, ...]} # 0-based, everything ProteinMPNN may choose
```

A **segment** dict (one epitope cassette; `*_end` is exclusive, all indices 0-based):
```python
{"index": int, "sequence": str, "rank": float, "best_allele": str, "gene": str, "hgvsp": str,
 "epitope_start": int, "epitope_end": int, "cassette_start": int, "cassette_end": int, "flank": str}
```

A **backbone** dict: `{"backbone_id": str, "pdb_text": str}`.

A **design** dict, after validation:
```python
{"patient_id": str, "backbone_id": str, "design_index": int, "sequence": str,
 "mpnn_score": float | None, "plddt": float | None, "scrmsd": float | None,
 "epitopes_preserved": bool, "epitope_violations": list[dict], "flanks_preserved": bool,
 "self_consistent": bool, "accepted": bool,
 "backbone_pdb": str | None, "refolded_pdb": str | None}
```
A **refold-failure** record (Task 10, when the injected folder's output is
degenerate) has the same keys with `scrmsd=None`, `plddt=None`,
`self_consistent=False`, `accepted=False`, `refolded_pdb=None`, plus one extra
key `"refold_error": str`. It is still recorded so the funnel reconciles
(`sequences_designed == sequences_refolded + refold_failures`); a consumer that
compares `scrmsd` numerically must therefore skip records whose `scrmsd is None`.

The three **injected adapter** signatures (plain callables, no classes):
```python
BackboneGenerator = Callable[[int, int, int], Iterable[dict]]
#   (length, samples, seed) -> rows with {"pdb_text", optional "backbone_id"}
Designer = Callable[[str, dict[str, list[int]], int, int], Iterable[dict]]
#   (pdb_text, fixed_positions, num_sequences, seed) -> rows with {"sequence", optional "score"}
#   fixed_positions is ProteinMPNN's shape: {chain_letter: [1-based residue numbers]}
Folder = Callable[[str], dict]
#   sequence -> {"pdb_text", optional "plddt"}
```

## File map

The spec names six pipeline units plus wiring (layout, backbone, design, refold, validate, export, pipeline). Those are all present below. The four extra modules are small shared helpers pulled out so no unit duplicates them: `residues` (the amino-acid alphabet, needed by both `config` validation and `design` stamping), `geometry` (CA parsing + RMSD, needed by `backbone`, `refold`, and `pipeline`), `vendored` (locating the vendored snapshot, needed by all three gated adapters), and `fakes` (deterministic synthetic adapters, shipped in `src` like the existing `fixtures.py` so both `tests/` and `tests/integration/` can import them).

**Created (all under `src/antigenify_surface/scaffold/`):**

| File | Responsibility |
|---|---|
| `__init__.py` | package marker + public re-exports |
| `residues.py` | amino-acid alphabet and 1-letter <-> 3-letter maps |
| `config.py` | `ScaffoldConfig` dataclass, validation, JSON round-trip |
| `geometry.py` | CA coordinate parsing from PDB text; Kabsch-aligned RMSD |
| `layout.py` | load an M2 pool; pick top-N; plan the fixed-position residue layout |
| `backbone.py` | pure backbone-row validation + gated FrameDiff generator |
| `design.py` | pure fixed-position mapping + PDB residue stamping + gated ProteinMPNN designer |
| `refold.py` | pure refold-and-score + pLDDT extraction + gated ESMFold folder |
| `validate.py` | epitope-preservation and self-consistency checks -> acceptance |
| `provenance.py` | freeze weights/tools/pool/config/seeds for a run |
| `export.py` | versioned per-patient design export (`scaffold-v1`) |
| `pipeline.py` | chain the stages on injected adapters; per-patient designs + ledger |
| `fakes.py` | deterministic synthetic backbone/designer/folder stand-ins for tests |
| `vendored.py` | locate the vendored SE(3)/ProteinMPNN snapshot; actionable absence errors |

**Created tests:** `tests/test_scaffold_config.py`, `tests/test_scaffold_geometry.py`, `tests/test_scaffold_layout.py`, `tests/test_scaffold_design.py`, `tests/test_scaffold_backbone.py`, `tests/test_scaffold_refold.py`, `tests/test_scaffold_validate.py`, `tests/test_scaffold_provenance.py`, `tests/test_scaffold_export.py`, `tests/integration/test_scaffold_pipeline.py`.

**Created config/docs:** `configs/scaffold.json`, `docs/scaffold.md`.

**Modified:** `pyproject.toml` (a `scaffold` optional extra for the GPU-only dependencies).

---

## Task 1: Package skeleton, residue alphabet, config

**Files:**
- Create: `src/antigenify_surface/scaffold/__init__.py`
- Create: `src/antigenify_surface/scaffold/residues.py`
- Create: `src/antigenify_surface/scaffold/config.py`
- Create: `configs/scaffold.json`
- Modify: `pyproject.toml`
- Test: `tests/test_scaffold_config.py`

- [ ] **Step 1: Create the package marker and the residue alphabet**

Create `src/antigenify_surface/scaffold/__init__.py`:

```python
"""M3a polyepitope scaffold generation: M2 epitope pools to designable scaffolds."""
```

Create `src/antigenify_surface/scaffold/residues.py`:

```python
"""The canonical amino-acid alphabet and its 1-letter <-> 3-letter maps."""

from __future__ import annotations

RESIDUE_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

THREE_LETTER: dict[str, str] = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}

ONE_LETTER: dict[str, str] = {three: one for one, three in THREE_LETTER.items()}


__all__ = ["ONE_LETTER", "RESIDUE_ALPHABET", "THREE_LETTER"]
```

- [ ] **Step 2: Write the failing config test**

Create `tests/test_scaffold_config.py`:

```python
import json

import pytest

from antigenify_surface.scaffold.config import (
    FRAMEDIFF_MAX_LENGTH,
    FRAMEDIFF_MIN_LENGTH,
    ScaffoldConfig,
    load_config,
)


def test_defaults_are_inside_the_framediff_trained_range():
    config = ScaffoldConfig()
    assert config.min_length == FRAMEDIFF_MIN_LENGTH
    assert config.max_length == FRAMEDIFF_MAX_LENGTH
    assert config.flank == "AAY"
    assert config.n_epitopes >= 1


def test_round_trips_through_a_dict():
    config = ScaffoldConfig(n_epitopes=3, flank="AA", scrmsd_threshold=1.5)
    assert ScaffoldConfig.from_dict(config.as_dict()) == config


def test_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown config keys"):
        ScaffoldConfig.from_dict({"n_epitopes": 3, "nonsense": 1})


def test_rejects_length_clamp_outside_the_trained_range():
    with pytest.raises(ValueError, match="length clamp"):
        ScaffoldConfig(max_length=900)


def test_rejects_inverted_length_clamp():
    with pytest.raises(ValueError, match="length clamp"):
        ScaffoldConfig(min_length=400, max_length=200)


def test_rejects_non_residue_flank():
    with pytest.raises(ValueError, match="flank"):
        ScaffoldConfig(flank="AXZ")


def test_allows_an_empty_flank():
    assert ScaffoldConfig(flank="").flank == ""


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_epitopes": 0},
        {"body_per_epitope": -1},
        {"samples_per_length": 0},
        {"seq_per_sample": 0},
        {"scrmsd_threshold": 0.0},
    ],
)
def test_rejects_out_of_range_numbers(overrides):
    with pytest.raises(ValueError):
        ScaffoldConfig(**overrides)


def test_loads_the_shipped_config_file(tmp_path):
    path = tmp_path / "scaffold.json"
    path.write_text(json.dumps({"n_epitopes": 4, "flank": "AAY"}))
    assert load_config(path).n_epitopes == 4


def test_repo_config_file_loads():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "scaffold.json")
    assert config.flank == "AAY"
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `python -m pytest tests/test_scaffold_config.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'antigenify_surface.scaffold.config'`

- [ ] **Step 4: Write the config module**

Create `src/antigenify_surface/scaffold/config.py`:

```python
"""Configuration contract for M3a polyepitope scaffold generation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from .residues import RESIDUE_ALPHABET

# FrameDiff's vendored weights were trained on 100-500 residue monomers. Generating
# outside that window takes the weights out of distribution, so the clamp is a hard
# bound on the configurable clamp, not a default.
FRAMEDIFF_MIN_LENGTH = 100
FRAMEDIFF_MAX_LENGTH = 500


@dataclass(frozen=True)
class ScaffoldConfig:
    """Every knob of one scaffold-generation run; frozen so it can be hashed into provenance."""

    n_epitopes: int = 5
    flank: str = "AAY"
    body_per_epitope: int = 25
    min_length: int = FRAMEDIFF_MIN_LENGTH
    max_length: int = FRAMEDIFF_MAX_LENGTH
    samples_per_length: int = 10
    seq_per_sample: int = 8
    scrmsd_threshold: float = 2.0
    backbone_seed: int = 123
    design_seed: int = 38

    def __post_init__(self) -> None:
        if self.n_epitopes < 1:
            raise ValueError("n_epitopes must be >= 1")
        # An empty flank is legal: the spec makes both the flank sequence and its
        # length configurable, and zero-length is the "no flank" end of that range.
        if any(residue not in RESIDUE_ALPHABET for residue in self.flank):
            raise ValueError(
                f"flank {self.flank!r} must use uppercase single-letter residue codes"
            )
        if self.body_per_epitope < 0:
            raise ValueError("body_per_epitope must be >= 0")
        if not (
            FRAMEDIFF_MIN_LENGTH <= self.min_length <= self.max_length <= FRAMEDIFF_MAX_LENGTH
        ):
            raise ValueError(
                "length clamp must satisfy "
                f"{FRAMEDIFF_MIN_LENGTH} <= min_length <= max_length <= {FRAMEDIFF_MAX_LENGTH}"
            )
        if self.samples_per_length < 1:
            raise ValueError("samples_per_length must be >= 1")
        if self.seq_per_sample < 1:
            raise ValueError("seq_per_sample must be >= 1")
        if self.scrmsd_threshold <= 0:
            raise ValueError("scrmsd_threshold must be > 0")

    def as_dict(self) -> dict[str, Any]:
        """The config as a plain JSON-safe dict, for provenance and export."""

        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ScaffoldConfig":
        """Build a config from a dict, rejecting unknown keys rather than ignoring them."""

        known = {field.name for field in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")
        return cls(**values)


def load_config(path: Path) -> ScaffoldConfig:
    """Load a scaffold config from JSON."""

    return ScaffoldConfig.from_dict(json.loads(Path(path).read_text()))


__all__ = [
    "FRAMEDIFF_MAX_LENGTH",
    "FRAMEDIFF_MIN_LENGTH",
    "ScaffoldConfig",
    "load_config",
]
```

- [ ] **Step 5: Write the shipped config file**

Create `configs/scaffold.json`:

```json
{
  "n_epitopes": 5,
  "flank": "AAY",
  "body_per_epitope": 25,
  "min_length": 100,
  "max_length": 500,
  "samples_per_length": 10,
  "seq_per_sample": 8,
  "scrmsd_threshold": 2.0,
  "backbone_seed": 123,
  "design_seed": 38
}
```

- [ ] **Step 6: Add the GPU-only optional extra**

In `pyproject.toml`, extend `[project.optional-dependencies]` so it reads:

```toml
[project.optional-dependencies]
test = ["pytest>=8"]
neoantigen = ["mhcflurry>=2.0"]
scaffold = ["fair-esm>=2.0", "omegaconf>=2.3", "hydra-core>=1.3"]
```

The `scaffold` extra is for the HPC GPU environment only. Nothing in it may be imported at module import time — only inside the gated adapter builders.

- [ ] **Step 7: Run the test to verify it passes**

Run: `python -m pytest tests/test_scaffold_config.py -q`
Expected: PASS (14 tests)

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml configs/scaffold.json src/antigenify_surface/scaffold tests/test_scaffold_config.py
git commit -m "feat: scaffold subpackage skeleton and run config

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Task 2: Geometry — CA parsing and Kabsch-aligned RMSD

**Files:**
- Create: `src/antigenify_surface/scaffold/geometry.py`
- Test: `tests/test_scaffold_geometry.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_scaffold_geometry.py`:

```python
import numpy as np
import pytest

from antigenify_surface.scaffold.geometry import aligned_rmsd, ca_coordinates

PDB_TWO_RESIDUES = (
    "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
    "ATOM      2  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C\n"
    "ATOM      3  C   ALA A   1       2.000   0.000   0.000  1.00  0.00           C\n"
    "ATOM      4  CA  GLY A   2       4.000   5.000   6.000  1.00  0.00           C\n"
    "END\n"
)


def test_ca_coordinates_reads_only_ca_atoms_in_order():
    coords = ca_coordinates(PDB_TWO_RESIDUES)
    assert coords.shape == (2, 3)
    assert np.allclose(coords[0], [1.0, 2.0, 3.0])
    assert np.allclose(coords[1], [4.0, 5.0, 6.0])


def test_ca_coordinates_rejects_a_pdb_with_no_ca_atoms():
    with pytest.raises(ValueError, match="no CA atoms"):
        ca_coordinates("ATOM      1  N   ALA A   1       0.000   0.000   0.000\n")


def test_ca_coordinates_parses_negative_coordinates():
    # Column-sliced parsing must not clip a minus sign; whitespace splitting
    # would hide an off-by-one here that negative values expose.
    line = "ATOM      1  CA  ALA A   1     -12.345  -0.500  -7.000  1.00  0.00           C\n"
    assert np.allclose(ca_coordinates(line)[0], [-12.345, -0.5, -7.0])


def test_ca_coordinates_accepts_single_model_text():
    single = (
        "MODEL     1\n"
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C\n"
        "ENDMDL\n"
    )
    assert ca_coordinates(single).shape == (1, 3)


def test_ca_coordinates_rejects_multi_model_trajectory_text():
    # FrameDiff's save_traj writes a multi-model trajectory beside the single
    # state; concatenating its frames would silently yield the wrong length.
    trajectory = (
        "MODEL     1\n"
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C\n"
        "ENDMDL\n"
        "MODEL     2\n"
        "ATOM      1  CA  ALA A   1       9.000   9.000   9.000  1.00  0.00           C\n"
        "ENDMDL\n"
    )
    with pytest.raises(ValueError, match="multiple MODEL records"):
        ca_coordinates(trajectory)


def test_ca_coordinates_rejects_a_truncated_atom_record():
    with pytest.raises(ValueError, match="too short"):
        ca_coordinates("ATOM      2  CA  ALA A   1\n")


def test_identical_structures_have_zero_rmsd():
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    assert aligned_rmsd(coords, coords) == pytest.approx(0.0, abs=1e-9)


def test_rigid_rotation_and_translation_are_removed():
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    # 90 degrees about z, then translate.
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moved = coords @ rotation.T + np.array([10.0, -5.0, 2.0])
    assert aligned_rmsd(moved, coords) == pytest.approx(0.0, abs=1e-9)


def test_reflection_is_not_used_to_fake_a_fit():
    # A mirrored structure is genuinely different; a proper-rotation-only fit must say so.
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mirrored = coords * np.array([1.0, 1.0, -1.0])
    assert aligned_rmsd(mirrored, coords) > 0.1


def test_known_displacement_gives_the_expected_rmsd():
    target = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [3.0, 3.0, 0.0]])
    # A saddle: dz flips sign along both diagonals, so it is orthogonal to every
    # translation and every first-order rotation and no rigid motion can absorb
    # any of it. RMSD is therefore exactly the 1.0 displacement magnitude.
    # NOT (+1, -1, +1, -1): on these four points that pattern is exactly linear
    # in x, i.e. a rotation about y, which Kabsch correctly removes down to 0.3028.
    mobile = target + np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
                                [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    assert aligned_rmsd(mobile, target) == pytest.approx(1.0, abs=1e-9)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        aligned_rmsd(np.zeros((4, 3)), np.zeros((5, 3)))
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_scaffold_geometry.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'antigenify_surface.scaffold.geometry'`

- [ ] **Step 3: Write the geometry module**

Create `src/antigenify_surface/scaffold/geometry.py`:

```python
"""Backbone coordinate helpers: CA extraction from PDB text and aligned RMSD.

Column offsets follow the fixed-width PDB ATOM record: atom name 13-16,
residue name 18-20, residue number 23-26, x/y/z 31-38/39-46/47-54 (1-based).
"""

from __future__ import annotations

import numpy as np


# x/y/z occupy columns 31-54, so a record shorter than this cannot hold them.
_COORDINATE_END = 54


def _is_atom(line: str) -> bool:
    return line[:6].strip() == "ATOM"


def ca_coordinates(pdb_text: str) -> np.ndarray:
    """Return the (L, 3) array of CA coordinates in residue order.

    Single-state text only. The vendored writer emits one MODEL record per frame
    (`vendor/se3_diffusion/data/protein.py:179`), and FrameDiff's `save_traj`
    writes a multi-model trajectory beside the single-state sample, so a
    trajectory reaching here would otherwise parse as one silently concatenated
    structure of the wrong length rather than failing.
    """

    lines = pdb_text.splitlines()
    if sum(1 for line in lines if line[:6].strip() == "MODEL") > 1:
        raise ValueError(
            "PDB text holds multiple MODEL records; pass a single-state "
            "structure, not a trajectory"
        )
    coords = []
    for line in lines:
        if not (_is_atom(line) and line[12:16].strip() == "CA"):
            continue
        # A job killed mid-write leaves a truncated record; say so rather than
        # failing later inside float() with an empty string.
        if len(line) < _COORDINATE_END:
            raise ValueError(
                f"ATOM record too short to hold coordinates ({len(line)} chars, "
                f"need {_COORDINATE_END}): {line!r}"
            )
        coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not coords:
        raise ValueError("no CA atoms found in PDB text")
    return np.asarray(coords, dtype=float)


def aligned_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """Root-mean-square deviation after optimal rigid superposition (Kabsch).

    This is a true RMSD: the square root of the mean squared per-atom deviation.
    The vendored `analysis/metrics.calc_aligned_rmsd` reports the *mean distance*
    instead, so numbers from the two are not interchangeable.
    """

    a = np.asarray(mobile, dtype=float)
    b = np.asarray(target, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or a.shape != b.shape:
        raise ValueError(f"coordinate shape mismatch: {a.shape} vs {b.shape}")
    centered_a = a - a.mean(axis=0)
    centered_b = b - b.mean(axis=0)
    u, _, vt = np.linalg.svd(centered_a.T @ centered_b)
    # Flip the least-significant axis when the naive fit would be a reflection,
    # so the superposition stays a proper rotation.
    chirality = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, chirality]) @ u.T
    deviation = centered_a @ rotation.T - centered_b
    return float(np.sqrt(np.mean(np.sum(deviation**2, axis=1))))


__all__ = ["aligned_rmsd", "ca_coordinates"]
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_scaffold_geometry.py -q`
Expected: PASS (11 tests)

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/scaffold/geometry.py tests/test_scaffold_geometry.py
git commit -m "feat: CA parsing and Kabsch-aligned RMSD for self-consistency

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Task 3: Layout — top-N selection and the fixed-position plan

**Files:**
- Create: `src/antigenify_surface/scaffold/layout.py`
- Test: `tests/test_scaffold_layout.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_scaffold_layout.py`:

```python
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_scaffold_layout.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'antigenify_surface.scaffold.layout'`

- [ ] **Step 3: Write the layout module**

Create `src/antigenify_surface/scaffold/layout.py`:

```python
"""Plan the residue layout: top-N epitope cassettes, evenly spaced, rest designable.

Pure logic. The layout is the single source of truth for which residues are
immutable (epitope + flank) and which ProteinMPNN may design.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..neoantigen.export import SCHEMA_VERSION as NEO_SCHEMA_VERSION
from .config import ScaffoldConfig
from .residues import RESIDUE_ALPHABET


def load_epitope_pool(path: Path) -> tuple[str, list[dict[str, Any]], str]:
    """Return (patient_id, epitopes, sha256) from an M2 pool export."""

    raw = Path(path).read_bytes()
    document = json.loads(raw)
    found = document.get("schema_version")
    if found != NEO_SCHEMA_VERSION:
        raise ValueError(
            f"pool schema_version {found!r} != expected {NEO_SCHEMA_VERSION!r}"
        )
    # A cohort run loads one pool per patient, so name the offending file and key
    # rather than surfacing a bare KeyError from hundreds of iterations in.
    for key in ("patient_id", "epitopes"):
        if key not in document:
            raise ValueError(f"pool {Path(path)} is missing the {key!r} key")
    return document["patient_id"], document["epitopes"], hashlib.sha256(raw).hexdigest()


def top_epitopes(epitopes: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Return the n best-presented epitopes, best (lowest %rank) first.

    M2 already writes its pools rank-ascending; re-sorting keeps the layout correct
    for any caller that hands over an unsorted list. Sequence breaks rank ties so
    the layout is deterministic.
    """

    ranked = sorted(epitopes, key=lambda item: (item["rank"], item["sequence"]))
    if len(ranked) < n:
        # n_epitopes is a cohort-wide config value, not a per-patient knob, so the
        # caller has to decide what to do about this patient explicitly.
        raise ValueError(
            f"pool has {len(ranked)} epitopes but the config needs {n}; this patient "
            "cannot fill the configured payload, so skip or re-run them deliberately "
            "rather than padding it"
        )
    return ranked[:n]


def _even_gaps(total: int, slots: int) -> list[int]:
    """Split `total` designable residues across `slots` gaps as evenly as possible."""

    base, remainder = divmod(total, slots)
    return [base + (1 if index < remainder else 0) for index in range(slots)]


def plan_layout(epitopes: list[dict[str, Any]], config: ScaffoldConfig) -> dict[str, Any]:
    """Compute the scaffold length and the fixed-position map for one patient."""

    # The layout is the pipeline's source of truth for which residues are immutable,
    # and the config is what gets frozen into provenance. If the two disagree the
    # export would describe a scaffold that was never built, so refuse rather than
    # quietly laying out a different number of epitopes than was configured.
    if len(epitopes) != config.n_epitopes:
        raise ValueError(
            f"got {len(epitopes)} epitopes but the config asks for {config.n_epitopes}; "
            "select with top_epitopes(pool, config.n_epitopes) so the layout cannot "
            "silently disagree with the recorded config"
        )

    flank = config.flank
    cassettes: list[str] = []
    for index, item in enumerate(epitopes):
        sequence = item["sequence"]
        if not sequence:
            raise ValueError(f"epitope {index} has an empty sequence")
        unknown = sorted(set(sequence) - set(RESIDUE_ALPHABET))
        if unknown:
            raise ValueError(
                f"epitope {index} has non-residue characters: {', '.join(unknown)}"
            )
        cassettes.append(flank + sequence + flank)

    payload = sum(len(cassette) for cassette in cassettes)
    if payload > config.max_length:
        raise ValueError(
            f"epitope payload of {payload} residues exceeds the length clamp of "
            f"{config.max_length}; lower n_epitopes rather than truncating an epitope"
        )
    requested = payload + len(cassettes) * config.body_per_epitope
    # Clamping shrinks the designable body only; no epitope or flank residue is ever
    # dropped, and a payload that cannot fit has already been rejected above.
    length = min(max(requested, config.min_length), config.max_length)

    gaps = _even_gaps(length - payload, len(cassettes) + 1)
    segments: list[dict[str, Any]] = []
    fixed_sequence: dict[int, str] = {}
    epitope_positions: list[int] = []
    flank_positions: list[int] = []

    cursor = 0
    for index, (item, cassette) in enumerate(zip(epitopes, cassettes)):
        cursor += gaps[index]
        cassette_start = cursor
        for offset, residue in enumerate(cassette):
            fixed_sequence[cassette_start + offset] = residue
        epitope_start = cassette_start + len(flank)
        epitope_end = epitope_start + len(item["sequence"])
        cassette_end = cassette_start + len(cassette)
        epitope_positions.extend(range(epitope_start, epitope_end))
        flank_positions.extend(range(cassette_start, epitope_start))
        flank_positions.extend(range(epitope_end, cassette_end))
        segments.append(
            {
                "index": index,
                "sequence": item["sequence"],
                "rank": item["rank"],
                "best_allele": item["best_allele"],
                "gene": item["gene"],
                "hgvsp": item["hgvsp"],
                "epitope_start": epitope_start,
                "epitope_end": epitope_end,
                "cassette_start": cassette_start,
                "cassette_end": cassette_end,
                "flank": flank,
            }
        )
        cursor = cassette_end

    if cursor + gaps[-1] != length:
        raise RuntimeError(
            f"layout invariant broken: cassettes and gaps span {cursor + gaps[-1]} "
            f"residues, expected {length}"
        )

    designable = tuple(index for index in range(length) if index not in fixed_sequence)
    # Reachable with ordinary inputs: seven 9-mers with body_per_epitope=0 gives a
    # 105-residue payload at or above min_length, leaving nothing to design. That
    # scaffold would sail through design (ProteinMPNN returns the fixed residues)
    # and through validation (the epitopes are trivially preserved), and would then
    # be reported as a "designable scaffold" when nothing was designed. Refuse here,
    # before any GPU time is spent.
    if not designable:
        raise ValueError(
            f"layout of {length} residues leaves no designable positions; raise "
            "body_per_epitope or lower n_epitopes so there is a scaffold body to design"
        )

    return {
        "length": length,
        "n_epitopes": len(cassettes),
        "flank": flank,
        "segments": segments,
        "fixed_sequence": fixed_sequence,
        "epitope_positions": tuple(epitope_positions),
        "flank_positions": tuple(flank_positions),
        "designable_positions": designable,
    }


def layout_summary(layout: dict[str, Any]) -> dict[str, Any]:
    """The JSON-safe part of a layout: no int-keyed maps, no per-residue index lists."""

    return {
        "length": layout["length"],
        "n_epitopes": layout["n_epitopes"],
        "flank": layout["flank"],
        "segments": layout["segments"],
    }


__all__ = ["layout_summary", "load_epitope_pool", "plan_layout", "top_epitopes"]
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_scaffold_layout.py -q`
Expected: PASS (22 tests)

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/scaffold/layout.py tests/test_scaffold_layout.py
git commit -m "feat: plan epitope-cassette scaffold layouts with a fixed-position map

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---
## Task 4: Design — fixed-position mapping, PDB stamping, and the test fakes

**Files:**
- Create: `src/antigenify_surface/scaffold/design.py`
- Create: `src/antigenify_surface/scaffold/fakes.py`
- Test: `tests/test_scaffold_design.py`

Why stamping exists: ProteinMPNN's `--fixed_positions_jsonl` tells it which positions *not* to design; the residue identity it keeps at those positions is whatever the input PDB carries. FrameDiff writes backbones as poly-alanine (`aatype` defaults to all zeros in `vendor/se3_diffusion/analysis/utils.py:create_full_prot`). So the layout's fixed residues must be written into the PDB's residue-name column before design, or every "fixed" position would come back as alanine.

- [ ] **Step 1: Write the failing test**

Create `tests/test_scaffold_design.py`:

```python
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


def test_stamping_rejects_non_contiguous_residue_numbering(layout):
    pdb = fake_backbone_pdb(layout["length"])
    lines = pdb.splitlines()
    lines[0] = lines[0][:22] + "9999" + lines[0][26:]
    with pytest.raises(ValueError, match="numbered 1"):
        stamp_fixed_sequence("\n".join(lines) + "\n", layout)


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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_scaffold_design.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'antigenify_surface.scaffold.design'`

- [ ] **Step 3: Write the design module**

Create `src/antigenify_surface/scaffold/design.py`:

```python
"""ProteinMPNN sequence design with the epitope cassettes held fixed.

ProteinMPNN keeps whatever residue identity the input PDB carries at a position it
is told not to design, and FrameDiff writes backbones as poly-alanine, so the
layout's fixed sequence is stamped into the PDB's residue-name column first.
Stamping is how "epitope sequences are immutable" is actually enforced upstream of
the hard check in `validate`.

Index bases cross here: layouts are 0-based, ProteinMPNN's fixed-positions
interface is 1-based and keyed per chain.

Input assumption: single-chain, backbone-only PDB text as FrameDiff writes it,
with residues numbered 1..L. `_ca_lines` accepts ATOM and HETATM, deliberately
wider than `geometry._is_atom` (ATOM only), so that stamping rewrites every atom
of a fixed residue. All-atom or ligand-bearing input is out of scope and fails
loudly rather than being mis-stamped -- a calcium HETATM, whose atom name is also
"CA", trips the residue-count check instead of being read as a residue.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from .config import ScaffoldConfig
from .residues import ONE_LETTER, RESIDUE_ALPHABET, THREE_LETTER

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
    if numbers != list(range(1, layout["length"] + 1)):
        raise ValueError(
            "backbone residues must be numbered 1..L contiguously for the layout's "
            "0-based indices to map onto ProteinMPNN's 1-based positions"
        )
    fixed = layout["fixed_sequence"]
    stamped = []
    for line in pdb_text.splitlines():
        if _is_residue_line(line):
            residue = fixed.get(int(line[22:26]) - 1)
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


__all__ = [
    "Designer",
    "design_sequences",
    "fixed_positions",
    "residue_letters",
    "stamp_fixed_sequence",
]
```

- [ ] **Step 4: Write the fakes module**

Create `src/antigenify_surface/scaffold/fakes.py`:

```python
"""Deterministic synthetic stand-ins for the three GPU adapters.

These carry no biological meaning whatsoever: coordinates trace an arbitrary
synthetic helix and designed positions are filled with a single placeholder
residue. They exist so the layout, design, refold, validation, and pipeline
wiring can be tested with no GPU and none of the vendored tools, mirroring
`antigenify_surface.fixtures` for the M1 graph units.

`fake_designer` deliberately reproduces ProteinMPNN's contract: positions listed
as fixed keep the residue identity the input PDB carries.
"""

from __future__ import annotations

import math
from typing import Any

from .design import Designer, residue_letters

PLACEHOLDER_RESIDUE = "G"


def fake_backbone_pdb(length: int, jitter: float = 0.0) -> str:
    """A single-chain poly-alanine PDB with `length` CA atoms on a synthetic helix.

    `jitter` displaces alternating residues along y. That displacement is not a
    rigid motion, so it survives superposition and shows up as scRMSD.
    """

    if length < 1:
        raise ValueError("length must be >= 1")
    lines = []
    for index in range(length):
        angle = 0.5 * index
        x = 2.3 * math.cos(angle)
        y = 2.3 * math.sin(angle) + (jitter if index % 2 == 0 else -jitter)
        z = 1.5 * index
        lines.append(
            f"ATOM  {index + 1:>5}  CA  ALA A{index + 1:>4}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 85.00           C"
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


def fake_backbone_generator(length: int, samples: int, seed: int) -> list[dict[str, Any]]:
    """Return `samples` synthetic backbones of `length` residues."""

    return [
        {"backbone_id": f"fake_bb_{seed}_{index}", "pdb_text": fake_backbone_pdb(length)}
        for index in range(samples)
    ]


def fake_designer(
    pdb_text: str,
    fixed_positions: dict[str, list[int]],
    num_sequences: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Keep the residues the PDB carries at the fixed positions; fill the rest with G."""

    native = residue_letters(pdb_text)
    fixed = {position - 1 for positions in fixed_positions.values() for position in positions}
    sequence = "".join(
        native[index] if index in fixed else PLACEHOLDER_RESIDUE
        for index in range(len(native))
    )
    return [
        {"sequence": sequence, "score": 1.0 + 0.01 * (seed % 10) + 0.001 * index}
        for index in range(num_sequences)
    ]


def breaking_designer(index: int) -> Designer:
    """Build a designer that corrupts residue `index`, to exercise the hard check."""

    def design(pdb_text, fixed_positions, num_sequences, seed):
        broken = []
        for row in fake_designer(pdb_text, fixed_positions, num_sequences, seed):
            sequence = row["sequence"]
            replacement = "W" if sequence[index] != "W" else "F"
            broken.append(
                {**row, "sequence": sequence[:index] + replacement + sequence[index + 1:]}
            )
        return broken

    return design


def fake_folder(sequence: str) -> dict[str, Any]:
    """Refold onto the same synthetic helix, so scRMSD against a fake backbone is ~0."""

    return {"pdb_text": fake_backbone_pdb(len(sequence)), "plddt": 85.0}


def noisy_folder(jitter: float):
    """Build a folder whose refold is the synthetic helix displaced by `jitter`."""

    def fold(sequence: str) -> dict[str, Any]:
        return {"pdb_text": fake_backbone_pdb(len(sequence), jitter=jitter), "plddt": 40.0}

    return fold


__all__ = [
    "PLACEHOLDER_RESIDUE",
    "breaking_designer",
    "fake_backbone_generator",
    "fake_backbone_pdb",
    "fake_designer",
    "fake_folder",
    "noisy_folder",
]
```

- [ ] **Step 5: Run the test to verify it passes**

Run: `python -m pytest tests/test_scaffold_design.py -q`
Expected: PASS (15 tests)

If `test_stamping_does_not_disturb_coordinates` or `test_residue_letters_reads_the_sequence_a_pdb_carries` fails, the fixed-width PDB columns in `fake_backbone_pdb` are misaligned — the prefix before the x field must be exactly 30 characters. Count it with:

Run: `python -c "from antigenify_surface.scaffold.fakes import fake_backbone_pdb; line=fake_backbone_pdb(1).splitlines()[0]; print(repr(line[12:16]), repr(line[17:20]), repr(line[22:26]), repr(line[30:38]))"`
Expected: `' CA ' 'ALA' '   1' '   2.300'`

- [ ] **Step 6: Commit**

```bash
git add src/antigenify_surface/scaffold/design.py src/antigenify_surface/scaffold/fakes.py tests/test_scaffold_design.py
git commit -m "feat: stamp fixed epitope residues and map ProteinMPNN fixed positions

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Task 5: Backbone — validated unconditional generation

**Files:**
- Create: `src/antigenify_surface/scaffold/backbone.py`
- Test: `tests/test_scaffold_backbone.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_scaffold_backbone.py`:

```python
import pytest

from antigenify_surface.scaffold.backbone import generate_backbones
from antigenify_surface.scaffold.fakes import fake_backbone_generator, fake_backbone_pdb


def test_generates_the_requested_number_of_backbones():
    backbones = generate_backbones(120, 3, 123, fake_backbone_generator)

    assert len(backbones) == 3
    assert {b["backbone_id"] for b in backbones} == {
        "fake_bb_123_0", "fake_bb_123_1", "fake_bb_123_2"
    }
    assert all(b["pdb_text"].startswith("ATOM") for b in backbones)


def test_passes_length_samples_and_seed_to_the_generator():
    seen = {}

    def recording_generator(length, samples, seed):
        seen.update(length=length, samples=samples, seed=seed)
        return fake_backbone_generator(length, samples, seed)

    generate_backbones(137, 2, 99, recording_generator)

    assert seen == {"length": 137, "samples": 2, "seed": 99}


def test_rejects_a_backbone_of_the_wrong_length():
    def wrong_length_generator(length, samples, seed):
        return [{"backbone_id": "bad", "pdb_text": fake_backbone_pdb(length - 1)}]

    with pytest.raises(ValueError, match="residues, expected"):
        generate_backbones(120, 1, 1, wrong_length_generator)


def test_rejects_the_wrong_number_of_backbones():
    def stingy_generator(length, samples, seed):
        return fake_backbone_generator(length, samples - 1, seed)

    with pytest.raises(ValueError, match="returned 1 backbones, expected 2"):
        generate_backbones(120, 2, 1, stingy_generator)


def test_rejects_a_backbone_row_without_pdb_text():
    def keyless_generator(length, samples, seed):
        return [{"backbone_id": "bb0"}]

    with pytest.raises(ValueError, match="missing the 'pdb_text' key"):
        generate_backbones(120, 1, 1, keyless_generator)


def test_fills_in_a_backbone_id_when_the_generator_omits_one():
    def anonymous_generator(length, samples, seed):
        return [{"pdb_text": fake_backbone_pdb(length)} for _ in range(samples)]

    backbones = generate_backbones(120, 2, 5, anonymous_generator)

    assert [b["backbone_id"] for b in backbones] == ["backbone_0", "backbone_1"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_scaffold_backbone.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'antigenify_surface.scaffold.backbone'`

- [ ] **Step 3: Write the backbone module (pure part only)**

Create `src/antigenify_surface/scaffold/backbone.py`:

```python
"""Unconditional FrameDiff backbone generation behind an injected callable.

The backbone carries no knowledge of the epitopes; they enter only at the design
step as fixed sequence positions. That is the deliberate M3a limitation, not an
oversight: nothing here constrains epitope geometry.

The real FrameDiff adapter is added in a later task and is exercised only by the
gated integration test.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from .geometry import ca_coordinates

BackboneGenerator = Callable[[int, int, int], Iterable[dict[str, Any]]]


def generate_backbones(
    length: int,
    samples: int,
    seed: int,
    generator: BackboneGenerator,
) -> list[dict[str, Any]]:
    """Generate `samples` backbones of `length` residues, validating every row."""

    rows = list(generator(length, samples, seed))
    if len(rows) != samples:
        raise ValueError(f"generator returned {len(rows)} backbones, expected {samples}")
    backbones: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        # The generator is an out-of-process GPU adapter, so name the offending
        # backbone rather than surfacing a bare KeyError from inside a batch.
        if "pdb_text" not in row:
            raise ValueError(f"backbone {index} is missing the 'pdb_text' key")
        pdb_text = row["pdb_text"]
        # Prefer the generator's own id in errors: that is what a log grep uses,
        # whereas the ordinal is only a position within this batch.
        identifier = row.get("backbone_id") or f"backbone_{index}"
        residues = int(ca_coordinates(pdb_text).shape[0])
        if residues != length:
            raise ValueError(
                f"backbone {identifier} has {residues} residues, expected {length}"
            )
        backbones.append({"backbone_id": identifier, "pdb_text": pdb_text})
    return backbones


__all__ = ["BackboneGenerator", "generate_backbones"]
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_scaffold_backbone.py -q`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/scaffold/backbone.py tests/test_scaffold_backbone.py
git commit -m "feat: validate generated backbones against the planned length

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Task 6: Refold — ESMFold self-consistency scoring

**Files:**
- Create: `src/antigenify_surface/scaffold/refold.py`
- Test: `tests/test_scaffold_refold.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_scaffold_refold.py`:

```python
import pytest

from antigenify_surface.scaffold.fakes import fake_backbone_pdb, fake_folder, noisy_folder
from antigenify_surface.scaffold.geometry import ca_coordinates
from antigenify_surface.scaffold.refold import mean_plddt, refold


def test_refolding_onto_the_same_geometry_scores_near_zero():
    backbone_ca = ca_coordinates(fake_backbone_pdb(60))

    scored = refold("G" * 60, backbone_ca, fake_folder)

    assert scored["scrmsd"] == pytest.approx(0.0, abs=1e-6)
    assert scored["plddt"] == 85.0
    assert scored["refolded_pdb"].startswith("ATOM")


def test_a_displaced_refold_scores_above_zero():
    backbone_ca = ca_coordinates(fake_backbone_pdb(60))

    scored = refold("G" * 60, backbone_ca, noisy_folder(3.0))

    assert scored["scrmsd"] > 2.0


def test_a_refold_of_the_wrong_length_is_rejected():
    backbone_ca = ca_coordinates(fake_backbone_pdb(60))

    def short_folder(sequence):
        return {"pdb_text": fake_backbone_pdb(59)}

    with pytest.raises(ValueError, match="refolded 59 residues"):
        refold("G" * 60, backbone_ca, short_folder)


def test_a_folder_without_plddt_is_tolerated():
    backbone_ca = ca_coordinates(fake_backbone_pdb(10))

    def plain_folder(sequence):
        return {"pdb_text": fake_backbone_pdb(10)}

    assert refold("G" * 10, backbone_ca, plain_folder)["plddt"] is None


def test_mean_plddt_averages_the_ca_b_factor_column():
    pdb = (
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N\n"
        "ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00 80.00           C\n"
        "ATOM      3  CA  GLY A   2       0.000   0.000   0.000  1.00 90.00           C\n"
    )
    assert mean_plddt(pdb) == pytest.approx(85.0)


def test_mean_plddt_rejects_a_pdb_with_no_ca_atoms():
    with pytest.raises(ValueError, match="no CA atoms"):
        mean_plddt("END\n")


def test_mean_plddt_rejects_a_truncated_record():
    # 60 chars: past ca_coordinates' 54-char guard but short of the B-factor field.
    with pytest.raises(ValueError, match="too short"):
        mean_plddt("ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00\n")


def test_refold_rejects_a_folder_without_pdb_text():
    backbone_ca = ca_coordinates(fake_backbone_pdb(3))
    with pytest.raises(ValueError, match="no 'pdb_text'"):
        refold("GGG", backbone_ca, lambda sequence: {"plddt": 50.0})


def test_refold_rejects_non_finite_coordinates():
    # ESMFold can emit NaN coordinates for a hard sequence; left unguarded they
    # reach aligned_rmsd's SVD as a cryptic LinAlgError.
    backbone_ca = ca_coordinates(fake_backbone_pdb(3))

    def nan_folder(sequence):
        lines = []
        for index in range(3):
            x = "nan" if index == 0 else f"{float(index):.3f}"
            lines.append(
                f"ATOM  {index + 1:>5}  CA  ALA A{index + 1:>4}    "
                f"{x:>8}{0.0:8.3f}{0.0:8.3f}  1.00 85.00           C"
            )
        return {"pdb_text": "\n".join(lines) + "\n"}

    with pytest.raises(ValueError, match="non-finite"):
        refold("GGG", backbone_ca, nan_folder)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_scaffold_refold.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'antigenify_surface.scaffold.refold'`

- [ ] **Step 3: Write the refold module (pure part only)**

Create `src/antigenify_surface/scaffold/refold.py`:

```python
"""Self-consistency refolding behind an injected callable.

scRMSD compares the ESMFold structure of the *designed sequence* to the backbone
that sequence was designed for. It says whether the design refolds to its intended
backbone and nothing else: it is not evidence of expression, of MHC presentation,
or of any epitope adopting a particular structure.

The real ESMFold adapter is added in a later task and is exercised only by the
gated integration test.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .geometry import aligned_rmsd, ca_coordinates

Folder = Callable[[str], dict[str, Any]]


# pLDDT lands in the B-factor field, columns 61-66 (0-based [60:66]), so a record
# shorter than 66 chars cannot hold one.
_BFACTOR_END = 66


def mean_plddt(pdb_text: str) -> float:
    """Mean CA B-factor, which is where ESMFold writes pLDDT (0-100)."""

    values = []
    for line in pdb_text.splitlines():
        if not (line[:6].strip() == "ATOM" and line[12:16].strip() == "CA"):
            continue
        # ca_coordinates only guards to column 54; a record truncated between 54
        # and 66 would otherwise die in float() with an empty string.
        if len(line) < _BFACTOR_END:
            raise ValueError(
                f"ATOM record too short to hold a B-factor ({len(line)} chars, "
                f"need {_BFACTOR_END}): {line!r}"
            )
        values.append(float(line[60:66]))
    if not values:
        raise ValueError("no CA atoms found in PDB text")
    return sum(values) / len(values)


def refold(sequence: str, backbone_ca: np.ndarray, folder: Folder) -> dict[str, Any]:
    """Refold a designed sequence and score self-consistency against its backbone."""

    try:
        row = folder(sequence)
    except ValueError:
        raise  # already the boundary's contract type
    except Exception as error:
        # A real folder (ESMFold) can raise a CUDA OOM or other RuntimeError at
        # inference time. Re-raise as ValueError so the pipeline's per-design
        # handler records one refold failure instead of aborting the whole batch.
        raise ValueError(f"folder raised {type(error).__name__}: {error}") from error
    # The folder is an out-of-process GPU adapter, so validate its output at the
    # boundary rather than surfacing a bare KeyError downstream.
    if "pdb_text" not in row:
        raise ValueError("folder returned no 'pdb_text'")
    refolded_ca = ca_coordinates(row["pdb_text"])
    if refolded_ca.shape[0] != backbone_ca.shape[0]:
        raise ValueError(
            f"folder refolded {refolded_ca.shape[0]} residues, backbone has "
            f"{backbone_ca.shape[0]}"
        )
    # ESMFold can return non-finite coordinates for a hard sequence. Left alone
    # those reach aligned_rmsd's SVD as a cryptic LinAlgError; raise a clear error
    # at the boundary so the pipeline (Task 10) records a per-design refold failure
    # instead of aborting the patient's batch.
    if not np.isfinite(refolded_ca).all():
        raise ValueError("folder returned non-finite coordinates")
    return {
        "scrmsd": aligned_rmsd(refolded_ca, backbone_ca),
        "plddt": row.get("plddt"),
        "refolded_pdb": row["pdb_text"],
    }


__all__ = ["Folder", "mean_plddt", "refold"]
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_scaffold_refold.py -q`
Expected: PASS (9 tests)

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/scaffold/refold.py tests/test_scaffold_refold.py
git commit -m "feat: score refolded designs against their generating backbone

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---
## Task 7: Validate — epitope preservation and self-consistency

**Files:**
- Create: `src/antigenify_surface/scaffold/validate.py`
- Test: `tests/test_scaffold_validate.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_scaffold_validate.py`:

```python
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_scaffold_validate.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'antigenify_surface.scaffold.validate'`

- [ ] **Step 3: Write the validate module**

Create `src/antigenify_surface/scaffold/validate.py`:

```python
"""The two acceptance checks for a designed scaffold.

(a) Epitope preservation: every fixed epitope residue appears verbatim at its
    assigned position. This is a hard failure — never repaired, never softened to
    a warning, and never outweighed by a good scRMSD.
(b) Self-consistency: scRMSD at or below the configured threshold.

A design passing both is "accepted", meaning a self-consistent, designable
scaffold that carries the epitope sequences. Nothing stronger is claimed: this is
not evidence of expression, presentation, or immunogenicity.
"""

from __future__ import annotations

from typing import Any


def _require_length(sequence: str, layout: dict[str, Any]) -> None:
    if len(sequence) != layout["length"]:
        raise ValueError(
            f"design length {len(sequence)} != layout length {layout['length']}"
        )


def epitope_preservation(sequence: str, layout: dict[str, Any]) -> dict[str, Any]:
    """Check every epitope segment appears verbatim at its assigned position."""

    _require_length(sequence, layout)
    violations = []
    for segment in layout["segments"]:
        observed = sequence[segment["epitope_start"]:segment["epitope_end"]]
        if observed != segment["sequence"]:
            violations.append(
                {
                    "index": segment["index"],
                    "expected": segment["sequence"],
                    "observed": observed,
                    "epitope_start": segment["epitope_start"],
                }
            )
    return {"preserved": not violations, "violations": violations}


def flanks_preserved(sequence: str, layout: dict[str, Any]) -> bool:
    """Check the fixed flanks survived design too.

    Reported separately from epitope preservation: a broken flank is an adapter
    bug worth seeing, but it is not the immutable-epitope guarantee.
    """

    _require_length(sequence, layout)
    return all(
        sequence[index] == layout["fixed_sequence"][index]
        for index in layout["flank_positions"]
    )


def evaluate_design(
    design: dict[str, Any],
    scrmsd: float,
    layout: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    """Merge the two acceptance checks into one design record."""

    preservation = epitope_preservation(design["sequence"], layout)
    self_consistent = float(scrmsd) <= float(threshold)
    return {
        **design,
        "scrmsd": float(scrmsd),
        "epitopes_preserved": preservation["preserved"],
        "epitope_violations": preservation["violations"],
        "flanks_preserved": flanks_preserved(design["sequence"], layout),
        "self_consistent": self_consistent,
        "accepted": preservation["preserved"] and self_consistent,
    }


__all__ = ["epitope_preservation", "evaluate_design", "flanks_preserved"]
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_scaffold_validate.py -q`
Expected: PASS (11 tests)

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/scaffold/validate.py tests/test_scaffold_validate.py
git commit -m "feat: enforce verbatim epitope preservation and scRMSD acceptance

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Task 8: Provenance — freeze weights, tools, pool, config, and seeds

**Files:**
- Create: `src/antigenify_surface/scaffold/provenance.py`
- Test: `tests/test_scaffold_provenance.py`

This reuses M2's `freeze_inputs` (`src/antigenify_surface/neoantigen/manifest.py`) for the path/version/SHA-256 records rather than re-implementing hashing. Import it; do not modify it.

- [ ] **Step 1: Write the failing test**

Create `tests/test_scaffold_provenance.py`:

```python
import pytest

from antigenify_surface.neoantigen.export import SCHEMA_VERSION as NEO_SCHEMA_VERSION
from antigenify_surface.scaffold.config import ScaffoldConfig
from antigenify_surface.scaffold.provenance import freeze_scaffold_inputs


@pytest.fixture
def frozen_paths(tmp_path):
    weights = tmp_path / "best_weights.pth"
    weights.write_bytes(b"framediff weights")
    mpnn = tmp_path / "v_48_020.pt"
    mpnn.write_bytes(b"proteinmpnn weights")
    return {"framediff_weights": weights, "proteinmpnn_weights": mpnn}


def test_records_hashes_versions_config_and_seeds(frozen_paths):
    config = ScaffoldConfig(n_epitopes=3, backbone_seed=11, design_seed=22)

    record = freeze_scaffold_inputs(
        frozen_paths,
        {"framediff_weights": "paper", "proteinmpnn_weights": "v_48_020"},
        config,
        patient_id="P1",
        pool_sha256="b" * 64,
        tool_versions={"esmfold": "esmfold_v1", "proteinmpnn": "vendored-snapshot"},
    )

    assert len(record["inputs"]["framediff_weights"]["sha256"]) == 64
    assert record["inputs"]["proteinmpnn_weights"]["version"] == "v_48_020"
    assert record["config"] == config.as_dict()
    assert record["seeds"] == {"backbone": 11, "design": 22}
    assert record["epitope_pool"] == {
        "patient_id": "P1",
        "schema_version": NEO_SCHEMA_VERSION,
        "sha256": "b" * 64,
    }
    assert record["tool_versions"]["esmfold"] == "esmfold_v1"
    assert record["created_utc"].endswith("+00:00")


def test_missing_required_inputs_fail_loudly(frozen_paths):
    del frozen_paths["framediff_weights"]
    with pytest.raises(ValueError, match="framediff_weights"):
        freeze_scaffold_inputs(
            frozen_paths,
            {"proteinmpnn_weights": "v_48_020"},
            ScaffoldConfig(),
            patient_id="P1",
            pool_sha256="b" * 64,
            tool_versions={},
        )


def test_an_unversioned_input_fails_loudly(frozen_paths):
    with pytest.raises(ValueError, match="version"):
        freeze_scaffold_inputs(
            frozen_paths,
            {"framediff_weights": "paper"},
            ScaffoldConfig(),
            patient_id="P1",
            pool_sha256="b" * 64,
            tool_versions={},
        )


def test_a_short_pool_hash_is_rejected(frozen_paths):
    with pytest.raises(ValueError, match="sha256"):
        freeze_scaffold_inputs(
            frozen_paths,
            {"framediff_weights": "paper", "proteinmpnn_weights": "v_48_020"},
            ScaffoldConfig(),
            patient_id="P1",
            pool_sha256="short",
            tool_versions={},
        )


def test_the_record_is_json_serialisable(frozen_paths):
    import json

    record = freeze_scaffold_inputs(
        frozen_paths,
        {"framediff_weights": "paper", "proteinmpnn_weights": "v_48_020"},
        ScaffoldConfig(),
        patient_id="P1",
        pool_sha256="b" * 64,
        tool_versions={"esmfold": "esmfold_v1"},
    )
    assert json.loads(json.dumps(record, sort_keys=True))["config"]["flank"] == "AAY"


def test_missing_esmfold_tool_version_fails_loudly(frozen_paths):
    # tool_versions is the only provenance for the ESMFold model, so its absence
    # must fail loudly rather than produce a record that cannot reproduce the run.
    with pytest.raises(ValueError, match="esmfold"):
        freeze_scaffold_inputs(
            frozen_paths,
            {"framediff_weights": "paper", "proteinmpnn_weights": "v_48_020"},
            ScaffoldConfig(),
            patient_id="P1",
            pool_sha256="b" * 64,
            tool_versions={"proteinmpnn": "vendored-snapshot"},
        )


def test_a_non_hex_pool_hash_is_rejected(frozen_paths):
    # 64 characters but not hex: the error message claims a hex digest, so enforce it.
    with pytest.raises(ValueError, match="sha256"):
        freeze_scaffold_inputs(
            frozen_paths,
            {"framediff_weights": "paper", "proteinmpnn_weights": "v_48_020"},
            ScaffoldConfig(),
            patient_id="P1",
            pool_sha256="z" * 64,
            tool_versions={"esmfold": "esmfold_v1"},
        )
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_scaffold_provenance.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'antigenify_surface.scaffold.provenance'`

- [ ] **Step 3: Write the provenance module**

Create `src/antigenify_surface/scaffold/provenance.py`:

```python
"""Freeze a scaffold run's inputs so the run is reproducible from the record alone.

Pins the FrameDiff weights, the ProteinMPNN model, the M2 pool, the tool versions,
the full config, and both sampling seeds. File hashing is M2's `freeze_inputs`,
reused rather than re-implemented.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..neoantigen.export import SCHEMA_VERSION as NEO_SCHEMA_VERSION
from ..neoantigen.manifest import freeze_inputs
from .config import ScaffoldConfig

REQUIRED_INPUTS = ("framediff_weights", "proteinmpnn_weights")
# ESMFold is version-recorded rather than hashed (its weights live in a torch hub
# cache with no stable local path — see the plan's Deviations note), so
# tool_versions is the ONLY provenance for the ESMFold model. Make it mandatory,
# so a record can never silently omit which checkpoint refolded the designs.
REQUIRED_TOOL_VERSIONS = ("esmfold",)

_HEX_DIGITS = set("0123456789abcdefABCDEF")


def freeze_scaffold_inputs(
    paths: dict[str, Path],
    versions: dict[str, str],
    config: ScaffoldConfig,
    patient_id: str,
    pool_sha256: str,
    tool_versions: dict[str, str],
) -> dict[str, Any]:
    """Record every pinned input of one scaffold-generation run."""

    missing = [name for name in REQUIRED_INPUTS if name not in paths]
    if missing:
        raise ValueError(f"missing required frozen inputs: {', '.join(missing)}")
    if not (
        isinstance(pool_sha256, str)
        and len(pool_sha256) == 64
        and all(char in _HEX_DIGITS for char in pool_sha256)
    ):
        raise ValueError("pool_sha256 must be a 64-character SHA-256 hex digest")
    frozen = freeze_inputs(paths, versions)
    # After the file hashes are in hand, the record's own completeness contract:
    # the tools that are version-recorded rather than hashed must be present.
    missing_tools = [name for name in REQUIRED_TOOL_VERSIONS if not tool_versions.get(name)]
    if missing_tools:
        raise ValueError(f"tool_versions must record: {', '.join(missing_tools)}")
    return {
        "created_utc": frozen["created_utc"],
        "inputs": frozen["inputs"],
        "epitope_pool": {
            "patient_id": patient_id,
            "schema_version": NEO_SCHEMA_VERSION,
            "sha256": pool_sha256,
        },
        "config": config.as_dict(),
        "seeds": {"backbone": config.backbone_seed, "design": config.design_seed},
        "tool_versions": dict(tool_versions),
    }


__all__ = ["REQUIRED_INPUTS", "REQUIRED_TOOL_VERSIONS", "freeze_scaffold_inputs"]
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_scaffold_provenance.py -q`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/scaffold/provenance.py tests/test_scaffold_provenance.py
git commit -m "feat: freeze scaffold-run weights, pool, config, and seeds

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Task 9: Export — versioned per-patient design records

**Files:**
- Create: `src/antigenify_surface/scaffold/export.py`
- Test: `tests/test_scaffold_export.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_scaffold_export.py`:

```python
import json

import pytest

from antigenify_surface.scaffold.config import ScaffoldConfig
from antigenify_surface.scaffold.export import SCHEMA_VERSION, export_patient_designs
from antigenify_surface.scaffold.layout import plan_layout, top_epitopes


def epitope(sequence, rank):
    return {"patient_id": "P1", "sequence": sequence, "length": len(sequence), "start": 0,
            "gene": "G", "transcript": "T", "protein_position": 5, "hgvsp": "p.A5W",
            "vaf": 0.5, "best_allele": "HLA-A*02:01", "score": 0.9, "rank": rank,
            "wt_sequence": "A" * len(sequence), "wt_rank": rank + 2.0, "agretopicity": 2.0}


@pytest.fixture
def layout():
    config = ScaffoldConfig(n_epitopes=2, flank="AAY", body_per_epitope=25)
    return plan_layout(top_epitopes([epitope("WCDEFGHIK", 0.1), epitope("YLMNPQRST", 0.2)], 2),
                       config)


def design(layout, patient_id="P1", accepted=True):
    return {"patient_id": patient_id, "backbone_id": "bb0", "design_index": 0,
            "sequence": "".join(layout["fixed_sequence"].get(i, "G")
                                for i in range(layout["length"])),
            "mpnn_score": 1.4, "plddt": 85.0, "scrmsd": 1.1,
            "epitopes_preserved": True, "epitope_violations": [], "flanks_preserved": True,
            "self_consistent": accepted, "accepted": accepted,
            "backbone_pdb": "P1/bb0.pdb", "refolded_pdb": "P1/bb0_d0.pdb"}


def test_export_writes_schema_layout_designs_and_provenance(tmp_path, layout):
    provenance = {"inputs": {"framediff_weights": {"sha256": "a" * 64}}}
    path = tmp_path / "P1.json"

    export_patient_designs(path, "P1", [design(layout)], layout, provenance)

    data = json.loads(path.read_text())
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["patient_id"] == "P1"
    assert data["design_count"] == 1
    assert data["accepted_count"] == 1
    assert data["provenance"] == provenance
    assert data["layout"]["length"] == layout["length"]
    assert data["layout"]["segments"][0]["sequence"] == "WCDEFGHIK"
    assert data["designs"][0]["scrmsd"] == 1.1


def test_export_omits_the_non_json_layout_internals(tmp_path, layout):
    path = tmp_path / "P1.json"
    export_patient_designs(path, "P1", [design(layout)], layout, {"ok": True})

    data = json.loads(path.read_text())
    assert "fixed_sequence" not in data["layout"]
    assert "designable_positions" not in data["layout"]


def test_export_counts_only_accepted_designs_as_accepted(tmp_path, layout):
    path = tmp_path / "P1.json"
    designs = [design(layout), design(layout, accepted=False)]

    export_patient_designs(path, "P1", designs, layout, {"ok": True})

    data = json.loads(path.read_text())
    assert data["design_count"] == 2
    assert data["accepted_count"] == 1


def test_export_requires_matching_patient(tmp_path, layout):
    with pytest.raises(ValueError, match="patient"):
        export_patient_designs(tmp_path / "P1.json", "P1",
                               [design(layout, patient_id="OTHER")], layout, {"ok": True})


def test_export_catches_a_foreign_patient_beyond_the_first_design(tmp_path, layout):
    # No cross-patient pooling: the guard must scan every design, not just the
    # first, or a foreign design could ride along in a mixed batch.
    designs = [design(layout), design(layout, patient_id="OTHER")]
    with pytest.raises(ValueError, match="OTHER"):
        export_patient_designs(tmp_path / "P1.json", "P1", designs, layout, {"ok": True})


def test_export_rejects_empty_provenance(tmp_path, layout):
    with pytest.raises(ValueError, match="provenance"):
        export_patient_designs(tmp_path / "P1.json", "P1", [design(layout)], layout, None)


def test_export_rejects_an_accepted_design_whose_epitopes_are_not_preserved(tmp_path, layout):
    broken = dict(design(layout), epitopes_preserved=False)
    with pytest.raises(ValueError, match="preserved"):
        export_patient_designs(tmp_path / "P1.json", "P1", [broken], layout, {"ok": True})


def test_export_creates_missing_parent_directories(tmp_path, layout):
    path = tmp_path / "nested" / "deeper" / "P1.json"
    export_patient_designs(path, "P1", [design(layout)], layout, {"ok": True})
    assert path.exists()


def test_export_accepts_an_empty_design_list(tmp_path, layout):
    path = tmp_path / "P1.json"
    export_patient_designs(path, "P1", [], layout, {"ok": True})

    data = json.loads(path.read_text())
    assert data["design_count"] == 0
    assert data["accepted_count"] == 0
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/test_scaffold_export.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'antigenify_surface.scaffold.export'`

- [ ] **Step 3: Write the export module**

Create `src/antigenify_surface/scaffold/export.py`:

```python
"""Versioned per-patient scaffold-design export with provenance.

Mirrors M2's pool export: schema version, patient key, counts, records, provenance.
The full funnel is written, not just the accepted designs, so the designable yield
can be reported honestly from the file alone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .layout import layout_summary

SCHEMA_VERSION = "scaffold-v1"


def export_patient_designs(
    path: Path,
    patient_id: str,
    designs: list[dict[str, Any]],
    layout: dict[str, Any],
    provenance: dict[str, Any],
) -> None:
    """Write one patient's designs as versioned JSON with provenance."""

    for design in designs:
        if design["patient_id"] != patient_id:
            raise ValueError(
                f"design patient {design['patient_id']!r} != export patient {patient_id!r}"
            )
        # Defence in depth: `validate` already refuses to accept a design whose
        # epitopes were altered, so this can only fire if a caller hand-built one.
        if design["accepted"] and not design["epitopes_preserved"]:
            raise ValueError(
                f"design {design['backbone_id']}/{design['design_index']} is marked "
                "accepted but its epitopes are not preserved"
            )
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("provenance must be a non-empty dict")
    document = {
        "schema_version": SCHEMA_VERSION,
        "patient_id": patient_id,
        "design_count": len(designs),
        "accepted_count": sum(1 for design in designs if design["accepted"]),
        "layout": layout_summary(layout),
        "designs": designs,
        "provenance": provenance,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=True matches M2's export, but a NaN/Infinity here would emit the
    # JS-only literals a strict JSON reader rejects. scrmsd cannot be non-finite
    # (Task 6's refold raises on non-finite coordinates before scoring) and plddt
    # is guarded at its source in mean_plddt, so no non-finite value reaches here.
    destination.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )


__all__ = ["SCHEMA_VERSION", "export_patient_designs"]
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/test_scaffold_export.py -q`
Expected: PASS (9 tests)

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/scaffold/export.py tests/test_scaffold_export.py
git commit -m "feat: export per-patient scaffold designs with provenance

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Task 10: Pipeline — wiring and the funnel ledger

> **Review carry-over (address when implementing this task):** `refold` now raises
> a named `ValueError` when the folder returns no `pdb_text`, a wrong-length
> structure, or non-finite coordinates (ESMFold can emit NaN for a hard sequence —
> verified it surfaces as a `LinAlgError` from the RMSD SVD otherwise, NOT a silent
> rejection as an earlier note wrongly assumed). With the fake folders this never
> fires, but on the real path it can, so the per-design loop below must catch a
> refold-stage `ValueError`, record that design as a non-accepted refold failure,
> and increment a `refold_failures` ledger counter — one degenerate design must not
> abort a whole patient's batch. Wire this in when writing `pipeline.py`; the fake
> pipeline tests keep `refold_failures == 0`. (The exact ledger/record shape is
> settled at dispatch time.)

**Files:**
- Create: `src/antigenify_surface/scaffold/pipeline.py`
- Test: `tests/integration/test_scaffold_pipeline.py` (wiring tests now; the gated real-tool test is added in Task 12, matching how `tests/integration/test_neo_pipeline.py` holds both)

- [ ] **Step 1: Write the failing test**

Create `tests/integration/test_scaffold_pipeline.py`:

```python
import json

import pytest

from antigenify_surface.scaffold.config import ScaffoldConfig
from antigenify_surface.scaffold.export import export_patient_designs
from antigenify_surface.scaffold.fakes import (
    breaking_designer,
    fake_backbone_generator,
    fake_designer,
    fake_folder,
    noisy_folder,
)
from antigenify_surface.scaffold.layout import plan_layout, top_epitopes
from antigenify_surface.scaffold.pipeline import accepted_designs, run_scaffold_generation


def epitope(sequence, rank):
    return {"patient_id": "P1", "sequence": sequence, "length": len(sequence), "start": 0,
            "gene": "G", "transcript": "T", "protein_position": 5, "hgvsp": "p.A5W",
            "vaf": 0.5, "best_allele": "HLA-A*02:01", "score": 0.9, "rank": rank,
            "wt_sequence": "A" * len(sequence), "wt_rank": rank + 2.0, "agretopicity": 2.0}


def pool():
    return [epitope("WCDEFGHIK", 0.1), epitope("YLMNPQRST", 0.2), epitope("FVWYACDEG", 0.9)]


def small_config(**overrides):
    defaults = dict(n_epitopes=2, flank="AAY", body_per_epitope=25,
                    samples_per_length=2, seq_per_sample=3, scrmsd_threshold=2.0)
    return ScaffoldConfig(**{**defaults, **overrides})


PROVENANCE = {"inputs": {"framediff_weights": {"sha256": "a" * 64}}}


def test_pipeline_runs_the_whole_funnel_with_fake_adapters():
    config = small_config()

    layout, designs, ledger = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, fake_folder, PROVENANCE,
    )

    assert layout["length"] == 100
    assert ledger["patient_id"] == "P1"
    assert ledger["epitopes_available"] == 3
    assert ledger["epitopes_used"] == 2
    assert ledger["scaffold_length"] == 100
    assert ledger["backbones_generated"] == 2
    assert ledger["sequences_designed"] == 6
    assert ledger["sequences_refolded"] == 6
    assert ledger["refold_failures"] == 0
    assert ledger["epitope_preservation_failures"] == 0
    assert ledger["self_consistency_passes"] == 6
    assert ledger["designs_accepted"] == 6
    assert ledger["provenance"] == PROVENANCE
    assert len(designs) == 6
    assert len(accepted_designs(designs)) == 6
    # The funnel reconciles: every designed sequence either refolded or failed.
    assert (
        ledger["sequences_designed"]
        == ledger["sequences_refolded"] + ledger["refold_failures"]
    )


def test_every_accepted_design_carries_its_epitopes_verbatim():
    config = small_config()

    layout, designs, _ = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, fake_folder, PROVENANCE,
    )

    for design in accepted_designs(designs):
        for segment in layout["segments"]:
            start, end = segment["epitope_start"], segment["epitope_end"]
            assert design["sequence"][start:end] == segment["sequence"]


def test_the_patient_key_is_on_every_design():
    _, designs, _ = run_scaffold_generation(
        "P1", pool(), small_config(), fake_backbone_generator, fake_designer, fake_folder,
        PROVENANCE,
    )
    assert {d["patient_id"] for d in designs} == {"P1"}


def test_designs_are_keyed_by_backbone_and_design_index():
    _, designs, _ = run_scaffold_generation(
        "P1", pool(), small_config(), fake_backbone_generator, fake_designer, fake_folder,
        PROVENANCE,
    )
    keys = {(d["backbone_id"], d["design_index"]) for d in designs}
    assert len(keys) == 6


def test_a_poorly_refolding_design_is_counted_but_not_accepted():
    config = small_config()

    _, designs, ledger = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, noisy_folder(4.0),
        PROVENANCE,
    )

    assert ledger["sequences_refolded"] == 6
    assert ledger["self_consistency_passes"] == 0
    assert ledger["designs_accepted"] == 0
    assert ledger["epitope_preservation_failures"] == 0
    assert accepted_designs(designs) == []
    assert all(d["scrmsd"] > config.scrmsd_threshold for d in designs)


def test_an_altered_epitope_residue_is_counted_and_never_accepted():
    config = small_config()
    layout = plan_layout(top_epitopes(pool(), config.n_epitopes), config)
    corrupt_at = layout["segments"][0]["epitope_start"] + 2

    _, designs, ledger = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, breaking_designer(corrupt_at),
        fake_folder, PROVENANCE,
    )

    assert ledger["epitope_preservation_failures"] == 6
    assert ledger["self_consistency_passes"] == 6
    assert ledger["designs_accepted"] == 0
    assert accepted_designs(designs) == []
    assert designs[0]["epitope_violations"][0]["index"] == 0


def test_a_refold_failure_is_recorded_not_aborted():
    # On the real path ESMFold can produce a degenerate structure; refold() then
    # raises. One such design must be recorded as a non-accepted refold failure,
    # not abort the whole patient's batch, and the funnel must still reconcile.
    config = small_config(samples_per_length=1, seq_per_sample=2)

    def failing_folder(sequence):
        raise ValueError("simulated ESMFold failure")

    _, designs, ledger = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, failing_folder,
        PROVENANCE,
    )

    assert ledger["sequences_designed"] == 2
    assert ledger["sequences_refolded"] == 0
    assert ledger["refold_failures"] == 2
    assert ledger["designs_accepted"] == 0
    assert accepted_designs(designs) == []
    assert len(designs) == 2  # the whole funnel is still recorded
    assert designs[0]["scrmsd"] is None
    assert designs[0]["accepted"] is False
    assert designs[0]["epitopes_preserved"] is True  # preservation is independent of refold
    assert "simulated ESMFold failure" in designs[0]["refold_error"]
    # fake_designer preserves the epitopes, so a refold failure is not a
    # preservation failure.
    assert ledger["epitope_preservation_failures"] == 0


def test_a_mixed_batch_reconciles_across_all_three_outcomes():
    # accept + scRMSD-reject + refold-failure in one run: the per-design continue
    # and the ledger increments must interact correctly, not just in all-pass or
    # all-fail runs. fake_designer produces identical sequences, so the folder is
    # stateful (keyed on call order) to give each design a different outcome.
    config = small_config(samples_per_length=1, seq_per_sample=3)
    calls = {"n": 0}

    def mixed_folder(sequence):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("simulated ESMFold failure")
        if calls["n"] == 2:
            return noisy_folder(4.0)(sequence)
        return fake_folder(sequence)

    _, designs, ledger = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, mixed_folder, PROVENANCE,
    )

    assert ledger["sequences_designed"] == 3
    assert ledger["sequences_refolded"] == 2
    assert ledger["refold_failures"] == 1
    assert ledger["self_consistency_passes"] == 1
    assert ledger["designs_accepted"] == 1
    assert ledger["sequences_designed"] == ledger["sequences_refolded"] + ledger["refold_failures"]
    assert len(designs) == 3
    assert len(accepted_designs(designs)) == 1


def test_refold_failure_and_normal_records_share_a_key_set():
    # The two record-construction paths (evaluate_design vs the failure literal)
    # must not drift: the export and any consumer iterate designs uniformly.
    config = small_config(samples_per_length=1, seq_per_sample=1)
    _, normal, _ = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, fake_folder, PROVENANCE,
    )

    def failing_folder(sequence):
        raise ValueError("simulated ESMFold failure")

    _, failed, _ = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, failing_folder, PROVENANCE,
    )
    assert set(failed[0]) - set(normal[0]) == {"refold_error"}
    assert set(normal[0]) - set(failed[0]) == set()


def test_a_refold_failure_still_references_its_backbone_pdb(tmp_path):
    config = small_config(samples_per_length=1, seq_per_sample=1)

    def failing_folder(sequence):
        raise ValueError("simulated ESMFold failure")

    _, designs, _ = run_scaffold_generation(
        "P1", pool(), config, fake_backbone_generator, fake_designer, failing_folder,
        PROVENANCE, pdb_dir=tmp_path,
    )
    design = designs[0]
    assert design["backbone_pdb"] is not None
    assert (tmp_path / design["backbone_pdb"]).exists()
    assert design["refolded_pdb"] is None


def test_pdbs_are_written_and_referenced_when_a_directory_is_given(tmp_path):
    _, designs, _ = run_scaffold_generation(
        "P1", pool(), small_config(samples_per_length=1, seq_per_sample=1),
        fake_backbone_generator, fake_designer, fake_folder, PROVENANCE, pdb_dir=tmp_path,
    )

    design = designs[0]
    assert (tmp_path / design["backbone_pdb"]).exists()
    assert (tmp_path / design["refolded_pdb"]).exists()
    assert design["backbone_pdb"].startswith("P1/")


def test_no_pdbs_are_written_without_a_directory():
    _, designs, _ = run_scaffold_generation(
        "P1", pool(), small_config(), fake_backbone_generator, fake_designer, fake_folder,
        PROVENANCE,
    )
    assert designs[0]["backbone_pdb"] is None
    assert designs[0]["refolded_pdb"] is None


def test_a_pool_smaller_than_n_fails_before_any_gpu_work():
    def exploding_generator(length, samples, seed):
        raise AssertionError("the generator must not be called for an unusable pool")

    with pytest.raises(ValueError, match="needs 5"):
        run_scaffold_generation(
            "P1", pool(), small_config(n_epitopes=5), exploding_generator, fake_designer,
            fake_folder, PROVENANCE,
        )


def test_the_pipeline_output_exports_cleanly(tmp_path):
    layout, designs, _ = run_scaffold_generation(
        "P1", pool(), small_config(), fake_backbone_generator, fake_designer, fake_folder,
        PROVENANCE,
    )
    path = tmp_path / "P1.json"

    export_patient_designs(path, "P1", designs, layout, PROVENANCE)

    data = json.loads(path.read_text())
    assert data["design_count"] == 6
    assert data["accepted_count"] == 6
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/integration/test_scaffold_pipeline.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'antigenify_surface.scaffold.pipeline'`

- [ ] **Step 3: Write the pipeline module**

Create `src/antigenify_surface/scaffold/pipeline.py`:

```python
"""Chain the scaffold stages on injected adapters; produce designs and a ledger.

layout -> backbone -> design -> refold -> validate, for one patient. Every GPU
call happens through an injected callable, so this module is GPU-free and fully
unit-tested with the synthetic adapters in `fakes`.

All designs are returned, not just the accepted ones: the funnel counts are the
honest way to report per-patient designable yield.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .backbone import BackboneGenerator, generate_backbones
from .config import ScaffoldConfig
from .design import Designer, design_sequences
from .geometry import ca_coordinates
from .layout import plan_layout, top_epitopes
from .refold import Folder, refold
from .validate import epitope_preservation, evaluate_design, flanks_preserved


def accepted_designs(designs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The designs that preserved their epitopes and refolded self-consistently."""

    return [design for design in designs if design["accepted"]]


def run_scaffold_generation(
    patient_id: str,
    epitopes: list[dict[str, Any]],
    config: ScaffoldConfig,
    generator: BackboneGenerator,
    designer: Designer,
    folder: Folder,
    provenance: dict[str, Any],
    pdb_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run one patient's scaffold generation; return (layout, designs, ledger)."""

    selected = top_epitopes(epitopes, config.n_epitopes)
    layout = plan_layout(selected, config)

    ledger: dict[str, Any] = {
        "patient_id": patient_id,
        "epitopes_available": len(epitopes),
        "epitopes_used": len(selected),
        "scaffold_length": layout["length"],
        "backbones_generated": 0,
        "sequences_designed": 0,
        "sequences_refolded": 0,
        # A folder that returns a degenerate structure fails one design, not the
        # batch; counted here so sequences_designed == sequences_refolded +
        # refold_failures always holds.
        "refold_failures": 0,
        # Counted apart: an altered epitope is a hard failure of the immutability
        # guarantee, while a high scRMSD is an ordinary designability outcome.
        "epitope_preservation_failures": 0,
        "self_consistency_passes": 0,
        "designs_accepted": 0,
    }

    patient_dir = None
    if pdb_dir is not None:
        patient_dir = Path(pdb_dir) / patient_id
        patient_dir.mkdir(parents=True, exist_ok=True)

    backbones = generate_backbones(
        layout["length"], config.samples_per_length, config.backbone_seed, generator
    )
    ledger["backbones_generated"] = len(backbones)

    designs: list[dict[str, Any]] = []
    for backbone in backbones:
        backbone_ca = ca_coordinates(backbone["pdb_text"])
        backbone_reference = None
        if patient_dir is not None:
            # The unstamped backbone: stamping changes residue names only, and this
            # is the geometry scRMSD is measured against.
            name = f"{backbone['backbone_id']}.pdb"
            (patient_dir / name).write_text(backbone["pdb_text"])
            backbone_reference = f"{patient_id}/{name}"

        for design in design_sequences(backbone, layout, config, designer):
            ledger["sequences_designed"] += 1
            try:
                scored = refold(design["sequence"], backbone_ca, folder)
            except ValueError as error:
                # A degenerate refold (non-finite coordinates, wrong length) must
                # fail this one design, not abort the patient's batch. Record it as
                # a non-accepted refold failure — with scrmsd None, not inf, so the
                # export never carries a non-finite number — so the funnel still
                # reconciles. Epitope preservation is independent of refolding, so
                # it is still reported.
                preservation = epitope_preservation(design["sequence"], layout)
                record = {
                    **design,
                    "patient_id": patient_id,
                    "scrmsd": None,
                    "plddt": None,
                    "epitopes_preserved": preservation["preserved"],
                    "epitope_violations": preservation["violations"],
                    "flanks_preserved": flanks_preserved(design["sequence"], layout),
                    "self_consistent": False,
                    "accepted": False,
                    "refold_error": str(error),
                    "backbone_pdb": backbone_reference,
                    "refolded_pdb": None,
                }
                ledger["refold_failures"] += 1
                if not record["epitopes_preserved"]:
                    ledger["epitope_preservation_failures"] += 1
                designs.append(record)
                continue
            ledger["sequences_refolded"] += 1

            refold_reference = None
            if patient_dir is not None:
                name = f"{backbone['backbone_id']}_d{design['design_index']}.pdb"
                (patient_dir / name).write_text(scored["refolded_pdb"])
                refold_reference = f"{patient_id}/{name}"

            record = evaluate_design(
                design, scored["scrmsd"], layout, config.scrmsd_threshold
            )
            record.update(
                patient_id=patient_id,
                plddt=scored["plddt"],
                backbone_pdb=backbone_reference,
                refolded_pdb=refold_reference,
            )
            if not record["epitopes_preserved"]:
                ledger["epitope_preservation_failures"] += 1
            if record["self_consistent"]:
                ledger["self_consistency_passes"] += 1
            if record["accepted"]:
                ledger["designs_accepted"] += 1
            designs.append(record)

    ledger["provenance"] = provenance
    return layout, designs, ledger


__all__ = ["accepted_designs", "run_scaffold_generation"]
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/integration/test_scaffold_pipeline.py -q`
Expected: PASS (14 tests)

- [ ] **Step 5: Run the whole suite to confirm nothing regressed**

Run: `python -m pytest -q`
Expected: PASS — all pre-existing tests plus the new scaffold tests; no skips other than the pre-existing gated ones.

- [ ] **Step 6: Commit**

```bash
git add src/antigenify_surface/scaffold/pipeline.py tests/integration/test_scaffold_pipeline.py
git commit -m "feat: wire the scaffold pipeline with a funnel ledger

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---
## Task 11: The three real adapters, behind the gate

**Files:**
- Create: `src/antigenify_surface/scaffold/vendored.py`
- Modify: `src/antigenify_surface/scaffold/backbone.py` (append `framediff_generator`)
- Modify: `src/antigenify_surface/scaffold/design.py` (append `parse_mpnn_fasta`, `proteinmpnn_designer`)
- Modify: `src/antigenify_surface/scaffold/refold.py` (append `esmfold_folder`)
- Test: `tests/test_scaffold_backbone.py`, `tests/test_scaffold_design.py`, `tests/test_scaffold_refold.py` (append)

These builders are the only code that touches a GPU or the vendored snapshot. Nothing in them may import `torch`, `esm`, `omegaconf`, or the vendored modules at module import time — only inside the builder function — so the package still imports on the laptop. What *is* unit-testable here, and must be tested: the actionable error when a tool is absent, and the pure ProteinMPNN FASTA parser.

**Two carry-over edits to existing functions** (from earlier reviews; the tests
above cover them). These edit already-committed code, so apply them exactly:

*In `design.py`, harden `design_sequences`* so a designer row missing `sequence`
fails with a named error like every other adapter boundary. Change:

```python
    for index, row in enumerate(rows):
        sequence = row["sequence"]
```
to:
```python
    for index, row in enumerate(rows):
        if "sequence" not in row:
            raise ValueError(f"designed row {index} has no 'sequence'")
        sequence = row["sequence"]
```

*In `refold.py`, guard `mean_plddt` against a non-finite B-factor* so the only
remaining path to a non-finite value in the export is closed (scrmsd is already
guarded). Add `import math` to the imports, then change:

```python
        values.append(float(line[60:66]))
```
to:
```python
        value = float(line[60:66])
        if not math.isfinite(value):
            raise ValueError(f"non-finite pLDDT B-factor {value!r} in: {line!r}")
        values.append(value)
```

Grounding from the vendored snapshot (read these if anything looks off):
- `vendor/se3_diffusion/experiments/inference_se3_diffusion.py:418` — `Sampler.sample(length)` returns a dict with `prot_traj` and `rigid_0_traj`; `save_traj` (line 236) writes the final state and returns `{"sample_path": ...}`. We call these two directly and deliberately skip the vendored `run_self_consistency`, because M3a scores self-consistency itself with the epitope cassettes fixed.
- `vendor/se3_diffusion/config/inference.yaml` — `defaults: [base]`, so both YAML files must be merged by hand; hydra is not running here.
- `vendor/se3_diffusion/ProteinMPNN/protein_mpnn_run.py:70` — the `--fixed_positions_jsonl` dict is keyed by the PDB's basename without `.pdb`, then by chain letter, with 1-based positions. Sequences land in `{out_folder}/seqs/{name}.fa`, and record 0 of that FASTA is the input's native sequence (line 348), not a design.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_scaffold_backbone.py`:

```python
def test_framediff_generator_names_the_missing_weights_file(tmp_path):
    from antigenify_surface.scaffold.backbone import framediff_generator

    missing = tmp_path / "absent_weights.pth"
    with pytest.raises(RuntimeError, match="absent_weights.pth"):
        framediff_generator(weights_path=missing)


def test_framediff_generator_cleans_sys_path_when_the_import_fails():
    import sys

    from antigenify_surface.scaffold.backbone import framediff_generator

    before = list(sys.path)
    try:
        framediff_generator()
    except RuntimeError:
        # A failed build (vendored stack absent) must leave sys.path as it was.
        assert sys.path == before
        return
    # On a full GPU environment the build succeeds and legitimately keeps the
    # vendored root on the path for call-time imports; nothing to assert here.
    pytest.skip("vendored FrameDiff stack importable; failure-cleanup path not exercised")
```

Append to `tests/test_scaffold_design.py`:

```python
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


def test_design_sequences_rejects_a_row_without_a_sequence(layout):
    # A real designer row that omits 'sequence' must fail with a named error at the
    # boundary, like the other adapter boundaries, not a bare KeyError.
    def keyless_designer(pdb_text, fixed, num_sequences, seed):
        return [{"score": 1.0}]

    config = ScaffoldConfig(n_epitopes=2, seq_per_sample=1)
    backbone = {"backbone_id": "bb0", "pdb_text": fake_backbone_pdb(layout["length"])}
    with pytest.raises(ValueError, match="no 'sequence'"):
        design_sequences(backbone, layout, config, keyless_designer)
```

Append to `tests/test_scaffold_refold.py`:

```python
def test_esmfold_folder_explains_how_to_install_the_extra(monkeypatch):
    import builtins

    from antigenify_surface.scaffold.refold import esmfold_folder

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "esm":
            raise ImportError("no module named esm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(RuntimeError, match="scaffold"):
        esmfold_folder()


def test_mean_plddt_rejects_a_non_finite_b_factor():
    # ESMFold pLDDT is bounded 0-100, but a garbage B-factor must not flow through
    # as a non-finite plddt that the export would serialise as an invalid-JSON token.
    line = "ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00   nan           C\n"
    with pytest.raises(ValueError, match="finite"):
        mean_plddt(line)


def test_refold_converts_a_non_value_error_from_the_folder():
    # A real folder can raise a CUDA OOM (RuntimeError); refold must re-raise it as
    # ValueError so the pipeline's per-design handler catches it rather than letting
    # it abort the whole patient's batch.
    backbone_ca = ca_coordinates(fake_backbone_pdb(10))

    def oom_folder(sequence):
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(ValueError, match="RuntimeError"):
        refold("G" * 10, backbone_ca, oom_folder)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_scaffold_backbone.py tests/test_scaffold_design.py tests/test_scaffold_refold.py -q`
Expected: FAIL — `ImportError: cannot import name 'framediff_generator'` (and the same for `parse_mpnn_fasta`, `proteinmpnn_designer`, `esmfold_folder`).

- [ ] **Step 3: Write the vendored-snapshot locator**

Create `src/antigenify_surface/scaffold/vendored.py`:

```python
"""Locate the vendored, unmodified SE(3)-diffusion / ProteinMPNN snapshot.

Nothing here imports the snapshot; it only resolves paths and turns an absent tool
into an actionable error, so the gated adapters fail loudly instead of skipping.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SE3_ROOT = REPO_ROOT / "vendor" / "se3_diffusion"
PROTEINMPNN_ROOT = SE3_ROOT / "ProteinMPNN"
DEFAULT_WEIGHTS = SE3_ROOT / "weights" / "best_weights.pth"


def require(path: Path) -> Path:
    """Return `path`, or raise with an actionable message when it is absent."""

    resolved = Path(path)
    if not resolved.exists():
        raise RuntimeError(
            f"vendored tool path not found: {resolved}. The GPU path needs the "
            "unmodified SE(3)-diffusion snapshot and its weights; run this on the "
            "HPC cluster with the snapshot present."
        )
    return resolved


def ensure_importable() -> Path:
    """Put the vendored snapshot on sys.path so its modules import unmodified.

    Call this only after the cheap path checks have passed. The snapshot has
    top-level `data`, `model`, `config`, `analysis`, and `experiments` packages, so
    prepending it can shadow same-named third-party modules; keep the window small.
    """

    root = require(SE3_ROOT)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


__all__ = [
    "DEFAULT_WEIGHTS",
    "PROTEINMPNN_ROOT",
    "REPO_ROOT",
    "SE3_ROOT",
    "ensure_importable",
    "require",
]
```

- [ ] **Step 4: Append the FrameDiff adapter to `backbone.py`**

Add these imports to the top of `src/antigenify_surface/scaffold/backbone.py`:

```python
import sys
import tempfile
from pathlib import Path

from .vendored import DEFAULT_WEIGHTS, PROTEINMPNN_ROOT, ensure_importable, require
```

Append below `generate_backbones`:

```python
def framediff_generator(
    weights_path: Path | None = None,
    gpu_id: int | None = None,
    num_t: int = 500,
    noise_scale: float = 0.1,
) -> BackboneGenerator:
    """Build a backbone generator backed by the vendored FrameDiff sampler (gated).

    Calls the vendored `Sampler.sample` / `save_traj` directly and skips the
    snapshot's own ProteinMPNN+ESMFold self-consistency loop: M3a runs that itself,
    with the epitope cassettes fixed.

    Known limitation (GPU-only, not reproducible on the laptop): the vendored
    `Sampler.__init__` unconditionally loads its own ESMFold model
    (`inference_se3_diffusion.py:125`) even though M3a never calls the
    self-consistency loop that uses it. On a single-GPU node that dead model sits
    in memory alongside the one `esmfold_folder` loads for real refolding, and its
    first-run hub download needs network. Run backbone generation and refolding as
    separate steps/processes on a tight card, or stub `esm.pretrained.esmfold_v1`
    around the `Sampler(...)` construction (validate that on the GPU node).
    """

    # Cheap path checks first, before sys.path is touched, so an absent tool is a
    # plain error rather than a half-initialised import state.
    weights = require(Path(weights_path) if weights_path else DEFAULT_WEIGHTS)
    root = ensure_importable()

    try:
        import numpy as np
        import torch
        from omegaconf import OmegaConf

        from experiments.inference_se3_diffusion import Sampler
    except ImportError as error:
        # ensure_importable prepended the vendored root; a failed import must not
        # leave it on sys.path shadowing top-level package names (data, model,
        # config, analysis, experiments) for the rest of the process.
        if sys.path and sys.path[0] == str(root):
            sys.path.pop(0)
        raise RuntimeError(
            "the vendored FrameDiff stack is required for backbone generation; it "
            "needs the vendored se3_diffusion environment "
            "(vendor/se3_diffusion/se3.yml — GPUtil, openfold, biotite, tree, "
            "pandas), not just the 'scaffold' pip extra"
        ) from error

    # inference.yaml declares `defaults: [base]`, which only hydra resolves, so
    # merge the two files by hand and drop the key.
    conf = OmegaConf.merge(
        OmegaConf.load(root / "config" / "base.yaml"),
        OmegaConf.load(root / "config" / "inference.yaml"),
    )
    OmegaConf.set_struct(conf, False)
    conf.pop("defaults", None)
    conf.inference.weights_path = str(weights)
    conf.inference.pmpnn_dir = str(PROTEINMPNN_ROOT)
    conf.inference.gpu_id = gpu_id
    conf.inference.diffusion.num_t = num_t
    conf.inference.diffusion.noise_scale = noise_scale

    def generate(length: int, samples: int, seed: int) -> list[dict[str, Any]]:
        with tempfile.TemporaryDirectory() as scratch:
            run_conf = OmegaConf.create(OmegaConf.to_container(conf, resolve=False))
            run_conf.inference.seed = seed
            run_conf.inference.name = f"m3a_len{length}_seed{seed}"
            run_conf.inference.output_dir = scratch
            # The vendored sampler seeds its own rng from the config; the diffusion
            # draws come from torch's global generator, so seed that too.
            torch.manual_seed(seed)
            sampler = Sampler(run_conf)

            rows: list[dict[str, Any]] = []
            for index in range(samples):
                sample_dir = Path(scratch) / f"sample_{index}"
                sample_dir.mkdir(parents=True, exist_ok=True)
                output = sampler.sample(length)
                paths = sampler.save_traj(
                    output["prot_traj"],
                    output["rigid_0_traj"],
                    np.ones(length),
                    output_dir=str(sample_dir),
                )
                rows.append(
                    {
                        "backbone_id": f"bb_len{length}_seed{seed}_{index}",
                        "pdb_text": Path(paths["sample_path"]).read_text(),
                    }
                )
            return rows

    return generate
```

Extend `__all__` in that file to `["BackboneGenerator", "framediff_generator", "generate_backbones"]`.

- [ ] **Step 5: Append the ProteinMPNN adapter to `design.py`**

Add these imports to the top of `src/antigenify_surface/scaffold/design.py`:

```python
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .vendored import PROTEINMPNN_ROOT, require
```

Append below `design_sequences`:

```python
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
) -> Designer:
    """Build a designer that shells out to the vendored ProteinMPNN (gated).

    A subprocess, not an import: the snapshot is used exactly as vendored.

    `device` defaults to 0, not None: omitting `--device` falls back to
    ProteinMPNN's own CLI default of cuda:1 (`protein_mpnn_run.py:386`), which
    fails on the common single-GPU allocation where only cuda:0 is visible. Pass a
    different index for a multi-GPU node. (No subprocess timeout is set; a wedged
    ProteinMPNN relies on the HPC job walltime to be reaped.)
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
            result = subprocess.run(command, capture_output=True, text=True)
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
```

Replace that file's `__all__` with:

```python
__all__ = [
    "Designer",
    "design_sequences",
    "fixed_positions",
    "parse_mpnn_fasta",
    "proteinmpnn_designer",
    "residue_letters",
    "stamp_fixed_sequence",
]
```

- [ ] **Step 6: Append the ESMFold adapter to `refold.py`**

Append to `src/antigenify_surface/scaffold/refold.py`:

```python
def esmfold_folder(gpu_id: int | None = None, cache_dir: Any = None) -> Folder:
    """Build an ESMFold folder for self-consistency refolding (gated).

    Loads its own ESMFold weights rather than borrowing the FrameDiff sampler's, so
    the three adapters stay independent. Both models then sit on the GPU at once; on
    a tight card, pass `gpu_id` and run the stages on separate devices.

    `cache_dir` sets the process-global torch hub dir; the vendored Sampler also
    sets it (to its own config default), so if both adapters run in one process
    point them at the same path to avoid one silently redirecting the other's cache.
    """

    try:
        import esm
        import torch
    except ImportError as error:
        raise RuntimeError(
            "fair-esm and torch are required for ESMFold refolding; install the "
            "'scaffold' extra in the HPC environment"
        ) from error

    if cache_dir is not None:
        torch.hub.set_dir(str(cache_dir))
    if torch.cuda.is_available():
        device = f"cuda:{gpu_id}" if gpu_id is not None else "cuda:0"
    else:
        device = "cpu"
    model = esm.pretrained.esmfold_v1().eval().to(device)

    def fold(sequence: str) -> dict[str, Any]:
        with torch.no_grad():
            pdb_text = model.infer_pdb(sequence)
        return {"pdb_text": pdb_text, "plddt": mean_plddt(pdb_text)}

    return fold
```

Replace that file's `__all__` with:

```python
__all__ = ["Folder", "esmfold_folder", "mean_plddt", "refold"]
```

- [ ] **Step 7: Run the tests to verify they pass**

Run: `python -m pytest tests/test_scaffold_backbone.py tests/test_scaffold_design.py tests/test_scaffold_refold.py -q`
Expected: PASS (8 + 21 + 12 tests)

- [ ] **Step 8: Confirm the package still imports with no GPU stack**

Run: `python -c "import antigenify_surface.scaffold.backbone, antigenify_surface.scaffold.design, antigenify_surface.scaffold.refold; print('laptop import ok')"`
Expected: `laptop import ok` — no `torch`/`esm`/`omegaconf` import at module level, and `sys.path` untouched.

- [ ] **Step 9: Commit**

```bash
git add src/antigenify_surface/scaffold tests/test_scaffold_backbone.py tests/test_scaffold_design.py tests/test_scaffold_refold.py
git commit -m "feat: add gated FrameDiff, ProteinMPNN, and ESMFold adapters

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Task 12: Public API, the real-tool gate, and docs

**Files:**
- Modify: `src/antigenify_surface/scaffold/__init__.py`
- Modify: `tests/integration/test_scaffold_pipeline.py` (append the gated test)
- Create: `docs/scaffold.md`

- [ ] **Step 1: Write the public API**

Replace `src/antigenify_surface/scaffold/__init__.py` with:

```python
"""M3a polyepitope scaffold generation: M2 epitope pools to designable scaffolds.

The heavy tools (FrameDiff, ProteinMPNN, ESMFold) are injected as callables and
their builders import nothing at module load, so this package imports on a laptop
with no GPU. It does pull in M2's package for the pool schema and hash freezing.
"""

from .backbone import generate_backbones
from .config import ScaffoldConfig, load_config
from .design import design_sequences, fixed_positions, stamp_fixed_sequence
from .export import export_patient_designs
from .geometry import aligned_rmsd, ca_coordinates
from .layout import layout_summary, load_epitope_pool, plan_layout, top_epitopes
from .pipeline import accepted_designs, run_scaffold_generation
from .provenance import freeze_scaffold_inputs
from .refold import refold
from .validate import epitope_preservation, evaluate_design, flanks_preserved

__all__ = [
    "ScaffoldConfig",
    "accepted_designs",
    "aligned_rmsd",
    "ca_coordinates",
    "design_sequences",
    "epitope_preservation",
    "evaluate_design",
    "export_patient_designs",
    "fixed_positions",
    "flanks_preserved",
    "freeze_scaffold_inputs",
    "generate_backbones",
    "layout_summary",
    "load_config",
    "load_epitope_pool",
    "plan_layout",
    "refold",
    "run_scaffold_generation",
    "stamp_fixed_sequence",
    "top_epitopes",
]
```

- [ ] **Step 2: Verify the public API imports**

Run: `python -c "from antigenify_surface.scaffold import ScaffoldConfig, run_scaffold_generation; print(ScaffoldConfig().flank)"`
Expected: `AAY`

- [ ] **Step 3: Write the gated integration test**

Append to `tests/integration/test_scaffold_pipeline.py`:

```python
@pytest.mark.integration
def test_scaffold_generation_with_the_real_vendored_stack(tmp_path):
    """Gated: needs the vendored FrameDiff/ProteinMPNN snapshot, ESMFold, and a GPU.

    Fails loudly (never skips) once RUN_SCAFFOLD=1 says the stack was requested.
    """
    import os
    from pathlib import Path

    if os.environ.get("RUN_SCAFFOLD") != "1":
        pytest.skip("set RUN_SCAFFOLD=1 to run the real FrameDiff/ProteinMPNN/ESMFold path")

    from antigenify_surface.scaffold.backbone import framediff_generator
    from antigenify_surface.scaffold.design import proteinmpnn_designer
    from antigenify_surface.scaffold.provenance import freeze_scaffold_inputs
    from antigenify_surface.scaffold.refold import esmfold_folder
    from antigenify_surface.scaffold.vendored import (
        DEFAULT_WEIGHTS,
        PROTEINMPNN_ROOT,
        SE3_ROOT,
    )

    weights = Path(os.environ.get("ANTIGENIFY_FRAMEDIFF_WEIGHTS", str(DEFAULT_WEIGHTS)))
    missing = [str(p) for p in (SE3_ROOT, PROTEINMPNN_ROOT, weights) if not p.exists()]
    if missing:
        pytest.fail(
            "RUN_SCAFFOLD=1 but the vendored stack is missing: " + ", ".join(missing),
            pytrace=False,
        )

    try:
        generator = framediff_generator(weights_path=weights, num_t=100)
        designer = proteinmpnn_designer()
        folder = esmfold_folder(cache_dir=tmp_path / "torch_hub")
    except RuntimeError as error:
        pytest.fail(f"RUN_SCAFFOLD=1 but the real stack is unusable: {error}", pytrace=False)

    mpnn_weights = PROTEINMPNN_ROOT / "vanilla_model_weights" / "v_48_020.pt"
    provenance = freeze_scaffold_inputs(
        {"framediff_weights": weights, "proteinmpnn_weights": mpnn_weights},
        {"framediff_weights": "vendored-best_weights", "proteinmpnn_weights": "v_48_020"},
        small_config(samples_per_length=1, seq_per_sample=2),
        patient_id="P1",
        pool_sha256="0" * 64,
        tool_versions={"esmfold": "esmfold_v1", "proteinmpnn": "vendored-snapshot"},
    )

    config = small_config(samples_per_length=1, seq_per_sample=2)
    layout, designs, ledger = run_scaffold_generation(
        "P1", pool(), config, generator, designer, folder, provenance, pdb_dir=tmp_path,
    )

    # Software guarantees: the funnel ran, and ProteinMPNN honoured every fixed
    # position, so no epitope was altered.
    assert ledger["backbones_generated"] == 1
    assert ledger["sequences_designed"] == 2
    assert ledger["sequences_refolded"] == 2
    assert ledger["epitope_preservation_failures"] == 0
    for design in designs:
        for segment in layout["segments"]:
            start, end = segment["epitope_start"], segment["epitope_end"]
            assert design["sequence"][start:end] == segment["sequence"]

    # The designable yield is a scientific outcome of the run, reported and not
    # asserted at a fixed level; a 2-sequence smoke run cannot establish one.
    print(
        f"real-stack yield: {ledger['designs_accepted']}/{ledger['sequences_designed']} "
        f"accepted at scRMSD <= {config.scrmsd_threshold}; "
        f"scRMSD values {[round(d['scrmsd'], 2) for d in designs]}"
    )
```

- [ ] **Step 4: Verify the gate skips by default and arms on request**

Run: `python -m pytest tests/integration/test_scaffold_pipeline.py -q -rs`
Expected: PASS with exactly one skip, reading `set RUN_SCAFFOLD=1 to run the real FrameDiff/ProteinMPNN/ESMFold path`.

Run: `RUN_SCAFFOLD=1 python -m pytest tests/integration/test_scaffold_pipeline.py::test_scaffold_generation_with_the_real_vendored_stack -q`
Expected on the laptop: FAIL, not skip — the message reads "the real stack is unusable: ...". Verified on this machine: the vendored snapshot and both weight files *are* present (so the missing-stack branch does not fire), and `omegaconf` 2.3.1, `hydra` 1.3.3, and `torch` 2.13.0 *are* installed — but `esm` is absent, and `vendor/se3_diffusion/experiments/inference_se3_diffusion.py` imports `esm` (line 31) plus `tree`, `biotite`, and `GPUtil` at module level, so importing `Sampler` raises ImportError and `framediff_generator` converts it to the RuntimeError. A skip here is a bug in the gate. Do not arm the gate on the laptop once the `scaffold` extra is installed — it would start a real 8 GB-hostile CPU diffusion run.

- [ ] **Step 5: Write the docs page**

Create `docs/scaffold.md`:

```markdown
# M3a: polyepitope scaffold generation

Implements `docs/superpowers/specs/2026-09-12-scaffold-generation-design.md`.

For one patient, M3a takes the top-N epitopes from their M2 pool and produces
designed single-chain scaffolds that carry those epitope sequences verbatim.

## Stages

| Stage | Module | Runs on |
|---|---|---|
| Pick top-N, plan the residue layout | `scaffold/layout.py` | laptop |
| Generate unconditional backbones of length L | `scaffold/backbone.py` | GPU (FrameDiff) |
| Design the sequence with cassettes fixed | `scaffold/design.py` | GPU (ProteinMPNN) |
| Refold and score scRMSD | `scaffold/refold.py`, `scaffold/geometry.py` | GPU (ESMFold) |
| Epitope preservation + self-consistency | `scaffold/validate.py` | laptop |
| Versioned export with provenance | `scaffold/export.py`, `scaffold/provenance.py` | laptop |
| Wiring and the funnel ledger | `scaffold/pipeline.py` | laptop |

Each epitope sits in a cassette — a fixed flank (default `AAY`), the epitope, the
same flank again — and the cassettes are spaced evenly along the scaffold. Every
other residue is ProteinMPNN's to design. Total length is the payload plus a
per-epitope body budget, clamped to FrameDiff's trained 100-500 residue range.

## Running it

Unit tests need no GPU and no vendored tools:

    python -m pytest tests/test_scaffold_*.py tests/integration/test_scaffold_pipeline.py

The real stack runs on the HPC cluster with the `scaffold` extra installed:

    RUN_SCAFFOLD=1 python -m pytest tests/integration/test_scaffold_pipeline.py -q

Defaults live in `configs/scaffold.json`.

## What a passing design does and does not mean

An accepted design is a **self-consistent, designable scaffold carrying the
epitope sequences**: every fixed epitope residue is present verbatim at its
assigned position, and ESMFold refolds the designed sequence onto its generating
backbone within the scRMSD threshold.

It is not evidence of expression, proteasomal cleavage, MHC presentation, or
immunogenicity. FrameDiff generates the backbone with no knowledge of the
epitopes, so M3a also makes no claim that any epitope segment adopts a particular
structure — scRMSD measures whole-chain refolding agreement only. Fixed 3D
epitope geometry (motif-scaffolding) was considered and declined for M3a; surface
conditioning is M3b.
```

- [ ] **Step 6: Run the whole suite**

Run: `python -m pytest -q`
Expected: PASS — every pre-existing test plus the scaffold suite; the only skips are the pre-existing gates plus the new `RUN_SCAFFOLD` one.

- [ ] **Step 7: Confirm nothing outside the new subpackage changed**

Run: `git diff --name-only main -- src/ | grep -v "^src/antigenify_surface/scaffold/" || echo "no changes outside scaffold/"`
Expected: `no changes outside scaffold/`

Run: `git status --porcelain vendor/`
Expected: no output — the vendored snapshot is untouched.

- [ ] **Step 8: Commit**

```bash
git add src/antigenify_surface/scaffold/__init__.py tests/integration/test_scaffold_pipeline.py docs/scaffold.md
git commit -m "feat: expose the scaffold public API and document M3a

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Deviations from the spec, deliberate and visible

Two places where this plan does something the spec does not literally say. Both are
called out here rather than buried:

1. **The ESMFold model is version-recorded, not hashed.** Spec section 6 asks for the
   ESMFold model to be pinned and hashed alongside the FrameDiff weights and the
   ProteinMPNN model. `fair-esm` downloads `esmfold_v1` into a torch hub cache rather
   than exposing a stable local artefact path, so `freeze_scaffold_inputs` records it
   in `tool_versions` (`{"esmfold": "esmfold_v1"}`) and hashes only the two local
   weight files, which `REQUIRED_INPUTS` makes mandatory. If a run needs the stronger
   guarantee, pass the resolved cache file as a third entry in `paths` — the helper
   hashes whatever it is given.
2. **No load-freeze-run-export runner is built.** Spec section 4.7 scopes the pipeline
   to "already-loaded inputs and injected adapters", so composing
   `load_epitope_pool` -> `freeze_scaffold_inputs` -> `run_scaffold_generation` ->
   `export_patient_designs` is left to the caller. That composition is demonstrated in
   the gated integration test and in Task 10's export test; a CLI or cohort runner is
   out of scope for M3a.

## Done means

- `python -m pytest -q` passes on the laptop with no GPU, no `fair-esm`, and no network.
- Every pure unit named in spec section 7 has tests: layout maps and explicit over-budget failure, the ProteinMPNN fixed-position mapping, epitope preservation catching a single altered residue, scRMSD against known coordinate pairs including identity, and the pipeline ledger counting each funnel stage with injected fakes.
- The `RUN_SCAFFOLD=1` gate fails loudly when the vendored tools are absent; it never skips silently.
- Nothing under `vendor/` or outside `src/antigenify_surface/scaffold/` was modified.
- No code, docstring, comment, or doc sentence claims expression, presentation, or immunogenicity.

## Deferred by the spec (do not build here)

M3b surface-fingerprint conditioning; 3D motif-scaffolding; nanoparticle assembly (M4); proteasomal-cleavage prediction / NetChop linkers; mRNA codon optimization; class II / CD4.
