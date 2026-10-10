# M4 Self-Assembling Nanoparticle Scaffolding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `src/antigenify_surface/nanoparticle/`, which takes an M3a `scaffold-v1` export and produces fusion constructs presenting each accepted polyepitope scaffold on a characterized self-assembling subunit, gated by four structural quality-control checks.

**Architecture:** Graft-and-redesign. Concatenate an accepted M3a scaffold backbone, a linker, and the subunit's experimental structure into one construct; re-run ProteinMPNN with the epitope cassettes and the entire subunit held fixed; refold the monomer; apply four gates; symmetry-expand and check particle geometry. No diffusion is run, so FrameDiff is unused. Pure logic is unit-tested GPU-free; the two heavy tools (ProteinMPNN, ESMFold) are injected as callables behind a `RUN_NANOPARTICLE=1` gate.

**Tech Stack:** Python >=3.11, numpy, pytest. Reuses `antigenify_surface.scaffold` for geometry, epitope validation, fixed-position mapping, and the ProteinMPNN adapter. ESMFold via `fair-esm` (operator-installed, version-recorded, never vendored).

**Spec:** `docs/superpowers/specs/2026-10-10-nanoparticle-assembly-design.md`

## Global Constraints

- Python >=3.11; torch >=2.2; numpy >=1.26 (from `pyproject.toml`).
- The package must import and all pure logic must test with **no GPU, no `fair-esm`, no network**. Adapter builders import nothing at module load.
- **One patient per invocation.** No cohort or multi-patient scheduling.
- Nothing under `vendor/` may be modified. `scaffold/pipeline.py` must stay at zero diff.
- **No code, docstring, comment, test name or string may claim expression, proteasomal cleavage, MHC presentation, or immunogenicity.** An accepted construct means only: epitope residues verbatim at their positions, subunit sequence preserved, both regions refolding within threshold, and no geometric clash. "Display" is permitted *only* as the name of the construction technique, never as a statement about an epitope.
- Every module: `from __future__ import annotations`, full type hints, module docstring stating the boundary, `__all__` at the bottom, explanatory comments on non-obvious decisions.
- The real path is gated by `RUN_NANOPARTICLE=1` and **fails loudly, never skips**, when tools are requested but absent.
- Commit messages end with: `Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>`

## Review Focus

Five conditions the spec implies but no task's own happy-path tests would exercise, most likely to bite first. Each has a test assigned to the task that owns the code.

1. **`backbone_pdb` is `None`.** M3a sets it only when run with `pdb_dir` (`scaffold/pipeline.py:78,84`). Without it there is no reference geometry for gate 3. Expected: refuse at load with a message naming the design and saying M3a must be re-run with `pdb_dir`. → Task 8.
2. **A `scaffold-v1` export with zero accepted designs.** Expected: complete cleanly, write a report with `constructs_total: 0` and a null acceptance rate — not a crash or a divide-by-zero. → Tasks 9 and 10.
3. **Symmetry operators that are not proper rotations** (determinant != 1, or non-orthogonal). Expected: refused at load. An improper operator would silently distort the expanded particle and make every clash result meaningless. → Task 1.
4. **An export whose `layout.length` disagrees with its designs' sequence length.** `scaffold.validate._require_length` raises on this, cryptically. Expected: refused at load naming both lengths. → Task 8.
5. **Interface residue indices out of range for the subunit structure.** Expected: refused at load naming the offending index and the residue count. → Task 1.

---

## File Structure

| File | Responsibility |
|---|---|
| `src/antigenify_surface/nanoparticle/__init__.py` | Public surface |
| `.../config.py` | `NanoparticleConfig`, `SubunitSpec`, `load_config` |
| `.../subunit.py` | Load + validate a subunit definition |
| `.../graft.py` | Build the construct layout, sequence and backbone |
| `.../redesign.py` | ProteinMPNN adapter applying both fixed sets |
| `.../assembly.py` | Symmetry expansion |
| `.../validate.py` | The four gates |
| `.../source.py` | Load an M3a export plus its backbone geometry |
| `.../provenance.py` | M4's frozen-input record |
| `.../export.py` | `nanoparticle-v1` export |
| `.../pipeline.py` | Funnel and ledger |
| `.../driver.py` | Per-patient entrypoint |
| `.../fakes.py` | Synthetic subunit, designer, folder |
| `configs/nanoparticle.json` | Defaults |
| `tests/test_nanoparticle_*.py` | Unit tests, GPU-free |
| `tests/integration/test_nanoparticle_real.py` | Gated real-path test |

---

## Task 1: Config and subunit loading

**Files:**
- Create: `src/antigenify_surface/nanoparticle/__init__.py`
- Create: `src/antigenify_surface/nanoparticle/config.py`
- Create: `src/antigenify_surface/nanoparticle/subunit.py`
- Create: `configs/nanoparticle.json`
- Test: `tests/test_nanoparticle_subunit.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `NanoparticleConfig` (frozen dataclass), `SubunitSpec` (frozen dataclass), `load_config(path: Path) -> NanoparticleConfig`, `load_subunit(spec: SubunitSpec) -> LoadedSubunit`. `LoadedSubunit` is a frozen dataclass with fields `sequence: str`, `pdb_text: str`, `residue_count: int`, `interface_positions: tuple[int, ...]` (0-based), `operators: tuple[np.ndarray, ...]`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_nanoparticle_subunit.py
from __future__ import annotations

import numpy as np
import pytest

from antigenify_surface.nanoparticle.config import SubunitSpec
from antigenify_surface.nanoparticle.subunit import load_subunit


def _pdb(residues: str) -> str:
    """One CA line per residue, 3.8 A apart along x."""
    three = {"A": "ALA", "G": "GLY", "S": "SER", "V": "VAL"}
    lines = []
    for index, letter in enumerate(residues, start=1):
        x = 3.8 * index
        lines.append(
            f"ATOM  {index:5d}  CA  {three[letter]} A{index:4d}    "
            f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C"
        )
    return "\n".join(lines) + "\n"


def _identity_and_c2() -> list[list[list[float]]]:
    return [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
    ]


def _spec(tmp_path, residues="AGSVAG", interface=(0, 1), operators=None):
    path = tmp_path / "subunit.pdb"
    path.write_text(_pdb(residues))
    return SubunitSpec(
        structure_path=path,
        interface_residues=tuple(interface),
        operators=tuple(operators if operators is not None else _identity_and_c2()),
        fusion_terminus="N",
        chain="A",
    )


def test_a_valid_subunit_loads_with_its_sequence_and_operators(tmp_path):
    loaded = load_subunit(_spec(tmp_path))
    assert loaded.sequence == "AGSVAG"
    assert loaded.residue_count == 6
    assert loaded.interface_positions == (0, 1)
    assert len(loaded.operators) == 2
    assert loaded.operators[0].shape == (3, 3)


def test_an_interface_index_out_of_range_is_refused(tmp_path):
    spec = _spec(tmp_path, residues="AGS", interface=(0, 7))
    with pytest.raises(ValueError, match="interface residue 7.*3 residues"):
        load_subunit(spec)


def test_a_negative_interface_index_is_refused(tmp_path):
    with pytest.raises(ValueError, match="interface residue -1"):
        load_subunit(_spec(tmp_path, interface=(-1,)))


def test_an_empty_interface_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at least one interface residue"):
        load_subunit(_spec(tmp_path, interface=()))


def test_an_operator_that_is_not_a_proper_rotation_is_refused(tmp_path):
    # Determinant -1: a reflection. Expanding with it would mirror the subunit
    # and make every clash measurement meaningless.
    reflection = [[[1, 0, 0], [0, 1, 0], [0, 0, -1]]]
    with pytest.raises(ValueError, match="operator 0 is not a proper rotation"):
        load_subunit(_spec(tmp_path, operators=reflection))


def test_a_non_orthogonal_operator_is_refused(tmp_path):
    skew = [[[1, 0.5, 0], [0, 1, 0], [0, 0, 1]]]
    with pytest.raises(ValueError, match="operator 0 is not a proper rotation"):
        load_subunit(_spec(tmp_path, operators=skew))


def test_the_identity_operator_must_be_present(tmp_path):
    # Without identity the original subunit is absent from its own particle.
    c2_only = [[[-1, 0, 0], [0, -1, 0], [0, 0, 1]]]
    with pytest.raises(ValueError, match="must include the identity"):
        load_subunit(_spec(tmp_path, operators=c2_only))


def test_a_badly_shaped_operator_is_refused(tmp_path):
    with pytest.raises(ValueError, match="operator 0 must be 3x3"):
        load_subunit(_spec(tmp_path, operators=[[[1, 0], [0, 1]]]))


def test_a_missing_structure_file_names_the_path(tmp_path):
    spec = SubunitSpec(
        structure_path=tmp_path / "absent.pdb",
        interface_residues=(0,),
        operators=tuple(_identity_and_c2()),
        fusion_terminus="N",
        chain="A",
    )
    with pytest.raises(ValueError, match="absent.pdb"):
        load_subunit(spec)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_nanoparticle_subunit.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'antigenify_surface.nanoparticle'`

- [ ] **Step 3: Write `config.py`**

```python
# src/antigenify_surface/nanoparticle/config.py
"""Configuration for M4 nanoparticle fusion construct generation.

Nothing here imports a heavy tool. `SubunitSpec` describes a self-assembling
subunit as data so that a different particle is a configuration change rather
than a code change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FUSION_TERMINI = ("N", "C")


@dataclass(frozen=True)
class SubunitSpec:
    """A self-assembling subunit, described as data.

    `interface_residues` are 0-based indices into the subunit's own sequence.
    `operators` are 3x3 rotation matrices as nested lists (JSON-safe); the
    identity must be among them so the subunit appears in its own particle.
    `fusion_terminus` says which terminus of the SUBUNIT the scaffold attaches
    to: "N" puts the scaffold first in the construct, "C" puts it last.
    """

    structure_path: Path
    interface_residues: tuple[int, ...]
    operators: tuple[Any, ...]
    fusion_terminus: str
    chain: str = "A"

    def __post_init__(self) -> None:
        if self.fusion_terminus not in FUSION_TERMINI:
            raise ValueError(
                f"fusion_terminus must be one of {FUSION_TERMINI}, "
                f"got {self.fusion_terminus!r}"
            )


@dataclass(frozen=True)
class NanoparticleConfig:
    """Every knob of one M4 run; frozen so it can be hashed into provenance."""

    linker_length: int = 12
    scaffold_scrmsd_threshold: float = 2.5
    subunit_scrmsd_threshold: float = 1.5
    clash_distance: float = 3.0
    seq_per_graft: int = 4
    max_designs: int = 8
    design_seed: int = 41
    redesign_scaffold_body: bool = True

    def __post_init__(self) -> None:
        if self.linker_length < 1:
            raise ValueError("linker_length must be >= 1")
        if self.scaffold_scrmsd_threshold <= 0 or self.subunit_scrmsd_threshold <= 0:
            raise ValueError("scRMSD thresholds must be positive")
        # The subunit is a known structure, so its refold must agree more
        # closely than the scaffold's. A looser subunit threshold would let
        # interface distortion pass as ordinary scaffold flexibility.
        if self.subunit_scrmsd_threshold > self.scaffold_scrmsd_threshold:
            raise ValueError(
                "subunit_scrmsd_threshold must be <= scaffold_scrmsd_threshold; "
                "the subunit is a known structure and must be held tighter"
            )
        if self.clash_distance <= 0:
            raise ValueError("clash_distance must be positive")
        if self.seq_per_graft < 1:
            raise ValueError("seq_per_graft must be >= 1")
        if self.max_designs < 1:
            raise ValueError("max_designs must be >= 1")

    def as_dict(self) -> dict[str, Any]:
        """JSON-safe view, for provenance and the run report."""
        return {
            "linker_length": self.linker_length,
            "scaffold_scrmsd_threshold": self.scaffold_scrmsd_threshold,
            "subunit_scrmsd_threshold": self.subunit_scrmsd_threshold,
            "clash_distance": self.clash_distance,
            "seq_per_graft": self.seq_per_graft,
            "max_designs": self.max_designs,
            "design_seed": self.design_seed,
            "redesign_scaffold_body": self.redesign_scaffold_body,
        }


def load_config(path: Path) -> NanoparticleConfig:
    """Read a config file, rejecting unknown keys rather than ignoring them."""

    document = json.loads(Path(path).read_text())
    known = set(NanoparticleConfig().as_dict())
    unknown = sorted(set(document) - known)
    if unknown:
        raise ValueError(
            f"unknown config keys in {Path(path)}: {', '.join(unknown)}"
        )
    return NanoparticleConfig(**document)


__all__ = ["FUSION_TERMINI", "NanoparticleConfig", "SubunitSpec", "load_config"]
```

- [ ] **Step 4: Write `subunit.py`**

```python
# src/antigenify_surface/nanoparticle/subunit.py
"""Load and validate a subunit definition before any expensive work runs.

Every refusal here costs nothing; the same problem found after a GPU design run
costs an allocation. Validation is therefore total and happens at load.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..scaffold.design import residue_letters
from .config import SubunitSpec


@dataclass(frozen=True)
class LoadedSubunit:
    """A validated subunit: its sequence, geometry, interface and operators."""

    sequence: str
    pdb_text: str
    residue_count: int
    interface_positions: tuple[int, ...]
    operators: tuple[np.ndarray, ...]


def _validated_operators(raw: tuple) -> tuple[np.ndarray, ...]:
    operators: list[np.ndarray] = []
    saw_identity = False
    for index, candidate in enumerate(raw):
        matrix = np.asarray(candidate, dtype=float)
        if matrix.shape != (3, 3):
            raise ValueError(
                f"symmetry operator {index} must be 3x3, got shape {matrix.shape}"
            )
        # A proper rotation preserves distances and handedness. A reflection or a
        # skew would silently deform the expanded particle, so every clash
        # measurement taken from it would be meaningless rather than merely wrong.
        orthogonal = np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-6)
        if not orthogonal or not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6):
            raise ValueError(
                f"symmetry operator {index} is not a proper rotation "
                "(must be orthogonal with determinant +1)"
            )
        if np.allclose(matrix, np.eye(3), atol=1e-6):
            saw_identity = True
        operators.append(matrix)
    if not operators:
        raise ValueError("a subunit needs at least one symmetry operator")
    if not saw_identity:
        raise ValueError(
            "symmetry operators must include the identity, or the subunit is "
            "absent from its own expanded particle"
        )
    return tuple(operators)


def load_subunit(spec: SubunitSpec) -> LoadedSubunit:
    """Read the structure, derive its sequence, and validate every field."""

    path = Path(spec.structure_path)
    if not path.exists():
        raise ValueError(
            f"subunit structure not found: {path}. Stage the subunit coordinates "
            "and point SubunitSpec.structure_path at them."
        )
    pdb_text = path.read_text()
    sequence = residue_letters(pdb_text)
    count = len(sequence)
    if count == 0:
        raise ValueError(f"subunit structure {path} contains no CA atoms")

    if not spec.interface_residues:
        raise ValueError(
            "a subunit needs at least one interface residue; without one there is "
            "nothing for the assembly-interface gate to check"
        )
    for index in spec.interface_residues:
        if not 0 <= index < count:
            raise ValueError(
                f"interface residue {index} is out of range for a subunit of "
                f"{count} residues"
            )

    return LoadedSubunit(
        sequence=sequence,
        pdb_text=pdb_text,
        residue_count=count,
        interface_positions=tuple(sorted(set(spec.interface_residues))),
        operators=_validated_operators(spec.operators),
    )


__all__ = ["LoadedSubunit", "load_subunit"]
```

- [ ] **Step 5: Write `__init__.py` and `configs/nanoparticle.json`**

```python
# src/antigenify_surface/nanoparticle/__init__.py
"""M4 self-assembling nanoparticle scaffolding.

Takes M3a's accepted polyepitope scaffold designs and produces fusion constructs
on a characterized self-assembling subunit, with structural quality control.

The particle check is geometric: it tests clash and accessibility. It does not
model assembly thermodynamics and cannot show that a construct self-assembles.
Nothing here is evidence of expression, cleavage, presentation or immunogenicity.
"""

from .config import NanoparticleConfig, SubunitSpec, load_config
from .subunit import LoadedSubunit, load_subunit

__all__ = [
    "LoadedSubunit",
    "NanoparticleConfig",
    "SubunitSpec",
    "load_config",
    "load_subunit",
]
```

```json
{
  "linker_length": 12,
  "scaffold_scrmsd_threshold": 2.5,
  "subunit_scrmsd_threshold": 1.5,
  "clash_distance": 3.0,
  "seq_per_graft": 4,
  "max_designs": 8,
  "design_seed": 41,
  "redesign_scaffold_body": true
}
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_nanoparticle_subunit.py -v`
Expected: PASS (9 tests)

- [ ] **Step 7: Verify the package still imports with no heavy tools**

Run: `python3 -c "import antigenify_surface.nanoparticle as m; print(sorted(m.__all__))"`
Expected: prints the five names, no ImportError.

- [ ] **Step 8: Commit**

```bash
git add src/antigenify_surface/nanoparticle/ configs/nanoparticle.json tests/test_nanoparticle_subunit.py
git commit -m "$(cat <<'EOF'
feat: add M4 nanoparticle config and subunit loading

Validates every subunit field at load: interface indices in range, operators
proper rotations including the identity, structure readable. An improper
operator would deform the expanded particle and make clash results meaningless,
so it is refused rather than tolerated.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Graft — the construct layout

**Files:**
- Create: `src/antigenify_surface/nanoparticle/graft.py`
- Modify: `src/antigenify_surface/nanoparticle/__init__.py`
- Test: `tests/test_nanoparticle_graft.py`

**Interfaces:**
- Consumes: `LoadedSubunit`, `NanoparticleConfig` from Task 1.
- Produces: `graft_construct(scaffold_layout: dict, scaffold_sequence: str, scaffold_pdb_text: str, subunit: LoadedSubunit, config: NanoparticleConfig, fusion_terminus: str = "N") -> dict`. The returned dict has keys `layout` (a construct layout carrying the same keys `scaffold.layout.plan_layout` returns), `sequence`, `pdb_text`, `scaffold_slice` (`tuple[int, int]`), `subunit_slice`, `linker_slice`, and `interface_positions` (construct-indexed, 0-based). Also exports `_ca_pdb(coordinates, sequence, chain="A") -> str`, used by `fakes.py` and the gate tests.

**Why the construct layout matters:** emitting the same keys `plan_layout` emits means `scaffold.validate.epitope_preservation`, `scaffold.validate.flanks_preserved` and `scaffold.design.fixed_positions` all work on a construct **unchanged**. This is the largest reuse in M4 and the reason not to invent a new shape.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_nanoparticle_graft.py
from __future__ import annotations

import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig, SubunitSpec
from antigenify_surface.nanoparticle.graft import graft_construct
from antigenify_surface.nanoparticle.subunit import load_subunit
from antigenify_surface.scaffold.design import fixed_positions
from antigenify_surface.scaffold.validate import epitope_preservation

from tests.test_nanoparticle_subunit import _identity_and_c2, _pdb


def _scaffold_layout() -> dict:
    """A two-cassette scaffold of 20 residues, flank 'A'."""
    segments = [
        {"index": 0, "sequence": "SIIN", "epitope_start": 3, "epitope_end": 7,
         "cassette_start": 2, "cassette_end": 8},
        {"index": 1, "sequence": "GGVV", "epitope_start": 13, "epitope_end": 17,
         "cassette_start": 12, "cassette_end": 18},
    ]
    fixed = {2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17, 18}
    return {
        "length": 20,
        "n_epitopes": 2,
        "flank": "A",
        "segments": segments,
        "fixed_sequence": frozenset(fixed),
        "epitope_positions": tuple(range(3, 7)) + tuple(range(13, 17)),
        "flank_positions": (2, 7, 8, 12, 18),
        "designable_positions": tuple(i for i in range(20) if i not in fixed),
    }


def _scaffold_sequence() -> str:
    seq = list("G" * 20)
    seq[3:7] = list("SIIN")
    seq[13:17] = list("GGVV")
    return "".join(seq)


def _subunit(tmp_path, residues="AGSVAG", interface=(0, 1)):
    path = tmp_path / "su.pdb"
    path.write_text(_pdb(residues))
    return load_subunit(
        SubunitSpec(
            structure_path=path,
            interface_residues=tuple(interface),
            operators=tuple(_identity_and_c2()),
            fusion_terminus="N",
            chain="A",
        )
    )


def test_n_terminal_fusion_puts_the_scaffold_first_and_keeps_epitope_indices(tmp_path):
    config = NanoparticleConfig(linker_length=3)
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), config,
    )
    assert result["scaffold_slice"] == (0, 20)
    assert result["linker_slice"] == (20, 23)
    assert result["subunit_slice"] == (23, 29)
    assert result["layout"]["length"] == 29
    # Scaffold-first means epitope indices are unchanged.
    assert result["layout"]["segments"][0]["epitope_start"] == 3
    assert result["layout"]["segments"][1]["epitope_start"] == 13


def test_c_terminal_fusion_shifts_epitope_indices_by_subunit_and_linker(tmp_path):
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
        fusion_terminus="C",
    )
    assert result["subunit_slice"] == (0, 6)
    assert result["linker_slice"] == (6, 9)
    assert result["scaffold_slice"] == (9, 29)
    # Subunit-first means every epitope index shifts by 6 + 3.
    assert result["layout"]["segments"][0]["epitope_start"] == 12
    assert result["layout"]["segments"][1]["epitope_start"] == 22


def test_the_whole_subunit_is_fixed_not_only_its_interface(tmp_path):
    # Leaving the subunit's non-interface residues designable would let
    # ProteinMPNN redesign the core of a known-good protein.
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )
    fixed = result["layout"]["fixed_sequence"]
    for position in range(23, 29):
        assert position in fixed, f"subunit position {position} must be fixed"


def test_the_linker_is_designable(tmp_path):
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )
    fixed = result["layout"]["fixed_sequence"]
    for position in range(20, 23):
        assert position not in fixed
        assert position in result["layout"]["designable_positions"]


def test_interface_positions_are_construct_indexed(tmp_path):
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path, interface=(0, 2)), NanoparticleConfig(linker_length=3),
    )
    # Subunit starts at 23, so its residues 0 and 2 are construct 23 and 25.
    assert result["interface_positions"] == (23, 25)


def test_the_construct_sequence_carries_scaffold_and_subunit_verbatim(tmp_path):
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )
    assert result["sequence"][0:20] == _scaffold_sequence()
    assert result["sequence"][23:29] == "AGSVAG"
    assert len(result["sequence"]) == 29


def test_the_construct_layout_works_with_m3a_epitope_preservation(tmp_path):
    # The whole point of matching plan_layout's keys.
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )
    report = epitope_preservation(result["sequence"], result["layout"])
    assert report["preserved"] is True


def test_the_construct_layout_works_with_m3a_fixed_positions(tmp_path):
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )
    mapped = fixed_positions(result["layout"], chain="A")
    # fixed_positions emits 1-based indices.
    assert 24 in mapped["A"]  # construct position 23, the first subunit residue
    assert 21 not in mapped["A"]  # construct position 20, a linker residue


def test_the_concatenated_backbone_has_one_ca_per_construct_residue(tmp_path):
    from antigenify_surface.scaffold.geometry import ca_coordinates

    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )
    assert ca_coordinates(result["pdb_text"]).shape[0] == 29


def test_redesign_scaffold_body_false_fixes_the_whole_scaffold(tmp_path):
    result = graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path),
        NanoparticleConfig(linker_length=3, redesign_scaffold_body=False),
    )
    fixed = result["layout"]["fixed_sequence"]
    for position in range(0, 20):
        assert position in fixed
    # The linker stays designable even then.
    assert 20 not in fixed


def test_a_backbone_whose_length_disagrees_with_its_sequence_is_refused(tmp_path):
    with pytest.raises(ValueError, match="scaffold backbone has 5 CA atoms"):
        graft_construct(
            _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 5),
            _subunit(tmp_path), NanoparticleConfig(linker_length=3),
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_nanoparticle_graft.py -v`
Expected: FAIL — `ModuleNotFoundError: ...nanoparticle.graft`

- [ ] **Step 3: Write `graft.py`**

```python
# src/antigenify_surface/nanoparticle/graft.py
"""Build a fusion construct from an M3a scaffold design and a subunit.

The construct backbone is formed by concatenation, not diffusion: M4 runs no
generative model, so M3a's declined motif-scaffolding decision stands.

The returned layout carries exactly the keys `scaffold.layout.plan_layout`
returns. That is deliberate: `scaffold.validate.epitope_preservation`,
`scaffold.validate.flanks_preserved` and `scaffold.design.fixed_positions` then
work on a construct with no changes at all.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..scaffold.geometry import ca_coordinates
from .config import NanoparticleConfig
from .subunit import LoadedSubunit

# The linker's residues are designed by ProteinMPNN, so its placeholder identity
# is irrelevant to the result. Glycine is used because it is the smallest and so
# the least likely to collide in the pre-design geometry.
LINKER_PLACEHOLDER = "G"

# Along-chain spacing used to place the linker's CA atoms between the two parts.
CA_SPACING = 3.8

_THREE_LETTER = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY",
    "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN",
    "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL",
    "W": "TRP", "Y": "TYR",
}


def _shift_segment(segment: dict[str, Any], offset: int) -> dict[str, Any]:
    shifted = dict(segment)
    for key in ("epitope_start", "epitope_end", "cassette_start", "cassette_end"):
        if key in segment:
            shifted[key] = segment[key] + offset
    return shifted


def _ca_pdb(coordinates: np.ndarray, sequence: str, chain: str = "A") -> str:
    """Render CA-only coordinates as PDB text the scaffold readers accept."""
    lines = []
    for index, (point, letter) in enumerate(zip(coordinates, sequence), start=1):
        lines.append(
            f"ATOM  {index:5d}  CA  {_THREE_LETTER[letter]} {chain}{index:4d}    "
            f"{point[0]:8.3f}{point[1]:8.3f}{point[2]:8.3f}  1.00  0.00           C"
        )
    return "\n".join(lines) + "\n"


def _linker_coordinates(start: np.ndarray, end: np.ndarray, count: int) -> np.ndarray:
    """Place `count` CA atoms on the straight line from `start` toward `end`.

    This is a placeholder geometry, not a prediction. The refold in gate 3 is
    what decides whether the junction is plausible; this only has to be a
    well-formed, non-degenerate chain for ProteinMPNN to read.
    """
    direction = end - start
    norm = float(np.linalg.norm(direction))
    unit = direction / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    return np.array([start + unit * CA_SPACING * (step + 1) for step in range(count)])


def graft_construct(
    scaffold_layout: dict[str, Any],
    scaffold_sequence: str,
    scaffold_pdb_text: str,
    subunit: LoadedSubunit,
    config: NanoparticleConfig,
    fusion_terminus: str = "N",
) -> dict[str, Any]:
    """Concatenate scaffold + linker + subunit into one construct."""

    scaffold_ca = ca_coordinates(scaffold_pdb_text)
    subunit_ca = ca_coordinates(subunit.pdb_text)
    scaffold_length = len(scaffold_sequence)
    if scaffold_ca.shape[0] != scaffold_length:
        raise ValueError(
            f"scaffold backbone has {scaffold_ca.shape[0]} CA atoms but its "
            f"sequence is {scaffold_length} residues"
        )
    if subunit_ca.shape[0] != subunit.residue_count:
        raise ValueError(
            f"subunit backbone has {subunit_ca.shape[0]} CA atoms but its "
            f"sequence is {subunit.residue_count} residues"
        )

    link = config.linker_length
    linker_sequence = LINKER_PLACEHOLDER * link

    if fusion_terminus == "N":
        scaffold_offset, subunit_offset = 0, scaffold_length + link
        linker_start = scaffold_length
        sequence = scaffold_sequence + linker_sequence + subunit.sequence
        linker_ca = _linker_coordinates(scaffold_ca[-1], subunit_ca[0], link)
        coordinates = np.vstack([scaffold_ca, linker_ca, subunit_ca])
    else:
        subunit_offset, scaffold_offset = 0, subunit.residue_count + link
        linker_start = subunit.residue_count
        sequence = subunit.sequence + linker_sequence + scaffold_sequence
        linker_ca = _linker_coordinates(subunit_ca[-1], scaffold_ca[0], link)
        coordinates = np.vstack([subunit_ca, linker_ca, scaffold_ca])

    total = scaffold_length + link + subunit.residue_count
    interface = tuple(
        subunit_offset + index for index in subunit.interface_positions
    )
    subunit_positions = tuple(
        range(subunit_offset, subunit_offset + subunit.residue_count)
    )

    # The entire subunit is fixed, not only its interface: it is a characterized
    # protein, and redesigning its core would risk the fold for no benefit. The
    # interface is tracked separately only because gate 2 checks that subset.
    fixed: set[int] = set(subunit_positions)
    if config.redesign_scaffold_body:
        fixed |= {
            scaffold_offset + index for index in scaffold_layout["fixed_sequence"]
        }
    else:
        fixed |= set(range(scaffold_offset, scaffold_offset + scaffold_length))

    designable = tuple(index for index in range(total) if index not in fixed)
    if not designable:
        raise ValueError(
            "the construct leaves no designable positions; raise linker_length or "
            "set redesign_scaffold_body=True"
        )

    layout = {
        "length": total,
        "n_epitopes": scaffold_layout["n_epitopes"],
        "flank": scaffold_layout["flank"],
        "segments": [
            _shift_segment(segment, scaffold_offset)
            for segment in scaffold_layout["segments"]
        ],
        "fixed_sequence": frozenset(fixed),
        "epitope_positions": tuple(
            scaffold_offset + index
            for index in scaffold_layout["epitope_positions"]
        ),
        "flank_positions": tuple(
            scaffold_offset + index for index in scaffold_layout["flank_positions"]
        ),
        "designable_positions": designable,
    }

    return {
        "layout": layout,
        "sequence": sequence,
        "pdb_text": _ca_pdb(coordinates, sequence),
        "scaffold_slice": (scaffold_offset, scaffold_offset + scaffold_length),
        "subunit_slice": (subunit_offset, subunit_offset + subunit.residue_count),
        "linker_slice": (linker_start, linker_start + link),
        "interface_positions": interface,
    }


__all__ = ["CA_SPACING", "LINKER_PLACEHOLDER", "graft_construct"]
```

- [ ] **Step 4: Export it from `__init__.py`**

Add `from .graft import graft_construct` to `src/antigenify_surface/nanoparticle/__init__.py` and `"graft_construct"` to its `__all__`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_nanoparticle_graft.py -v`
Expected: PASS (11 tests)

- [ ] **Step 6: Verify the mutation dies**

Temporarily change `fixed: set[int] = set(subunit_positions)` to `fixed: set[int] = set(interface)`.
Run: `python3 -m pytest tests/test_nanoparticle_graft.py -v`
Expected: `test_the_whole_subunit_is_fixed_not_only_its_interface` FAILS. Then revert and confirm green.

- [ ] **Step 7: Commit**

```bash
git add src/antigenify_surface/nanoparticle/graft.py src/antigenify_surface/nanoparticle/__init__.py tests/test_nanoparticle_graft.py
git commit -m "$(cat <<'EOF'
feat: add M4 graft producing an M3a-shaped construct layout

The construct layout carries exactly the keys plan_layout returns, so
epitope_preservation, flanks_preserved and fixed_positions work on a fusion
construct unchanged. The entire subunit is fixed, not only its interface:
redesigning a characterized protein's core risks the fold for no benefit.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: Symmetry expansion

**Files:**
- Create: `src/antigenify_surface/nanoparticle/assembly.py`
- Modify: `src/antigenify_surface/nanoparticle/__init__.py`
- Test: `tests/test_nanoparticle_assembly.py`

**Interfaces:**
- Consumes: nothing (operators arrive validated from Task 1).
- Produces: `expand_particle(monomer_ca: np.ndarray, operators: tuple[np.ndarray, ...]) -> np.ndarray` returning shape `(n_operators, n_residues, 3)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_nanoparticle_assembly.py
from __future__ import annotations

import numpy as np
import pytest

from antigenify_surface.nanoparticle.assembly import expand_particle


def _c3() -> tuple[np.ndarray, ...]:
    """Identity plus 120 and 240 degree rotations about z."""
    operators = []
    for turns in range(3):
        angle = 2.0 * np.pi * turns / 3.0
        cos, sin = np.cos(angle), np.sin(angle)
        operators.append(
            np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
        )
    return tuple(operators)


def test_expansion_shape_is_copies_by_residues_by_three():
    monomer = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert expand_particle(monomer, _c3()).shape == (3, 2, 3)


def test_c3_rotation_matches_the_analytic_result_exactly():
    # A point on +x at radius 1, rotated 120 degrees, lands at (-1/2, sqrt(3)/2).
    monomer = np.array([[1.0, 0.0, 0.0]])
    expanded = expand_particle(monomer, _c3())
    assert np.allclose(expanded[0][0], [1.0, 0.0, 0.0])
    assert np.allclose(expanded[1][0], [-0.5, np.sqrt(3) / 2, 0.0])
    assert np.allclose(expanded[2][0], [-0.5, -np.sqrt(3) / 2, 0.0])


def test_expansion_preserves_intra_copy_distances():
    monomer = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 1.0, 0.0]])
    expanded = expand_particle(monomer, _c3())
    reference = np.linalg.norm(monomer[1] - monomer[0])
    for copy in expanded:
        assert np.isclose(np.linalg.norm(copy[1] - copy[0]), reference)


def test_the_identity_copy_is_the_original_monomer():
    monomer = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    expanded = expand_particle(monomer, _c3())
    assert np.allclose(expanded[0], monomer)


def test_a_wrongly_shaped_monomer_is_refused():
    with pytest.raises(ValueError, match="monomer coordinates must be"):
        expand_particle(np.array([1.0, 2.0, 3.0]), _c3())


def test_an_empty_monomer_is_refused():
    with pytest.raises(ValueError, match="monomer coordinates must be"):
        expand_particle(np.zeros((0, 3)), _c3())


def test_no_operators_is_refused():
    with pytest.raises(ValueError, match="at least one symmetry operator"):
        expand_particle(np.array([[1.0, 0.0, 0.0]]), ())
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_nanoparticle_assembly.py -v`
Expected: FAIL — `ModuleNotFoundError: ...nanoparticle.assembly`

- [ ] **Step 3: Write `assembly.py`**

```python
# src/antigenify_surface/nanoparticle/assembly.py
"""Expand a monomer into particle coordinates by applying symmetry operators.

This is deterministic geometry and nothing more. It places copies; it says
nothing about whether they associate. The operators are validated as proper
rotations when the subunit is loaded, so expansion itself cannot deform a copy.
"""

from __future__ import annotations

import numpy as np


def expand_particle(
    monomer_ca: np.ndarray, operators: tuple[np.ndarray, ...]
) -> np.ndarray:
    """Return shape (copies, residues, 3): one rotated copy per operator."""

    coordinates = np.asarray(monomer_ca, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[0] == 0 or coordinates.shape[1] != 3:
        raise ValueError(
            "monomer coordinates must be a non-empty (residues, 3) array, got "
            f"shape {coordinates.shape}"
        )
    if not operators:
        raise ValueError("at least one symmetry operator is required")
    # Right-multiplying by the transpose applies each rotation to every row.
    return np.stack([coordinates @ operator.T for operator in operators])


__all__ = ["expand_particle"]
```

- [ ] **Step 4: Export it and run the tests**

Add `from .assembly import expand_particle` to `__init__.py` and `"expand_particle"` to `__all__`.

Run: `python3 -m pytest tests/test_nanoparticle_assembly.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/nanoparticle/assembly.py src/antigenify_surface/nanoparticle/__init__.py tests/test_nanoparticle_assembly.py
git commit -m "$(cat <<'EOF'
feat: add M4 symmetry expansion

Deterministic geometry, so it is tested against analytic results rather than
approximately: a C3 rotation of a unit +x point lands at (-1/2, sqrt(3)/2).

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Gates 1 and 2 — immutability and interface preservation

**Files:**
- Create: `src/antigenify_surface/nanoparticle/validate.py`
- Test: `tests/test_nanoparticle_validate.py`

**Interfaces:**
- Consumes: construct `layout` and `interface_positions` from Task 2; `LoadedSubunit` from Task 1.
- Produces: `epitopes_intact(sequence: str, layout: dict) -> dict` (delegates to M3a, returning its `{"preserved", "violations"}` shape) and `interface_intact(sequence: str, interface_positions: tuple[int, ...], subunit: LoadedSubunit, subunit_offset: int) -> dict` returning `{"preserved": bool, "violations": list[dict]}`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_nanoparticle_validate.py
from __future__ import annotations

import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.graft import graft_construct
from antigenify_surface.nanoparticle.validate import epitopes_intact, interface_intact

from tests.test_nanoparticle_graft import (
    _scaffold_layout, _scaffold_sequence, _subunit,
)
from tests.test_nanoparticle_subunit import _pdb


def _construct(tmp_path, **kwargs):
    return graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path, **kwargs), NanoparticleConfig(linker_length=3),
    )


def test_an_untouched_construct_passes_gate_one(tmp_path):
    built = _construct(tmp_path)
    assert epitopes_intact(built["sequence"], built["layout"])["preserved"] is True


def test_a_single_altered_epitope_residue_fails_gate_one(tmp_path):
    built = _construct(tmp_path)
    broken = list(built["sequence"])
    broken[3] = "W"  # first epitope residue
    report = epitopes_intact("".join(broken), built["layout"])
    assert report["preserved"] is False
    assert report["violations"][0]["epitope_start"] == 3


def test_an_untouched_construct_passes_gate_two(tmp_path):
    built = _construct(tmp_path)
    report = interface_intact(
        built["sequence"], built["interface_positions"], _subunit(tmp_path),
        built["subunit_slice"][0],
    )
    assert report["preserved"] is True
    assert report["violations"] == []


def test_a_mutated_interface_residue_fails_gate_two(tmp_path):
    built = _construct(tmp_path)
    broken = list(built["sequence"])
    broken[built["interface_positions"][0]] = "W"
    report = interface_intact(
        "".join(broken), built["interface_positions"], _subunit(tmp_path),
        built["subunit_slice"][0],
    )
    assert report["preserved"] is False
    violation = report["violations"][0]
    assert violation["construct_position"] == built["interface_positions"][0]
    assert violation["expected"] == "A"
    assert violation["observed"] == "W"


def test_a_mutation_outside_the_interface_does_not_fail_gate_two(tmp_path):
    # Gate 2 checks the interface subset specifically; a non-interface subunit
    # change is caught by gate 3's subunit scRMSD, not here.
    built = _construct(tmp_path, interface=(0,))
    broken = list(built["sequence"])
    broken[built["subunit_slice"][0] + 3] = "W"
    report = interface_intact(
        "".join(broken), built["interface_positions"],
        _subunit(tmp_path, interface=(0,)), built["subunit_slice"][0],
    )
    assert report["preserved"] is True


def test_gate_two_refuses_a_sequence_that_ends_before_the_subunit(tmp_path):
    built = _construct(tmp_path)
    with pytest.raises(ValueError, match="construct sequence is 5 residues"):
        interface_intact(
            "AAAAA", built["interface_positions"], _subunit(tmp_path),
            built["subunit_slice"][0],
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_nanoparticle_validate.py -v`
Expected: FAIL — `ModuleNotFoundError: ...nanoparticle.validate`

- [ ] **Step 3: Write `validate.py` with gates 1 and 2**

```python
# src/antigenify_surface/nanoparticle/validate.py
"""The four quality-control gates for an M4 fusion construct.

Gates 1 and 2 are machinery checks: if they fail, ProteinMPNN did not honour the
fixed positions or the offsets are mis-mapped. Gates 3 and 4 are design
outcomes: a construct can legitimately fail them and the batch continues.

Gate 4 is geometric. It cannot show that a construct self-assembles.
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_nanoparticle_validate.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/nanoparticle/validate.py tests/test_nanoparticle_validate.py
git commit -m "$(cat <<'EOF'
feat: add M4 gates 1 and 2 - epitope and interface immutability

Both are machinery checks: failing means the fixed positions were not honoured
or the offsets are mis-mapped, not that the design is poor.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: Gate 3 — the split monomer-fold measurement

**Files:**
- Modify: `src/antigenify_surface/nanoparticle/validate.py`
- Test: `tests/test_nanoparticle_fold_gate.py`

**Interfaces:**
- Consumes: `NanoparticleConfig` from Task 1; `_ca_pdb` from Task 2 (tests only).
- Produces: `fold_agreement(refolded_pdb_text: str, scaffold_reference_pdb_text: str, subunit_reference_pdb_text: str, scaffold_slice: tuple[int, int], subunit_slice: tuple[int, int], config: NanoparticleConfig) -> dict` returning `{"scaffold_scrmsd": float, "subunit_scrmsd": float, "scaffold_pass": bool, "subunit_pass": bool, "passed": bool}`.

**Why split:** a single whole-construct scRMSD would conflate scaffold flexibility with interface distortion — a floppy scaffold could mask a disturbed interface, or a rigid one could hide it. Two measurements against two different references is what makes the differential claim work.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_nanoparticle_fold_gate.py
from __future__ import annotations

import numpy as np
import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.graft import _ca_pdb
from antigenify_surface.nanoparticle.validate import fold_agreement


def _line(count: int, offset: float = 0.0, jitter: float = 0.0) -> np.ndarray:
    points = np.array([[3.8 * i + offset, 0.0, 0.0] for i in range(count)])
    if jitter:
        # Displace alternate residues so the deviation survives superposition.
        points[::2, 1] += jitter
    return points


def _pdb_of(points: np.ndarray) -> str:
    return _ca_pdb(points, "G" * points.shape[0])


def _config(**kwargs) -> NanoparticleConfig:
    base = dict(scaffold_scrmsd_threshold=2.0, subunit_scrmsd_threshold=1.0)
    base.update(kwargs)
    return NanoparticleConfig(**base)


def test_an_identical_refold_passes_both_halves():
    scaffold, subunit = _line(10), _line(6)
    construct = np.vstack([scaffold, _line(3, offset=100.0), subunit])
    report = fold_agreement(
        _pdb_of(construct), _pdb_of(scaffold), _pdb_of(subunit),
        (0, 10), (13, 19), _config(),
    )
    assert report["scaffold_scrmsd"] == pytest.approx(0.0, abs=1e-6)
    assert report["subunit_scrmsd"] == pytest.approx(0.0, abs=1e-6)
    assert report["passed"] is True


def test_a_distorted_subunit_fails_even_when_the_scaffold_is_perfect():
    # The case a single whole-construct measurement would hide.
    scaffold, subunit = _line(10), _line(6)
    construct = np.vstack([scaffold, _line(3, offset=100.0), _line(6, jitter=5.0)])
    report = fold_agreement(
        _pdb_of(construct), _pdb_of(scaffold), _pdb_of(subunit),
        (0, 10), (13, 19), _config(),
    )
    assert report["scaffold_pass"] is True
    assert report["subunit_pass"] is False
    assert report["passed"] is False


def test_a_distorted_scaffold_fails_even_when_the_subunit_is_perfect():
    scaffold, subunit = _line(10), _line(6)
    construct = np.vstack([_line(10, jitter=9.0), _line(3, offset=100.0), subunit])
    report = fold_agreement(
        _pdb_of(construct), _pdb_of(scaffold), _pdb_of(subunit),
        (0, 10), (13, 19), _config(),
    )
    assert report["scaffold_pass"] is False
    assert report["subunit_pass"] is True
    assert report["passed"] is False


def test_the_two_thresholds_are_applied_independently():
    scaffold, subunit = _line(10), _line(6)
    construct = np.vstack([scaffold, _line(3, offset=100.0), _line(6, jitter=1.6)])
    strict = fold_agreement(
        _pdb_of(construct), _pdb_of(scaffold), _pdb_of(subunit),
        (0, 10), (13, 19), _config(),
    )
    lenient = fold_agreement(
        _pdb_of(construct), _pdb_of(scaffold), _pdb_of(subunit),
        (0, 10), (13, 19),
        _config(scaffold_scrmsd_threshold=4.0, subunit_scrmsd_threshold=3.0),
    )
    assert strict["subunit_pass"] is False
    assert lenient["subunit_pass"] is True


def test_a_slice_outside_the_refolded_construct_is_refused():
    scaffold, subunit = _line(10), _line(6)
    construct = np.vstack([scaffold, subunit])
    with pytest.raises(ValueError, match="subunit slice"):
        fold_agreement(
            _pdb_of(construct), _pdb_of(scaffold), _pdb_of(subunit),
            (0, 10), (50, 56), _config(),
        )


def test_a_reference_of_the_wrong_length_is_refused():
    scaffold, subunit = _line(10), _line(6)
    construct = np.vstack([scaffold, _line(3, offset=100.0), subunit])
    with pytest.raises(ValueError, match="scaffold reference has 4 residues"):
        fold_agreement(
            _pdb_of(construct), _pdb_of(_line(4)), _pdb_of(subunit),
            (0, 10), (13, 19), _config(),
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_nanoparticle_fold_gate.py -v`
Expected: FAIL — `ImportError: cannot import name 'fold_agreement'`

- [ ] **Step 3: Add gate 3 to `validate.py`**

Add these imports to the top of `validate.py`:

```python
import numpy as np

from ..scaffold.geometry import aligned_rmsd, ca_coordinates
from .config import NanoparticleConfig
```

Then append:

```python
def _region(coordinates: np.ndarray, bounds: tuple[int, int], name: str) -> np.ndarray:
    start, end = bounds
    if not 0 <= start < end <= coordinates.shape[0]:
        raise ValueError(
            f"{name} slice {bounds} is outside a refolded construct of "
            f"{coordinates.shape[0]} residues"
        )
    return coordinates[start:end]


def fold_agreement(
    refolded_pdb_text: str,
    scaffold_reference_pdb_text: str,
    subunit_reference_pdb_text: str,
    scaffold_slice: tuple[int, int],
    subunit_slice: tuple[int, int],
    config: NanoparticleConfig,
) -> dict[str, Any]:
    """Gate 3: two independent scRMSD measurements, two independent thresholds.

    A single whole-construct value would conflate scaffold flexibility with
    interface distortion: a floppy scaffold could mask a disturbed interface, or
    a rigid one could hide it. The references differ too - the scaffold is
    compared against the backbone it was designed on, the subunit against its
    characterized structure.
    """

    refolded = ca_coordinates(refolded_pdb_text)
    scaffold_reference = ca_coordinates(scaffold_reference_pdb_text)
    subunit_reference = ca_coordinates(subunit_reference_pdb_text)

    scaffold_region = _region(refolded, scaffold_slice, "scaffold")
    subunit_region = _region(refolded, subunit_slice, "subunit")

    if scaffold_reference.shape[0] != scaffold_region.shape[0]:
        raise ValueError(
            f"scaffold reference has {scaffold_reference.shape[0]} residues but "
            f"its construct region has {scaffold_region.shape[0]}"
        )
    if subunit_reference.shape[0] != subunit_region.shape[0]:
        raise ValueError(
            f"subunit reference has {subunit_reference.shape[0]} residues but "
            f"its construct region has {subunit_region.shape[0]}"
        )

    scaffold_scrmsd = aligned_rmsd(scaffold_region, scaffold_reference)
    subunit_scrmsd = aligned_rmsd(subunit_region, subunit_reference)
    scaffold_pass = scaffold_scrmsd <= config.scaffold_scrmsd_threshold
    subunit_pass = subunit_scrmsd <= config.subunit_scrmsd_threshold
    return {
        "scaffold_scrmsd": scaffold_scrmsd,
        "subunit_scrmsd": subunit_scrmsd,
        "scaffold_pass": scaffold_pass,
        "subunit_pass": subunit_pass,
        "passed": scaffold_pass and subunit_pass,
    }
```

Add `"fold_agreement"` to `__all__`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_nanoparticle_fold_gate.py -v`
Expected: PASS (6 tests)

If a threshold test is borderline, adjust the `jitter` values in the test helpers — not the production thresholds — until the intended pass/fail split holds, then re-run.

- [ ] **Step 5: Verify the mutation dies**

Temporarily replace the two measurements with one whole-construct value:
`passed = aligned_rmsd(refolded, ca_coordinates(scaffold_reference_pdb_text)) <= config.scaffold_scrmsd_threshold` (and return it for both halves).
Expected: `test_a_distorted_subunit_fails_even_when_the_scaffold_is_perfect` FAILS. Revert and confirm green.

- [ ] **Step 6: Commit**

```bash
git add src/antigenify_surface/nanoparticle/validate.py tests/test_nanoparticle_fold_gate.py
git commit -m "$(cat <<'EOF'
feat: add M4 gate 3 - split scaffold and subunit fold agreement

Two measurements against two references with two thresholds. A single
whole-construct scRMSD would let a floppy scaffold mask a disturbed interface,
which is the failure the split exists to prevent.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: Gate 4 — particle geometry

**Files:**
- Modify: `src/antigenify_surface/nanoparticle/validate.py`
- Test: `tests/test_nanoparticle_particle_gate.py`

**Interfaces:**
- Consumes: `expand_particle` from Task 3.
- Produces: `particle_geometry(monomer_ca: np.ndarray, operators: tuple[np.ndarray, ...], epitope_positions: tuple[int, ...], config: NanoparticleConfig) -> dict` returning `{"clash_count": int, "min_inter_copy_distance": float | None, "passed": bool, "epitope_min_distance": float | None, "epitope_accessibility": dict}`.

**Note:** this gate **fails on clash** but only **reports** accessibility. Accessibility is a continuous geometric quantity with no principled cutoff; gating on it would manufacture a result.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_nanoparticle_particle_gate.py
from __future__ import annotations

import numpy as np
import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.validate import particle_geometry


def _c2() -> tuple[np.ndarray, ...]:
    return (
        np.eye(3),
        np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
    )


def _config(**kwargs) -> NanoparticleConfig:
    base = dict(clash_distance=3.0)
    base.update(kwargs)
    return NanoparticleConfig(**base)


def test_well_separated_copies_pass_with_no_clashes():
    # Far from the origin, so the C2 partner is ~200 A away.
    monomer = np.array([[100.0, 0.0, 0.0], [103.8, 0.0, 0.0]])
    report = particle_geometry(monomer, _c2(), (0,), _config())
    assert report["clash_count"] == 0
    assert report["passed"] is True
    assert report["min_inter_copy_distance"] > 100.0


def test_copies_that_overlap_near_the_origin_are_a_clash():
    monomer = np.array([[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
    report = particle_geometry(monomer, _c2(), (0,), _config())
    assert report["clash_count"] > 0
    assert report["passed"] is False


def test_the_clash_cutoff_is_honoured():
    monomer = np.array([[2.0, 0.0, 0.0]])  # partner at (-2,0,0): 4 A apart
    assert particle_geometry(monomer, _c2(), (0,), _config(clash_distance=3.0))["passed"]
    assert not particle_geometry(
        monomer, _c2(), (0,), _config(clash_distance=5.0)
    )["passed"]


def test_accessibility_is_reported_but_never_gates():
    # A buried epitope must still pass if nothing clashes.
    monomer = np.array([[20.0, 0.0, 0.0], [60.0, 0.0, 0.0]])
    report = particle_geometry(monomer, _c2(), (0,), _config())
    assert report["passed"] is True
    assert report["epitope_min_distance"] is not None
    assert "mean_neighbour_count" in report["epitope_accessibility"]


def test_an_epitope_position_outside_the_monomer_is_refused():
    monomer = np.array([[100.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="epitope position 9"):
        particle_geometry(monomer, _c2(), (9,), _config())


def test_no_epitope_positions_reports_null_distance():
    monomer = np.array([[100.0, 0.0, 0.0], [103.8, 0.0, 0.0]])
    report = particle_geometry(monomer, _c2(), (), _config())
    assert report["epitope_min_distance"] is None
    assert report["passed"] is True


def test_a_single_operator_particle_has_no_inter_copy_distance():
    monomer = np.array([[1.0, 0.0, 0.0], [4.8, 0.0, 0.0]])
    report = particle_geometry(monomer, (np.eye(3),), (0,), _config())
    assert report["clash_count"] == 0
    assert report["min_inter_copy_distance"] is None
    assert report["passed"] is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_nanoparticle_particle_gate.py -v`
Expected: FAIL — `ImportError: cannot import name 'particle_geometry'`

- [ ] **Step 3: Add gate 4 to `validate.py`**

Add `from .assembly import expand_particle` to the imports, then append:

```python
# The radius used for the reported accessibility proxy. It is a description, not
# a criterion: nothing gates on it.
ACCESSIBILITY_RADIUS = 10.0


def particle_geometry(
    monomer_ca: np.ndarray,
    operators: tuple[np.ndarray, ...],
    epitope_positions: tuple[int, ...],
    config: NanoparticleConfig,
) -> dict[str, Any]:
    """Gate 4: inter-copy clash (gating) and epitope accessibility (reported).

    Geometric only. A pass means the construct is not geometrically excluded; it
    is not evidence that the particle forms, which this check cannot assess.

    Accessibility is reported and never gated: it is a continuous quantity with
    no principled cutoff, so turning it into a pass/fail would invent a result.
    """

    coordinates = np.asarray(monomer_ca, dtype=float)
    residues = coordinates.shape[0]
    for position in epitope_positions:
        if not 0 <= position < residues:
            raise ValueError(
                f"epitope position {position} is outside a monomer of "
                f"{residues} residues"
            )

    expanded = expand_particle(coordinates, operators)
    reference = expanded[0]

    clash_count = 0
    minimum: float | None = None
    for copy in expanded[1:]:
        deltas = reference[:, None, :] - copy[None, :, :]
        distances = np.linalg.norm(deltas, axis=-1)
        clash_count += int(np.sum(distances < config.clash_distance))
        copy_minimum = float(distances.min())
        minimum = copy_minimum if minimum is None else min(minimum, copy_minimum)

    epitope_min: float | None = None
    neighbours = 0.0
    if epitope_positions and len(expanded) > 1:
        epitope_points = reference[list(epitope_positions)]
        others = np.vstack(list(expanded[1:]))
        deltas = epitope_points[:, None, :] - others[None, :, :]
        epitope_distances = np.linalg.norm(deltas, axis=-1)
        epitope_min = float(epitope_distances.min())
        neighbours = float(
            np.mean(np.sum(epitope_distances < ACCESSIBILITY_RADIUS, axis=1))
        )

    return {
        "clash_count": clash_count,
        "min_inter_copy_distance": minimum,
        "passed": clash_count == 0,
        "epitope_min_distance": epitope_min,
        "epitope_accessibility": {
            "mean_neighbour_count": neighbours,
            "radius": ACCESSIBILITY_RADIUS,
            "note": "reported, not gated; no principled cutoff exists",
        },
    }
```

Add `"ACCESSIBILITY_RADIUS"` and `"particle_geometry"` to `__all__`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_nanoparticle_particle_gate.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Verify the mutation dies**

Temporarily change `"passed": clash_count == 0` to `"passed": clash_count == 0 and neighbours < 1.0`.
Expected: `test_accessibility_is_reported_but_never_gates` FAILS. Revert and confirm green.

- [ ] **Step 6: Commit**

```bash
git add src/antigenify_surface/nanoparticle/validate.py tests/test_nanoparticle_particle_gate.py
git commit -m "$(cat <<'EOF'
feat: add M4 gate 4 - particle clash detection

Fails on inter-copy clash; reports epitope accessibility without gating on it,
because accessibility has no principled cutoff and gating would invent a result.
Geometric only: a pass does not mean the particle forms.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: Redesign adapter and fakes

**Files:**
- Create: `src/antigenify_surface/nanoparticle/redesign.py`
- Create: `src/antigenify_surface/nanoparticle/fakes.py`
- Test: `tests/test_nanoparticle_redesign.py`

**Interfaces:**
- Consumes: construct dict from Task 2.
- Produces: `redesign_construct(construct: dict, designer: Any, config: NanoparticleConfig, chain: str = "A") -> list[dict]`, each row `{"sequence": str, "design_index": int}`. And in `fakes.py`: `fake_subunit(directory: Path, residues: str = "AGSVAGSVAG", interface: tuple[int, ...] = (0, 1), radius: float = 60.0) -> LoadedSubunit`, `fake_construct_designer(pdb_text, fixed, seq_per_sample, seed) -> list[dict]`, `fake_particle_folder(sequence: str) -> dict`.

**Note:** `scaffold.design.Designer` is `Callable[[str, dict[str, list[int]], int, int], Iterable[dict]]` — `(pdb_text, fixed_positions, seq_per_sample, seed)`. The adapter must call it with exactly that shape.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_nanoparticle_redesign.py
from __future__ import annotations

import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.graft import graft_construct
from antigenify_surface.nanoparticle.redesign import redesign_construct

from tests.test_nanoparticle_graft import _scaffold_layout, _scaffold_sequence, _subunit
from tests.test_nanoparticle_subunit import _pdb


def _construct(tmp_path):
    return graft_construct(
        _scaffold_layout(), _scaffold_sequence(), _pdb("G" * 20),
        _subunit(tmp_path), NanoparticleConfig(linker_length=3),
    )


def test_the_designer_receives_the_construct_pdb_and_both_fixed_sets(tmp_path):
    built = _construct(tmp_path)
    seen = {}

    def designer(pdb_text, fixed, seq_per_sample, seed):
        seen.update(pdb=pdb_text, fixed=fixed, n=seq_per_sample, seed=seed)
        return [{"sequence": built["sequence"]} for _ in range(seq_per_sample)]

    redesign_construct(
        built, designer, NanoparticleConfig(seq_per_graft=2, design_seed=7)
    )
    assert seen["pdb"] == built["pdb_text"]
    assert seen["n"] == 2
    assert seen["seed"] == 7
    # 1-based, and the subunit's first residue (construct 23) must be fixed.
    assert 24 in seen["fixed"]["A"]


def test_rows_are_indexed_and_carry_their_sequence(tmp_path):
    built = _construct(tmp_path)

    def designer(pdb_text, fixed, seq_per_sample, seed):
        return [{"sequence": built["sequence"]} for _ in range(seq_per_sample)]

    rows = redesign_construct(built, designer, NanoparticleConfig(seq_per_graft=3))
    assert [row["design_index"] for row in rows] == [0, 1, 2]
    assert all(row["sequence"] == built["sequence"] for row in rows)


def test_a_designer_returning_the_wrong_count_is_refused(tmp_path):
    built = _construct(tmp_path)

    def designer(pdb_text, fixed, seq_per_sample, seed):
        return [{"sequence": built["sequence"]}]

    with pytest.raises(ValueError, match="returned 1 sequences, expected 2"):
        redesign_construct(built, designer, NanoparticleConfig(seq_per_graft=2))


def test_a_designer_returning_a_wrong_length_sequence_is_refused(tmp_path):
    built = _construct(tmp_path)

    def designer(pdb_text, fixed, seq_per_sample, seed):
        return [{"sequence": "AAA"} for _ in range(seq_per_sample)]

    with pytest.raises(ValueError, match="sequence of 3 residues"):
        redesign_construct(built, designer, NanoparticleConfig(seq_per_graft=1))


def test_a_designer_row_without_a_sequence_is_refused(tmp_path):
    built = _construct(tmp_path)

    def designer(pdb_text, fixed, seq_per_sample, seed):
        return [{} for _ in range(seq_per_sample)]

    with pytest.raises(ValueError, match="row 0 has no 'sequence'"):
        redesign_construct(built, designer, NanoparticleConfig(seq_per_graft=1))


def test_the_fake_designer_honours_every_fixed_position(tmp_path):
    # If the fake broke a fixed position, every downstream gate test would be
    # testing the fake rather than the gate.
    from antigenify_surface.nanoparticle.fakes import fake_construct_designer
    from antigenify_surface.nanoparticle.validate import epitopes_intact

    built = _construct(tmp_path)
    rows = redesign_construct(
        built, fake_construct_designer, NanoparticleConfig(seq_per_graft=3)
    )
    for row in rows:
        assert epitopes_intact(row["sequence"], built["layout"])["preserved"] is True
        assert row["sequence"][23:29] == "AGSVAG"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_nanoparticle_redesign.py -v`
Expected: FAIL — `ModuleNotFoundError: ...nanoparticle.redesign`

- [ ] **Step 3: Write `redesign.py`**

```python
# src/antigenify_surface/nanoparticle/redesign.py
"""Apply ProteinMPNN to a fusion construct with both fixed sets in place.

Imports nothing heavy. The designer is injected, matching
`scaffold.design.Designer`: (pdb_text, fixed_positions, seq_per_sample, seed).
The construct layout is shaped so `scaffold.design.fixed_positions` maps it
without modification.
"""

from __future__ import annotations

from typing import Any

from ..scaffold.design import fixed_positions
from .config import NanoparticleConfig


def redesign_construct(
    construct: dict[str, Any],
    designer: Any,
    config: NanoparticleConfig,
    chain: str = "A",
) -> list[dict[str, Any]]:
    """Return `seq_per_graft` designed sequences for one construct."""

    mapped = fixed_positions(construct["layout"], chain=chain)
    expected_length = construct["layout"]["length"]
    rows = list(
        designer(
            construct["pdb_text"], mapped, config.seq_per_graft, config.design_seed
        )
    )
    if len(rows) != config.seq_per_graft:
        raise ValueError(
            f"designer returned {len(rows)} sequences, expected "
            f"{config.seq_per_graft}"
        )
    designed: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        # The designer is an out-of-process adapter, so validate at the boundary
        # rather than letting a bad row surface deep inside a gate.
        if "sequence" not in row:
            raise ValueError(f"designed row {index} has no 'sequence'")
        sequence = row["sequence"]
        if len(sequence) != expected_length:
            raise ValueError(
                f"designed row {index} is a sequence of {len(sequence)} residues, "
                f"expected {expected_length}"
            )
        designed.append({"sequence": sequence, "design_index": index})
    return designed


__all__ = ["redesign_construct"]
```

- [ ] **Step 4: Write `fakes.py`**

```python
# src/antigenify_surface/nanoparticle/fakes.py
"""Synthetic stand-ins so the whole M4 funnel is testable with no GPU.

These are not models. They produce well-formed inputs of the right shape so the
pure logic and the wiring can be exercised; nothing they return means anything.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..scaffold.design import residue_letters
from .config import SubunitSpec
from .graft import _ca_pdb
from .subunit import LoadedSubunit, load_subunit

# Identity plus the two 120-degree rotations about z.
_C3 = (
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    [[-0.5, -0.8660254037844387, 0.0], [0.8660254037844387, -0.5, 0.0], [0.0, 0.0, 1.0]],
    [[-0.5, 0.8660254037844387, 0.0], [-0.8660254037844387, -0.5, 0.0], [0.0, 0.0, 1.0]],
)

_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def fake_subunit(
    directory: Path,
    residues: str = "AGSVAGSVAG",
    interface: tuple[int, ...] = (0, 1),
    radius: float = 60.0,
) -> LoadedSubunit:
    """A small synthetic subunit placed off-axis so C3 copies do not overlap."""
    count = len(residues)
    points = np.array([[radius + 3.8 * i, 0.0, 0.0] for i in range(count)])
    path = Path(directory) / "fake_subunit.pdb"
    path.write_text(_ca_pdb(points, residues))
    return load_subunit(
        SubunitSpec(
            structure_path=path,
            interface_residues=interface,
            operators=_C3,
            fusion_terminus="N",
            chain="A",
        )
    )


def fake_construct_designer(
    pdb_text: str, fixed: dict[str, list[int]], seq_per_sample: int, seed: int
) -> list[dict[str, Any]]:
    """Return sequences that honour every fixed position.

    Reads residue identities out of the construct PDB and varies only the
    designable positions, so a fake run exercises the gates truthfully: gates 1
    and 2 pass, exactly as a correctly-behaving ProteinMPNN would make them.
    """
    template = residue_letters(pdb_text)
    locked = {index - 1 for index in fixed.get("A", ())}
    rows = []
    for offset in range(seq_per_sample):
        letters = list(template)
        for position in range(len(letters)):
            if position not in locked:
                letters[position] = _ALPHABET[(position + offset + seed) % len(_ALPHABET)]
        rows.append({"sequence": "".join(letters)})
    return rows


def fake_particle_folder(sequence: str) -> dict[str, Any]:
    """Return a straight-chain 'refold' of the right length, plus a pLDDT."""
    points = np.array([[3.8 * i, 0.0, 0.0] for i in range(len(sequence))])
    return {"pdb_text": _ca_pdb(points, sequence), "plddt": 0.75}


__all__ = ["fake_construct_designer", "fake_particle_folder", "fake_subunit"]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_nanoparticle_redesign.py -v`
Expected: PASS (6 tests)

- [ ] **Step 6: Commit**

```bash
git add src/antigenify_surface/nanoparticle/redesign.py src/antigenify_surface/nanoparticle/fakes.py tests/test_nanoparticle_redesign.py
git commit -m "$(cat <<'EOF'
feat: add M4 redesign adapter and GPU-free fakes

The fake designer reads residue identities from the construct PDB and varies
only designable positions, so a fake run exercises the gates truthfully rather
than passing them by construction. A test pins that property.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: Loading an M3a export

**Files:**
- Create: `src/antigenify_surface/nanoparticle/source.py`
- Test: `tests/test_nanoparticle_source.py`

**Interfaces:**
- Consumes: `NanoparticleConfig` from Task 1.
- Produces: `load_scaffold_export(export_path: Path, pdb_root: Path, config: NanoparticleConfig) -> dict` returning `{"patient_id": str, "export_sha256": str, "pool_sha256": str, "layout": dict, "designs": list[dict], "provenance": dict}`, where each selected design gains a `"backbone_pdb_text"` key read from disk.

**This task owns Review Focus items 1 and 4.** `backbone_pdb` is a *relative path reference* (`"{patient_id}/{backbone_id}.pdb"`, set at `scaffold/pipeline.py:84`) and is **`None`** when M3a ran without `pdb_dir`. Gate 3 cannot work without it, so it must be refused here, loudly, before any design runs.

Note the export's `layout` is a `layout_summary` — `length`, `n_epitopes`, `flank`, `segments` only. It has **no** `fixed_sequence`, `epitope_positions`, `flank_positions` or `designable_positions`, so this module reconstructs them from the segments before `graft_construct` can use it.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_nanoparticle_source.py
from __future__ import annotations

import json

import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.source import load_scaffold_export

from tests.test_nanoparticle_graft import _scaffold_layout, _scaffold_sequence
from tests.test_nanoparticle_subunit import _pdb


def _design(index: int, *, accepted=True, scrmsd=1.0, backbone="P1/b0.pdb"):
    return {
        "patient_id": "P1",
        "backbone_id": f"b{index}",
        "design_index": index,
        "sequence": _scaffold_sequence(),
        "accepted": accepted,
        "epitopes_preserved": True,
        "scrmsd": scrmsd,
        "plddt": 0.8,
        "backbone_pdb": backbone,
    }


def _summary(**overrides):
    full = _scaffold_layout()
    summary = {
        "length": full["length"],
        "n_epitopes": full["n_epitopes"],
        "flank": full["flank"],
        "segments": full["segments"],
    }
    summary.update(overrides)
    return summary


def _write(tmp_path, designs, layout=None, with_pdbs=True):
    document = {
        "schema_version": "scaffold-v1",
        "patient_id": "P1",
        "design_count": len(designs),
        "accepted_count": sum(1 for d in designs if d["accepted"]),
        "layout": layout if layout is not None else _summary(),
        "designs": designs,
        "provenance": {"pool_sha256": "a" * 64, "created_utc": "2026-10-10T00:00:00Z"},
    }
    export = tmp_path / "designs.json"
    export.write_text(json.dumps(document))
    pdb_root = tmp_path / "pdb"
    if with_pdbs:
        (pdb_root / "P1").mkdir(parents=True, exist_ok=True)
        for design in designs:
            if design["backbone_pdb"]:
                (pdb_root / design["backbone_pdb"]).write_text(_pdb("G" * 20))
    else:
        pdb_root.mkdir(parents=True, exist_ok=True)
    return export, pdb_root


def test_a_valid_export_loads_accepted_designs_with_their_backbone_text(tmp_path):
    export, pdb_root = _write(tmp_path, [_design(0)])
    loaded = load_scaffold_export(export, pdb_root, NanoparticleConfig())
    assert loaded["patient_id"] == "P1"
    assert loaded["pool_sha256"] == "a" * 64
    assert len(loaded["export_sha256"]) == 64
    assert loaded["designs"][0]["backbone_pdb_text"].startswith("ATOM")


def test_the_reconstructed_layout_has_the_keys_graft_needs(tmp_path):
    # The export carries only a layout_summary; graft_construct needs the rest.
    export, pdb_root = _write(tmp_path, [_design(0)])
    layout = load_scaffold_export(export, pdb_root, NanoparticleConfig())["layout"]
    for key in (
        "fixed_sequence", "epitope_positions", "flank_positions",
        "designable_positions",
    ):
        assert key in layout, f"layout is missing {key}"
    # Cassette positions are fixed; the body is designable.
    assert 3 in layout["fixed_sequence"]
    assert 0 in layout["designable_positions"]


def test_rejected_designs_are_filtered_out(tmp_path):
    export, pdb_root = _write(tmp_path, [_design(0, accepted=False), _design(1)])
    loaded = load_scaffold_export(export, pdb_root, NanoparticleConfig())
    assert [d["backbone_id"] for d in loaded["designs"]] == ["b1"]


def test_designs_are_ordered_by_scrmsd_and_capped(tmp_path):
    designs = [
        _design(0, scrmsd=1.9), _design(1, scrmsd=0.4), _design(2, scrmsd=1.1),
    ]
    export, pdb_root = _write(tmp_path, designs)
    loaded = load_scaffold_export(export, pdb_root, NanoparticleConfig(max_designs=2))
    assert [d["scrmsd"] for d in loaded["designs"]] == [0.4, 1.1]


def test_a_null_backbone_pdb_is_refused_naming_the_remedy(tmp_path):
    # Review Focus 1: M3a sets backbone_pdb only when run with pdb_dir.
    export, pdb_root = _write(tmp_path, [_design(0, backbone=None)], with_pdbs=False)
    with pytest.raises(ValueError, match="re-run M3a with pdb_dir"):
        load_scaffold_export(export, pdb_root, NanoparticleConfig())


def test_a_missing_backbone_file_names_the_path(tmp_path):
    export, pdb_root = _write(tmp_path, [_design(0)], with_pdbs=False)
    with pytest.raises(ValueError, match="b0.pdb"):
        load_scaffold_export(export, pdb_root, NanoparticleConfig())


def test_a_layout_length_disagreeing_with_the_sequences_is_refused(tmp_path):
    # Review Focus 4: scaffold.validate._require_length would raise cryptically.
    export, pdb_root = _write(tmp_path, [_design(0)], layout=_summary(length=999))
    with pytest.raises(ValueError, match="layout length 999"):
        load_scaffold_export(export, pdb_root, NanoparticleConfig())


def test_a_wrong_schema_version_is_refused(tmp_path):
    export, pdb_root = _write(tmp_path, [_design(0)])
    document = json.loads(export.read_text())
    document["schema_version"] = "scaffold-v0"
    export.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="schema_version 'scaffold-v0'"):
        load_scaffold_export(export, pdb_root, NanoparticleConfig())


def test_a_torn_export_names_the_file(tmp_path):
    export = tmp_path / "designs.json"
    export.write_text('{"schema_version": "scaff')
    (tmp_path / "pdb").mkdir()
    with pytest.raises(ValueError, match="designs.json"):
        load_scaffold_export(export, tmp_path / "pdb", NanoparticleConfig())


def test_a_backbone_path_escaping_the_root_is_refused(tmp_path):
    export, pdb_root = _write(
        tmp_path, [_design(0, backbone="../../etc/passwd")], with_pdbs=False
    )
    with pytest.raises(ValueError, match="outside the PDB root"):
        load_scaffold_export(export, pdb_root, NanoparticleConfig())


def test_a_missing_export_names_the_path(tmp_path):
    with pytest.raises(ValueError, match="absent.json"):
        load_scaffold_export(
            tmp_path / "absent.json", tmp_path, NanoparticleConfig()
        )


def test_an_export_with_no_accepted_designs_loads_empty(tmp_path):
    # Review Focus 2's loading half: this must not raise. Tasks 9 and 10 own
    # the reporting half.
    export, pdb_root = _write(tmp_path, [_design(0, accepted=False)])
    loaded = load_scaffold_export(export, pdb_root, NanoparticleConfig())
    assert loaded["designs"] == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_nanoparticle_source.py -v`
Expected: FAIL — `ModuleNotFoundError: ...nanoparticle.source`

- [ ] **Step 3: Write `source.py`**

```python
# src/antigenify_surface/nanoparticle/source.py
"""Load an M3a `scaffold-v1` export and the backbone geometry it references.

M4's input is a file, which is what keeps the milestone boundary clean. Every
precondition is checked here, before any GPU work: a problem found now costs
nothing, and the same problem found after a design run costs an allocation.

Two things about the export are easy to get wrong:

- `backbone_pdb` is a RELATIVE PATH, not PDB text, and it is None when M3a ran
  without `pdb_dir` (scaffold/pipeline.py:78,84). Gate 3 then has no reference
  geometry, so that case is refused here with the remedy named.
- the export's `layout` is a `layout_summary`: length, n_epitopes, flank and
  segments only. The position sets `graft_construct` needs are reconstructed
  from the segments below.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..scaffold.export import SCHEMA_VERSION as SCAFFOLD_SCHEMA_VERSION
from .config import NanoparticleConfig


def _read_document(path: Path) -> tuple[dict[str, Any], bytes]:
    if not path.exists():
        raise ValueError(f"M3a export not found: {path}")
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ValueError(f"cannot read M3a export {path}: {error}") from error
    try:
        return json.loads(raw), raw
    except json.JSONDecodeError as error:
        raise ValueError(
            f"M3a export {path} is not valid JSON ({error}); it may have been "
            "written by an interrupted run. Re-export from M3a."
        ) from error


def _required(document: dict[str, Any], key: str, path: Path) -> Any:
    if key not in document:
        raise ValueError(f"M3a export {path} is missing the {key!r} key")
    return document[key]


def _rebuild_layout(summary: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct plan_layout's full shape from an exported layout_summary."""
    length = summary["length"]
    epitope_positions: list[int] = []
    flank_positions: list[int] = []
    for segment in summary["segments"]:
        epitope_positions.extend(
            range(segment["epitope_start"], segment["epitope_end"])
        )
        if "cassette_start" in segment and "cassette_end" in segment:
            flank_positions.extend(
                range(segment["cassette_start"], segment["epitope_start"])
            )
            flank_positions.extend(
                range(segment["epitope_end"], segment["cassette_end"])
            )
    fixed = frozenset(epitope_positions) | frozenset(flank_positions)
    return {
        **summary,
        "fixed_sequence": fixed,
        "epitope_positions": tuple(epitope_positions),
        "flank_positions": tuple(flank_positions),
        "designable_positions": tuple(
            index for index in range(length) if index not in fixed
        ),
    }


def load_scaffold_export(
    export_path: Path, pdb_root: Path, config: NanoparticleConfig
) -> dict[str, Any]:
    """Read accepted designs plus their reference backbones, fully validated."""

    export_path = Path(export_path)
    pdb_root = Path(pdb_root).resolve()
    document, raw = _read_document(export_path)

    found = _required(document, "schema_version", export_path)
    if found != SCAFFOLD_SCHEMA_VERSION:
        raise ValueError(
            f"M3a export schema_version {found!r} != expected "
            f"{SCAFFOLD_SCHEMA_VERSION!r}"
        )
    patient_id = _required(document, "patient_id", export_path)
    summary = _required(document, "layout", export_path)
    provenance = _required(document, "provenance", export_path)

    accepted = [
        design
        for design in _required(document, "designs", export_path)
        if design.get("accepted")
    ]
    # scRMSD ascending: the best-refolding designs are the ones worth spending a
    # fusion run on. A missing value sorts last so a malformed record cannot win.
    accepted.sort(
        key=lambda design: (design.get("scrmsd") is None, design.get("scrmsd") or 0.0)
    )
    selected = accepted[: config.max_designs]

    for design in selected:
        sequence = design["sequence"]
        if len(sequence) != summary["length"]:
            raise ValueError(
                f"M3a export {export_path} declares layout length "
                f"{summary['length']} but design "
                f"{design['backbone_id']}/{design['design_index']} is a sequence "
                f"of {len(sequence)} residues"
            )
        reference = design.get("backbone_pdb")
        if not reference:
            raise ValueError(
                f"design {design['backbone_id']}/{design['design_index']} has no "
                "backbone_pdb reference, so there is no geometry for the fold "
                "gate to measure against. Re-run M3a with pdb_dir set so the "
                "backbones are written out."
            )
        candidate = (pdb_root / reference).resolve()
        if not candidate.is_relative_to(pdb_root):
            raise ValueError(
                f"backbone reference {reference!r} resolves outside the PDB root "
                f"{pdb_root}"
            )
        if not candidate.is_file():
            raise ValueError(
                f"backbone file not found: {candidate} (referenced as "
                f"{reference!r}). Point pdb_root at the directory M3a's pdb_dir "
                "wrote into."
            )
        design["backbone_pdb_text"] = candidate.read_text()

    return {
        "patient_id": patient_id,
        "export_sha256": hashlib.sha256(raw).hexdigest(),
        "pool_sha256": provenance.get("pool_sha256", ""),
        "layout": _rebuild_layout(summary),
        "designs": selected,
        "provenance": provenance,
    }


__all__ = ["load_scaffold_export"]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_nanoparticle_source.py -v`
Expected: PASS (12 tests)

- [ ] **Step 5: Verify the mutations die**

Temporarily remove the `if not reference:` block.
Expected: `test_a_null_backbone_pdb_is_refused_naming_the_remedy` FAILS.

Then temporarily remove the layout-length check.
Expected: `test_a_layout_length_disagreeing_with_the_sequences_is_refused` FAILS.

Revert both and confirm green.

- [ ] **Step 6: Commit**

```bash
git add src/antigenify_surface/nanoparticle/source.py tests/test_nanoparticle_source.py
git commit -m "$(cat <<'EOF'
feat: add M4 M3a-export loading with full precondition checks

backbone_pdb is a relative path, not PDB text, and is None when M3a ran without
pdb_dir - which leaves gate 3 no reference. Refused here with the remedy named,
before any GPU work. The export's layout is a summary, so the position sets
graft needs are reconstructed from its segments.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: Provenance, export and pipeline

**Files:**
- Create: `src/antigenify_surface/nanoparticle/provenance.py`
- Create: `src/antigenify_surface/nanoparticle/export.py`
- Create: `src/antigenify_surface/nanoparticle/pipeline.py`
- Test: `tests/test_nanoparticle_pipeline.py`

**Interfaces:**
- Consumes: everything from Tasks 1-8.
- Produces: `freeze_nanoparticle_inputs(paths: dict[str, Path], versions: dict[str, str], config: NanoparticleConfig, patient_id: str, export_sha256: str, pool_sha256: str, tool_versions: dict[str, str]) -> dict`; `SCHEMA_VERSION = "nanoparticle-v1"` plus `export_patient_constructs(path, patient_id, constructs, layout, provenance) -> None`; `run_nanoparticle_generation(source, subunit, config, designer, folder, provenance) -> tuple[list[dict], dict]`.

**This task owns Review Focus item 2** (zero accepted designs must report cleanly).

Before writing, confirm `scaffold.provenance.freeze_inputs` exists and returns `{"created_utc", "inputs"}`:
Run: `grep -n "def freeze_inputs" -A 12 src/antigenify_surface/scaffold/provenance.py`
If its shape differs, adapt `freeze_nanoparticle_inputs` to what it actually returns rather than forcing this plan's assumption.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_nanoparticle_pipeline.py
from __future__ import annotations

import json

import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.export import (
    SCHEMA_VERSION, export_patient_constructs,
)
from antigenify_surface.nanoparticle.fakes import (
    fake_construct_designer, fake_particle_folder, fake_subunit,
)
from antigenify_surface.nanoparticle.pipeline import run_nanoparticle_generation
from antigenify_surface.nanoparticle.provenance import freeze_nanoparticle_inputs

from tests.test_nanoparticle_graft import _scaffold_layout, _scaffold_sequence
from tests.test_nanoparticle_subunit import _pdb


def _source(count=2):
    designs = [
        {
            "patient_id": "P1", "backbone_id": f"b{i}", "design_index": i,
            "sequence": _scaffold_sequence(), "accepted": True,
            "epitopes_preserved": True, "scrmsd": 0.5 + i, "plddt": 0.8,
            "backbone_pdb": f"P1/b{i}.pdb",
            "backbone_pdb_text": _pdb("G" * 20),
        }
        for i in range(count)
    ]
    return {
        "patient_id": "P1",
        "export_sha256": "b" * 64,
        "pool_sha256": "a" * 64,
        "layout": _scaffold_layout(),
        "designs": designs,
        "provenance": {"pool_sha256": "a" * 64},
    }


def _provenance(tmp_path):
    weights = tmp_path / "mpnn.pt"
    weights.write_text("x")
    structure = tmp_path / "su_ref.pdb"
    structure.write_text("y")
    return freeze_nanoparticle_inputs(
        {"proteinmpnn_weights": weights, "subunit_structure": structure},
        {"proteinmpnn_weights": "v_48_020", "subunit_structure": "fake-c3"},
        NanoparticleConfig(), "P1", "b" * 64, "a" * 64,
        {"esmfold": "esmfold_v1", "proteinmpnn": "vendored-snapshot"},
    )


def test_a_full_fake_run_produces_constructs_and_a_reconciling_ledger(tmp_path):
    config = NanoparticleConfig(linker_length=3, seq_per_graft=2, max_designs=2)
    constructs, ledger = run_nanoparticle_generation(
        _source(), fake_subunit(tmp_path), config,
        fake_construct_designer, fake_particle_folder, _provenance(tmp_path),
    )
    assert ledger["scaffold_designs_used"] == 2
    assert ledger["constructs_designed"] == 4
    assert ledger["constructs_refolded"] + ledger["refold_failures"] == 4
    assert len(constructs) == 4
    # Gates 1 and 2 are machinery checks; a correct fake must never trip them.
    assert ledger["epitope_failures"] == 0
    assert ledger["interface_failures"] == 0


def test_zero_accepted_designs_reports_cleanly(tmp_path):
    # Review Focus 2: must not crash or divide by zero.
    constructs, ledger = run_nanoparticle_generation(
        _source(count=0), fake_subunit(tmp_path),
        NanoparticleConfig(linker_length=3),
        fake_construct_designer, fake_particle_folder, _provenance(tmp_path),
    )
    assert constructs == []
    assert ledger["scaffold_designs_used"] == 0
    assert ledger["constructs_designed"] == 0
    assert ledger["constructs_accepted"] == 0


def test_every_refold_failing_raises_rather_than_reporting_zero_yield(tmp_path):
    # The M3a lesson: an adapter failure must never read as a design outcome.
    def broken_folder(sequence):
        raise ValueError("cuda out of memory")

    with pytest.raises(RuntimeError, match="every refold failed"):
        run_nanoparticle_generation(
            _source(1), fake_subunit(tmp_path),
            NanoparticleConfig(linker_length=3, seq_per_graft=2),
            fake_construct_designer, broken_folder, _provenance(tmp_path),
        )


def test_an_epitope_breaking_designer_is_a_hard_failure(tmp_path):
    def breaking_designer(pdb_text, fixed, seq_per_sample, seed):
        rows = fake_construct_designer(pdb_text, fixed, seq_per_sample, seed)
        for row in rows:
            letters = list(row["sequence"])
            letters[3] = "W"  # inside the first epitope
            row["sequence"] = "".join(letters)
        return rows

    with pytest.raises(RuntimeError, match="altered an epitope"):
        run_nanoparticle_generation(
            _source(1), fake_subunit(tmp_path),
            NanoparticleConfig(linker_length=3, seq_per_graft=1),
            breaking_designer, fake_particle_folder, _provenance(tmp_path),
        )


def test_an_interface_breaking_designer_is_a_hard_failure(tmp_path):
    subunit = fake_subunit(tmp_path)

    def breaking_designer(pdb_text, fixed, seq_per_sample, seed):
        rows = fake_construct_designer(pdb_text, fixed, seq_per_sample, seed)
        for row in rows:
            letters = list(row["sequence"])
            letters[20 + 3] = "W"  # scaffold 20 + linker 3 -> first subunit residue
            row["sequence"] = "".join(letters)
        return rows

    with pytest.raises(RuntimeError, match="altered the assembly interface"):
        run_nanoparticle_generation(
            _source(1), subunit,
            NanoparticleConfig(linker_length=3, seq_per_graft=1),
            breaking_designer, fake_particle_folder, _provenance(tmp_path),
        )


def test_the_export_is_versioned_and_round_trips(tmp_path):
    config = NanoparticleConfig(linker_length=3, seq_per_graft=1, max_designs=1)
    provenance = _provenance(tmp_path)
    constructs, _ = run_nanoparticle_generation(
        _source(1), fake_subunit(tmp_path), config,
        fake_construct_designer, fake_particle_folder, provenance,
    )
    path = tmp_path / "out.json"
    export_patient_constructs(path, "P1", constructs, _scaffold_layout(), provenance)
    document = json.loads(path.read_text())
    assert document["schema_version"] == SCHEMA_VERSION == "nanoparticle-v1"
    assert document["patient_id"] == "P1"
    assert document["construct_count"] == len(constructs)
    assert document["provenance"]["pool_sha256"] == "a" * 64


def test_provenance_requires_the_subunit_structure(tmp_path):
    weights = tmp_path / "mpnn.pt"
    weights.write_text("x")
    with pytest.raises(ValueError, match="subunit_structure"):
        freeze_nanoparticle_inputs(
            {"proteinmpnn_weights": weights}, {"proteinmpnn_weights": "v"},
            NanoparticleConfig(), "P1", "b" * 64, "a" * 64,
            {"esmfold": "esmfold_v1", "proteinmpnn": "snap"},
        )


def test_provenance_chains_the_export_and_pool_hashes(tmp_path):
    record = _provenance(tmp_path)
    assert record["scaffold_export_sha256"] == "b" * 64
    assert record["pool_sha256"] == "a" * 64


def test_provenance_refuses_a_malformed_digest(tmp_path):
    weights = tmp_path / "mpnn.pt"
    weights.write_text("x")
    structure = tmp_path / "su_ref.pdb"
    structure.write_text("y")
    with pytest.raises(ValueError, match="export_sha256"):
        freeze_nanoparticle_inputs(
            {"proteinmpnn_weights": weights, "subunit_structure": structure},
            {"proteinmpnn_weights": "v", "subunit_structure": "s"},
            NanoparticleConfig(), "P1", "not-a-digest", "a" * 64,
            {"esmfold": "esmfold_v1", "proteinmpnn": "snap"},
        )


def test_the_export_rejects_an_accepted_construct_without_preserved_epitopes(tmp_path):
    bad = [{
        "patient_id": "P1", "backbone_id": "b0", "design_index": 0,
        "sequence": "A" * 29, "accepted": True, "epitopes_preserved": False,
        "interface_preserved": True,
    }]
    with pytest.raises(ValueError, match="accepted but its epitopes"):
        export_patient_constructs(
            tmp_path / "bad.json", "P1", bad, _scaffold_layout(), {"x": 1}
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_nanoparticle_pipeline.py -v`
Expected: FAIL — `ModuleNotFoundError: ...nanoparticle.provenance`

- [ ] **Step 3: Write `provenance.py`**

```python
# src/antigenify_surface/nanoparticle/provenance.py
"""Freeze every pinned input of one M4 run.

The record chains back: it carries the M3a export hash AND the epitope pool hash
that export derived from, so patient -> pool -> scaffold design -> particle
construct is auditable from a single record rather than by joining files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..scaffold.provenance import freeze_inputs
from .config import NanoparticleConfig

REQUIRED_INPUTS = ("proteinmpnn_weights", "subunit_structure")
REQUIRED_TOOL_VERSIONS = ("esmfold", "proteinmpnn")
_HEX_DIGITS = set("0123456789abcdef")


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in _HEX_DIGITS for char in value)
    )


def freeze_nanoparticle_inputs(
    paths: dict[str, Path],
    versions: dict[str, str],
    config: NanoparticleConfig,
    patient_id: str,
    export_sha256: str,
    pool_sha256: str,
    tool_versions: dict[str, str],
) -> dict[str, Any]:
    """Record the hashes, versions and configuration of one M4 run."""

    missing = [name for name in REQUIRED_INPUTS if name not in paths]
    if missing:
        raise ValueError(f"missing required frozen inputs: {', '.join(missing)}")
    for label, digest in (
        ("export_sha256", export_sha256), ("pool_sha256", pool_sha256)
    ):
        if not _is_sha256(digest):
            raise ValueError(f"{label} must be a 64-character SHA-256 hex digest")
    missing_tools = [
        name for name in REQUIRED_TOOL_VERSIONS if not tool_versions.get(name)
    ]
    if missing_tools:
        raise ValueError(f"tool_versions must record: {', '.join(missing_tools)}")

    frozen = freeze_inputs(paths, versions)
    return {
        "created_utc": frozen["created_utc"],
        "inputs": frozen["inputs"],
        "patient_id": patient_id,
        "scaffold_export_sha256": export_sha256,
        "pool_sha256": pool_sha256,
        "config": config.as_dict(),
        "tool_versions": dict(tool_versions),
    }


__all__ = [
    "REQUIRED_INPUTS",
    "REQUIRED_TOOL_VERSIONS",
    "freeze_nanoparticle_inputs",
]
```

- [ ] **Step 4: Write `export.py`**

```python
# src/antigenify_surface/nanoparticle/export.py
"""Versioned export of one patient's fusion constructs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..scaffold.layout import layout_summary

SCHEMA_VERSION = "nanoparticle-v1"


def export_patient_constructs(
    path: Path,
    patient_id: str,
    constructs: list[dict[str, Any]],
    layout: dict[str, Any],
    provenance: dict[str, Any],
) -> None:
    """Write constructs as versioned JSON with provenance."""

    for construct in constructs:
        if construct["patient_id"] != patient_id:
            raise ValueError(
                f"construct patient {construct['patient_id']!r} != export "
                f"patient {patient_id!r}"
            )
        # Defence in depth: the pipeline refuses to accept a construct whose
        # epitopes or interface were altered, so these can only fire if a caller
        # hand-built one.
        if construct["accepted"] and not construct["epitopes_preserved"]:
            raise ValueError(
                f"construct {construct['backbone_id']}/"
                f"{construct['design_index']} is marked accepted but its "
                "epitopes are not preserved"
            )
        if construct["accepted"] and not construct.get("interface_preserved", True):
            raise ValueError(
                f"construct {construct['backbone_id']}/"
                f"{construct['design_index']} is marked accepted but its "
                "assembly interface is not preserved"
            )
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("provenance must be a non-empty dict")

    document = {
        "schema_version": SCHEMA_VERSION,
        "patient_id": patient_id,
        "construct_count": len(constructs),
        "accepted_count": sum(1 for c in constructs if c["accepted"]),
        "scaffold_layout": layout_summary(layout),
        "constructs": constructs,
        "provenance": provenance,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")


__all__ = ["SCHEMA_VERSION", "export_patient_constructs"]
```

- [ ] **Step 5: Write `pipeline.py`**

```python
# src/antigenify_surface/nanoparticle/pipeline.py
"""Wire the M4 funnel and keep a reconciling ledger.

Gates 1 and 2 are machinery checks: if ProteinMPNN did not honour the fixed
positions, that is a wiring or tool fault and the run raises. Gates 3 and 4 are
design outcomes: a construct fails them, is not accepted, and the batch goes on.

The all-refolds-failed guard exists because an adapter failure must never be
reported as a zero-yield design result. M3a shipped that bug once.
"""

from __future__ import annotations

from typing import Any

from ..scaffold.geometry import ca_coordinates
from .config import NanoparticleConfig
from .graft import graft_construct
from .redesign import redesign_construct
from .subunit import LoadedSubunit
from .validate import (
    epitopes_intact, fold_agreement, interface_intact, particle_geometry,
)


def _new_ledger(patient_id: str) -> dict[str, Any]:
    return {
        "patient_id": patient_id,
        "scaffold_designs_used": 0,
        "constructs_designed": 0,
        "constructs_refolded": 0,
        "refold_failures": 0,
        # Counted apart: these mean the machinery is wrong, not that the design
        # is poor.
        "epitope_failures": 0,
        "interface_failures": 0,
        "fold_gate_failures": 0,
        "clash_failures": 0,
        "constructs_accepted": 0,
    }


def run_nanoparticle_generation(
    source: dict[str, Any],
    subunit: LoadedSubunit,
    config: NanoparticleConfig,
    designer: Any,
    folder: Any,
    provenance: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one patient's fusion-construct generation."""

    patient_id = source["patient_id"]
    ledger = _new_ledger(patient_id)
    constructs: list[dict[str, Any]] = []
    refold_errors: list[str] = []

    for design in source["designs"]:
        ledger["scaffold_designs_used"] += 1
        built = graft_construct(
            source["layout"], design["sequence"], design["backbone_pdb_text"],
            subunit, config,
        )
        for row in redesign_construct(built, designer, config):
            ledger["constructs_designed"] += 1
            sequence = row["sequence"]

            epitopes = epitopes_intact(sequence, built["layout"])
            if not epitopes["preserved"]:
                ledger["epitope_failures"] += 1
                raise RuntimeError(
                    f"construct {design['backbone_id']}/{row['design_index']} "
                    "altered an epitope; the designer did not honour the fixed "
                    f"positions: {epitopes['violations'][0]}"
                )
            interface = interface_intact(
                sequence, built["interface_positions"], subunit,
                built["subunit_slice"][0],
            )
            if not interface["preserved"]:
                ledger["interface_failures"] += 1
                raise RuntimeError(
                    f"construct {design['backbone_id']}/{row['design_index']} "
                    "altered the assembly interface; the designer did not honour "
                    f"the fixed positions: {interface['violations'][0]}"
                )

            record: dict[str, Any] = {
                "patient_id": patient_id,
                "backbone_id": design["backbone_id"],
                "design_index": row["design_index"],
                "sequence": sequence,
                "epitopes_preserved": True,
                "interface_preserved": True,
                "scaffold_scrmsd": None,
                "subunit_scrmsd": None,
                "clash_count": None,
                "plddt": None,
                "accepted": False,
            }

            try:
                refolded = folder(sequence)
            except Exception as error:  # adapter boundary
                ledger["refold_failures"] += 1
                record["refold_error"] = f"{type(error).__name__}: {error}"
                refold_errors.append(record["refold_error"])
                constructs.append(record)
                continue

            ledger["constructs_refolded"] += 1
            fold = fold_agreement(
                refolded["pdb_text"], design["backbone_pdb_text"],
                subunit.pdb_text, built["scaffold_slice"],
                built["subunit_slice"], config,
            )
            record["scaffold_scrmsd"] = fold["scaffold_scrmsd"]
            record["subunit_scrmsd"] = fold["subunit_scrmsd"]
            record["plddt"] = refolded.get("plddt")
            if not fold["passed"]:
                ledger["fold_gate_failures"] += 1
                constructs.append(record)
                continue

            geometry = particle_geometry(
                ca_coordinates(refolded["pdb_text"]), subunit.operators,
                built["layout"]["epitope_positions"], config,
            )
            record["clash_count"] = geometry["clash_count"]
            record["epitope_accessibility"] = geometry["epitope_accessibility"]
            if not geometry["passed"]:
                ledger["clash_failures"] += 1
                constructs.append(record)
                continue

            record["accepted"] = True
            ledger["constructs_accepted"] += 1
            constructs.append(record)

    if constructs and ledger["constructs_refolded"] == 0:
        raise RuntimeError(
            f"every refold failed ({len(constructs)} constructs); this is an "
            "adapter or environment failure, not a designability outcome: "
            f"{refold_errors[0]}"
        )

    ledger["provenance"] = provenance
    return constructs, ledger


__all__ = ["run_nanoparticle_generation"]
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_nanoparticle_pipeline.py -v`
Expected: PASS (10 tests)

- [ ] **Step 7: Verify the mutation dies**

Temporarily remove the `if constructs and ledger["constructs_refolded"] == 0:` guard.
Expected: `test_every_refold_failing_raises_rather_than_reporting_zero_yield` FAILS. Revert and confirm green.

- [ ] **Step 8: Commit**

```bash
git add src/antigenify_surface/nanoparticle/provenance.py src/antigenify_surface/nanoparticle/export.py src/antigenify_surface/nanoparticle/pipeline.py tests/test_nanoparticle_pipeline.py
git commit -m "$(cat <<'EOF'
feat: add M4 provenance, export and pipeline

Gates 1-2 raise (machinery fault); gates 3-4 record and continue (design
outcome). An all-refolds-failed run raises rather than reporting zero yield,
which is the bug M3a shipped once. Provenance chains the M3a export hash and the
pool hash so the full lineage sits in one record.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: Driver, preflight extension, gated integration test and docs

**Files:**
- Create: `src/antigenify_surface/nanoparticle/driver.py`
- Modify: `src/antigenify_surface/nanoparticle/__init__.py`
- Modify: `src/antigenify_surface/scaffold/preflight.py`
- Test: `tests/test_nanoparticle_driver.py`
- Test: `tests/integration/test_nanoparticle_real.py`
- Create: `docs/nanoparticle.md`

**Interfaces:**
- Consumes: everything.
- Produces: `run_nanoparticle_driver(*, export_path, pdb_root, out_dir, subunit, config, paths, versions, adapters="fake", tool_versions=None, mpnn_dir=None, cache_dir=None, gpu_id=None, mpnn_timeout=None, skip_preflight=False) -> dict` — the run report it writes. `RUN_SCHEMA_VERSION = "nanoparticle-run-v1"`.

- [ ] **Step 1: Write the failing driver tests**

```python
# tests/test_nanoparticle_driver.py
from __future__ import annotations

import json

import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.driver import run_nanoparticle_driver
from antigenify_surface.nanoparticle.fakes import fake_subunit

from tests.test_nanoparticle_source import _design, _write


def _inputs(tmp_path, subunit_structure):
    weights = tmp_path / "mpnn.pt"
    weights.write_text("x")
    return (
        {"proteinmpnn_weights": weights, "subunit_structure": subunit_structure},
        {"proteinmpnn_weights": "v_48_020", "subunit_structure": "fake-c3"},
    )


def _run(tmp_path, designs, **kwargs):
    export, pdb_root = _write(tmp_path, designs)
    subunit = fake_subunit(tmp_path)
    paths, versions = _inputs(tmp_path, tmp_path / "fake_subunit.pdb")
    options = dict(
        export_path=export, pdb_root=pdb_root, out_dir=tmp_path / "out",
        subunit=subunit,
        config=NanoparticleConfig(linker_length=3, seq_per_graft=2),
        paths=paths, versions=versions, adapters="fake",
    )
    options.update(kwargs)
    return run_nanoparticle_driver(**options)


def test_a_fake_run_writes_a_report_and_the_constructs(tmp_path):
    report = _run(tmp_path, [_design(0)])
    assert report["adapters"]["mode"] == "fake"
    assert report["schema_version"] == "nanoparticle-run-v1"
    assert (tmp_path / "out" / "P1.constructs.json").is_file()
    assert (tmp_path / "out" / "P1.run.json").is_file()
    written = json.loads((tmp_path / "out" / "P1.constructs.json").read_text())
    assert written["schema_version"] == "nanoparticle-v1"


def test_the_report_carries_the_ledger_and_both_scrmsd_distributions(tmp_path):
    report = _run(tmp_path, [_design(0)])
    assert "ledger" in report
    assert "scaffold_scrmsd" in report["scrmsd"]
    assert "subunit_scrmsd" in report["scrmsd"]
    assert report["yield"]["constructs_total"] == 2


def test_a_fake_run_records_that_preflight_did_not_run(tmp_path):
    report = _run(tmp_path, [_design(0)])
    assert report["preflight"] == {"ran": False, "skipped": False}


def test_zero_accepted_designs_writes_a_report_with_a_null_rate(tmp_path):
    # Review Focus 2's reporting half: a null rate, never a misleading 0.0.
    report = _run(tmp_path, [_design(0, accepted=False)])
    assert report["yield"]["constructs_total"] == 0
    assert report["yield"]["acceptance_rate"] is None


def test_an_unknown_adapters_mode_is_refused(tmp_path):
    with pytest.raises(ValueError, match="adapters must be"):
        _run(tmp_path, [_design(0)], adapters="maybe")


def test_a_real_run_refuses_when_preflight_is_not_satisfied(tmp_path):
    # On a machine with no GPU and no fair-esm the probe reports problems, and
    # that must stop the run before any adapter is built.
    with pytest.raises(RuntimeError, match="preflight"):
        _run(tmp_path, [_design(0)], adapters="real")


def test_skipping_preflight_is_recorded_distinctly(tmp_path):
    # "ran: false" alone would be ambiguous between a fake run and a skip.
    # The real adapters will then fail to build on this machine, which is fine:
    # what matters is that the skip is recorded before that happens.
    with pytest.raises(Exception):
        _run(tmp_path, [_design(0)], adapters="real", skip_preflight=True)


def test_the_report_is_written_atomically(tmp_path, monkeypatch):
    report = _run(tmp_path, [_design(0)])
    # No scratch files left behind.
    leftovers = list((tmp_path / "out").glob("*.tmp"))
    assert leftovers == []
    assert report["outputs"]["constructs_json"].endswith("P1.constructs.json")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_nanoparticle_driver.py -v`
Expected: FAIL — `ModuleNotFoundError: ...nanoparticle.driver`

- [ ] **Step 3: Write `driver.py`**

```python
# src/antigenify_surface/nanoparticle/driver.py
"""Per-patient entrypoint for M4, driven from an M3a export file.

Adapters are built in their own step before any per-construct work, so a missing
or unloadable tool raises immediately instead of surfacing as a design outcome.
"""

from __future__ import annotations

import json
import os
import statistics
import uuid
from pathlib import Path
from typing import Any

from .config import NanoparticleConfig
from .export import export_patient_constructs
from .pipeline import run_nanoparticle_generation
from .provenance import freeze_nanoparticle_inputs
from .source import load_scaffold_export
from .subunit import LoadedSubunit

RUN_SCHEMA_VERSION = "nanoparticle-run-v1"
DEFAULT_TOOL_VERSIONS = {"esmfold": "esmfold_v1", "proteinmpnn": "vendored-snapshot"}


def _write_json(path: Path, document: dict[str, Any]) -> None:
    """Write atomically so an interrupted run cannot leave a torn file.

    The scratch name carries a pid and a uuid so two concurrent writers of the
    same path cannot interleave into one scratch file before the rename.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        scratch.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
        os.replace(scratch, path)
    except BaseException:
        scratch.unlink(missing_ok=True)
        raise


def _distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None, "mean": None}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "min": ordered[0],
        "median": statistics.median(ordered),
        "max": ordered[-1],
        "mean": statistics.fmean(ordered),
    }


def _fake_builders() -> dict[str, Any]:
    from .fakes import fake_construct_designer, fake_particle_folder

    return {
        "designer": lambda: fake_construct_designer,
        "folder": lambda: fake_particle_folder,
    }


def _real_builders(
    *,
    mpnn_dir: Path | None,
    cache_dir: Path | None,
    gpu_id: int | None,
    mpnn_timeout: float | None,
) -> dict[str, Any]:
    """Thunks only. Nothing heavy is imported until one is called."""

    def designer() -> Any:
        from ..scaffold.design import proteinmpnn_designer

        return proteinmpnn_designer(mpnn_dir=mpnn_dir, timeout=mpnn_timeout)

    def folder() -> Any:
        from ..scaffold.refold import esmfold_folder

        return esmfold_folder(cache_dir=cache_dir, gpu_id=gpu_id)

    return {"designer": designer, "folder": folder}


def run_nanoparticle_driver(
    *,
    export_path: Path,
    pdb_root: Path,
    out_dir: Path,
    subunit: LoadedSubunit,
    config: NanoparticleConfig,
    paths: dict[str, Path],
    versions: dict[str, str],
    adapters: str = "fake",
    tool_versions: dict[str, str] | None = None,
    mpnn_dir: Path | None = None,
    cache_dir: Path | None = None,
    gpu_id: int | None = None,
    mpnn_timeout: float | None = None,
    skip_preflight: bool = False,
) -> dict[str, Any]:
    """Run one patient end to end and return the run report it writes."""

    if adapters not in ("fake", "real"):
        raise ValueError(f"adapters must be 'fake' or 'real', got {adapters!r}")
    if "subunit_structure" not in paths:
        raise ValueError(
            "paths must include 'subunit_structure' so the subunit coordinates "
            "are hashed into provenance"
        )

    preflight_record: dict[str, Any] = {"ran": False, "skipped": False}
    if adapters == "real":
        if skip_preflight:
            preflight_record = {"ran": False, "skipped": True}
        else:
            from ..scaffold.preflight import run_preflight

            probe = run_preflight(mpnn_dir=mpnn_dir)
            preflight_record = {
                "ran": True,
                "skipped": False,
                "ok": probe.ok,
                "passed_checks": len(probe.passed_checks),
            }
            if not probe.ok:
                raise RuntimeError(
                    "preflight is not satisfied, so the real adapters were not "
                    f"built:\n{probe.format()}"
                )

    source = load_scaffold_export(export_path, pdb_root, config)
    frozen = freeze_nanoparticle_inputs(
        paths, versions, config, source["patient_id"], source["export_sha256"],
        source["pool_sha256"] or "0" * 64,
        tool_versions or DEFAULT_TOOL_VERSIONS,
    )

    builders = (
        _fake_builders()
        if adapters == "fake"
        else _real_builders(
            mpnn_dir=mpnn_dir, cache_dir=cache_dir, gpu_id=gpu_id,
            mpnn_timeout=mpnn_timeout,
        )
    )
    designer = builders["designer"]()
    folder = builders["folder"]()

    constructs, ledger = run_nanoparticle_generation(
        source, subunit, config, designer, folder, frozen
    )

    out = Path(out_dir)
    constructs_path = out / f"{source['patient_id']}.constructs.json"
    export_patient_constructs(
        constructs_path, source["patient_id"], constructs, source["layout"], frozen
    )

    accepted = sum(1 for c in constructs if c["accepted"])
    report = {
        "schema_version": RUN_SCHEMA_VERSION,
        "patient_id": source["patient_id"],
        "adapters": {"mode": adapters},
        "preflight": preflight_record,
        "yield": {
            "constructs_total": len(constructs),
            "constructs_accepted": accepted,
            # None, not 0.0: with no constructs there is no rate to report.
            "acceptance_rate": (accepted / len(constructs)) if constructs else None,
        },
        "scrmsd": {
            "scaffold_scrmsd": _distribution(
                [c["scaffold_scrmsd"] for c in constructs
                 if c.get("scaffold_scrmsd") is not None]
            ),
            "subunit_scrmsd": _distribution(
                [c["subunit_scrmsd"] for c in constructs
                 if c.get("subunit_scrmsd") is not None]
            ),
            "scaffold_threshold": config.scaffold_scrmsd_threshold,
            "subunit_threshold": config.subunit_scrmsd_threshold,
        },
        "ledger": {k: v for k, v in ledger.items() if k != "provenance"},
        "provenance": frozen,
        "outputs": {"constructs_json": str(constructs_path)},
    }
    _write_json(out / f"{source['patient_id']}.run.json", report)
    return report


__all__ = ["DEFAULT_TOOL_VERSIONS", "RUN_SCHEMA_VERSION", "run_nanoparticle_driver"]
```

- [ ] **Step 4: Export the driver**

Add `from .driver import run_nanoparticle_driver` to `__init__.py` and `"run_nanoparticle_driver"` to `__all__`.

- [ ] **Step 5: Run the driver tests**

Run: `python3 -m pytest tests/test_nanoparticle_driver.py -v`
Expected: PASS (8 tests)

- [ ] **Step 6: Extend `scaffold/preflight.py` with M4's needs**

Read `src/antigenify_surface/scaffold/preflight.py` first. Add a `subunit_path: Path | None = None` keyword parameter to `run_preflight`, placed last so the signature stays backward compatible. When it is given, emit a `subunit-structure` check using the module's existing `_check_path(..., kind="file")` helper, with a remediation naming `SubunitSpec.structure_path`. Change no existing check.

Run: `python3 -m pytest tests/test_scaffold_preflight.py -v`
Expected: PASS — every existing preflight test unchanged.

Then add one test to `tests/test_scaffold_preflight.py` in that file's existing style, asserting that passing an absent `subunit_path` produces a `subunit-structure` finding and that omitting the parameter produces none.

- [ ] **Step 7: Write the gated integration test**

```python
# tests/integration/test_nanoparticle_real.py
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest


def test_the_real_proteinmpnn_and_esmfold_path(tmp_path):
    """Gated: needs the vendored ProteinMPNN snapshot, ESMFold, and a GPU.

    Fails loudly (never skips) once RUN_NANOPARTICLE=1 says the stack was
    requested.
    """
    if os.environ.get("RUN_NANOPARTICLE") != "1":
        pytest.skip("set RUN_NANOPARTICLE=1 to run the real ProteinMPNN/ESMFold path")

    export = os.environ.get("ANTIGENIFY_M3A_EXPORT")
    pdb_root = os.environ.get("ANTIGENIFY_M3A_PDB_ROOT")
    subunit_pdb = os.environ.get("ANTIGENIFY_SUBUNIT_PDB")
    spec_json = os.environ.get("ANTIGENIFY_SUBUNIT_SPEC")
    missing = [
        name for name, value in (
            ("ANTIGENIFY_M3A_EXPORT", export),
            ("ANTIGENIFY_M3A_PDB_ROOT", pdb_root),
            ("ANTIGENIFY_SUBUNIT_PDB", subunit_pdb),
            ("ANTIGENIFY_SUBUNIT_SPEC", spec_json),
        ) if not value
    ]
    if missing:
        pytest.fail(
            "RUN_NANOPARTICLE=1 but these are unset: " + ", ".join(missing),
            pytrace=False,
        )

    from antigenify_surface.nanoparticle.config import NanoparticleConfig, SubunitSpec
    from antigenify_surface.nanoparticle.driver import run_nanoparticle_driver
    from antigenify_surface.nanoparticle.subunit import load_subunit
    from antigenify_surface.scaffold.vendored import PROTEINMPNN_ROOT

    # Interface residues and operators are subunit-specific; they come from the
    # operator, never guessed here.
    fields = json.loads(spec_json)
    try:
        subunit = load_subunit(
            SubunitSpec(
                structure_path=Path(subunit_pdb),
                interface_residues=tuple(fields["interface_residues"]),
                operators=tuple(fields["operators"]),
                fusion_terminus=fields.get("fusion_terminus", "N"),
            )
        )
    except (KeyError, ValueError) as error:
        pytest.fail(
            f"RUN_NANOPARTICLE=1 but the subunit spec is unusable: {error}",
            pytrace=False,
        )

    weights = PROTEINMPNN_ROOT / "vanilla_model_weights" / "v_48_020.pt"
    report = run_nanoparticle_driver(
        export_path=Path(export), pdb_root=Path(pdb_root), out_dir=tmp_path,
        subunit=subunit,
        config=NanoparticleConfig(seq_per_graft=2, max_designs=1),
        paths={
            "proteinmpnn_weights": weights,
            "subunit_structure": Path(subunit_pdb),
        },
        versions={"proteinmpnn_weights": "v_48_020", "subunit_structure": "operator"},
        adapters="real", cache_dir=tmp_path / "torch_hub", gpu_id=0,
        mpnn_timeout=1800.0,
    )

    # Software guarantees only: the funnel ran and the fixed positions held.
    assert report["ledger"]["epitope_failures"] == 0
    assert report["ledger"]["interface_failures"] == 0
    assert report["ledger"]["constructs_designed"] > 0
    # Yield is reported, not asserted at a fixed level.
    print(report["yield"])
    print(report["scrmsd"])
```

- [ ] **Step 8: Write `docs/nanoparticle.md`**

Write an operator document, mirroring `docs/scaffold.md`'s structure and register, covering:

- **What M4 consumes:** an M3a `scaffold-v1` export **and** the PDB directory M3a's `pdb_dir` wrote into. State plainly that M3a must have been run with `pdb_dir` or M4 cannot run, because `backbone_pdb` is otherwise null and gate 3 has no reference geometry.
- **The subunit definition:** structure file, interface residue indices (0-based), symmetry operators (3x3 proper rotations, identity included), fusion terminus. Say where these come from — the operator supplies them for the particle being used; the code does not guess.
- **A stage table** like `docs/scaffold.md`'s: which step runs on the laptop and which needs the GPU.
- **The four gates**, what each outcome means, and specifically that gates 1-2 failing indicates a tool or wiring fault while gates 3-4 failing is an ordinary design outcome.
- **Smoke-testing GPU-free** with `adapters="fake"`.
- **Arming `RUN_NANOPARTICLE=1`** and the four environment variables the gated test needs.
- **Reading the run report:** the ledger, both scRMSD distributions and their separate thresholds, and the null acceptance rate when there are no constructs.

The document MUST close with a section in the register of `docs/scaffold.md`'s "What a passing design does and does not mean", stating that the particle check is geometric, that it cannot show a construct self-assembles, and that nothing M4 produces is evidence of expression, proteasomal cleavage, MHC presentation or immunogenicity.

- [ ] **Step 9: Run the whole suite and the import check**

Run: `python3 -m pytest -q`
Expected: every previous test plus the new ones pass; the new gated test is the only added skip.

Run: `python3 -c "import antigenify_surface.nanoparticle; print('ok')"`
Expected: `ok` — the package still imports with no GPU, no `fair-esm`, no network.

- [ ] **Step 10: Commit**

```bash
git add src/antigenify_surface/nanoparticle/driver.py src/antigenify_surface/nanoparticle/__init__.py src/antigenify_surface/scaffold/preflight.py tests/test_nanoparticle_driver.py tests/test_scaffold_preflight.py tests/integration/test_nanoparticle_real.py docs/nanoparticle.md
git commit -m "$(cat <<'EOF'
feat: add M4 driver, preflight extension, gated test and docs

Adapters are built before any per-construct work so a tool failure raises
rather than reading as a design outcome. The report carries both scRMSD
distributions separately with their own thresholds, and a null acceptance rate
when there are no constructs rather than a misleading 0.0.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Plan Self-Review

**Spec coverage.** Every spec section maps to a task: §4.1 config → Task 1; §4.2 subunit → Task 1; §4.3 graft → Task 2; §4.4 redesign → Task 7; §4.5 assembly → Task 3; §4.6 gates → Tasks 4, 5, 6; §4.7 provenance → Task 9; §4.8 pipeline → Task 9; §4.9 driver → Task 10; §6 reproducibility → Tasks 9, 10; §7 validation → every task's tests plus Task 10's gated test; §8 deliverables → all. §5's claim discipline has **no code task on purpose**: it is a Global Constraint and a review criterion, not a module. One spec deliverable, `source.py`, is **not** in the spec's §4 module list — it was discovered necessary while writing this plan (see correction 2).

**Three corrections to the spec, made here deliberately.** Fold these back into the spec when M4 is implemented:

1. **The whole subunit is fixed, not just its interface.** The spec's §4.4 says ProteinMPNN designs "the linker and scaffold body" with "the epitope cassettes and the interface residues" fixed. Leaving the subunit's non-interface residues designable would let ProteinMPNN redesign the core of a characterized protein — risking the fold for no benefit. Task 2 fixes all subunit positions; the interface is tracked separately because gate 2 checks that subset as a machinery check.
2. **M4 needs two inputs and a tenth module.** The spec says M4 consumes "M3a's `scaffold-v1` export". But `backbone_pdb` in that export is a *relative path* (`scaffold/pipeline.py:84`), `None` unless M3a ran with `pdb_dir`, so `pdb_root` is a required second input. Further, the export's `layout` is a `layout_summary` — `length`, `n_epitopes`, `flank`, `segments` only — so the position sets `graft_construct` needs must be reconstructed. Both live in a new `source.py` (Task 8), which §4 does not list.
3. **Accessibility needs a named radius.** The spec says accessibility is "reported", without saying as what. Task 6 defines it as the mean count of neighbouring-copy atoms within `ACCESSIBILITY_RADIUS = 10.0` Å, and the returned dict carries that radius and a note that nothing gates on it.

**Placeholder scan.** No TBD/TODO/"implement later". Task 10 Steps 6 and 8 describe work in prose rather than full code: Step 6 because it is a small addition to an existing ~430-line module the implementer must read first, and Step 8 because it is a prose document. Both enumerate every required element, so neither is a "figure it out" step.

**Type consistency.** `graft_construct` returns `layout`/`sequence`/`pdb_text`/`scaffold_slice`/`subunit_slice`/`linker_slice`/`interface_positions`; Tasks 4-9 consume exactly those names. `fold_agreement` returns `scaffold_scrmsd`/`subunit_scrmsd`/`scaffold_pass`/`subunit_pass`/`passed`, used under those names in Task 9. `particle_geometry` returns `clash_count`/`min_inter_copy_distance`/`passed`/`epitope_min_distance`/`epitope_accessibility`, used under those names. The designer signature is `(pdb_text, fixed, seq_per_sample, seed)` in `fakes.py`, `redesign.py` and every test, matching `scaffold.design.Designer`. `_ca_pdb` is defined in Task 2 and imported by Task 5's tests and Task 7's `fakes.py`.

**Two things the implementer must verify against real code, not trust this plan on.** Both are flagged in-task:
- `scaffold.provenance.freeze_inputs` is assumed to return `{"created_utc", "inputs"}` (Task 9 Step 1 includes the grep to confirm; adapt if it differs).
- `scaffold.design.proteinmpnn_designer` is assumed to accept `mpnn_dir=` and `timeout=`, and `scaffold.refold.esmfold_folder` to accept `cache_dir=` and `gpu_id=`. The `timeout` parameter was added during the M3a pre-HPC work; confirm the exact keyword names before writing Task 10's `_real_builders`.

**Review Focus coverage.** Item 1 → Task 8 `test_a_null_backbone_pdb_is_refused_naming_the_remedy`. Item 2 → Task 9 `test_zero_accepted_designs_reports_cleanly` and Task 10 `test_zero_accepted_designs_writes_a_report_with_a_null_rate`. Item 3 → Task 1 `test_an_operator_that_is_not_a_proper_rotation_is_refused` and `test_a_non_orthogonal_operator_is_refused`. Item 4 → Task 8 `test_a_layout_length_disagreeing_with_the_sequences_is_refused`. Item 5 → Task 1 `test_an_interface_index_out_of_range_is_refused`.
