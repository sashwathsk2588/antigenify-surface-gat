> SUPERSEDED (2026-11-23): mesh repair / regularization is forbidden on the strict path per the cardinal rule; see docs/superpowers/plans/2026-11-23-mesh-regularization-cardinal-rule-reconciliation.md and reports/corpus-rerun/RETRACTED.md.

# Fused GrASP + MaSIF Surface Fingerprint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Unblock the surface descriptor corpus and add a MaSIF-derived geodesic surface branch that is late-fused with the existing GrASP atom-graph GAT into a single 288-dimensional structure fingerprint.

**Architecture:** Two independent encoders over the same prepared structure. The existing GrASP GAT consumes a 75-channel atom graph and pools to 128 dimensions. A new MaSIF branch consumes geodesic surface patches built on the regularized MSMS mesh, produces 80-dimensional per-vertex descriptors, and pools to 160 dimensions. The two pooled vectors are concatenated. The existing MSMS/APBS/PDB2PQR/MDTraj providers supply every input feature; no new provider is added. The vertex-to-atom assignment already produced by Task 7 of the previous plan is the correspondence between branches and is reused, not recomputed.

**Tech Stack:** Python 3.11+, PyTorch 2.x, torch_geometric, NumPy, SciPy, trimesh (new). Providers: MSMS, PDB2PQR, APBS, MDTraj. Upstream sources: GrASP (MIT), MaSIF (Apache 2.0).

---

## Specification

Implements `docs/superpowers/specs/2026-09-10-fused-masif-grasp-fingerprint-design.md`, which amends `docs/superpowers/specs/2026-09-05-grasp-surface-gat-design.md`. Read both before starting. Where this plan and the specs disagree, the specs win and the plan is wrong.

## Execution context

All implementation happens in the existing worktree:

```
/Users/sashwathselvakumar/Documents/Biohub/antigenify-gat   branch feat/grasp-surface-gat
```

Every path in this plan is relative to that directory. The plan and spec documents live in the main checkout at `/Users/sashwathselvakumar/Documents/Antigenify-SE(3)` and are not edited here.

Run tests with `python -m pytest` from the worktree root. Unit tests must pass on CPU with no provider binaries present. Tests that require MSMS, APBS, PDB2PQR or MDTraj must fail loudly when a provider is explicitly requested and unavailable, never skip silently. Training runs on the cluster; nothing in this plan requires a GPU to test.

## Global constraints

Carried forward from the specs. These are not restated in every task, but they apply to every task.

- Do not modify `src/antigenify_surface/grasp_core.py`. Its contents are governed by the GrASP source-retention audit in `reports/grasp-reuse.json`. Changing it invalidates the audit.
- Do not modify the vendored SE(3) snapshot.
- Never copy or adapt dMaSIF source. It is CC BY-NC-ND and cannot be redistributed in adapted form. MaSIF is Apache 2.0 and may be adapted with attribution.
- Fit all continuous-feature normalization on the training split only.
- Validity and corruption are distinct concepts. A channel can be invalid (never observed) or corrupted (deliberately hidden). Never conflate them.
- Empty or fully invalid surfaces are errors, not zero fingerprints.
- No result from descriptor regression may be described as evidence of expression, MHC presentation, or immunogenicity.
- Record platform, device, and package versions with every recorded run.

## Known correction to the specification

Specification §5.1 lists five "per-vertex" MaSIF input channels. This is imprecise and the plan corrects it. Verified against `masif/source/masif_modules/read_data_from_surface.py:274-304`:

- Shape index, electrostatic potential, hydrophobicity, and hydrogen-bond donor/acceptor are genuinely per-vertex.
- **Distance-dependent curvature (DDC) is patch-relative.** It is computed for each (patch, member vertex) pair against the mean normal within 2.5 Angstrom of that patch's centre (Yin et al., PNAS 2009). The same vertex has different DDC values in different patches.

Consequently the MaSIF feature tensor is `[patches, max_patch_size, 5]`, not `[V, 5]`. Task 6 implements this. Raise this with the user if it affects any downstream assumption.

## File map

**Created:**

| Path | Responsibility |
|---|---|
| `src/antigenify_surface/preparation/reconciliation.py` | Classify provider atoms into the four outcomes of spec §4.1 |
| `src/antigenify_surface/descriptors/regularize.py` | Mesh regularization and its provenance record |
| `src/antigenify_surface/masif/__init__.py` | MaSIF branch package marker |
| `src/antigenify_surface/masif/curvature.py` | Principal curvatures and shape index from existing H/K |
| `src/antigenify_surface/masif/geodesic.py` | Geodesic patch extraction, polar coordinates |
| `src/antigenify_surface/masif/features.py` | DDC and the 5-channel patch feature tensor |
| `src/antigenify_surface/masif/layers.py` | Rotation-invariant geodesic convolution |
| `src/antigenify_surface/masif/branch.py` | MaSIF branch module and pooling |
| `src/antigenify_surface/patch_masking.py` | Spatially contiguous masking across both branches |
| `NOTICE` | Apache 2.0 attribution and record of modifications |
| `tests/test_reconciliation.py`, `tests/test_regularize.py`, `tests/test_masif_curvature.py`, `tests/test_geodesic.py`, `tests/test_masif_features.py`, `tests/test_masif_layers.py`, `tests/test_masif_branch.py`, `tests/test_fusion.py`, `tests/test_patch_masking.py` | Tests for the above |

**Modified:**

| Path | Change |
|---|---|
| `src/antigenify_surface/preparation/chemistry.py:214-230, 276-300` | Delegate to `reconciliation.py`; emit real provenance counters |
| `src/antigenify_surface/descriptors/mesh.py` | Call regularization before `_validated_mesh` |
| `src/antigenify_surface/encoder.py` | Add MaSIF branch and late fusion |
| `src/antigenify_surface/schema.py` | Bump schema version; add reconstructed-atom channel |
| `src/antigenify_surface/export.py` | Export MaSIF outputs and fused fingerprint |
| `pyproject.toml` | Add `trimesh` dependency |

---

## Task 0: Land the in-flight corpus work

The worktree has uncommitted Task 10 work (`src/antigenify_surface/data/`, `tests/test_corpus.py`, `tests/test_data.py`, `scripts/`, `docs/training.md`, `reports/corpus-pilot/`, `data/`). It must be committed before this plan begins, so that later diffs are readable.

- [ ] **Step 1: Inspect what is uncommitted**

```bash
cd /Users/sashwathselvakumar/Documents/Biohub/antigenify-gat
git status --short
```

Expected: the untracked paths listed above and no others.

- [ ] **Step 2: Confirm the existing suite passes before changing anything**

```bash
python -m pytest -q
```

Expected: PASS. If it fails, stop and report the failure. Do not start this plan on a red suite.

- [ ] **Step 3: Check that generated data is excluded from Git**

```bash
cat .gitignore
```

`data/` holds generated graphs and caches and must be ignored. `reports/` holds evidence and must be committed. If `data/` is not ignored, add it:

```bash
printf 'data/\n' >> .gitignore
```

- [ ] **Step 4: Commit**

```bash
git add .gitignore src/antigenify_surface/data tests/test_corpus.py tests/test_data.py scripts docs/training.md reports/corpus-pilot
git commit -m "$(cat <<'EOF'
feat: assemble corpus manifests, clustered splits and train-only normalization

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 1: Diagnose the real provider chemistry rejections

Specification §4.1 names the outcomes, but the exact provider atom names driving them must be read from evidence, not guessed. Two observed rejection messages mention a residue name of `TER`, which is not a biological residue and needs explaining first.

**Completed 2026-09-10 (commit `34b2db9`). Findings, which changed Task 2:**

- `TER` genuinely occupies the residue-name column of PDB2PQR `ATOM` records — the CHARMM terminal-patch label, emitted at both chain ends. **The parser is correct; there is no parsing bug.**
- **Zero terminal-alias cases exist.** The `OT2` rejections are rebuilt atoms: the deposited C-terminal residues carry no `OXT`, so PDB2PQR adds the second carboxylate oxygen. Verified directly against `1ENH_A` residue 56 (ILE), whose source heavy atoms are N, CA, C, O, CB, CG1, CG2, CD1 and no OXT.
- The one genuine rename in the data, `OT1` to source `O`, is already resolved by the existing exact-coordinate fallback and never reaches a rejection.
- Final classification over 18 structures: 6 rebuilt heavy atom, 2 source hydrogen replaced, 0 terminal alias, 0 genuine heavy-atom loss, 0 parser bug.

Task 2 therefore implements **three** outcomes and **no alias table**, since such a table would be unreachable code.

**Files:**
- Create: `scripts/diagnose_reconciliation.py`
- Read: `reports/corpus-pilot/eligibility.json`

- [ ] **Step 1: Write the diagnostic script**

Create `scripts/diagnose_reconciliation.py`:

```python
"""Report the provider atom records behind each chemistry rejection."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def main(report: Path) -> int:
    records = json.loads(report.read_text())
    reasons: Counter[str] = Counter()
    for record in records:
        status = record.get("provider_status") or {}
        if status.get("graph_eligible"):
            continue
        if status.get("stage") != "chemistry":
            continue
        message = str(record.get("reason", ""))
        reasons[message] += 1
        print(f"{record.get('accession')}_{record.get('chain')}: {message}")
    print("\n--- counts ---")
    for message, count in reasons.most_common():
        print(f"{count:3d}  {message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
```

- [ ] **Step 2: Run it**

```bash
python scripts/diagnose_reconciliation.py reports/corpus-pilot/eligibility.json
```

Expected: one line per chemistry rejection, then a count summary. Roughly 8 rejections across `GLU CG`, `GLU CD`, `LYS CD`, `TER OT2`, `TER N`, and two dropped-hydrogen cases.

- [ ] **Step 3: Inspect one failing structure's provider output directly**

Pick an accession from Step 2 that failed with `TER`, then read its PQR:

```bash
grep -nE "^(ATOM|HETATM)" data/corpus-pilot/work/<ACCESSION>_<CHAIN>/*.pqr | grep -i "TER\|OXT\|OT1\|OT2" | head -20
```

Record what the residue and atom name columns actually contain. If `TER` appears in the residue-name column of an `ATOM` record, the PQR parser at `src/antigenify_surface/preparation/chemistry.py:305` is mis-slicing fixed-width columns, which is a **parser bug and not an alias case**. Note which it is; Task 2 depends on the answer.

- [ ] **Step 4: Write the findings down**

Create `reports/reconciliation-diagnosis.md` containing, for each distinct rejection message: the accession, the raw provider record line, and a one-line classification into exactly one of the four spec §4.1 outcomes, or "parser bug".

- [ ] **Step 5: Commit**

```bash
git add scripts/diagnose_reconciliation.py reports/reconciliation-diagnosis.md
git commit -m "$(cat <<'EOF'
chore: record evidence behind provider chemistry rejections

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Classify provider atoms into three outcomes

**Files:**
- Create: `src/antigenify_surface/preparation/reconciliation.py`
- Create: `tests/test_reconciliation.py`
- Modify: `src/antigenify_surface/preparation/chemistry.py:214-230` and `:276-300`

- [ ] **Step 1: Write the failing test**

Create `tests/test_reconciliation.py`:

```python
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


def test_unmatched_heavy_atom_is_reconstructed():
    outcome, index = classify_provider_atom(
        provider=source("CG", xyz=(5.0, 5.0, 5.0)),
        candidates=[source("CA")],
        candidate_indices=[0],
    )
    assert outcome is Outcome.RECONSTRUCTED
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


def test_dropped_hydrogen_is_accepted_when_protonating():
    assert classify_dropped_atom(source("HG", element="H"), protonated=True) is Outcome.HYDROGEN_REPLACED


def test_dropped_heavy_atom_is_rejected():
    with pytest.raises(RuntimeError, match="heavy atom"):
        classify_dropped_atom(source("CB"), protonated=True)
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python -m pytest tests/test_reconciliation.py -q
```

Expected: FAIL, `ModuleNotFoundError: No module named 'antigenify_surface.preparation.reconciliation'`.

- [ ] **Step 3: Implement the classifier**

Create `src/antigenify_surface/preparation/reconciliation.py`:

```python
"""Classify prepared-structure provider atoms against their source records."""

from __future__ import annotations

import enum
from typing import Any

import numpy as np

COORDINATE_TOLERANCE_ANGSTROM = 1e-3


class Outcome(enum.Enum):
    RETAINED = "retained_input_atom"
    RECONSTRUCTED = "provider_reconstructed_heavy_atom"
    ADDED_HYDROGEN = "provider_added_hydrogen"
    HYDROGEN_REPLACED = "source_hydrogen_replaced"


def _is_hydrogen(record: dict[str, Any]) -> bool:
    return str(record.get("element", "")).strip().upper() == "H"


def classify_provider_atom(
    provider: dict[str, Any],
    candidates: list[dict[str, Any]],
    candidate_indices: list[int],
) -> tuple[Outcome, int | None]:
    """Return the outcome for one provider atom and the source index it maps to."""

    if len(candidates) != len(candidate_indices):
        raise ValueError("candidates and candidate_indices must have equal length")

    provider_is_hydrogen = _is_hydrogen(provider)
    same_kind = [
        (index, candidate)
        for index, candidate in zip(candidate_indices, candidates, strict=True)
        if _is_hydrogen(candidate) == provider_is_hydrogen
    ]

    name = provider["atom_name"]
    exact = [index for index, candidate in same_kind if candidate["atom_name"] == name]
    if len(exact) > 1:
        raise RuntimeError(f"provider atom name mapping is ambiguous: {name}")
    if len(exact) == 1:
        return Outcome.RETAINED, exact[0]

    # A provider rename that does not move the atom (C-terminal O to OT1) is
    # resolved here by position. No name-alias table is needed; see spec 4.1.
    coordinate = np.asarray(provider["xyz_angstrom"], dtype=np.float64)
    matches = [
        index
        for index, candidate in same_kind
        if np.allclose(
            np.asarray(candidate["xyz_angstrom"], dtype=np.float64),
            coordinate,
            rtol=0,
            atol=COORDINATE_TOLERANCE_ANGSTROM,
        )
    ]
    if len(matches) > 1:
        raise RuntimeError(f"provider coordinate mapping is ambiguous: {name}")
    if len(matches) == 1:
        return Outcome.RETAINED, matches[0]

    if provider_is_hydrogen:
        return Outcome.ADDED_HYDROGEN, None
    return Outcome.RECONSTRUCTED, None


def classify_dropped_atom(source: dict[str, Any], *, protonated: bool) -> Outcome:
    """Return the outcome for a source atom the provider did not emit."""

    if _is_hydrogen(source) and protonated:
        return Outcome.HYDROGEN_REPLACED
    raise RuntimeError(
        f"provider dropped input heavy atom: {source.get('atom_name')!r}"
    )


__all__ = ["Outcome", "classify_dropped_atom", "classify_provider_atom"]
```

- [ ] **Step 4: Run the test to verify it passes**

```bash
python -m pytest tests/test_reconciliation.py -q
```

Expected: PASS, 5 passed.

- [ ] **Step 5: Wire the classifier into `chemistry.py`**

In `src/antigenify_surface/preparation/chemistry.py`, replace the branch at lines 214-230 (the `elif not provider_is_hydrogen:` block through the `mapping_method = "chain/residue/insertion/exact-coordinate rename"` line) with a call to `classify_provider_atom`, mapping `Outcome` to the existing `origin` string. A reconstructed atom sets `origin = Outcome.RECONSTRUCTED.value` and leaves `source_atom = None`.

Then replace the dropped-atom rejection at lines 276-280 with:

```python
    source_atom_indices = set(range(len(source_records)))
    dropped = sorted(source_atom_indices - used_source)
    replaced_hydrogens = 0
    for index in dropped:
        outcome = classify_dropped_atom(source_records[index], protonated=True)
        if outcome is Outcome.HYDROGEN_REPLACED:
            replaced_hydrogens += 1
```

`classify_dropped_atom` raises on a dropped heavy atom, preserving the rejection.

Finally, replace the hardcoded provenance counters at lines 297-298 with real ones:

```python
            "added_heavy_atoms": sum(
                record["origin"] == Outcome.RECONSTRUCTED.value for record in mapped
            ),
            "dropped_protein_atoms": replaced_hydrogens,
```

- [ ] **Step 6: Run the full suite**

```bash
python -m pytest -q
```

Expected: PASS. `tests/test_legacy_features.py` exercises this code path; if it fails, the mapping from `Outcome` to `origin` strings is wrong.

- [ ] **Step 7: Commit**

```bash
git add src/antigenify_surface/preparation/reconciliation.py src/antigenify_surface/preparation/chemistry.py tests/test_reconciliation.py
git commit -m "$(cat <<'EOF'
fix: classify provider chemistry outcomes instead of rejecting repairs

Rebuilt side chains and replaced hydrogens are legitimate provider
behaviour. Only genuine heavy-atom loss now rejects.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: Mask descriptor targets on reconstructed atoms

Specification §4.1 requires that provider-invented coordinates never serve as regression targets.

**Files:**
- Modify: `src/antigenify_surface/descriptors/bundle.py`
- Modify: `tests/test_descriptor_bundle.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_descriptor_bundle.py`:

```python
def test_reconstructed_atoms_have_invalid_targets():
    from antigenify_surface.descriptors.bundle import apply_reconstructed_mask
    import numpy as np

    valid = np.ones((3, 5), dtype=bool)
    reconstructed = np.array([False, True, False])
    masked = apply_reconstructed_mask(valid, reconstructed)

    assert masked[0].all()
    assert not masked[1].any()
    assert masked[2].all()
    assert valid.all(), "input must not be mutated"
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python -m pytest tests/test_descriptor_bundle.py::test_reconstructed_atoms_have_invalid_targets -q
```

Expected: FAIL, `ImportError: cannot import name 'apply_reconstructed_mask'`.

- [ ] **Step 3: Implement it**

Add to `src/antigenify_surface/descriptors/bundle.py`:

```python
def apply_reconstructed_mask(valid, reconstructed):
    """Return *valid* with every target of a reconstructed atom set False."""

    valid = np.asarray(valid, dtype=bool)
    reconstructed = np.asarray(reconstructed, dtype=bool)
    if valid.ndim != 2:
        raise ValueError("valid must have shape (atoms, targets)")
    if reconstructed.shape != (valid.shape[0],):
        raise ValueError("reconstructed must have one entry per atom")
    return valid & ~reconstructed[:, None]
```

Add `"apply_reconstructed_mask"` to `__all__`. Then call it inside `compute_descriptors` immediately before `validate_targets`, deriving `reconstructed` from the `origin` field of each atom record.

- [ ] **Step 4: Run the test to verify it passes**

```bash
python -m pytest tests/test_descriptor_bundle.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/descriptors/bundle.py tests/test_descriptor_bundle.py
git commit -m "$(cat <<'EOF'
fix: exclude provider-reconstructed atoms from descriptor targets

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Mesh regularization

Specification §4.2. MSMS emits degenerate and duplicated triangles; six pilot structures fail on this. Regularization is also a prerequisite for geodesic patches.

**Files:**
- Create: `src/antigenify_surface/descriptors/regularize.py`
- Create: `tests/test_regularize.py`
- Modify: `pyproject.toml`
- Modify: `src/antigenify_surface/descriptors/mesh.py`

- [ ] **Step 1: Add the dependency**

In `pyproject.toml`, add `"trimesh>=4.0"` to `[project].dependencies`.

```bash
python -m pip install "trimesh>=4.0"
python -c "import trimesh; print(trimesh.__version__)"
```

Expected: a version at or above 4.0.

- [ ] **Step 2: Write the failing test**

Create `tests/test_regularize.py`:

```python
import numpy as np
import pytest

from antigenify_surface.descriptors.regularize import regularize_mesh


def icosahedron():
    import trimesh

    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def test_clean_mesh_is_preserved():
    vertices, faces = icosahedron()
    out_v, out_f, provenance = regularize_mesh(vertices, faces)

    assert len(out_v) == len(vertices)
    assert len(out_f) == len(faces)
    assert provenance["removed_degenerate_faces"] == 0
    assert provenance["max_vertex_displacement_angstrom"] == pytest.approx(0.0, abs=1e-12)


def test_degenerate_face_is_removed():
    vertices, faces = icosahedron()
    duplicated = np.vstack([faces, [[0, 0, 1]]])

    out_v, out_f, provenance = regularize_mesh(vertices, duplicated)

    assert provenance["removed_degenerate_faces"] >= 1
    assert not np.any(
        (out_f[:, 0] == out_f[:, 1]) | (out_f[:, 1] == out_f[:, 2]) | (out_f[:, 2] == out_f[:, 0])
    )


def test_duplicate_vertices_are_merged():
    vertices, faces = icosahedron()
    padded = np.vstack([vertices, vertices[:1]])

    out_v, out_f, provenance = regularize_mesh(padded, faces)

    assert len(out_v) == len(vertices)
    assert provenance["removed_vertices"] == 1


def test_regularized_sphere_preserves_curvature():
    from antigenify_surface.descriptors.mesh import mesh_descriptors

    vertices, faces = icosahedron()
    out_v, out_f, _ = regularize_mesh(vertices, faces)
    curvature, areas = mesh_descriptors(out_v, out_f)

    total_gaussian = float(np.sum(curvature[:, 1] * areas))
    assert total_gaussian == pytest.approx(4.0 * np.pi, rel=1e-3)
    assert np.abs(np.abs(curvature[:, 0]) - 1.0).max() < 0.05
```

- [ ] **Step 3: Run it to verify it fails**

```bash
python -m pytest tests/test_regularize.py -q
```

Expected: FAIL, `ModuleNotFoundError: No module named 'antigenify_surface.descriptors.regularize'`.

- [ ] **Step 4: Implement it**

Create `src/antigenify_surface/descriptors/regularize.py`:

```python
"""Regularize MSMS surface meshes into validated manifolds."""

from __future__ import annotations

from typing import Any

import numpy as np
import trimesh
from numpy.typing import NDArray

MERGE_TOLERANCE_ANGSTROM = 1e-3


def regularize_mesh(
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
) -> tuple[NDArray[np.float64], NDArray[np.int64], dict[str, Any]]:
    """Return a cleaned mesh and a provenance record describing what changed."""

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (V, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if not np.isfinite(vertices).all():
        raise ValueError("mesh vertices must be finite")

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=3)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()

    out_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    out_faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(out_vertices) < 4 or len(out_faces) < 4:
        raise ValueError("mesh regularization removed too much geometry")
    if not mesh.is_watertight:
        raise ValueError("regularized mesh is not closed")
    if not mesh.is_winding_consistent:
        raise ValueError("regularized mesh does not have a consistent orientation")

    tree = trimesh.proximity.ProximityQuery(mesh)
    displacement = float(np.abs(tree.signed_distance(vertices)).max()) if len(vertices) else 0.0

    provenance = {
        "input_vertices": int(len(vertices)),
        "input_faces": int(len(faces)),
        "output_vertices": int(len(out_vertices)),
        "output_faces": int(len(out_faces)),
        "removed_vertices": int(len(vertices) - len(out_vertices)),
        "removed_degenerate_faces": int(len(faces) - len(out_faces)),
        "max_vertex_displacement_angstrom": displacement,
        "surface_area_angstrom2": float(mesh.area),
        "merge_tolerance_angstrom": MERGE_TOLERANCE_ANGSTROM,
        "trimesh_version": trimesh.__version__,
    }
    return out_vertices, out_faces, provenance


__all__ = ["regularize_mesh"]
```

- [ ] **Step 5: Run the tests to verify they pass**

```bash
python -m pytest tests/test_regularize.py -q
```

Expected: PASS, 4 passed. If `test_regularized_sphere_preserves_curvature` fails on the mean-curvature assertion, the outward-normal convention differs between `fix_normals()` and `mesh_descriptors`; compare signs before changing the tolerance.

- [ ] **Step 6: Call regularization from the descriptor path**

In `src/antigenify_surface/descriptors/mesh.py`, import `regularize_mesh` and call it at the start of `mesh_descriptors`, before `_validated_mesh`. Return the provenance dict alongside the existing outputs, and thread it into the descriptor cache metadata written by `bundle.save_cache` so §10 can audit it.

- [ ] **Step 7: Run the full suite and commit**

```bash
python -m pytest -q
git add pyproject.toml src/antigenify_surface/descriptors/regularize.py src/antigenify_surface/descriptors/mesh.py tests/test_regularize.py
git commit -m "$(cat <<'EOF'
feat: regularize MSMS meshes before curvature computation

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: Re-run the corpus and verify the gate

Specification §4.3. The eligible count after Tasks 2-4 is an empirical result. Do not weaken any check to reach the gate.

- [ ] **Step 1: Re-run the pilot**

```bash
python scripts/freeze_corpus.py 2>&1 | tee reports/corpus-pilot/rerun.log
```

- [ ] **Step 2: Read the outcome**

```bash
python -c "
import json
d = json.load(open('reports/corpus-pilot/release.json'))
print('eligible:', d['eligible_count'])
print('groups:', d['connected_group_count'])
print('benchmark_eligible:', d['benchmark_eligible'])
print('reason:', d.get('reason'))
"
```

Expected: `eligible` well above 2. The gate requires `connected_group_count >= 10`.

- [ ] **Step 3: If the gate is not met, expand the accession list**

Add more candidate accessions to the corpus configuration and re-run Step 1. Do **not** relax `_validated_mesh` preconditions, the reconciliation rules, or the identity threshold. If a new failure category appears, diagnose it with `scripts/diagnose_reconciliation.py` and report before proceeding.

- [ ] **Step 4: Commit the evidence**

```bash
git add reports/corpus-pilot
git commit -m "$(cat <<'EOF'
chore: record corpus release after reconciliation and mesh fixes

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: Principal curvatures and shape index

Specification §5.1. Derived from the existing signed mean and Gaussian curvature. Formula verified against `masif/source/masif_modules/read_data_from_surface.py:46-47`.

**Files:**
- Create: `src/antigenify_surface/masif/__init__.py`, `src/antigenify_surface/masif/curvature.py`
- Create: `tests/test_masif_curvature.py`
- Create: `NOTICE`

- [ ] **Step 1: Write the failing test**

Create `tests/test_masif_curvature.py`:

```python
import numpy as np
import pytest

from antigenify_surface.masif.curvature import principal_curvatures, shape_index


def test_sphere_is_umbilic():
    radius = 2.0
    mean = np.full(4, 1.0 / radius)
    gaussian = np.full(4, 1.0 / radius**2)
    k = principal_curvatures(np.column_stack((mean, gaussian)))

    assert k[:, 0] == pytest.approx(1.0 / radius)
    assert k[:, 1] == pytest.approx(1.0 / radius)


def test_sphere_shape_index_is_unit_magnitude():
    radius = 2.0
    curvature = np.column_stack((np.full(4, 1.0 / radius), np.full(4, 1.0 / radius**2)))
    si = shape_index(curvature)

    assert np.abs(np.abs(si) - 1.0).max() < 1e-9
    assert len(set(np.sign(si))) == 1


def test_saddle_shape_index_is_zero():
    # k1 = +1, k2 = -1 gives H = 0, K = -1 and a symmetric saddle.
    curvature = np.array([[0.0, -1.0]])
    assert shape_index(curvature)[0] == pytest.approx(0.0)


def test_cylinder_shape_index_is_half():
    # k1 = 1, k2 = 0 gives H = 0.5, K = 0 and si = 0.5.
    curvature = np.array([[0.5, 0.0]])
    assert shape_index(curvature)[0] == pytest.approx(0.5)


def test_unrealizable_curvature_is_rejected():
    with pytest.raises(ValueError, match="realizable"):
        principal_curvatures(np.array([[0.0, 1.0]]))


def test_shape_index_is_bounded():
    rng = np.random.default_rng(0)
    mean = rng.normal(size=256)
    gaussian = mean**2 - rng.random(256)
    si = shape_index(np.column_stack((mean, gaussian)))

    assert np.isfinite(si).all()
    assert si.min() >= -1.0 - 1e-12
    assert si.max() <= 1.0 + 1e-12
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python -m pytest tests/test_masif_curvature.py -q
```

Expected: FAIL, `ModuleNotFoundError: No module named 'antigenify_surface.masif'`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/masif/__init__.py` containing only a docstring:

```python
"""MaSIF-derived geodesic surface branch (adapted from LPDI-EPFL/masif, Apache 2.0)."""
```

Create `src/antigenify_surface/masif/curvature.py`:

```python
"""Principal curvatures and shape index.

Shape index follows Koenderink and van Doorn (1992) as implemented in MaSIF
(LPDI-EPFL/masif, Apache 2.0), source/masif_modules/read_data_from_surface.py:46-47.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

UMBILIC_TOLERANCE = 1e-12


def principal_curvatures(curvature: NDArray[np.floating]) -> NDArray[np.float64]:
    """Return k1 >= k2 from signed mean and Gaussian curvature columns."""

    curvature = np.asarray(curvature, dtype=np.float64)
    if curvature.ndim != 2 or curvature.shape[1] != 2:
        raise ValueError("curvature must have shape (V, 2) of mean and Gaussian columns")
    if not np.isfinite(curvature).all():
        raise ValueError("curvature must be finite")

    mean = curvature[:, 0]
    gaussian = curvature[:, 1]
    discriminant = mean * mean - gaussian
    if np.any(discriminant < -1e-9):
        raise ValueError("mean/Gaussian curvature pair is not realizable")

    root = np.sqrt(np.clip(discriminant, 0.0, None))
    return np.column_stack((mean + root, mean - root))


def shape_index(curvature: NDArray[np.floating]) -> NDArray[np.float64]:
    """Return the shape index in [-1, 1], one value per vertex."""

    k = principal_curvatures(curvature)
    k1 = k[:, 0]
    k2 = k[:, 1]
    spread = k1 - k2

    # At umbilic points the ratio diverges and the limit is sign(k1 + k2),
    # which is the analytic value for a spherical cap or cup.
    umbilic = spread <= UMBILIC_TOLERANCE
    si = np.empty_like(k1)
    si[umbilic] = np.sign(k1[umbilic] + k2[umbilic])
    regular = ~umbilic
    si[regular] = np.arctan(
        (k1[regular] + k2[regular]) / spread[regular]
    ) * (2.0 / np.pi)
    return si


__all__ = ["principal_curvatures", "shape_index", "UMBILIC_TOLERANCE"]
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
python -m pytest tests/test_masif_curvature.py -q
```

Expected: PASS, 6 passed.

- [ ] **Step 5: Write the attribution NOTICE**

Create `NOTICE` at the worktree root:

```
Antigenify-SE(3)

This product includes software derived from MaSIF
(https://github.com/LPDI-EPFL/masif), commit
2a370518e0d0d0b0d6f153f2f10f6630ae91f149, licensed under the
Apache License, Version 2.0.

Derived files and modifications:

  src/antigenify_surface/masif/curvature.py
    Shape index formula adapted from
    source/masif_modules/read_data_from_surface.py.
    Modified: reimplemented in NumPy from signed mean and Gaussian
    curvature rather than precomputed PyMesh vertex attributes; umbilic
    points are handled analytically rather than by floating-point
    division.

This product also includes software derived from GrASP
(https://github.com/tiwarylab/GrASP), commit
0a0125147aa8b5e8501155b7be57dcd2e887ae6e, licensed under the MIT License.
See reports/grasp-reuse.json for the source-retention audit.

dMaSIF (https://github.com/FreyrS/dMaSIF) is cited as prior work only.
No dMaSIF source is included or adapted; its CC BY-NC-ND 4.0 license
prohibits redistributing adapted material.
```

Update this file in every later task that adds a derived module.

- [ ] **Step 6: Commit**

```bash
git add src/antigenify_surface/masif tests/test_masif_curvature.py NOTICE
git commit -m "$(cat <<'EOF'
feat: derive shape index from existing surface curvature

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: Geodesic patches and polar coordinates

Specification §5.2. Dijkstra on the regularized mesh edge graph; no PyMesh or open3D.

**Files:**
- Create: `src/antigenify_surface/masif/geodesic.py`
- Create: `tests/test_geodesic.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_geodesic.py`:

```python
import numpy as np
import pytest

from antigenify_surface.masif.geodesic import geodesic_patches, vertex_normals


def grid_mesh(n=11, spacing=1.0):
    """A flat square grid in the z = 0 plane, so geodesic distance is Euclidean."""
    xs, ys = np.meshgrid(np.arange(n) * spacing, np.arange(n) * spacing, indexing="ij")
    vertices = np.column_stack((xs.ravel(), ys.ravel(), np.zeros(n * n)))
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            faces.append([a, b, d])
            faces.append([a, d, c])
    return vertices, np.asarray(faces, dtype=np.int64)


def test_rho_matches_euclidean_distance_on_a_plane():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=64)

    centre = 5 * 11 + 5
    members = patches.members[centre]
    valid = patches.mask[centre]
    exact = np.linalg.norm(vertices[members[valid]] - vertices[centre], axis=1)

    # Dijkstra on a triangulated grid overestimates straight-line distance,
    # but never underestimates it and stays close on a fine grid.
    assert np.all(patches.rho[centre][valid] >= exact - 1e-9)
    assert np.max(patches.rho[centre][valid] - exact) < 0.5


def test_rho_never_exceeds_max():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=64)

    assert patches.rho[patches.mask].max() <= 3.0 + 1e-9


def test_theta_spans_the_circle():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=64)

    centre = 5 * 11 + 5
    theta = patches.theta[centre][patches.mask[centre]]

    assert theta.min() >= 0.0
    assert theta.max() < 2.0 * np.pi
    # A symmetric neighbourhood on a plane should cover all four quadrants.
    quadrants = np.unique((theta / (np.pi / 2)).astype(int))
    assert len(quadrants) == 4


def test_centre_is_its_own_first_member_at_zero_distance():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=64)

    centre = 5 * 11 + 5
    assert patches.members[centre][0] == centre
    assert patches.rho[centre][0] == pytest.approx(0.0)


def test_patch_size_is_capped():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=100.0, max_patch_size=8)

    assert patches.members.shape[1] == 8
    assert patches.mask.sum(axis=1).max() <= 8
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python -m pytest tests/test_geodesic.py -q
```

Expected: FAIL, `ModuleNotFoundError: No module named 'antigenify_surface.masif.geodesic'`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/masif/geodesic.py`:

```python
"""Geodesic patch extraction and polar coordinates.

Adapted from MaSIF (LPDI-EPFL/masif, Apache 2.0),
source/geometry/compute_polar_coordinates.py. Modified: shortest-path
distances use scipy.sparse.csgraph rather than PyMesh, and angular
coordinates use tangent-plane projection rather than multidimensional
scaling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


@dataclass(frozen=True)
class Patches:
    """Fixed-width geodesic patches, one row per surface vertex."""

    members: NDArray[np.int64]   # [V, M] vertex indices, padded with 0
    rho: NDArray[np.float64]     # [V, M] geodesic distance, padded with 0
    theta: NDArray[np.float64]   # [V, M] angle in [0, 2*pi), padded with 0
    mask: NDArray[np.bool_]      # [V, M] True where the slot is a real member
    max_rho: float


def vertex_normals(
    vertices: NDArray[np.floating], faces: NDArray[np.integer]
) -> NDArray[np.float64]:
    """Return area-weighted outward unit vertex normals."""

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    triangles = vertices[faces]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normals = np.zeros_like(vertices)
    np.add.at(normals, faces.ravel(), np.repeat(cross, 3, axis=0))
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= 0):
        raise ValueError("mesh has an undefined vertex normal")
    return normals / lengths[:, None]


def _edge_graph(
    vertices: NDArray[np.float64], faces: NDArray[np.int64]
) -> coo_matrix:
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    if np.any(lengths <= 0):
        raise ValueError("mesh contains a zero-length edge")
    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    cols = np.concatenate((edges[:, 1], edges[:, 0]))
    data = np.concatenate((lengths, lengths))
    n = len(vertices)
    return coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()


def _tangent_frame(normal: NDArray[np.float64]) -> tuple[NDArray, NDArray]:
    """Return two orthonormal vectors spanning the plane orthogonal to *normal*."""

    # Choose the least-aligned axis so the cross product is well conditioned.
    axis = np.zeros(3)
    axis[int(np.argmin(np.abs(normal)))] = 1.0
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    return u, v


def geodesic_patches(
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    normals: NDArray[np.floating],
    max_rho: float,
    max_patch_size: int,
) -> Patches:
    """Extract one geodesic patch per vertex with polar coordinates."""

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    normals = np.asarray(normals, dtype=np.float64)
    if not np.isfinite(max_rho) or max_rho <= 0:
        raise ValueError("max_rho must be positive and finite")
    if max_patch_size < 1:
        raise ValueError("max_patch_size must be at least one")
    if normals.shape != vertices.shape:
        raise ValueError("normals must have one entry per vertex")

    n = len(vertices)
    graph = _edge_graph(vertices, faces)
    distances = dijkstra(graph, directed=False, limit=max_rho)

    members = np.zeros((n, max_patch_size), dtype=np.int64)
    rho = np.zeros((n, max_patch_size), dtype=np.float64)
    theta = np.zeros((n, max_patch_size), dtype=np.float64)
    mask = np.zeros((n, max_patch_size), dtype=bool)

    for centre in range(n):
        row = distances[centre]
        reachable = np.nonzero(np.isfinite(row))[0]
        # Sort by distance so truncation keeps the nearest members.
        reachable = reachable[np.argsort(row[reachable], kind="stable")]
        keep = reachable[:max_patch_size]

        u, v = _tangent_frame(normals[centre])
        offsets = vertices[keep] - vertices[centre]
        angles = np.arctan2(offsets @ v, offsets @ u) % (2.0 * np.pi)

        count = len(keep)
        members[centre, :count] = keep
        rho[centre, :count] = row[keep]
        theta[centre, :count] = angles
        mask[centre, :count] = True

    return Patches(members=members, rho=rho, theta=theta, mask=mask, max_rho=float(max_rho))


__all__ = ["Patches", "geodesic_patches", "vertex_normals"]
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
python -m pytest tests/test_geodesic.py -q
```

Expected: PASS, 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/masif/geodesic.py tests/test_geodesic.py NOTICE
git commit -m "$(cat <<'EOF'
feat: extract geodesic patches with polar coordinates

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

Add a `geodesic.py` entry to `NOTICE` before committing.

---

## Task 8: Distance-dependent curvature and the patch feature tensor

Specification §5.1, corrected: DDC is patch-relative. Algorithm verified against `masif/source/masif_modules/read_data_from_surface.py:274-304`, which implements Yin et al., PNAS 2009.

**Files:**
- Create: `src/antigenify_surface/masif/features.py`
- Create: `tests/test_masif_features.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_masif_features.py`:

```python
import numpy as np
import pytest

from antigenify_surface.masif.features import patch_features
from antigenify_surface.masif.geodesic import geodesic_patches, vertex_normals
from tests.test_geodesic import grid_mesh


def test_flat_plane_has_zero_ddc():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=64)

    n = len(vertices)
    features = patch_features(
        patches=patches,
        vertices=vertices,
        normals=normals,
        shape_index=np.zeros(n),
        potential=np.zeros(n),
        hydrophobicity=np.zeros(n),
        hbond=np.zeros(n),
    )

    ddc = features[..., 1]
    assert np.abs(ddc[patches.mask]).max() < 1e-9


def test_feature_channel_order_matches_masif():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=16)

    n = len(vertices)
    features = patch_features(
        patches=patches,
        vertices=vertices,
        normals=normals,
        shape_index=np.full(n, 0.1),
        potential=np.full(n, 0.3),
        hydrophobicity=np.full(n, 0.4),
        hbond=np.full(n, 0.2),
    )

    valid = patches.mask
    assert features[..., 0][valid] == pytest.approx(0.1)
    assert features[..., 2][valid] == pytest.approx(0.2)
    assert features[..., 3][valid] == pytest.approx(0.3)
    assert features[..., 4][valid] == pytest.approx(0.4)


def test_padded_slots_are_zero():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=1.5, max_patch_size=64)

    n = len(vertices)
    features = patch_features(
        patches=patches,
        vertices=vertices,
        normals=normals,
        shape_index=np.full(n, 0.7),
        potential=np.full(n, 0.7),
        hydrophobicity=np.full(n, 0.7),
        hbond=np.full(n, 0.7),
    )

    assert np.abs(features[~patches.mask]).max() == 0.0


def test_ddc_is_clipped_to_the_masif_range():
    vertices, faces = grid_mesh()
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=3.0, max_patch_size=64)

    n = len(vertices)
    features = patch_features(
        patches=patches,
        vertices=vertices,
        normals=normals,
        shape_index=np.zeros(n),
        potential=np.zeros(n),
        hydrophobicity=np.zeros(n),
        hbond=np.zeros(n),
    )

    assert np.abs(features[..., 1]).max() <= 0.7
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python -m pytest tests/test_masif_features.py -q
```

Expected: FAIL, `ModuleNotFoundError: No module named 'antigenify_surface.masif.features'`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/masif/features.py`:

```python
"""Patch-relative MaSIF input features.

Distance-dependent curvature follows Yin et al., PNAS 2009, as implemented in
MaSIF (LPDI-EPFL/masif, Apache 2.0),
source/masif_modules/read_data_from_surface.py:274-304. Modified: vectorized
over all patches, and the centre mean normal is computed from the padded
patch representation rather than a ragged neighbour list.

Channel order is fixed by upstream and must not be reordered:
    0 shape index
    1 distance-dependent curvature
    2 hydrogen-bond donor/acceptor
    3 electrostatic potential
    4 hydrophobicity
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .geodesic import Patches

CENTRE_NORMAL_RADIUS_ANGSTROM = 2.5
DDC_CLIP = 0.7
N_CHANNELS = 5


def _centre_mean_normals(patches: Patches, normals: NDArray[np.float64]) -> NDArray[np.float64]:
    """Mean normal within CENTRE_NORMAL_RADIUS_ANGSTROM of each patch centre."""

    near = patches.mask & (patches.rho <= CENTRE_NORMAL_RADIUS_ANGSTROM)
    member_normals = normals[patches.members]
    summed = np.einsum("pmc,pm->pc", member_normals, near.astype(np.float64))
    lengths = np.linalg.norm(summed, axis=1)
    if np.any(lengths <= 0):
        raise ValueError("patch centre mean normal is undefined")
    return summed / lengths[:, None]


def distance_dependent_curvature(
    patches: Patches,
    vertices: NDArray[np.floating],
    normals: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Return signed DDC per (patch, member), zero in padded slots."""

    vertices = np.asarray(vertices, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)

    centres = np.arange(len(patches.members))
    r_centre = vertices[centres][:, None, :]
    n_centre = _centre_mean_normals(patches, normals)[:, None, :]

    r = vertices[patches.members]
    n = normals[patches.members]

    dij = np.linalg.norm(r - r_centre, axis=2)
    # Sign from the step function of Yin et al.: whether the offset surface
    # point moves away from or toward the patch centre's offset point.
    sf = np.linalg.norm((r + n) - (n_centre + r_centre), axis=2) - dij
    sign = np.sign(sf)

    safe = np.where(dij == 0.0, 1e-8, dij)
    kij = sign * (np.linalg.norm(n - n_centre, axis=2) / safe)

    # Upstream discards out-of-range curvature rather than clamping it.
    kij = np.where(np.abs(kij) > DDC_CLIP, 0.0, kij)
    return np.where(patches.mask, kij, 0.0)


def patch_features(
    patches: Patches,
    vertices: NDArray[np.floating],
    normals: NDArray[np.floating],
    shape_index: NDArray[np.floating],
    potential: NDArray[np.floating],
    hydrophobicity: NDArray[np.floating],
    hbond: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Return the [patches, members, 5] MaSIF input tensor."""

    per_vertex = {
        "shape_index": np.asarray(shape_index, dtype=np.float64),
        "potential": np.asarray(potential, dtype=np.float64),
        "hydrophobicity": np.asarray(hydrophobicity, dtype=np.float64),
        "hbond": np.asarray(hbond, dtype=np.float64),
    }
    n_vertices = len(vertices)
    for name, values in per_vertex.items():
        if values.shape != (n_vertices,):
            raise ValueError(f"{name} must have one value per vertex")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must be finite")

    shape = (*patches.members.shape, N_CHANNELS)
    features = np.zeros(shape, dtype=np.float64)
    features[..., 0] = per_vertex["shape_index"][patches.members]
    features[..., 1] = distance_dependent_curvature(patches, vertices, normals)
    features[..., 2] = per_vertex["hbond"][patches.members]
    features[..., 3] = per_vertex["potential"][patches.members]
    features[..., 4] = per_vertex["hydrophobicity"][patches.members]
    return np.where(patches.mask[..., None], features, 0.0)


__all__ = [
    "CENTRE_NORMAL_RADIUS_ANGSTROM",
    "DDC_CLIP",
    "N_CHANNELS",
    "distance_dependent_curvature",
    "patch_features",
]
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
python -m pytest tests/test_masif_features.py -q
```

Expected: PASS, 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/masif/features.py tests/test_masif_features.py NOTICE
git commit -m "$(cat <<'EOF'
feat: compute patch-relative MaSIF input features

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

Add a `features.py` entry to `NOTICE` before committing.

---

## Task 9: Rotation-invariant geodesic convolution

Specification §5.2: 16 angular by 5 radial Gaussian bins, rotation invariance by max over 16 rotations.

**Files:**
- Create: `src/antigenify_surface/masif/layers.py`
- Create: `tests/test_masif_layers.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_masif_layers.py`:

```python
import torch

from antigenify_surface.masif.layers import GeodesicConv


def sample_patch(seed=0, patches=3, members=32, channels=5):
    generator = torch.Generator().manual_seed(seed)
    features = torch.rand(patches, members, channels, generator=generator)
    rho = torch.rand(patches, members, generator=generator) * 9.0
    theta = torch.rand(patches, members, generator=generator) * 2 * torch.pi
    mask = torch.ones(patches, members, dtype=torch.bool)
    return features, rho, theta, mask


def test_output_shape():
    layer = GeodesicConv(in_channels=5, out_channels=80)
    features, rho, theta, mask = sample_patch()

    assert layer(features, rho, theta, mask).shape == (3, 80)


def test_rotating_theta_does_not_change_output():
    layer = GeodesicConv(in_channels=5, out_channels=80, n_rotations=16)
    layer.eval()
    features, rho, theta, mask = sample_patch()

    with torch.no_grad():
        base = layer(features, rho, theta, mask)
        rotated = layer(features, (theta + 2 * torch.pi / 16) % (2 * torch.pi), mask=mask, rho=rho)

    torch.testing.assert_close(base, rotated, rtol=1e-4, atol=1e-5)


def test_masked_members_do_not_contribute():
    layer = GeodesicConv(in_channels=5, out_channels=80)
    layer.eval()
    features, rho, theta, mask = sample_patch()

    padded_features = torch.cat([features, torch.randn(3, 8, 5)], dim=1)
    padded_rho = torch.cat([rho, torch.rand(3, 8) * 9.0], dim=1)
    padded_theta = torch.cat([theta, torch.rand(3, 8) * 2 * torch.pi], dim=1)
    padded_mask = torch.cat([mask, torch.zeros(3, 8, dtype=torch.bool)], dim=1)

    with torch.no_grad():
        base = layer(features, rho, theta, mask)
        padded = layer(padded_features, padded_rho, padded_theta, padded_mask)

    torch.testing.assert_close(base, padded, rtol=1e-4, atol=1e-5)


def test_empty_patch_is_rejected():
    import pytest

    layer = GeodesicConv(in_channels=5, out_channels=80)
    features, rho, theta, mask = sample_patch()
    mask[1] = False

    with pytest.raises(ValueError, match="empty patch"):
        layer(features, rho, theta, mask)


def test_gradients_flow():
    layer = GeodesicConv(in_channels=5, out_channels=80)
    features, rho, theta, mask = sample_patch()
    features.requires_grad_(True)

    layer(features, rho, theta, mask).sum().backward()

    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python -m pytest tests/test_masif_layers.py -q
```

Expected: FAIL, `ModuleNotFoundError: No module named 'antigenify_surface.masif.layers'`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/masif/layers.py`:

```python
"""Rotation-invariant geodesic convolution.

Adapted from MaSIF (LPDI-EPFL/masif, Apache 2.0),
source/masif_modules/MaSIF_site.py:38-150. Modified: reimplemented in PyTorch
rather than TensorFlow 1.x, and the angular rotation sweep is vectorized
instead of looped.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class GeodesicConv(nn.Module):
    """Map padded geodesic patches to a fixed-width descriptor per patch."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_thetas: int = 16,
        n_rhos: int = 5,
        max_rho: float = 9.0,
        n_rotations: int = 16,
    ) -> None:
        super().__init__()
        if min(in_channels, out_channels, n_thetas, n_rhos, n_rotations) < 1:
            raise ValueError("layer dimensions must be positive")
        if not math.isfinite(max_rho) or max_rho <= 0:
            raise ValueError("max_rho must be positive and finite")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_thetas = n_thetas
        self.n_rhos = n_rhos
        self.max_rho = float(max_rho)
        self.n_rotations = n_rotations

        # Gaussian bin centres are initialized on a regular polar grid and
        # then learned, following upstream.
        theta_centres = torch.arange(n_thetas) * (2 * math.pi / n_thetas)
        rho_centres = torch.linspace(0.0, max_rho, n_rhos + 1)[1:]
        self.mu_theta = nn.Parameter(theta_centres.clone())
        self.mu_rho = nn.Parameter(rho_centres.clone())
        self.sigma_theta = nn.Parameter(torch.full((n_thetas,), 2 * math.pi / n_thetas))
        self.sigma_rho = nn.Parameter(torch.full((n_rhos,), max_rho / n_rhos))
        self.project = nn.Linear(n_thetas * n_rhos * in_channels, out_channels)

    def forward(self, features: Tensor, rho: Tensor, theta: Tensor, mask: Tensor) -> Tensor:
        if features.ndim != 3 or features.shape[2] != self.in_channels:
            raise ValueError("features must have shape [P, M, in_channels]")
        if rho.shape != features.shape[:2] or theta.shape != features.shape[:2]:
            raise ValueError("rho and theta must have shape [P, M]")
        if mask.shape != features.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("mask must be a boolean tensor with shape [P, M]")
        if not mask.any(dim=1).all():
            raise ValueError("empty patch: every patch needs at least one member")

        eps = 1e-8
        weight = mask.to(features.dtype)

        # Radial response is shared across rotations. [P, M, n_rhos]
        rho_term = (rho[..., None] - self.mu_rho) / (self.sigma_rho.abs() + eps)
        radial = torch.exp(-0.5 * rho_term.pow(2))

        offsets = torch.arange(
            self.n_rotations, device=features.device, dtype=features.dtype
        ) * (2 * math.pi / self.n_rotations)
        # [R, P, M, n_thetas]
        shifted = theta[None, ..., None] + offsets[:, None, None, None]
        angle = shifted - self.mu_theta
        # Wrap into [-pi, pi] so the Gaussian is periodic on the circle.
        angle = torch.remainder(angle + math.pi, 2 * math.pi) - math.pi
        angular = torch.exp(-0.5 * (angle / (self.sigma_theta.abs() + eps)).pow(2))

        # Outer product over the polar grid, summed over patch members.
        # [R, P, n_thetas, n_rhos, C]
        grid = torch.einsum(
            "rpmt,pms,pmc,pm->rptsc", angular, radial, features, weight
        )
        flat = grid.reshape(self.n_rotations, features.shape[0], -1)
        responses = self.project(flat)
        return responses.max(dim=0).values


__all__ = ["GeodesicConv"]
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
python -m pytest tests/test_masif_layers.py -q
```

Expected: PASS, 5 passed. `test_rotating_theta_does_not_change_output` is the critical one: it verifies spec §10's angular-reference invariance requirement. If it fails, check that the angular wrap in `forward` is applied before the Gaussian, not after.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/masif/layers.py tests/test_masif_layers.py NOTICE
git commit -m "$(cat <<'EOF'
feat: add rotation-invariant geodesic convolution

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

Add a `layers.py` entry to `NOTICE` before committing.

---

## Task 10: MaSIF branch and pooling

Specification §5.3: `vertex_descriptors` [V, 80] and `masif_fingerprint` [160].

**Files:**
- Create: `src/antigenify_surface/masif/branch.py`
- Create: `tests/test_masif_branch.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_masif_branch.py`:

```python
import pytest
import torch

from antigenify_surface.masif.branch import MasifBranch, DEFAULT_MASIF_CONFIG


def sample_inputs(patches=12, members=32, channels=5, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {
        "features": torch.rand(patches, members, channels, generator=generator),
        "rho": torch.rand(patches, members, generator=generator) * 9.0,
        "theta": torch.rand(patches, members, generator=generator) * 2 * torch.pi,
        "mask": torch.ones(patches, members, dtype=torch.bool),
        "vertex_valid": torch.ones(patches, dtype=torch.bool),
    }


def test_descriptor_and_fingerprint_shapes():
    branch = MasifBranch(DEFAULT_MASIF_CONFIG)
    out = branch(**sample_inputs())

    assert out["vertex_descriptors"].shape == (12, 80)
    assert out["masif_fingerprint"].shape == (160,)


def test_invalid_vertices_are_excluded_from_pooling():
    branch = MasifBranch(DEFAULT_MASIF_CONFIG)
    branch.eval()
    inputs = sample_inputs()

    with torch.no_grad():
        full = branch(**inputs)
        subset = dict(inputs)
        subset["vertex_valid"] = inputs["vertex_valid"].clone()
        subset["vertex_valid"][-1] = False
        partial = branch(**subset)

    assert not torch.allclose(full["masif_fingerprint"], partial["masif_fingerprint"])


def test_fingerprint_is_mean_then_max():
    branch = MasifBranch(DEFAULT_MASIF_CONFIG)
    branch.eval()
    inputs = sample_inputs()

    with torch.no_grad():
        out = branch(**inputs)

    descriptors = out["vertex_descriptors"]
    torch.testing.assert_close(out["masif_fingerprint"][:80], descriptors.mean(0))
    torch.testing.assert_close(out["masif_fingerprint"][80:], descriptors.max(0).values)


def test_empty_surface_is_rejected():
    branch = MasifBranch(DEFAULT_MASIF_CONFIG)
    inputs = sample_inputs()
    inputs["vertex_valid"] = torch.zeros(12, dtype=torch.bool)

    with pytest.raises(ValueError, match="no valid surface"):
        branch(**inputs)


def test_unknown_config_field_is_rejected():
    with pytest.raises(ValueError, match="unknown"):
        MasifBranch({"nonsense": 1})
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python -m pytest tests/test_masif_branch.py -q
```

Expected: FAIL, `ModuleNotFoundError: No module named 'antigenify_surface.masif.branch'`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/masif/branch.py`:

```python
"""MaSIF geodesic branch and surface pooling."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from .layers import GeodesicConv

DEFAULT_MASIF_CONFIG: dict[str, Any] = {
    "in_channels": 5,
    "descriptor_dim": 80,
    "n_thetas": 16,
    "n_rhos": 5,
    "max_rho": 9.0,
    "n_rotations": 16,
}


class MasifBranch(nn.Module):
    """Encode geodesic patches and pool them into a surface fingerprint."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        unknown = set(config) - set(DEFAULT_MASIF_CONFIG)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown MaSIF config field(s): {names}")
        self.config = {**DEFAULT_MASIF_CONFIG, **config}
        self.conv = GeodesicConv(
            in_channels=self.config["in_channels"],
            out_channels=self.config["descriptor_dim"],
            n_thetas=self.config["n_thetas"],
            n_rhos=self.config["n_rhos"],
            max_rho=self.config["max_rho"],
            n_rotations=self.config["n_rotations"],
        )

    def forward(
        self,
        features: Tensor,
        rho: Tensor,
        theta: Tensor,
        mask: Tensor,
        vertex_valid: Tensor,
    ) -> dict[str, Tensor]:
        if vertex_valid.dtype != torch.bool or vertex_valid.shape != features.shape[:1]:
            raise ValueError("vertex_valid must be a boolean tensor with shape [P]")
        if not bool(vertex_valid.any()):
            raise ValueError("no valid surface: cannot pool an empty vertex set")

        descriptors = self.conv(features, rho, theta, mask)
        visible = descriptors[vertex_valid]
        fingerprint = torch.cat((visible.mean(0), visible.max(0).values))
        return {
            "vertex_descriptors": descriptors,
            "vertex_valid": vertex_valid,
            "masif_fingerprint": fingerprint,
        }


__all__ = ["DEFAULT_MASIF_CONFIG", "MasifBranch"]
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
python -m pytest tests/test_masif_branch.py -q
```

Expected: PASS, 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/masif/branch.py tests/test_masif_branch.py
git commit -m "$(cat <<'EOF'
feat: pool geodesic patch descriptors into a surface fingerprint

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: Late fusion in the encoder

Specification §6: `global_fingerprint` becomes the 288-dimensional concatenation. Both branches stay independently runnable so §7.3 ablations 3 and 4 are possible.

**Files:**
- Modify: `src/antigenify_surface/encoder.py`
- Create: `tests/test_fusion.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_fusion.py`:

```python
import pytest
import torch

from antigenify_surface.encoder import SurfaceEncoder
from antigenify_surface.fixtures import synthetic_graph


def masif_inputs(patches, members=16, channels=5, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {
        "features": torch.rand(patches, members, channels, generator=generator),
        "rho": torch.rand(patches, members, generator=generator) * 9.0,
        "theta": torch.rand(patches, members, generator=generator) * 2 * torch.pi,
        "mask": torch.ones(patches, members, dtype=torch.bool),
        "vertex_valid": torch.ones(patches, dtype=torch.bool),
    }


def test_fused_fingerprint_is_288_dimensional():
    encoder = SurfaceEncoder({}, masif_config={})
    graph = synthetic_graph()

    out = encoder([graph], masif=[masif_inputs(patches=8)])[0]

    assert out["global_fingerprint"].shape == (288,)
    assert out["grasp_fingerprint"].shape == (128,)
    assert out["masif_fingerprint"].shape == (160,)


def test_fused_fingerprint_is_the_concatenation():
    encoder = SurfaceEncoder({}, masif_config={})
    encoder.eval()
    graph = synthetic_graph()

    with torch.no_grad():
        out = encoder([graph], masif=[masif_inputs(patches=8)])[0]

    torch.testing.assert_close(
        out["global_fingerprint"],
        torch.cat((out["grasp_fingerprint"], out["masif_fingerprint"])),
    )


def test_grasp_branch_runs_without_masif_inputs():
    encoder = SurfaceEncoder({}, masif_config={})
    graph = synthetic_graph()

    out = encoder([graph], masif=None)[0]

    assert out["grasp_fingerprint"].shape == (128,)
    assert out["masif_fingerprint"] is None
    assert out["global_fingerprint"].shape == (128,)


def test_mismatched_masif_input_count_is_rejected():
    encoder = SurfaceEncoder({}, masif_config={})
    graph = synthetic_graph()

    with pytest.raises(ValueError, match="one MaSIF input per graph"):
        encoder([graph, graph], masif=[masif_inputs(patches=8)])
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python -m pytest tests/test_fusion.py -q
```

Expected: FAIL, `TypeError: __init__() got an unexpected keyword argument 'masif_config'`.

- [ ] **Step 3: Implement it**

In `src/antigenify_surface/encoder.py`, import `MasifBranch`, extend `__init__` to accept `masif_config: dict[str, Any] | None = None` and build `self.masif = MasifBranch(masif_config)` when it is not `None`. Change `forward` to accept `masif: list[dict[str, Tensor]] | None = None`.

Rename the existing pooled vector to `grasp_fingerprint` and compute the fused vector:

```python
    def forward(self, graphs, masif=None):
        if masif is not None and len(masif) != len(graphs):
            raise ValueError("expected one MaSIF input per graph")
        outputs = []
        for position, graph in enumerate(graphs):
            validate_graph(graph)
            predictions, reconstruction, messages = self.core(graph)

            visible = messages[graph.surf_mask]
            grasp_fingerprint = torch.cat((visible.mean(0), visible.max(0).values))
            # ... existing residue pooling, unchanged ...

            masif_output = None
            if masif is not None:
                if self.masif is None:
                    raise ValueError("encoder was built without a MaSIF branch")
                masif_output = self.masif(**masif[position])

            masif_fingerprint = (
                masif_output["masif_fingerprint"] if masif_output is not None else None
            )
            fused = (
                grasp_fingerprint
                if masif_fingerprint is None
                else torch.cat((grasp_fingerprint, masif_fingerprint))
            )

            outputs.append(
                {
                    "descriptor_predictions": predictions,
                    "reconstruction": reconstruction,
                    "atom_embeddings": messages,
                    "residue_embeddings": residue_embeddings,
                    "residue_valid": residue_valid,
                    "grasp_fingerprint": grasp_fingerprint,
                    "masif_fingerprint": masif_fingerprint,
                    "vertex_descriptors": (
                        masif_output["vertex_descriptors"] if masif_output is not None else None
                    ),
                    "global_fingerprint": fused,
                }
            )
        return outputs
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
python -m pytest tests/test_fusion.py tests/test_encoder.py -q
```

Expected: PASS. `tests/test_encoder.py` asserts the old 128-dimensional `global_fingerprint`; update those assertions to use `grasp_fingerprint`, since the single-branch meaning is unchanged.

- [ ] **Step 5: Bump the export schema**

In `src/antigenify_surface/schema.py` change `_SCHEMA["version"]` to `"grasp-masif-surface-v2"`. In `src/antigenify_surface/export.py`, add `vertex_descriptors`, `masif_fingerprint`, `grasp_fingerprint`, the MaSIF config hash, and the mesh regularization provenance hash to the exported record. Keep `numpy.savez_compressed` and JSON metadata; no object arrays and no pickle.

- [ ] **Step 6: Run the full suite and commit**

```bash
python -m pytest -q
git add src/antigenify_surface/encoder.py src/antigenify_surface/schema.py src/antigenify_surface/export.py tests/test_fusion.py tests/test_encoder.py
git commit -m "$(cat <<'EOF'
feat: fuse GrASP and MaSIF branches into one surface fingerprint

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 12: Spatially contiguous patch masking

Specification §7.2. Random atom masking is invalid for the fused model because MaSIF inputs carry three of the five targets, and geodesic neighbourhoods make masked values interpolable.

**Files:**
- Create: `src/antigenify_surface/patch_masking.py`
- Create: `tests/test_patch_masking.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_patch_masking.py`:

```python
import pytest
import torch

from antigenify_surface.patch_masking import mask_contiguous_patch
from antigenify_surface.schema import feature_schema
from antigenify_surface.fixtures import synthetic_graph


def vertex_owner(n_vertices, n_atoms, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(n_atoms, (n_vertices,), generator=generator)


def test_masked_region_is_contiguous_in_geodesic_distance():
    graph = synthetic_graph()
    n_atoms = graph.x.shape[0]
    n_vertices = 40
    owner = vertex_owner(n_vertices, n_atoms)
    rho = torch.cdist(torch.rand(n_vertices, 3), torch.rand(n_vertices, 3))
    generator = torch.Generator().manual_seed(0)

    result = mask_contiguous_patch(
        graph,
        feature_schema(),
        vertex_owner=owner,
        vertex_rho=rho,
        generator=generator,
        mask_radius=0.4,
    )

    seed_index = int(result.seed_vertex)
    within = rho[seed_index] <= 0.4
    assert torch.equal(result.vertex_mask, within)


def test_masked_atoms_are_exactly_the_owners_of_masked_vertices():
    graph = synthetic_graph()
    n_atoms = graph.x.shape[0]
    n_vertices = 40
    owner = vertex_owner(n_vertices, n_atoms)
    rho = torch.cdist(torch.rand(n_vertices, 3), torch.rand(n_vertices, 3))
    generator = torch.Generator().manual_seed(0)

    result = mask_contiguous_patch(
        graph, feature_schema(), vertex_owner=owner,
        vertex_rho=rho, generator=generator, mask_radius=0.4,
    )

    expected = torch.zeros(n_atoms, dtype=torch.bool)
    expected[owner[result.vertex_mask]] = True
    assert torch.equal(result.atom_mask, expected)


def test_descriptor_and_duplicate_channels_are_hidden_at_masked_atoms():
    graph = synthetic_graph()
    schema = feature_schema()
    n_atoms = graph.x.shape[0]
    owner = vertex_owner(40, n_atoms)
    rho = torch.cdist(torch.rand(40, 3), torch.rand(40, 3))
    generator = torch.Generator().manual_seed(0)

    result = mask_contiguous_patch(
        graph, schema, vertex_owner=owner, vertex_rho=rho,
        generator=generator, mask_radius=0.4,
    )

    descriptor_indices = [entry["index"] for entry in schema["descriptors"]]
    rows = torch.nonzero(result.atom_mask).flatten()
    assert torch.all(result.graph.x[rows][:, descriptor_indices] == 0)
    for name in schema["duplicate_channels"]:
        index = next(e["index"] for e in schema["channels"] if e["name"] == name)
        assert torch.all(result.graph.x[rows][:, index] == 0)


def test_masif_features_are_hidden_at_masked_vertices():
    graph = synthetic_graph()
    owner = vertex_owner(40, graph.x.shape[0])
    rho = torch.cdist(torch.rand(40, 3), torch.rand(40, 3))
    generator = torch.Generator().manual_seed(0)
    features = torch.rand(40, 16, 5)

    result = mask_contiguous_patch(
        graph, feature_schema(), vertex_owner=owner, vertex_rho=rho,
        generator=generator, mask_radius=0.4, masif_features=features,
    )

    assert torch.all(result.masif_features[result.vertex_mask] == 0)
    assert torch.equal(
        result.masif_features[~result.vertex_mask], features[~result.vertex_mask]
    )


def test_masking_everything_is_rejected():
    graph = synthetic_graph()
    owner = vertex_owner(40, graph.x.shape[0])
    rho = torch.zeros(40, 40)
    generator = torch.Generator().manual_seed(0)

    with pytest.raises(ValueError, match="no unmasked"):
        mask_contiguous_patch(
            graph, feature_schema(), vertex_owner=owner, vertex_rho=rho,
            generator=generator, mask_radius=1.0,
        )
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python -m pytest tests/test_patch_masking.py -q
```

Expected: FAIL, `ModuleNotFoundError: No module named 'antigenify_surface.patch_masking'`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/patch_masking.py`:

```python
"""Spatially contiguous masking across the GrASP and MaSIF branches.

Random atom masking leaks: three of the five descriptor targets are supplied
to the MaSIF branch as inputs, and geodesic patches make a masked value
interpolable from its neighbours. Masking a contiguous geodesic region in both
branches at once removes both leaks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data


@dataclass(frozen=True)
class MaskedView:
    graph: Data
    atom_mask: Tensor
    vertex_mask: Tensor
    target_mask: Tensor
    reconstruction_mask: Tensor
    seed_vertex: int
    masif_features: Tensor | None


def _hidden_indices(schema: dict[str, Any]) -> list[int]:
    indices = [entry["index"] for entry in schema["descriptors"]]
    by_name = {entry["name"]: entry["index"] for entry in schema["channels"]}
    for name in schema.get("duplicate_channels", []):
        if name not in by_name:
            raise ValueError(f"duplicate channel {name!r} is absent from the schema")
        if by_name[name] not in indices:
            indices.append(by_name[name])
    return indices


def mask_contiguous_patch(
    g: Data,
    schema: dict[str, Any],
    *,
    vertex_owner: Tensor,
    vertex_rho: Tensor,
    generator: torch.Generator,
    mask_radius: float,
    masif_features: Tensor | None = None,
) -> MaskedView:
    """Hide one contiguous geodesic region in both branches simultaneously."""

    if not isinstance(g, Data):
        raise TypeError("g must be torch_geometric.data.Data")
    if not math.isfinite(mask_radius) or mask_radius <= 0:
        raise ValueError("mask_radius must be positive and finite")

    n_vertices = vertex_owner.shape[0]
    if vertex_rho.shape != (n_vertices, n_vertices):
        raise ValueError("vertex_rho must be a square geodesic distance matrix")

    num_atoms, width = g.x.shape
    if int(vertex_owner.max()) >= num_atoms or int(vertex_owner.min()) < 0:
        raise ValueError("vertex_owner index is outside the atom set")

    seed = int(torch.randint(n_vertices, (1,), generator=generator).item())
    vertex_mask = vertex_rho[seed] <= mask_radius

    atom_mask = torch.zeros(num_atoms, dtype=torch.bool)
    atom_mask[vertex_owner[vertex_mask]] = True
    if bool(atom_mask.all()):
        raise ValueError("no unmasked atoms remain; reduce mask_radius")

    hidden = torch.tensor(_hidden_indices(schema), dtype=torch.long, device=g.x.device)
    corruption = torch.tensor(
        [entry["index"] for entry in schema["corruption"]],
        dtype=torch.long,
        device=g.x.device,
    )

    corrupt = g.clone()
    rows = torch.nonzero(atom_mask, as_tuple=False).flatten().to(g.x.device)
    reconstruction_mask = torch.zeros((num_atoms, width), dtype=torch.bool, device=g.x.device)
    reconstruction_mask[rows[:, None], hidden[None, :]] = True
    corrupt.x[rows[:, None], hidden[None, :]] = 0
    corrupt.x[rows[:, None], corruption[None, :]] = 1

    target_width = g.target_valid.shape[1]
    target_mask = atom_mask.to(g.x.device)[:, None].expand(-1, target_width).clone()
    if not bool((target_mask & g.target_valid).any()):
        raise ValueError("masked region contains no valid descriptor target")

    masked_features = None
    if masif_features is not None:
        masked_features = masif_features.clone()
        masked_features[vertex_mask] = 0

    return MaskedView(
        graph=corrupt,
        atom_mask=atom_mask,
        vertex_mask=vertex_mask,
        target_mask=target_mask,
        reconstruction_mask=reconstruction_mask,
        seed_vertex=seed,
        masif_features=masked_features,
    )


__all__ = ["MaskedView", "mask_contiguous_patch"]
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
python -m pytest tests/test_patch_masking.py -q
```

Expected: PASS, 5 passed.

- [ ] **Step 5: Keep the old masking module for the leakage ablation**

Do not delete `src/antigenify_surface/masking.py`. Specification §7.3 ablation 6 requires running random atom masking under the fused model to quantify how much the previous protocol leaked. Add a one-line docstring note recording that it is retained for that ablation only and is not the primary objective.

- [ ] **Step 6: Commit**

```bash
git add src/antigenify_surface/patch_masking.py src/antigenify_surface/masking.py tests/test_patch_masking.py
git commit -m "$(cat <<'EOF'
feat: mask contiguous geodesic regions across both branches

Random atom masking leaks: MaSIF inputs carry three of the five targets
and geodesic neighbours make masked values interpolable.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 13: Leakage regression test

Specification §10 requires a test asserting that no masked atom's target is recoverable from an unmasked duplicate channel or from its own assigned vertices. This is the acceptance test for the whole leakage argument and is worth its own task.

**Files:**
- Modify: `tests/test_patch_masking.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_patch_masking.py`:

```python
def test_no_masked_target_survives_in_any_visible_channel():
    """Every channel carrying a target must be zero at masked atoms, in both branches."""
    graph = synthetic_graph()
    schema = feature_schema()
    n_atoms = graph.x.shape[0]
    owner = vertex_owner(40, n_atoms)
    rho = torch.cdist(torch.rand(40, 3), torch.rand(40, 3))
    generator = torch.Generator().manual_seed(7)
    features = torch.rand(40, 16, 5)

    result = mask_contiguous_patch(
        graph, schema, vertex_owner=owner, vertex_rho=rho,
        generator=generator, mask_radius=0.5, masif_features=features,
    )

    rows = torch.nonzero(result.atom_mask).flatten()

    target_bearing = {entry["index"] for entry in schema["descriptors"]}
    by_name = {entry["name"]: entry["index"] for entry in schema["channels"]}
    target_bearing |= {by_name[name] for name in schema["duplicate_channels"]}

    for index in sorted(target_bearing):
        assert torch.all(result.graph.x[rows, index] == 0), (
            f"channel {index} still carries a target at a masked atom"
        )

    # Every vertex owned by a masked atom must also be masked, or the MaSIF
    # branch would still see the answer.
    owned_by_masked = result.atom_mask[owner]
    assert torch.all(result.masif_features[owned_by_masked] == 0)
```

- [ ] **Step 2: Run it**

```bash
python -m pytest tests/test_patch_masking.py::test_no_masked_target_survives_in_any_visible_channel -q
```

Expected: FAIL. The vertex mask is a geodesic ball, but atoms are masked by *ownership*, so a masked atom can own a vertex outside the ball. That vertex still carries the answer.

- [ ] **Step 3: Close the leak**

In `mask_contiguous_patch`, expand the vertex mask to closure over ownership after computing `atom_mask`:

```python
    # An atom is masked if it owns any masked vertex, so every vertex it owns
    # must be masked too; otherwise the MaSIF branch still sees the target.
    vertex_mask = vertex_mask | atom_mask[vertex_owner]
```

Place this immediately after `atom_mask` is built and before `masif_features` is masked. The `atom_mask` itself does not change, because expanding the vertex set only adds vertices already owned by masked atoms.

- [ ] **Step 4: Run the tests to verify they pass**

```bash
python -m pytest tests/test_patch_masking.py -q
```

Expected: PASS, 6 passed. Note that `test_masked_region_is_contiguous_in_geodesic_distance` from Task 12 now fails, because the mask is no longer exactly the geodesic ball. Update it to assert that the ball is a *subset* of the mask:

```python
    assert torch.all(result.vertex_mask[within])
```

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/patch_masking.py tests/test_patch_masking.py
git commit -m "$(cat <<'EOF'
fix: close ownership leak in contiguous patch masking

A masked atom could own vertices outside the geodesic ball, leaving the
target visible to the MaSIF branch.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 14: Wire the MaSIF branch into the data path

The branch and the fusion exist but nothing builds MaSIF inputs from a prepared structure yet.

**Files:**
- Modify: `src/antigenify_surface/descriptors/bundle.py`
- Modify: `tests/test_descriptor_bundle.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_descriptor_bundle.py`:

```python
def test_masif_inputs_are_built_from_the_regularized_mesh():
    import numpy as np
    from antigenify_surface.descriptors.bundle import build_masif_inputs

    # Icosphere: a closed manifold with known curvature.
    import trimesh
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=3.0)
    vertices = np.asarray(sphere.vertices)
    faces = np.asarray(sphere.faces)
    n = len(vertices)

    inputs = build_masif_inputs(
        vertices=vertices,
        faces=faces,
        potential=np.zeros(n),
        hydrophobicity=np.zeros(n),
        hbond=np.zeros(n),
        max_rho=2.0,
        max_patch_size=16,
    )

    assert inputs["features"].shape == (n, 16, 5)
    assert inputs["rho"].shape == (n, 16)
    assert inputs["theta"].shape == (n, 16)
    assert inputs["mask"].shape == (n, 16)
    assert inputs["vertex_valid"].shape == (n,)
    # A sphere is umbilic, so the shape index channel is constant magnitude.
    assert np.abs(np.abs(inputs["features"][..., 0][inputs["mask"]]) - 1.0).max() < 1e-6
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python -m pytest tests/test_descriptor_bundle.py::test_masif_inputs_are_built_from_the_regularized_mesh -q
```

Expected: FAIL, `ImportError: cannot import name 'build_masif_inputs'`.

- [ ] **Step 3: Implement it**

Add to `src/antigenify_surface/descriptors/bundle.py`:

```python
def build_masif_inputs(
    vertices,
    faces,
    potential,
    hydrophobicity,
    hbond,
    max_rho: float,
    max_patch_size: int,
) -> dict:
    """Assemble the MaSIF branch inputs from a regularized surface mesh."""

    import torch

    from ..masif.curvature import shape_index
    from ..masif.features import patch_features
    from ..masif.geodesic import geodesic_patches, vertex_normals
    from .mesh import mesh_descriptors

    curvature, _areas = mesh_descriptors(vertices, faces)
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(
        vertices, faces, normals, max_rho=max_rho, max_patch_size=max_patch_size
    )
    features = patch_features(
        patches=patches,
        vertices=vertices,
        normals=normals,
        shape_index=shape_index(curvature),
        potential=potential,
        hydrophobicity=hydrophobicity,
        hbond=hbond,
    )
    return {
        "features": torch.from_numpy(features).float(),
        "rho": torch.from_numpy(patches.rho).float(),
        "theta": torch.from_numpy(patches.theta).float(),
        "mask": torch.from_numpy(patches.mask),
        "vertex_valid": torch.from_numpy(patches.mask.any(axis=1)),
    }
```

Add `"build_masif_inputs"` to `__all__`. Bump `SCHEMA_VERSION` to `3` and add `max_rho`, `max_patch_size`, and the regularization provenance to the cache key inputs, so existing caches are invalidated rather than silently reused.

- [ ] **Step 4: Run the tests to verify they pass**

```bash
python -m pytest tests/test_descriptor_bundle.py -q
```

Expected: PASS.

- [ ] **Step 5: Run the full suite and commit**

```bash
python -m pytest -q
git add src/antigenify_surface/descriptors/bundle.py tests/test_descriptor_bundle.py
git commit -m "$(cat <<'EOF'
feat: build MaSIF branch inputs from regularized surface meshes

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Task 15: Baselines, ablations and the evaluation report

Specification §7.3. Eight comparisons, three fixed seeds, held-out sequence-identity clusters.

**Files:**
- Create: `src/antigenify_surface/evaluation.py`
- Create: `tests/test_evaluation.py`
- Create: `configs/ablations.json`

- [ ] **Step 1: Write the failing test**

Create `tests/test_evaluation.py`:

```python
import numpy as np
import pytest

from antigenify_surface.evaluation import cluster_confidence_interval, per_target_metrics


def test_per_target_metrics_ignores_invalid_entries():
    predictions = np.array([[1.0, 9.0], [2.0, 9.0]])
    targets = np.array([[1.0, 0.0], [4.0, 0.0]])
    valid = np.array([[True, False], [True, False]])

    metrics = per_target_metrics(predictions, targets, valid)

    assert metrics[0]["mae"] == pytest.approx(1.0)
    assert metrics[0]["rmse"] == pytest.approx(np.sqrt(2.0))
    assert metrics[1]["n"] == 0
    assert np.isnan(metrics[1]["mae"])


def test_confidence_interval_is_symmetric_about_the_mean():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    low, mean, high = cluster_confidence_interval(values)

    assert mean == pytest.approx(2.5)
    assert mean - low == pytest.approx(high - mean)


def test_single_cluster_has_undefined_interval():
    low, mean, high = cluster_confidence_interval(np.array([2.0]))

    assert mean == pytest.approx(2.0)
    assert np.isnan(low) and np.isnan(high)
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python -m pytest tests/test_evaluation.py -q
```

Expected: FAIL, `ModuleNotFoundError: No module named 'antigenify_surface.evaluation'`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/evaluation.py`:

```python
"""Held-out metrics for the surface descriptor benchmark."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def per_target_metrics(
    predictions: NDArray[np.floating],
    targets: NDArray[np.floating],
    valid: NDArray[np.bool_],
) -> list[dict[str, float]]:
    """Return MAE, RMSE, Pearson r and count for each target column."""

    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if predictions.shape != targets.shape or predictions.shape != valid.shape:
        raise ValueError("predictions, targets and valid must have the same shape")

    metrics: list[dict[str, float]] = []
    for column in range(predictions.shape[1]):
        take = valid[:, column]
        count = int(take.sum())
        if count == 0:
            metrics.append({"mae": np.nan, "rmse": np.nan, "pearson": np.nan, "n": 0})
            continue
        error = predictions[take, column] - targets[take, column]
        if count > 1 and np.std(predictions[take, column]) > 0 and np.std(targets[take, column]) > 0:
            pearson = float(np.corrcoef(predictions[take, column], targets[take, column])[0, 1])
        else:
            pearson = np.nan
        metrics.append(
            {
                "mae": float(np.abs(error).mean()),
                "rmse": float(np.sqrt((error**2).mean())),
                "pearson": pearson,
                "n": count,
            }
        )
    return metrics


def cluster_confidence_interval(
    values: NDArray[np.floating], z: float = 1.96
) -> tuple[float, float, float]:
    """Return a normal-approximation interval over per-cluster values."""

    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("values must be a non-empty one-dimensional array")
    mean = float(values.mean())
    if values.size < 2:
        return np.nan, mean, np.nan
    half = z * float(values.std(ddof=1)) / np.sqrt(values.size)
    return mean - half, mean, mean + half


def effective_rank(embeddings: NDArray[np.floating]) -> float:
    """Return the entropy-based effective rank, detecting embedding collapse."""

    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        raise ValueError("embeddings must have shape (samples, features) with 2+ samples")
    spectrum = np.linalg.svd(embeddings - embeddings.mean(0), compute_uv=False)
    total = spectrum.sum()
    if total <= 0:
        return 0.0
    p = spectrum / total
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


__all__ = ["cluster_confidence_interval", "effective_rank", "per_target_metrics"]
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
python -m pytest tests/test_evaluation.py -q
```

Expected: PASS, 3 passed.

- [ ] **Step 5: Declare the ablation matrix**

Create `configs/ablations.json`:

```json
{
  "seeds": [0, 1, 2],
  "runs": [
    {"name": "training_mean", "branches": [], "note": "predict the training-split mean"},
    {"name": "node_mlp", "branches": ["grasp"], "message_passing": false},
    {"name": "grasp_only", "branches": ["grasp"], "message_passing": true},
    {"name": "masif_only", "branches": ["masif"], "message_passing": true},
    {"name": "fused", "branches": ["grasp", "masif"], "message_passing": true},
    {"name": "fused_random_masking", "branches": ["grasp", "masif"], "masking": "random_atom",
     "note": "leakage measurement only, not a performance claim"},
    {"name": "ablate_curvature", "branches": ["grasp", "masif"], "drop_family": "curvature"},
    {"name": "ablate_potential", "branches": ["grasp", "masif"], "drop_family": "potential"},
    {"name": "ablate_sasa", "branches": ["grasp", "masif"], "drop_family": "SASA"},
    {"name": "ablate_hydropathy", "branches": ["grasp", "masif"], "drop_family": "hydropathy"},
    {"name": "patch_radius_12", "branches": ["grasp", "masif"], "max_rho": 12.0}
  ]
}
```

- [ ] **Step 6: Commit**

```bash
git add src/antigenify_surface/evaluation.py tests/test_evaluation.py configs/ablations.json
git commit -m "$(cat <<'EOF'
feat: evaluate fused surface learning against controlled baselines

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

- [ ] **Step 7: Write the report after the runs complete**

Produce `reports/fused-evaluation.md` with per-target MAE, RMSE and correlation; cluster confidence intervals; seed variability; effective rank per branch; the full hyperparameter record; preprocessing failure counts including reconstructed-atom fractions; the mesh regularization summary; and the GrASP source-retention audit result.

State plainly whether the fused model beat both single branches. If it did not, say so. Label the `fused_random_masking` row as a leakage measurement, never as a performance result. Make no claim about expression, MHC presentation, or immunogenicity.

---

## Self-review

**Spec coverage.** §4.1 chemistry reconciliation is Task 2, with evidence gathered in Task 1 and reconstructed-atom target masking in Task 3. §4.2 mesh regularization is Task 4. §4.3 the corpus gate is Task 5. §5.1 input features are Tasks 6, 8 and 14. §5.2 the geodesic layer is Tasks 7 and 9. §5.3 branch outputs are Task 10. §6 fusion and the export contract are Task 11. §7.2 the revised objective is Tasks 12 and 13. §7.3 baselines and ablations are Task 15. §8 the M3 interface is satisfied by Task 11's export, which carries the fingerprint, per-atom and per-residue embeddings with versioning; no task recomputes the surface from noisy frames. §9 attribution is Task 6's `NOTICE`, extended in Tasks 7, 8 and 9. §10 acceptance criteria map onto the tests in Tasks 2, 4, 6, 7, 9, 10, 11 and 13.

**Known gap.** Specification §10 also requires that single-graph and batched predictions agree, and that fused export round-trips. Task 11 Step 5 changes the export but no task adds a batched-agreement test for the MaSIF branch specifically. Add one to Task 11 if batching is introduced there; the current `SurfaceEncoder` executes graphs one at a time, so the existing guarantee is unchanged and no new test is required yet.

**Placeholder scan.** No TBD, TODO, or "similar to Task N" references. Every code step contains complete code. An earlier draft left `TERMINAL_ALIASES` in Task 2 deliberately unpopulated, to be filled from Task 1's evidence; Task 1 showed no alias cases exist, so the table was removed rather than filled. Task 2 now implements three outcomes.

**Type consistency.** `Patches` is defined in Task 7 and consumed with the same field names in Tasks 8 and 14. `patch_features` has one signature, used identically in Tasks 8 and 14. `GeodesicConv.forward(features, rho, theta, mask)` matches its call in Task 10. `MasifBranch.forward` keyword names match the dict keys returned by `build_masif_inputs` in Task 14 and the test helpers in Tasks 10 and 11. `mask_contiguous_patch` returns `MaskedView` with the field names used in Tasks 12 and 13. `shape_index` returns a bare array in Task 6 and is called that way in Task 14.

**Ordering note.** Task 13 deliberately breaks a Task 12 test and fixes it in the same task. This is intended: it demonstrates the ownership leak concretely rather than quietly designing around it.
