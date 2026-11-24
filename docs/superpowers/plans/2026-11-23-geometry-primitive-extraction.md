# Geometry-Primitive Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the M4→M3a package coupling for pure PDB geometry by moving the CA-coordinate parser and Kabsch RMSD into a neutral `antigenify_surface.geometry` module that both milestones import, behavior unchanged.

**Architecture:** `ca_coordinates`, `_is_atom`, and `aligned_rmsd` are pure, milestone-neutral PDB-geometry primitives that today live inside the M3a `scaffold/` package; M4 `nanoparticle/` reaches across the package boundary (`from ..scaffold.geometry import …`) to reuse them, which is why the graph flags `ca_coordinates()` as a high-betweenness cross-community bridge. Move the three functions verbatim to a package-root `geometry.py`, make it the single source of truth, repoint every importer (M3a, M4, tests), and delete the old module. No logic changes; the existing suite is the safety net.

**Tech Stack:** Python 3.11, numpy, pytest ≥8. GPU-free.

**Spec:** No standalone spec doc — this is a behavior-preserving refactor. The design rationale is the `ca_coordinates()` bridge trace recorded in `graphify-out/GRAPH_REPORT.md` (God Nodes / Suggested Questions) and the source as it stands: `src/antigenify_surface/scaffold/geometry.py`, and the M4 importers `nanoparticle/{validate,graft,pipeline}.py`.

## Global Constraints

- **Behavior-preserving.** `ca_coordinates`, `aligned_rmsd`, and `_is_atom` move **verbatim** — no logic, signature, docstring, or error-message change. The only diffs to their bodies are none; the diffs are import lines and file location.
- **Single source of truth.** Exactly one definition of each primitive after the move. No copy, and no shim that re-implements logic. `scaffold/geometry.py` is deleted, not left as a duplicate.
- **Do NOT touch `scaffold/design.py`'s `_ca_lines` / `_is_residue_line`.** That parser matches `ATOM` **and `HETATM`** on purpose (documented at `design.py:13-18`: stamping must rewrite every atom of a fixed residue, and a calcium `HETATM` named "CA" must trip the residue-count check). It is an intentional divergence from `geometry._is_atom` (ATOM-only) and stays exactly where and how it is.
- **Do NOT touch `nanoparticle/graft.py:_ca_pdb`** — it writes coordinates→PDB text, unrelated to the parser.
- **No changes to `vendor/` or `third_party/`.**
- **Tests are GPU-free** and run under `/opt/miniconda3/bin/python -m pytest` (repo `testpaths = ["tests"]`).

## Review Focus

- **Scaffold public API stability:** `from antigenify_surface.scaffold import ca_coordinates, aligned_rmsd` must keep working after the move (scaffold/__init__ re-export). → pinned in Task 1, Step 1b.
- **No residual `scaffold.geometry` reference** anywhere in `src/` or `tests/` — a stale import would `ImportError` at collection or silently re-couple M4. → pinned in Task 2.
- **Multi-`MODEL` trajectory guard and short-`ATOM`-record guard still raise** after the move (the two `ValueError` paths in `ca_coordinates`). → covered by the moved `tests/test_geometry.py` cases (`test_*trajectory*`, short-record case).
- **M4 fold-agreement still computes identical CA arrays** (gates 3–4 in `validate.py`, graft in `graft.py`): the change is import-path only, so existing `tests/test_nanoparticle_*` must stay green unchanged except the one test's import line. → covered by Task 1, Step 3.
- **`_is_atom` stays private** — not added to the neutral module's `__all__`, so it is not promoted to public API by the move. → pinned in Task 1, Step 1b.

---

### Task 1: Extract geometry primitives into a neutral module and repoint every importer

This is one atomic move: deleting `scaffold/geometry.py` breaks all seven src importers at once, so they are updated together and the deliverable is "whole suite green with a single geometry source."

**Files:**
- Create: `src/antigenify_surface/geometry.py`
- Delete: `src/antigenify_surface/scaffold/geometry.py`
- Modify (M3a importers): `src/antigenify_surface/scaffold/__init__.py:13`, `src/antigenify_surface/scaffold/pipeline.py:19`, `src/antigenify_surface/scaffold/backbone.py:19`, `src/antigenify_surface/scaffold/refold.py:21`
- Modify (M4 importers — the coupling being removed): `src/antigenify_surface/nanoparticle/pipeline.py:15`, `src/antigenify_surface/nanoparticle/graft.py:22`, `src/antigenify_surface/nanoparticle/validate.py:21`
- Rename test: `tests/test_scaffold_geometry.py` → `tests/test_geometry.py`
- Modify (test importers): `tests/test_geometry.py:4` (after rename), `tests/test_scaffold_design.py:16`, `tests/test_scaffold_refold.py:6`, `tests/test_nanoparticle_graft.py:149`

**Interfaces:**
- Produces: module `antigenify_surface.geometry` exporting
  - `ca_coordinates(pdb_text: str) -> np.ndarray` — (L,3) CA coords in residue order; raises `ValueError` on multi-`MODEL` text, on an `ATOM` record shorter than 54 chars, and on no CA atoms found.
  - `aligned_rmsd(mobile: np.ndarray, target: np.ndarray) -> float` — Kabsch-superposed true RMSD; raises `ValueError` on a shape mismatch.
  - `__all__ = ["aligned_rmsd", "ca_coordinates"]` (so `_is_atom` stays private).
- Consumes: nothing new.

- [ ] **Step 1a: Move the module.** `git mv src/antigenify_surface/scaffold/geometry.py src/antigenify_surface/geometry.py`. The file content is correct as-is (no `from .` imports to fix — it only imports `numpy`). Leave `__all__` exactly `["aligned_rmsd", "ca_coordinates"]`.

- [ ] **Step 1b: Write the API-stability + privacy test** in a new `tests/test_geometry.py` section (or at the top of the renamed file):

```python
def test_scaffold_package_still_reexports_geometry():
    from antigenify_surface.scaffold import ca_coordinates, aligned_rmsd  # noqa: F401

def test_neutral_module_is_the_source():
    import antigenify_surface.geometry as g
    assert set(g.__all__) == {"aligned_rmsd", "ca_coordinates"}
    assert "_is_atom" not in g.__all__  # stays private, not promoted by the move
```

- [ ] **Step 2: Repoint every importer.** Mechanical edits, one line each:
  - `scaffold/__init__.py`, `scaffold/pipeline.py`, `scaffold/backbone.py`, `scaffold/refold.py`: `from .geometry import …` → `from ..geometry import …`
  - `nanoparticle/pipeline.py`, `nanoparticle/graft.py`, `nanoparticle/validate.py`: `from ..scaffold.geometry import …` → `from ..geometry import …`
  - `tests/test_geometry.py` (renamed), `tests/test_scaffold_design.py`, `tests/test_scaffold_refold.py`, `tests/test_nanoparticle_graft.py`: `from antigenify_surface.scaffold.geometry import …` → `from antigenify_surface.geometry import …`
  Keep the imported names in each line exactly as they were (some import only `ca_coordinates`, others both).

- [ ] **Step 3: Run the full suite to verify green.**

Run: `/opt/miniconda3/bin/python -m pytest -q`
Expected: PASS, same test count as before the move minus zero (the geometry test file is renamed, not removed), no `ImportError` at collection.

- [ ] **Step 4: Verify no stale reference remains.**

Run: `rg -n "scaffold\.geometry|scaffold import geometry" src/ tests/`
Expected: no matches.

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor: extract CA-geometry primitives to neutral antigenify_surface.geometry

Removes M4 nanoparticle -> M3a scaffold coupling for pure PDB geometry
(ca_coordinates, aligned_rmsd). Behavior unchanged; single source of truth."
```

---

### Task 2: Pin the decoupling with a regression-guard test

Prevents M4 from silently re-importing geometry out of `scaffold/` and prevents a future duplicate `scaffold/geometry.py` from reappearing.

**Files:**
- Create: `tests/test_geometry_layering.py`

**Interfaces:**
- Consumes: the neutral `antigenify_surface.geometry` module from Task 1.

- [ ] **Step 1: Write the guard test.**

```python
from pathlib import Path
import antigenify_surface

PKG = Path(antigenify_surface.__file__).parent

def test_nanoparticle_does_not_import_geometry_from_scaffold():
    offenders = [
        p.name for p in (PKG / "nanoparticle").glob("*.py")
        if "scaffold.geometry" in p.read_text(encoding="utf-8")
    ]
    assert offenders == [], f"M4 must import geometry from antigenify_surface.geometry, not scaffold: {offenders}"

def test_old_scaffold_geometry_module_is_gone():
    assert not (PKG / "scaffold" / "geometry.py").exists()
```

- [ ] **Step 2: Run to verify it passes** (Task 1 already satisfied both conditions, so this is a guard, not a red-first cycle).

Run: `/opt/miniconda3/bin/python -m pytest tests/test_geometry_layering.py -v`
Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_geometry_layering.py
git commit -m "test: guard against re-coupling M4 geometry to the scaffold package"
```

---

## Self-Review

1. **Coverage:** Goal = decouple + single source. Task 1 moves + repoints + deletes (single source, decoupled); Task 2 pins it. Global constraint "leave design.py alone" has no task touching design.py — correct. ✅
2. **Step scan:** Each step is one mechanical action with a checkable result; the only code blocks are the two small new tests (behavior the move does not determine) — no transcript of the moved functions (they move verbatim via `git mv`). ✅
3. **Type consistency:** `ca_coordinates(str)->np.ndarray` and `aligned_rmsd(np.ndarray, np.ndarray)->float` are quoted once in the Interfaces block and never re-signed elsewhere. ✅
4. **Review Focus:** all five items are pinned to a task step (1b, Task 2, moved trajectory/short-record cases, Task-1 Step 3, 1b). ✅
5. **Proportion:** plan is short relative to the ~11 one-line edits + one `git mv` it directs; the bulk is the two guard tests, which are the only new behavior. ✅
