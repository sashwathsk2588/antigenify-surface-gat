# Mesh-Regularization Cardinal-Rule Reconciliation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove `regularize_mesh` (mesh repair) from the strict corpus/descriptor path so non-manifold MSMS meshes are *rejected* not *repaired*, and retract the corpus-rerun "benchmark gate PASSED (11 groups, frozen)" claim that depended on it — restoring the documented strict baseline (`corpus-pilot`: blocked, 2 groups) and the cardinal integrity rule.

**Architecture:** The strict path currently calls `regularize_mesh(vertices, faces)` at two sites (`descriptors/bundle.py:236`, `preparation/raw.py:257`), which merges vertices, **removes degenerate faces**, and **fixes normals** before `mesh_descriptors` → `_validated_mesh` validates the (now-repaired) manifold. We delete those two upstream repair calls so the raw MSMS mesh flows straight into `mesh_descriptors`, whose existing `_validated_mesh` (`descriptors/mesh.py:125`) raises on degenerate/non-manifold meshes — reproducing the pre-regularization exclusion behavior. `regularize_mesh` stays in the tree but off every strict path, protected by an architectural guard test. The corpus-rerun evidence and the two reconciling docs are corrected to match.

**Tech Stack:** Python 3 (package `antigenify_surface`), NumPy, SciPy (`cKDTree`), trimesh (only inside the now-off-path `regularize.py`), pytest.

**Spec:** This plan is self-specifying from the decision recorded on 2026-11-23 ("Forbid — retract the claim"); the governing evidence is `reports/corpus-pilot/release.json` (strict baseline: blocked, 2 groups), `reports/corpus-rerun/SUMMARY.md` + `release.json` (the retracted claim), `docs/corpus-expansion-diagnostics.md`, and `docs/training.md` (the cardinal rule).

## Global Constraints

- **Cardinal integrity rule (verbatim, `docs/training.md`):** "No radius restarts / mesh repairs / hydrogen stripping / parameterization fallbacks." Mesh regularization (degenerate-face removal, normal fixing) is an instance of "mesh repairs" and is therefore forbidden on any corpus/descriptor path.
- **No-overclaiming cardinal rule:** no committed artifact may assert a benchmark gate PASSED / `status: frozen` / `benchmark_eligible: true` that was produced by a forbidden operation. The corpus status of record is `reports/corpus-pilot/release.json` (blocked, 2 groups).
- **GPU-free guarantee:** every test added here runs with no GPU and no external provider (MSMS/APBS/PDB2PQR); use synthetic in-memory meshes (e.g. `trimesh.creation.icosphere`) as the existing `tests/test_regularize.py` does. The real-structure corpus re-run (providers + cluster) is an out-of-band acceptance check, not a unit step.
- **Interpreter:** run the suite with `/opt/miniconda3/bin/python -m pytest` (this repo has no `.venv`).
- **Do not modify** `regularize.py`'s behavior or delete it — it remains available for non-strict/experimental use; only its *use on the strict path* is removed.

## Review Focus

- **A clean, already-valid MSMS mesh must still succeed** once regularization is gone — the de-wiring must not reject the structures (`1CRN_A`, `1UBQ_A`) that passed strict preparation pre-regularization. Pinned in Task 1 (clean-mesh-passes test) and Task 2.
- **Owner/array alignment after removing the reg→raw vertex remap** — `bundle.py:241-247` remaps `owners` by nearest regularized vertex; with raw vertices this must become an identity mapping, not a silent misalignment of per-vertex owners. Pinned in Task 1.
- **A degenerate/non-manifold mesh must raise (→ exclusion), never be silently cleaned** at both strict sites. Pinned in Tasks 1 and 2.
- **Regularization must not creep back onto the strict path** via a future import. Pinned in Task 3 (architectural guard).
- **No committed `release.json` or report may still read as a passing/frozen gate** without a recorded stance change. Pinned in Task 4.

---

### Task 1: Remove regularization from `compute_descriptors` (bundle.py)

**Files:**
- Modify: `src/antigenify_surface/descriptors/bundle.py` (drop `regularize_mesh` import at `:15`; replace the regularize+remap block at `:236-247`)
- Test: `tests/test_descriptor_bundle.py`

**Interfaces:**
- Consumes: `parse_msms_mesh`, `map_msms_owners`, `mesh_descriptors` (unchanged; `mesh_descriptors` already validates via `_validated_mesh`).
- Produces: `compute_descriptors(atoms, work, config)` unchanged in signature; it now passes the **raw** MSMS `vertices, faces` to `mesh_descriptors` and assigns `owners` directly (no nearest-vertex remap). `MERGE_TOLERANCE_ANGSTROM` import is removed if it becomes unused.

- [ ] **Step 1: Write the failing tests**

```python
def test_compute_descriptors_rejects_degenerate_mesh(monkeypatch, ...):
    # Arrange compute_descriptors to reach the mesh step with a mesh containing a
    # degenerate triangle (patch parse_msms_mesh to return an icosphere + [[0,0,1]]).
    with pytest.raises(ValueError, match="degenerate triangle"):
        compute_descriptors(atoms, work, config)

def test_compute_descriptors_does_not_regularize(monkeypatch, ...):
    # Spy on regularize.regularize_mesh; it must never be called.
    called = {"n": 0}
    monkeypatch.setattr("antigenify_surface.descriptors.regularize.regularize_mesh",
                        lambda *a, **k: called.__setitem__("n", called["n"] + 1))
    # a clean icosphere mesh path succeeds and owners stay aligned to raw vertices
    result = compute_descriptors(atoms, work, config)
    assert called["n"] == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/opt/miniconda3/bin/python -m pytest tests/test_descriptor_bundle.py -k "degenerate or regularize" -v`
Expected: FAIL (clean mesh currently regularizes; degenerate currently repaired to pass).

- [ ] **Step 3: Remove the regularize+remap block**

In `compute_descriptors`, delete `reg_vertices, reg_faces, mesh_regularization = regularize_mesh(...)` and the `cKDTree(...).query(...)` / `displacement.max()` guard / `owners = owners[nearest]` remap (`:236-244`). Call `mesh_descriptors(vertices, faces)` and `sample_dx(..., vertices)` on the raw mesh; `owners` is used as returned by `map_msms_owners`. Remove the `regularize_mesh` import (`:15`) and `MERGE_TOLERANCE_ANGSTROM` if now unused. Drop `mesh_regularization` from any provenance it fed.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/opt/miniconda3/bin/python -m pytest tests/test_descriptor_bundle.py -v`
Expected: PASS (adjust any existing bundle test that asserted a regularized vertex count to assert the raw count / exclusion).

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/descriptors/bundle.py tests/test_descriptor_bundle.py
git commit -m "fix: reject non-manifold meshes in compute_descriptors instead of repairing"
```

---

### Task 2: Remove regularization from `generate_surface_artifacts` (raw.py)

**Files:**
- Modify: `src/antigenify_surface/preparation/raw.py` (drop `regularize_mesh` import at `:175`; replace `:257-261`)
- Test: `tests/test_raw_preparation.py` (or the existing raw-path test module)

**Interfaces:**
- Consumes: `parse_msms_mesh`, `mesh_descriptors`, `validate_analytical_area` (unchanged).
- Produces: `generate_surface_artifacts(full_atoms, work, config)` unchanged in signature; the `mesh_validation` stage now runs `mesh_descriptors(vertices, faces)` on the raw mesh and records `vertices`/`faces` counts without a `regularization` field.

- [ ] **Step 1: Write the failing test**

```python
def test_generate_surface_artifacts_rejects_degenerate_mesh(monkeypatch, ...):
    # Patch parse_msms_mesh to yield a mesh with a degenerate triangle at the
    # mesh_validation stage; the attempt must fail at that stage, not be repaired.
    status = generate_surface_artifacts(full_atoms, work, config)
    assert status["stage"] == "mesh_validation" and status["status"] == "failed"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/opt/miniconda3/bin/python -m pytest tests/test_raw_preparation.py -k degenerate -v`
Expected: FAIL (mesh currently repaired and attempt proceeds past mesh_validation).

- [ ] **Step 3: De-wire the mesh_validation stage**

Replace `reg_vertices,reg_faces,regularization = regularize_mesh(vertices,faces)` + `mesh_descriptors(reg_vertices,reg_faces)` (`:257-258`) with `_,areas = mesh_descriptors(vertices,faces)` on the raw mesh. Drop `regularization=regularization` from the `validation.update(...)` at `:261`. Remove the import at `:175`.

- [ ] **Step 4: Run test to verify it passes**

Run: `/opt/miniconda3/bin/python -m pytest tests/test_raw_preparation.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/preparation/raw.py tests/test_raw_preparation.py
git commit -m "fix: reject non-manifold meshes in generate_surface_artifacts instead of repairing"
```

---

### Task 3: Architectural guard — regularization stays off the strict path

**Files:**
- Create: `tests/test_no_mesh_repair_on_strict_path.py`

**Interfaces:**
- Consumes: nothing from earlier tasks at runtime; it reads the source of `descriptors/bundle.py`, `descriptors/mesh.py`, and `preparation/raw.py`.
- Produces: a standing guard (mirrors the existing re-coupling guard added in commit `61bac45`).

- [ ] **Step 1: Write the failing-then-passing guard test**

```python
STRICT_PATH_MODULES = [
    "src/antigenify_surface/descriptors/bundle.py",
    "src/antigenify_surface/descriptors/mesh.py",
    "src/antigenify_surface/preparation/raw.py",
]

def test_strict_path_does_not_reference_regularize_mesh():
    for rel in STRICT_PATH_MODULES:
        src = (REPO_ROOT / rel).read_text()
        assert "regularize_mesh" not in src, f"{rel} re-couples mesh repair onto the strict path"

def test_regularize_module_still_exists():
    # regularize.py remains in the tree for non-strict/experimental use.
    import antigenify_surface.descriptors.regularize as r
    assert hasattr(r, "regularize_mesh")
```

- [ ] **Step 2: Run the guard**

Run: `/opt/miniconda3/bin/python -m pytest tests/test_no_mesh_repair_on_strict_path.py -v`
Expected: PASS once Tasks 1-2 land (and FAIL on any future re-import).

- [ ] **Step 3: Commit**

```bash
git add tests/test_no_mesh_repair_on_strict_path.py
git commit -m "test: guard the strict mesh path against mesh-repair re-coupling"
```

---

### Task 4: Retract the corpus-rerun gate claim

**Files:**
- Create: `reports/corpus-rerun/RETRACTED.md`
- Modify: `reports/corpus-rerun/SUMMARY.md` (retraction banner at top)
- Test: `tests/test_corpus_status_of_record.py`

**Interfaces:**
- Consumes: nothing. Reads `reports/corpus-rerun/*` and `reports/corpus-pilot/release.json`.
- Produces: a durable retraction marker and a test pinning the corpus status of record to `blocked`.

- [ ] **Step 1: Write the failing test**

```python
def test_corpus_rerun_is_retracted():
    assert (REPO_ROOT / "reports/corpus-rerun/RETRACTED.md").exists()
    banner = (REPO_ROOT / "reports/corpus-rerun/SUMMARY.md").read_text().splitlines()[0]
    assert "RETRACTED" in banner.upper()

def test_corpus_status_of_record_is_blocked():
    pilot = json.loads((REPO_ROOT / "reports/corpus-pilot/release.json").read_text())
    assert pilot["status"] == "blocked" and pilot["benchmark_eligible"] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/opt/miniconda3/bin/python -m pytest tests/test_corpus_status_of_record.py -v`
Expected: FAIL (no RETRACTED.md / no banner).

- [ ] **Step 3: Write the retraction**

`RETRACTED.md` states: the 11-group `frozen` result was produced by MSMS mesh regularization (`regularize_mesh`), which the cardinal rule forbids as mesh repair; the result is withdrawn as of 2026-11-23; the corpus status of record is `reports/corpus-pilot/release.json` (blocked, 2 groups); cite `docs/corpus-expansion-diagnostics.md` (acquisition-dominated). Add a one-line `> **RETRACTED (2026-11-23):** …` banner as the first line of `SUMMARY.md`. Leave `reports/corpus-rerun/release.json` in place as the evidence being retracted (do not edit the data; it is referenced by the retraction).

- [ ] **Step 4: Run test to verify it passes**

Run: `/opt/miniconda3/bin/python -m pytest tests/test_corpus_status_of_record.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add reports/corpus-rerun/RETRACTED.md reports/corpus-rerun/SUMMARY.md tests/test_corpus_status_of_record.py
git commit -m "docs: retract corpus-rerun gate claim built on forbidden mesh repair"
```

---

### Task 5: Reconcile the two governing docs

**Files:**
- Modify: `docs/corpus-expansion-diagnostics.md` (the stale "deliberately off the strict path" claim)
- Modify: `docs/training.md` (name mesh regularization explicitly under the cardinal rule)
- Test: `tests/test_docs_mesh_rule_consistency.py`

**Interfaces:**
- Consumes: nothing. Reads the two docs.
- Produces: a lightweight doc-consistency guard so the stale phrasing cannot silently return.

- [ ] **Step 1: Write the failing test**

```python
def test_diagnostics_does_not_claim_regularize_is_off_the_strict_path():
    txt = (REPO_ROOT / "docs/corpus-expansion-diagnostics.md").read_text()
    assert "deliberately off the strict path" not in txt

def test_training_rule_names_mesh_regularization():
    txt = (REPO_ROOT / "docs/training.md").read_text().lower()
    assert "regulariz" in txt  # the rule explicitly covers mesh regularization
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/opt/miniconda3/bin/python -m pytest tests/test_docs_mesh_rule_consistency.py -v`
Expected: FAIL.

- [ ] **Step 3: Correct the docs**

In `diagnostics.md`, replace the parenthetical that calls `regularize.py` "deliberately off the strict path" with the corrected fact: regularization had been wired *onto* the strict path (`bundle.py`, `raw.py`) and has now been removed (cite this plan); keep the acquisition-dominated conclusion, which now matches the code. In `training.md`, extend the cardinal-rule statement to name mesh regularization (degenerate-face removal / normal fixing) as an instance of the forbidden "mesh repairs."

- [ ] **Step 4: Run test to verify it passes**

Run: `/opt/miniconda3/bin/python -m pytest tests/test_docs_mesh_rule_consistency.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add docs/corpus-expansion-diagnostics.md docs/training.md tests/test_docs_mesh_rule_consistency.py
git commit -m "docs: reconcile mesh-regularization fact and cardinal rule across training/diagnostics"
```

---

## Acceptance (out-of-band, not a unit step)

With providers available (MSMS/APBS, cluster or pod — **not** GPU-free, so outside the suite), re-run strict corpus preparation and confirm it reproduces `reports/corpus-pilot/release.json`: `status: blocked`, 2 eligible groups (`1CRN_A`, `1UBQ_A`), `benchmark_eligible: false`. If the raw clean meshes no longer pass `_validated_mesh` at all (0 groups), that is the honest documented ceiling — record it; do not re-introduce repair to lift it.

## Self-Review

- **Spec coverage:** decision "Forbid — retract the claim" → code de-wiring (Tasks 1-2), keep-but-fence `regularize.py` (Task 3), retract the frozen/11-group claim (Task 4), fix the stale fact + rule wording (Task 5). All four consequences covered.
- **Review Focus:** clean-mesh-passes (Task 1 Step 1 second test, Task 2), owner remap→identity (Task 1 Step 3), degenerate→raise at both sites (Tasks 1-2), no re-coupling (Task 3), no standing passing/frozen claim (Task 4). All pinned.
- **Type consistency:** no new signatures introduced; `compute_descriptors`/`generate_surface_artifacts` keep their signatures. `regularize_mesh` referenced only in `regularize.py` + its own tests + the guard after Tasks 1-2.
- **Proportion:** plan specifies edits by line anchor and test names/assertions only — no transcribed bodies.
