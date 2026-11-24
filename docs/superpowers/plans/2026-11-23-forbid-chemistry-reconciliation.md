# Forbid Provider Chemistry Reconciliation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make provider chemistry reconciliation refuse — rather than classify-and-keep — the two forbidden outcomes, so a structure with a provider-reconstructed heavy atom (`RECONSTRUCTED`) or a replaced source hydrogen (`HYDROGEN_REPLACED`) is rejected from the corpus, upholding the cardinal rule's ban on reconstruction and hydrogen stripping.

**Architecture:** `preparation/reconciliation.py` currently returns `Outcome.RECONSTRUCTED` (a provider heavy atom with no source name/coordinate match) and `Outcome.HYDROGEN_REPLACED` (a dropped source hydrogen), and `preparation/chemistry.py._map_prepared_records` stamps those on each atom and continues. This plan makes both outcomes raise at classification time — exactly as `classify_dropped_atom` already raises on a dropped *heavy* atom (`reconciliation.py:77-79`) — so the structure fails preparation and is excluded. `RETAINED` (including position-preserving renames like C-terminal O→OT1) and `ADDED_HYDROGEN` (normal PDB2PQR protonation) stay legitimate and unchanged. Downstream reconstructed-atom masking (`bundle.py.apply_reconstructed_mask`) and the replaced-hydrogen counters become unreachable for surviving structures and are simplified. Retraction/governance docs are updated to describe reconciliation as removed, not live-under-review.

**Tech Stack:** Python 3 (`antigenify_surface`), NumPy, pytest.

**Spec:** Self-specifying from the 2026-11-23 decision "forbid chemistry reconciliation, Option A (pure forbid)". Governing context: `docs/corpus-expansion-diagnostics.md` (classes reconstruction + hydrogen stripping as forbidden), `docs/training.md` (cardinal rule), `reports/corpus-rerun/RETRACTED.md` (names reconciliation as a cause, previously "under review"). Builds on branch `fix/mesh-regularization-cardinal-rule`.

## Global Constraints

- **Cardinal rule (verbatim, `docs/training.md`):** "No radius restarts / mesh repairs / hydrogen stripping / parameterization fallbacks." Accepting a provider-reconstructed heavy atom is reconstruction; accepting a dropped/replaced source hydrogen is hydrogen stripping. Both are forbidden on the corpus/preparation path.
- **Scope = Option A (pure forbid).** Forbid `RECONSTRUCTED` and `HYDROGEN_REPLACED` only. KEEP `RETAINED` (incl. coordinate-preserving renames) and `ADDED_HYDROGEN` (protonation) exactly as they are. Do NOT add terminal-atom naming reconciliation (that is a separate future change the diagnostics contemplates).
- **GPU-free guarantee:** every test runs with no GPU and no external provider; call the `classify_*` functions directly with synthetic atom dicts as `tests/test_reconciliation.py` does. Any real-structure corpus re-run is out-of-band.
- **Interpreter:** `/opt/miniconda3/bin/python -m pytest`.
- **Reject at classification time**, mirroring `classify_dropped_atom`'s existing `RuntimeError` on a dropped heavy atom — do not invent a new rejection channel.

## Review Focus

- **`RETAINED` and `ADDED_HYDROGEN` must still be accepted** — the change must reject only the two forbidden outcomes, not legitimate renames or protonation. Pinned in Task 1.
- **A position-preserving terminal rename (O→OT1 at the same coordinate) must still map to `RETAINED`**, not be rejected as reconstruction. Pinned in Task 1.
- **The rejection must propagate to structure exclusion**, not be swallowed — `_map_prepared_records` raises and the structure fails preparation. Pinned in Task 2.
- **No now-unreachable code left asserting the old behavior** (reconstructed-mask path, replaced-hydrogen counters, provenance fields). Pinned in Task 2.
- **Reconciliation can't silently return to classify-and-keep.** Pinned in Task 3 (guard).
- **No committed doc may still describe reconciliation as a live/under-review acceptance** once it is removed. Pinned in Task 4.

---

### Task 1: Reject the two forbidden outcomes in `reconciliation.py`

**Files:**
- Modify: `src/antigenify_surface/preparation/reconciliation.py` (the `RECONSTRUCTED` return at `:66`; the `HYDROGEN_REPLACED` return at `:76`)
- Test: `tests/test_reconciliation.py`

**Interfaces:**
- Produces: `classify_provider_atom(provider, candidates, candidate_indices)` raises `RuntimeError` (message naming the atom, e.g. "provider reconstructed heavy atom: {name} — forbidden under the cardinal rule") where it previously returned `(Outcome.RECONSTRUCTED, None)`. `classify_dropped_atom(source)` raises `RuntimeError` ("provider replaced source hydrogen: {name} — forbidden") where it previously returned `Outcome.HYDROGEN_REPLACED`. `RETAINED` and `ADDED_HYDROGEN` returns are unchanged.
- The `Outcome` enum members `RECONSTRUCTED`/`HYDROGEN_REPLACED` may be kept for message/reference or removed — see Task 2; Task 1 only changes control flow.

- [ ] **Step 1: Write the failing tests**

```python
def test_reconstructed_heavy_atom_is_rejected():
    # provider heavy atom with no name match and no coordinate match among candidates
    with pytest.raises(RuntimeError, match="reconstructed heavy atom"):
        classify_provider_atom(provider=heavy_no_match, candidates=[...], candidate_indices=[...])

def test_replaced_source_hydrogen_is_rejected():
    with pytest.raises(RuntimeError, match="replaced source hydrogen"):
        classify_dropped_atom(dropped_hydrogen_source)

def test_retained_rename_and_added_hydrogen_still_accepted():
    # coordinate-preserving heavy rename -> (RETAINED, idx); provider-only hydrogen -> (ADDED_HYDROGEN, None)
    assert classify_provider_atom(rename_provider, [...], [...])[0] is Outcome.RETAINED
    assert classify_provider_atom(new_hydrogen, [...], [...])[0] is Outcome.ADDED_HYDROGEN
```

- [ ] **Step 2: Run tests to verify they fail** — `/opt/miniconda3/bin/python -m pytest tests/test_reconciliation.py -k "rejected or still_accepted" -v` (reject tests fail: old code returns an Outcome).

- [ ] **Step 3: Make the two forbidden paths raise.** Replace `return Outcome.RECONSTRUCTED, None` (`:66`) with a `RuntimeError` naming the atom; replace `return Outcome.HYDROGEN_REPLACED` (`:76`) with a `RuntimeError`. Leave the `RETAINED`/`ADDED_HYDROGEN` paths and the coordinate-match logic untouched. Update any existing `test_reconciliation.py` cases that asserted the old `RECONSTRUCTED`/`HYDROGEN_REPLACED` returns to assert the raise instead.

- [ ] **Step 4: Run tests to verify they pass** — `/opt/miniconda3/bin/python -m pytest tests/test_reconciliation.py -v`.

- [ ] **Step 5: Commit** — `fix: reject reconstructed heavy atoms and replaced hydrogens in reconciliation`.

---

### Task 2: Propagate the rejection through `chemistry.py` and retire dead paths

**Files:**
- Modify: `src/antigenify_surface/preparation/chemistry.py` (`_map_prepared_records`, around `:194` and `:241-265`)
- Modify (decide): `src/antigenify_surface/descriptors/bundle.py` (`apply_reconstructed_mask` `:88`, its call `:248-249`)
- Test: `tests/test_descriptor_bundle.py`, `tests/test_legacy_features.py`

**Interfaces:**
- Consumes: the now-raising `classify_provider_atom`/`classify_dropped_atom` from Task 1.
- Produces: `_map_prepared_records` unchanged in signature; a structure containing a reconstructed heavy atom or a replaced hydrogen now raises out of this function (structure excluded). The `replaced_hydrogens` counter / `dropped_protein_atoms` provenance (`:241-245,:265`) is simplified or removed since it can only be 0 for a surviving structure.

- [ ] **Step 1: Write/adjust the failing test.** A synthetic source+provider record set where the provider adds a heavy atom (or drops a source hydrogen) makes `_map_prepared_records` raise `RuntimeError`. Confirm a clean set (all `RETAINED`/`ADDED_HYDROGEN`) still returns `PreparedAtoms`.

- [ ] **Step 2: Run to verify it fails** against current behavior (pre-Task-1 it classified; post-Task-1 the raise may already propagate — confirm the test asserts exclusion, not a stale provenance count).

- [ ] **Step 3: Simplify dead paths.** Remove or reduce the `replaced_hydrogens` loop/`dropped_protein_atoms` provenance that assumed `HYDROGEN_REPLACED` survives; the dropped-atom loop now simply lets `classify_dropped_atom` raise. Decide `apply_reconstructed_mask`: no reconstructed atom can survive, so the mask input is always all-False — leave it as defensive (document) or remove it and its `bundle.py:248-249` use. State the choice in the report. Update `tests/test_descriptor_bundle.py`/`tests/test_legacy_features.py` cases that constructed reconstructed/replaced atoms to expect exclusion.

- [ ] **Step 4: Run tests to verify they pass** — targeted files, then confirm no regression.

- [ ] **Step 5: Commit** — `refactor: exclude structures needing chemistry reconciliation; retire reconstructed-atom handling`.

---

### Task 3: Architectural guard — reconciliation stays forbidden

**Files:**
- Create: `tests/test_no_chemistry_reconciliation.py`

**Interfaces:**
- Consumes: nothing at runtime beyond importing `reconciliation`.
- Produces: a standing guard mirroring `tests/test_no_mesh_repair_on_strict_path.py` / `test_geometry_layering.py` style.

- [ ] **Step 1: Write the guard tests.**
```python
def test_reconstructed_heavy_atom_is_refused():
    with pytest.raises(RuntimeError):
        classify_provider_atom(provider=heavy_no_match, candidates=[...], candidate_indices=[...])

def test_replaced_source_hydrogen_is_refused():
    with pytest.raises(RuntimeError):
        classify_dropped_atom(dropped_hydrogen_source)

def test_legitimate_outcomes_preserved():
    # RETAINED (coordinate rename) and ADDED_HYDROGEN still return, not raise
```
- [ ] **Step 2: Run** — passes against the Task-1 tree; verify it fails if a forbidden path is reverted to a return (describe the check, don't commit it).
- [ ] **Step 3: Commit** — `test: guard that chemistry reconciliation stays forbidden`.

---

### Task 4: Reconcile claims and governance docs

**Files:**
- Modify: `reports/corpus-rerun/RETRACTED.md`, `reports/corpus-rerun/SUMMARY.md` (banner)
- Modify: `docs/corpus-expansion-diagnostics.md`, `docs/training.md`
- Test: extend `tests/test_corpus_status_of_record.py` or add a small doc-consistency assertion

**Interfaces:**
- Produces: docs that describe chemistry reconciliation as REMOVED (rejected on the strict path), not "still live / under review".

- [ ] **Step 1: Write/extend the failing test.** Assert `RETRACTED.md` no longer calls reconciliation "still live" / "under review" and states it has been removed; assert the diagnostics "currently classifies rather than raises" note is updated to "now rejects".
- [ ] **Step 2: Run to verify it fails.**
- [ ] **Step 3: Update the docs.** RETRACTED.md: reconciliation is now rejected (cite this branch); drop "under review". SUMMARY banner: reflect both forbidden ops now removed. diagnostics.md: flip the pilot-era "currently classifies" notes to "now rejects (forbidden)"; the corpus is fully acquisition-dominated. training.md: the cardinal-rule statement now matches code for both mesh repair and reconciliation.
- [ ] **Step 4: Run tests to verify they pass.**
- [ ] **Step 5: Commit** — `docs: record chemistry reconciliation removed; reconcile cardinal-rule docs`.

## Acceptance (out-of-band, not a unit step)

With providers available, re-run strict preparation and record the honest eligible-group count (expected at or below the pilot's 2 groups, since reconstruction/replacement structures are now excluded). Do not re-introduce reconciliation to lift it.

## Self-Review

- **Spec coverage:** decision "forbid chemistry reconciliation (Option A)" → reject both forbidden outcomes (Task 1), propagate + retire dead paths (Task 2), guard (Task 3), docs (Task 4).
- **Review Focus:** RETAINED/ADDED_HYDROGEN preserved (Task 1), coordinate rename preserved (Task 1), rejection→exclusion (Task 2), dead-path removal (Task 2), guard (Task 3), doc accuracy (Task 4) — all pinned.
- **Type consistency:** `classify_*` signatures unchanged (behavior changes to raising); `Outcome` enum members' fate decided in Task 2.
- **Proportion:** anchors + test names/assertions, no transcribed bodies.
