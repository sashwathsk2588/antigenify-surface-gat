> **IMPLEMENTED & EXERCISED ON REAL HARDWARE; NOT RE-VERIFIED ON CURRENT HEAD (2026-11-27).** The ESMFold/fair-esm config-repair is implemented in `src/antigenify_surface/scaffold/refold.py` (`esm_compat.ensure_esmfold_importable()` at :133, before the `esmfold_v1()` call at :134, with `ImportError`/`ValueError` handling at :135–160) and also guards the backbone path (`ensure_esmfold_importable()` at `backbone.py:103`, before the vendored `Sampler` builds ESMFold). It is covered GPU-free by `tests/test_scaffold_refold.py`, `tests/test_scaffold_esm_compat.py`, and `tests/test_scaffold_backbone.py`. **Exercised against real fair-esm:** on an A40 (2026-11-20/21) the repair applied (`repair was applied: True`) and all 240 sequences refolded with 0 refold failures, reproduced on a second host (`docs/evidence/2026-11-21-a40/README.md:70-71,80-83`). **Limits:** the unit tests exercise only a *synthetic stand-in* of fair-esm's config shape (`esm_compat.py:12`), and the A40 run predates later changes — the real-fair-esm path is **not re-verified on current HEAD**. **M3a is NOT unblocked by this:** 0 of 240 designs met the 2.0 Å scRMSD threshold (`README.md:84,103`); a working refold is not design acceptance, and per that evidence 0/240 is "not a verdict on the method", only the first measured yield.

# Plan: Phase 3 — the fair-esm / Python 3.11 ESMFold blocker

**Complexity**: Medium
**Branch**: chore/agent-team-and-runpod-consistency

## Summary

`import esm.esmfold.v1.esmfold` raises `ValueError` at `esm/esmfold/v1/trunk.py:35` under
Python 3.11: fair-esm 2.0.0 declares a dataclass field defaulting to another dataclass
instance, and a non-frozen `@dataclass` has `__hash__ is None`, which modern
`dataclasses` rejects as a mutable default. Python 3.9.6 accepts the pattern; 3.11 and
3.13 reject it; 3.10 was never tested. The project requires Python `>=3.11`
(`pyproject.toml:9`) and fair-esm 2.0.0 is the newest release on PyPI, so neither the
Python floor nor the pin can move. ESMFold is needed by both driver steps, so neither
completes.

Chosen route: repair the dataclass default at runtime from the project's own code.
fair-esm is a pip dependency in site-packages, not under `vendor/`, so this modifies no
pinned snapshot and ships no adapted third-party code. Rejected: a separate <=3.10
subprocess (the refold is per-sequence inner-loop work, so the serialization boundary is
costly), and vendoring a patched fair-esm (collides with never-modify-`vendor/` and
raises a licence question).

## Patterns to mirror

| Category | Source | Pattern |
|---|---|---|
| Two-call-site import repair | `src/antigenify_surface/scaffold/vendored.py:31` | `ensure_importable()` — idempotent, called at each boundary needing it, keeps the window small, returns what it touched |
| Loud failure | `src/antigenify_surface/scaffold/vendored.py:18` | `require()` — absent tool becomes an actionable `RuntimeError` naming the fix |
| Cleanup on failure | `src/antigenify_surface/scaffold/refold.py:128,135-136` | Record prior state; restore only if this call changed it |
| GPU-free stand-ins | `tests/test_scaffold_refold.py:142` | Fake `esm`/`torch` modules with an `on_load` hook fired inside `esmfold_v1` |
| The approach itself | `src/antigenify_surface/scaffold/backbone.py:72-73` | Already documents stubbing `esm.pretrained.esmfold_v1` around `Sampler(...)` |

## The two call sites

Any fix must cover both, or it repairs `designs` and leaves `backbones` broken:

1. `src/antigenify_surface/scaffold/refold.py:131` — `esm.pretrained.esmfold_v1()` for the real refold.
2. `vendor/se3_diffusion/experiments/inference_se3_diffusion.py:125` — inside `Sampler.__init__`, reached from `src/antigenify_surface/scaffold/backbone.py:123`. **`vendor/` must not be modified**, so the repair must be applied before the `Sampler` is constructed.

## Files to change

| File | Action | Why |
|---|---|---|
| `src/antigenify_surface/scaffold/refold.py` | UPDATE | Task 1 error handling; Task 2 call the repair before line 131 |
| `src/antigenify_surface/scaffold/backbone.py` | UPDATE | Task 2 call the repair before `Sampler(...)` at line 123 |
| new module under `src/antigenify_surface/scaffold/` | CREATE | Task 2 the repair itself |
| `tests/test_scaffold_refold.py` | UPDATE | Task 1 and 2 GPU-free coverage |

## Tasks

### Task 1: widen the failure handling that this ValueError escapes

- **Action**: `refold.py:132` catches only `ImportError`. The real failure is a
  `ValueError`, so it propagates uncaught **and** skips the `sys.path` cleanup at
  135-136, leaving the vendored snapshot shadowing top-level `data`, `model`, `config`,
  `analysis`, `experiments` for the rest of the process. Widen the catch, keep the
  cleanup, raise the project's actionable error.
- **Mirror**: `refold.py:128,135-136` cleanup discipline; `vendored.py:18` message style.
- **Validate**: GPU-free test using the `tests/test_scaffold_refold.py:142` fixture whose
  `on_load` raises `ValueError`; assert the snapshot is removed from `sys.path` and a
  `RuntimeError` names the cause.
- **Independent of the route** — worth landing regardless of how the blocker is resolved.

### Task 2: the runtime dataclass repair

- **Action**: one idempotent function in a new scaffold module that repairs
  `StructureModuleConfig`'s field default, called before both `esmfold_v1()` call sites.
- **Mirror**: `ensure_importable()`'s exact shape — idempotent, called at both
  boundaries, loud when it cannot do its job.
- **Validate**: GPU-free tests asserting (a) the post-repair config's field values are
  value-identical to fair-esm's intended defaults, field by field; (b) calling twice is a
  no-op; (c) a fair-esm without the flaw is left untouched.
- **Depends on Task 1** (shares `refold.py`).

## Validation

```bash
/opt/miniconda3/bin/python -m pytest -q
```

Expect `507 passed, 5 skipped` plus the new tests. That interpreter specifically: there is
no `.venv`, bare `python3` is 3.15 without pytest, and `/usr/local/bin/python3` lacks
`torch_geometric`.

## What would have to be true for this fix to be trusted

1. **Import succeeds** — provable GPU-free. Tasks 1-2 deliver it.
2. **The repaired config is value-identical to fair-esm's intent** — provable GPU-free,
   and the only defence against silent wrongness. A wrong default would build ESMFold
   with a wrong config and could yield plausible-looking garbage, which is worse than
   today's loud failure.
3. **ESMFold loads real weights and folds a sequence** — **not** provable without a GPU
   and the 7.87 GiB weight cache. This is runbook section 6's gated test and stays open.

So Phase 3 can honestly deliver "ESMFold imports and is configured as fair-esm intended."
It cannot deliver "the refold works." Runbook 1.5's bar is untouched: the environment
stays unvalidated until section 6 passes on a GPU node.

## Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Repair produces a wrong config, giving silent bad structures | Medium — the main danger | Task 2 field-by-field equality assertion; a wrong value must fail a GPU-free test |
| Fix covers `designs` but not `backbones` | High if only one call site is wired | Both named above; reviewer checks both |
| `sys.path` left polluted on this failure mode | Already happening today | Task 1 |
| Written up as "M3a fixed" | Medium | Claim-discipline audit; the three-point trust statement above |

## Acceptance

- [ ] `refold.py` handles the non-`ImportError` failure and restores `sys.path`
- [ ] Repair called before **both** `esmfold_v1()` call sites
- [ ] Repaired config asserted value-identical to fair-esm's defaults, GPU-free
- [ ] Idempotent; no-op on a fair-esm without the flaw
- [ ] `vendor/` untouched; fair-esm licence checked
- [ ] Suite green; new tests GPU-free; `RUN_SCAFFOLD` tests still fail loudly
- [ ] No text claims the refold works or that M3a is unblocked

## Out of scope

Running M3a, any GPU work, provisioning Runpod resources, and the section 6 gated tests.
The pod and network volume from the 2026-11-18 session were deleted; Phase 3 is entirely
GPU-free.
