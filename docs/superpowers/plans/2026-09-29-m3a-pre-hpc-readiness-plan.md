# Implementation Plan: M3a pre-HPC readiness (laptop, GPU-free)

> Recovered verbatim from the `/ecc:plan` output of session `6e105746` (2026-09-29), which
> ran inline and was never written to disk. The plan ended at **WAITING FOR CONFIRMATION**
> and was never confirmed or executed. Phase headings were added so each phase has a
> stable anchor; the content is unchanged.

## Grounding findings

- **No end-to-end driver exists** — M2 and M3a both stop at library functions
  (`run_scaffold_generation`, `run_selection`); callers hand-compose. M3a's is a
  *documented, accepted* gap (spec §4.7). So there is currently **no way to run M3a
  end-to-end** except wiring four functions by hand.
- **A mirror pattern exists**: `preparation/pilot.py` (a gated end-to-end "pilot" driven by
  an integration test) and `preparation/runner.py` (`run_checked`/`run_recorded` with
  `file_record` hashing, per-step timeouts).
- **No input data locally** — no TCGA-GBM MAF, no HLA table, no proteome, and **no M2 pool
  export**. A real M3a run needs a real M2 pool, which needs TCGA data you'd have to
  acquire. MHCflurry (M2's tool) is CPU, so M2 *can* run on the laptop once data lands —
  but nothing's here.

## Requirements restatement

Everything that de-risks and enables the first real HPC run of M3a, done now on the 8 GB M2
with no GPU. The real FrameDiff/ProteinMPNN/ESMFold path can't execute here (ESMFold alone
exceeds 8 GB), so the goal is **readiness, not a real run**: an invokable end-to-end driver,
a fail-fast preflight, a reproducible environment recipe, and an operator runbook — all
TDD'd against the existing fake adapters.

## Patterns to mirror

| Category | Source | Pattern |
|---|---|---|
| Gated end-to-end runner | `src/antigenify_surface/preparation/pilot.py` (`run_provider_pilot`) | compose steps, write evidence, drive from a gated integration test |
| Subprocess + hashing + timeout | `preparation/runner.py:9,27,34` (`run_checked`, `file_record`, `run_recorded`) | per-step timeout; hash finalized outputs by absolute path |
| Injected-adapter pipeline | `scaffold/pipeline.py` (`run_scaffold_generation`) | driver selects real-vs-fake builders, passes them in |
| Provenance freeze | `scaffold/provenance.py` (`freeze_scaffold_inputs`) | driver threads the pool sha + tool versions through |
| Gate discipline | `tests/integration/test_scaffold_pipeline.py` (`RUN_SCAFFOLD`) | fail loudly, never skip, when tools requested-but-absent |

## Phases

### Phase 1 — Preflight check (`scaffold/preflight.py`)

A pure-logic environment probe: weights present? `esm`/`torch`/vendored deps importable? GPU
visible? a valid M2 pool at the given path? Returns a structured report naming exactly what's
missing and how to fix it (reuses `vendored.require` and the builders' import guards). Fully
unit-testable GPU-free. *Turns the current "unusable 20 minutes in" into "missing X, here's
the fix" up front.*

### Phase 2 — Per-patient run driver (`scaffold/driver.py`)

The load→freeze→run→export composition spec §4.7 left out, for **one patient**:
`load_epitope_pool` → `freeze_scaffold_inputs` → `run_scaffold_generation` →
`export_patient_designs`, plus writing a small run report (yield, scRMSD distribution,
ledger). Adapters are selected by a `real` vs `fake` flag so it's TDD'd end-to-end with the
fakes and swaps to real builders on HPC. Designed to run **backbone-gen and refold as
separate steps** — the concrete, testable mitigation for the deferred dead-ESMFold-load
(#2), no blind monkeypatch. Per-step timeout mirrors `runner.py` (closes #6).

### Phase 3 — Environment recipe + operator runbook

A tested `environment.yml` reconciling `vendor/se3_diffusion/se3.yml` ∪ `fair-esm` ∪ the
project (the pip extra is insufficient — GPUtil/openfold/biotite/tree/pandas), and
`docs/scaffold-hpc-runbook.md` consolidating the scattered docstring limitations into one
place: env setup, the separate-process workaround, arming `RUN_SCAFFOLD`, and how to read
the yield.

### Phase 4 — (conditional) stage real input

Only if you can drop a TCGA-GBM MC3 MAF + HLA table + Ensembl proteome locally: run M2 on
CPU (MHCflurry) to produce one real pool export, giving M3a genuine day-one input.
**Blocked on data acquisition** — surfaced, not assumed.

## Files to change

| File | Action | Why |
|---|---|---|
| `src/antigenify_surface/scaffold/preflight.py` | CREATE | fail-fast environment probe |
| `src/antigenify_surface/scaffold/driver.py` | CREATE | one-patient end-to-end entrypoint |
| `tests/test_scaffold_preflight.py`, `tests/integration/test_scaffold_driver.py` | CREATE | TDD both, GPU-free with fakes |
| `environment.yml` | CREATE | reproducible HPC env |
| `docs/scaffold-hpc-runbook.md` | CREATE | operator runbook |
| `src/antigenify_surface/scaffold/__init__.py` | UPDATE | export `run_driver`/`preflight` |

## Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Driver's real-adapter path stays unexercised until HPC | High (inherent) | keep the real/fake seam identical to `pipeline.py`'s injected adapters; preflight covers the env gap |
| `environment.yml` unverifiable without the HPC/CUDA env | Medium | derive from the vendored `se3.yml` (already pinned); mark it "validate on first HPC run" |
| Phase 4 blocked / no data | High | treat as conditional; Phases 1–3 deliver full value without it |
| Scope drift toward a full cohort scheduler | Medium | single-patient driver only; respect the recorded "no cohort runner" deviation |

## Complexity

**Medium** — Phase 1 Small, Phase 2 Medium, Phase 3 Small (docs/config), Phase 4 conditional.

Sequence **1 → 2 → 3**, with 4 only if TCGA data can be staged. Everything is laptop-TDD'able
except the two inherently-HPC validations (real adapters, the CUDA env), which are explicitly
marked "validate on first run."
