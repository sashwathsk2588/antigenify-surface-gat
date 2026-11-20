# Evidence: 2026-11-20 Runpod A40 session

Artifacts from the pod session that first ran runbook 1.4 step 2 and the M3a
`backbones` step against the real vendored stack. Captured because runbook 1.5's
standing instruction is to produce this set on every pod session, so that a figure a
reader cannot check does not enter the repository.

All dates and times here are **UTC**.

**What the session did.** Built the `antigenify-scaffold` environment from
`environment.yml` at commit `5570eb9` on a fresh pod, ran runbook 1.3's CUDA checks and
1.4's two-step import smoke test, staged the ESMFold cache (2.2), ran preflight (3), then
ran the two-step driver (4.1). The `backbones` step **exited 0**; the `designs` step
**exited 1** on a defect this run discovered (see "The designs failure" below). The
section 6 gated tests were **not run**.

**Host.** Runpod A40, pod `ykoumwyw6jj9po`, data center **EU-SE-1**, driver 595.112.07,
host CUDA 13.2, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`.
`nvidia-smi.txt` reports 46068 MiB of device memory. This is a **different host and a
different data center** from the 2026-11-18 session (CA-MTL-1).

**How these files were taken.** The session ran 2026-11-20 00:49 (pod create) to 01:43:41
(`04-run.sh` finished). `capture-stamp.txt` records the capture at 01:45:48 — about two
minutes later, on the same live pod, not a restart.

- **Written by the session itself:** `00-bootstrap.log`, `01-env-create.log`,
  `01-verify-env.log`, `02-import-smoke.log`, `03-stage.log`, `04-run.log`, and
  everything under `out/`.
- **Produced at capture time:** `conda-list-export.txt`, `pip-freeze.txt`,
  `nvidia-smi.txt`, `torch-probe.txt`, `esmfold-cache-sha256.txt`, `repo-head.txt`,
  `out-sha256.txt`, `capture-stamp.txt`.

| File | What it is |
|---|---|
| `00-bootstrap.log` | `nvidia-smi`, the clone from a git bundle, the 2.1 weight checks, Miniforge install. |
| `01-env-create.log` | The `mamba env create` run. Carries `MAMBA_ENV_CREATE_EXIT=0 after 379s`. |
| `01-verify-env.log` | `pip install -e . --no-deps`, `pip check`, and runbook 1.3. Carries `Successfully installed antigenify-surface`, `No broken requirements found.`, `2.5.1.post303 \| built for CUDA 11.8`, `pytorch 2.5.1 cuda118_py311hb9b6578_303`, and `True 1 NVIDIA A40`. |
| `02-import-smoke.log` | Runbook 1.4, both steps. Carries the step 1 `ValueError` traceback, `esmfold module imported; repair was applied: True`, and `SUMMARY step1_rc=1 step2_rc=0`. **This is the session's primary result.** |
| `03-stage.log` | The three ESMFold downloads with their byte counts, the synthetic pool build, and `preflight: ready (26 checks passed)`. |
| `04-run.log` | The two-step driver run. Carries `BACKBONES_RC=0 after 1816s` and `DESIGNS_RC=1 after 165s` with the `design.py:73` traceback. |
| `conda-list-export.txt` | `conda list --export`, 196 packages. Includes `python=3.11.18`, `pytorch=2.5.1=cuda118_py311hb9b6578_303`, `numpy=1.26.4`. |
| `pip-freeze.txt` | `pip freeze`, 88 packages. Includes `fair-esm==2.0.0`, `deepspeed==0.14.4`, `pydantic==1.10.27`. |
| `torch-probe.txt` | Python 3.11.18; torch 2.5.1.post303 built for CUDA 11.8; `is_available` True; `NVIDIA A40`. |
| `esmfold-cache-sha256.txt` | sha256 and sizes of the three staged ESMFold files. |
| `repo-head.txt` | `5570eb92d59517fb747b1ba574587d641c8fbe6f`, plus the one untracked path (`src/antigenify_surface.egg-info/`, created by the editable install). |
| `synthetic-smoke.pool.json` | The exact input pool. **Synthetic** — see the warning below. |
| `out/` | The driver's own output: the backbones manifest, ten backbone PDBs, and both run reports. |
| `out-sha256.txt` | sha256 of every file under `out/`. |

## The input was synthetic

`synthetic-smoke.pool.json` carries `provenance.origin: "synthetic"`. Its five
"epitopes" are single-residue runs (`WWWWWWWWW`, `YYYYYYYYY`, …) with arbitrary ranks
and scores and placeholder `gene`/`hgvsp` fields. It exists only to drive the structural
stack. **No figure in this directory describes a real epitope, patient, or cohort**, and
no design here is a candidate for anything.

## What this evidence establishes

1. **Runbook 1.4 passes, and fair-esm's ESMFold imports under Python 3.11 via the
   in-repo repair.** Step 1 failed at `esm/esmfold/v1/trunk.py` line 35 with
   `ValueError: mutable default <class 'esm.esmfold.v1.trunk.StructureModuleConfig'> for
   field structure_module is not allowed: use default_factory`, and **only** there —
   every import before it succeeded, including the vendored `Sampler`. Step 2 printed
   `esmfold module imported; repair was applied: True` and exited 0. That is 1.4's stated
   pass condition. Before this run,
   `antigenify_surface.scaffold.esm_compat.ensure_esmfold_importable` had only ever been
   exercised against a synthetic module of the same shape; this is its first execution
   against real fair-esm.
2. **The ESMFold model was built from the staged weights on the GPU.** The `designs`
   step's `build_folder` step reports `"status": "ok"` with
   `"wall_seconds": 135.849056` in `out/SYNTHETIC-SMOKE-01.run.json`. Runbook 2.2
   previously recorded the three cache files as downloaded but never opened, with their
   contents and the loader untested. They have now been opened and the model constructed.
   Nothing here evaluates the model's output: no structure was folded.
3. **`environment.yml` creates an environment that exits 0, on a second host.** The
   2026-11-18 record was one create on one host; this is an independent create in a
   different data center, `MAMBA_ENV_CREATE_EXIT=0 after 379s` against 397s there. Two
   exit-0 creates are still not a property of the file, but the figure is no longer
   unreproduced.
4. **The blocker reproduces on a third host.** The same `ValueError` at the same line
   from the same class, so it is a property of the pins, not of one machine.
5. **The ESMFold cache downloads reproducibly.** All three sha256 values in
   `esmfold-cache-sha256.txt` are identical to those captured on 2026-11-18 from a
   different host. **Not compared against any upstream published digest** — neither
   session has one — so this shows the two downloads agree, not that either matches
   what the publisher intended.
6. **The `backbones` step runs end to end on real FrameDiff.** `BACKBONES_RC=0 after
   1816s`; `out/SYNTHETIC-SMOKE-01.backbones-run.json` reports `"status": "ok"` with
   `generate_backbones` at `1798.68325` seconds, and ten 200-residue backbone PDBs are
   in `out/backbones/SYNTHETIC-SMOKE-01/`. These are the first real structural artifacts
   M3a has produced. Per-backbone wall time measured from file timestamps was ~2m45s,
   very even across the ten; runbook 4.6 previously had no measured run time at all.

## The designs failure (a defect this run found)

`DESIGNS_RC=1 after 165s`, raised at `scaffold/design.py` line 73 in
`stamp_fixed_sequence`:

    ValueError: backbone residues must be numbered 1..L contiguously for the layout's
    0-based indices to map onto ProteinMPNN's 1-based positions

Cause, read off the artifacts in this directory: FrameDiff's `save_traj` numbers the
backbone residues **0..199** — contiguous, one chain, no gaps — while
`stamp_fixed_sequence` requires **1..L**. Confirm it directly:

    grep '^ATOM' out/backbones/SYNTHETIC-SMOKE-01/bb_len200_seed123_0.pdb | head -1
    # ATOM      1  N   ALA A   0 ...

The GPU-free suite did not catch it because `scaffold/fakes.py` line 39 writes
`ATOM ... A{index + 1:>4}`, i.e. 1-based, so the stand-in satisfies an invariant the
real tool violates.

The guard behaved correctly: it refused rather than mis-stamping. Had it not been there,
`design.py` line 81's `int(line[22:26]) - 1` would have shifted every cassette one
residue off its assigned position and the run would have reported success with every
fixed epitope misplaced.

## What this evidence does NOT establish

- **The environment is still not validated.** Runbook 1.5's bar is sections 1.3 and 1.4
  **and** the section 6 gated tests passing on a GPU node. 1.3 and 1.4 passed here;
  **section 6 was not run.** It cannot pass until the numbering defect above is fixed,
  because both of its tests reach the same call.
- **No design exists.** The `designs` step never got past stamping, so no sequence was
  designed, nothing was refolded, and no epitope was placed or checked.
  `out/SYNTHETIC-SMOKE-01.run.json` carries `"status": "failed"` with `scrmsd`, `plddt`,
  `yield`, `ledger` and `refold_errors` all `null`. **There is no scRMSD, pLDDT, yield or
  acceptance figure in this directory or anywhere in the repository**, and none can be
  derived from these files.
- **Nothing about model quality.** ESMFold was constructed; it was never asked to fold
  anything. FrameDiff produced ten backbones; nothing here assesses whether they are
  good backbones by any measure.
- **Nothing biological.** The input was synthetic, and even with a real pool M3a's
  outputs would say nothing about expression, proteasomal cleavage, MHC presentation or
  immunogenicity.
- **The timings are one run on one host**, at `num_t=500` and length 200 with
  `samples_per_length=10`. They are not a cost model.

## Two operational notes for the next session

- **`/workspace` was network-backed here** (`mfs#eu-se-1.runpod.net:9421`), not a
  host-local disk, even though the pod was created with a `persistent` mount. The create
  was not slower for it (379s vs 397s).
- **Runbook 0.1's empty-variable trap reproduced.** Over a non-interactive SSH session
  `$WORK` and `$REPO` both read as empty despite being set as container environment
  variables, so every script here exports them itself. The runbook notes that
  observation had no committed artifact behind it; `00-bootstrap.log` and the scripts'
  own exports are now that artifact.

This is one run on one host. The 1.4 result, the ESMFold model build, the backbones run
and the designs defect have each happened exactly once.
