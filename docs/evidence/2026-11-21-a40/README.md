# Evidence: 2026-11-20/21 Runpod A40 session (three M3a runs)

The session that first completed M3a's `designs` step, and so produced the first scRMSD,
pLDDT and acceptance figures this project has. Captured because runbook 1.5's standing
instruction is to produce this set on every pod session.

All dates and times here are **UTC**.

**What the session did.** Built the environment from `environment.yml` at commit
`a8b0286`, ran runbook 1.3 and 1.4, staged the ESMFold cache, ran preflight, then ran the
two-step driver (4.1) **three times** and the section 6 gated tests once.

**Host.** Runpod A40, pod `0h5yfaqhi67mgt`, data center **EU-SE-1**, driver 595.112.07,
host CUDA 13.2, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 46068 MiB.
A different pod from the sessions in `../2026-11-18-a40` and `../2026-11-20-a40`.

**Timeline.** Pod created 2026-11-20 02:37. Captured 2026-11-21 02:34:05 on the same
live pod (`capture-stamp.txt`), then the pod was terminated.

- **Written by the session:** `00-bootstrap.log`, `01-env-create.log`,
  `01-verify-env.log`, `02-import-smoke.log`, `03-stage.log`, `04-run.log`,
  `04-run-reference.log`, `04-run-synthetic2.log`, `05-gated-tests.log`, and the
  contents of the three `out-*` directories.
- **Produced at capture time:** `conda-list-export.txt`, `pip-freeze.txt`,
  `nvidia-smi.txt`, `torch-probe.txt`, `esmfold-cache-sha256.txt`, `repo-head.txt`,
  `out-sha256.txt`, `capture-stamp.txt`.

## The three runs

Everything was held fixed except the pool: length 200, `backbone_seed=123`,
`design_seed=38`, `num_t=500`, `samples_per_length=10`, `seq_per_sample=8`,
`scrmsd_threshold=2.0`.

| | synthetic #1 | reference | synthetic #2 |
|---|---|---|---|
| directory | `out-synthetic-1` | `out-reference` | `out-synthetic-2` |
| log | `04-run.log` | `04-run-reference.log` | `04-run-synthetic2.log` |
| pool | homopolymer placeholders | published peptides | homopolymer placeholders |
| `backbones` rc / s | 0 / 1977 | 0 / 1870 | 0 / 1816 |
| `designs` rc / s | 0 / 539 | 0 / 536 | 0 / 528 |
| scRMSD min | 15.48 | 16.76 | 14.21 |
| scRMSD p25 | 18.44 | 19.78 | 17.89 |
| scRMSD median | 19.49 | 20.90 | 19.34 |
| scRMSD mean | 19.64 | 20.65 | 19.27 |
| scRMSD p75 | 20.36 | 21.57 | 20.63 |
| scRMSD max | 25.71 | 23.26 | 24.23 |
| pLDDT min | 32.67 | 36.01 | 33.69 |
| pLDDT median | 39.41 | 45.88 | 41.17 |
| pLDDT max | 47.76 | 50.90 | 55.82 |
| accepted at <= 2.0 A | 0 / 80 | 0 / 80 | 0 / 80 |
| epitope preservation failures | 0 | 0 | 0 |
| refold failures | 0 | 0 | 0 |

## The inputs were not M2 output

Neither pool came from M2. No MAF was read, no proteome joined, no HLA typing applied,
and MHCflurry was never run. Neither is patient-derived and neither carries patient,
cohort or tumour meaning. In both, `vaf`, `score` and `rank` are arbitrary numbers that
satisfy the schema and give the layout something to sort on; they are not measurements.

- `synthetic-smoke.pool.json` -- `provenance.origin: "synthetic"`. Five single-residue
  runs (`WWWWWWWWW`, `YYYYYYYYY`, ...) from `scripts/make_synthetic_pool.py`.
- `reference.pool.json` -- `provenance.origin: "reference-peptides"`. Five published
  HLA-A*02:01 9-mers from `scripts/make_reference_peptide_pool.py`, used as amino-acid
  sequences only. Choosing well-characterised peptides says nothing about whether a
  scaffold built around them would be expressed, processed, presented or immunogenic.

## What this evidence establishes

1. **M3a completes end to end.** All three runs report `"status": "ok"`. 30 backbones
   generated, 240 sequences designed, 240 refolded, 0 refold failures.
2. **The residue-numbering fix works against real FrameDiff output.** The 2026-11-20 run
   died in `stamp_fixed_sequence` because FrameDiff numbers residues 0..L-1
   (`../2026-11-20-a40`). With `5809c90` the step completes, on 240 designs across three
   independent backbone sets.
3. **ProteinMPNN honoured every fixed position.** `epitope_preservation_failures: 0` in
   all three ledgers, i.e. every cassette residue was present verbatim at its assigned
   position in all 240 designs. This is the software guarantee the stamping fix exists to
   protect, and it is the strongest claim here.
4. **Runbook 1.4 passes against real fair-esm, reproduced.** `02-import-smoke.log`
   carries `SUMMARY step1_rc=1 step2_rc=0` and
   `esmfold module imported; repair was applied: True`, a second host after
   `../2026-11-20-a40`.
5. **First measured yield figures.** 0 of 240 designs met the 2.0 A scRMSD threshold.
   scRMSD ran 14.21-25.71 A across all three runs and ESMFold pLDDT 32.67-55.82.
6. **Backbone generation is not reproducible from its recorded seed.** All three runs
   used `backbone_seed=123` at the same length on the same GPU with the same code, and
   all three produced different structures. Backbone 0's sha256:
   `0b5ad3ba...` (synthetic #1), `f7855074...` (reference), `0737b61e...`
   (synthetic #2); all 1000 ATOM lines differ, not a formatting artifact. Nothing in
   `vendor/se3_diffusion/experiments/inference_se3_diffusion.py` or
   `scaffold/backbone.py` sets `cudnn.deterministic` or
   `torch.use_deterministic_algorithms`, so unconstrained GPU kernel non-determinism
   amplified over 500 diffusion steps is the **likely** explanation; it was not
   isolated. Consequence: the manifest's backbone hashes are sound provenance *within* a
   run, but a re-run cannot regenerate a backbone set.
7. **A run-to-run noise floor, n=2.** Synthetic #1 and #2 share their pool and differ
   only in backbones: scRMSD median moved 0.15 (19.49 -> 19.34), pLDDT median 1.76
   (39.41 -> 41.17).

## What this evidence does NOT establish

- **It is not a verdict on the method.** 0 of 240 accepted is a measurement of this
  config on these inputs, not a property of M3a. The pools were not M2 output, the
  threshold (2.0 A) was not revisited, and no alternative length, `num_t` or backbone
  count was tried.
- **The pool comparison is confounded.** Because the backbones differed between runs
  (point 6), the reference run differs from the synthetic runs in **two** variables, not
  one. Against the n=2 noise floor the reference run's pLDDT median is +4.71 to +6.47
  (roughly 3x the same-pool spread) while its scRMSD median is 1.41-1.56 *worse*. That
  is a measurable but incoherent difference, from one run per condition. It does not
  establish that sequence composition helped, and the direction of the scRMSD change
  argues against reading it as an improvement.
- **Nothing biological.** No figure here speaks to expression, proteasomal cleavage, MHC
  presentation or immunogenicity, and the accepted-design count is zero in any case.
- **Section 6 is not a clean pass.** `05-gated-tests.log` shows
  `2 failed, 75 passed` and `GATED_TESTS_RC=1`. Both **gated** tests passed; the two
  failures were sibling tests asserting `"esm" not in sys.modules`, a process-global
  condition an armed gated test necessarily breaks. Fixed afterwards in `cc4ba66`, which
  is **not** the commit this session ran (`repo-head.txt` records `a8b0286`), so the
  passing state of those two tests has not been confirmed on a GPU node.
- **Nothing about model quality**, and the timings are one run each on one host.

## Not committed

The `pdb/` directory of each run -- 240 refolded design structures plus per-backbone
reference copies, about 29 MB -- was captured on the pod but left out of the repository.
Every excluded file's sha256 is still recorded in `out-sha256.txt`, so the exclusion is
documented and a regenerated set could be checked against it. What is kept is the
backbones (`*/backbones/`), the manifests, both run reports per run, the designs
records, and the logs.

Three runs on one host, each done once.
