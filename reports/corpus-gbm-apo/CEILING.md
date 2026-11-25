# Documented ceiling — strict preparation of the GBM antigen corpus

**Date:** 2026-11-24
**Outcome:** A ≥10-group frozen benchmark release is **NOT achievable** from GBM-antigen structures
under the strict preparation gate. This is a documented ceiling, **not** a lowered gate — the gate,
thresholds (`.30/.80/.80`), `required_groups=10`, and the cardinal rule are all unchanged.

## What was measured (Stage-A calibration)
A real provider toolchain (PDB2PQR, APBS, MSMS, Open Babel, MDTraj, PROPKA, RDKit) was stood up on
a Linux CPU pod and `scripts/freeze_corpus.py` was run on **49 high-resolution apo structures**
(top-3 by resolution per connected group; apo = RCSB `nonpolymer_entity_count==0 AND
branched_entity_count==0`, legacy-compatible). Input ledger: `reports/corpus-gbm-apo/acquisition.json`.

**Result: 3 eligible / 49 (~6% survival), 3 distinct groups.** The pipeline produced real surface
graphs, so this is a true measurement, not a tooling artifact:

| structure | antigen (UniProt) | graph nodes |
|---|---|---|
| 3SGS_A | CRYAB (P02511) | 44 |
| 6VMA_C | PMEL (P40967) | 71 |
| 9WC3_E | WT1 (P19544) | 79 |

**46 excluded, dominated by cardinal-rule gates independent of HETATM:**

| count | stage | reason |
|---|---|---|
| 22 | strict_provider | provider added/renamed a heavy atom (chemistry reconciliation — forbidden) |
| 9 | strict_provider | degenerate mesh triangle (mesh repair — forbidden) |
| 6 | cleanup | unsupported HETATM (entry-level apo proxy imperfect at chain level) |
| 6 | source | multiple canonical protein references (chimera) |
| 2 | strict_provider | replaced source hydrogen (forbidden) |
| 1 | source | unsupported entity sequence |

## Why ≥10 is unreachable
A connected group survives only if ≥1 of its apo structures clears the full gate. At the measured
~6% per-structure survival, projecting over all 20 apo-covered groups
(`P(survive) = 1 − 0.94^n_apo`): the large groups (RTK, PARK7, VEGFA, YWHAZ, APOE, SERPINE1) likely
survive, but the many groups with ≤3 apo structures almost never do. **Expected ~6–7 surviving
groups even if every apo structure were prepared — below the required 10.**

The root cause is structural, not a sampling artifact: GBM antigens are heavily-studied **drug
targets**, so their deposited structures are overwhelmingly ligand/ion/cofactor-bound (rejected at
cleanup) or fail the strict chemistry/mesh checks. Catalytic-metal enzymes (CA, MMP, IDH1) cannot
deposit apo at all. Panel widening (15 → 25 → 37 → 47 antigens) raised sequence/apo reachability but
cannot change the ~6% preparation-survival rate.

## What was NOT done (and why)
Relaxing the strict chemistry/mesh/HETATM checks — or stripping HETATM, repairing meshes, or
reconstructing atoms — would manufacture eligibility by lowering standards. That is exactly what the
cardinal rule (`docs/training.md`) forbids, and what branches
`fix/mesh-regularization-cardinal-rule` and `fix/forbid-chemistry-reconciliation` removed. So it was
not done. No release was fabricated.

## Status of the milestones
- **Milestone 1 (reachability)** — complete; sequence-level ≥10 reachable, apo-coverage 20/34 groups.
- **Milestone 2 (preparation robustness)** — complete; all pilot exclusions genuine under the cardinal rule.
- **Milestone 3 (frozen release)** — **blocked by a documented structural ceiling**: ~6% strict-prep
  survival yields ~3 measured / ~6–7 projected groups, below 10. The pipeline is verified end to end;
  the corpus simply does not survive strict preparation at the rate ≥10 groups requires.

## Reproduce
`scripts/reachability_dryrun.py` (clustering) and `scripts/apo_coverage.py` (apo annotation)
regenerate the reachability/apo basis; the exact 49 tested structures are pinned in
`reports/corpus-gbm-apo/acquisition.json` (selection: top-3 by resolution per connected group among
apo, legacy-compatible candidates). The strict run is `scripts/freeze_corpus.py` with a provider
conda env (PDB2PQR/APBS/MSMS/Open Babel/MDTraj/PROPKA/RDKit) on a Linux host.
