# M1 pretraining-corpus reachability — free go/no-go

**Date:** 2026-11-24
**Criteria (user-named):** non-redundant, apo, monomeric, X-ray protein domains, resolution ≤ 2.5 Å.
**Question:** can a *general* protein-surface pretraining corpus clear the unchanged ≥10-group gate?

**Verdict: GO — by orders of magnitude.**

## Free dry-run result (RCSB Search API; zero download, zero pod, zero spend)
Query: `exptl.method == X-RAY DIFFRACTION` AND `resolution_combined ≤ 2.5` AND
`nonpolymer_entity_count == 0` AND `branched_entity_count == 0` AND
`selected_polymer_entity_types == "Protein (only)"` AND
`deposited_polymer_entity_instance_count == 1` (monomeric), return_type polymer_entity.

- **Pool: 8,317** apo monomeric X-ray ≤2.5 Å protein entities.
- **Non-redundant groups: 4,040** at 30% sequence identity (RCSB's own clustering).

## Why this is a decisive GO
- 4,040 ≫ the required 10 — reachability is not remotely a constraint for a general corpus.
- Even at the GBM pool's worst-case ~6% strict-prep survival (`reports/corpus-gbm-apo/CEILING.md`),
  ~6% × 4,040 ≈ ~240 surviving groups — still vastly above 10. General apo monomeric domains
  (no ligands, no metals, single clean chains) should survive strict prep far better than GBM
  drug-target structures did, so this is a conservative floor.
- The gate, thresholds (`.30/.80/.80`), `required_groups=10`, and the cardinal rule are unchanged.
  This corpus clears the gate honestly, not by relaxing it.

## Honest limits / methodology
- Non-redundancy here uses RCSB's 30%-identity clustering, whose coverage criteria differ from the
  project's `.30/.80/.80` (`reachability_dryrun.py`). Given the 400×-over-10 margin, the distinction
  is immaterial to the ≥10 question; the project's `finalize_corpus.py` applies its own gate to the
  actual prepared set at freeze time.
- Pool is apo by construction, so the cleanup (HETATM) gate that devastated GBM is largely avoided.
  The remaining uncertainty is the mesh/strict-chemistry survival rate, which is measured — not
  assumed — in the plan's Task 3 bounded calibration (the first spend step).

## Next (spend-gated)
Plan `.claude/plans/m1-encoder-pretraining-decoupling.plan.md`: Task 3 runs a bounded prep
calibration on a provider pod to measure the general-corpus strict-prep survival rate, then Task 4
sizes and freezes the general release (≥10 groups, splits + normalizer). Both require explicit go
(compute spend).
