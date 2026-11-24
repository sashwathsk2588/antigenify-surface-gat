# Milestone-1 reachability decision — GBM antigen corpus expansion

**Date:** 2026-11-24
**Question (PRD open question #1):** Is ≥10 eligible connected groups reachable from available
public structures at the fixed clustering thresholds, or does homology cap it below 10?

**Verdict: REACHABLE WITH MARGIN — proceed.**

## Evidence (`reachability.json`, `acquisition.json`)
- Candidate pool: **1095** polymer entities across **24** GBM-associated antigens
  (25-gene panel; PROM1/CD133 has no deposited structure).
- Eligible connected groups at the **unchanged** thresholds (identity .30, query+target
  coverage .80 — byte-identical to `scripts/audit_corpus_sequences.py`): **17**.
- Counted by the repo's own eligibility logic (`antigenify_surface.data.splits.cluster_alignments`
  / `connected_groups`); no threshold, gate, or `required_groups` value was changed.

## Why the margin is comfortable (the decisive number is 12, not 17)
The reported 17 is a **sequence-only upper bound** — it precedes strict MSMS/APBS/chemistry
preparation (historical survival ~11% per structure). A group survives preparation only if ≥1 of
its structures does. Classifying each group by whether it has an antigen backed by ≥5 X-ray
structures:
- **12 preparation-robust groups:** RTK cluster (EGFR/ERBB2/EPHA2/MET/PDGFRA, 713 structures),
  carbonic anhydrases (CA9/CA12/PTPRZ1), IDH1, MMPs (MMP2/MMP9), BIRC5, WT1, NRP1, PMEL, TNC,
  CHI3L1, CD44, PDPN.
- **5 fragile groups:** SOX2, CD276, CSPG4 (cryo-EM only), IL13RA2, CD70.

**Even if strict preparation eliminates every fragile group, 12 robust groups still clear the
≥10 gate.** The margin comes from acquisition breadth, not from relaxing any standard.

## Honest limits
- This is reachability, not a result: no structure here has been prepared, meshed, or passed the
  strict chemistry/mesh/heterogen gates. The gate remains `finalize_corpus.py`'s to decide.
- The expected RTK homology collapse occurred: EGFR, ERBB2, EPHA2, MET and PDGFRA merged into one
  group — the five biggest kinase antigens buy one (very robust) group, not five.
- No mesh repair, chemistry reconciliation, hydrogen stripping, radius restarts, or
  parameterization fallbacks are implied or permitted — those remain forbidden
  (`fix/mesh-regularization-cardinal-rule`, `fix/forbid-chemistry-reconciliation`).

## Next
Milestone 2 (quality-preserving preparation) may proceed. Preparation must retain only
structures that pass the strict checks as-is; genuinely-failing structures stay excluded, and the
≥10 reachability here must be re-established on *prepared* structures before any frozen release.
