# Milestone-1 reachability decision — GBM antigen corpus (apo-aware)

**Date:** 2026-11-24
**Question (PRD open question #1):** Is ≥10 eligible connected groups reachable from available
public structures **under strict preparation** at the fixed clustering thresholds?

**Verdict: REACHABLE WITH MARGIN — but only via apo-aware acquisition.** The sequence-only pool
is heavily culled by the strict nonwater-HETATM gate; widening the antigen panel toward apo
(unbound) structures restores ≥10 with margin. No gate, threshold, or `required_groups` changed;
no HETATM stripping (the cardinal rule forbids it).

## How the answer evolved (each step recorded, nothing hidden)
1. **25-gene panel → 17 sequence groups** (`reachability.json`, thresholds .30/.80/.80, counted by
   `data.splits.cluster_alignments`/`connected_groups`). Encouraging but sequence-only.
2. **Strict HETATM reality (Task-3 verify + local cleanup scan).** On a Linux pod the real
   toolchain (PDB2PQR/APBS/MSMS/Open Babel/MDTraj) ran end to end, but replicating the cleanup
   gate (`data.corpus.select_chain_model`) locally on the first 55 structures showed only **6/55
   pass** → ~3 groups. These antigens are heavily-studied **drug targets**: almost every deposited
   structure carries a ligand, ion, glycan, or cryoprotectant (ZN, NAG, GOL, inhibitor fragments).
   Sequence reachability cannot see HETATM; the strict gate collapses 17 → ~3.
3. **Apo-aware widening → 47-gene panel.** Added GBM-associated antigens that tend to deposit
   unbound (galectins LGALS1/3; cytoskeletal GFAP/VIM; HSPs HSPB1/CRYAB; SERPINE1, MIF, YWHAZ,
   APOE, CLU, CALR, PARK7, VEGFA, ANXA2, FABP7, PTN, NLGN3, OLIG2, HMGB1, S100B, NES). Re-clustered
   → **34 connected groups** (`reachability.json`).

## Result (`apo-coverage.json`, zero-download; RCSB Data API entity counts)
- Apo = `nonpolymer_entity_count == 0 AND branched_entity_count == 0`; legacy = X-ray + 4-char
  accession + single-character author chain (option (a), conforms to unchanged `candidate_selection`).
- **20 of 34 groups are apo-covered; 12 are robust (≥5 apo structures):** RTK cluster (61),
  PARK7 (39), VEGFA (25), YWHAZ (22), APOE (16), SERPINE1 (13), HSP HSPB1/CRYAB (9), galectins (7),
  GFAP/VIM (7), WT1 (5), NRP1 (5), TNC (5). **12 robust ≥ 10 required, with margin.**

## Honest limits
- Apo coverage is the **cleanup-gate upper bound**. Mesh and strict-chemistry checks cull further;
  the true prepared group count requires the actual batch (`freeze_corpus.py`) and is confirmed there.
- Thin-tail groups rest on 1–2 apo structures (CALR, FABP7, CD44, CA, SOX2, PDPN) and may drop.
  The 12 robust groups are the margin.
- **Structurally unreachable under strict HETATM rejection** (zero apo among legacy candidates):
  BIRC5, CA12, CD276, CD70, CHI3L1, HMGB1, IDH1, IL13RA2, MMP2, MMP9, S100B — catalytic-metal
  enzymes (CA/MMP/IDH1 need their metal) and always-bound antigens. This is a genuine structural
  constraint, **not** a lowered gate.
- No mesh repair, chemistry reconciliation, hydrogen stripping, or parameterization fallback is
  implied or permitted.

## Reproduce
`scripts/reachability_dryrun.py` (clustering, unchanged thresholds) and `scripts/apo_coverage.py`
(apo annotation, zero-download) regenerate `reachability.json` and `apo-coverage.json` from
`acquisition.json`.

## Next
Build the apo-filtered subset ledger and run the strict batch (`freeze_corpus.py`) on the provider
pod to confirm the true prepared group count; freeze only at ≥10 surviving groups (gate unchanged).
