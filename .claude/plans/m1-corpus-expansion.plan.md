# Plan: M1 Training Corpus Expansion

**Source PRD**: `.claude/prds/m1-corpus-expansion.prd.md`
**Selected Milestone**: Milestone 1 — Candidate acquisition & decision record
**Complexity**: Medium (mostly data + a decision gate reusing existing tooling; little new code)

## Summary
Milestone 1 does not blindly acquire structures — it first answers the PRD's top open question *"is ≥10 eligible connected groups even reachable?"* with a cheap, sequence-only **reachability dry run** (MMseqs clustering at the fixed thresholds, no MSMS/APBS, no GPU) over a candidate pool, and records the acquisition decision + provenance. If the dry run shows ≥10 groups are reachable with margin for the ~11% strict-prep survival rate, Milestones 2–3 proceed; if it's capped below 10, the honest deliverable is a **documented ceiling**, not a lowered gate.

**Gating input (human decision required before execution):** the acquisition **source / candidate list** is `TBD` in the PRD. This plan is executable the moment that source is named (e.g. a specific PDB query for GBM-adjacent antigen chains, or an explicit accession list). The plan does **not** invent a structure list — fabricating scientific inputs would violate the cardinal rule.

## Patterns to Mirror
| Category | Source | Pattern |
|---|---|---|
| Sequence clustering | `scripts/audit_corpus_sequences.py:34` | MMseqs2, criteria `identity=.30, qcov=.80, tcov=.80, alignment_mode=3, cov_mode=0`, 60s timeout — **reuse verbatim, do not edit thresholds** |
| Group counting | `antigenify_surface.data.splits.{cluster_alignments, connected_groups}` (imported `finalize_corpus.py:8`) | alignments.tsv → rows → connected components = eligible groups |
| Gate arbiter | `scripts/finalize_corpus.py:main` | `required_groups=10`; emits `release.json` (blocked unless ≥10 → frozen with splits+normalizer); stays the sole arbiter |
| Provenance record | `src/antigenify_surface/data/corpus.py:candidate_selection` + the existing `acquisition.json` ledger convention (`docs/training.md`) | each acquired entity recorded with source, access date, explicit selection — no accession exceptions |

## Files to Change
| File | Action | Why |
|---|---|---|
| `reports/corpus-candidates/acquisition.json` | CREATE | provenance ledger for the chosen candidate set (source, access date, per-entity selection) |
| `reports/corpus-candidates/candidates.fasta` | CREATE | sequences of the candidate pool, the dry-run input |
| `scripts/reachability_dryrun.py` | CREATE | thin runner: candidates.fasta → existing MMseqs audit → `cluster_alignments`/`connected_groups` → upper-bound group count + report; **reuses** the audit, adds no new thresholds |
| `reports/corpus-candidates/reachability.json` | CREATE (by the script) | the dry-run result: candidate count, connected-group upper bound, reachable? verdict |
| `tests/test_reachability_dryrun.py` | CREATE | TDD the runner against a toy FASTA fixture (GPU-free, no mmseqs needed if the alignment step is injected/faked like the existing corpus tests) |

## Tasks

### Task 1: Acquisition decision record + candidate pool assembly
- **Action**: With the user-named source, assemble the candidate chains into `candidates.fasta` and record provenance in `acquisition.json` (source, access date, per-entity selection rationale, isolated-chain selection with no accession exceptions — mirroring `candidate_selection`). **Blocked until the source is named.** No structure list is invented.
- **Mirror**: `data/corpus.py:candidate_selection`; the `acquisition.json` ledger convention in `docs/training.md`.
- **Validate**: `acquisition.json` lists every candidate with source + date; `candidates.fasta` record count equals the ledger count.

### Task 2: Reachability dry-run runner (GPU-free, provider-free)
- **Action**: `scripts/reachability_dryrun.py` runs the existing MMseqs audit over `candidates.fasta` at the **unchanged** `.30/.80/.80` thresholds, feeds the alignments through `cluster_alignments` → `connected_groups`, and writes `reachability.json` with the candidate count and the connected-group **upper bound** (upper bound because real prep survival ~11% will reduce it). No MSMS/APBS, no GPU.
- **Mirror**: `audit_corpus_sequences.py` (clustering invocation + criteria) and `data.splits` group functions.
- **Validate**: `tests/test_reachability_dryrun.py` green under `/opt/miniconda3/bin/python`; on a toy FASTA with known homology the reported group count matches the hand-computed components; a diff shows the thresholds are byte-identical to `audit_corpus_sequences.py`.

### Task 3: Go/no-go decision gate
- **Action**: Interpret `reachability.json`. If the group upper bound is **comfortably ≥10** (enough margin that ~11% strict-prep survival still clears 10), record "reachable — proceed to Milestone 2" in `acquisition.json`. If it is **at or below 10**, record a **documented ceiling** (the honest outcome per the PRD) and escalate — do **not** lower the gate, thresholds, or the ≥10 requirement, and do not begin provider preparation.
- **Mirror**: the cardinal-rule framing already in `docs/corpus-expansion-diagnostics.md` (acquisition-first, gate fixed).
- **Validate**: the decision in `acquisition.json` cites the `reachability.json` numbers; no edit to any threshold or to `finalize_corpus.py`'s `required_groups`.

## Validation
```bash
# Thresholds unchanged (must print identical criteria, no diff):
grep -n "identity=.30" scripts/audit_corpus_sequences.py
/opt/miniconda3/bin/python -m pytest tests/test_reachability_dryrun.py -q
# Dry run (after Task 1 assembles candidates.fasta; needs mmseqs on PATH):
/opt/miniconda3/bin/python scripts/reachability_dryrun.py --fasta reports/corpus-candidates/candidates.fasta
```

## Risks
| Risk | Likelihood | Mitigation |
|---|---|---|
| ≥10 groups unreachable at fixed thresholds | Medium–High | This dry run is the mitigation — it answers reachability *before* any provider spend; if capped, document the ceiling, don't lower the gate |
| No acquisition source provided | **Blocking now** | Task 1 is gated on the user naming the source; the plan does not fabricate a candidate list |
| Dry-run upper bound misleads (survival ~11% cuts it below 10) | Medium | Report it explicitly as an **upper bound** and require margin before committing to prep |
| Pressure to relax thresholds to hit 10 | Medium | Hard out-of-scope; thresholds diffed in Validation; `finalize_corpus.py` stays the arbiter |

## Acceptance
- [x] `acquisition.json` records the source + provenance for every candidate (25-gene panel, 1095 candidates)
- [x] `reachability.json` reports the connected-group upper bound at unchanged thresholds (17 groups)
- [x] A recorded reachable/ceiling decision, with no gate or threshold changed (`DECISION.md`: reachable, 12 prep-robust)
- [x] `tests/test_reachability_dryrun.py` green, GPU-free (7 passed)
- [x] (Downstream, Milestones 2–3) only begin if reachability clears 10 with margin — cleared (12 robust ≥ 10)
