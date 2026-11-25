# M1 Training Corpus Expansion

## Problem

M1's surface-fingerprint encoder cannot be trained: the frozen corpus has only 2 eligible
connected groups against a required 10, so no benchmark split or normalizer is produced and
the release stays `blocked`. Because M1 gates the end-to-end M1–M4 claim, this one gap
blocks M1 training, M3b surface-conditioning validation, and the use of a real M2 neoantigen
pool. The cost of leaving it unsolved: the entire structural pipeline (M3a/M3b/M4 code now
built and reviewed) can only ever run on synthetic placeholder inputs, and no scientific
result can be evidenced.

## Evidence

- `reports/corpus-pilot/release.json`: `status: "blocked"`, `benchmark_eligible: false`,
  `connected_group_count: 2` vs `required_groups: 10`, membership `["1CRN_A", "1UBQ_A"]`,
  `splits: null`, `normalizer: null`.
- `docs/training.md`: of the 18-structure public pilot, 16 are excluded — 6 strict-chemistry
  heavy-atom failures, 2 source-hydrogen accounting failures, 6 degenerate-mesh failures,
  2 unsupported-heterogen failures. The full stage/error record is `exclusions.json`.
- `scripts/finalize_corpus.py` exits 2 on the blocked gate (0 only on a frozen release).
- Acquisition targets (which additional structures to pull): `TBD — needs validation`.
  No external structure list has been provided; the in-repo blocked state is the whole
  current basis.

## Users

- **Primary**: the Antigenify-SE(3) research programme — whoever trains M1 and needs a
  frozen, auditable benchmark release to do so, and to evidence the paper's M1–M4 claim.
- **Not for**: downstream M3a/M4 operators (they consume M3a designs, not the corpus) and
  anyone seeking a general protein-surface benchmark — this is a small GBM-adjacent pilot,
  not a benchmark release for external use.

## Hypothesis

We believe **expanding the corpus to ≥10 eligible connected groups — through structure
acquisition plus quality-preserving preparation robustness, with the eligibility gate held
fixed** — will **unblock M1 training and produce a frozen benchmark release** for **the
research programme**.
We'll know we're right when **`release.json` is `frozen` with `benchmark_eligible: true`,
≥10 connected groups, splits and normalizer produced, and `finalize_corpus.py` exits 0 —
with every added structure passing the same strict checks and no gate/threshold changed.**

## Success Metrics

| Metric | Target | How measured |
|---|---|---|
| Eligible connected groups | ≥ 10 | `release.json.connected_group_count` |
| Benchmark eligibility | `true`, status `frozen` | `release.json.benchmark_eligible` / `status` |
| Finalizer exit | 0 | `scripts/finalize_corpus.py` exit code |
| Clustering thresholds unchanged | identity ≥ 0.30, query+target cov ≥ 0.80 (as today) | diff of the audit config; no edits |
| Data-quality exceptions introduced | 0 | every added structure passes the existing strict chemistry/mesh/heterogen checks; `exclusions.json` records genuine failures, not waived ones |
| Homology leakage | 0 cross-split qualifying alignments | `audit_splits` after `assign_splits` |

## Scope

**MVP** — the smallest corpus expansion that flips the gate from `blocked` to `frozen`:
reach ≥10 eligible connected groups and emit the splits and normalizer, via (a) acquiring
additional structures with recorded provenance and (b) preparation-robustness fixes that
retain structures currently failing for *fixable, quality-preserving* reasons. The gate,
thresholds, and strict quality checks stay exactly as they are.

**Out of scope**
- Lowering or altering the eligibility gate, the ≥10-group requirement, or the
  identity/coverage clustering thresholds — this would manufacture eligibility by lowering
  standards. The cardinal rule (`docs/training.md`): expansion must not lower the gate or
  silently split homologs.
- Mesh repair, radius restarts, hydrogen stripping, or parameterization fallbacks — the
  explicitly-forbidden "fixes" that would admit genuinely-failing structures.
- Actually training M1 — this PRD only unblocks it; training is a separate milestone.
- M3b / M4 validation, and any use of a real M2 pool — all downstream of a trained M1.

## Delivery Milestones
<!-- Business outcomes, not engineering tasks. /plan turns each into a plan. -->
<!-- Status: pending | in-progress | complete -->

| # | Milestone | Outcome | Status | Plan |
|---|---|---|---|---|
| 1 | Candidate acquisition & decision record | An auditable set of additional candidate structures acquired with provenance (source, access date, selection), plausibly enough to yield ≥10 eligible groups | complete | `.claude/plans/m1-corpus-expansion.plan.md` |
| 2 | Quality-preserving preparation robustness | Structures currently failing for fixable, non-quality reasons are correctly retained; genuinely-failing ones stay excluded; the gate and strict checks are unchanged and re-audited | complete | `.claude/plans/m1-corpus-expansion-milestone-2.plan.md` |
| 3 | Frozen benchmark release | **Blocked by a documented structural ceiling** — strict-prep survival ~6% yields ~3 measured / ~6–7 projected groups, below 10; pipeline verified end-to-end, gate unchanged, no release fabricated | blocked (ceiling) | `reports/corpus-gbm-apo/CEILING.md` (plan: `.claude/plans/m1-corpus-expansion-milestone-3.plan.md`) |

## Open Questions
- [ ] Is ≥10 eligible connected groups actually **reachable** from available public
  structures at the current identity/coverage thresholds, or does the homology structure of
  the candidate pool cap it below 10? If unreachable, the honest outcome is a *documented
  ceiling*, not a lowered gate. `TBD — needs validation via a candidate-pool clustering dry run`.
- [ ] Which specific exclusion classes (strict-chemistry, source-hydrogen, degenerate-mesh,
  unsupported-heterogen) are *fixable without quality loss* vs genuine failures? Needs
  per-class triage before any robustness work. `TBD — needs validation via exclusions.json review`.
- [ ] What acquisition source / candidate list? `TBD — needs validation`.

## Risks
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| ≥10 groups unreachable at current thresholds | Medium–High | High | Dry-run clustering of a candidate pool before committing; if capped, document the ceiling and escalate — do not lower the gate |
| Pressure to relax the gate to hit "10" | Medium | High (integrity) | Hard out-of-scope; the gate and thresholds are fixed and diffed; `finalize_corpus.py` stays the arbiter |
| Robustness changes silently alter already-accepted structures' features | Medium | High | Preserve and re-check feature/graph hashes; re-run the full audit; any drift fails loudly |
| New structures introduce homology leakage across splits | Medium | High | Renewed sequence audit and `audit_splits` after every expansion; a violation cannot be fixed by relabeling one conformer |
| Acquisition yields too few *new* eligible groups to matter | Medium | Medium | Stage acquisition; measure group count after each batch before preparing more |

---
*Status: DRAFT — requirements only. Implementation planning pending via /plan.*
