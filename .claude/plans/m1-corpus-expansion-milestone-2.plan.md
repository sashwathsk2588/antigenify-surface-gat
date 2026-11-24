# Plan: M1 Corpus Expansion — Milestone 2 (Quality-preserving preparation robustness)

**Source PRD**: `.claude/prds/m1-corpus-expansion.prd.md`
**Selected Milestone**: Milestone 2 — Quality-preserving preparation robustness
**Complexity**: Small (triage + re-audit; GPU-free, no provider spend). Expected code change: minimal to none.

## Summary
Milestone 2 asks: of the structures currently *failing* preparation, which fail for **fixable,
quality-preserving** reasons (retain them) versus **genuine** quality failures (keep excluded) —
with the gate and strict checks unchanged and re-audited. This plan triages the 16 excluded pilot
structures (`reports/corpus-pilot/exclusions.json`) class by class against the project's cardinal
rule. The strong expectation, stated up front so the triage can falsify it: **every current
exclusion class maps to an operation the cardinal rule now forbids** (mesh repair, chemistry
reconciliation, source-hydrogen replacement/drop, parameterization fallbacks), so the honest
outcome is "exclusions are genuine; no quality-preserving retention is available," and ≥10 groups
is reached by **acquisition breadth (Milestone 1, done)**, not by retaining failures. If the
triage finds a genuinely quality-preserving, cardinal-rule-compliant retention, it is implemented
under TDD; otherwise the deliverable is a documented, re-audited triage.

**This milestone does not prepare the new candidate pool** — that is Milestone 3, which is gated
on a heavy external blocker (below).

## Blocker that Milestone 2 deliberately does NOT cross (belongs to Milestone 3)
Actually preparing the acquired pool into a frozen release needs the real scientific provider
toolchain invoked by `preparation/pilot.py:run_provider_pilot` — **PDB2PQR, APBS, MSMS,
Open Babel, MDTraj, PROPKA** in a pinned conda env — plus a **batch** driver (today's
`run_provider_pilot` is a bespoke *single-structure* 5L33 feasibility runner, not a pool driver),
plus the per-candidate author-chain/model `selections` that Milestone 1 deliberately deferred.
That toolchain is not present here and is unlikely to run on this Apple-Silicon / 8 GB / ~7 GB-free
machine (MSMS/APBS). It is a Linux/remote (e.g. Runpod) job. Milestone 2 is scoped to stay
GPU-free, provider-free, and local precisely so it adds value without crossing that blocker.

## Patterns to Mirror
| Category | Source | Pattern |
|---|---|---|
| Exclusion schema | `reports/corpus-pilot/exclusions.json` | rows with `structure_id, status, stage, error_type, reason` — the triage input |
| Forbidden-ops rule | `docs/training.md` cardinal rule | "No radius restarts / mesh repairs / hydrogen stripping / parameterization fallbacks"; degenerate-face removal + normal fixing are mesh repair |
| Rejection-is-terminal | `preparation/reconciliation.py` (`NoReturn` raises) | reconstructed heavy atom / replaced-or-dropped source hydrogen already raise — the triage must not propose undoing these |
| Guard test | `tests/test_geometry_layering.py` (`PKG = Path(antigenify_surface.__file__).parent`) | assert a forbidden operation stays absent from the strict path |
| Re-audit | `scripts/finalize_corpus.py` | the gate arbiter; exclusions feed it, eligibility is recomputed, nothing is waived |

## Exclusion classes to triage (from the pilot; `exclusions.json`)
| Class | Count | Failing operation to "fix" | Cardinal-rule verdict (to confirm) |
|---|---|---|---|
| Strict chemistry — provider added/renamed heavy atom (1BNI, 1CSP, 1ENH, 1R69, 1TEN, 6MRR) | 6 | chemistry reconciliation | forbidden → stays excluded |
| Source-hydrogen accounting — dropped/replaced source H (1APS, 1VII) | 2 | hydrogen stripping/replacement | forbidden → stays excluded |
| Degenerate mesh (1LYZ, 1MJC, 1PGB, 1SHG, 2CI2, 5L33) | 6 | mesh repair / degenerate-face removal | forbidden → stays excluded |
| Unsupported heterogen (5PTI PO4, 7RSA TBU) | 2 | parameterize arbitrary heterogen | parameterization fallback → forbidden unless a real, already-supported cofactor with no fallback; the one class to examine closely |

## Files to Change
| File | Action | Why |
|---|---|---|
| `reports/corpus-candidates/exclusion-triage.md` | CREATE | per-class, per-structure triage decision citing `error_type`/`reason` and the cardinal-rule clause; the milestone's auditable record |
| `tests/test_exclusions_stay_forbidden.py` | CREATE | guard: every pilot exclusion whose `error_type` is a forbidden-ops class is still `excluded` in `eligibility.json`; no structure was silently retained |
| `src/antigenify_surface/preparation/*` | CHANGE **only if** triage finds a compliant, quality-preserving retention | TDD'd; expected: no change |

## Tasks
### Task 1: Per-class exclusion triage
- **Action**: Read `exclusions.json`; group by `error_type`; for each structure record the failing
  operation and whether retaining it requires a cardinal-rule-forbidden op. Write
  `exclusion-triage.md`. Do **not** prejudge the unsupported-heterogen class — examine whether the
  heterogen is a real, already-parameterized cofactor (retainable) or needs a fallback (forbidden).
- **Mirror**: `exclusions.json` schema; `docs/training.md` cardinal rule.
- **Validate**: every one of the 16 exclusions has a recorded verdict citing its `error_type` and the specific rule clause.

### Task 2: Guard test that forbidden-class exclusions stay excluded
- **Action**: `tests/test_exclusions_stay_forbidden.py` asserts that each structure whose
  `error_type` is a forbidden-ops class is still `status == "excluded"` in `eligibility.json`, and
  that the eligible set did not grow by a forbidden retention. GPU-free.
- **Mirror**: the guard-test pattern in `tests/test_geometry_layering.py`.
- **Validate**: green under `/opt/miniconda3/bin/python`; fails if any forbidden-class structure is flipped to eligible.

### Task 3: Retention implementation — ONLY if Task 1 finds a compliant case
- **Action**: If and only if the triage identifies a genuinely quality-preserving, cardinal-rule-compliant
  retention (e.g. a supported heterogen rejected by an over-broad filter), implement it under TDD:
  failing test first, minimal change, re-audit. Otherwise record "no compliant retention found" and skip.
- **Mirror**: strict rejection style in `preparation/reconciliation.py`.
- **Validate**: the full suite stays green GPU-free; `exclusions.json`/`eligibility.json` regenerate with the retention justified, gate unchanged.

## Validation
```bash
# Thresholds / gate unchanged:
grep -n "required_groups" scripts/finalize_corpus.py
# Guard test + no forbidden retention:
/opt/miniconda3/bin/python -m pytest tests/test_exclusions_stay_forbidden.py -q
# Cardinal-rule forbidden ops still absent from the strict path:
/opt/miniconda3/bin/python -m pytest tests/test_geometry_layering.py -q
```

## Risks
| Risk | Likelihood | Mitigation |
|---|---|---|
| Pressure to "retain" by quietly re-enabling a forbidden fix to pad the count | Medium | The guard test + triage record make any retention explicit and justified; forbidden classes cannot flip silently |
| Triage rubber-stamps "all genuine" without examining the heterogen class | Low–Med | Task 1 explicitly inspects the heterogen case against "already-supported, no fallback" before concluding |
| Milestone 2 mistaken for "prepare the new pool" | Med | Scope note: pool preparation is Milestone 3 and is blocked on the provider toolchain |

## Acceptance
- [x] `exclusion-triage.md` records a cardinal-rule verdict for all 16 pilot exclusions
- [x] `tests/test_exclusions_stay_forbidden.py` green, GPU-free (3 passed); no forbidden-class structure is eligible
- [x] No compliant retention found — recorded; `src/` unchanged
- [x] Gate, thresholds, and `required_groups` unchanged (still 10)
- [x] The Milestone-3 toolchain blocker is documented, not silently crossed
