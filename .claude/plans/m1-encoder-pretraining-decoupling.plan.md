# Plan: M1 Encoder Pretraining — Milestone 1 (General pretraining corpus frozen)

**Source PRD**: `.claude/prds/m1-encoder-pretraining-decoupling.prd.md`
**Selected Milestone**: Milestone 1 — General pretraining corpus frozen
**Complexity**: Large overall (data + provider prep + GPU later), but the executable-now part is Small: a FREE reachability + apo dry run as the go/no-go gate before any acquisition or prep spend.

## Summary
Before acquiring or preparing anything, answer — for free — "can a *general* protein-surface corpus
clear the unchanged ≥10-group gate, and does it survive strict prep far better than the GBM pool's
~6%?" Reuse the existing reachability + apo tooling on a candidate general pool, and only commit to
acquisition + a bounded prep calibration once the free dry run clears with margin. The gate,
thresholds, and cardinal rule stay exactly as they are; this milestone just produces a *frozen
general release*, not a GBM benchmark.

**Gating input (human decision required before execution):** the general-corpus **source / criteria**
is `TBD` in the PRD. This plan is executable the moment it is named — e.g. a specific RCSB query for
**non-redundant, apo (no non-polymer / no branched entity), monomeric, X-ray protein domains** at a
resolution cutoff, or an explicit accession list. The plan does **not** invent a structure list —
fabricating scientific inputs would violate the cardinal rule, and it is exactly the mistake the GBM
work avoided.

## Patterns to Mirror
| Category | Source | Pattern |
|---|---|---|
| Reachability dry run | `scripts/reachability_dryrun.py` | MMseqs clustering at unchanged `.30/.80/.80` → `data.splits.connected_groups`; importlib-tested, GPU-free |
| Apo annotation | `scripts/apo_coverage.py` | zero-download apo flag via RCSB `nonpolymer_entity_count`/`branched_entity_count`; per-group coverage |
| Cleanup gate (exact) | `data.corpus.select_chain_model` / `candidate_selection` | replicate the real nonwater-HETATM + one-chain/model-1 cleanup locally to estimate survival |
| Candidate query | `scripts/build_acquisition_ledger.py` (+ the GBM query approach) | RCSB Search/Data API by criteria → freeze-compatible `files[]`+`selections{}` ledger |
| Gate arbiter | `scripts/finalize_corpus.py` | `required_groups=10`; freezes only at ≥10 → splits + normalizer; unchanged |
| Guard tests | `tests/test_reachability_dryrun.py`, `tests/test_exclusions_stay_forbidden.py` | importlib load + threshold-invariance assertions |

## Files to Change
| File | Action | Why |
|---|---|---|
| `scripts/build_pretrain_query.py` | CREATE | query RCSB for the user-named general apo/legacy criteria → candidate pool (entities, methods, chains, nonpolymer/branched counts) |
| `tests/test_build_pretrain_query.py` | CREATE | TDD the candidate filter (apo + legacy + non-redundant) on a fixture, network-injected, GPU-free |
| `reports/corpus-pretrain/acquisition.json` | CREATE (by the query) | general candidate pool ledger (source + criteria recorded) |
| `reports/corpus-pretrain/reachability.json` | CREATE (by `reachability_dryrun.py`) | connected-group count at unchanged thresholds |
| `reports/corpus-pretrain/apo-coverage.json` | CREATE (by `apo_coverage.py`) | apo-covered group count + per-group apo depth |
| `reports/corpus-pretrain/DECISION.md` | CREATE | go/no-go record citing the dry-run numbers |

## Tasks
### Task 1: General-corpus candidate definition + query (gated on the named source)
- **Action**: With the user-named source/criteria, query RCSB for apo (nonpolymer+branched==0),
  legacy-compatible (X-ray, 4-char accession, single-char author chain), non-redundant candidates;
  record the exact query + criteria. **Blocked until the source is named.** No list is invented.
- **Mirror**: `build_acquisition_ledger.py` + the GBM RCSB query approach; `apo_coverage.py` counts.
- **Validate**: `tests/test_build_pretrain_query.py` green; every candidate satisfies the apo+legacy filter; the query is recorded verbatim in `acquisition.json`.

### Task 2: FREE reachability + apo dry run (go/no-go, no spend)
- **Action**: Run `reachability_dryrun.py` (clustering) and `apo_coverage.py` (apo annotation) over
  the candidate pool; additionally replicate the exact cleanup gate with `select_chain_model` on a
  sample to estimate cleanup survival. Write `reachability.json`, `apo-coverage.json`, `DECISION.md`.
- **Mirror**: `reachability_dryrun.py`, `apo_coverage.py`, `select_chain_model`.
- **Validate**: thresholds byte-identical to `audit_corpus_sequences.py`; apo-covered connected groups
  reported; **go/no-go**: ≥10 apo groups with comfortable margin → proceed; else widen criteria or
  document a ceiling. GPU-free, provider-free, zero spend.

### Task 3: Bounded prep calibration (SPEND — explicit go required)
- **Action**: Only if Task 2 clears, stand up the provider pod (reuse the verified toolchain +
  RDKit-in-provider fix) and run `freeze_corpus.py` on a bounded apo sample to measure the *general*
  strict-prep survival rate (the GBM analog was ~6%; general apo domains should be far higher — must
  be measured, not assumed).
- **Mirror**: `freeze_corpus.py`; the GBM Stage-A calibration method (`reports/corpus-gbm-apo/CEILING.md`).
- **Validate**: measured survival rate recorded; projected surviving groups ≥10 with margin before committing to the full freeze.

### Task 4: Freeze the general release (SPEND — follows Task 3)
- **Action**: Prepare the sized apo pool through `freeze_corpus.py`, then `audit_corpus_sequences.py`
  + `finalize_corpus.py` → a `frozen` general release with ≥10 groups, splits + normalizer.
- **Mirror**: the full GBM pipeline, gate unchanged.
- **Validate**: `finalize_corpus.py` exits 0; `release.json` `frozen`, `benchmark_eligible:true`, ≥10 groups; `audit_splits` clean.

## Validation
```bash
# Thresholds unchanged:
grep -n "identity=.30" scripts/audit_corpus_sequences.py
grep -n 'ELIGIBILITY = {"identity": 0.30' scripts/reachability_dryrun.py
# Free dry run (after Task 1 names the source + builds candidates):
/opt/miniconda3/bin/python -m pytest tests/test_build_pretrain_query.py tests/test_reachability_dryrun.py -q
/opt/miniconda3/bin/python scripts/reachability_dryrun.py --mmseqs "$(command -v mmseqs)"
/opt/miniconda3/bin/python scripts/apo_coverage.py
```

## Risks
| Risk | Likelihood | Mitigation |
|---|---|---|
| No source named | **Blocking now** | Task 1 is gated on the user naming the general-corpus criteria; no list fabricated |
| General corpus also attrits hard in prep | Low–Med | Task 3 measures it on a bounded sample *before* the full freeze; general apo domains lack the GBM drug-target HETATM problem, but verify |
| ≥10 apo groups not reachable even generally | Low | Unlikely for general proteins; if so, widen criteria — never lower the gate |
| Pretraining corpus balloons / scope creep | Medium | Target the smallest frozen corpus that trains the encoder, not a published benchmark |
| GPU/compute cost (Milestone 2) | Medium | Out of this milestone; Task 3's calibration is CPU; GPU is Milestone 2 |

## Acceptance
- [ ] Candidate pool built from a **named** source (not invented), apo+legacy filtered, query recorded
- [ ] `reachability.json` + `apo-coverage.json` report connected-group / apo-covered counts at unchanged thresholds
- [ ] A recorded go/no-go `DECISION.md`; no gate/threshold/cardinal-rule change
- [ ] (Spend, gated on go) bounded prep calibration measures general survival ≥ what ≥10 groups needs
- [ ] (Spend) a `frozen` general `release.json` with ≥10 groups, splits + normalizer — or a documented ceiling
