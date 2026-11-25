# Plan: M1 Corpus Expansion — Milestone 3 (Frozen benchmark release)

**Source PRD**: `.claude/prds/m1-corpus-expansion.prd.md`
**Selected Milestone**: Milestone 3 — Frozen benchmark release
**Complexity**: Large (data + ops + a small reviewed code bridge; real compute spend; remote env). No new science.

## Correction to the Milestone-2 plan
The M2 plan said preparation has "no batch driver." That was wrong: **`scripts/freeze_corpus.py` is
the batch driver.** It iterates the acquisition ledger, runs the strict provider chain per structure
(`prepare_with_descriptors`), builds the PyG surface graph (`graph.build_graph`), saves
`<storage>/graphs/<sid>.pt`, and writes `reports/.../eligibility.json`. `run_provider_pilot` is a
separate single-structure feasibility probe, not the driver. Milestone 3 drives the existing
pipeline; it does not rebuild it.

## Summary
Prepare a cost-prioritized subset of the Milestone-1 acquired pool through the **existing** strict
driver on a Linux provider environment, run the sequence audit and finalizer, and **freeze a release
only if ≥10 connected groups survive strict preparation** — gate, thresholds, and `required_groups`
unchanged. The deliverable is `release.json` with `status:"frozen"`, `benchmark_eligible:true`,
≥10 groups, splits + normalizer, and a clean homology audit. If fewer than 10 survive, the honest
output is a documented shortfall (stage more candidates or record the ceiling) — never a relaxed gate.

## Hard prerequisites / blockers (the real content of this milestone)
1. **Provider toolchain (environment blocker).** `freeze_corpus.py --provider <env> --msms <path>`
   needs PDB2PQR, APBS, MSMS, Open Babel, MDTraj, PROPKA in a pinned env (see `preparation/pilot.py`
   executable list). Not present here and not viable on this Apple-Silicon / 8 GB / ~7 GB-free Mac.
   → A **Linux CPU host (Runpod)** with the conda provider env. Compute spend; prep is CPU-bound
   (no GPU for corpus prep — GPU is only for M1 *training*, a later milestone).
2. **Acquisition-ledger bridge.** `freeze_corpus.py` consumes a ledger of
   `files:[{file, sha256, url, local_write_time_utc}]` (raw **.pdb + .cif pairs**, hashed) and
   `selections:{accession:{auth_asym_id, model}}`. The Milestone-1 `acquisition.json` lists
   `candidates:[…]` with neither raw files nor `selections`. → A new builder must download the
   raw PDB+mmCIF pairs from RCSB, hash them, and freeze per-accession chain/model selections.
3. **`candidate_selection` legacy constraint (`data/corpus.py:65`).** It requires a **one-character
   `auth_asym_id` and `model == 1`** — valid for the 4-char legacy pilot, but the new pool has
   multi-character chains (cryo-EM, large complexes). → Either (a) restrict the prepared subset to
   one-char-chain, model-1 structures (no code change, smaller pool), or (b) a reviewed, TDD'd
   generalization of `candidate_selection`/`select_chain_model` to multi-char chains. Decision gates
   the subset size.
4. **Cost-staged subset.** Preparing all 1095 candidates is wasteful and expensive. Prepare a
   prioritized subset (prefer the 12 prep-robust groups; high-resolution single-chain X-ray first)
   and extend with `--resume` only if <10 groups freeze.

## Patterns to Mirror
| Category | Source | Pattern |
|---|---|---|
| Batch prep driver | `scripts/freeze_corpus.py` | ledger → per-structure strict prep → graph `.pt` → `eligibility.json`; `--resume` appends |
| Ledger schema | `reports/corpus-pilot/acquisition.json` (consumed by freeze) | `files:[{file,sha256,url,local_write_time_utc}]`, `selections:{accession:{auth_asym_id,model}}` |
| Chain/model isolation | `data/corpus.py:candidate_selection` + `select_chain_model` | one author chain, model 1, water removed, HETATM rejected |
| Sequence audit | `scripts/audit_corpus_sequences.py` | MMseqs all-pairs → `alignments.json`, criteria `.30/.80/.80` unchanged |
| Gate arbiter | `scripts/finalize_corpus.py` | freezes only at ≥10 groups; emits splits + normalizer; exit 0 |
| Provider feasibility | `preparation/pilot.py:run_provider_pilot` | the exact executables/versions to install on the Linux host |

## Files to Change
| File | Action | Why |
|---|---|---|
| `scripts/build_acquisition_ledger.py` | CREATE | download RCSB .pdb+.cif pairs for the chosen subset, hash them, freeze `selections`, emit the freeze-compatible `acquisition.json` |
| `tests/test_build_acquisition_ledger.py` | CREATE | TDD the ledger shape + hash/selection invariants on a tiny fixture (GPU-free, network-mocked) |
| `src/antigenify_surface/data/corpus.py` | UPDATE *(only if subset option (b) chosen)* | reviewed, TDD'd generalization of `candidate_selection` to multi-char chains; otherwise untouched |
| `configs/preparation.json` | REFERENCE | provider config consumed by freeze; unchanged |
| `reports/corpus-gbm/` | CREATE (outputs) | new release report dir: `eligibility.json`, `alignments.json`, `release.json`, manifest, splits, normalizer |

## Tasks
### Task 1: Subset selection + acquisition-ledger builder
- **Action**: From `reports/corpus-candidates/acquisition.json`, choose the prioritized subset
  (robust groups first; one-char-chain model-1 unless Task 2 lifts that); download each accession's
  **.pdb and .cif** from RCSB with recorded `url` + write-time; hash; freeze `selections`. Emit a
  freeze-compatible `acquisition.json`.
- **Mirror**: the ledger schema in the pilot's `acquisition.json`; RCSB file endpoints.
- **Validate**: `tests/test_build_acquisition_ledger.py` green; every ledger `file` has a sha256 and a
  `selections` entry; `candidate_selection` accepts every entry without raising.

### Task 2: Chain-selection policy decision (one of two)
- **Action (a, default)**: restrict the subset to one-char-chain, model-1 structures — no code change.
  **Action (b)**: if (a) yields too thin a pool, generalize `candidate_selection`/`select_chain_model`
  to multi-char author chains under TDD (failing test first), preserving "one author chain, model 1,
  water removed, HETATM rejected".
- **Mirror**: `data/corpus.py:candidate_selection`, `select_chain_model`.
- **Validate**: existing corpus tests stay green; new tests cover multi-char chains if (b).

### Task 3: Provision the Linux provider environment (ops; spend)
- **Action**: Stand up a Runpod CPU host with the pinned provider env (PDB2PQR/APBS/MSMS/Open
  Babel/MDTraj/PROPKA) and MSMS binary; record versions matching `run_provider_pilot`'s probes.
- **Validate**: a single-structure `run_provider_pilot` passes on the host before batch prep.

### Task 4: Batch strict preparation (on the host)
- **Action**: Run `freeze_corpus.py --sources <ledger dir> --provider <env> --msms <path>
  --storage data/corpus-gbm --report reports/corpus-gbm` over the subset; stage with `--resume`.
- **Mirror**: `freeze_corpus.py`.
- **Validate**: `eligibility.json` produced; every eligible structure has a hash-verified graph;
  exclusions carry genuine `error_type`/`reason` (no forbidden retention).

### Task 5: Sequence audit + finalize
- **Action**: `audit_corpus_sequences.py` (MMseqs, unchanged criteria) → `alignments.json`;
  `finalize_corpus.py --report reports/corpus-gbm --release-id gbm-<date>` → `release.json`.
- **Mirror**: both scripts, unchanged.
- **Validate**: finalize exit 0 **iff** ≥10 groups; `release.json` `status:"frozen"`,
  `benchmark_eligible:true`, splits + normalizer present; `audit_splits` clean (0 cross-split hits).

### Task 6: Honesty + provenance close-out
- **Action**: Confirm no mesh repair / chemistry reconciliation / hydrogen stripping / parameterization
  fallback was used; record the prepared group count vs the Milestone-1 upper bound (attrition);
  update `docs/training.md` and a release DECISION with the real frozen result (no overclaim).
- **Validate**: auditor sweep clean; `tests/test_geometry_layering.py` + `tests/test_exclusions_stay_forbidden.py` green.

## Validation
```bash
# On the host, after prep:
PYTHONPATH=src python scripts/audit_corpus_sequences.py --sources reports/corpus-gbm --mmseqs "$(command -v mmseqs)" --report reports/corpus-gbm
PYTHONPATH=src python scripts/finalize_corpus.py --report reports/corpus-gbm --release-id gbm-2026-11-xx   # exit 0 only at >=10 groups
# Locally, GPU-free guards:
/opt/miniconda3/bin/python -m pytest tests/test_geometry_layering.py tests/test_exclusions_stay_forbidden.py tests/test_build_acquisition_ledger.py -q
```

## Risks
| Risk | Likelihood | Mitigation |
|---|---|---|
| Strict-prep attrition drops survivors below 10 | Medium | Prioritize the 12 robust groups; stage with `--resume`; add candidates before relaxing anything (never relax) |
| Provider toolchain hard to pin on Linux (MSMS age, APBS build) | Medium | Reuse the exact versions `run_provider_pilot` probes; verify on one structure (Task 3) before batch |
| Runpod compute cost grows with pool size | Medium | CPU host; smallest subset that clears 10; stop the host between stages (idle pods still bill) |
| `candidate_selection` generalization introduces a correctness bug | Low–Med | Prefer option (a); if (b), TDD + reviewer; keep the one-chain/model-1/water/HETATM invariants |
| Homology leakage across splits from the broader pool | Low | `audit_splits` after `assign_splits`; a violation fails `finalize_corpus.py` loudly |

## Outcome: DOCUMENTED CEILING (see `reports/corpus-gbm-apo/CEILING.md`)
Milestone 3 did not produce a frozen ≥10 release, and must not: Stage-A calibration measured ~6%
strict-prep survival (3 eligible / 49 apo), projecting ~6–7 groups best-case — below 10. The honest
outcome is a documented structural ceiling, not a lowered gate.
- [x] Pipeline (freeze_corpus.py + provider toolchain) verified end-to-end — real eligible surface graphs produced (CRYAB, PMEL, WT1)
- [x] Every prepared structure judged by the strict checks **as-is**; all 46 exclusions genuine
- [x] Gate, thresholds, and `required_groups` unchanged; **no forbidden op used**; no release fabricated
- [x] Prepared survival recorded honestly against the Milestone-1 reachability upper bound (no overclaim)
- [ ] ~~`release.json` frozen with ≥10 groups~~ — **not achievable from this pool under strict prep (ceiling)**
