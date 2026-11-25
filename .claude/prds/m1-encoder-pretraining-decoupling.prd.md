# M1 Encoder Pretraining — Decouple from the GBM Benchmark

## Problem

M1's surface-fingerprint encoder cannot be trained because `train_encoder` is gated on a **frozen
≥10-group benchmark release** (`training.py` refuses to run unless `release.json` is `frozen` with
hash-matched `splits.json` + `normalizer.json`). That release is required to come from the
**GBM-antigen corpus**, which is structurally unable to produce ≥10 eligible groups under strict
preparation — a documented ceiling (`reports/corpus-gbm-apo/CEILING.md`: ~6% strict-prep survival,
~3 measured / ~6–7 projected groups). The cardinal rule forbids lowering the gate to manufacture
one. So M1 training is blocked on a corpus that cannot honestly exist.

But this conflates two separate things: **(1) teaching the encoder to represent protein surfaces**,
which needs many clean, prep-survivable surfaces of *any* proteins, and **(2) a small GBM-specific
benchmark**, which is a downstream evaluation artifact. The encoder does not need GBM antigens to
learn surface features. Decoupling them unblocks M1 training without touching the gate or the
cardinal rule.

## Evidence

- `reports/corpus-gbm-apo/CEILING.md`: strict-prep survival ~6% on 49 high-res apo GBM structures
  (3 eligible); projection ~6–7 groups best-case, below the required 10. GBM antigens are drug
  targets — deposited ligand/ion-bound or failing strict chemistry/mesh.
- `reports/corpus-pilot/release.json`: `status:"blocked"`, `connected_group_count:2`,
  `required_groups:10`, `splits:null`, `normalizer:null`.
- `src/antigenify_surface/training.py`: the release loader raises unless `status=="frozen"` with
  matching `splits.json`/`normalizer.json`; `train_encoder` consumes per-split normalized graphs.
- `train_encoder` has **no entrypoint** — it is exercised only by `tests/test_training.py` with
  synthetic fixtures; `pyproject.toml` defines no training console-script.
- The same acquisition → strict-prep → `finalize_corpus.py` pipeline is corpus-agnostic: a general
  protein-surface corpus runs through it unchanged, and general clean apo domains are abundant.

## Users

- **Primary**: the Antigenify-SE(3) research programme — whoever needs a trained M1 surface encoder
  to evidence the M1–M4 pipeline and to drive M3b surface conditioning.
- **Not for**: anyone expecting a GBM-specific benchmark release — this PRD produces a *general*
  pretraining corpus and a trained encoder, and keeps the GBM set as a small downstream probe at its
  honest (sub-10) group count.

## Hypothesis

We believe **pretraining M1 on a general apo, prep-survivable protein-surface corpus — produced by
the existing pipeline at the unchanged strict gate — and retaining the GBM set only as a downstream
evaluation** will **yield a trained, reproducible M1 encoder** for **the research programme**.
We'll know we're right when **a frozen general-surface release exists (≥10 groups at the unchanged
gate), a training entrypoint runs `train_encoder` to completion on it producing a checkpoint, and the
GBM set is reported as held-out evaluation at its true group count — with no gate, threshold, or
cardinal-rule change.**

## Success Metrics

| Metric | Target | How measured |
|---|---|---|
| Frozen pretraining release | `status:"frozen"`, `benchmark_eligible:true`, ≥10 groups | general-corpus `release.json` |
| Strict checks unchanged | identity .30 / cov .80 / `required_groups` 10; no forbidden op | diff of the gate/config; `tests/test_geometry_layering.py`, `test_exclusions_stay_forbidden.py` green |
| General-corpus prep survival | materially > the GBM ~6% | eligibility rate over the general candidate set |
| Training runs | a checkpoint is produced from the frozen release | training entrypoint exit 0 + saved weights |
| GBM evaluation honesty | reported at its real group count, no ≥10 forcing | GBM eval report cites `CEILING.md` |

## Scope

**MVP** — the smallest path to a trained M1 encoder:
(a) define + acquire a **general protein-surface pretraining corpus** (apo, prep-survivable; reuse
the existing acquisition → strict-prep → `finalize_corpus.py` pipeline and gate **unchanged**) and
freeze it; (b) add a **training entrypoint** (CLI/console-script) wiring `train_encoder` to a frozen
release and saving a checkpoint; (c) keep the GBM corpus as a **separate held-out evaluation** at its
documented group count.

**Out of scope**
- Changing the eligibility gate, thresholds, `required_groups`, or the cardinal rule — unchanged.
- Forcing the GBM corpus to ≥10 groups — the documented ceiling stands.
- Mesh repair / chemistry reconciliation / hydrogen stripping / parameterization fallbacks — forbidden.
- M3b / M4 validation and any real M2 pool — downstream of a trained M1.
- Procuring long-run GPU infrastructure beyond what one reproducible pretraining run needs.

## Delivery Milestones
<!-- Business outcomes, not engineering tasks. /plan turns each into a plan. -->
<!-- Status: pending | in-progress | complete -->

| # | Milestone | Outcome | Status | Plan |
|---|---|---|---|---|
| 1 | General pretraining corpus frozen | A general apo protein-surface corpus acquired + prepared through the unchanged pipeline, frozen with ≥10 eligible groups, splits + normalizer produced | in-progress | `.claude/plans/m1-encoder-pretraining-decoupling.plan.md` |
| 2 | Training entrypoint + encoder checkpoint | A reproducible CLI runs `train_encoder` on the frozen release and produces a saved M1 checkpoint, GPU path documented | pending | — |
| 3 | GBM held-out evaluation | The GBM set evaluated as a downstream probe at its honest (sub-10) group count, no gate forced, results reported against `CEILING.md` | pending | — |

## Open Questions
- [ ] What defines the general pretraining corpus — source/criteria (e.g. non-redundant apo monomeric
  domains, resolution cutoff, taxonomy spread)? Must be prep-survivable at a far higher rate than GBM.
  `TBD — needs a candidate-set definition + a cleanup/apo reachability dry run (free, reuses apo_coverage.py)`.
- [ ] Does M3b surface-conditioning need *GBM-specific* surface features, or does a general-surface
  encoder suffice (optionally fine-tuned on the few eligible GBM groups)? `TBD`.
- [ ] How is a sub-10-group GBM set evaluated, given `assign_splits` requires ≥10? A different held-out
  protocol is needed for the probe. `TBD`.
- [ ] GPU/compute budget and location (Runpod GPU pod) for one reproducible pretraining run. `TBD`.

## Risks
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Domain shift: a general encoder underperforms on GBM surfaces | Medium | Medium | Report GBM eval honestly; optionally fine-tune on the eligible GBM groups; this PRD unblocks *training*, not a GBM claim |
| General corpus also suffers heavy strict-prep attrition | Low–Med | High | Verify with a free cleanup/apo reachability dry run before acquisition; general apo domains lack the drug-target HETATM problem, but confirm |
| Scope creep into a large general benchmark | Medium | Medium | MVP targets the smallest frozen corpus that trains the encoder, not a published general benchmark |
| Overclaiming a general encoder as a GBM/clinical result | Medium | High (integrity) | Keep GBM strictly a held-out probe; no vaccine/GBM/clinical performance claimed from pretraining |

---
*Status: DRAFT — requirements only. Implementation planning pending via /plan (per milestone).*
