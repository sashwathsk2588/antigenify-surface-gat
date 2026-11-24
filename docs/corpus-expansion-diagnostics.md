# Corpus expansion diagnostics — exclusion triage

Companion to `.claude/prds/m1-corpus-expansion.prd.md`. This is the diagnostic that
answers the PRD's first open question — *where is the leverage to reach ≥10 eligible
groups?* — by triaging the 16 pilot structures that fail strict preparation, against the
project's cardinal integrity rule.

The cardinal rule (`docs/training.md`): the frozen corpus was built with **"No radius
restarts, mesh repairs, hydrogen stripping or parameterization fallbacks."** Any "fix" that
requires one of those is not available without an explicit, recorded change to the
project's integrity stance.

## State today

`reports/corpus-pilot/release.json`: `status: blocked`, 2 of 10 required eligible groups
(`1CRN_A`, `1UBQ_A`). Of the 18-structure pilot, **16 fail strict preparation**
(`reports/corpus-pilot/exclusions.json`), in four classes.

## The 16 failures, triaged

| Class | n | Structures (reason) | Raise site | Fixable within the cardinal rule? |
|---|---|---|---|---|
| Degenerate mesh | 6 | 1LYZ, 1MJC, 1PGB, 1SHG, 2CI2, 5L33 — "mesh contains a degenerate triangle" | `descriptors/mesh.py:146,153` | **No.** The only fixes are degenerate-face removal (`descriptors/regularize.py`; it had been wired onto the strict path in `descriptors/bundle.py` and `preparation/raw.py` and was removed in commits acf8c5f (`bundle.py`) and 54321c8 (`raw.py`) on `fix/mesh-regularization-cardinal-rule`; 9f9d345 is the guard test and 351449a the retraction of the corpus-rerun claim, so the strict path again rejects these meshes) or MSMS re-parameterization. Both are "mesh repair" / "parameterization fallback" — forbidden. |
| Heavy-atom added/renamed | 6 | side-chain: 1BNI (LYS CD), 1CSP (GLU CG), 6MRR (GLU CD); terminal: 1ENH, 1R69 (TER OT2), 1TEN (TER N) | `preparation/reconciliation.py:66` (`classify_provider_atom` raise), `preparation/chemistry.py:149-214` | **Partly, unverified.** The 3 **terminal-atom (TER)** cases look like a terminal-oxygen/nitrogen naming-convention mismatch (same atom, provider renamed at the chain terminus) — plausibly recoverable by reconciling terminal naming. The 3 **side-chain** cases: if the provider genuinely added a heavy atom absent from the deposit, rejection is correct and recovering them = accepting reconstruction (forbidden). Needs per-structure inspection; **≤3 recoverable.** *Pilot-run behavior (release original18-2026-09-10) is unchanged: these structures fail. After an intermediate state in which `reconciliation.py` classified and kept such atoms, it now rejects them (forbidden; removed on `fix/forbid-chemistry-reconciliation`, commits beb78a6/ff70e0f/0f0d048).* |
| Dropped input hydrogens | 2 | 1APS (111 H), 1VII (95 H) — NMR structures with explicit hydrogens the provider dropped | `preparation/reconciliation.py:80` (`classify_dropped_atom` raise) | **No.** Accepting the dropped hydrogens is hydrogen stripping — forbidden. *Pilot-run behavior (release original18-2026-09-10) is unchanged: these structures fail. After an intermediate state in which `reconciliation.py` classified and kept such atoms, it now rejects them (forbidden; removed on `fix/forbid-chemistry-reconciliation`, commits beb78a6/ff70e0f/0f0d048).* |
| Unsupported HETATM | 2 | 5PTI (PO4), 7RSA (TBU) | `data/corpus.py:47`, `preparation/chemistry.py:91-94` | **Most likely yes.** TBU is a cryoprotectant and PO4 is likely a buffer additive; excluding non-functional heterogens from the selected model is a *selection* decision, not mesh/hydrogen/parameter work. Plausibly quality-preserving (PO4 needs a functional-vs-additive check). |

## Conclusion (the leverage finding)

Within the cardinal rule, preparation robustness can recover **at most ~2–5 of the 16**:
the 2 HETATM cases, plus up to 3 terminal-atom naming cases pending inspection. The two
largest-or-equal blocked classes — degenerate mesh (6) and dropped hydrogens (2), 8 of 16 —
are each walled off by a forbidden operation.

So the optimistic recoverable corpus is 2 (current) + ~5 ≈ **7 eligible structures ≈ 7
groups — still short of 10.** The two PRD levers do **not** combine as hoped: *"loosen the
pipeline"* is largely blocked by the project's own integrity rules, which makes reaching
≥10 **acquisition-dominated**. And acquired structures must survive the same strict
pipeline — the pilot's survival rate was 2/18 ≈ 11% — so a meaningful expansion needs a
large candidate pool, not a handful.

## Recommended next steps (decision: acquisition-first, cardinal rule intact)

1. **Recover the safe cases** (quality-preserving, gate unchanged), each as its own
   verified change with the triage evidence attached:
   - HETATM selection policy for non-functional additives (TBU certainly; PO4 after a
     functional-role check). ~2 structures.
   - Verify the 3 terminal-atom (TER) cases are a naming-convention mismatch, not genuine
     additions; reconcile terminal naming only if so. ≤3 structures.
2. **Acquisition at scale.** Because survival is ~11%, size the candidate pool accordingly,
   with recorded provenance per `docs/training.md` (`acquisition.json` ledger, explicit
   `selections`). Targets are `TBD — needs validation`.
3. **Reachability dry run** on the acquired candidate pool *before* paying for MSMS/APBS:
   sequence-only clustering (`scripts/audit_corpus_sequences.py` standalone →
   `cluster_alignments` → `connected_groups`) gives an upper bound on group count; the real
   count is lower because it only counts structures that survive preparation.

What stays off the table (cardinal rule intact): degenerate-face removal, MSMS
re-parameterization, hydrogen stripping, radius restarts, and any lowering of the ≥10 gate
or the identity≥0.30 / coverage≥0.80 thresholds. If reaching ≥10 proves impossible within
the rule, the honest outcome is a **documented ceiling**, escalated — not a lowered bar.

## Provenance note

Triage classes and raise sites are from `reports/corpus-pilot/exclusions.json` and the
preparation modules as they stand. The `exclusions.json` reason strings were produced by a
sibling repo (`…/Biohub/antigenify-gat`, see `release.json`), so wording may differ
slightly from current `src/`, but the structure ids, error types, and failure classes are
the record. The terminal-atom and PO4 "plausibly fixable" verdicts are **unverified
hypotheses** pending per-structure inspection, not established facts.
