# Milestone-2 exclusion triage — are any pilot exclusions quality-preservingly fixable?

**Date:** 2026-11-24
**Input:** `reports/corpus-pilot/exclusions.json` (16 excluded structures from the 18-structure pilot).
**Question (PRD Milestone 2):** which failures are *fixable without quality loss* (retain) versus
*genuine* quality failures (keep excluded), with the gate and strict checks unchanged?

**Verdict: all 16 are genuine failures. No quality-preserving, cardinal-rule-compliant retention
exists. No structure is retained; no `src/` change is made.** The ≥10-group target is met by
acquisition breadth (Milestone 1), not by retaining failures.

## Per-structure triage
| structure | `error_type` | reason (verbatim prefix) | class | "fix" required | verdict |
|---|---|---|---|---|---|
| 1BNI_A | RuntimeError | provider added or ambiguously renamed a heavy atom: LYS CD | chemistry | chemistry reconciliation | **excluded — forbidden** |
| 1CSP_A | RuntimeError | provider added or ambiguously renamed a heavy atom: GLU CG | chemistry | chemistry reconciliation | **excluded — forbidden** |
| 1ENH_A | RuntimeError | provider added or ambiguously renamed a heavy atom: TER OT2 | chemistry (terminal) | chemistry reconciliation | **excluded — forbidden** |
| 1R69_A | RuntimeError | provider added or ambiguously renamed a heavy atom: TER OT2 | chemistry (terminal) | chemistry reconciliation | **excluded — forbidden** |
| 1TEN_A | RuntimeError | provider added or ambiguously renamed a heavy atom: TER N | chemistry (terminal) | chemistry reconciliation | **excluded — forbidden** |
| 6MRR_A | RuntimeError | provider added or ambiguously renamed a heavy atom: GLU CD | chemistry | chemistry reconciliation | **excluded — forbidden** |
| 1APS_A | RuntimeError | provider dropped 111 input protein atoms (H1, H2, H3, HG, …) | source-hydrogen | accept dropped/replaced source H | **excluded — forbidden** |
| 1VII_A | RuntimeError | provider dropped 95 input protein atoms (H1, H2, H3, HB3, …) | source-hydrogen | accept dropped/replaced source H | **excluded — forbidden** |
| 1LYZ_A | ValueError | mesh contains a degenerate triangle | degenerate mesh | mesh repair / degenerate-face removal | **excluded — forbidden** |
| 1MJC_A | ValueError | mesh contains a degenerate triangle | degenerate mesh | mesh repair | **excluded — forbidden** |
| 1PGB_A | ValueError | mesh contains a degenerate triangle | degenerate mesh | mesh repair | **excluded — forbidden** |
| 1SHG_A | ValueError | mesh contains a degenerate triangle | degenerate mesh | mesh repair | **excluded — forbidden** |
| 2CI2_I | ValueError | mesh contains a degenerate triangle | degenerate mesh | mesh repair | **excluded — forbidden** |
| 5L33_A | ValueError | mesh contains a degenerate triangle | degenerate mesh | mesh repair | **excluded — forbidden** |
| 5PTI_A | ValueError | unsupported HETATM in selected model: PO4 | unsupported heterogen | parameterize / strip ligand | **excluded — see note** |
| 7RSA_A | ValueError | unsupported HETATM in selected model: TBU | unsupported heterogen | parameterize / strip ligand | **excluded — see note** |

## Why each class is not quality-preservingly fixable
- **Chemistry (added/renamed heavy atom), 6 incl. the 3 terminal-atom cases.** Retaining these means
  accepting a provider-reconstructed or renamed heavy atom — chemistry reconciliation, removed on
  `fix/forbid-chemistry-reconciliation` and now a hard `RuntimeError` in
  `preparation/reconciliation.py`. Forbidden by the cardinal rule. The terminal-atom cases
  (`TER OT2`, `TER N`) are a *recorded* coordinate-preserving rename only when the provider output
  matches a source atom within 1e-3 Å; here the provider **added/ambiguously renamed**, which is
  reconstruction, not a matched rename.
- **Source-hydrogen accounting, 2.** Retaining these means tolerating dropped/replaced deposited
  hydrogens — hydrogen stripping. Forbidden; the strict adapter requires full source-hydrogen
  accounting.
- **Degenerate mesh, 6.** Retaining these means degenerate-face removal / normal fixing —
  mesh repair (`regularize_mesh`), de-wired on `fix/mesh-regularization-cardinal-rule`. Forbidden.
- **Unsupported heterogen, 2 (PO4, TBU).** The strict adapter rejects nonwater HETATM in the
  selected model. Retaining them needs either (a) force-field parameters for the heterogen — a
  parameterization fallback, explicitly out of scope — or (b) stripping the bound ligand and
  keeping the protein, which silently alters the molecule and its surface and is a chemistry/quality
  decision with no current support. Neither is quality-preserving under the present rules, so both
  stay excluded.

## Note on the heterogen class (the only arguable future extension)
PO4 (phosphate) and TBU (tert-butanol) are small non-polymer species; TBU in particular is a common
crystallization additive rather than a biological cofactor. A *future, separately-specified*
extension could define a vetted allowlist of inert additives to strip with a recorded,
per-structure justification (never a blanket parameterization fallback). That is a scoped
chemistry-policy decision requiring domain sign-off — **out of scope for Milestone 2**, which
changes no strict check. Recorded here so the option is not lost, not acted on.

## Conclusion
No structure is retained. `src/` is unchanged. The guard test
`tests/test_exclusions_stay_forbidden.py` pins this: every excluded structure maps to a
forbidden-ops class and stays excluded, and the eligible set remains exactly {1CRN_A, 1UBQ_A}. The
route to ≥10 groups is acquisition breadth (Milestone 1), prepared under the unchanged strict gate
in Milestone 3.
