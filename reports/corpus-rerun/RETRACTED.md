# RETRACTED (2026-11-23): corpus-rerun benchmark gate claim

The corpus re-run result in this directory ("benchmark gate PASSED", 11
connected groups, `status: "frozen"`, `benchmark_eligible: true`) is
**withdrawn as of 2026-11-23**.

## Why

The 11-group frozen result was produced with MSMS mesh regularization
(`regularize_mesh`). That is mesh repair, which the project's cardinal rule
forbids: a non-manifold or degenerate mesh must be rejected, not repaired.
The repair was removed from the strict descriptor and preparation paths in the
commit series on branch `fix/mesh-regularization-cardinal-rule`
(plan: mesh-regularization cardinal-rule reconciliation). Chains that reached
eligibility only through repair are not eligible.

## Status of record

The corpus status of record is `reports/corpus-pilot/release.json`:
`status: "blocked"`, `benchmark_eligible: false`, 2 connected groups.

`reports/corpus-rerun/release.json` and the other files here are left
unmodified as the evidence being retracted. They are not a basis for any
downstream claim.

## References

- `docs/corpus-expansion-diagnostics.md`: the shortfall is acquisition-dominated.
