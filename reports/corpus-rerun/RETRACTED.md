# RETRACTED (2026-11-23): corpus-rerun benchmark gate claim

The corpus re-run result in this directory ("benchmark gate PASSED", 11
connected groups, `status: "frozen"`, `benchmark_eligible: true`) is
**withdrawn as of 2026-11-23**.

## Why

The 11-group frozen result depended on **two** operations of a class the
project's cardinal rule forbids:

1. **MSMS mesh regularization** (`regularize_mesh`): mesh repair. It made 1MJC,
   1PGB, 1SHG and 2CI2 eligible. It was removed from the strict descriptor and
   preparation paths by acf8c5f (`bundle.py`) and 54321c8 (`raw.py`) on branch
   `fix/mesh-regularization-cardinal-rule`.
2. **Provider chemistry reconciliation** (SUMMARY.md, Task 2): accepting
   provider-reconstructed heavy atoms and replaced/dropped source hydrogens. It
   made 1APS, 1VII, 1CSP, 1ENH, 1R69 and 1TEN eligible. This is **still live**
   in `src/antigenify_surface/preparation/reconciliation.py` and is separately
   under review against the cardinal rule; `docs/corpus-expansion-diagnostics.md`
   classes hydrogen stripping and atom reconstruction as forbidden.

## Status

`reports/corpus-pilot/release.json` (`status: "blocked"`,
`benchmark_eligible: false`, 2 connected groups) is the status of the **pilot
artifact**. The current strict code has **not been re-run**, and until chemistry
reconciliation is also resolved the group count the current code would produce
is **unverified**. Nothing here states or implies a current-code count.

`reports/corpus-rerun/release.json` and the other files here are left
unmodified as the evidence being retracted. They are not a basis for any
downstream claim.

## References

- `docs/corpus-expansion-diagnostics.md`: the shortfall is acquisition-dominated.
