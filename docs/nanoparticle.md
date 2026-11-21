# M4: nanoparticle fusion constructs

For one patient, M4 takes the accepted polyepitope scaffold designs from M3a and
builds fusion constructs that join each scaffold to a characterized
self-assembling subunit through a linker. It then checks each construct
structurally. Everything here is computational.

## What M4 consumes

1. An M3a `scaffold-v1` export for the patient.
2. The PDB directory that M3a's `pdb_dir` option wrote into.

M3a must have been run with `pdb_dir`, or M4 cannot run. Without it
`backbone_pdb` in the export is null, and gate 3 has no reference geometry for
the scaffold region. M4 refuses such an export and names this remedy.

## The subunit definition

The operator supplies, for the particle being used:

- the subunit structure file (`SubunitSpec.structure_path`) and its chain;
- the interface residue indices, 0-based, within that chain;
- the symmetry operators, as 3x3 proper rotations with the identity included;
- the fusion terminus (`"N"` puts the scaffold first, `"C"` puts it last).

These are particle-specific. The code does not guess them; it validates them
(operators must be proper rotations, interface indices must be in range) and
refuses what it cannot accept.

## Stages

| Stage | Module | Runs on |
|---|---|---|
| Load the M3a export and rebuild the layout | `nanoparticle/source.py` | laptop |
| Graft scaffold, linker and subunit into one chain | `nanoparticle/graft.py` | laptop |
| Redesign linker and scaffold body, subunit fixed | `nanoparticle/redesign.py` | GPU (ProteinMPNN) |
| Refold the construct | `scaffold/refold.py` via the driver | GPU (ESMFold) |
| Fold agreement, both regions | `nanoparticle/validate.py` | laptop |
| Expand copies, clash check, accessibility report | `nanoparticle/assembly.py` | laptop |
| Provenance, versioned export, run report | `nanoparticle/provenance.py`, `export.py`, `driver.py` | laptop |

ProteinMPNN designs only the linker and scaffold body. The epitope cassettes and
every subunit residue are fixed.

## The four gates

1. **Epitopes verbatim.** Every epitope residue is present at its assigned
   position.
2. **Subunit sequence preserved.** The subunit residues, interface included,
   are unchanged.
3. **Refold agreement.** The scaffold region and the subunit region each refold
   within their own scRMSD threshold.
4. **No clash.** Copies placed by the symmetry operators do not come closer than
   `clash_distance`. Accessibility is reported alongside and never gates.

Gates 1 and 2 failing indicates a tool or wiring fault: the designer was
told to hold those positions. The pipeline raises on an epitope fault and counts
interface faults apart in the ledger. Gates 3 and 4 failing is an ordinary
design outcome.

## Smoke-testing without a GPU

    python -m pytest tests/test_nanoparticle_*.py

`run_nanoparticle_driver(..., adapters="fake")` runs the whole path with
synthetic adapters from `nanoparticle/fakes.py`. The run report records
`adapters.mode == "fake"` and `preflight == {"ran": false, "skipped": false}`.
A fake run exercises the wiring and the gates; it says nothing about real
ProteinMPNN or ESMFold behaviour.

## Arming the real path

`adapters="real"` runs the preflight first (including a `subunit-structure`
check) and refuses to build any adapter if it is not satisfied. The gated test
needs a GPU pod with the `scaffold` extra installed:

    RUN_NANOPARTICLE=1 \
    ANTIGENIFY_M3A_EXPORT=... ANTIGENIFY_M3A_PDB_ROOT=... \
    ANTIGENIFY_SUBUNIT_PDB=... ANTIGENIFY_SUBUNIT_SPEC='{"interface_residues": [...], "operators": [...], "fusion_terminus": "N"}' \
    python -m pytest tests/integration/test_nanoparticle_real.py -q

With the flag unset the test skips, so a green run without it proves nothing
about the real path. With the flag set, a missing variable, tool or weight file
fails the test rather than skipping it.

## Reading the run report

`<patient>.run.json` (`nanoparticle-run-v1`) carries:

- `ledger`: the funnel counts, with epitope and interface failures kept apart
  from fold-gate and clash failures.
- `scrmsd`: `scaffold_scrmsd` and `subunit_scrmsd` distributions, each with its
  own threshold (`scaffold_threshold`, `subunit_threshold`). They are separate
  measurements; do not pool them.
- `yield`: constructs total and accepted. `acceptance_rate` is `null` when no
  constructs were produced, never `0.0`.
- `preflight`: whether the probe ran, passed, or was deliberately skipped.
- `provenance`: input hashes, versions and configuration.

## What a passing construct does and does not mean

An accepted construct means only what was measured: the epitope sequences are
present verbatim at their assigned positions, the subunit sequence is preserved,
both the scaffold region and the subunit region refold within their scRMSD
thresholds, and copies placed by the symmetry operators show no geometric clash.

The particle check is geometric. It cannot show that a construct self-assembles,
and it does not model assembly thermodynamics. Accessibility is a reported
neighbour count, not a gate and not a statement about any epitope.

Nothing M4 produces is evidence of expression, proteasomal cleavage, MHC
presentation, or immunogenicity.
