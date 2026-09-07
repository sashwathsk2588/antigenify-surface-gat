# Scientific preparation provider gate

The real-provider gate prepares one deterministic structure and requires nonempty raw SES, electrostatic-potential, atom-SASA, and identity-mapping outputs. It establishes reproducibility defaults; it does not implement the numerical descriptors added in Tasks 7–8 and does not claim these parameters are optimized for vaccine design.

`PreparedAtoms` preserves stable atom IDs, coordinates, CHARMM charges and radii, biological residue indices, and provenance. Biological residue identity is the mapped source chain, residue number, and insertion code; force-field patch names such as `TER` remain raw provenance and do not create extra residues. Validation rejects shape mismatches, nonfinite values, and nonpositive radii. Every provider command is invoked as an argv list without a shell, under a bounded timeout, with exit code, cwd, executable hash, runtime, and stdout/stderr tails captured. Before a provider runs, its fixed-name expected outputs are removed, then every newly produced output is validated before acceptance.

## Frozen preparation

The accepted pilot uses the 1CRN example distributed with the external MSMS installation. Canonicalization retains its 327 `ATOM` records in 46 biological residues. The source has one blank chain; PDB2PQR assigns `A`, so mapping accepts that normalization only when residue number, insertion code, atom name, and coordinate match uniquely. Original blank-chain IDs remain in the sidecar. Every accepted provider atom assignment resolves to and covers all 46 source residues. Raw provider topology counts remain explicit: PDB2PQR/MSMS 54, MDTraj 55, and Open Babel 46 before reconciliation. The earlier vendored 5L33 run is retained as rejected evidence: its strict mesh was incomplete despite exit 0. Its compact tracked record includes the default-recovery argv, executable and output hashes, and all four mapped radius changes, so the investigation can be audited without the ignored raw directory.

PDB2PQR 3.6.1 and PROPKA 3.5.1 prepare at pH 7.4 with `--ff=CHARMM --ffout=CHARMM --drop-water --keep-chain`. CHARMM is the shared charge/radius parameterization because all 642 accepted prepared-atom radii are positive. The original AMBER proposal was run and rejected by this pipeline contract: ten hydroxyl hydrogens legitimately have radius 0.0000 in installed `AMBER.DAT`. Those outputs and exact identities remain in the raw evidence; they are not described as a force-field bug.

MSMS 2.6.1 computes a solvent-excluded surface with probe radius 1.4 Å and density 3 vertices/Å². Its primary command uses `-no_rest`, preventing default PBR recovery from increasing input radii. Accepted 1CRN produces 7,085 vertices and 14,166 faces, has zero boundary or nonmanifold edges, and its triangle area differs from analytical SES area by 1.43%; the default comparison changes no radii. Rejected 5L33 triggered default recovery changes for four mapped atoms, while strict mode produced a large mesh/analytical area discrepancy. MSMS receives cwd-relative basenames because this native executable terminated on a long absolute pytest path while succeeding on the identical XYZR from the same cwd.

APBS 3.4.1 uses the PDB2PQR-generated `mg-auto` geometry frozen in `pilot-locked.in`: temperature 298.15 K, solute dielectric 2, solvent dielectric 78.54, solvent radius 1.4 Å, linearized PB, and ±1 ions at 0.15 M with radii 1.815 and 1.875 Å. The installed standalone `inputgen` CLI has a reproducible output-path `TypeError`; `pdb2pqr --apbs-input` invokes the same installed sizing classes successfully. `apbs --version` prints 3.4.1 and exits 13 in the isolated cwd, while the actual calculation exits 0.

MDTraj 1.11.1 computes atom SASA with probe radius 0.14 nm, 960 sphere points, and output units nm². The accepted sidecar maps all 642 SASA columns and every MSMS closest-sphere index back to a prepared atom and residue. All 327 input atoms map uniquely and 22 CHARMM residue/atom renames are explicit. All 315 added hydrogens have parent heavy atoms: 290 from MDTraj bonds and 25 terminal atoms from a unique nearest-heavy match within the same chain/residue and 1.25 Å.

Open Babel runs independently on accepted 1CRN with `-p 7.4`. It reports 640 atoms, 327 heavy atoms, 313 hydrogens, 46 residues, and formal charge 0, matching the PDB2PQR total charge within floating-point precision. Provider warnings are retained in the command evidence.

## Running the gate

Unit tests do not require external providers. An explicitly requested provider test never skips missing tools:

```bash
ANTIGENIFY_PROVIDER_ENV=/absolute/path/to/provider-conda-env \
ANTIGENIFY_MSMS=/absolute/path/to/msms \
ANTIGENIFY_PROVIDER_SOURCE_PDB=/absolute/path/to/eligible-input.pdb \
.venv/bin/python -m pytest tests/integration/test_providers.py --run-providers -q
```

Set `ANTIGENIFY_PROVIDER_EVIDENCE_DIR` and `ANTIGENIFY_PROVIDER_SUMMARY` to retain raw outputs and publish a compact report. The checked pilot used `reports/provider-pilot/` for ignored raw data and `reports/provider-feasibility.json` for the tracked summary. Exact hashes and tested builds are in `configs/preparation-lock.json`.

## Licensing

MSMS is kept external. Its published terms permit free academic research and teaching and direct commercial researchers to contact Michel Sanner; no redistribution grant is assumed. PDB2PQR and APBS are BSD-3-Clause, Open Babel is GPL-2.0-only, and MDTraj is LGPL-2.1-or-later. The feasibility report records the source URLs and installed package provenance.
