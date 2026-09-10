# Diagnosis: chemistry-stage rejections in the corpus pilot

Source used: `reports/corpus-pilot/eligibility.json` (18 records — byte-identical to
`reports/corpus-pilot/original18/eligibility.json`, which is a preserved copy of the
same run; either file gives the same 18-structure results).

`scripts/diagnose_reconciliation.py reports/corpus-pilot/eligibility.json` finds
**8 chemistry-stage rejections** out of 18 structures, matching the "roughly 8"
estimate in the task brief:

```
1APS_A: provider dropped 111 input protein atoms: ['H1', 'H2', 'H3', 'HG', 'H', 'H', 'H', 'H', 'H', 'H']
1BNI_A: provider added or ambiguously renamed a heavy atom: LYS CD
1CSP_A: provider added or ambiguously renamed a heavy atom: GLU CG
1ENH_A: provider added or ambiguously renamed a heavy atom: TER OT2
1R69_A: provider added or ambiguously renamed a heavy atom: TER OT2
1TEN_A: provider added or ambiguously renamed a heavy atom: TER N
1VII_A: provider dropped 95 input protein atoms: ['H1', 'H2', 'H3', 'HB3', 'HG3', 'H', 'HB3', 'H', 'HB3', 'HG']
6MRR_A: provider added or ambiguously renamed a heavy atom: GLU CD
```

The remaining 10/18 non-chemistry exclusions are surface-mesh failures
(`surface mesh contains a degenerate triangle`, 6 structures), unsupported HETATM
residues (`PO4`, `TBU`; 2 structures), and 2 structures that pass (`1CRN_A`, `1UBQ_A`
have `graph_eligible: null` — not evaluated at the chemistry stage in this run).
Those are out of scope for this task.

For every case below, the raw PQR/PDB lines were read directly from
`data/corpus-pilot/work/<ACCESSION>_<CHAIN>/prepare-*/{prepared.pqr,canonical.pdb}`
(not inferred from the JSON error text). The exact failing provider record and
source-side candidates were located by re-running the actual mapping logic from
`_map_prepared_records` (`src/antigenify_surface/preparation/chemistry.py:152-302`)
against those already-generated files — no provider binaries were invoked and no
source file was modified.

---

## The `TER` question — resolved: (a), not (b)

**Verdict: (a). PDB2PQR genuinely emits terminal-patch atoms labeled with residue
name `TER`. `_parse_pqr`'s fixed-width column slicing is correct.**

Evidence — raw line from `data/corpus-pilot/work/1ENH_A/prepare-*/prepared.pqr`:

```
ATOM    930  C   TER A  56     -17.109  35.023  46.768  0.3400 2.0000
```

Column-by-column decode using the exact slices `_pdb_record` (chemistry.py:47-62) uses:

| slice | value | field |
|---|---|---|
| `line[:6]` | `'ATOM  '` | record type |
| `line[6:11]` | `'  930'` | serial |
| `line[12:16]` | `' C  '` | atom name |
| `line[16:17]` | `' '` | altloc |
| `line[17:20]` | `'TER'` | residue name |
| `line[21:22]` | `'A'` | chain |
| `line[22:26]` | `'  56'` | residue number |

Every field lands exactly where it should: chain `A`, residue number `56` match the
real biological residue (`ILE 56`, the last residue of chain A in
`canonical.pdb`), and the coordinates (`-17.109 35.023 46.768`) are bit-identical to
that residue's real `C` atom:

```
ATOM    461  C   ILE A  56     -17.109  35.023  46.768  1.00 54.89           C
```

So the parser is not mis-slicing anything — `TER` really is the literal residue-name
string PDB2PQR wrote into columns 18-20 of these `ATOM` lines. This is PDB2PQR/CHARMM's
own naming convention for terminal-patch atoms: it applies at **both** chain ends —
the C-terminal carboxylate patch (`C`, `OT1`, `OT2` at residue 56 above) and, in
`1TEN_A`, the N-terminal amine patch (`N`, `CA`, `HT1`, `HT2`, `HT3` at residue 802,
confirmed below). The file also contains a genuine, separate PDB `TER` record on its
own line at the very end of `prepared.pqr` (before `END`); `_parse_pqr`'s
`line[:6].strip() not in {"ATOM", "HETATM"}` filter correctly discards that line
because its record type is `TER`, not `ATOM` — it plays no part in these failures.

**Consequence for the later task:** an alias table mapping provider atom name →
source atom name is the right shape of fix (not a parser fix), but see below —
the two observed `TER` failures are not simple renames; they are genuine rebuilt
atoms (see per-case sections). A `TER`→real-residue-name substitution is not needed
either, since `_same_residue` (chemistry.py:141-149) already resolves the residue by
chain/residue-number/insertion-code and never inspects `residue_name`; the source's
real residue name (`ILE`, `THR`, `ARG`) is what ends up in `source_residue_name`
regardless of what PDB2PQR calls it.

---

## Case-by-case evidence

### 1. `GLU CG` — `1CSP_A`, residue 3 — **rebuilt heavy atom**

Provider line (`data/corpus-pilot/work/1CSP_A/prepare-*/prepared.pqr:44`):
```
ATOM     44  CG  GLU A   3       7.811  24.019  14.494 -0.2800 2.1750
```
All source lines for chain A residue 3 (`canonical.pdb`):
```
ATOM     17  N   GLU A   3       8.812  22.000  12.402  1.00 31.87           N
ATOM     18  CA  GLU A   3       9.371  22.051  13.749  1.00 27.67           C
ATOM     19  C   GLU A   3       9.725  20.622  14.028  1.00 25.85           C
ATOM     20  O   GLU A   3       8.870  19.754  13.842  1.00 26.94           O
ATOM     21  CB  GLU A   3       8.340  22.612  14.725  1.00 27.64           C
```
The source residue stops at `CB`; there is no `CG`, `CD`, `OE1`, or `OE2` anywhere in
the source for this residue, under any name or coordinate. PDB2PQR fully rebuilt the
missing tail of the glutamate side chain (this is a deposited structure with a
partially-modeled/disordered side chain). No alternate name in the source could
account for the atom — it is genuinely absent, not renamed.

### 2. `LYS CD` — `1BNI_A`, residue 19 — **rebuilt heavy atom**

Provider line (`prepared.pqr:258`):
```
ATOM    258  CD  LYS A  19      31.373  38.849  49.024 -0.1800 2.1750
```
Source lines for chain A residue 19:
```
ATOM    132  N   LYS A  19      31.024  43.506  49.454  1.00 28.98           N
ATOM    133  CA  LYS A  19      31.095  42.728  48.221  1.00 27.19           C
ATOM    134  C   LYS A  19      29.734  42.806  47.515  1.00 25.44           C
ATOM    135  O   LYS A  19      28.724  43.224  48.076  1.00 24.14           O
ATOM    136  CB  LYS A  19      31.564  41.292  48.444  1.00 28.56           C
ATOM    137  CG  LYS A  19      30.724  40.111  48.874  1.00 27.61           C
```
Source stops at `CG`; `CD`/`CE`/`NZ` are absent. Same pattern as above — genuinely
missing, not renamed.

### 3. `GLU CD` — `6MRR_A`, residue 11 — **rebuilt heavy atom**

Provider line (`prepared.pqr:177`):
```
ATOM    177  CD  GLU A  11      -2.700   4.555  -0.547  0.6200 2.0000
```
Source lines for chain A residue 11 (this source structure already carries its own
hydrogens up to `CG`, unlike the two cases above):
```
ATOM    171  N   GLU A  11      -6.291   1.085  -0.528  1.00 10.01           N
ATOM    172  CA  GLU A  11      -5.465   1.902  -1.408  1.00 11.02           C
ATOM    173  C   GLU A  11      -4.696   1.044  -2.401  1.00 10.10           C
ATOM    174  O   GLU A  11      -4.583   1.398  -3.577  1.00 11.33           O
ATOM    175  CB  GLU A  11      -4.513   2.746  -0.566  1.00 14.70           C
ATOM    176  CG  GLU A  11      -3.574   3.630  -1.357  1.00 21.21           C
ATOM    177  H   GLU A  11      -6.085   1.137   0.306  1.00 12.01           H
ATOM    178  HA  GLU A  11      -6.033   2.499  -1.920  1.00 13.22           H
ATOM    179  HB2 GLU A  11      -5.041   3.322   0.009  1.00 17.64           H
ATOM    180  HB3 GLU A  11      -3.968   2.150  -0.029  1.00 17.64           H
ATOM    181  HG2 GLU A  11      -2.993   3.077  -1.903  1.00 25.46           H
ATOM    182  HG3 GLU A  11      -4.095   4.225  -1.918  1.00 25.46           H
```
Again the side chain is truncated at `CG` in the source (a common consequence of weak
electron density for flexible Glu/Lys tails); `CD`/`OE1`/`OE2` do not exist under any
name. Genuinely rebuilt, not renamed.

### 4. `TER OT2` — `1ENH_A`, residue 56 (`ILE`, C-terminus) — **rebuilt heavy atom**

Provider lines (`prepared.pqr:930-936`):
```
ATOM    930  C   TER A  56     -17.109  35.023  46.768  0.3400 2.0000
ATOM    931  OT1 TER A  56     -18.354  35.185  46.738 -0.6700 1.7000
...
ATOM    936  OT2 TER A  56     -16.803  34.287  47.678 -0.6700 1.7000
```
Source lines for residue 56:
```
ATOM    459  N   ILE A  56     -15.449  36.806  46.312  1.00 51.41           N
ATOM    460  CA  ILE A  56     -16.251  35.744  45.710  1.00 52.89           C
ATOM    461  C   ILE A  56     -17.109  35.023  46.768  1.00 54.89           C
ATOM    462  O   ILE A  56     -18.354  35.185  46.738  1.00 55.74           O
ATOM    463  CB  ILE A  56     -15.293  34.740  44.955  1.00 52.16           C
ATOM    464  CG1 ILE A  56     -15.588  34.749  43.449  1.00 52.33           C
ATOM    465  CG2 ILE A  56     -15.310  33.345  45.585  1.00 51.95           C
ATOM    466  CD1 ILE A  56     -15.152  36.037  42.743  1.00 49.50           C
```
`C` matches the source `C` atom exactly by coordinate (already resolved by the
existing exact-name path, no failure). `OT1` matches the source `O` atom exactly by
coordinate (`-18.354 35.185 46.738`, resolved by the existing coordinate-rename
fallback, no failure). But `OT2` (`-16.803 34.287 47.678`) has **no** match anywhere
in the source residue by name or coordinate — the source structure only recorded one
carbonyl/carboxylate oxygen (`O`) for this terminal residue, not the second oxygen a
free C-terminal carboxylate needs. PDB2PQR's `CTER` patch adds this second oxygen
from ideal geometry. This is the atom that trips the "added or ambiguously renamed"
error; the residue name printed in the error (`TER`) is just PDB2PQR's patch label,
per the `TER` finding above.

### 5. `TER OT2` — `1R69_A`, residue 63 (`THR`, C-terminus) — **rebuilt heavy atom**

Provider lines (`prepared.pqr:985-990`):
```
ATOM    985  C   TER A  63       1.364  -8.265  19.132  0.3400 2.0000
ATOM    986  OT1 TER A  63       1.410  -8.808  17.990 -0.6700 1.7000
...
ATOM    990  OT2 TER A  63       1.802  -7.195  19.166 -0.6700 1.7000
```
Source lines for residue 63:
```
ATOM    478  N   THR A  63      -0.715  -8.954  20.252  1.00 31.98           N
ATOM    479  CA  THR A  63       0.725  -9.218  20.148  1.00 30.24           C
ATOM    480  C   THR A  63       1.364  -8.265  19.132  1.00 26.10           C
ATOM    481  O   THR A  63       1.410  -8.808  17.990  1.00 33.81           O
ATOM    482  CB  THR A  63       1.056 -10.701  19.724  1.00 33.62           C
ATOM    483  OG1 THR A  63       0.418 -11.559  20.720  1.00 39.24           O
ATOM    484  CG2 THR A  63       2.549 -11.013  19.594  1.00 33.76           C
```
Identical pattern to case 4: `C`→`C` and `OT1`→`O` resolve by coordinate; `OT2`
(`1.802 -7.195 19.166`) has no source counterpart at all. Genuinely rebuilt.

### 6. `TER N` — `1TEN_A`, residue 802 (`ARG`, N-terminus) — **rebuilt heavy atom**

Provider lines (`prepared.pqr:1-12`):
```
ATOM      1  C   ARG A 802      31.142  34.383  12.972  0.5100 2.0000
ATOM      2  O   ARG A 802      32.275  34.066  13.343 -0.5100 1.7000
ATOM      3  N   TER A 802      28.913  34.685  13.878 -0.3000 1.8500
ATOM      4  CA  TER A 802      29.903  33.683  13.504  0.2100 2.2750
...
ATOM     12  HT1 TER A 802      28.221  34.277  14.478  0.3300 0.2245
```
Every source line for chain A residue 802 (`canonical.pdb`, and confirmed already
present in the raw deposited file `data/corpus-pilot/raw/1TEN.pdb`):
```
ATOM      1  C   ARG A 802      31.142  34.383  12.972  1.00 35.79           C
ATOM      2  O   ARG A 802      32.275  34.066  13.343  1.00 36.69           O
```
The very first residue of this chain was deposited with **only its `C` and `O`
atoms** — `N`, `CA`, `CB`, and the rest of the arginine side chain were never
resolved/deposited (residue 803 immediately follows with a full atom list, so this
is not a numbering artifact). PDB2PQR's `NTER` patch requires a complete backbone
to build the charged amine group, so it rebuilt `N` and `CA` from ideal geometry —
neither exists in the source under any name. This is the same "rebuilt because
genuinely missing" mechanism as the side-chain cases above, occurring at the chain
terminus.

### 7. `provider dropped 111 input protein atoms` — `1APS_A` — **source hydrogen replaced**

`1APS` is a solution-NMR entry (`EXPDTA SOLUTION NMR` in
`data/corpus-pilot/raw/1APS.pdb`) that was deposited with its own hydrogens, e.g.
residue 1 (`SER`, N-terminus):
```
ATOM      1  N   SER A   1      13.880   8.790 -14.110  1.00  0.00           N
...
ATOM      7  H1  SER A   1      13.470   8.610 -13.210  1.00  0.00           H
ATOM      8  H2  SER A   1      14.870   8.780 -14.010  1.00  0.00           H
ATOM      9  H3  SER A   1      13.560   9.680 -14.440  1.00  0.00           H
ATOM     10  HG  SER A   1      15.840   7.720 -15.790  1.00  0.00           H
```
PDB2PQR re-protonates from scratch and writes its own hydrogens at re-idealized
positions with its own names, e.g. for the same residue:
```
ATOM      7  HT1 TER A   1      13.411   9.645 -14.332  0.3300 0.2245
ATOM     11  HT2 TER A   1      13.664   8.530 -13.169  0.3300 0.2245
ATOM     12  HT3 TER A   1      14.867   8.923 -14.197  0.3300 0.2245
ATOM     13  HG1 TER A   1      15.760   8.006 -17.335  0.4300 0.2245
```
Neither the names (`H1`/`H2`/`H3`/`HG` vs `HT1`/`HT2`/`HT3`/`HG1`) nor the
coordinates match closely enough (`atol=1e-3`) for the existing name/coordinate
matchers to connect them, so all 111 source hydrogens end up unused and are reported
dropped. Re-running the mapping logic directly (not just reading the error message)
confirms **all 111 dropped atoms have element `H`** — zero non-hydrogen atoms among
them.

### 8. `provider dropped 95 input protein atoms` — `1VII_A` — **source hydrogen replaced**

`1VII` is also solution NMR (`EXPDTA SOLUTION NMR`) with its own deposited
hydrogens, replaced the same way. Re-running the mapping logic confirms **all 95
dropped atoms have element `H`** — zero non-hydrogen atoms among them (spot sample:
`H`, `HB3`, `HG3`, `HG` at residues 46-48).

---

## Classification summary

| # | Structure/chain | Message | Classification |
|---|---|---|---|
| 1 | 1CSP_A | `GLU CG` | rebuilt heavy atom |
| 2 | 1BNI_A | `LYS CD` | rebuilt heavy atom |
| 3 | 6MRR_A | `GLU CD` | rebuilt heavy atom |
| 4 | 1ENH_A | `TER OT2` | rebuilt heavy atom |
| 5 | 1R69_A | `TER OT2` | rebuilt heavy atom |
| 6 | 1TEN_A | `TER N` | rebuilt heavy atom |
| 7 | 1APS_A | dropped 111 atoms | source hydrogen replaced |
| 8 | 1VII_A | dropped 95 atoms | source hydrogen replaced |

Counts by category: **rebuilt heavy atom: 6, source hydrogen replaced: 2,
terminal alias: 0, genuine heavy-atom loss: 0, parser bug: 0.**

No case in this pilot is a `parser bug` (the `TER` question is resolved as (a), see
above) and no case is `genuine heavy-atom loss` (every dropped atom across both
"dropped" failures is a hydrogen — no source heavy atom is ever left unmapped in
this pilot).

## Terminal-alias section

No failure in this pilot is fixable by a pure atom-name alias — both `TER OT2`
cases and the `TER N` case are genuinely missing atoms with no source counterpart
under any name (see cases 4-6 above), so there is nothing to put in a rename table
for them.

For completeness, one real terminal rename *is* present in the data but it never
causes a failure today, because `_map_prepared_records`'s existing
exact-coordinate fallback already resolves it (chemistry.py:214-230):

| provider atom name | provider residue label | source atom name it resolves to | evidence |
|---|---|---|---|
| `OT1` | `TER` | `O` | `1ENH_A` residue 56: provider `OT1` at `(-18.354, 35.185, 46.738)` == source `O` at `(-18.354, 35.185, 46.738)` exactly; same pattern at `1R69_A` residue 63 (`OT1` == source `O` at `(1.410, -8.808, 17.990)`) |

If a later task wants to shortcut terminal-atom matching with an explicit alias
table instead of relying on coordinate fallback, `OT1 → O` is the one evidenced
entry to seed it with. `OT2`, and the N-terminal `N`/`CA`/`HT1`/`HT2`/`HT3` atoms
in the `1TEN_A` case, are not aliases of anything in the source — they must stay
classified as rebuilt/added atoms.
