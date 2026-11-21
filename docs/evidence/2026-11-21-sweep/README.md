# Evidence: 2026-11-21 M3a diagnostic sweep (epitope load vs refoldability)

A diagnostic run to explain why M3a accepts 0 designs: does scRMSD improve as the
epitope load drops, or stay ~15-20 A regardless? Answer: **the fixed fraction (how much
of the chain is pinned to epitope residues) drives refoldability; scaffold length barely
matters.** At the lightest load the best design nearly passes.

All times UTC. Runpod A40 pod `waice3t5e9kvw4`, CA-MTL-1, from `environment.yml` at
commit `bed2fe1`. Input pool: the synthetic placeholder pool (`provenance.origin:
synthetic`) — single-residue epitopes, NOT M2 output, no patient meaning.

## The three points

Everything held fixed (flank AAY, body_per_epitope 25, seeds, thresholds); only
`n_epitopes` varied, which changes both the scaffold length and the fixed fraction.
Fixed fraction = `n*15 / length`; length is `n*40` unless clamped to the 100 minimum.

| config | n_epitopes | length | fixed residues | fixed % | scRMSD min | scRMSD median | pLDDT median | pLDDT max | accepted (<=2.0 A) |
|---|---|---|---|---|---|---|---|---|---|
| **n=1** | 1 | 100 (clamped) | 15 | **15%** | **2.50** | **5.50** | **57.2** | **74.6** | 0/48 |
| **n=3** | 3 | 120 | 45 | 37.5% | 8.77 | 17.07 | 41.9 | 51.9 | 0/48 |
| **n=5** | 5 | 200 | 75 | 37.5% | 15.5 | 19.4 | ~40 | 47.8 | 0/80 |

n=5 is the already-committed anchor from `../2026-11-21-a40` (two runs, medians 19.34 /
19.49 A); n=1 and n=3 are this sweep (`sweep.log`, `out_n1/`, `out_n3/`; 6 backbones x 8
seqs = 48 designs each, `SWEEP_n1_RC=0 after 1190s`, `SWEEP_n3_RC=0 after 1188s`).

## What it establishes

1. **Fixed fraction is the driver, not length.** n=3 (length 120, 37.5% fixed) and n=5
   (length 200, 37.5% fixed) are close — median 17.1 vs 19.4 A, pLDDT ~42 vs ~40 — so
   shortening the scaffold 200->120 at constant fixed fraction barely helped. Dropping
   the fixed fraction 37.5%->15% (n=1) moved the median ~3x, 17-19 -> 5.5 A, and lifted
   pLDDT ~40 -> 57. Because n=1 and n=3 are nearly the same length (100 vs 120), the n=1
   improvement is attributable to the lower fixed fraction, not the small length change.
2. **The approach is not structurally hopeless.** This overturns the earlier reading that
   M3a might be inherently non-refolding. At 15% fixed the best single design reached
   **2.50 A** — just above the 2.0 A threshold — and ESMFold confidence rose markedly
   (pLDDT max 74.6). Refoldability is a smooth function of epitope load, not a wall.
3. **Still 0 accepted** at the 2.0 A threshold across all three points (0/48, 0/48,
   0/80). The light regime is *near* passing, not passing.
4. **Epitopes preserved, no refold failures** in every run (`epitope_fail: 0`,
   `refold_fail: 0`), as in the committed M3a runs.

## The actionable lever (claim-safe)

The data points at lowering the **fixed fraction** rather than touching the threshold
(which would be a claim-discipline violation). Two honest ways to do that without
dropping epitopes:
- **Raise `body_per_epitope`** (currently 25): more designable linker between cassettes
  lowers the fixed fraction at the same epitope count. At 15% fixed the construct nearly
  passed, so a body budget that holds the fixed fraction near ~15-20% is the regime to
  test next.
- **Fewer/shorter epitopes per scaffold** (e.g. 1-2 instead of 5), accepting more
  scaffolds per patient to carry the full pool.

Neither is implemented or validated here — this sweep motivates them, it does not test
them.

## Follow-up: the body_per_epitope regime (artifacts in `body-regime/`)

Tested the lever directly: hold `n_epitopes=3` and raise `body_per_epitope` (more
designable linker) so the fixed fraction drops while the scaffold gets LONGER. If scRMSD
falls as the fixed fraction drops even though length rises, fixed fraction is the lever.

| body | length | % fixed | scRMSD min | scRMSD median | pLDDT median | accepted |
|---|---|---|---|---|---|---|
| 25 | 120 | 37.5% | 8.77 | 17.1 | 42 | 0/48 |
| 60 | 225 | 20% | **2.28** | 14.5 | 47 | 0/48 |
| 85 | 300 | 15% | 2.80 | 11.6 | 42 | 0/48 |

Findings:
1. **Lowering the fixed fraction monotonically improves the median** (17.1 -> 14.5 ->
   11.6 A as fixed% 37.5 -> 20 -> 15), confirming fixed fraction is a real lever — but
   the effect is **gentle**, ~5.5 A across the whole range, not the steep drop the n=1
   point implied.
2. **The tail reaches the bar.** Best single designs: body 60 -> **2.28 A**, body 85 ->
   2.80 A. Real 3-epitope constructs now land within ~0.3-0.8 A of the 2.0 A threshold,
   versus a best of 8.77 A at body 25. So more linker brings the best designs close even
   though the median stays high.
3. **Correction to the first sweep's "length barely matters" reading.** At the SAME 15%
   fixed fraction, n=1 (length 100) had median 5.5 A but n=3/body-85 (length 300) has
   median 11.6 A — ~2x worse at the longer length. Length is NOT negligible; the first
   sweep only compared 120 vs 200 (a narrow range) and missed this. The honest model is
   that **both fixed fraction and length drive scRMSD**, and n=1's low median came from
   the combination of low fixed fraction AND short length.
4. **Still 0 accepted** (0/96 here; 0/192 across both sweeps).

Revised actionable read: the best regime is **low fixed fraction at short length** — i.e.
lower the fixed *count* (fewer epitopes per scaffold, or shorter flanks) rather than
padding with linker, since added linker lowers the fixed fraction but lengthens the chain
and partially offsets the gain. The single best design (2.28 A) came from moderate linker
(body 60), not maximal (body 85), consistent with this.

## What it does NOT establish

- **Nothing biological, and nothing accepted.** The epitopes are synthetic placeholders,
  not M2 output; 0 of 144 designs passed. "Near the threshold" is a structural
  self-consistency statement about CA refolding, not expression, presentation, or
  immunogenicity.
- **Indicative, not definitive.** 48 designs per new point, one run each, synthetic
  input. FrameDiff backbones are non-reproducible from the seed (see `../2026-11-21-a40`),
  so each point is one draw.
- The design PDBs are excluded (`excluded-pdb-sha256.txt` lists their digests); the run
  reports and `sweep.log` carry the numbers.
