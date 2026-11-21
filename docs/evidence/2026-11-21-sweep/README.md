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
