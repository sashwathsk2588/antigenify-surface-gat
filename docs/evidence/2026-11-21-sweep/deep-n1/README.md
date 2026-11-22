# Evidence: 2026-11-22 M3a deep sample of the best regime — FIRST accepted design

Deep-sampled the best regime the two prior sweeps identified (n=1, length 100, 15% fixed
— the shortest, lowest-fixed-count config) with 20 backbones x 8 seqs = 160 designs, to
see whether M3a can produce an accepted design (scRMSD <= 2.0 A) given enough independent
tries. It can: **1 of 160 designs passed.** This is the first accepted M3a design in the
project.

All times UTC. Runpod A40 pod `1zazn9ztcqguud`, CA-MTL-1, `environment.yml` at commit
`0b84df6`. Input: the synthetic placeholder pool (`provenance.origin: synthetic`) — a
single-residue epitope, NOT M2 output, no patient meaning. `SWEEP_n1deep_RC=0 after 3412s`.

## Result

| metric | value |
|---|---|
| designs | 160 |
| **accepted (<= 2.0 A)** | **1** (rate 0.6%) |
| scRMSD min / p25 / median / p75 / max | 1.39 / 4.07 / 6.30 / 11.0 / 20.2 |
| pLDDT min / median / max | 35.7 / 51.1 / 76.6 |
| epitope-preservation failures | 0 |
| refold failures | 0 |

**The accepted design** (`out_n1deep/SYNTHETIC-SMOKE-01.designs.json`; structures in
`accepted-design/`):
- id `bb_len100_seed123_5` design_index 7
- **scRMSD 1.391 A** (well under the 2.0 A threshold)
- **pLDDT 72.1** (a confident ESMFold fold, not a borderline one)
- epitopes_preserved: True (the fixed cassette is verbatim at its position)
- `accepted-design/accepted_refold.pdb` is the ESMFold-refolded designed structure;
  `accepted-design/reference_backbone.pdb` is the FrameDiff backbone scRMSD was measured
  against. The 1.39 A is the aligned CA RMSD between them.

## What this establishes

- **M3a can produce an accepted design.** The question from the start of this
  investigation — is 0/240 a sampling/regime problem or a structural impossibility? — is
  answered: a sampling and regime problem. In the best regime, deep sampling (160 vs the
  sweeps' 48) reached far enough into the lower scRMSD tail to cross the bar, exactly
  where the curve pointed. An accepted design is a self-consistent scaffold carrying the
  epitope sequence: the fixed residue is present verbatim and ESMFold refolds the designed
  sequence onto its generating backbone within threshold.

## What this does NOT establish

- **One design, 0.6%, synthetic single epitope.** This proves the stack *can* yield an
  accepted design; it does not show M3a is productive for a real multi-epitope patient
  pool, nor at any useful rate. A 5-epitope real-M2 pool is a different, harder regime
  (see the sweep README: more epitopes -> higher fixed fraction and length -> worse
  scRMSD).
- **Nothing biological.** An accepted design means only the four measured things above —
  no expression, proteasomal cleavage, MHC presentation, or immunogenicity. The epitope
  is a synthetic placeholder, not a real neoantigen.
- **One run, one draw.** FrameDiff backbones are non-reproducible from the seed
  (`../../2026-11-21-a40`), so the specific accepted design is not regenerable; the claim
  is only that the regime yields accepted designs at ~this rate on ~this input.
- The full 160 design PDBs are not committed (digests in `all-pdb-sha256.txt`); only the
  single accepted design's refold and its reference backbone are kept, as the artifact of
  the result.
