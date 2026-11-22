# Antigenify-SE(3) M3b: surface-fingerprint conditioning of scaffold designs

## 1. Relationship to prior specifications

M3b extends M3a (`docs/scaffold.md`, `docs/superpowers/plans/2026-09-12-scaffold-generation-plan.md`)
by ranking M3a's accepted designs against a target surface fingerprint produced by M1
(`docs/superpowers/specs/2026-09-10-fused-masif-grasp-fingerprint-design.md`). It consumes
the M1 conditioning-token export already implemented in `src/antigenify_surface/export.py`
(`global_fingerprint`, `atom_embeddings`, `residue_embeddings`, with schema version, feature
configuration hash, checkpoint identifier, structure identifier). It specifies M3b only; it
does not modify M1, M3a, or M4.

## 2. The architectural constraint from M1 section 8 (binding)

M1 §8 states, verbatim: *"M3 must therefore condition on a fingerprint computed from a
reference structure, not recompute the surface branch from noisy frames… This milestone
does not steer a running diffusion model."* The reason is concrete: the MaSIF branch
requires MSMS meshes and APBS potentials, which require complete side-chain chemistry,
which does not exist at the intermediate denoising steps of FrameDiff.

Therefore M3b is **not** diffusion steering and **not** motif-scaffolding (fixed 3D epitope
geometry — a distinct idea, declined for M3a, requiring a conditional generator; explicitly
out of scope here). M3b operates on **finished** designs: it scores the surface of each
self-consistent M3a design against a target and ranks on that score.

## 3. Operational definition

Decision (M3b is a mechanism, not a scientific claim): **the target fingerprint is an
explicit input** — the M1 fingerprint of a caller-supplied reference structure — not a
value baked into M3b. Rationale: §8's language is "a reference structure"; which reference
is a scientific choice (e.g. an epitope's native source-protein surface) that belongs to
the caller and the eventual paper, not to this mechanism. Baking in a target would smuggle
an unvalidated scientific assumption into code. Cost if wrong: callers must supply a
reference; a future default can be added without changing the interface.

Flow, per patient:
1. Run M3a to produce accepted designs (self-consistent scaffolds carrying the epitopes).
   Reused unchanged.
2. For each accepted design, compute its surface fingerprint by running the M1 preparation
   + encoder on the design's **refolded (ESMFold) all-atom structure** — the "reference
   structure" of §8 is here the finished design itself. This is injected as a callable
   (see §5), exactly as M3a injects ProteinMPNN/ESMFold.
3. Score the design fingerprint against the target fingerprint (§4).
4. Rank accepted designs by surface score. The surface score is a **ranking signal, not a
   hard gate by default**: a self-consistent design that cannot be fingerprinted (e.g. M1's
   strict chemistry rejects the structure) is reported with a null surface score and kept
   in the M3a-accepted set, never silently dropped. An optional configurable threshold may
   additionally gate, off by default.

## 4. Scoring

Default: cosine similarity between the design's `global_fingerprint` and the target's
`global_fingerprint` (both unit-normalised; higher = closer). An optional per-residue
component may score `residue_embeddings` at the epitope cassette positions against the
target's corresponding positions, for callers who supply a positionally-aligned reference;
off by default because alignment is caller-specific. Fingerprints must share schema version,
feature configuration hash, and checkpoint identifier, or scoring refuses loudly — comparing
embeddings from different encoders or feature sets is meaningless.

## 5. Interface (for Phase 2 implementation)

- `score_surface(design_fingerprint, target_fingerprint, config) -> dict` returning
  `{"cosine": float, "compatible": bool, ...}`; refuses on schema/hash/checkpoint mismatch.
- `rank_designs(accepted_designs, target_fingerprint, fingerprinter, config) -> list[dict]`
  where `fingerprinter` is an injected callable `design -> fingerprint | None` (None when a
  design cannot be fingerprinted). Returns designs annotated with `surface_score` and a
  stable rank, self-consistent designs with null scores sorted last but retained.
- An export extension (`surface-ranked-v1`) and a provenance record naming the M1 checkpoint
  identifier, feature configuration hash, and target structure identifier — mirroring
  `scaffold/provenance.py` / `scaffold/export.py`.
- GPU-free unit tests with a fake fingerprinter and synthetic fingerprints, mirroring
  M3a/M4. The real M1-encoder fingerprinter is gated and fails loud when absent.

## 6. Claim discipline (the cardinal rule)

From M1 §8, retained verbatim: *"No claim that surface similarity alone optimizes processing
or MHC presentation is permitted."* An M3b surface score is only a similarity in the M1
encoder's embedding space between two computed fingerprints. No code, docstring, comment,
test name, variable, log line, or output string may describe it as, or imply, expression,
proteasomal cleavage, MHC presentation, immunogenicity, efficacy, or that a higher-ranked
design is "better" in any biological sense. It is a geometric/embedding similarity and
nothing more.

## 7. Dependencies and what blocks validation

- **M1 trained encoder (hard blocker for validation).** The fingerprint export exists in
  code, but the encoder has no training loop and the corpus is blocked at 2 of 10 required
  eligible groups (`reports/corpus-pilot/release.json`). An untrained encoder emits
  structurally valid, scientifically meaningless fingerprints. **M3b cannot be validated
  end to end until M1 is trained.** The Phase 2 scaffolding is built and unit-tested
  GPU-free with an injected/fake fingerprinter so it is correct and reviewable without a
  trained M1; real scores wait on M1.
- **M1 preparation on designed structures is unproven.** M1's strict chemistry/MSMS/APBS
  pipeline was built for deposited PDBs and excluded 16 of 18 pilot structures. Running it
  on ESMFold refolds is new; §3's null-score-not-drop policy is the containment.
- M3a accepted designs as input: exist (`docs/evidence/2026-11-21-sweep/deep-n1/`), at low
  rate on synthetic pools.

## 8. Scope exclusions

No diffusion steering; no closed-loop surface optimisation of a running generator; no
motif-scaffolding / fixed 3D epitope geometry; no side-chain reconstruction of noisy frames
(M1 §8 defers all of these to separate, individually-specified milestones).

## 9. Licensing

MaSIF (Apache-2.0) is the permitted basis; GrASP is MIT; `trimesh` MIT. dMaSIF is CC
BY-NC-ND 4.0 and must not be copied or adapted into this repository (M1 §9). M3b adds no new
third-party surface code; it reuses M1's encoder and preparation.

## 10. Acceptance criteria (for the eventual implementation)

- The package imports and all pure logic tests with no GPU, no fair-esm, no M1 checkpoint,
  no network.
- `score_surface` refuses mismatched schema/hash/checkpoint fingerprints loudly.
- `rank_designs` retains null-score designs rather than dropping them, and is stable.
- No claim-discipline violation survives review (§6).
- The real M1-encoder path is gated and fails loud when the encoder/tools are absent.
- End-to-end surface-score correctness is explicitly **out of acceptance** until M1 is
  trained; it is recorded as blocked, not quietly skipped.

## 11. Deliverables

A `surface_select` module (scoring, ranking, provenance, export, injected fingerprinter,
fakes), GPU-free tests, a gated real-path test, and `docs/m3b.md`. Phase 2 of the plan
builds the GPU-free scaffolding; the real fingerprinter and validation are later phases
gated on M1.
