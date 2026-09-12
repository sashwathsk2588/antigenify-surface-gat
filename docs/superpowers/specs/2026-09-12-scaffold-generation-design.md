# Antigenify-SE(3) M3a: Polyepitope scaffold generation

Date: 2026-09-12
Status: Proposed specification for user review. No implementation authorized by this document.
Project: /Users/sashwathselvakumar/Documents/Antigenify-SE(3)
Relationship: First half of milestone M3. Depends on M2 (per-patient epitope pools). Consumes,
but does not yet use, M1's surface fingerprint — surface-fingerprint conditioning is milestone M3b,
a separate specification.

## 1. Purpose and scope

For each patient, take their top-N M2-ranked neoantigen epitopes and generate structured protein
scaffolds that carry those epitopes as fixed sequences, then computationally validate that the
designed sequences fold self-consistently. The output is a set of designed polyepitope scaffolds
per patient, each a candidate mRNA-encodable single-chain protein.

M3 was split during brainstorming into:

- **M3a (this spec):** the epitope-scaffolding pipeline — layout, unconditional backbone generation,
  fixed-epitope sequence design, self-consistency evaluation. Mostly inference on vendored,
  MIT-licensed weights.
- **M3b (deferred):** the trainable surface-fingerprint conditioning adapter that lets M1's
  fingerprint steer generation. M1 section 8 explicitly deferred this as its own experiment.

## 2. Confirmed constraints

Carried from the programme and prior specs:

- **In-silico only.** No wet-lab work implied. Validation is computational.
- **Epitope sequences are immutable.** Every fixed epitope residue must appear verbatim at its
  assigned position in the designed sequence; this is a hard, non-negotiable acceptance check.
- **No overclaiming.** A self-consistent, designable scaffold is not evidence of expression, MHC
  presentation, or immunogenicity. Reporting says "designable scaffold carrying the epitope
  sequences", never "epitopes displayed" or "immunogenic".
- **Personalized.** Designs are per patient, consuming M2's per-patient epitope pools; the patient
  key is carried through to the export.

Compute: unit tests and pure logic run on the 8 GB Apple M2 laptop with no GPU and no heavy tools.
FrameDiff backbone generation, ProteinMPNN design, and ESMFold refolding are GPU work run on the
university HPC cluster, behind an integration gate (the pattern used for M1's providers and M2's
MHCflurry).

## 3. Confirmed design decisions

Selected during brainstorming; inputs to this spec, not open questions.

1. **Epitope paradigm:** sequence-fixed polyepitope in an *unconditional* scaffold. FrameDiff
   generates a backbone with no knowledge of the epitopes; epitopes enter only at the ProteinMPNN
   step as fixed sequence positions. No fixed 3D epitope geometry (motif-scaffolding was the
   deferred alternative). This suits MHC-I biology, where epitopes are liberated by the proteasome
   as linear peptides, so 3D display is not required for presentation.
2. **Tools, all vendored and MIT-licensed:** FrameDiff (`vendor/se3_diffusion`, weights
   `best_weights.pth` / `paper_weights.pth` present) for backbones; ProteinMPNN
   (`vendor/se3_diffusion/ProteinMPNN`) for sequence design; ESMFold for self-consistency refolding.
   No licensing blocker.
3. **Packing:** top-N epitopes from the patient's M2-ranked pool (N configurable), concatenated in
   rank order, evenly spaced along the scaffold.
4. **Linkers/flanks:** a short, fixed, cleavage-favorable flank (default `AAY`, configurable
   sequence and length) immediately on each side of every epitope; the rest of the scaffold body is
   ProteinMPNN-designed. Respects proteasomal liberation without predicting it.
5. **Refold/eval:** ESMFold self-consistency (scRMSD between the refolded designed sequence and the
   generated backbone). ColabFold remains available as a later, higher-fidelity confirmatory check,
   not the inner loop.
6. **Sampling:** multiple backbones per patient (`samples_per_length`) x multiple ProteinMPNN
   sequences per backbone (`seq_per_sample`), all refolded, filtered by an scRMSD threshold; the
   per-patient designable yield is reported, not a single fragile design.
7. **Length:** computed from the epitope payload (N epitopes + flanks + a configurable per-epitope
   scaffold-body budget), optionally swept a little, and clamped to FrameDiff's trained 100-500
   residue range so generations stay in-distribution for the vendored weights.

## 4. Pipeline architecture

Six focused units plus a wiring layer, in a new `src/antigenify_surface/scaffold/` subpackage. Pure
logic is separated from the three GPU tool adapters, which are injected as callables so unit tests
run without GPU or the vendored tools (mirrors M2's injected MHCflurry predictor).

### 4.1 layout (pure)

Input: a patient's M2 epitope-pool export and a config (N, flank sequence, per-epitope body budget,
length clamp). Selects the top-N epitopes by the M2 rank, and computes a residue layout: for each
epitope, its fixed segment wrapped by fixed flanks, evenly spaced, with designable scaffold body
between and around. Emits the total length L and a fixed-position map (which residue indices are
epitope, which are flank, which are designable) and the fixed sequence at those positions. Fails
explicitly if the payload cannot fit within the length clamp, rather than silently truncating an
epitope.

### 4.2 backbone (gated adapter)

Generate `samples_per_length` unconditional FrameDiff backbones of length L. The adapter wraps the
vendored inference path; it is injected, so tests use a fake returning synthetic backbones. Records
the FrameDiff weights file and its hash in provenance.

### 4.3 design (gated adapter)

For each backbone, run ProteinMPNN with the epitope and flank residues **fixed** to the layout's
sequence, producing `seq_per_sample` designed sequences per backbone. The adapter maps the layout's
fixed-position map to ProteinMPNN's fixed-positions interface. Injected for testing.

### 4.4 refold (gated adapter) + scRMSD (pure)

Refold each designed sequence with ESMFold and compute self-consistency scRMSD to the generating
backbone. The ESMFold call is a gated adapter; the RMSD computation (superposition + per-residue
distance) is pure and unit-tested against known coordinate pairs.

### 4.5 validate (pure)

Two checks per design: (a) **epitope preservation** — every fixed epitope residue is present
verbatim at its assigned position (hard failure otherwise); (b) **self-consistency** — scRMSD below
the configured threshold. Designs passing both are "accepted".

### 4.6 export (pure)

A versioned per-design record: designed sequence, backbone PDB reference, epitope positions and
sequences, flank sequence, scRMSD, epitope-preservation flag, acceptance flag, patient id, N, and a
provenance block (FrameDiff weights hash, ProteinMPNN version, ESMFold version, M2 pool version and
hash, full config, schema version). Per-patient records.

### 4.7 pipeline (wiring)

Chains layout -> backbone -> design -> refold -> validate -> export on already-loaded inputs and
injected adapters, returning per-patient accepted designs plus a counts ledger (backbones generated,
sequences designed, refolded, epitope-preservation failures, scRMSD passes, accepted). Downloads and
GPU calls happen only through the injected adapters.

## 5. The stated limitation

FrameDiff generates the backbone unconditionally; the epitopes are imposed only as fixed sequence
positions during design. Therefore M3a does not guarantee an epitope segment adopts any particular
structure. The scRMSD self-consistency measures only whether the whole designed sequence (carrying
the fixed epitope residues) refolds to its intended backbone. Results are reported as "self-
consistent, designable scaffolds carrying the epitope sequences" and nothing stronger. Fixed 3D
epitope geometry, and surface-property steering, are the deferred motif-scaffolding (considered and
declined for M3a) and M3b conditioning work respectively.

## 6. Reproducibility and data separation

Pin and hash every input before a run: the M2 pool export, the FrameDiff weights, the ProteinMPNN
model, the ESMFold model, and the config. A run is reproducible from the frozen references plus fixed
random seeds (FrameDiff and ProteinMPNN sampling seeds are recorded). The patient key is carried end
to end; designs are never pooled across patients.

## 7. Validation and acceptance

Software acceptance (unit-testable without GPU):

- Layout produces correct fixed-position maps, even spacing, correct total length, and fails
  explicitly when the payload exceeds the length clamp.
- The fixed-position map maps correctly onto the ProteinMPNN fixed-positions interface.
- Epitope-preservation check catches a single altered residue and passes a verbatim design.
- scRMSD is computed correctly against known coordinate pairs (including identical structures -> 0).
- The pipeline ledger counts each funnel stage correctly with injected fake adapters.

Integration acceptance (GPU, gated, on HPC):

- The gated test fails loudly when the vendored tools are requested but unavailable, never skips
  silently.
- A small real run produces at least some accepted designs for a sample patient, and every accepted
  design preserves its epitopes verbatim. The scientific yield (accepted fraction) is reported, not
  asserted at a fixed level.

Research reporting: per-patient designable yield, scRMSD distributions, epitope-preservation (must
be 100% among accepted), and design diversity. No claim of expression or immunogenicity.

## 8. Deliverables

The `scaffold` subpackage (layout, backbone adapter, design adapter, refold adapter + scRMSD,
validate, export, pipeline); unit tests for every pure unit and the wiring with fake adapters; a
gated integration test for the real FrameDiff/ProteinMPNN/ESMFold path; and the versioned per-design
export with provenance. The vendored SE(3)/ProteinMPNN snapshot is used as-is and unmodified.

## 9. Boundaries (out of scope)

- Surface-fingerprint conditioning (M3b).
- 3D motif-scaffolding / fixed epitope geometry (declined for M3a).
- Self-assembling nanoparticle assembly (M4).
- Proteasomal-cleavage prediction / NetChop-optimized linkers (deferred; fixed flanks only).
- mRNA codon/nucleotide optimization.
- Class II / CD4.

## 10. Review

Open items deliberately deferred: M3b surface conditioning; motif-scaffolding; nanoparticle
assembly; cleavage prediction; codon optimization.

Empirical questions this document does not pre-answer: the per-patient designable yield at the
chosen N and scRMSD threshold; whether forcing N fixed epitope segments into an unconditional
backbone materially lowers designability versus free design; and the real per-design GPU runtime.
These are outcomes of the work, reported honestly, not assumptions of it.

Self-review completed: M3 split so a buildable inference pipeline is not coupled to a training
experiment; every proposed decision labelled; the unconditional-backbone limitation stated plainly
rather than glossed; immutable-epitope and no-overclaiming constraints carried through; vendored
MIT tools chosen; heavy tools injected behind a gate so unit tests run GPU-free; patient-level
separation preserved; no claim of biological validation.
