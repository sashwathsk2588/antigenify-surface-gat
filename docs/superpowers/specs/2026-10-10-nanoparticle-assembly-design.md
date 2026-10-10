# Antigenify-SE(3) M4: Self-assembling nanoparticle scaffolding

Milestone M4 of the five-milestone decomposition. Depends on M3 (M3a, built and merged
2026-10-01). Consumes M3a's `scaffold-v1` export and produces designed nanoparticle fusion
constructs with in-silico assembly quality control.

Research-only, in-silico-only. No wet-lab work is planned or implied.

## 1. Purpose and scope

For one patient, M4 takes the accepted polyepitope scaffold designs from M3a and produces fusion
constructs that present those scaffolds on the exterior of a self-assembling protein particle,
together with the structural quality control that says whether each construct is geometrically
and structurally plausible.

In scope: grafting a scaffold onto a characterized self-assembling subunit through a designed
linker; redesigning the construct sequence with both the epitope cassettes and the subunit's
assembly interface held fixed; refolding the monomer; four quality-control gates; symmetry
expansion and a geometric particle check; and a versioned per-construct export with provenance
chained back to the originating epitope pool.

Out of scope: see section 9.

## 2. Confirmed constraints

- **In-silico only.** No wet-lab validation is planned, and no claim depends on one.
- **Redistribution.** Code shipped with the paper must be redistributable. M4 follows the
  precedent M3a set for ESMFold: shipped source stays permissively licensed, while heavyweight
  external predictors may be operator-installed and *version-recorded in provenance* rather than
  vendored. The term that disqualified dMaSIF was NoDerivatives on shared adapted source, which
  this posture does not trigger.
- **Laptop-first development.** The package must import and its pure logic must test on a machine
  with no GPU, no `fair-esm`, and no network. Heavy tools are injected as callables whose
  builders import nothing at module load.
- **One patient per invocation.** No cohort or multi-patient scheduling, consistent with M2, M3a
  and the recorded deviation there.
- **Claim discipline.** No code, docstring, comment, test name or document sentence may claim
  expression, proteasomal cleavage, MHC presentation, or immunogenicity. See section 5.

## 3. Confirmed design decisions

1. **Graft-and-redesign, not motif-scaffolding.** The construct backbone is formed by
   concatenating M3a's existing scaffold backbone, a linker, and the subunit's experimental
   structure. No new diffusion is run. This deliberately avoids motif-scaffolding, which M3a
   considered and declined, and means FrameDiff is not used in M4 at all.
2. **The subunit is configured data, not hardcoded.** A subunit definition supplies its structure
   file, the residue indices forming the assembly interface, its symmetry operators, and the
   fusion terminus. The first instance is a 24-mer ferritin with the scaffold fused N-terminally
   so it projects outward: single-component, small subunit, and the strongest literature
   precedent for genetic-fusion display. Other subunits are configuration, not code.
3. **Quality control is differential against a known reference.** Because the subunit's assembly
   is already experimentally characterized, M4 asks "did the fusion disturb it?" rather than
   "does this novel assembly form?". This is what makes the gate outcomes defensible and is the
   reason this approach was chosen over de novo assembly design.
4. **Input is M3a's artifact.** M4 reads a `scaffold-v1` export and filters to accepted designs
   only. It does not re-enter M3a's pipeline. The milestone boundary is a file.
5. **Offsets are derived, never assumed.** Position offsets for the epitope and interface fixed
   sets are computed from the configured fusion terminus. Hardcoding either direction would
   silently mis-map fixed positions.
6. **No two-step process split.** M3a's `step="backbones"`/`step="designs"` split exists to stop
   FrameDiff's `Sampler` — which unconditionally loads a dead ESMFold model — from coexisting
   with the real ESMFold. M4 runs no diffusion, so no `Sampler` is constructed and the problem
   does not arise. A single-process path is correct here.

## 4. Pipeline architecture

New subpackage `src/antigenify_surface/nanoparticle/`, mirroring `scaffold/`: pure logic
unit-tested GPU-free, heavy tools injected behind a loud gate, versioned export with provenance.

### 4.1 config (pure)

`NanoparticleConfig`, frozen so it can be hashed into provenance: linker **length** (its sequence
is not configured — see below), the two independent scRMSD thresholds (section 4.6), the clash
distance cutoff, sequences per graft, and `max_designs`. `SubunitSpec` carries the structure path,
interface residue indices,
symmetry operators, fusion terminus, and chain identifier. `load_config` reads defaults from
`configs/nanoparticle.json`.

### 4.2 subunit (pure)

Load and validate a subunit definition: the structure is readable, every interface residue index
exists in it, and the symmetry operators are well-formed. Validation happens at load, before any
expensive work.

### 4.3 graft (pure)

Build the fused construct: its sequence, its concatenated backbone, and the offset-shifted
fixed-position map covering both the epitope cassettes and the interface residues. Offsets derive
from the fusion terminus.

### 4.4 redesign (gated adapter)

A thin adapter over ProteinMPNN that applies both fixed sets. Reuses `scaffold.design`'s
`fixed_positions` and `stamp_fixed_sequence`, which exist precisely to hold sequence positions
immutable while the rest is designed. M4 is the same mechanism with more fixed positions.

**The linker sequence is designed, not configured.** Only its length is a configuration value;
its residues belong to no fixed set, so ProteinMPNN designs them along with the scaffold body.
The epitope cassettes and the interface residues are the only immutable positions.

### 4.5 assembly (pure)

Symmetry-expand a monomer into particle coordinates by applying the configured operators. This is
deterministic geometry.

### 4.6 validate (pure) — the four gates

1. **Epitope immutability.** Every epitope residue present verbatim at its offset-shifted
   position. Reuses `scaffold.validate.epitope_preservation`.
2. **Interface sequence preservation.** Every configured interface residue identical to the
   reference subunit.
3. **Monomer fold.** The refolded construct is measured as **two separate scRMSD values** — the
   scaffold region against its pre-fusion backbone (taken from the `backbone_pdb` field of the
   originating M3a design record), and the subunit region against the `SubunitSpec` reference
   structure — with independent thresholds, the subunit's being tighter because it is a known
   structure. A single whole-construct measurement is explicitly rejected: it would conflate
   scaffold flexibility with interface distortion, letting a floppy scaffold mask a disturbed
   interface. The split is what makes decision 3 work.
4. **Particle geometry.** On the symmetry-expanded particle, fail on inter-subunit backbone clash
   below the configured cutoff; **report** epitope solvent accessibility without gating on it,
   because accessibility is a continuous quantity with no principled threshold and inventing a
   cutoff would manufacture a result.

Gates 1 and 2 failing indicates the machinery is wrong — fixed positions not honoured, or offsets
mis-mapped — and is a hard failure counted separately in the ledger. Gates 3 and 4 failing is an
ordinary design outcome: recorded, not accepted, batch continues. This mirrors how M3a counts
`epitope_preservation_failures` apart from scRMSD outcomes.

### 4.7 provenance (pure)

M4's frozen-input record extends M3a's with the subunit structure hash, and carries both the
`scaffold-v1` export sha and the epitope pool sha it derived from, so the chain patient → pool →
scaffold design → particle construct is auditable from a single record.

### 4.8 pipeline (wiring)

Compose the funnel, keep a ledger counting each stage, and apply the selection policy: accepted
M3a designs ordered by scRMSD ascending, capped at `max_designs`.

### 4.9 driver (wiring)

Per-patient entrypoint reading a `scaffold-v1` file. Adapters are built in their own step before
any per-construct work, so a missing or unloadable tool raises immediately rather than surfacing
as a design outcome.

## 5. The stated limitation

The symmetry-expanded check is **geometric**. It tests clash and accessibility. It does not model
assembly thermodynamics, binding energy, or kinetics, and therefore **cannot show that a
construct self-assembles**. It can show only that a construct is not geometrically excluded, and
that the fusion leaves the subunit's assembly interface sequence-identical and structurally close
to a particle whose assembly is independently characterized.

Nothing M4 produces is evidence of expression, proteasomal cleavage, MHC presentation, or
immunogenicity. As in M3a, the backbone carries no epitope-structure claim: scRMSD measures
refolding agreement against a reference, nothing more. Reporting language is "constructs whose
monomer refolds and whose assembly interface is preserved relative to a characterized particle",
never "assembles" or "immunogenic".

On the word "display": M3a's rule forbids reporting that an epitope is "displayed", because there
it would assert presentation. That prohibition stands for any statement about an epitope being
displayed, presented, or shown to anything. It does **not** extend to "nanoparticle display" or
"genetic-fusion display" used as the conventional name of the construction technique, as in
section 3.2 — that names a method, not an outcome. Where there is doubt, describe the topology
instead: the scaffold is fused at the subunit's N-terminus and lies on the particle exterior.

## 6. Reproducibility and data separation

Every run freezes its inputs by hash: the M3a export, the subunit structure, the configuration,
and the recorded versions of the external predictors. The ledger reconciles each funnel stage so
counts always add up. Patient-derived data stays per patient; nothing is pooled across patients.
The real path is gated by `RUN_NANOPARTICLE=1`, separate from `RUN_SCAFFOLD` so the two can be
armed independently, and fails loudly rather than skipping when the tools are requested but
absent.

## 7. Validation and acceptance

Pure units tested GPU-free: graft offsets under both fusion termini; the fixed-position mapping;
symmetry expansion against analytically known results (a C3 operator on a known point has an
exact answer, so this is tested exactly rather than approximately); clash detection on
deliberately clashing and deliberately clean constructed pairs; each gate's logic; the selection
policy; provenance; and the export schema.

Required negative tests: mutating an interface residue fails gate 2; shifting the offset fails
gate 1; an all-refolds-failed run raises rather than reporting a zero-yield result.

`nanoparticle/fakes.py` mirrors `scaffold/fakes.py`: a small synthetic subunit with simple
symmetry operators, plus fake designer and folder.

**Mutation-check expectation.** For each gate and each refusal, the implementation must be
deliberately broken once and a *named* test confirmed to go red. This discipline found several
real defects during M3a, including a test that looked correct but could not fail.

Empirical questions this document does not pre-answer: the fraction of M3a-accepted designs that
survive all four gates; whether fusion measurably degrades scaffold fold relative to M3a alone;
the real per-construct GPU cost now that the refold input is scaffold + linker + subunit rather
than scaffold alone; and which linker lengths are tolerable. These are outcomes, reported
honestly, not assumptions.

## 8. Deliverables

The `nanoparticle/` subpackage (config, subunit, graft, redesign, assembly, validate, provenance,
pipeline, driver); `configs/nanoparticle.json`; the first `SubunitSpec` instance; GPU-free unit
tests and a gated integration test for the real ProteinMPNN/ESMFold path; the versioned
`nanoparticle-v1` export; an extension of `scaffold/preflight.py` covering M4's additional needs;
and operator documentation.

## 9. Boundaries (out of scope)

- Motif-scaffolded fusion, i.e. generating a backbone around both the cassettes and the subunit
  interface (considered; deferred — it reverses M3a's motif-scaffolding decision and needs new
  tooling and its own licensing review).
- De novo assembly design where the polyepitope scaffold is itself the oligomerizing subunit
  (considered; declined — there is no characterized reference to make the quality control
  differential).
- Assembly thermodynamics, energetics or kinetics of any kind.
- Proteasomal-cleavage prediction and NetChop-optimized linkers. M4's linker is structural,
  serving fold and geometry; the cleavage work stays deferred.
- M3b surface-fingerprint conditioning; mRNA codon optimization; class II / CD4; M5 TCR-mimetic
  binders.
- Cohort or multi-patient scheduling.

## 10. Review

Open items deliberately deferred: motif-scaffolded fusion; de novo assembly; cleavage-optimized
linkers.

Known sequencing risk: at the time of writing, M3a has been built and merged but has never
produced a real design — no epitope pool has been staged and nothing has run on a GPU.
Implementation of M4 should not begin until at least one real M3a run exists, because the graft
geometry depends on properties of real scaffold output (length distribution, cassette placement,
terminal structure) that can currently only be guessed at. Writing this specification now is
deliberate and cheap; building against an unexercised M3 is not.

Self-review completed: the deliverable was chosen before the architecture, so the quality-control
design is driven by what can honestly be claimed rather than by what the tools happen to produce;
the gate 3 split and the gate 1-2 versus 3-4 distinction both exist to keep a tool or wiring
failure from being reported as a scientific outcome, which is the specific failure mode M3a's
review loop caught twice.
