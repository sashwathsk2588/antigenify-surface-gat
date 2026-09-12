# Antigenify-SE(3) M2: Neoantigen selection pipeline

Date: 2026-09-12
Status: Proposed specification for user review. No implementation authorized by this document.
Project: /Users/sashwathselvakumar/Documents/Antigenify-SE(3)
Relationship: Milestone M2 of the five-milestone programme. Independent of M1. Feeds fixed epitope
sequences to M3 (scaffold generation) and M5 (TCR-mimetic pre-screening).

## 1. Purpose and confirmed constraints

Produce, from open public glioblastoma data, per-patient ranked pools of selected MHC class-I
neoepitopes with complete provenance. These fixed epitope sequences are consumed downstream by M3
and M5; M2 itself designs nothing and packs nothing onto a scaffold.

Constraints carried from the programme and prior specs, unchanged:

- **In-silico only.** No wet-lab work is implied. Validation is computational.
- **Selected epitope sequences are immutable.** Downstream design may not alter a selected peptide's
  residues; only scaffold and linker sequences are designable (M3's concern).
- **Target is MHC class I presentation to CD8 T cells.**
- **No overclaiming.** A MHCflurry presentation score is a *prediction of presentation likelihood*,
  never evidence of demonstrated expression, MHC presentation, or T-cell immunogenicity. Every
  report and the paper must preserve this distinction.
- **ColabFold is reserved** for structural prediction/evaluation elsewhere; it plays no part in
  mutation annotation or neoantigen selection.
- **Patient-level separation** is a first-class requirement: every record carries its patient of
  origin so M3's train/test splits never mix a patient across folds.

Compute: runs on the 8 GB Apple M2 development laptop. MHCflurry inference is CPU-only, and
TCGA-GBM is on the order of a few hundred patients with tens of missense variants each, so the whole
pipeline is laptop-tractable; no GPU or cluster is required for M2.

## 2. Confirmed design decisions

Selected during brainstorming; these are inputs to the spec, not open questions.

1. **Data source:** TCGA-GBM open somatic mutations (the MC3 public MAF), paired with per-sample
   HLA class-I types from an open published table (e.g. the TCGA immune-landscape supplement,
   Thorsson et al. 2018). Both are openly downloadable without dbGaP controlled access. HLA calls are
   used as published; M2 does not re-infer HLA.
2. **Predictor:** MHCflurry 2.0 (permissive license, pip-installable, redistributable), using its
   presentation predictor (antigen-processing + affinity). Chosen over netMHCpan for the same
   reason MaSIF was chosen over dMaSIF in M1: the code can ship with the paper. See
   [[antigenify-licensing]].
3. **Mutation scope:** missense single-nucleotide variants only. Indels, frameshifts, and gene
   fusions (including EGFRvIII) are a deliberate later extension, not this milestone.
4. **Selection criteria:** presentation %rank <= 2, AND agretopicity (mutant presentation rank <
   its wild-type counterpart's rank), AND absence from the normal human proteome (exact self-filter).
5. **Output:** per-patient ranked epitope pool with full provenance. M2 does not choose the
   per-scaffold epitope combination (M3's packing job).
6. **Rank threshold:** presentation %rank <= 2 (inclusive pool); the exact rank is recorded per
   peptide so downstream steps can threshold tighter without re-running.
7. **Reference:** the pinned Ensembl/GENCODE release matching the MC3 MAF's VEP annotation, so
   transcript IDs and protein positions align directly.

## 3. Pipeline architecture

Six focused stages, each an independently testable unit with a well-defined interface. Data flows
one direction; each stage consumes the prior stage's validated output.

### 3.1 Acquire and freeze

Download the pinned MC3 somatic MAF and the published HLA table. Record for each: source URL,
SHA-256, release identifier/version, and access date, into a frozen acquisition manifest (the same
discipline as M1's corpus manifest). Filter the MAF to missense SNVs, recording the pre/post counts
and the exact filter predicate. Nothing downstream re-downloads; everything keys off the frozen
files by hash.

### 3.2 Mutant peptide construction

For each missense variant, read its VEP-annotated transcript and protein change (HGVSp) from the
MAF, fetch the matching reference protein from the pinned Ensembl release, and:

- Verify the reference residue at the annotated position equals the MAF's reference amino acid. On
  mismatch, reject the variant with a recorded reason (annotation/reference desync) rather than
  silently substituting. This is the M2 analogue of M1's "do not silently invent chemistry".
- Substitute the single mutant residue.
- Emit every 8-, 9-, 10-, and 11-mer window that spans the mutated position (the standard MHC-I
  length range). Windows are clipped at protein termini.
- Emit the paired wild-type window set from the unmutated reference (same positions), for
  agretopicity.

Missense-only means no reading-frame reconstruction is needed: a single-residue substitution in a
known reference protein plus windowing is exact and dependency-light. Record, per emitted peptide,
its source variant, transcript, protein position, and the window offset.

### 3.3 HLA join

Map each patient's variants to that patient's HLA-A/B/C alleles by TCGA barcode. Normalize alleles
to the MHCflurry-accepted nomenclature (e.g. `HLA-A*02:01`). A patient with no usable HLA call, or
alleles MHCflurry cannot score, is recorded as excluded with the reason; their variants do not
silently fall through unscored. Grouping is by patient throughout, so the patient key is never lost.

### 3.4 Presentation prediction

Run the MHCflurry 2.0 presentation predictor on the mutant and wild-type peptides against each
patient's alleles. Pin the MHCflurry package and model-weights version in provenance. For each
(peptide, allele) record the presentation score and %rank. A peptide's binding to a patient is
summarized by its best-presenting allele (lowest %rank), with that allele recorded.

### 3.5 Selection filters

Apply, per patient:

1. **Presentation:** best-allele %rank <= 2.
2. **Agretopicity:** the mutant peptide's best %rank is lower (better) than the wild-type
   counterpart's best %rank against the same patient's alleles. A mutant with no WT counterpart
   (e.g. window fully novel — not expected for missense but handled) is recorded distinctly.
3. **Self-filter:** the mutant peptide sequence does not appear anywhere in the pinned normal human
   reference proteome (exact match). Removes peptides that are, despite the mutation, identical to
   some self sequence elsewhere.

Rank surviving peptides by presentation score (best allele). Record, for every candidate, which
filters it passed or failed, so the funnel is auditable rather than a black box.

### 3.6 Export

A versioned per-patient epitope manifest. Per selected peptide:

- peptide sequence; peptide length; window offset relative to the mutation
- gene symbol; Ensembl transcript; protein change (HGVSp); protein position
- variant allele fraction (VAF) from the MAF
- best-presenting HLA allele and its presentation score and %rank; the full per-allele scores
- wild-type counterpart sequence and its best %rank; agretopicity value
- filter-pass record
- provenance block: MC3 MAF version+hash, HLA table version+hash, MHCflurry package+model version,
  Ensembl proteome release+hash, self-filter proteome version, schema version, and patient id

Schema-versioned with a provenance block, mirroring M1's export contract. Patient pools are separate
records keyed by patient id.

## 4. Boundaries (explicitly out of scope)

- **Scaffold packing** — which/how many epitopes go on one scaffold, HLA-diversity balancing, linker
  budget. That is M3, and depends on scaffold capacity not yet known.
- **RNA-seq expression filtering** — deferred; keeps M2 to MAF + HLA + MHCflurry + reference
  proteome. A later extension can add a per-sample expression gate.
- **Indels, frameshifts, fusions** — deferred; missense-only here.
- **HLA inference** — published calls are used as-is; no BAM-based typing.
- **Class II / CD4** — out of scope; class I / CD8 only.

## 5. Reproducibility and data separation

Freeze every input by version and hash before any selection run: MC3 MAF, HLA table, MHCflurry
model, Ensembl proteome, self-filter proteome. Publish the acquisition manifest, the per-stage
counts (variants in, peptides constructed, peptides scored, peptides selected), and the exclusion
ledger (patients/variants dropped and why). A selection run is reproducible from the frozen manifest
alone.

Patient-level separation is enforced by construction: the patient key is carried through every stage
and is part of the export. M3 must split on this key. No cohort-wide pooling of epitopes.

## 6. Validation and acceptance

Distinguish software success from scientific success, as M1 does.

Implementation acceptance:

- Peptide windowing produces exactly the spanning 8-11mers at protein interior and is correctly
  clipped at termini, verified on a tiny synthetic reference protein.
- Reference-residue mismatch is rejected with a recorded reason, not silently substituted.
- Agretopicity compares mutant vs the correct WT window; the logic is verified on synthetic pairs
  where the answer is known.
- Self-filter removes a peptide present elsewhere in the reference proteome and keeps a genuinely
  novel one.
- HLA barcode join maps variants to the right patient's alleles; a patient with no usable HLA is
  excluded with a reason.
- Provenance round-trips: an exported manifest names the exact MAF/HLA/MHCflurry/proteome versions
  and hashes, and a re-run from the frozen manifest reproduces the selected set.
- Unit tests run without MHCflurry present; a real MHCflurry slice is an integration gate behind an
  explicit flag (mirrors M1's provider gate), and that gate fails loudly when MHCflurry is requested
  but unavailable rather than skipping silently.

Research reporting: the selection funnel counts, per-patient pool sizes, allele coverage, and score
distributions. No claim of demonstrated immunogenicity or expression; presentation scores are
labelled as predictions throughout.

## 7. Deliverables

Acquisition + freeze module and its manifest; missense-SNV filter; mutant/WT peptide constructor;
HLA-join module; MHCflurry presentation adapter (pinned) with the integration gate; selection-filter
module; versioned per-patient export; per-stage counts and exclusion ledger; unit tests plus the
gated real-slice integration test.

## 8. Review

Open items deliberately deferred: expression filtering, indel/frameshift/fusion neoepitopes, HLA
inference, class II, and the M3 scaffold-packing interface (M2 emits a pool; M3 consumes it).

Empirical questions this document does not pre-answer: how many patients survive the HLA join, the
per-patient pool sizes at %rank <= 2, and how many reference-residue mismatches the MC3/Ensembl
pairing produces. These are outcomes of the work, reported honestly, not assumptions of it.

Self-review completed: research scope separated from implementation scope; every proposed decision
labelled; the immutable-epitope and no-overclaiming constraints carried from the programme; data
frozen by hash for reproducibility; patient-level separation enforced by construction; MHCflurry
chosen for a releasable, reproducible pipeline; no claim of biological validation.
