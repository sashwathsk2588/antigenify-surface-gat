> SUPERSEDED (2026-11-23): mesh repair / regularization is forbidden on the strict path per the cardinal rule; see docs/superpowers/plans/2026-11-23-mesh-regularization-cardinal-rule-reconciliation.md and reports/corpus-rerun/RETRACTED.md.

# Antigenify-SE(3) M1: Fused GrASP + MaSIF surface fingerprint

Date: 2026-09-10
Status: Proposed specification for user review. No implementation authorized by this document.
Project: /Users/sashwathselvakumar/Documents/Antigenify-SE(3)
Amends: docs/superpowers/specs/2026-09-05-grasp-surface-gat-design.md

## 1. Relationship to the prior specification

The 2026-09-05 specification remains in force. This document amends it in four places: it adds a
MaSIF-derived geodesic surface branch and a fused fingerprint (§5, §6); it revises the masking
objective of §7 because fusion introduces target leakage; it replaces two preparation rejection
policies that currently block the corpus (§4); and it records the licensing basis for the added
source (§9). Every other constraint of the prior specification, including the GrASP source-retention
audit and the prohibition on reporting predicted structure as demonstrated immunogenicity, is
unchanged.

Work already committed on branch `feat/grasp-surface-gat` (Tasks 1-9 of the 2026-09-05 plan) is
preserved. Task 10 is currently blocked and is unblocked by §4 of this document.

## 2. Confirmed project context

The research programme decomposes into five milestones with these dependencies:

| ID | Subsystem | Depends on |
|---|---|---|
| M1 | Fused surface fingerprinting (this document) | none |
| M2 | Neoantigen selection from GBM mutation data | none |
| M3 | SE(3) scaffold generation with fixed epitope sequences | M1, M2 |
| M4 | Self-assembling nanoparticle scaffolding | M3 |
| M5 | TCR-mimetic binder generation for immunogenicity pre-screening | M2 |

M1 and M2 are independent and may proceed in parallel. The intended paper claim is the end-to-end
M1-M4 pipeline; this document specifies M1 only, and constrains M1 so that the M3 conditioning
interface stays open (§8). Each remaining milestone requires its own specification.

Execution target is a university HPC cluster with NVIDIA GPUs. The development laptop is an Apple M2
with 8 GB unified memory and no CUDA. All code must run on CPU for unit tests and on CUDA for
training; MPS is not a required backend. Provider binaries and any JIT-compiled extension must be
pinned and reproducible on both platforms, and the platform used for every recorded run must be
stored with its results.

## 3. Confirmed design decisions

These were selected during brainstorming and are inputs to this specification, not open questions.

1. Surface fingerprinting uses the original MaSIF method (Gainza et al. 2020), reimplemented in
   PyTorch/torch_geometric. dMaSIF was evaluated and rejected on licensing grounds (§9).
2. The GrASP atom-graph GAT is retained as the atom-level encoder. It is not replaced.
3. Fusion is late: the two branches are pooled independently and concatenated.
4. Mesh regularization uses `trimesh`.
5. Provider-reconstructed heavy atoms are accepted into the graph but their descriptor targets are
   masked invalid.
6. The self-supervised objective uses spatially contiguous patch masking, replacing random
   atom-level masking.

## 4. Preparation policy corrections

The corpus pilot currently yields 2 eligible chains from 18 attempted, against a benchmark gate of
at least 10 connected groups. Both dominant failure classes are policy defects rather than data
defects.

### 4.1 Chemistry reconciliation

`preparation/chemistry.py` rejects any provider heavy atom that does not exact-coordinate-match a
source atom within 1e-3 Angstrom. Observed rejections are all legitimate PDB2PQR behaviour: rebuilt
missing side-chain atoms (`GLU CG`, `GLU CD`, `LYS CD`), terminal-atom naming (`TER OT2`, `TER N`),
and replacement of source hydrogens during re-protonation (111 and 95 atoms in NMR entries).

Replace the single rejection with three explicitly classified outcomes. Each must be recorded per
atom in the preparation record:

| Case | Detection | Outcome |
|---|---|---|
| Rebuilt heavy atom | provider heavy atom with no source match by identity or coordinate | accept; set `reconstructed = True` |
| Source hydrogen replaced | dropped atom is a hydrogen and protonation was requested | accept; record count |
| Heavy atom lost or altered | any other dropped or unmatched heavy atom | reject the structure |

Ambiguity, meaning more than one candidate match, remains a rejection; the existing prohibition on
resolving matches by array order is unchanged.

**Revised 2026-09-10 after the Task 1 diagnostic.** An earlier draft of this section specified a
fourth outcome, a terminal-atom name-alias table, and suspected the `TER` residue label of being a
fixed-width parsing bug. Both were wrong, and the evidence is recorded in
`reports/reconciliation-diagnosis.md`:

- `TER` genuinely occupies the residue-name column of PDB2PQR `ATOM` records. It is the CHARMM
  terminal-patch label, emitted at both chain ends. The parser is correct.
- Zero terminal-alias cases occur. The `OT2` rejections are rebuilt atoms, not renames: the
  deposited C-terminal residues carry no `OXT`, so PDB2PQR adds the second carboxylate oxygen.
- The one real rename present in the data, `OT1` to source `O`, is already resolved by the existing
  exact-coordinate fallback and never reaches a rejection.

A name-alias table would therefore be unreachable code. Do not add one. If a future corpus produces
a genuine alias case, add the table then, driven by the same kind of evidence.

Reconstructed atoms carry provider-invented coordinates. They participate in graph construction and
message passing, but every descriptor target at a reconstructed atom is emitted with validity
`False`. The model therefore never regresses against fabricated geometry. This preserves the
"do not silently invent missing chemistry" requirement of the prior specification while allowing the
structure to be used. Report the count and fraction of reconstructed atoms per structure, and report
corpus-level totals in the evaluation report.

### 4.2 Mesh regularization

`descriptors/mesh.py` raises on any degenerate triangle. MSMS routinely emits degenerate and
duplicated triangles, and rejection is the wrong response; six pilot structures fail this way.

Introduce a regularization stage that runs after MSMS and before curvature computation, using
`trimesh` for duplicate-vertex merging, degenerate-face removal, and repair, with an
edge-length remeshing loop implemented locally. The stage must produce a manifold, closed,
consistently outward-oriented surface with positive triangle areas, which are already the
preconditions asserted by the curvature code.

This stage is a prerequisite for the MaSIF branch independently of the blocker: geodesic polar
coordinates require a near-uniformly sampled mesh to be well behaved. Target edge length is a
recorded configuration value, not a hardcoded constant.

Regularization changes geometry, so it must be shown not to distort it. The existing refined-sphere
convergence tests (mean curvature approaching 1/R, Gaussian curvature approaching 1/R-squared, total
Gaussian curvature approaching 4*pi, checked across two resolutions) become the acceptance test for
the regularized mesh, not only the raw mesh. Record vertex and face counts before and after, the
maximum vertex displacement, and the change in total surface area for every structure.

A structure whose mesh cannot be regularized to a valid manifold is still rejected, with the
specific failing precondition named.

### 4.3 Corpus gate

These corrections are expected to admit most of the currently failing structures, but the eligible
count after correction is an empirical result, not a prediction. If the corrected pipeline still
fails to reach 10 connected groups at the 30% identity threshold, expand the candidate accession
list before weakening any remaining validity check. Reaching the gate by relaxing correctness rules
is not permitted.

## 5. MaSIF geodesic branch

Reimplemented from the pinned MaSIF source (§9) into PyTorch/torch_geometric. Operates per mesh
vertex; the GrASP branch operates per atom. The vertex-to-atom assignment already produced by
Task 7, via MSMS owner indices mapped through the input-sphere and heavy-atom identity table, is the
correspondence between them and is reused rather than recomputed.

### 5.1 Input features

Five channels in the fixed upstream order below, all derived from descriptor families the existing
pipeline already computes. No new provider dependency is introduced.

| # | Channel | Scope | Derivation | Source |
|---|---|---|---|---|
| 0 | Shape index | per vertex | from existing mean and Gaussian curvature | Task 7 |
| 1 | Distance-dependent curvature | **per (patch, member)** | from vertex normals relative to the patch centre | new |
| 2 | Hydrogen-bond donor/acceptor | per vertex | existing GrASP donor and acceptor flags of the owning atom | Task 6 |
| 3 | Electrostatic potential | per vertex | existing APBS potential sampled at vertices | Task 7 |
| 4 | Hydrophobicity | per vertex | existing versioned Kyte-Doolittle value of the owning residue | Task 8 |

Distance-dependent curvature is **patch-relative, not per-vertex**. It is computed for each
(patch, member vertex) pair against the mean normal within 2.5 Angstrom of that patch's centre
(Yin et al., PNAS 2009), so the same vertex takes different values in different patches. The input
tensor is therefore `[patches, max_patch_size, 5]`, not `[V, 5]`. Channel order is fixed by upstream
and must not be reordered.

Shape index is `arctan((k1 + k2) / (k1 - k2)) * 2/pi` with `k1 >= k2` the principal curvatures,
recovered from the existing signed mean and Gaussian curvature as `k = H +/- sqrt(H^2 - K)`. At
umbilic points the ratio diverges and the analytic limit is `sign(k1 + k2)`; handle this limit
explicitly rather than relying on floating-point division. Record both formulae with their citation,
including sign and normalization conventions, since these differ between published definitions.
Curvature sign depends on the outward-normal convention already fixed in the prior specification and
must be verified against it rather than assumed.

**Discrete-curvature reconciliation, measured 2026-09-11 (Task 14).** Shape index is derived from
the pipeline's mean (cotangent-Laplacian) and Gaussian (angle-deficit) curvature, which are two
independent discretizations. On real meshes they do not exactly satisfy the smooth-surface identity
`H^2 >= K`: a smooth sphere violates it at 93-98% of vertices (worst ~ -0.003 at icosphere
subdivision 2, shrinking to ~ -0.001 at subdivision 3). This is discretization noise, not corrupted
data. `build_masif_inputs` is the single reconciliation point: it floors the discriminant at zero
(equivalently caps `K` at `H^2`) before forming principal curvatures, yielding the nearest realizable
(umbilic) pair. Residual effect: at high-valence vertices the shape index can deviate up to ~0.2 from
its analytic value on a sphere, consistent with the documented ~13-15% mean-curvature bias there.
The paper should treat shape index as carrying this discretization noise, not as exact.

Fit continuous-channel normalization on the training split only, consistent with the prior
specification.

### 5.2 Layer

Geodesic polar coordinates `(rho, theta)` per patch, computed by Dijkstra shortest paths on the
regularized mesh using scipy or networkx. PyMesh and open3D are not used.

The learned operator follows MaSIF: a soft grid of Gaussians over the polar coordinates, with
proposed starting values of 16 angular and 5 radial bins, giving 80 bins; rotation invariance is
obtained by taking the maximum response over 16 discrete rotations of the angular coordinate.
Proposed patch geodesic radius is 9 Angstrom for descriptors, with 12 Angstrom retained as an
ablation. These are the published starting values, not validated optima for this task; store every
value explicitly in configuration.

Angular coordinates require a consistent reference direction per patch. Record how the reference is
chosen and verify empirically that the max-over-rotations output is invariant to that choice within
declared tolerance; do not assume invariance from the construction.

**Empirical invariance, measured 2026-09-11 (Task 9).** The max-over-rotations scheme is *exactly*
invariant (~1e-6) only to angular-reference shifts that are integer multiples of `2*pi/n_rotations`;
to an arbitrary reference shift it is only *approximately* invariant, with error ~0.1 at
`n_rotations = 16`, shrinking as `n_rotations` rises. This is a genuine property of the discrete
scheme, not a bug. It matters because a rigid rotation of the input structure changes vertex normals,
hence the per-patch tangent-frame reference, by an arbitrary angle — so unlike the GrASP branch,
which is *exactly* rigid-motion-invariant (scalar features and distances only), the MaSIF branch is
only *approximately* rigid-rotation-invariant, bounded by the rotation discretization. The paper and
the §9 acceptance criteria must state this honestly rather than claim exact invariance; if tighter
invariance is wanted, raise `n_rotations` (a cost/accuracy trade recorded in config), do not assert
what the method does not provide.

### 5.3 Outputs

Per graph, in addition to the existing GrASP outputs:

- `vertex_descriptors`: [V, 80], with the vertex-to-atom assignment and validity mask
- `masif_fingerprint`: [160], concatenated mean and max over valid vertex descriptors

Empty or invalid surfaces are errors, not zero fingerprints, consistent with the prior
specification. Pooling ignores invalid entries.

## 6. Fusion and output contract

Late fusion. Each branch is pooled independently and the pooled vectors are concatenated:

```
global_fingerprint = concat(
    grasp_mean_max,   # [128]  existing
    masif_mean_max,   # [160]  new
)                     # [288]
```

Both branches remain independently runnable and independently evaluable, which is required for the
ablation in §7. Cross-attention fusion over the vertex-to-atom map was considered and deferred; it
is not part of this milestone.

The exported record extends the existing contract with the MaSIF outputs, the fused fingerprint, the
regularization configuration hash, and the MaSIF configuration hash. Schema version increments.
Consumers must be able to identify which branches contributed to a stored fingerprint.

## 7. Objective, leakage, and evaluation

### 7.1 The leakage introduced by fusion

Three of the five descriptor regression targets are supplied to the MaSIF branch as inputs: shape
index and distance-dependent curvature derive from the curvature targets, the electrostatics channel
is the potential target, and the hydrophobicity channel is the hydropathy target. The duplicate-
channel masking of the prior specification does not address this, and fusion breaks it in two ways.

First, cross-branch leakage: masking an atom's GrASP channels leaves the mesh vertices assigned to
that atom carrying the answer. Second, spatial leakage: MaSIF patches are geodesic neighbourhoods,
so a masked atom's curvature and potential remain close to interpolable from surrounding unmasked
vertices within the same patch.

Random atom-level masking is therefore not a valid objective for the fused model.

### 7.2 Revised objective

Replace random atom sampling with spatially contiguous patch masking. Select one or more geodesic
seed regions per training view and mask every vertex within a masking radius, together with every
atom assigned to those vertices, across both branches. Mask all descriptor channels and their
declared duplicates at masked atoms, and all five MaSIF input channels at masked vertices,
independently of which targets are valid. Validity and corruption remain distinct concepts, as
before.

The masked fraction and masking radius are configuration values requiring re-tuning; the previous
15% figure was calibrated for a different masking geometry and does not transfer. Guarantee at least
one valid masked target per view, and fail explicitly rather than silently producing an empty
objective.

Loss composition is otherwise unchanged from the prior specification: equal-weight mean of
normalized MSE over the five targets restricted to deliberately masked valid entries, plus 0.1 times
the retained reconstruction loss. Log every term separately.

Descriptor prediction remains representation learning. It is not a biological efficacy objective and
no result from it may be reported as evidence of expression, MHC presentation, or immunogenicity.

### 7.3 Baselines and ablations

Reported on held-out sequence-identity clusters with three fixed seeds, extending the comparison set
of the prior specification:

1. Training-mean prediction
2. Parameter-matched node MLP without message passing
3. GrASP branch alone
4. MaSIF branch alone
5. Fused model
6. Random atom masking under the fused model, quantifying how much the previous protocol leaked
7. Removal of each individual descriptor family
8. Patch radius 12 Angstrom in place of 9 Angstrom

Comparison 6 is a leakage measurement, not a performance claim, and must be labelled as such.

Evidence that fusion helps requires the fused model to improve on both single-branch models, with
uncertainty reported across clusters and seeds. If it does not, report that outcome. A fused
fingerprint that fails to beat its own branches is a result to publish, not a defect to hide.

## 8. Preserved M3 interface

The fused fingerprint, per-atom embeddings, and per-residue embeddings are the conditioning tokens
exported to M3, carrying schema version, feature configuration hash, checkpoint identifier, and
structure identifier.

The constraint of the prior specification section 8 is retained and strengthened. The MaSIF branch
requires MSMS meshes and APBS potentials, which require complete side-chain chemistry. That
chemistry does not exist at intermediate denoising steps of a backbone diffusion model. M3 must
therefore condition on a fingerprint computed from a reference structure, not recompute the surface
branch from noisy frames. Any future design that feeds an evolving scaffold back through this
encoder must separately specify side-chain reconstruction, uncertainty, runtime, and
differentiability. This milestone does not steer a running diffusion model.

Fixed neoantigen sequences, patient and HLA information, and surface conditions remain distinct
inputs. No claim that surface similarity alone optimizes processing or MHC presentation is
permitted.

## 9. Licensing and attribution

MaSIF (https://github.com/LPDI-EPFL/masif), commit
`2a370518e0d0d0b0d6f153f2f10f6630ae91f149`, is licensed Apache 2.0. Adaptation and redistribution
are permitted with attribution and a notice of modification. Retain the Apache 2.0 license text and
copyright, add a NOTICE recording which files were derived and how they were changed, and cite
Gainza et al. 2020 in the paper.

dMaSIF (https://github.com/FreyrS/dMaSIF), commit
`0dcc26c3c218a39d5fe26beb2e788b95fb028896`, is licensed CC BY-NC-ND 4.0. The NoDerivatives term
prohibits sharing adapted material (LICENSE.md line 151: "produce and reproduce, but not Share,
Adapted Material"). Because this project intends to release code alongside a paper, dMaSIF source
must not be copied or adapted into this repository. It may be cited and compared against as prior
work. This is a licensing judgement recorded for review, not legal advice.

GrASP remains MIT, and its existing attribution and retention audit are unchanged.

`trimesh` is MIT. Record its pinned version alongside the existing provider lock.

## 10. Acceptance criteria

Extending, not replacing, the criteria of the prior specification.

- Chemistry reconciliation classifies all four cases correctly on fixtures covering rebuilt atoms,
  terminal aliases, replaced hydrogens, and genuine heavy-atom loss; the last still rejects.
- Reconstructed atoms appear in graphs with all descriptor targets marked invalid, verified by test.
- Mesh regularization produces manifold closed oriented surfaces on the six currently failing pilot
  structures, and the sphere convergence tests pass on regularized meshes.
- Regularization provenance records vertex and face counts, maximum displacement, and area change.
- The corpus reaches at least 10 connected eligible groups without weakening any validity check, or
  the blocker is reported and production training stops.
- Geodesic polar coordinates match an analytic expectation on a generated sphere or plane fixture
  within declared tolerance.
- MaSIF patch output is exactly invariant (tol ~1e-5) to angular-reference rotations that are
  multiples of `2*pi/n_rotations`, and its approximate invariance to an arbitrary reference shift is
  measured and reported (not asserted exact) — see §5.2.
- Fused fingerprint dimension, branch masks, and schema version round-trip through export and load.
- Contiguous masking is verified to hide the masked region in both branches simultaneously; a test
  asserts that no masked atom's target is recoverable from an unmasked duplicate channel or from its
  own assigned vertices.
- Single-graph and batched predictions agree within the tolerances already specified.
- Every recorded run stores platform, device, and package versions.

## 11. Deliverables

Corrected chemistry reconciliation and alias table; mesh regularization stage with provenance;
MaSIF-derived geodesic branch with Apache 2.0 attribution and NOTICE; late-fusion encoder and
extended export schema; contiguous patch masking objective; updated corpus manifests and splits;
training and evaluation entry points; the ablation report of §7.3; and an updated provider and
dependency lock covering `trimesh`.

The vendored SE(3) snapshot remains unchanged during this milestone.

## 12. Review

Open items deliberately deferred: cross-attention fusion; M2 neoantigen selection; M3 diffusion
conditioning; M4 nanoparticle assembly; M5 TCR-mimetic binders. Each needs its own specification.

Empirical questions this document does not answer: whether the corrected pipeline reaches the corpus
gate; the tuned masking fraction and radius; and whether fusion improves on either branch alone.
These are outcomes of the work, not assumptions of it.

Self-review completed: licensing basis verified against both license files rather than assumed;
leakage introduced by fusion identified and addressed in the objective rather than deferred;
blocker corrections framed as classification policy rather than relaxed validation; reconstructed
coordinates excluded from targets; no claim of completed training or biological validation; paper
scope distinguished from milestone scope.
