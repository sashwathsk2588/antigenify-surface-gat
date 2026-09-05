# Antigenify-SE(3): GrASP-derived surface GAT

Date: 2026-09-05
Status: Proposed specification for user review. No implementation authorized by this document.
Project: /Users/sashwathselvakumar/Documents/Antigenify-SE(3)

## 1. Confirmed research direction

The eventual system will select personalized neoantigens from public glioblastoma mutation data and design a three-dimensional protein scaffold carrying multiple neoantigens, delivered as an mRNA-encoded protein. The target is MHC class I presentation to CD8 T cells. Selected neoantigen sequences must remain unchanged; scaffold and linker sequences are designable. Validation is computational.

The user requests a GAT first, modeled at least 80% on GrASP. Its fingerprints must represent surface curvature, electrostatic potential, solvent-accessible surface area (SASA), and hydrophobicity, and ultimately steer scaffold generation rather than only rank finished structures.

Mutation input format, patient cohort, HLA inference/annotation source, and neoantigen selection pipeline have not been selected. These belong to subsequent specifications. ColabFold is reserved for structural prediction/evaluation, not mutation annotation or neoantigen selection. Predicted structural quality or surface properties must not be reported as demonstrated expression, MHC presentation, or T-cell immunogenicity.

## 2. First milestone and scope

Build a reproducible GrASP-derived atom-graph encoder that accepts prepared protein structures and produces surface atom embeddings, residue embeddings, a pooled structure fingerprint, and interpretable descriptor predictions. Train and evaluate its representation of the four requested descriptor families before integrating diffusion.

This milestone includes graph preparation, descriptor adapters, the GAT, self-supervised training, evaluation, checkpoint provenance, and an exported conditioning-data contract. It excludes diffusion modification, patient-specific peptide selection, mRNA nucleotide optimization, nanoparticle assembly, and TCR-mimetic binder generation. Preserving peptide sequences during later backbone/sequence design needs explicit constraints in that later implementation; vendoring alone does not provide this guarantee.

## 3. Source basis and the 80% requirement

Inspected source: https://github.com/tiwarylab/GrASP.git
Local checkout: /Users/sashwathselvakumar/GrASP
Commit: 0a0125147aa8b5e8501155b7be57dcd2e887ae6e
Source checkout was clean during inspection. Preserve its MIT license and Tiwary Research Group copyright in any copied or adapted source.

Relevant sources are model.py, GASP_dataset.py, featurize_protein.py, and train.py. GrASP uses heavy-atom graphs, seven edge channels, optional surface-neighborhood subgraphs, GATv2 message passing, and classification plus feature reconstruction. Its ligand-distance supervision is not an immunogenicity label and will not be reused as one.

Proposed measurable interpretation of “at least 80%”: retain at least 80% of the nonblank, non-comment source lines of the pinned model.py in the adapted core model, measured by an order-preserving line diff after stripping leading/trailing whitespace. Publish the denominator, retained-line count, percentage, and complete diff. Only operative lines count; unused copied code cannot satisfy the requirement. This measures source retention, not scientific equivalence or a percentage of the whole project.

Additionally preserve these architectural elements: affine InstanceNorm; the two-layer ELU input encoder; edge-aware multihead GATv2; normalized residual GAT blocks; repeated weight-group execution; concatenated intermediate representations; the upstream decoder hidden-layer topology; and the feature-reconstruction head. Keep new preparation, pooling, loss, and export code outside the core where practical. Necessary correctness changes must be documented, even if they require reconsidering the percentage threshold. This interpretation is subject to user review.

## 4. Alternatives and selected proposal

1. Adapt GrASP's GAT and atom-graph pipeline, adding descriptors and external pooling. Recommended: closest match to the requested reuse and an independently testable first milestone.
2. Use GrASP's EGNN variant. This introduces coordinate-update behavior that is unnecessary for an initial scalar fingerprint encoder; retain as a later ablation, not the default.
3. Replace atom graphs with a surface-mesh neural network. This would make the surface the primary representation but would depart substantially from the requested GrASP basis.

The proposed model uses scalar chemical/geometric features and distances; raw coordinates are metadata, not GAT feature channels. Test rotation/translation invariance and node-permutation behavior rather than assuming them from the model name.

## 5. Data preparation and descriptor contract

Input: a prepared protein structure with stable structure, chain, residue, insertion-code, and atom identifiers. Accept PDB first. Preserve an explicit map through hydrogen preparation and heavy-atom selection. Record alternate-location handling, missing atoms/residues, protonation assumptions, and structure provenance. Do not silently invent missing chemistry.

Retain GrASP's original node-feature ordering: residue and element encodings, radial density features, SASA, chemical attributes, donor/acceptor and hydrophobe features, plus graph degree. Version the feature dictionary. Append new descriptor channels and validity masks; do not silently reorder upstream channels.

Use a 5 Å distance cutoff initially. Preserve the upstream seven edge channels: normalized distance proximity and six bond-type categories, including the source self-loop convention. Use surface atoms and their one-hop neighborhood as the initial subgraph; compute graph degree before subgraph extraction as upstream does. Record the exact feature units; do not transfer upstream SASA threshold numbers across unit conversions without checking them.

Descriptor definitions:

| Family | Proposed representation | Required provenance |
|---|---|---|
| Curvature | Mean and Gaussian curvature on an oriented solvent-excluded surface, mapped to atoms by area-weighted aggregation of assigned vertices | Surface algorithm/version, probe radius, mesh resolution, outward-normal/sign convention; Å^-1 and Å^-2 |
| Electrostatics | Potential sampled on the same surface and mapped using the same assignments | Charge model, protonation pH, ionic strength, solute/solvent dielectric, solver/version, grid spacing, potential units |
| SASA | Per-atom solvent-accessible area, with residue sums available | Radii set, algorithm/version, probe radius; Å^2 |
| Hydrophobicity | Preserve GrASP hydrophobe flags and append a versioned residue hydropathy scale | Exact residue lookup table and normalization |

Curvature and electrostatic providers are adapter boundaries. A feature set is admissible only when it supplies all provenance fields; choosing and pinning the provider is a preprocessing feasibility gate before production training. Formal charge alone must not be labeled electrostatic potential. Curvature is missing for atoms without a valid surface assignment, not automatically zero.

Fit continuous-feature normalization on the training split only. Carry validity masks for unavailable descriptors. Reject nonfinite coordinates and malformed graphs. Missing required descriptor families cause an explicit preprocessing failure for the primary four-family benchmark; partial-feature inputs are an explicitly labeled ablation only.

## 6. GAT and output contract

Proposed starting configuration: hidden width 64; four attention heads; dropout 0.1; one weight group; 12 GAT blocks; mean aggregation as the simplest baseline, with GrASP's projected mean-plus-sum aggregation as an ablation. These are initial settings, not validated optima. The class default and training-script defaults differ upstream; store every value explicitly.

Adapt the decoder output width to predict five continuous values: mean curvature, Gaussian curvature, electrostatic potential, SASA, and residue hydropathy. Preserve the upstream feature-reconstruction head. Expose final message embeddings without removing the upstream decoding path.

For the first implementation, execute normalization independently per graph before combining outputs. This preserves upstream single-graph normalization semantics and prevents batch composition from changing fingerprints. A later vectorized implementation must prove equivalence.

Outputs per graph:

- atom_embeddings: [N, 64], with atom/residue mapping and surface mask;
- descriptor_predictions: [N, 5], with target validity masks;
- residue_embeddings: [R, 64], mean over surface atoms in each residue, with masks for residues lacking surface atoms;
- global_fingerprint: [128], concatenated mean and max of valid surface atom embeddings;
- schema version, feature configuration hash, checkpoint identifier, and structure identifier.

Empty valid surfaces are errors, not zero fingerprints. Pooling must ignore invalid/padded entries. Frozen upstream checkpoints are not assumed compatible with changed input/output dimensions; primary training starts from scratch. Any partial weight transfer must list loaded, missing, and incompatible parameters.

## 7. Learning objective and data separation

First train on a general protein-structure corpus, not only glioblastoma sequences. The first gate is a reproducible pilot set with available coordinates and computable descriptors; no specific public dataset release is claimed selected by this spec. Before a benchmark run, freeze an accession manifest, licensing/access notes, preparation configuration, and split assignments.

Use masked-descriptor regression plus the retained feature-reconstruction head. Sample 15% of eligible atoms per training view initially. For each masked atom, hide all requested descriptor channels and derived duplicates, including upstream SASA and hydrophobe channels; provide explicit mask indicators. This prevents direct copying of a target from a duplicate input feature. Chemical identity remains available, so include a chemical-feature-only baseline to quantify how much prediction can be explained without geometry.

Primary loss: equal-weight mean of normalized MSE across the five targets, restricted to deliberately masked, valid targets. Auxiliary loss: 0.1 times reconstruction loss restricted to corrupted valid input channels; use MSE for continuous channels and appropriate categorical/binary losses for encoded features. Log each term separately. Descriptor prediction is representation learning, not a biological efficacy objective.

Use Adam with a proposed initial learning rate of 1e-3, maximum 100 epochs, early stopping after 15 epochs without improvement in validation masked-descriptor loss, and three fixed evaluation seeds. Hyperparameter selection uses validation data only.

Split proteins by sequence-similarity clusters at a proposed 30% identity threshold, keeping alternate structures and conformers of the same protein in one split. Store clustering coverage criteria/tool versions and audit cross-split similarities. Use cluster-level 80/10/10 train/validation/test assignment. Closely related held-out structures must not leak through normalization, preparation-derived caches, or checkpoint selection. Patient-level separation is additionally required in later glioblastoma studies.

## 8. Future diffusion interface

The GAT exports structural conditioning tokens; this milestone does not steer a running diffusion model yet. The proposed next-stage path encodes an available reference/target structure and passes its surface embeddings to a trainable diffusion-conditioning adapter. Matching how tokens influence denoising will require its own experiment.

The user has specified descriptor families but has not chosen how desired surface targets are supplied. Reference-derived conditioning is therefore a proposal, not a confirmed requirement. Direct user-specified descriptor profiles would need a separate profile encoder or another defined mapping; this GAT expects a graph.

Do not require electrostatics or atom-level surfaces to be recomputed from noisy backbone frames at every diffusion step: full chemistry may not be available there. Any later design using evolving-scaffold feedback must specify side-chain reconstruction, uncertainty, runtime, and differentiability separately.

Fixed neoantigen sequence constraints, patient/HLA information, and surface conditions remain distinct inputs. No claim that surface similarity alone optimizes processing or MHC presentation is permitted.

## 9. Validation and acceptance

Implementation acceptance:

- Audited source retention meets the proposed 80% threshold; attribution and complete source diff are present.
- All four descriptor families have documented providers, units, masks, atom mappings, and deterministic cache keys.
- Graph construction preserves atom identity, edge conventions, and surface masking on small fixtures.
- No split leakage or normalization fitted on held-out data.
- Finite forward/backward results, save/load equivalence, and reproducible inference for fixed inputs.
- Evaluation-mode GAT output is invariant to rigid transformations when scalar features/edges are held fixed, and equivariant to node reordering; compare with rtol 1e-4 and atol 1e-5. End-to-end descriptor recomputation has separately reported mesh/grid numerical sensitivity.
- Single-graph and batched predictions agree within the same numerical tolerances.
- Masked-target leakage checks confirm duplicate descriptor channels are hidden.

Research evaluation reports per-target MAE, RMSE, and correlation on held-out clusters; embedding variance/effective rank to detect collapse; and stability across seeds. Compare with training-mean predictions, a parameter-matched node MLP without message passing, the upstream-feature-only model, and removal of each added descriptor family. Retrieval against held-out descriptor similarity is exploratory and must identify its descriptor-based relevance definition.

Successful software execution is distinct from scientific success. Evidence for the GAT requires improvement over non-graph baselines with uncertainty reported across held-out clusters and seeds. If it does not improve, report that outcome and investigate before presenting it as useful diffusion conditioning. No arbitrary immunogenicity or expression performance threshold is asserted.

## 10. Deliverables and review

Deliverables: attributed GrASP-derived core; preparation and descriptor adapters; versioned PyG graph schema; training/evaluation/export entry points; reproducible configs and data manifests; checkpoint metadata; source-retention audit; and an evaluation report. Keep the existing vendored SE(3) snapshot unchanged during this milestone.

This specification is ready for review as a GAT-first proposal. Before implementation, confirm the proposed definition of 80% reuse, reference-derived conditioning assumption, and pilot-corpus/provider feasibility scope. The next step after approval is an implementation plan, not immediate diffusion integration.

Self-review completed: research scope separated from implementation scope; proposed decisions labeled; missing biological data choices deferred outside this milestone; descriptor-provider and dataset manifests defined as explicit training gates; no claim of completed training or biological validation.
