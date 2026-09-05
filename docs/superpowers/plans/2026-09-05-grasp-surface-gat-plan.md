# GrASP Surface GAT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and evaluate a GrASP-derived surface GAT encoding curvature, electrostatic potential, SASA, and hydrophobicity for future scaffold-generation conditioning.

**Architecture:** Preserve GrASP's operative GAT core and place graph preparation, descriptor calculation, masked training, and fingerprint export in small surrounding modules. Deliver the model and contract on synthetic graphs first, then enable scientifically reproducible structure preparation and training. Execute per graph to preserve normalization semantics; SE(3) integration is outside this plan.

**Tech Stack:** Python, PyTorch, PyTorch Geometric, NumPy, SciPy, pytest; an isolated scientific-preparation environment for RDKit, MDAnalysis, MDTraj, OpenBabel, PDB2PQR, APBS, and MSMS. The latter three are proposed executable providers subject to the feasibility gate in Task 5, not already installed or validated dependencies.

**Spec:** ../specs/2026-09-05-grasp-surface-gat-design.md

## Global Constraints

- “Selected neoantigen sequences must remain unchanged; scaffold and linker sequences are designable.” This milestone does not generate either.
- “Keep the existing vendored SE(3) snapshot unchanged during this milestone.”
- “Preserve its MIT license and Tiwary Research Group copyright in any copied or adapted source.”
- “retain at least 80% of the nonblank, non-comment source lines of the pinned model.py in the adapted core model, measured by an order-preserving line diff after stripping leading/trailing whitespace.”
- “Only operative lines count; unused copied code cannot satisfy the requirement.”
- “Use a 5 Å distance cutoff initially.”
- “Fit continuous-feature normalization on the training split only.”
- “Empty valid surfaces are errors, not zero fingerprints.”
- “primary training starts from scratch.”
- “Sample 15% of eligible atoms per training view initially.”
- “Use cluster-level 80/10/10 train/validation/test assignment.”
- “compare with rtol 1e-4 and atol 1e-5.”
- Defaults: width 64, heads 4, dropout 0.1, weight groups 1, GAT blocks 12, mean aggregation; Adam lr 1e-3, 100 epochs maximum, patience 15, evaluation seeds 17/29/43.
- The spec supplies no runtime version floor or fixed hardware target. Resolve and freeze a tested environment during execution; do not claim the legacy Linux environment runs on macOS.
- No diffusion edits, peptide-selection implementation, bulk dataset download, nanoparticle work, or binder generation in this plan.

---

## Execution context and boundaries

All paths below are relative to `/Users/sashwathselvakumar/Documents/Antigenify-SE(3)`. This is outside the current Biohub task's writable root; obtain the normal filesystem approval when executing writes. The project currently has no `.git`. At execution, inspect applicable AGENTS.md files and Git status, initialize Git if still absent, and use the worktree skill for isolation once a base commit exists. Do not move or remove the vendored source. Commit commands below assume the execution checkout is a Git repository; stage named files only.

Source GrASP: `/Users/sashwathselvakumar/GrASP`, commit `0a0125147aa8b5e8501155b7be57dcd2e887ae6e`. Source SE(3): commit `53359d71cfabc819ffaa571abd2cef736c871a5d`. Copy only the needed GrASP reference files and license to `third_party/grasp/`; do not vendor its binaries, checkpoints, or Git database. Retain source hashes and complete diffs.

The request to write this plan advances the proposed spec into planning; it is not permission to invent a patient cohort, declare biological efficacy, or silently replace the defined surface descriptors. Reference-derived conditioning remains a future-stage assumption. This plan exports graph-derived tokens without implementing that assumption.

## File map

| Files | Responsibility |
|---|---|
| `pyproject.toml`, `configs/gat.json`, `requirements/model.lock` | Installable `antigenify_surface` package, explicit defaults, tested environment |
| `third_party/grasp/{model.py,featurize_protein.py,GASP_dataset.py,LICENSE,provenance.json}` | Immutable attributed reference subset |
| `src/antigenify_surface/schema.py`, `fixtures.py` | Feature schema, graph validation, deterministic synthetic graph |
| `src/antigenify_surface/grasp_core.py`, `audit.py` | Adapted core and operative-source retention report |
| `src/antigenify_surface/encoder.py`, `export.py` | Per-graph execution, pooling, portable arrays and metadata |
| `src/antigenify_surface/preparation/{records,runner,chemistry,legacy_features}.py` | Stable identity, subprocess boundary, chemical preparation and original features |
| `src/antigenify_surface/descriptors/{mesh,potential,sasa,bundle}.py` | Surface math, potential interpolation, SASA, atomic descriptor bundle |
| `src/antigenify_surface/graph.py` | Radius edges, seven edge channels, surface subgraph |
| `src/antigenify_surface/data/{manifest,splits,normalization}.py` | Dataset eligibility, leakage audit, train-only transforms |
| `src/antigenify_surface/{masking,losses,training,checkpoint}.py` | Learning objective and reproducible training |
| `src/antigenify_surface/{baselines,evaluation,cli}.py` | Comparison models, reports, command entry points |
| `configs/preparation.json`, `configs/ablations.json` | Scientific settings and model comparison variants |
| `tests/test_*.py`, `tests/integration/test_*.py` | Contract, numerical, source reuse, and real-provider tests |
| `docs/{preparation,training,evaluation}.md`, `reports/` | Reproduction instructions, gates, evidence |

Do not create empty modules in advance. Each task creates only the files used by its deliverable. `__init__.py` files are created with their first package/module. Every public signature below is part of the interface; private helpers may be added locally.

## Task 1: Validated graph contract and runnable synthetic fixture

**Files:** Create `pyproject.toml`, `configs/gat.json`, `src/antigenify_surface/{__init__,schema,fixtures}.py`, `tests/test_schema.py`, `.gitignore`.

**Interfaces:** `feature_schema() -> dict`; `validate_graph(g: Data) -> None`; `toy_graph(seed: int = 0) -> Data`. Graph fields: `x: float32[N,75]`, `edge_index: int64[2,E]`, `edge_attr: float32[E,7]`, `pos: float32[N,3]`, `y: float32[N,5]`, `target_valid: bool[N,5]`, `surf_mask: bool[N]`, `residue_index: int64[N]`, `atom_ids: list[str]`, `structure_id: str`, `num_residues: int`, `feature_hash: str`. Residue indices are dense and nonnegative. x consists of 60 upstream channels, five descriptors, five validity indicators, five corruption indicators. Feature meanings and units are stored in the schema, not inferred from tensor width.

- [ ] Write this failing contract test:

```python
import pytest
from antigenify_surface.fixtures import toy_graph
from antigenify_surface.schema import validate_graph

def test_graph_contract_and_invalid_coordinates():
    g = toy_graph()
    validate_graph(g)
    assert g.x.shape == (8, 75)
    assert g.edge_attr.shape[1] == 7
    g.pos[0, 0] = float('nan')
    with pytest.raises(ValueError, match='coordinates'):
        validate_graph(g)
```

- [ ] Run `python -m pytest tests/test_schema.py -q`; expect import failure before implementation.
- [ ] Create package metadata (`setuptools`, package root `src`, model dependencies torch/torch-geometric/numpy/scipy, pytest as test extra); generate a tested exact lock only after import tests pass. Exclude generated checkpoints, graphs, environments, and caches from Git, but keep tiny synthetic fixtures. Add explicit model/training defaults from Global Constraints.
- [ ] Implement the fixture and validation using this construction; extend validation to all declared shapes, edge bounds, unique atom IDs, bool masks, finite observed features, and at least one surface atom:

```python
def toy_graph(seed=0):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(8, 75, generator=rng)
    x[:, 65:70] = 1
    x[:, 70:75] = 0
    edges = torch.tensor([[0,1,1,2,2,3,3,4,4,5,5,6,6,7],
                          [1,0,2,1,3,2,4,3,5,4,6,5,7,6]])
    attr = torch.zeros(edges.shape[1], 7)
    attr[:, 0], attr[:, 5] = 0.8, 1
    return Data(x=x, edge_index=edges, edge_attr=attr,
        pos=torch.arange(24).reshape(8,3).float(), y=x[:,60:65].clone(),
        target_valid=torch.ones(8,5,dtype=torch.bool),
        surf_mask=torch.ones(8,dtype=torch.bool),
        residue_index=torch.arange(8)//2, num_residues=4,
        atom_ids=[f'A:{i//2}:X{i}' for i in range(8)],
        structure_id=f'synthetic-{seed}', feature_hash='synthetic-v1')
```

This is a mathematical fixture, never biological training data. Import `torch` and `Data` from `torch_geometric.data` in `fixtures.py`. Make errors identify structure and field.
- [ ] Run the schema test and dependency imports; record Python/platform/package versions in `requirements/model.lock` and test on CPU. Commit: `git add pyproject.toml configs/gat.json src/antigenify_surface tests/test_schema.py .gitignore requirements/model.lock` then `git commit -m "feat: define validated surface graph contract"`.

## Task 2: Attributed GrASP core with measured retention

**Files:** Create the reference subset listed in File map, `src/antigenify_surface/{grasp_core,audit}.py`, `tests/test_core.py`, `reports/grasp-reuse.json`, `reports/grasp-core.diff`.

**Interfaces:** Preserve `GAT_model` and `GAT_block` signatures from upstream. `GAT_model.forward(input: Data) -> tuple[Tensor, Tensor, Tensor]` returns descriptor logits, reconstructed input, final 64-dimensional messages. `retention(original: str, adapted: str) -> dict` returns counts, ratio, and unified diff.

- [ ] Write the failing test:

```python
import torch
from pathlib import Path
from antigenify_surface.fixtures import toy_graph
from antigenify_surface.grasp_core import GAT_model
from antigenify_surface.audit import retention

def test_core_retains_source_and_backpropagates():
    model = GAT_model(input_dim=75, output_dim=5, group_layers=12)
    pred, recon, emb = model(toy_graph())
    assert (pred.shape, recon.shape, emb.shape) == ((8,5),(8,75),(8,64))
    (pred.square().mean()+recon.square().mean()).backward()
    assert all(p.grad is not None for p in model.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    report = retention(Path('third_party/grasp/model.py').read_text(),
                       Path('src/antigenify_surface/grasp_core.py').read_text())
    assert report['ratio'] >= .8
```

- [ ] Run `python -m pytest tests/test_core.py -q`; expect missing module.
- [ ] Verify source commit; copy reference files and LICENSE byte-for-byte; record hashes and origin. Copy model.py to the core with attribution. Change only return to `return x, reconstruction, message_out`; configuration supplies output_dim=5. Keep all decoder and reconstruction branches active. Fix any device issue only with a documented minimal diff.
- [ ] Implement retention with this algorithm; supplement its numeric result with branch execution/gradient tests and a human-readable architectural checklist:

```python
from difflib import SequenceMatcher, unified_diff

def retention(original, adapted):
    clean = lambda s: [line.strip() for line in s.splitlines()
                      if line.strip() and not line.lstrip().startswith('#')]
    a, b = clean(original), clean(adapted)
    kept = sum(block.size for block in SequenceMatcher(None,a,b,autojunk=False).get_matching_blocks())
    return {'original_lines':len(a), 'retained_lines':kept,
            'ratio':kept/len(a),
            'diff':''.join(unified_diff(original.splitlines(True), adapted.splitlines(True)))}
```

- [ ] Run core tests, save audit artifacts, inspect full diff. Commit named source/reference/test/report files with `git commit -m "feat: preserve GrASP GAT core with reuse audit"`.

## Task 3: Per-graph encoder, pooling, and export

**Files:** Create `src/antigenify_surface/{encoder,export}.py`, `tests/test_encoder.py`.

**Interfaces:** `SurfaceEncoder(config: dict)` is an nn.Module; `forward(graphs: list[Data]) -> list[dict[str,Tensor]]`. Output keys `descriptor_predictions`, `reconstruction`, `atom_embeddings`, `residue_embeddings`, `residue_valid`, `global_fingerprint`. `export_fingerprint(path: Path, graph: Data, output: dict, metadata: dict) -> None` writes NPZ tensors plus JSON containing graph schema/hash, stable IDs, masks, config/checkpoint hashes and provenance.

- [ ] Write tests before implementation:

```python
import torch
from antigenify_surface.encoder import SurfaceEncoder
from antigenify_surface.fixtures import toy_graph

def test_batch_independence_and_pooling():
    m = SurfaceEncoder({'hidden_dim':64,'group_layers':12,'GAT_heads':4,
                        'drop_prob':0.1,'weight_groups':1,'GAT_aggr':'mean'}).eval()
    a,b = toy_graph(1),toy_graph(2)
    one = m([a])[0]
    two = m([a,b])[0]
    torch.testing.assert_close(one['global_fingerprint'],two['global_fingerprint'],rtol=1e-4,atol=1e-5)
    assert one['global_fingerprint'].shape == (128,)
    assert one['residue_embeddings'].shape == (4,64)
```

- [ ] Run `python -m pytest tests/test_encoder.py -q`; expect import failure.
- [ ] Merge partial constructor config with the explicit defaults in Global Constraints, set input_dim=75 and output_dim=5, and execute the core separately for every validated graph; compute surface mean/max and residue surface means using the following loop. Return a bool mask for residues with no surface atoms; empty whole surfaces raise before pooling.

```python
pred,recon,h = self.core(g)
visible = h[g.surf_mask]
fingerprint = torch.cat((visible.mean(0), visible.max(0).values))
residue = h.new_zeros((g.num_residues,h.shape[1]))
valid = torch.zeros(g.num_residues,dtype=torch.bool,device=h.device)
for r in range(g.num_residues):
    take = g.surf_mask & (g.residue_index == r)
    if take.any():
        residue[r],valid[r] = h[take].mean(0),True
```

- [ ] Add rigid-transform test changing `pos` only, node permutation test remapping `edge_index` through the inverse permutation, and empty-surface rejection test. Export with `numpy.savez_compressed` after `detach().cpu().numpy()` and JSON metadata; verify round trip includes stable atom IDs and no object arrays/pickle requirement.
- [ ] Run `python -m pytest tests/test_schema.py tests/test_core.py tests/test_encoder.py -q`; commit with `git commit -m "feat: export invariant surface fingerprints"`.

## Task 4: Masked learning without duplicate-channel leakage

**Files:** Create `src/antigenify_surface/{masking,losses}.py`, `tests/test_masking.py`.

**Interfaces:** `mask_graph(g: Data, schema: dict, generator: torch.Generator, rate: float=.15) -> tuple[Data,Tensor,Tensor]` returns a cloned corrupted graph, target mask [N,5], and reconstruction mask [N,75]. `surface_loss(pred: Tensor, recon: Tensor, clean: Data, target_mask: Tensor, reconstruction_mask: Tensor, schema: dict) -> dict[str,Tensor]` returns total/primary/auxiliary and per-target losses.

- [ ] Write a failing leakage/loss test:

```python
import torch
from antigenify_surface.fixtures import toy_graph
from antigenify_surface.masking import mask_graph
from antigenify_surface.losses import surface_loss

def test_masking_hides_duplicates_without_mutation():
    g = toy_graph()
    schema = {'duplicate_channels':[42,56,57], 'continuous':list(range(65)),
              'binary':[56,57], 'categorical_groups':[]}
    corrupt,tm,rm = mask_graph(g,schema,torch.Generator().manual_seed(17),rate=1.)
    assert tm.all()
    assert (corrupt.x[:,[42,56,57,60,61,62,63,64]] == 0).all()
    assert (corrupt.x[:,70:75] == 1).all()
    assert torch.equal(g.y,g.x[:,60:65])
    out = surface_loss(g.y.clone(),g.x.clone(),g,tm,rm,schema)
    assert torch.isfinite(out['total'])
```

The numeric duplicate indices above are fixture-only. Production indices come from the explicit feature schema built in Task 6; never hardcode these illustrative positions into production masking.
- [ ] Run `python -m pytest tests/test_masking.py -q`; expect import failure.
- [ ] Mask a deterministic sampled subset of surface atoms with at least one valid target; force one eligible atom if Bernoulli selection is empty. Hide every descriptor and duplicate channel at selected atoms, independently of which targets are valid. Keep validity distinct from corruption. Calculate MSE only on valid masked entries per target, average active targets equally, then add 0.1 times reconstruction loss. Masked observed binaries use BCEWithLogits; categorical groups use cross-entropy; all other corrupted observed channels use MSE. No corruption indicators or missingness indicators are reconstruction targets.

```python
terms = []
for j in range(5):
    active = target_mask[:,j] & clean.target_valid[:,j]
    if active.any():
        terms.append((pred[active,j]-clean.y[active,j]).square().mean())
if not terms:
    raise ValueError('no valid masked targets')
primary = torch.stack(terms).mean()
# auxiliary is the mean of the typed reconstruction terms defined above.
```

- [ ] Add invalid-target exclusion and differentiable zero-auxiliary tests (use `recon.sum()*0` when no auxiliary entries). Run test suite and commit `feat: train on masked surface descriptors without direct leakage`.

## Task 5: Scientific preparation provider feasibility gate

**Files:** Create `src/antigenify_surface/preparation/{__init__,records,runner}.py`, `configs/preparation.json`, `tests/test_runner.py`, `tests/integration/test_providers.py`, `docs/preparation.md`, `reports/provider-feasibility.json`.

**Interfaces:** `run_checked(argv: list[str], cwd: Path, timeout: int=300) -> str`; `PreparedAtoms` dataclass fields `ids: list[str]`, `xyz: ndarray[N,3]`, `radii: ndarray[N]`, `charges: ndarray[N]`, `residue_index: ndarray[N]`, `provenance: dict`. `PreparedAtoms.validate() -> None` rejects mismatched IDs, nonfinite values, and nonpositive radii.

- [ ] Write the failing runner test:

```python
import sys, pytest
from antigenify_surface.preparation.runner import run_checked

def test_failed_provider_is_not_accepted(tmp_path):
    with pytest.raises(RuntimeError,match='exit=7'):
        run_checked([sys.executable,'-c','raise SystemExit(7)'],tmp_path)
```

- [ ] Run `python -m pytest tests/test_runner.py -q`; expect missing module.
- [ ] Implement safe argv invocation, bounded timeout, captured logs, explicit output-file validation in callers, and no shell interpolation:

```python
result = subprocess.run(argv,cwd=cwd,text=True,capture_output=True,timeout=timeout)
if result.returncode:
    raise RuntimeError(f'provider exit={result.returncode}: {result.stderr[-2000:]}')
return result.stdout
```

- [ ] Freeze proposed preparation settings in JSON: SES probe 1.4 Å, density 3 vertices/Å²; protonation pH 7.4; APBS temperature 298.15 K, solute dielectric 2, solvent dielectric 78.54, monovalent salt 0.15 M; store radii/charge parameterization names and file hashes. These are reproducibility defaults, not optimized vaccine parameters. Execute MSMS, PDB2PQR/APBS, OpenBabel and MDTraj on one locally available eligible prepared structure; inspect actual versions/help and pin tested versions and command arguments in a separate preparation lock. No invented binary version claims. Use Linux execution if Mac binary compatibility fails; do not silently substitute a different surface definition.
- [ ] Record real command lines, platform, binary hashes, runtime, parameter files, output counts, preparation changes, and licenses. Verify MSMS redistribution terms; keep it an external tool rather than copying its binary into the project. The provider integration test must fail when explicitly requested and a provider is unavailable, rather than pass through a skip. Unit tests can run without providers.
- [ ] Pass this provider gate only when the real structure produces the raw SES mesh, potential grid, SASA output and mapped residue identities required for all four families. Tasks 7–8 implement and verify the derived numerical descriptors; Task 5 is a manual provider-output probe, not a dependency on their future code. If tools or suitable structure inputs are unavailable, report the exact blocker and stop production-data tasks; Tasks 1–4 remain an independently testable GAT deliverable. Commit runner/config/docs/evidence with `git commit -m "feat: establish reproducible descriptor provider gate"`.

## Task 6: Prepared chemistry and upstream feature compatibility

**Files:** Create `src/antigenify_surface/preparation/{chemistry,legacy_features}.py`, `tests/test_legacy_features.py`, `tests/integration/test_chemistry.py`; update `schema.py` and `docs/preparation.md`.

**Interfaces:** `prepare_structure(pdb: Path, work: Path, config: dict) -> PreparedAtoms`; `legacy_features(mol2: Path, atoms: PreparedAtoms) -> tuple[ndarray,dict]` returns the original 59 ordered features (degree is added by Task 9) and schema; `stable_atom_id(chain: str, residue: int, insertion: str, name: str) -> str`.

- [ ] Write this regression test before adaptation:

```python
from antigenify_surface.preparation.chemistry import stable_atom_id

def test_identity_keeps_chain_and_insertion_code():
    assert stable_atom_id('A',10,'','CA') != stable_atom_id('B',10,'','CA')
    assert stable_atom_id('A',10,'A','CA') != stable_atom_id('A',10,'','CA')
```

- [ ] Run `python -m pytest tests/test_legacy_features.py -q`; expect missing module.
- [ ] Implement stable IDs with JSON tuple encoding, not ambiguous string concatenation. Choose highest-occupancy alternate location, tie-break blank then lexicographic label; document dropped alternates. Reject unsupported residues/elements for this first compatibility schema. Record added hydrogens; reject unrequested heavy-atom additions or dropped protein atoms. If provider renumbers atoms, map via preserved chain/residue/name fields and fail ambiguous matches rather than use array order.

```python
def stable_atom_id(chain,residue,insertion,name):
    return json.dumps([chain,int(residue),insertion,name],separators=(',',':'))
```

- [ ] Adapt the exact residue/element/hybridization tables, feature ordering and chemistry extraction from pinned `featurize_protein.py`; emit a named list of all 59 channels and append degree as channel 59 in `feature_schema()`. Extract constants as data with attribution, including upstream unusual residue encodings; do not silently correct them. Generate a comparison table for any consciously corrected entry before changing it. Replace the compiled Linux distance extension with SciPy distances; retain radial-bin boundaries and count normalization.
- [ ] Run the upstream extractor and adapted extractor on the same pilot MOL2, compare columns individually, converting upstream nm² SASA to Å² by factor 100. Preserve upstream hydrogen-area aggregation, while also exporting strict per-atom heavy-atom SASA as its own descriptor (Task 8). Record both definitions. Declare all duplicate hydrophobic/SASA channels by name for Task 4.
- [ ] Save the numeric regression result, run unit and real-chemistry tests, commit `feat: preserve GrASP chemistry features with stable atom mapping`.

## Task 7: Mesh geometry and surface potential

**Files:** Create `src/antigenify_surface/descriptors/{__init__,mesh,potential}.py`, `tests/test_surface_math.py`.

**Interfaces:** `mesh_descriptors(vertices: ndarray[V,3], faces: ndarray[F,3]) -> tuple[ndarray[V,2],ndarray[V]]` returns mean/Gaussian curvature and barycentric vertex areas. `sample_dx(path: Path, points: ndarray[V,3]) -> ndarray[V]`; `map_vertices(values: ndarray[V,D], areas: ndarray[V], owner: ndarray[V], n_atoms: int) -> tuple[ndarray[N,D],ndarray[N,D]]` returns values and bool validity.

- [ ] Write a failing aggregation test:

```python
import numpy as np
from antigenify_surface.descriptors.mesh import map_vertices

def test_surface_mapping_weights_area_and_marks_missing():
    x,valid = map_vertices(np.array([[2.],[8.]]),np.array([2.,1.]),np.array([0,0]),2)
    np.testing.assert_allclose(x[0], [4.])
    assert valid[0,0] and not valid[1,0]
```

- [ ] Run `python -m pytest tests/test_surface_math.py -q`; expect missing module.
- [ ] Implement triangulated-surface curvature using cotangent Laplacian and angle deficit. Require finite nondegenerate triangles, manifold closed surfaces, consistent outward orientation, and positive areas. For vertex i use barycentric area A_i; Gaussian curvature `(2*pi - sum incident angles)/A_i`; mean-curvature vector `sum_j (cot(alpha)+cot(beta))*(v_i-v_j)/(2*A_i)`; signed mean curvature is half its dot product with outward unit vertex normal. Add a generated refined-sphere test approaching H=1/R, K=1/R² and total Gaussian curvature 4π, with convergence checked across two mesh resolutions instead of exact coarse-mesh values.
- [ ] Parse OpenDX grid counts/origin/delta and scalar values. Support nonsingular 3x3 grid basis, map world points using its inverse, and use trilinear interpolation; reject points outside grid bounds and malformed value counts. Test an analytic affine field `phi(x,y,z)=x+2*y-3*z` on a written 2x2x2 DX fixture; interpolation must match within 1e-6.
- [ ] Use MSMS owner indices mapped through the explicit input-sphere/heavy-atom ID table; hydrogen-owned vertices are assigned through the hydrogen-parent mapping. Area aggregation core:

```python
sums = np.zeros((n_atoms,values.shape[1]))
weights = np.zeros(n_atoms)
np.add.at(sums,owner,values*areas[:,None])
np.add.at(weights,owner,areas)
valid = np.broadcast_to(weights[:,None]>0,sums.shape).copy()
out = np.divide(sums,weights[:,None],out=np.zeros_like(sums),where=weights[:,None]>0)
return out,valid
```

- [ ] Run mathematical tests plus real mesh/DX parse against provider outputs. Commit `feat: map surface curvature and potential to atoms`.

## Task 8: SASA, hydropathy, complete descriptor bundle and caching

**Files:** Create `src/antigenify_surface/descriptors/{sasa,bundle}.py`, `tests/test_descriptor_bundle.py`; update `configs/preparation.json`.

**Interfaces:** `hydropathy(resnames: list[str]) -> ndarray[N]`; `compute_descriptors(atoms: PreparedAtoms, work: Path, config: dict) -> tuple[ndarray[N,5],ndarray[N,5],dict]`; `cache_key(inputs: dict[str,str], config: dict, versions: dict) -> str`. Inputs hashes include all structural, radii, charge and topology files.

- [ ] Write this failing test:

```python
from antigenify_surface.descriptors.bundle import cache_key

def test_cache_includes_scientific_settings():
    a=cache_key({'pdb':'a'},{'probe':1.4},{'mesh':'v1'})
    b=cache_key({'pdb':'a'},{'probe':1.5},{'mesh':'v1'})
    c=cache_key({'pdb':'a'},{'probe':1.4},{'mesh':'v2'})
    assert len({a,b,c}) == 3
```

- [ ] Run `python -m pytest tests/test_descriptor_bundle.py -q`; expect missing module.
- [ ] Use MDTraj Shrake–Rupley with explicit probe 0.14 nm, explicit radii mapping and sphere-point count 960 saved in provenance. Convert areas to Å². Keep strict heavy-atom area for the new SASA descriptor; the legacy column includes bonded hydrogen area. Add a single-sphere analytic test `4*pi*(radius+probe)**2` within declared discretization tolerance and atom-order mapping test. Fail unknown radii.
- [ ] Store this exact Kyte–Doolittle table in versioned config and cite its original scale in docs: ILE 4.5, VAL 4.2, LEU 3.8, PHE 2.8, CYS 2.5, MET 1.9, ALA 1.8, GLY -0.4, THR -0.7, SER -0.8, TRP -0.9, TYR -1.3, PRO -1.6, HIS -3.2, GLU -3.5, GLN -3.5, ASP -3.5, ASN -3.5, LYS -3.9, ARG -4.5. Reject unsupported residue names; map protonation variants only through the explicit prepared-structure mapping.
- [ ] Assemble targets in fixed H/K/potential/SASA/hydropathy order. Require at least one valid surface target in every family for each primary graph. Preserve partial atom masks; invalid slots use zero plus validity false. Hash canonical configuration and versions:

```python
payload=json.dumps({'inputs':inputs,'config':config,'versions':versions},sort_keys=True,separators=(',',':'))
return hashlib.sha256(payload.encode()).hexdigest()
```

- [ ] Save arrays plus JSON atom-ID/provenance sidecar atomically; reject cache schema/hash mismatch. Test round trip, missing-family rejection and config invalidation. Run tests and commit `feat: prepare complete versioned surface descriptors`.

## Task 9: GrASP-compatible graph assembly

**Files:** Create `src/antigenify_surface/graph.py`, `tests/test_graph.py`.

**Interfaces:** `build_graph(atoms: PreparedAtoms, legacy: ndarray[N,59], descriptors: ndarray[N,5], valid: ndarray[N,5], bonds: dict[tuple[int,int],int], feature_hash: str, cutoff: float=5., sasa_threshold: float=.01) -> Data`. Bond category indices are 0 single, 1 double, 2 aromatic, 3 amide, 4 unknown/nonbonded, 5 self-loop. SASA threshold .01 Å² corresponds to 1e-4 nm²; surface selection uses the legacy heavy-plus-hydrogen area, whose index is obtained from schema.

- [ ] Write a failing edge test:

```python
import numpy as np
from antigenify_surface.graph import radius_edges

def test_radius_edges_are_bidirectional_without_self_loops():
    e=radius_edges(np.array([[0.,0.,0.],[4.,0.,0.],[10.,0.,0.]]),5.)
    assert {tuple(x) for x in e.T} == {(0,1),(1,0)}
```

- [ ] Run `python -m pytest tests/test_graph.py -q`; expect missing module.
- [ ] Implement additional public helper `radius_edges(xyz: ndarray[N,3], cutoff: float) -> ndarray[2,E]` using SciPy cKDTree pairs, excluding zero-distance pairs (reject coincident distinct atoms), sort pairs lexicographically and include reverses. Build seven channels and degree before selecting the one-hop surface neighborhood:

```python
pairs = sorted(cKDTree(xyz).query_pairs(cutoff))
directed = sorted(pairs+[(j,i) for i,j in pairs])
edge_index = np.asarray(directed,dtype=np.int64).reshape(-1,2).T
```

- [ ] Match GrASP edge feature `[1-distance/cutoff, bond_one_hot...]`; do not add self-loops here (GAT handles them). Concatenate degree, descriptors, validity, and zero corruption flags. Preserve all target/identity arrays when subsetting. Reject fewer than two retained nodes because upstream InstanceNorm requires a usable graph. Use missing-aware validation from Task 1.
- [ ] Add hand-checked boundary distance, surface-neighbor, degree-before-subgraph and atom remapping tests. Run graph/schema tests and commit `feat: assemble GrASP-compatible surface graphs`.

## Task 10: Corpus manifests, clustered splits and train-only normalization

**Files:** Create `src/antigenify_surface/data/{__init__,manifest,splits,normalization}.py`, `tests/test_data.py`, `docs/training.md`.

**Interfaces:** `validate_manifest(rows: list[dict]) -> None`; `assign_splits(rows: list[dict], seed: int=17) -> dict[str,str]`; `audit_splits(rows: list[dict], splits: dict, cross_hits: list[dict]) -> None`; `fit_normalizer(graphs: list[Data], schema: dict) -> dict`; `apply_normalizer(g: Data, stats: dict, schema: dict) -> Data`.

Manifest row fields: structure_id, accession, chain, sequence, canonical_protein_id, sequence_cluster, structure_hash, graph_path, source_url, access_date, license_note, preparation_hash. Dataset release and all membership are frozen before experiments. Use an eligible general protein pilot corpus after Task 5; no fixed dataset is presumed downloaded.

- [ ] Write this failing cluster test:

```python
from antigenify_surface.data.splits import assign_splits

def test_conformers_stay_together():
    rows=[{'structure_id':f's{i}', 'sequence_cluster':f'c{i//2}',
           'canonical_protein_id':f'p{i//2}'} for i in range(20)]
    splits=assign_splits(rows,17)
    assert all(splits[f's{i}']==splits[f's{i+1}'] for i in range(0,20,2))
```

- [ ] Run `python -m pytest tests/test_data.py -q`; expect missing module.
- [ ] Cluster sequences with a recorded MMseqs2 executable/version using minimum identity 0.30 and bidirectional coverage 0.80; freeze exact command and sequences. Union canonical-protein groups and cluster groups before assignment. Shuffle sorted connected groups with seed 17; assign floor(0.8*n) train, floor(0.1*n) validation, rest test; require at least ten groups for a benchmark. Audit cross-split alignments under the same criteria; merge connected groups and regenerate assignments if hits violate the threshold. Tiny fixtures are smoke tests only.
- [ ] Fit means/stds only on valid continuous training entries; categorical/binary fields are not standardized. Use std=1 for constant training fields and retain missing zeros after transform. Normalize y and its matching appended x descriptor channels with the same target statistics; upstream SASA uses its separate legacy-column statistics. Store both transformations explicitly. Reject an all-missing training target family. Store training membership/hash in stats. Test that adding an extreme validation graph cannot change stats.

```python
observed = values[valid]
mean = observed.mean()
std = observed.std(unbiased=False)
scale = std if std > 1e-8 else std.new_tensor(1.)
```

- [ ] Freeze manifests and source/access/license notes; run split, normalization, and leakage tests. Commit `feat: isolate training statistics and clustered evaluation data`.

## Task 11: Reproducible training and checkpoints

**Files:** Create `src/antigenify_surface/{training,checkpoint}.py`, `tests/test_training.py`; update `docs/training.md`.

**Interfaces:** `train_epoch(model: nn.Module, graphs: list[Data], optimizer: Optimizer, schema: dict, generator: torch.Generator) -> dict`; `save_checkpoint(path: Path, model: nn.Module, optimizer: Optimizer, state: dict) -> None`; `load_checkpoint(path: Path, model: nn.Module, optimizer: Optimizer|None=None) -> dict`; `fit(model: nn.Module, train_graphs: list[Data], val_graphs: list[Data], schema: dict, config: dict, output: Path) -> dict`.

- [ ] Write failing update test:

```python
import torch
from antigenify_surface.fixtures import toy_graph
from antigenify_surface.encoder import SurfaceEncoder
from antigenify_surface.schema import feature_schema
from antigenify_surface.training import train_epoch

def test_training_updates_weights():
    model=SurfaceEncoder({'hidden_dim':64,'group_layers':12,'GAT_heads':4})
    before=next(model.parameters()).detach().clone()
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    logs=train_epoch(model,[toy_graph()],opt,feature_schema(),torch.Generator().manual_seed(17))
    assert torch.isfinite(torch.tensor(logs['total']))
    assert not torch.equal(before,next(model.parameters()).detach())
```

- [ ] Run `python -m pytest tests/test_training.py -q`; expect import failure.
- [ ] Train with explicit graph-level loss averaging, no silent dropped graphs, finite loss/gradient checks, zero_grad/backward/step, and per-target loss logging. Use fixed corruption views for validation; no gradient and eval mode. Implement Adam/defaults from Global Constraints; early stopping selects the minimum validation primary loss, not test metrics.

```python
optimizer.zero_grad(set_to_none=True)
corrupt,tm,rm=mask_graph(clean,schema,generator)
out=model([corrupt])[0]
logs=surface_loss(out['descriptor_predictions'],out['reconstruction'],clean,tm,rm,schema)
if not torch.isfinite(logs['total']):
    raise RuntimeError(f'nonfinite loss: {clean.structure_id}')
logs['total'].backward()
optimizer.step()
```

- [ ] Save state_dicts, normalizer, feature schema/hash, dataset/split hashes, source commits, environment versions, run seed, RNG states, epoch, optimizer state, and best-score/early-stop state. Write temp file then atomic replace. Require exact schema/model config compatibility on load. Use trusted local checkpoint input only; do not execute arbitrary untrusted serialized objects.
- [ ] Test save/load inference equality, one-step CPU resume equivalence, explicit incompatible-schema failure and patience stopping. Run CPU smoke fit for two epochs on synthetic graphs; label it non-scientific. Commit `feat: train and checkpoint masked surface GAT reproducibly`.

## Task 12: Baselines, ablations, and scientific report

**Files:** Create `src/antigenify_surface/{baselines,evaluation}.py`, `configs/ablations.json`, `tests/test_evaluation.py`, `docs/evaluation.md`.

**Interfaces:** `regression_metrics(pred: ndarray, target: ndarray, mask: ndarray) -> dict`; `embedding_metrics(emb: ndarray) -> dict`; `cluster_bootstrap(values: dict[str,float], seed: int=17, draws: int=1000) -> tuple[float,float]`; `NodeMLP(input_dim: int, width: int, output_dim: int=5)`; `make_baseline(kind: str, input_dim: int, parameter_budget: int) -> nn.Module`.

- [ ] Write metric test:

```python
import numpy as np
from antigenify_surface.evaluation import regression_metrics

def test_invalid_targets_do_not_affect_metrics():
    p=np.array([[1.],[100.]])
    y=np.array([[2.],[0.]])
    result=regression_metrics(p,y,np.array([[True],[False]]))
    assert result['mae'][0] == 1.
    assert result['rmse'][0] == 1.
```

- [ ] Run `python -m pytest tests/test_evaluation.py -q`; expect missing module.
- [ ] Implement MAE/RMSE in physical target units by inverse transform before metrics. Report correlations as null with reason for constant/fewer-than-two targets. Report valid counts. Effective rank uses entropy of normalized nonnegative singular values; report zero rank for all-zero centered embeddings rather than NaN. Bootstrap at cluster level, not atom level.

```python
error=pred[:,j][active]-target[:,j][active]
mae=float(np.abs(error).mean())
rmse=float(np.sqrt(np.square(error).mean()))
```

- [ ] Implement baseline kinds `mean`, `node_mlp`, `chemical_mlp`. Mean uses training means only. NodeMLP uses no edges; choose the integer hidden width minimizing absolute parameter-budget difference, report actual counts, and require within 5% for the parameter-matched comparison. Chemical MLP excludes all geometry/radial/degree/descriptor channels and uses the declared schema chemical channels. The MLP predicts descriptor logits plus reconstruction for comparable training. For `mean`, evaluation bypasses optimization.
- [ ] Configure upstream-only input ablation; each family-removal ablation; projected mean+sum aggregation. Remove duplicates and leave validity/corruption semantics consistent. Keep common held-out targets and masks; record whether a family is removed from inputs only (the default) rather than removing its evaluation target. Fit every learned variant from scratch with identical splits, three seeds, and validation budget.
- [ ] Produce a report with cluster confidence intervals, seed variability, per-family errors, embedding collapse/stability metrics, full hyperparameters, preprocessing failures, and source-retention report. Descriptor-similarity retrieval is explicitly optional/exploratory; if run, define relevance using held-out descriptor profiles and label it accordingly. No claim of expression or immunogenicity improvement. Run metric unit tests and commit `feat: evaluate surface learning against controlled baselines`.

## Task 13: CLI and end-to-end acceptance

**Files:** Create `src/antigenify_surface/cli.py`, `tests/integration/test_cli.py`, `README.md`; update `pyproject.toml`, docs and reports.

**Interfaces:** `main(argv: list[str]|None=None) -> int`. Entry point `antigenify-surface = antigenify_surface.cli:main`. Subcommands: `audit`, `prepare`, `train`, `evaluate`, `export`. `prepare` consumes PDB plus config and emits arrays/graph with stable metadata. `train` requires manifest, split and normalizer hashes; `evaluate` restores a checkpoint and never refits transforms; `export` runs eval/no-grad and writes NPZ/JSON via Task 3.

- [ ] Write failing CLI contract test:

```python
from antigenify_surface.cli import main

def test_cli_audit_writes_machine_readable_result(tmp_path):
    assert main(['audit','--output',str(tmp_path/'audit.json')]) == 0
    assert (tmp_path/'audit.json').is_file()
```

- [ ] Run `python -m pytest tests/integration/test_cli.py -q`; expect import failure.
- [ ] Build argparse dispatch with required file arguments; never infer a dataset from unrelated user directories. Wire the exact preceding interfaces; commands return nonzero on failed validation/provider/hash/schema checks. Print output paths and concise reasons, preserve detailed per-structure logs on disk.

```python
parser=argparse.ArgumentParser(prog='antigenify-surface')
commands=parser.add_subparsers(dest='command',required=True)
audit=commands.add_parser('audit')
audit.add_argument('--output',type=Path,required=True)
```

Define train args `--manifest --splits --normalizer --config --output`; prepare args `--pdb --config --output`; evaluate/export args `--checkpoint --graph --output`. Evaluation of a full corpus also accepts `--manifest --splits` mutually exclusively with `--graph`.
- [ ] Document and run these real acceptance commands after provider/data gates pass:

```bash
python -m pytest tests -q
antigenify-surface audit --output reports/grasp-reuse.json
antigenify-surface prepare --pdb data/pilot/input.pdb --config configs/preparation.json --output data/pilot/prepared
antigenify-surface train --manifest data/pilot/manifest.json --splits data/pilot/splits.json --normalizer data/pilot/normalizer.json --config configs/gat.json --output runs/pilot
antigenify-surface evaluate --checkpoint runs/pilot/best.pt --manifest data/pilot/manifest.json --splits data/pilot/splits.json --output reports/pilot
antigenify-surface export --checkpoint runs/pilot/best.pt --graph data/pilot/prepared/graph.pt --output reports/pilot/fingerprint
```

`input.pdb`, manifest and split/stat files are the frozen artifacts from Tasks 5–10, not supplied files. Document generation via `assign_splits`, `fit_normalizer` and JSON serialization; the CLI train command validates their hashes. Set up `tests/integration/test_providers.py` to run real tools only with explicit `--run-providers` pytest option registered in `tests/conftest.py`; absence of this option skips external-tool tests and is reported. With it, missing tools fail.
- [ ] Recheck the SE(3) vendoring manifest against current files; confirm no changes. Generate final report distinguishing unit/synthetic acceptance from real-provider/real-data evidence. If corpus or compute is unavailable, deliver software with an explicit blocked scientific-run status; never mark scientific validation complete.
- [ ] Commit `feat: expose and verify GAT-first research workflow` with named files; inspect final diff and include test/provider evidence in handoff.

## Self-review and coverage map

| Spec requirement | Tasks |
|---|---|
| GAT-first scope and fixed epitope boundary | Global Constraints; 1–3; 13 |
| Attribution, ≥80% retention, operative architecture | 2, 13 |
| Original chemistry, stable identities, seven edges, surface graph | 5, 6, 9 |
| Four descriptor families, provenance, missingness and cache | 5, 7, 8 |
| Shapes, pooling, batch independence, invariance and export | 1, 3, 13 |
| Masked objective and duplicate-channel leakage prevention | 4, 6, 11 |
| Cluster splits, train-only statistics, corpus gate | 10 |
| Checkpoints, defaults, repeatability | 1, 11 |
| Baselines, ablations, uncertainty and failure reporting | 12, 13 |
| Diffusion interface without premature integration | 3, 13 |

Types/signatures have been checked across tasks. The plan intentionally exposes two execution gates: provider feasibility before scientific preparation, and a frozen eligible corpus before benchmark training. These are evidence requirements, not permission to silently substitute synthetic data. The named functions, data fields and test commands above form the execution contract; implementation may add private helpers while preserving it.

## Documentation consulted for proposed provider interfaces

- [MSMS command and output format](https://ccsb.scripps.edu/msms/documentation/): SES vertices/faces, sphere ownership and triangulation settings.
- [PDB2PQR APBS input generation](https://pdb2pqr.readthedocs.io/en/latest/_modules/pdb2pqr/inputgen.html): generated APBS input and potential-grid output.
- [APBS usage](https://apbs.readthedocs.io/en/nathan-issue_16/using/index.html): PQR-to-electrostatics workflow; verify installed-version syntax during Task 5.
- Pinned local GrASP model.py, GASP_dataset.py, featurize_protein.py, train.py and utils.py are the authoritative implementation reference for reuse and original feature semantics.

- [MDTraj Shrake–Rupley units and arguments](https://mdtraj.org/1.9.3/api/generated/mdtraj.shrake_rupley.html).
- [Biopython hydropathy scale source](https://github.com/biopython/biopython/blob/master/Bio/SeqUtils/ProtParamData.py).
