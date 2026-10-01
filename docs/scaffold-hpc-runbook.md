# M3a on the HPC cluster: operator runbook

For someone on a GPU node who did not write this code. It extends the "Running it"
section of `docs/scaffold.md` and does not repeat it: that file says what M3a is, this
one says how to get the real FrameDiff + ProteinMPNN + ESMFold path to run, what will
go wrong, and how to read what comes out.

## Status: read this first

Nothing in this runbook has been executed on a GPU. The development machine is an 8 GB
laptop with no CUDA. What is established, and what is not:

| Established (laptop, GPU-free test suite, fake adapters) | Not established (needs the cluster) |
|---|---|
| The driver, handoff manifest, report, and preflight logic behave as documented | `environment.yml` creates a working environment |
| The two-step handoff replays backbones faithfully | The vendored FrameDiff/openfold, on torch 2.x, imports and runs |
| Preflight turns missing paths and modules into findings | ESMFold loads and refolds |
| | Any scRMSD or yield number, and how long a run takes |

`environment.yml` is **derived and unvalidated**. The first `conda env create` on the
cluster is the validation run. When it works, or when you have to change something,
write down what changed in the header of `environment.yml`.

Where this runbook says "by reading the code" it means exactly that: a claim derived from
the source at the commit this file was written against, not something observed running.
Those claims are marked.

---

## 0. The ten-minute map

1. Create the environment (section 1), verify torch is a CUDA build (1.3).
2. Make sure the inputs are in place (section 2).
3. Run preflight on a GPU node (section 3). Fix every finding.
4. Run `step="backbones"`, then `step="designs"`, as two submissions (section 4).
5. Read `<out>/<patient>.run.json` (section 5).
6. Optionally arm the gated integration tests (section 6).

Section 7 lists the known traps in one place. Section 8 is for whoever maintains this.

---

## 1. Environment

### 1.1 Create it

From the repository root, on a node that can reach conda channels:

    conda env create -f environment.yml
    conda activate antigenify-scaffold
    pip install -e . --no-deps
    pip check

The order is deliberate (answers the `pip install -e .` note in `environment.yml`):

- `conda env create` first, because conda owns `torch`, `pytorch-cuda`, `numpy`,
  `openmm` and the rest of the native stack. The `pip:` block inside the file then
  adds fair-esm, deepspeed and friends on top.
- The project is installed last and with `--no-deps`. `environment.yml` already lists
  every dependency the project declares in `pyproject.toml` (`numpy`, `scipy`,
  `torch`, `torch-geometric`, `trimesh`, `rtree`, `pandas`, `biopython`), so there is
  nothing for pip to add, and `--no-deps` makes sure pip can never pull in a second
  `torch` from PyPI if a requirement ever fails to match.
- Without `pip install -e .` the package is not importable outside pytest (the test
  config adds `src` to the path itself; a driver script does not). Installing also
  makes the package version resolvable, which matters for section 7.2.
- `pip check` should print `No broken requirements found`. The `pip:` block is resolved
  by pip, not by conda's solver, so version conflicts between conda- and pip-installed
  packages only show up here.

### 1.2 Choose the CUDA build: `pytorch-cuda`

`environment.yml` ships with `pytorch-cuda=12.1`. **That is a guess about your cluster.**
Match it to the node:

    nvidia-smi

The header line `CUDA Version: NN.N` is the **maximum** the installed driver supports,
not what is installed. Pick the newest of `11.8`, `12.1`, `12.4` that is less than or
equal to it, and edit that one line of `environment.yml` before creating the
environment. (`vendor/se3_diffusion/se3.yml` has 11.6, for which no PyTorch 2.x build
exists, so it cannot be used as-is.)

Create the environment on a machine whose view of CUDA matches the compute nodes if you
can; a login node without a GPU is fine for `conda env create`, since nothing here
compiles CUDA code.

### 1.3 Verify that torch is a CUDA build (do this, every time)

This is the "runbook section 1" referred to in `environment.yml`.

The trap: a CPU-only torch installs without a single error and passes every module
check. Left alone, `esmfold_folder` quietly places ESMFold on the CPU, and FrameDiff's
sampler, which also chooses its device from `torch.cuda.is_available()`, runs on the CPU
too. Nothing fails; it is just unusably slow, or runs out of host memory.

Preflight now has a check for this, `torch-cuda`, which asks the torch installed in the
active environment whether `torch.cuda.is_available()`. It is distinct from the `gpu`
check, which asks the driver (`nvidia-smi -L`) whether the node has a device at all.
Read them together:

| `gpu` | `torch-cuda` | Meaning |
|---|---|---|
| passes | passes | Node has a device and torch reports it usable |
| fails | fails | Not a GPU allocation (or the device is masked): fix the node first |
| passes | fails | The node is fine; the torch wheel is CPU-only, does not match the driver, or `CUDA_VISIBLE_DEVICES` hides the card. Recreate the environment with the right `pytorch-cuda` line (1.2) |
| fails | passes | Unusual: `nvidia-smi` is absent or unreadable here while torch still sees a device; check the node's tooling |

A `torch-cuda` pass proves only that torch reports a usable device in that process. It
does not prove that kernels run on it (a build that omits the card's architecture still
reports available), that there is enough memory, or that deepspeed works. A
`torch-cuda` finding whose detail begins "could not determine" means the probe itself
raised (a broken CUDA runtime can), so the answer is unconfirmed rather than "no". The
manual checks below are still worth doing once, because they show the build string.

After activating the environment, check torch yourself:

    python -c "import torch; print(torch.__version__, '| built for CUDA', torch.version.cuda)"
    conda list '^pytorch'

- Good: a version like `2.4.1`, `built for CUDA 12.1`, and a `pytorch` build string
  containing `cuda12.1` (conda), not `cpu`.
- Bad: `built for CUDA None`, or a `+cpu` suffix, or a conda build string containing
  `cpu`. This can be diagnosed anywhere, including a login node. Fix by recreating the
  environment with the correct `pytorch-cuda` line (1.2); do not try to patch it in
  place with pip.

Then, **inside a GPU allocation**, confirm the card is actually usable:

    python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0))"

`True 1 <card name>` is what you want. `False` on a GPU node with a CUDA build means a
driver/toolkit mismatch (revisit 1.2) or a `CUDA_VISIBLE_DEVICES` that hides the card.
`False` on a login node is normal.

### 1.4 Import smoke test (also do this once)

Preflight confirms that 19 modules are findable; it locates them without importing
them, so it cannot tell that a module is findable but broken (a wrong version, a missing
shared library). Import the real chain once, which loads no weights and needs no GPU:

    python - <<'EOF'
    import sys
    sys.path.insert(0, "vendor/se3_diffusion")
    import torch, esm, deepspeed, einops, ml_collections, absl, openmm, pdbfixer, pydantic
    from simtk.openmm import app
    from experiments.inference_se3_diffusion import Sampler
    import esm.esmfold.v1.esmfold
    print("imports ok; torch", torch.__version__, "cuda", torch.version.cuda)
    EOF

Run it from the repository root. Whatever fails here is the first real finding about
`environment.yml`; see 1.6 before changing any pin.

### 1.5 A solve is not a run

`environment.yml`'s header says: "If a conda solve was done off-cluster, the runbook says
so; a solve is not a run." Here is what that means.

A dry-run solve (`conda env create -f environment.yml --dry-run`, if your conda supports
it; on a Mac set `CONDA_SUBDIR=linux-64` first) proves one thing: the version
constraints on the conda side can be satisfied together. It does **not** prove:

- that the `pip:` block resolves. Conda's solver does not resolve pip dependencies; the
  `fair-esm`, `omegaconf`, `hydra-core`, `GPUtil`, `tmtools`, `scikit-learn`, `wandb`,
  `ml-collections`, `deepspeed`, `pydantic`, `torch-geometric`, `trimesh` and `rtree`
  entries are only exercised for real at install time;
- that anything imports (section 1.4);
- that the vendored FrameDiff/openfold code, written against torch 1.13, runs on torch
  2.x (1.6);
- that the CUDA build matches the node's driver (1.2, 1.3);
- that FrameDiff produces backbones, that ESMFold loads, or that ProteinMPNN runs.

**No solve has been done for this file at the time of writing.** If one is done later,
record it in the header of `environment.yml` as a solve, not as validation. Until the
steps in sections 1.3 and 1.4 and the gated tests in section 6 have passed on a GPU
node, treat the environment as unvalidated.

### 1.6 The torch 1.13 bet, and what to do if it loses

`environment.yml` runs a stack pinned in 2022-23 against torch 1.13.1 (FrameDiff, the
vendored openfold, fair-esm's ESMFold, deepspeed 0.8.0) on `pytorch>=2.2,<2.6`. The
project itself needs Python >= 3.11 and torch >= 2.2, so the snapshot's own
`se3.yml` (Python 3.9, torch 1.13.1, numpy 1.22.4) cannot host it. This is the main
unvalidated bet in the file, and the header says: do **not** respond to a failure by
editing pins blindly. Procedure:

1. **Freeze the evidence before changing anything.** Keep the full traceback, `conda list
   --export > env-as-created.txt`, `pip freeze`, and `nvidia-smi`. Do the experiments in a
   clone, so the original stays as the record:

       conda create --name antigenify-scaffold-try --clone antigenify-scaffold

2. **Locate the failure by layer**, using 1.4 as the probe. The usual suspects, in the
   order they would fire:

   | Where it fails | Likely cause | Smallest thing to try |
   |---|---|---|
   | `conda env create` itself (solver conflict) | a `[chosen]` or `[se3]` pin that collides | the solver message names the packages; relax only those, one at a time. Tags in the file say which pins are inherited vs chosen |
   | `import deepspeed` | deepspeed 0.8.0 against torch 2.x | the snapshot uses deepspeed in exactly two places, `deepspeed.checkpointing.is_configured()` and `deepspeed.utils.is_initialized()` (`openfold/utils/checkpointing.py`, `openfold/model/primitives.py`). Any deepspeed that imports and has those two attributes is enough; try a newer wheel installed with `DS_BUILD_OPS=0` so no CUDA ops are compiled. Change `pydantic` with it if the new deepspeed wants pydantic 2. Not tried |
   | `import openmm`/`simtk` in the `Sampler` import chain | OpenMM release dropped the legacy `simtk` namespace | keep `openmm=8.0.0`; that pin exists for this reason |
   | `torch.load` rejecting a checkpoint | torch >= 2.6 flips `weights_only` to true | keep the `<2.6` ceiling |
   | numpy ABI errors at import | a package built against numpy 2 | keep `numpy<2` |
   | a runtime error inside `Sampler.sample`, openfold, or ESMFold's `infer_pdb` | genuine torch 2.x behaviour change in code written for 1.13 | go to step 3 |

3. **If the failure is in the vendored code's behaviour on torch 2.x**, the one remaining
   pin-level move is to step the torch ceiling down to the project's own floor,
   `pytorch=2.2` (with the `pytorch-cuda` that has a 2.2 build), the nearest version to
   1.13 that the project allows. Try that once, in the clone.

4. **If that fails too, stop.** There is no supported way to run the project in the
   Python 3.9 / torch 1.13 environment: the driver is a Python >= 3.11 package. Getting
   FrameDiff running on its native stack would mean a code change, for example running
   backbone generation as a subprocess in a separate `se3.yml` environment, and that is a
   design decision, not a pin edit. The snapshot under `vendor/` must stay unmodified.
   Report what failed, where, with the evidence from step 1.

5. Whatever you change, put the change and the reason in the header of
   `environment.yml`, and keep the `# import:` tags with their lines (8.2).

---

## 2. Stage the inputs

The real run needs five things on disk. Check them before spending a GPU allocation; the
preflight in section 3 checks all but the ESMFold cache.

| Input | Default location | Notes |
|---|---|---|
| Vendored SE(3)-diffusion snapshot | `vendor/se3_diffusion/` | Unmodified; provenance in `vendor/se3_diffusion.provenance.json`. Includes `openfold/` |
| FrameDiff weights | `vendor/se3_diffusion/weights/best_weights.pth` | About 70 MB. Override with `weights_path` |
| ProteinMPNN | `vendor/se3_diffusion/ProteinMPNN/` with `protein_mpnn_run.py` and `vanilla_model_weights/v_48_020.pt` | Override the directory with `mpnn_dir` |
| M2 pool export | anywhere; you pass `pool_path` | One JSON file per patient from the M2 neoantigen step |
| ESMFold weights | the torch hub cache (`cache_dir`) | **Not in the repository.** See 2.2 |

### 2.1 The weights are tracked, but `.gitignore` ignores them

The FrameDiff and ProteinMPNN weights are committed to the repository even though
`.gitignore` lists `*.pth` and `*.pt`. A normal `git clone` or checkout carries them.
Anything that copies the tree while honouring `.gitignore` will silently drop them (a
common `rsync` filter, some deployment tools, a "copy only untracked-clean files"
script). If preflight reports `framediff-weights` or `proteinmpnn` as missing on a node
where the checkout "looks complete", this is the first thing to suspect.

### 2.2 ESMFold's weights and the network trap

ESMFold is the only input that is not in the repository. fair-esm downloads it on first
use into `<hub dir>/checkpoints/`, and compute nodes frequently have no outbound
network. By reading fair-esm 2.0.0's source, loading `esm.pretrained.esmfold_v1()` fetches
three files (several GB in total; sizes not measured here):

    https://dl.fbaipublicfiles.com/fair-esm/models/esmfold_3B_v1.pt
    https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t36_3B_UR50D.pt
    https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t36_3B_UR50D-contact-regression.pt

(The ESM-2 files are needed because the ESMFold constructor builds its ESM-2 trunk
before the ESMFold state dict is loaded over it.)

**Which hub directory?** There are two writers of the process-global torch hub directory,
and they disagree:

- The driver's `cache_dir=` sets it for the **refolding** model, `esmfold_folder`.
- The vendored FrameDiff `Sampler` sets it from the snapshot's `config/inference.yaml`,
  `pt_hub_dir: ./.cache/torch/`, which is **relative to the process's working directory**.
  The driver does not override it, so `cache_dir` has no effect on the `backbones` step.
  And the `backbones` step does load ESMFold (the dead load; section 7.3), so it needs
  these files in `./.cache/torch/checkpoints/` too, or network access.

The simple way to make both agree: launch every submission from the same working
directory `$WORK`, and pass `cache_dir=$WORK/.cache/torch`. One staged cache then serves
both steps. Stage it from a node with network (a login node, usually) before submitting:

    mkdir -p "$WORK/.cache/torch/checkpoints" && cd "$WORK/.cache/torch/checkpoints"
    curl -fLO https://dl.fbaipublicfiles.com/fair-esm/models/esmfold_3B_v1.pt
    curl -fLO https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t36_3B_UR50D.pt
    curl -fLO https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t36_3B_UR50D-contact-regression.pt

Do not commit `$WORK/.cache`. If a job still tries to download, the file names it wants
differ from what is in `<cache>/checkpoints/`; compare them with the three above.

---

## 3. Preflight

Run it first, on the node type you will compute on (the GPU check is meaningless on a
login node):

    python - <<'EOF'
    from pathlib import Path
    from antigenify_surface.scaffold import run_preflight
    report = run_preflight(Path("path/to/P1.pool.json"))
    print(report.format())
    raise SystemExit(0 if report.ok else 1)
    EOF

The real driver runs the same probe by itself and refuses to start on any finding, so
this is for catching problems before queueing. Preflight never imports a heavy tool,
never installs or downloads anything, and never raises on a missing item.

### 3.1 Reading `.format()`

Ready:

    preflight: ready (26 checks passed)

With a pool given, a fully ready stack passes 26 checks: vendored snapshot, FrameDiff
weights, vendored openfold, ProteinMPNN (4), 19 Python modules, the driver-level GPU
check, the torch CUDA check (2), and the pool (1); 25 without a pool. The driver runs
preflight with the pool, so a driver run reports 26. These counts come from running the
probe against a fully staged stand-in snapshot. If checks are added later the numbers
move, so treat them as a sanity check and not a constant.

Not ready:

    preflight: NOT ready (2 problems, 24 checks passed)
    - <check>: <what is wrong>
        fix: <what to do>

One entry per problem, each with its own fix line. What each class means:

| Check | Meaning | Do |
|---|---|---|
| `vendored-snapshot` | `vendor/se3_diffusion/` is absent. Reported once; its weights, openfold and ProteinMPNN are not separately checked until it exists | Restage the unmodified snapshot (2.1) |
| `framediff-weights` | `best_weights.pth` missing, or a directory where a file is expected | 2.1; or pass `weights_path` |
| `vendored-openfold` | `vendor/se3_diffusion/openfold/` missing | Restage the snapshot. It is vendored, not installed (4.3) |
| `proteinmpnn` | The directory, `protein_mpnn_run.py`, or `vanilla_model_weights/v_48_020.pt` is missing; all missing files are named in one entry | Restage, or pass `mpnn_dir` |
| `python-module:<name>` | A module is not findable in the active environment | Activate `antigenify-scaffold`; if you did, the environment is incomplete, so recreate it rather than `pip install` ad hoc |
| `gpu` | `nvidia-smi -L` lists no device, or `CUDA_VISIBLE_DEVICES` is empty or `-1` | Run inside a GPU allocation |
| `torch-cuda` | `torch.cuda.is_available()` is False (CPU-only wheel, driver mismatch, or a masked device), or the probe raised and the answer is unconfirmed | Read it together with `gpu` (1.3); recreate the environment with the right `pytorch-cuda` line (1.2) |
| `epitope-pool` | The pool is missing, not a valid M2 export, or has no epitopes | Re-export it from M2 for this patient |

### 3.2 What preflight cannot tell you

- **Whether a findable module imports.** Modules are located with `find_spec`, not
  imported, so a module that is present but broken (wrong version, missing shared
  library, an API mismatch) passes. The one named risk is `pydantic`, which is
  deliberately not probed: nothing in the snapshot or `esm` imports it directly, deepspeed
  0.8.0 pulls it in, and the real danger is pydantic 2 against deepspeed's 1.x API,
  which no presence check can see. The 1.4 smoke test does.
- **Whether CUDA kernels actually run.** `torch-cuda` confirms torch reports a device,
  not that its kernels work on it, that it has enough memory, or that the other tools
  cope with it.
- **A hidden or non-existent device index.** `nvidia-smi -L` ignores
  `CUDA_VISIBLE_DEVICES`, so a mask naming a device that does not exist still reads as
  "GPU visible" (only the empty and `-1` masks are honoured).
- **ESMFold's cache** (2.2) and anything about the weights' contents.

---

## 4. Running it

There is no command-line entry point; you call `run_driver` from Python. Save something
like the following as `run_m3a.py` in your `$WORK` directory. Nothing here is a guess
about parameter names: they are `run_driver`'s own.

    # run_m3a.py   usage: python run_m3a.py backbones | designs | all
    import os
    import sys
    from pathlib import Path

    from antigenify_surface.scaffold import load_config, run_driver
    from antigenify_surface.scaffold.driver import format_run_report
    from antigenify_surface.scaffold.vendored import DEFAULT_WEIGHTS, PROTEINMPNN_ROOT

    step = sys.argv[1]
    work = Path.cwd()
    repo = Path(os.environ["REPO"])
    weights = DEFAULT_WEIGHTS
    mpnn_weights = PROTEINMPNN_ROOT / "vanilla_model_weights" / "v_48_020.pt"

    report = run_driver(
        pool_path=Path(os.environ["POOL"]),
        out_dir=work / "out",
        config=load_config(repo / "configs" / "scaffold.json"),
        paths={"framediff_weights": weights, "proteinmpnn_weights": mpnn_weights},
        versions={
            "framediff_weights": "vendored-best_weights",
            "proteinmpnn_weights": "v_48_020",
        },
        adapters="real",
        step=step,
        weights_path=weights,
        cache_dir=work / ".cache" / "torch",
        gpu_id=0,
        mpnn_timeout=900,
    )
    print(format_run_report(report))

Parameters, in the terms that matter to an operator:

| Parameter | Use |
|---|---|
| `adapters` | `"real"` here. `"fake"` runs synthetic stand-ins and says nothing about the real stack; its report is stamped as fake |
| `step` | `"backbones"`, `"designs"`, or `"all"` (4.1, 4.2) |
| `paths`, `versions` | Name the files to hash into provenance. Required for `backbones` and `all`; not needed for `designs`, which reuses the backbones step's record after re-hashing every file it pins |
| `weights_path`, `mpnn_dir` | Override the vendored defaults |
| `cache_dir` | Torch hub cache for the refolding model (2.2) |
| `gpu_id` | Set it explicitly. Under a scheduler that gives you one visible device, `0`. If left unset, FrameDiff's sampler picks a card with GPUtil, which reads `nvidia-smi` and does not respect `CUDA_VISIBLE_DEVICES`, so it can name a device your process cannot see |
| `num_t` | FrameDiff diffusion timesteps, default 500. It changes the backbones materially, so it is recorded in the manifest and report. The designs step takes the manifest's value and refuses a contradicting one |
| `mpnn_timeout` | Seconds per ProteinMPNN subprocess. The only enforced timeout (7.1). Default `None` means no limit |
| `step_deadline`, `run_deadline` | Budgets checked at step boundaries only (7.1) |
| `skip_preflight` | Skips every preflight check (4.4) |
| `allow_code_version_mismatch` | Lets the designs step accept a manifest written by different code (7.2) |

One patient per invocation. Both steps of a patient must use the same pool file, the same
config, and the same `out_dir`; the designs step refuses a manifest whose pool hash or
config differ.

### 4.1 The two-submission workflow (this is the separate-process workaround)

Submit the steps as two separate jobs, in this order:

    cd "$WORK" && REPO=... POOL=... python run_m3a.py backbones     # job 1
    cd "$WORK" && REPO=... POOL=... python run_m3a.py designs       # job 2, after job 1 finishes

What and why:

- FrameDiff's vendored `Sampler.__init__` unconditionally loads its own ESMFold model
  (`experiments/inference_se3_diffusion.py` line 125), although M3a never calls the
  self-consistency loop that would use it. On a tight single GPU, that dead model would
  sit in memory next to the ESMFold that `esmfold_folder` loads for the real refold.
- `step="backbones"` builds only the backbone generator, writes a
  `scaffold-backbones-v2` manifest plus the backbone PDBs, and builds no designer and no
  folder. `step="designs"` replays that manifest and never constructs a `Sampler`.
  Run as separate processes, the process that refolds never contained one.
- **Be accurate about what this buys.** It does not remove the dead load. The `backbones`
  job still loads an unused ESMFold (and needs its weights: 2.2). It only stops the dead
  model and the real one from coexisting in one process. Removing the load itself would
  need modifying the snapshot, which this project does not do, or stubbing
  `esm.pretrained.esmfold_v1` around the `Sampler` construction, which has to be
  validated on a GPU node.

Outputs:

    out/backbones/<patient>.backbones.json      the handoff manifest (job 1)
    out/backbones/<patient>/<backbone_id>.pdb   the backbones it lists
    out/<patient>.backbones-run.json            run report of job 1
    out/<patient>.designs.json                  every design, accepted or not (job 2)
    out/pdb/<patient>/                          the backbones scRMSD was measured against
    out/<patient>.run.json                      run report of job 2

The manifest records backbone hashes, the config, the pool hash, `num_t`, the adapter
mode (`fake` or `real`), the frozen provenance, and a `code_version` (7.2). The designs
step re-hashes every backbone and every pinned input before using them, and refuses on
any mismatch.

The adapter mode is checked in both directions with no override: a `designs` step run
with `adapters="real"` refuses a manifest written by `adapters="fake"` (synthetic
backbones would otherwise be scored by a real ProteinMPNN and ESMFold run and reported
as real), and the reverse. The case to watch for is a smoke-test manifest left in
`out/` while the real `backbones` job fails or is skipped, for instance under a SLURM
`afterany` dependency. The refusal tells you to re-run the `backbones` step with the same
adapters. The manifest schema is `scaffold-backbones-v2`: a manifest from the previous
version (which has no adapter mode) is refused as a schema mismatch, and the fix is the
same re-run.

### 4.2 Single process (`step="all"`)

`python run_m3a.py all` does the whole funnel in one process. The driver builds the
designer first (it loads no model, only checks paths, so a mis-staged ProteinMPNN fails in
a second), generates the backbones, drops the generator, and only then builds the
folder, so the two ESMFold models are not resident together by construction. That the
dropped model's GPU memory is actually released has not been confirmed on a GPU. If the
card is tight or you see out-of-memory at the refold, fall back to the two-submission
workflow in 4.1.

### 4.3 Designs-only processes and the vendored `openfold`

This answers "See the runbook for what this means for a designs-only process" in
`environment.yml`.

`openfold` is deliberately not installed. The snapshot ships its own copy at
`vendor/se3_diffusion/openfold/`, and `environment.yml` must not gain an `openfold`
entry: a second copy would shadow or diverge from the one the snapshot is pinned to.
Instead, `scaffold/vendored.py: ensure_importable` prepends the snapshot root to
`sys.path`.

fair-esm's ESMFold imports `openfold.*` at module scope (`esm/esmfold/v1/`), so
`esm.pretrained.esmfold_v1()` needs that path to be set. A `designs` process never
builds the backbone generator, which used to be the only caller of `ensure_importable`.
So `esmfold_folder` now calls it itself, immediately before `esmfold_v1()` and after
`esm` and `torch` have been imported. You do not need to set `PYTHONPATH` or create any
shim for this; do not add one.

What the code does, by reading it (the fix is covered by GPU-free tests that use a
stand-in `esm`, and has **not** been run against the real fair-esm or on a GPU):

- If fair-esm or torch is missing, it raises the same "install the 'scaffold' extra"
  error as before, without touching `sys.path`.
- If `vendor/se3_diffusion/` is absent, it raises the "vendored tool path not found"
  error from `vendored.require`, not a bare `ModuleNotFoundError`.
- If `esmfold_v1()` then fails on an `ImportError`, the snapshot root is removed from
  `sys.path` again (when this call added it) and a `RuntimeError` names the missing
  module and points back here.
- On success the snapshot root stays on `sys.path` for the life of the process, as it
  does after the backbone generator is built. The snapshot has top-level `data`,
  `model`, `config`, `analysis` and `experiments` packages, so in a process that goes on
  to import other things with those names, they can be shadowed. It is not removed after
  loading because a static trace of `esm/esmfold` found every `openfold` import at module
  scope, so none is expected later; that is a reading of fair-esm 2.0.0's source, not
  something observed on a GPU, and the path is left in place as cheap insurance.

If a `designs` job fails at the refold with `ModuleNotFoundError: No module named
'openfold'` or with the "ESMFold could not be loaded" error, check in this order: that
`vendor/se3_diffusion/openfold/` exists (preflight `vendored-openfold`, section 3); that
the failing module named in the message is one `environment.yml` provides (a missing
`deepspeed`, `ml_collections` or `absl` looks the same from outside; preflight now
probes all three, so a `designs` job that passed preflight is not missing them). If neither explains
it, report it: it would mean this fix is incomplete. The gated driver test (6) runs both steps in
one pytest process, where the path is already set by the backbones step, so it cannot
confirm the designs-only case on its own; the first real `designs` job is that check.

### 4.4 Preflight is whole-stack, even for `step="designs"`

With `adapters="real"`, the driver runs the full preflight regardless of step. A
designs-only job is therefore refused if the FrameDiff weights are not present, even though
it never loads them. Because the weights are tracked in the repository (2.1), a normal
checkout passes; the friction appears when the designs job runs from a partially staged
copy.

The escape hatch is `skip_preflight=True`, which skips **every** check, not only the
weights, including the module checks and the GPU check. Do it deliberately:

1. Run preflight standalone on the designs node (section 3).
2. Confirm the only findings are the ones you expect (`framediff-weights`, and
   `vendored-snapshot` consequences if you staged ProteinMPNN elsewhere).
3. Then add `skip_preflight=True` to the designs run only. The report records
   `preflight: {"ran": false, "skipped": true}`, so a skipped run is distinguishable
   from a fake run.

### 4.5 When a run fails

The driver does not swallow failures: it writes the same report with `"status": "failed"`
and the error, then re-raises, so the scheduler sees a non-zero exit. The timings of
steps that completed are in the report; the failed step is absent. If every refold fails
the driver raises `every refold failed ... this is an adapter or environment failure, not a
designability outcome`. That is deliberately not reported as 0 accepted: nothing was
folded, so nothing was learned about the backbones.

---

## 5. Reading the run report and the yield

The report is `out/<patient>.run.json` (schema `scaffold-run-v1`); `format_run_report`
prints a digest of it. Read it in this order.

### 5.1 First: is this a real, complete run?

- `adapters.mode`: `"real"`. A `"fake"` report is stamped `FAKE ADAPTERS - synthetic
  stand-ins, not a real run` and its numbers describe nothing real.
- `status`: `"ok"`. Otherwise read `error`.
- `adapters.step`: a `backbones` report has no yield (`yield: null`) by design.
- `preflight`: `ran: true, ok: true`, or `skipped: true` (4.4).
- `code_version`: **look at it** (7.2). `git_sha` should not be `"unknown"`.
- `deadlines.overran`: names a step that exceeded `step_deadline` (7.1).
- `refold_errors`: distinct refold failures with counts. A few failures on hard
  sequences and a folder failing on nearly everything look the same in the accepted
  count and different here.

### 5.2 The yield

    "yield":  {"designs_total": N, "designs_accepted": K, "acceptance_rate": K/N}
    "scrmsd": {"threshold": 2.0, "n_scored": ..., "n_unscored": ...,
               "n_at_or_below_threshold": ..., "min"/"p25"/"median"/"p75"/"max"/"mean"}
    "plddt":  {"n_scored", "min", "median", "max"}
    "ledger": {backbones_generated, sequences_designed, sequences_refolded,
               refold_failures, epitope_preservation_failures,
               self_consistency_passes, designs_accepted, ...}

A design is accepted when two things hold, and only these two:

1. Every fixed epitope residue is present verbatim at its assigned position.
2. ESMFold refolds the designed sequence onto its generating backbone within the scRMSD
   threshold (`config.scrmsd_threshold`, 2.0 in `configs/scaffold.json`).

So `acceptance_rate` is the fraction of designed sequences that are **structurally
self-consistent** and carry their epitope sequences: designable, as far as ESMFold's
agreement with FrameDiff's backbone goes. That is all it is.

**What it does not mean.** An accepted design is not evidence of expression, proteasomal
cleavage, MHC presentation, or immunogenicity, and a high acceptance rate is not
evidence of any of them either. FrameDiff generates the backbone with no knowledge of the
epitopes, so M3a also makes no claim that any epitope segment adopts a particular
structure. scRMSD measures whole-chain refolding agreement and says nothing about the
epitope segments in particular. Do not write any of these four properties into a
summary of a run, however good the number. (This is the same boundary as "What a passing
design does and does not mean" in `docs/scaffold.md`; keep the two in agreement.)

Reading the pieces without over-reading them:

- **scRMSD summary.** The distribution of whole-chain refolding agreement of each design
  against its own backbone. Lower is closer agreement. `n_at_or_below_threshold` counts
  scored designs under the threshold, and equals `ledger.self_consistency_passes`; it is
  not the accepted count, which also requires criterion 1. `n_unscored` is designs whose
  refold failed; they are counted apart and not folded into the distribution.
- **pLDDT.** Recorded and not interpreted: it is not part of acceptance, and nothing in M3a
  uses it. Do not rank or filter on it as though it were.
- **`epitope_preservation_failures`.** Should be exactly 0. ProteinMPNN is told which
  positions are fixed, and the driver checks the result. A non-zero value is a software
  fault in the immutability guarantee, not a low-yield outcome: stop and report it.
- **The funnel identity** `sequences_designed == sequences_refolded + refold_failures`
  always holds; if it does not, the report is corrupt.
- **Per-design detail** is in `out/<patient>.designs.json`, which holds every design with
  its `accepted` flag, not only the accepted ones.

What a number does and does not license:

- There is no baseline for what a "good" yield is, and the gated tests deliberately print
  the yield and do not assert on it. A two-sequence smoke run cannot establish a yield.
- Yields are comparable only between runs with the same config, the same `num_t`, the
  same threshold, and the same code. The report carries all of them.
- A low yield is ambiguous by itself. It can mean strict threshold, backbones that
  FrameDiff produced that are hard to design onto, or an adapter problem that stopped
  short of "every refold failed". Check `refold_errors` and the scRMSD distribution
  before concluding anything.

---

## 6. The gated integration tests: `RUN_SCAFFOLD=1`

Two tests exercise the real stack. Both skip unless `RUN_SCAFFOLD=1`:

    RUN_SCAFFOLD=1 python -m pytest \
      tests/integration/test_scaffold_pipeline.py \
      tests/integration/test_scaffold_driver.py -q -rs

- `test_scaffold_generation_with_the_real_vendored_stack` builds all three adapters in
  one process and runs a 1-backbone, 2-sequence smoke run. This is the single-process
  configuration of 4.2 and of the dead-ESMFold coexistence in 7.3; if it dies with
  out-of-memory on a small card, that is an environment finding, not a test bug.
- `test_the_driver_two_step_run_with_the_real_vendored_stack` runs `backbones` then
  `designs` through `run_driver`, in **one** pytest process (so it does not exercise the
  designs-only openfold path of 4.3).

Once armed, they **fail loudly and never skip**: a missing snapshot, weights, or
ProteinMPNN is a `pytest.fail`, an adapter that cannot be built is a `pytest.fail`
naming the cause, and any other exception is a plain test error. The skip is only the
"not armed" case. A green run with `RUN_SCAFFOLD=1` unset proves nothing about the real
stack; check that the summary says `passed`, not `skipped`.

Overrides: `ANTIGENIFY_FRAMEDIFF_WEIGHTS` points at a different FrameDiff weights file.
The ESMFold cache in these tests is a pytest temporary directory (`cache_dir=tmp_path /
"torch_hub"`), and the tests offer no way to point it at your staged
`$WORK/.cache/torch`. On a node without network access they will therefore fail at the
ESMFold load even though your staging is fine. That is a limitation of the tests, not of
the staging; run them on a node with outbound network, or treat the real driver run
(section 4) as the check.

What they assert are software guarantees only (the funnel ran, ProteinMPNN honoured
every fixed position, so no epitope was altered). They do not assert, and cannot
establish, a yield or anything biological.

---

## 7. Known traps, in one place

### 7.1 Only ProteinMPNN's timeout is enforced

- `mpnn_timeout` reaches a real `subprocess.run(timeout=...)` and does bound each
  ProteinMPNN call. On expiry only the direct child is killed; anything it spawned is
  left for the scheduler.
- `step_deadline` and `run_deadline` are **not** enforced timeouts. They are checked
  only at step boundaries, before entering the next step. They cannot interrupt a
  running step: the steps are in-process Python calls, signals fire only on the main
  thread and not while a native CUDA call holds the interpreter, and threads cannot be
  killed. The effect is that a run refuses to start work it has no time left to
  finish. A step that overruns as the last step of a run is recorded
  (`deadlines.overran`) and the run still reports `ok`.
- **The real bound on a run is your scheduler's walltime.** Size the job request with
  that in mind; do not read a deadline setting as a guarantee.
- `mpnn_timeout=None` (the default) means an unbounded ProteinMPNN call, left to the
  job walltime.

### 7.2 The code-version guard can be silently inert

The handoff manifest records `code_version` (package version and git commit) and the
designs step refuses a manifest written by different code, because a `git pull` between
the two submissions could change layout planning without changing the scaffold length.
The run report records the same `code_version`.

The guard does nothing if both sides record `unknown`. The git commit comes from running
`git rev-parse HEAD` in the repository root; it is `"unknown"` when the deployed tree has
no `.git` (a tarball or `rsync`ed copy), when `git` is not on the compute node's `PATH`,
or when git refuses the directory (the "dubious ownership" error on a shared
filesystem). The package version is always the constant `0.1.0` once installed (`unknown`
when not installed), so it does not distinguish commits; **the commit is what carries
the guard**. Then both steps record the same value and the guard compares equal no matter
what changed.

To avoid it:

- Deploy as a git checkout, not a copy.
- Make sure `git` is on `PATH` in the job (`module load git` or equivalent) and the
  directory is trusted (`git config --global --add safe.directory "$REPO"`).
- Check before submitting, and again in the report:

      git -C "$REPO" rev-parse HEAD
      python -c "import json,sys; print(json.load(open(sys.argv[1]))['code_version'])" out/<patient>.backbones-run.json

  `git_sha` must be a 40-character hash on both steps' reports. If it reads `unknown`,
  the guard is off for that run.

It identifies a commit, not a working tree: uncommitted edits between the two steps are
not caught. `allow_code_version_mismatch=True` overrides a refusal; use it only when you
know the code change is irrelevant to layout.

### 7.3 The dead ESMFold load in the FrameDiff sampler

Covered in 4.1 and 2.2; stated once more where it lives. The vendored
`Sampler.__init__` loads an ESMFold model that M3a never uses. The two-step workflow
keeps it from coexisting with the real one. It does not remove the load, its
first-run download needs network, and its hub directory is `./.cache/torch/` relative to
the process's working directory regardless of `cache_dir`.

### 7.4 CPU-only torch, whole-stack preflight, openfold in a designs process

See 1.3, 4.4 and 4.3. CPU-only torch is now reported by the `torch-cuda` preflight check
(1.3), though a run started with `skip_preflight=True` bypasses it. Whole-stack preflight
refuses a designs job on a partially staged copy (4.4). The openfold path is handled in
code (4.3) but not yet confirmed on a GPU.

---

## 8. Maintainer notes

### 8.1 How the se3 dependency set was derived (static import trace)

This answers "static import trace of the snapshot; see runbook" in `environment.yml`, so
that the set can be redone when the snapshot or the code that imports it changes.

The reasoning: `backbone.py` does `from experiments.inference_se3_diffusion import
Sampler`. Importing that executes every module-scope `import` reachable from it. So the
dependency set is the third-party names left after following all imports that resolve
inside the snapshot. Nothing is executed; it is an `ast` walk.

Trace 1, rooted at `experiments.inference_se3_diffusion` over `vendor/se3_diffusion/`:
follow `import X` and `from X import Y` (including relative imports, `from pkg import
submodule`, and the `__init__.py` of every parent package) whenever the name resolves to a
file under the snapshot; collect the rest, drop the standard library. The result at the
time of writing: `Bio, GPUtil, absl, biotite, esm, hydra, mdtraj, ml_collections,
numpy, omegaconf, openmm (plus the legacy simtk namespace), pandas, pdbfixer, scipy,
sklearn, tmtools, torch, tree, wandb`. The less obvious ones come from deep in the
graph: `mdtraj` and `tmtools` via `analysis/metrics.py`, `wandb` via
`experiments/train_se3_diffusion.py`, `sklearn` and `pandas` via
`data/pdb_data_loader.py`, `absl`/`openmm`/`pdbfixer` via
`openfold/np/relax/`.

Trace 2, because trace 1 stops at `esm`: ESMFold, inside fair-esm, imports `openfold.*`
at module scope, and with the snapshot on the path those resolve to the vendored copy.
The roots are the `openfold` modules named in `esm/esmfold/v1/*.py`
(`data.data_transforms`, `np.residue_constants`, `np.protein`, `utils.loss`,
`utils.feats`, `model.structure_module`, `model.triangular_attention`,
`model.triangular_multiplicative_update`). That adds `deepspeed` (module-scope import in
`openfold/model/primitives.py` and `openfold/utils/checkpointing.py`) and
`ml_collections`. fair-esm's own source also imports `einops` and `omegaconf`.

Two things the trace does not see and that were carried over from `se3.yml` instead:
`pydantic==1.10.4` (a deepspeed 0.8.0 requirement, not a direct import), and the
exact versions, which are the snapshot's own where they do not collide with the project.

To redo it, rerun the same walk against the snapshot and diff the third-party set
against the `# import:` tags in `environment.yml`. fair-esm's `esmfold` extra also lists
`pytorch-lightning`; nothing in `esm/esmfold` imports it, and it is deliberately absent.
To redo trace 2 against a newer fair-esm, grep `esm/esmfold/` for `openfold` imports and
use those as the roots.

### 8.2 The dependency set exists in two places

`environment.yml` is intended to become the single source of truth, and today it is not.
`preflight._REQUIRED_MODULES` is a hand-maintained copy of part of it, and the two can
drift apart silently. Every dependency line in `environment.yml` that provides an
importable module carries a `# import: <module>` tag to make the refactor (preflight
reading the file) mechanical. **That refactor has not been done.** Keep the tag and its
line together when editing either.

Current state, checked mechanically against the tags:

- Every one of the 19 modules preflight probes is provided by a line in
  `environment.yml`. `simtk` is the one with no tag of its own: it is the legacy namespace
  that the `openmm=8.0.0` line provides, and it is probed separately because it is a
  separate import (it is what breaks if OpenMM is upgraded past its compatibility shim).
- The reverse: modules tagged in the file but not probed by preflight are `pydantic`
  (deliberately; see 3.2), `torch`, `numpy`, `pandas` (omitted on purpose, the package
  hard-imports them; see the preflight docstring), and `pytest`, `trimesh`, `rtree`,
  `torch_geometric` (project and test dependencies).
- The absl / openmm / simtk / pdbfixer group looks unused because M3a never calls
  relaxation, but it is imported: `analysis/metrics.py` imports
  `openfold.np.relax.amber_minimize`, and `openfold/np/relax/__init__.py` imports every
  module in its directory. Do not drop it as dead weight.

### 8.3 Preflight's fresh-interpreter regression test

If the set of modules the `antigenify_surface` package hard-imports ever changes,
preflight's fresh-interpreter regression test
(`test_every_probed_module_can_be_reported_missing_by_the_real_defaults` in
`tests/test_scaffold_preflight.py`) fails with an import error; the rule for what to do
is in the module docstring of `src/antigenify_surface/scaffold/preflight.py`.
