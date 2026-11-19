# M3a on a Runpod GPU pod: operator runbook

For someone on a GPU pod who did not write this code. It extends the "Running it"
section of `docs/scaffold.md` and does not repeat it: that file says what M3a is, this
one says how to get the real FrameDiff + ProteinMPNN + ESMFold path to run on Runpod,
what will go wrong, and how to read what comes out.

(The filename still says "hpc" because `environment.yml`, the source and a test link to
it by that name. There is no cluster and no scheduler in this runbook.)

## Status: read this first

**The environment is unvalidated. Section 1.4's bare `import esm.esmfold.v1.esmfold`
still fails as the libraries ship; an in-repo repair for that one import exists (1.4
step 2) and has never been run on a pod.**
Two pod sessions are on record, on different hosts, and they are separate records:

- **2026-11-10, A40, EU-SE-1:** the dependency set was *import-checked* (tagged modules
  and the vendored openfold). Recorded in the `environment.yml` header.
- **2026-11-18, A40, CA-MTL-1:** the *final* `environment.yml` created an environment
  from scratch (exit 0), and then section 1.4's smoke test **failed** at
  `import esm.esmfold.v1.esmfold` (1.4). Recorded in the `environment.yml` header too,
  as its 2026-11-18 entry. Its evidence is committed under
  `docs/evidence/2026-11-18-a40/`.

The pipeline has not been run at all. By the rule in 1.5, the environment stays
unvalidated until sections 1.3 and 1.4 and the gated tests in section 6 have passed on a
GPU node. Section 1.4 has now been *tried* and did not pass; the section 6 tests have not
been run. The ESMFold weight files were downloaded to the volume on 2026-11-18 (2.2) but
never loaded, since the import in front of the loader fails.

**Provenance of every figure below.** The two runs differ in how checkable they are, and
that difference matters more than either figure.

- **2026-11-10 is unauditable.** No log, `conda list`, `pip freeze` or lock file was
  kept. Its figures (the 80 s pre-edit create, driver 595.91.07, torch 2.5.1.post303,
  the cu118 build string, the deepspeed sweep results) come from the `environment.yml`
  header, and the original output is gone.
- **2026-11-18 is auditable.** Its pod-side evidence is committed under
  `docs/evidence/2026-11-18-a40/`: `conda-list-export.txt` (196 conda packages),
  `pip-freeze.txt` (88 pip packages), `nvidia-smi.txt`, `torch-probe.txt`,
  `env-create.log` (carrying the `MAMBA_ENV_CREATE_EXIT=0 after 397s` line),
  `verify-env.log` (carrying the 1.4 traceback), `esmfold-fetch.log`,
  `miniforge-install.log`, `esmfold-cache-sha256.txt` and `repo-head.txt`. The artifacts
  were captured on 2026-11-19 by restarting the same pod, which still reported driver
  595.112.07, onto the same volume-resident environment.
- **Two 2026-11-18 figures are not from the pod at all** and are in no log: the A40
  prices and data-center availability come from a Runpod **catalog API read**, and the
  fair-esm version list from a **PyPI read** (1.4). Both were made from the operator's
  laptop and are point-in-time.

Neither run has been *reproduced*: each is one run on one host, so both remain
provisional. The difference is that the 2026-11-18 figures can now be checked against
committed artifacts, while the 2026-11-10 ones cannot be checked at all. A future pod
session should capture the same artifact set, so that a second run becomes comparable
rather than merely asserted.

Two different things have different evidence behind them. Do not let the first stand in
for the second.

| Recorded (provisional; 2026-11-18 rows have committed evidence, 2026-11-10 rows do not) | Not established |
|---|---|
| **Final `environment.yml` created an environment from scratch** (2026-11-18, A40, CA-MTL-1, driver 595.112.07): `mamba env create -f environment.yml` exited 0 in 397 s; resolved deepspeed 0.14.4, pydantic 1.10.27, setuptools 80.10.2 (displacing 84.2.1), fair-esm 2.0.0, torch-geometric 2.8.1. **A create success only**: the solve and installs completed; nothing is said about whether anything imports or runs [recorded 2026-11-18, A40 CA-MTL-1, logged] | **Section 1.4's smoke test passing.** It FAILED on 2026-11-18: `import esm.esmfold.v1.esmfold` raises (1.4) |
| **Dependency set import-checked on a Runpod A40** (2026-11-10): `mamba env create -f environment.yml` exited 0 in 80 s; torch resolved to 2.5.1.post303 with `torch.cuda.is_available() == True` and the A40 visible; all 26 tagged modules import, plus the vendored openfold (`get_checkpoint_fn()` resolves to `torch.utils.checkpoint`); the deepspeed version sweep (1.6); openfold's real LayerNorm and softmax ran at fp32 on the card. **"Tagged modules" does not include ESMFold's own module:** fair-esm's tag is `esm` (top level), and importing `esm` does not import `esm.esmfold.v1.esmfold`. On 2026-11-18 `import esm` succeeded in the same script where `import esm.esmfold.v1.esmfold` raised, and both runs used the same `python=3.11` and `fair-esm==2.0.0`, so the 2026-11-10 sweep cannot have reached that submodule either | **The pipeline.** The ESMFold weights were downloaded (2.2) but never loaded: the import in front of the loader fails (1.4). No fold, no diffusion and no design was run. |
| | The *create* question is closed by the first row (2026-11-18): the 80 s figure most likely described the pre-edit file, and 397 s is the figure for the current pins, on a different host. What remains open is everything after the create |
| Driver, handoff manifest, report and preflight logic behave as documented (GPU-free test suite, fake adapters, run on a laptop) | That FrameDiff, the vendored openfold and ESMFold *produce correct output* on torch 2.x (the "main unvalidated bet", 1.6) |
| The two-step handoff replays backbones faithfully (same GPU-free suite). `from experiments.inference_se3_diffusion import Sampler` did not itself raise on 2026-11-18 (the import only) [recorded 2026-11-18, A40 CA-MTL-1, logged] | `import esm.esmfold.v1.esmfold` succeeding. It raised on 2026-11-18 (a Python 3.11 / fair-esm 2.0.0 incompatibility, not a pin collision; 1.4). Also unrecorded: whether any later line of 1.4 passes, since the script stops at the first exception, and whether `Sampler.__init__` runs |
| | Any scRMSD or yield number. None exists anywhere in this repository. |
| | How long a backbones, designs or refold step takes, how much GPU memory it needs, and what a run costs. **No such measurement exists.** The only recorded durations are the environment creations: 80 s (2026-11-10, unlogged, the pre-edit file) and 397 s (2026-11-18, the current pins, logged in `docs/evidence/2026-11-18-a40/env-create.log`). |

The 2026-11-10 import-check record covers one A40 in EU-SE-1 with driver 595.91.07 (host
CUDA 13.2), started from the image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, and
is unlogged (above). The 2026-11-18 record covers one A40 in CA-MTL-1 with driver
595.112.07 (host CUDA 13.2), the same image, Miniforge with mamba 2.9.0, Python 3.11.18,
and the environment `antigenify-scaffold` built on a persistent network volume; its
evidence is committed under `docs/evidence/2026-11-18-a40/`. A different GPU, driver,
data center or image is not covered by either record.
The two are kept apart on purpose: they are different hosts.

How claims are marked in this runbook:

- **"by reading the code"** or **(derived)**: read from the source at the commit this file
  was written against, not observed running.
- **[recorded, A40, unlogged]**: stated in the `environment.yml` header as observed on
  the 2026-11-10 A40 run (EU-SE-1); no log of that run is committed, so provisional and
  not reproduced.
- **[recorded 2026-11-18, A40 CA-MTL-1, logged]**: observed on the pod session of
  2026-11-18 (CA-MTL-1), and **the evidence is committed**, under
  `docs/evidence/2026-11-18-a40/` (see its `README.md`): `conda list --export`,
  `pip freeze`, `nvidia-smi`, a torch probe, the four session logs, and sha256 sums of
  the ESMFold cache. So unlike the marker above, a reader CAN check these figures from
  this repository. Still a single unreproduced run on one host, and a different run from
  2026-11-10: never merge the two. (Both markers are defined here, after their first use
  in the table above.)
- **[Runpod, unverified here]**: a statement about how Runpod works that is not recorded
  anywhere in this repository. Confirm it against current Runpod documentation before
  relying on it.
- **TODO(runpod)**: a Runpod specific (console wording, price, availability) deliberately
  left blank because it could not be sourced. They are collected in 8.4.

---

## 0. The ten-minute map

1. Start a pod from the recorded image, with a persistent network volume (0.1).
2. Create the environment (section 1), verify torch is a CUDA build (1.3).
3. Make sure the inputs are in place (section 2).
4. Run preflight on the pod (section 3). Fix every finding.
5. Run `step="backbones"`, then `step="designs"`, one after the other (section 4).
6. Read `<out>/<patient>.run.json` (section 5), and copy `out/` off the pod before you
   terminate it (0.1).
7. Optionally arm the gated integration tests (section 6).

Section 7 lists the known traps in one place. Section 8 is for whoever maintains this.

### 0.1 The Runpod model, and what the operator does instead of "submit a job"

Runpod gives you a **pod**: a container with a GPU attached that you log into and run
commands in. There is no queue and no scheduler. [Runpod, unverified here]

- **Set these two variables first, in every shell.** The rest of this runbook uses `$WORK`
  (the persistent working directory) and `$REPO` (the repository checkout) in almost every
  command. They are **not** set for you. An unset `$WORK` expands to nothing, so
  `"$WORK/miniforge3"` becomes `/miniforge3` on the **ephemeral container disk** and is
  silently lost at the next stop — after you have paid GPU time to build it. An unset
  `$REPO` makes `git -C "$REPO" ...` (7.2) a silent no-op that still exits 0, so the
  code-version guard reads as passing while it is off. Export both before anything else,
  and re-export them in every new `tmux`/SSH shell (7.5):

      export WORK=/workspace               # the network-volume mount path on the 2026-11-18 pod
      export REPO="$WORK/Antigenify-SE3"   # the git checkout of 2.1 / 7.2

  On 2026-11-18 the volume mounted at `/workspace` [recorded 2026-11-18, A40 CA-MTL-1,
  logged]; confirm it on your pod. The trap is real, not theoretical: over a
  non-interactive SSH session `$WORK` and `$REPO` were both EMPTY, even though the pod had
  them set as container environment variables. The exports are load-bearing. (That
  empty-variable observation was made live and not saved, so unlike the mount path it has
  no committed artifact; 8.4.)
- **Start from a container image.** The one the dependency set was import-checked on is
  `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` [recorded, A40, unlogged]. That image carries
  its own torch (the tag says 2.8.0, above this project's `<2.6` ceiling; read from the
  tag, not inspected). The environment in section 1 is a separate conda environment; see
  trap 7.5.
- **Two kinds of disk.** The container disk is ephemeral; a **network volume** persists
  independently of any pod. Treat everything outside the volume as lost when the pod is
  stopped or terminated. [Runpod, unverified here; TODO(runpod): confirm exactly what
  survives stop versus terminate.] Put `$WORK` (the working
  directory of 2.2), the repository clone at `$REPO` (so the absolute paths of the pinned
  FrameDiff/ProteinMPNN weights that the `backbones` step records survive a pod stop; see
  4.1), the ESMFold cache, and `out/` on the volume.
- **Lifecycle: create, stop, resume, terminate.** A **stopped pod still bills for its
  disk**; only terminating it ends all charges. If you want nothing billing, terminate,
  after copying results off. [Runpod, unverified here; TODO(runpod): current disk rates.]
- **Billing is by the hour while the pod runs.** [Runpod, unverified here]
  The A40 price in a Runpod catalog read on 2026-11-18 was $0.59/hr on secure cloud
  (community $0.35/hr, serverless $1.22/hr) [Runpod catalog API read 2026-11-18, from the
  operator's laptop, not the pod, and NOT among the committed evidence; see the
  provenance note in Status]. Availability at that same read was LOW in CA-MTL-1 and MEDIUM in EU-SE-1;
  that is a point-in-time reading, not a standing fact, so re-read the catalog. An hourly
  price is not an M3a cost estimate: no run time has been measured, see 4.6.
- **Connecting.** SSH with your public key registered on the account, or the web
  terminal. TODO(runpod): exact console steps and wording. Use `nohup` (or `tmux`) for
  anything long, so a dropped connection does not kill the run. The 2026-11-18 image had
  **no `tmux`** (it had git 2.43.0, curl 8.5.0 and rsync 3.2.7) [recorded 2026-11-18, A40
  CA-MTL-1, but from an ad-hoc shell check that was NOT saved, so these four are the one
  part of the 2026-11-18 record with no committed artifact behind them], so plan on
  `nohup`, for example `nohup python run_m3a.py backbones
  > backbones.log 2>&1 &` (general shell practice, not exercised).
- **Getting files in.** Put the repository on the pod with `git clone`, not a bare copy
  (7.2 and 2.1 both depend on it). TODO(runpod): whether the pod can reach the repository
  host without credentials is not recorded. Recorded outbound access is the conda
  channels (2026-11-10) and `dl.fbaipublicfiles.com` (2026-11-18; see 2.2). The M2 pool JSON has to be transferred
  separately.
- **Getting files out.** `scp`/`rsync` over SSH, or Runpod's own transfer tooling.
  TODO(runpod): confirm the transfer command before the first real run. The files to
  keep are listed in 4.1.
- **What the operator does instead of "submit two jobs".** Run `python run_m3a.py
  backbones`, wait for it to exit, then run `python run_m3a.py designs`, in the same pod
  or any pod that sees the same `out/` directory (4.1). Because the driver exits non-zero
  on failure (4.5), chaining them with `&&` is a safe gate (derived, by reading the code).

---

## 1. Environment

### 1.1 Create it

The import-check run used Miniforge and mamba. The exact installer commands used were not
recorded, so the install below is the standard Miniforge procedure, **not** a replay of
what was run:

    # The 2026-11-18 pod was x86_64 and this installer URL worked there [recorded
    # 2026-11-18, A40 CA-MTL-1, logged]; check `uname -m` on yours first
    curl -fLO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash Miniforge3-Linux-x86_64.sh -b -p "$WORK/miniforge3"      # on the persistent volume
    . "$WORK/miniforge3/etc/profile.d/conda.sh"

Then, from the repository root:

    # mamba lives in miniforge3/bin, which sourcing conda.sh does NOT add to PATH -- it adds
    # only condabin (i.e. `conda`). Call mamba by absolute path, or it is command-not-found.
    "$WORK/miniforge3/bin/mamba" env create -f environment.yml   # 80 s was the PRE-EDIT pins; current pins: exit 0 in 397 s (Status)
    conda activate antigenify-scaffold
    pip install -e . --no-deps
    pip check

(On 2026-11-18 both of these ran on the final file and both succeeded:
`verify-env.log` in `docs/evidence/2026-11-18-a40/` carries `Successfully installed
antigenify-surface-0.1.0` and `No broken requirements found.`
[recorded 2026-11-18, A40 CA-MTL-1, logged]. **But note what that does and does not
mean:** `pip check` PASSED in the same run in which 1.4 FAILED. It checks declared
metadata consistency between installed distributions, so it can pass while a module
will not import at all. Never read a clean `pip check` as the environment being
importable — that is what 1.4 is for. The 2026-11-10 record also reported `pip check`
clean, but on the pre-edit file (status section), and did not say the project was
installed into it.)

The order is deliberate (answers the `pip install -e .` note in `environment.yml`):

- `mamba env create` first, because conda owns `pytorch`, `numpy`, `openmm` and the rest
  of the native stack. The `pip:` block inside the file then adds fair-esm, deepspeed and
  friends on top.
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

Putting Miniforge and the environment on the volume means a replaced pod does not pay
the solve again, and every pod uses the *same* environment. The create took 80 s on the
pre-edit pins [recorded, A40, unlogged] and 397 s on the current ones [recorded 2026-11-18,
A40 CA-MTL-1, logged], so there is some time to save, but the shared environment is the
main reason. Environment size on disk was not measured.

### 1.2 The CUDA build: `pytorch-cuda` does not choose it

The old advice here was to match `pytorch-cuda` to `nvidia-smi`. **That is withdrawn.**
Measured on the A40 run [recorded, A40, unlogged]:

- `pytorch-cuda=12.1` is an inert 7 kB metapackage. It does **not** select torch's CUDA
  build.
- The solver took `pytorch` from conda-forge as `2.5.1=cuda118_py311hb9b6578_303`, a
  CUDA 11.8 build (`torch.version.cuda` reported 11.8, not 12.1).
- It also pulled ~370 MB of CUDA 12.1 runtime libraries that nothing uses.
- It still works: a cu118 torch runs on any driver >= 11.8, and driver 595.91.07 is far
  above that. This is wasted space and a misleading pin, not a broken environment.

So: **do not edit `pytorch-cuda` expecting it to change the torch build.** What matters
for the recorded cu118 build is that the pod's driver supports at least CUDA 11.8:

    nvidia-smi

The header line `CUDA Version: NN.N` is the **maximum** the installed driver supports.
On Runpod the driver comes with the host machine, not with your image, so a different
datacenter or host may differ from the recorded one. TODO(runpod): which hosts and
datacenters have a driver >= 11.8 is not recorded.

Steering the build properly (a conda-forge build string such as `pytorch=*=cuda12*`, or
strict channel priority) is an **open item** left deliberately unchanged in
`environment.yml`: it changes which nodes the environment targets, and was not to be
decided from one A40. `vendor/se3_diffusion/se3.yml` has CUDA 11.6, for which no PyTorch
2.x build exists, so it cannot be used as-is.

### 1.3 Verify that torch is a CUDA build (every time)

This is the "runbook section 1" referred to in `environment.yml`. On the recorded A40
run this trap was recorded as **cleared**: `torch.cuda.is_available()` was `True` with the A40
visible. It is still the first thing to check on any new pod, host or image, because the
cause (a CPU-only build) installs without a single error.

The trap: a CPU-only torch passes every module check. Left alone, `esmfold_folder`
quietly places ESMFold on the CPU, and FrameDiff's sampler, which also chooses its
device from `torch.cuda.is_available()`, runs on the CPU too. Nothing fails; it is just
unusably slow, or runs out of host memory. (On Runpod you would be paying GPU rates for
CPU work.)

Preflight has a check for this, `torch-cuda`, which asks the torch installed in the
active environment whether `torch.cuda.is_available()`. It is distinct from the `gpu`
check, which asks the driver (`nvidia-smi -L`) whether the pod has a device at all.
Read them together:

| `gpu` | `torch-cuda` | Meaning |
|---|---|---|
| passes | passes | Pod has a device and torch reports it usable |
| fails | fails | Not a GPU pod (or the device is masked): fix the pod first |
| passes | fails | The pod is fine; the torch build is CPU-only, does not match the driver, `CUDA_VISIBLE_DEVICES` hides the card, or the wrong `python` is active (7.5). Recreate the environment (1.1) |
| fails | passes | Unusual: `nvidia-smi` is absent or unreadable here while torch still sees a device; check the pod's tooling |

A `torch-cuda` pass proves only that torch reports a usable device in that process. It
does not prove that kernels run on it (a build that omits the card's architecture still
reports available), that there is enough memory, or that deepspeed works. A
`torch-cuda` finding whose detail begins "could not determine" means the probe itself
raised (a broken CUDA runtime can), so the answer is unconfirmed rather than "no". The
manual checks below are still worth doing once, because they show the build string.

After activating the environment:

    which python        # must be inside the antigenify-scaffold environment (7.5)
    python -c "import torch; print(torch.__version__, '| built for CUDA', torch.version.cuda)"
    conda list '^pytorch'

- Good: `torch.version.cuda` is not `None`, the version is inside `>=2.2,<2.6`, and the
  conda `pytorch` build string contains `cuda` (the recorded run: `2.5.1.post303`, a
  `cuda118` build, `torch.version.cuda` 11.8). **`built for CUDA 11.8` is expected and
  fine**; it is not a mismatch with `pytorch-cuda=12.1` (1.2).
- Bad: `built for CUDA None`, or a `+cpu` suffix, or a conda build string containing
  `cpu`. Fix by recreating the environment; do not try to patch it in place with pip.

Then confirm the card is actually usable:

    python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0))"

`True 1 <card name>` is what you want (the recorded run saw the A40). `False` on a GPU
pod with a CUDA build means a driver mismatch or a `CUDA_VISIBLE_DEVICES` that hides the
card.

### 1.4 Import smoke test (also do this once per environment)

Preflight confirms that 19 modules are findable; it locates them without importing
them, so it cannot tell that a module is findable but broken. The 2026-11-10 import-check
run did import all 26 tagged modules and the vendored openfold [recorded, A40, unlogged].
This smoke test was **run on 2026-11-18 against the final `environment.yml` and FAILED**
[recorded 2026-11-18, A40 CA-MTL-1, logged]:

- `from experiments.inference_se3_diffusion import Sampler` did not itself raise. That is
  the import only; `Sampler.__init__` was not run.
- `import esm.esmfold.v1.esmfold` raised at `esm/esmfold/v1/trunk.py` line 35, on an
  `@dataclass`:

      ValueError: mutable default <class 'esm.esmfold.v1.trunk.StructureModuleConfig'>
      for field structure_module is not allowed: use default_factory

- Cause: fair-esm 2.0.0 declares a dataclass field whose default is an instance of
  another dataclass, and Python 3.11's `dataclasses` rejects that. It was tolerated on the
  older Python the library was written for. This is a **Python-version incompatibility**:
  not a pin collision, not CUDA, and not the torch 1.13-versus-2.x behaviour bet of 1.6.
- Consequence, by reading the code (not run): the real refold in `designs` imports this
  module, and `Sampler.__init__` in `backbones` loads ESMFold (7.3), so M3a cannot be
  expected to complete either step in this environment as it stands. Both of those call
  sites now call the in-repo repair first (1.4 step 2), but it has never been run against
  real fair-esm, so that conclusion is unchanged: no ESMFold import has succeeded on a
  pod, and no step of M3a has run. The torch ceiling does not bear on it (1.6, step 3
  note).
- **An upgrade is not available.** PyPI's version list for fair-esm, read 2026-11-18,
  ends at 2.0.0 (the full list is in the `environment.yml` 2026-11-18 entry), so the
  `==2.0.0` pin is already at the newest release and there is nothing to raise it to.
  No fix is recorded **on a pod**. Added 2026-11-18, after the failure above: the repo
  carries an in-repo repair for this one import
  (`antigenify_surface.scaffold.esm_compat.ensure_esmfold_importable`, run by step 2 of
  the script below and by both ESMFold call sites), which needs no pin change and edits
  nothing installed or vendored. It is verified only against a synthetic module of the
  same shape and **has never run against real fair-esm**, so nothing here records a
  successful ESMFold import. The version boundary was not mapped: the pattern was accepted on
  Python 3.9.6 and rejected on 3.11 and 3.13, but 3.10 was never tested, so do not read
  this as "3.10 would work".
- The script stops at its first exception, so the lines after the ESMFold import were not
  reached; their status is unrecorded.

Run this once per environment, from the repository root; it loads no weights. It has
**two steps, and step 1 is expected to fail** at its last import on these pins. Do not
stop there: step 1 is the libraries as they ship, and it is *not* what the pipeline does.

**Step 1 — the environment as the libraries ship it.** Everything up to the ESMFold line
should pass; the ESMFold line is expected to raise the `ValueError` quoted above.

    python - <<'EOF'
    import sys
    sys.path.insert(0, "vendor/se3_diffusion")
    import torch, esm, deepspeed, einops, ml_collections, absl, openmm, pdbfixer, pydantic
    import pkg_resources, mdtraj, wandb   # setuptools<81 exists for exactly these three
    from simtk.openmm import app
    from experiments.inference_se3_diffusion import Sampler
    import esm.esmfold.v1.esmfold
    print("imports ok; torch", torch.__version__, "cuda", torch.version.cuda)
    EOF

**Step 2 — the same import the way this code performs it.** Neither adapter does a bare
import: `esmfold_folder()` and `framediff_generator()` each call an in-repo repair,
`antigenify_surface.scaffold.esm_compat.ensure_esmfold_importable()`, immediately before
ESMFold is loaded (it retries that one import with the dataclasses hash check relaxed for
that package, and edits no installed and no vendored file). This step runs what they run:

    python - <<'EOF'
    import sys
    sys.path.insert(0, "vendor/se3_diffusion")   # the repair's import needs openfold
    from antigenify_surface.scaffold.esm_compat import ensure_esmfold_importable
    repaired = ensure_esmfold_importable()
    import esm.esmfold.v1.esmfold
    print("esmfold module imported; repair was applied:", repaired)
    EOF

It needs this repo installed into the environment (`pip install -e . --no-deps`, 1.1).
`repair was applied: True` means the flaw was hit and the retry got past it; `False`
means the import needed no repair on this machine, which would itself be new information.

**What a passing step 2 does and does not show.** It shows that *the module imports* —
nothing else. No weights were read, no model was constructed, nothing was folded, and
nothing about correctness follows. It does not make the environment validated: section
1.5's bar is unchanged and the section 6 gated tests remain the bar. The repair is
verified only against a synthetic module of the same shape
(`tests/test_scaffold_esm_compat.py`, GPU-free, off the pod) and **has never run against
real fair-esm**, so whatever step 2 prints is a new finding: record it with the output,
as 1.5's last bullet asks.

For 1.5's purposes, read 1.4 as passed when step 1 fails *only* at the ESMFold import and
step 2 prints its line. Anything else failing in either step is a new finding about
`environment.yml`; see 1.6 before changing any pin.

### 1.5 A solve is not a run, and an import check is not validation

The rule, which governs this whole runbook: a solve or an import check is recorded as
exactly that, never as validation. **Until the steps in sections 1.3 and 1.4 and the
gated tests in section 6 have passed on a GPU node, treat the environment as
unvalidated.** (`environment.yml`'s header now says the same: dependency set
import-checked, pipeline not validated, and to treat the environment as unvalidated
until they pass.)

At the time of writing two creations were attempted on A40s (not merely dry-run solves):
the 2026-11-10 one unlogged, the 2026-11-18 one logged under
`docs/evidence/2026-11-18-a40/`. The 2026-11-10 one (EU-SE-1) likely predates the final
file (status section). The 2026-11-18 one (CA-MTL-1) used the final file and exited 0 in 397 s, and
its 1.4 smoke test then **failed** (1.4). A create that exits 0 is a create success and
nothing more: the environment is *further* from this section's bar than before, because
the one import test run against the final file did not pass. Treat what follows as
provisional. What the 2026-11-10 run reported, and what remains open:

| Shown [recorded, A40, unlogged] | Still not shown |
|---|---|
| The conda and pip sides resolved together; `pip check` clean (for the pre-edit file). On the final file, 2026-11-18: `pip install -e . --no-deps` succeeded and `pip check` reported no broken requirements [recorded 2026-11-18, A40 CA-MTL-1, logged] | That a clean `pip check` means anything about importability — it does not. It passed on 2026-11-18 in the same run in which `import esm.esmfold.v1.esmfold` FAILED (1.4) |
| The cu118 torch sees the A40 | That any CUDA kernel in FrameDiff, ProteinMPNN or ESMFold runs correctly |
| deepspeed 0.14.4 imports on torch 2.5.1; openfold falls back to `torch.utils.checkpoint` | That vendored FrameDiff/openfold, written against torch 1.13, *behave* correctly on torch 2.x (1.6) |
| openfold's LayerNorm and softmax run at fp32 on the A40 | Memory use, speed, or that ESMFold loads and refolds |

Further limits on the claim:

- Each run covers one GPU model, driver, data center and image. A different pod is a new
  datum, and the 2026-11-18 run (CA-MTL-1, driver 595.112.07) is one: it is not a repeat
  of the 2026-11-10 run (EU-SE-1, driver 595.91.07) and the two are not merged here.
- The `setuptools<81` ceiling was installed *before* the import sweep, so the run shows
  80.10.2 works; it did not separately show that the newer setuptools (84.2.1, which the
  solver would otherwise pick) fails. Treat the ceiling as cheap insurance, not a
  measured breakage point (this is `environment.yml`'s own caveat).
- If you change `environment.yml` and re-create, that is a new run, not a repeat of the
  earlier one. Record it in the file's header (8.2), as import-checked or as a solve
  unless the 1.5 bar above is met. **Commit the evidence** (`conda list --export`,
  `pip freeze`, `nvidia-smi`, the create log), so the figures in this runbook stop being
  unauditable. This was done for the 2026-11-18 run — see
  `docs/evidence/2026-11-18-a40/` for the artifact set to copy — and should be done for
  every run after it. Capture it *before* stopping the pod; recovering it afterwards
  costs a restart.

### 1.6 The torch 1.13 bet, and what to do if it loses

`environment.yml` runs a stack pinned in 2022-23 against torch 1.13.1 (FrameDiff, the
vendored openfold, fair-esm's ESMFold) on `pytorch>=2.2,<2.6`. The project itself needs
Python >= 3.11 and torch >= 2.2, so the snapshot's own `se3.yml` (Python 3.9, torch
1.13.1, numpy 1.22.4) cannot host it. The *import* half of this bet was tested on the
2026-11-10 A40 run, where the tagged modules imported (deepspeed was the casualty, and is
resolved below); but on 2026-11-18 the ESMFold import failed for a reason unrelated to
the torch version (the first note below, and 1.4). The *behaviour*
half has not: no diffusion, fold or design was run. The header says: do **not** respond
to a failure by editing pins blindly. Procedure:

1. **Freeze the evidence before changing anything.** Keep the full traceback, `conda list
   --export > env-as-created.txt`, `pip freeze`, and `nvidia-smi`. Do the experiments in a
   clone, so the original stays as the record:

       conda create --name antigenify-scaffold-try --clone antigenify-scaffold

   (Cloning is standard conda and was not exercised in the import-check run. Copy the
   evidence off the pod before terminating it.)

2. **Locate the failure by layer**, using 1.4 as the probe.

   **Known failure this ladder does not cover.** The `import esm.esmfold.v1.esmfold`
   failure of 2026-11-18 (`ValueError: mutable default ... use default_factory`, 1.4) is
   caused by Python 3.11 against fair-esm 2.0.0's dataclass definition. The binding
   constraint is the Python version, which is required by `pyproject.toml`
   (`requires-python = ">=3.11"`) and pinned in `environment.yml`. Stepping the torch
   ceiling down (step 3) would not move it, so do not walk steps 2 and 3 for this failure
   expecting them to help. Raising the fair-esm pin is **not** an option either: 2.0.0 is
   the newest release on PyPI (read 2026-11-18, 1.4). What would fix it was not
   established on the pod; since 2026-11-18 the repo carries an in-repo repair for that
   one import (1.4 step 2), verified only against a synthetic stand-in and never run
   against real fair-esm, so treat it as untried here rather than as a fix.
   The vendored snapshot and `esm` must not be edited in place — and the repair honours
   that: it wraps a single import at runtime and writes to no file, so do **not** "fix"
   this by editing `site-packages` or the snapshot. Report it with the 1.4 traceback.

   The usual suspects otherwise, in the order they would fire:

   | Where it fails | Likely cause | Smallest thing to try |
   |---|---|---|
   | `mamba env create` itself (solver conflict) | a `[chosen]` or `[se3]` pin that collides | the solver message names the packages; relax only those, one at a time. Tags in the file say which pins are inherited vs chosen |
   | `import deepspeed` | deepspeed version against torch 2.5 | **Answered on the A40 [recorded, A40, unlogged].** Swept 0.10.3, 0.12.6, 0.13.1-0.13.5, 0.14.4, 0.15.4 and 0.16.5 against torch 2.5.1: `<= 0.13.5` fails with `ImportError: cannot import name 'log' from torch.distributed.elastic.agent.server.api` (removed in torch 2.5); `>= 0.14.4` imports cleanly, 0.14.4 being the earliest that does. The file pins `deepspeed==0.14.4`. The snapshot's `0.8.0` cannot work at all (`from torch._six import inf`; `torch._six` is gone in torch 2.0+). **Not tested:** any other torch version, so if step 3 steps torch down to 2.2, the deepspeed pin is unchecked against it |
   | `import openmm`/`simtk` in the `Sampler` import chain | OpenMM release dropped the legacy `simtk` namespace | keep `openmm=8.0.0`; that pin exists for this reason |
   | `import pkg_resources` (mdtraj, wandb) | newer setuptools no longer ships it | keep `setuptools<81` [recorded, A40, unlogged] |
   | `torch.load` rejecting a checkpoint | torch >= 2.6 flips `weights_only` to true | keep the `<2.6` ceiling |
   | numpy ABI errors at import | a package built against numpy 2 | keep `numpy<2` |
   | a runtime error inside `Sampler.sample`, openfold, or ESMFold's `infer_pdb` | genuine torch 2.x behaviour change in code written for 1.13 | go to step 3 (but first read 7.6 if the error mentions `deepspeed.utils`) |

3. **If the failure is in the vendored code's behaviour on torch 2.x**, the one remaining
   pin-level move is to step the torch ceiling down to the project's own floor,
   `pytorch=2.2`, the nearest version to 1.13 that the project allows. Try that once, in
   the clone, and expect to redo the deepspeed question (the sweep was against 2.5.1
   only).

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

The real run needs five things on disk. Check them before the GPU meter is running; the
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
script). If preflight reports `framediff-weights` or `proteinmpnn` as missing on a pod
where the checkout "looks complete", this is the first thing to suspect. It is a reason
to put the repository on the pod with `git clone` rather than copying a tree.

### 2.2 ESMFold's weights, the cache location, and `$WORK`

ESMFold is the only input that is not in the repository. fair-esm downloads it on first
use into `<hub dir>/checkpoints/`. By reading fair-esm 2.0.0's source, loading
`esm.pretrained.esmfold_v1()` fetches three files. On 2026-11-18 all three downloaded to the volume, at these sizes
[recorded 2026-11-18, A40 CA-MTL-1, logged]:

| File | Bytes |
|---|---|
| `esmfold_3B_v1.pt` | 2,771,653,574 |
| `esm2_t36_3B_UR50D.pt` | 5,678,116,398 |
| `esm2_t36_3B_UR50D-contact-regression.pt` | 6,759 |

That is 8,449,776,731 bytes in total — 7.87 GiB, or 8.45 GB decimal. (`du -sh` on the
volume printed `7.9G`, which is GiB; the total is the sum of the three sizes above, not
a separate measurement.) The URLs:

    https://dl.fbaipublicfiles.com/fair-esm/models/esmfold_3B_v1.pt
    https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t36_3B_UR50D.pt
    https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t36_3B_UR50D-contact-regression.pt

(The ESM-2 files are needed because the ESMFold constructor builds its ESM-2 trunk
before the ESMFold state dict is loaded over it.)

Outbound access to `dl.fbaipublicfiles.com` was confirmed from a pod on 2026-11-18:
`curl -sI` returned HTTP/2 200 with `content-length: 2771653574` for the first file, and
all three then downloaded [recorded 2026-11-18, A40 CA-MTL-1, logged]. **Downloaded is
not loaded**: the files were never opened by `esm.pretrained.esmfold_v1()`, because the
import in front of it fails as the library ships (1.4; an in-repo repair for that import
exists and has never been run on a pod). Their contents and the loader are untested. Pre-staging
is still worth doing on Runpod: a download inside a run is metered pod
time, and a cache on the **container disk** is lost with the pod. Put the cache on the
persistent volume so it is fetched once.

**Which hub directory?** There are two writers of the process-global torch hub directory,
and they disagree:

- The driver's `cache_dir=` sets it for the **refolding** model, `esmfold_folder`.
- The vendored FrameDiff `Sampler` sets it from the snapshot's `config/inference.yaml`,
  `pt_hub_dir: ./.cache/torch/`, which is **relative to the process's working directory**.
  The driver does not override it, so `cache_dir` has no effect on the `backbones` step.
  And the `backbones` step does load ESMFold (the dead load; section 7.3), so it needs
  these files in `./.cache/torch/checkpoints/` too, or network access.

The simple way to make both agree: run every step from the same working directory
`$WORK` (on the persistent volume), and pass `cache_dir=$WORK/.cache/torch`. One staged
cache then serves both steps:

    mkdir -p "$WORK/.cache/torch/checkpoints" && cd "$WORK/.cache/torch/checkpoints"
    curl -fLO https://dl.fbaipublicfiles.com/fair-esm/models/esmfold_3B_v1.pt
    curl -fLO https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t36_3B_UR50D.pt
    curl -fLO https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t36_3B_UR50D-contact-regression.pt

Do not commit `$WORK/.cache`. If a run still tries to download, the file names it wants
differ from what is in `<cache>/checkpoints/`; compare them with the three above.

---

## 3. Preflight

Run it first, on the pod you will compute on, with the environment active (the GPU check
is meaningless on a pod without a GPU):

    python - <<'EOF'
    from pathlib import Path
    from antigenify_surface.scaffold import run_preflight
    report = run_preflight(Path("path/to/P1.pool.json"))
    print(report.format())
    raise SystemExit(0 if report.ok else 1)
    EOF

The real driver runs the same probe by itself and refuses to start on any finding, so
this is for catching problems before the GPU-metered work starts. Preflight never
imports a heavy tool, never installs or downloads anything, and never raises on a
missing item.

### 3.1 Reading `.format()`

Ready:

    preflight: ready (26 checks passed)

With a pool given, a fully ready stack passes 26 checks: vendored snapshot, FrameDiff
weights, vendored openfold, ProteinMPNN (4), 19 Python modules, the driver-level GPU
check, the torch CUDA check (2), and the pool (1); 25 without a pool. The driver runs
preflight with the pool, so a driver run reports 26. These counts come from running the
probe against a fully staged stand-in snapshot, on a laptop, and were **not re-derived
when this runbook was retargeted at Runpod**. If checks have been added since, the
numbers move, so treat them as a sanity check and not a constant. (This "26" is
preflight's count of checks; it is unrelated to the 26 *tagged modules* in the
import-check record.)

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
| `python-module:<name>` | A module is not findable in the active environment | Activate `antigenify-scaffold` (7.5); if you did, the environment is incomplete, so recreate it rather than `pip install` ad hoc |
| `gpu` | `nvidia-smi -L` lists no device, or `CUDA_VISIBLE_DEVICES` is empty or `-1` | Use a GPU pod |
| `torch-cuda` | `torch.cuda.is_available()` is False (CPU-only build, driver mismatch, or a masked device), or the probe raised and the answer is unconfirmed | Read it together with `gpu` (1.3) |
| `epitope-pool` | The pool is missing, not a valid M2 export, or has no epitopes | Re-export it from M2 for this patient |

### 3.2 What preflight cannot tell you

- **Whether a findable module imports.** Modules are located with `find_spec`, not
  imported, so a module that is present but broken (wrong version, missing shared
  library, an API mismatch) passes. The one named risk is `pydantic`, which is
  deliberately not probed: nothing in the snapshot or `esm` imports it directly, deepspeed
  pulls it in, and per `environment.yml` deepspeed needs the pydantic 1.x API here
  (pydantic 2 breaks it). No presence check can see that. The 1.4 smoke test and the
  `pip check` in 1.1 are where it would show.
- **Whether CUDA kernels actually run.** `torch-cuda` confirms torch reports a device,
  not that its kernels work on it, that it has enough memory, or that the other tools
  cope with it.
- **A hidden or non-existent device index.** `nvidia-smi -L` ignores
  `CUDA_VISIBLE_DEVICES`, so a mask naming a device that does not exist still reads as
  "GPU visible" (only the empty and `-1` masks are honoured).
- **ESMFold's cache** (2.2) and anything about the weights' contents.
- **A bf16/fp16/autocast code path** (7.6). That is a runtime hazard no preflight probe
  looks for.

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

(`mpnn_timeout=900` is an arbitrary figure, not a measured one: no ProteinMPNN call has
been timed. See 7.1 for why you should still set some bound.)

Parameters, in the terms that matter to an operator:

| Parameter | Use |
|---|---|
| `adapters` | `"real"` here. `"fake"` runs synthetic stand-ins and says nothing about the real stack; its report is stamped as fake |
| `step` | `"backbones"`, `"designs"`, or `"all"` (4.1, 4.2) |
| `paths`, `versions` | Name the files to hash into provenance. Required for `backbones` and `all`; not needed for `designs`, which reuses the backbones step's record after re-hashing every file it pins |
| `weights_path`, `mpnn_dir` | Override the vendored defaults |
| `cache_dir` | Torch hub cache for the refolding model (2.2) |
| `gpu_id` | Set it explicitly. On a single-GPU pod the card is device `0`. If left unset, FrameDiff's sampler picks a card with GPUtil, which reads `nvidia-smi` and does not respect `CUDA_VISIBLE_DEVICES`, so it can name a device your process cannot see. Multi-GPU pods have not been tried |
| `num_t` | FrameDiff diffusion timesteps, default 500. It changes the backbones materially, so it is recorded in the manifest and report. The designs step takes the manifest's value and refuses a contradicting one |
| `mpnn_timeout` | Seconds per ProteinMPNN subprocess. The only enforced timeout (7.1). Default `None` means no limit |
| `step_deadline`, `run_deadline` | Budgets checked at step boundaries only (7.1) |
| `skip_preflight` | Skips every preflight check (4.4) |
| `allow_code_version_mismatch` | Lets the designs step accept a manifest written by different code (7.2) |

One patient per invocation. Both steps of a patient must use the same pool file, the same
config, and the same `out_dir`; the designs step refuses a manifest whose pool hash or
config differ.

### 4.1 The two-step workflow (this is the separate-process workaround)

Runpod has no scheduler, so there is nothing to submit and no job dependency to declare.
The operator runs the two steps in order, each as its own process, in a terminal that
survives disconnection (0.1):

    cd "$WORK" && POOL=... python run_m3a.py backbones     # $REPO exported in 0.1; process 1
    cd "$WORK" && POOL=... python run_m3a.py designs       # process 2, after 1 exits 0

or chained, so process 2 only starts if process 1 succeeded (the driver re-raises on
failure, 4.5, so a failed step exits non-zero; derived, by reading the code):

    cd "$WORK" && export POOL=... && \
      python run_m3a.py backbones && python run_m3a.py designs

The split is a property of the pipeline, not of any scheduler. What and why:

- FrameDiff's vendored `Sampler.__init__` unconditionally loads its own ESMFold model
  (`experiments/inference_se3_diffusion.py` line 125), although M3a never calls the
  self-consistency loop that would use it. On a tight single GPU, that dead model would
  sit in memory next to the ESMFold that `esmfold_folder` loads for the real refold.
- `step="backbones"` builds only the backbone generator, writes a
  `scaffold-backbones-v2` manifest plus the backbone PDBs, and builds no designer and no
  folder. `step="designs"` replays that manifest and never constructs a `Sampler`.
  Run as separate processes, the process that refolds never contained one.
- **Be accurate about what this buys.** It does not remove the dead load. The `backbones`
  process still loads an unused ESMFold (and needs its weights: 2.2). It only stops the
  dead model and the real one from coexisting in one process. Removing the load itself
  would need modifying the snapshot, which this project does not do, or stubbing
  `esm.pretrained.esmfold_v1` around the `Sampler` construction, which has to be
  validated on a GPU.
- Because the handoff is the manifest on disk, the two steps can be split across a stop
  and resume of one pod, or across pods that share the volume, provided **both `out/` and
  the repository clone (at the same absolute `$REPO` path) are on the volume**. The
  `designs` step re-hashes the pinned FrameDiff and ProteinMPNN weights by the absolute
  path the `backbones` step recorded, so if the clone is on ephemeral disk, a resume
  refuses the second step and the completed backbone GPU spend is lost. That follows
  from how the manifest works (derived); it has not been done.

Outputs (copy the whole `out/` off the pod before terminating it):

    out/backbones/<patient>.backbones.json      the handoff manifest (step 1)
    out/backbones/<patient>/<backbone_id>.pdb   the backbones it lists
    out/<patient>.backbones-run.json            run report of step 1
    out/<patient>.designs.json                  every design, accepted or not (step 2)
    out/pdb/<patient>/                          the backbones scRMSD was measured against
    out/<patient>.run.json                      run report of step 2

The manifest records backbone hashes, the config, the pool hash, `num_t`, the adapter
mode (`fake` or `real`), the frozen provenance, and a `code_version` (7.2). The designs
step re-hashes every backbone and every pinned input before using them, and refuses on
any mismatch.

The adapter mode is checked in both directions with no override: a `designs` step run
with `adapters="real"` refuses a manifest written by `adapters="fake"` (synthetic
backbones would otherwise be scored by a real ProteinMPNN and ESMFold run and reported
as real), and the reverse. The case to watch for is a smoke-test manifest left in
`out/` while the real `backbones` step fails or is never run: for instance running
`designs` by hand after a failed `backbones`, or reusing an `out/` on the volume from an
earlier experiment. The refusal tells you to re-run the `backbones` step with the same
adapters. The manifest schema is `scaffold-backbones-v2`: a manifest from the previous
version (which has no adapter mode) is refused as a schema mismatch, and the fix is the
same re-run.

### 4.2 Single process (`step="all"`)

`python run_m3a.py all` does the whole funnel in one process. The driver builds the
designer first (it loads no model, only checks paths, so a mis-staged ProteinMPNN fails in
a second), generates the backbones, drops the generator, and only then builds the
folder, so the two ESMFold models are not resident together by construction. That the
dropped model's GPU memory is actually released has not been confirmed on a GPU. If the
card is tight or you see out-of-memory at the refold, fall back to the two-step
workflow in 4.1. (The A40's memory is not recorded in this repository, and no memory use
of any M3a step has been measured.)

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

If a `designs` process fails at the refold with `ModuleNotFoundError: No module named
'openfold'` or with the "ESMFold could not be loaded" error, check in this order: that
`vendor/se3_diffusion/openfold/` exists (preflight `vendored-openfold`, section 3); that
the failing module named in the message is one `environment.yml` provides (a missing
`deepspeed`, `ml_collections` or `absl` looks the same from outside; preflight probes
all three, so a `designs` process that passed preflight is not missing them). If neither
explains it, report it: it would mean this fix is incomplete. The gated driver test (6)
runs both steps in one pytest process, where the path is already set by the backbones
step, so it cannot confirm the designs-only case on its own; the first real `designs`
process is that check.

### 4.4 Preflight is whole-stack, even for `step="designs"`

With `adapters="real"`, the driver runs the full preflight regardless of step. A
designs-only process is therefore refused if the FrameDiff weights are not present, even
though it never loads them. Because the weights are tracked in the repository (2.1), a
normal checkout passes; the friction appears when the designs step runs from a partially
staged copy.

The escape hatch is `skip_preflight=True`, which skips **every** check, not only the
weights, including the module checks and the GPU check. Do it deliberately:

1. Run preflight standalone on the pod (section 3).
2. Confirm the only findings are the ones you expect (`framediff-weights`, and
   `vendored-snapshot` consequences if you staged ProteinMPNN elsewhere).
3. Then add `skip_preflight=True` to the designs run only. The report records
   `preflight: {"ran": false, "skipped": true}`, so a skipped run is distinguishable
   from a fake run.

### 4.5 When a run fails

The driver does not swallow failures: it writes the same report with `"status": "failed"`
and the error, then re-raises, so the process exits non-zero. The timings of
steps that completed are in the report; the failed step is absent. If every refold fails
the driver raises `every refold failed ... this is an adapter or environment failure, not a
designability outcome`. That is deliberately not reported as 0 accepted: nothing was
folded, so nothing was learned about the backbones. A failed run leaves the pod running
and billing (7.1); stop or terminate it once you have copied out the evidence.

### 4.6 Cost: what is and is not known

The pod bills while it runs (0.1). This runbook has **no** run-time, memory or cost
estimate for any M3a step, because none was ever measured: the import-check run did no
fold, diffusion or design. The only recorded durations are `mamba env create`: 80 s on the pre-edit
pins (2026-11-10, unlogged) and 397 s on the current pins (2026-11-18, logged in
`docs/evidence/2026-11-18-a40/env-create.log`). Neither is a pipeline measurement. Do not plan
a budget from this document. Time your first `backbones` and
`designs` runs, record the figures (with the pod type, `num_t`, config and number of
backbones) next to the run report, and only then extrapolate. The A40's hourly price
(0.1) is $0.59/hr secure cloud as of a 2026-11-18 catalog read; that is a rate, not a
run cost.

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
  No yield from a real run exists in this repository.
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

Both build the real adapters, and each adapter runs the ESMFold import repair of 1.4
step 2 before loading the model, so an armed run here is the **first** exercise of that
repair against real fair-esm rather than against its synthetic stand-in. Whether it holds
outside that stand-in is one of the things this run would settle.

Once armed, they **fail loudly and never skip**: a missing snapshot, weights, or
ProteinMPNN is a `pytest.fail`, an adapter that cannot be built is a `pytest.fail`
naming the cause, and any other exception is a plain test error. The skip is only the
"not armed" case. A green run with `RUN_SCAFFOLD=1` unset proves nothing about the real
stack; check that the summary says `passed`, not `skipped`.

Overrides: `ANTIGENIFY_FRAMEDIFF_WEIGHTS` points at a different FrameDiff weights file.
The ESMFold cache in these tests is a pytest temporary directory (`cache_dir=tmp_path /
"torch_hub"`), and the tests offer no way to point it at your staged
`$WORK/.cache/torch`. They therefore need to fetch the ESMFold files on every run (7.87 GiB
on disk, 2.2; a test-driven download has never been attempted), on a metered pod, even though your staging is fine. That is
a limitation of the tests, not of the staging; the cheaper check is the real driver run
(section 4).

What they assert are software guarantees only (the funnel ran, ProteinMPNN honoured
every fixed position, so no epitope was altered). They do not assert, and cannot
establish, a yield or anything biological. They have not yet been run on a GPU.

---

## 7. Known traps, in one place

### 7.1 Only ProteinMPNN's timeout is enforced, and there is no walltime

- `mpnn_timeout` reaches a real `subprocess.run(timeout=...)` and does bound each
  ProteinMPNN call. On expiry only the direct child is killed; anything it spawned is
  left running.
- `step_deadline` and `run_deadline` are **not** enforced timeouts. They are checked
  only at step boundaries, before entering the next step. They cannot interrupt a
  running step: the steps are in-process Python calls, signals fire only on the main
  thread and not while a native CUDA call holds the interpreter, and threads cannot be
  killed. The effect is that a run refuses to start work it has no time left to
  finish. A step that overruns as the last step of a run is recorded
  (`deadlines.overran`) and the run still reports `ok`.
- **On Runpod nothing else bounds a run.** A cluster scheduler's walltime would have
  killed a hung job; a pod has no job concept and keeps billing while a hung process
  holds the GPU. [Runpod, unverified here: that there is no automatic stop.] The
  operator is the walltime: check progress, and stop or terminate the pod yourself. Do
  not read a deadline setting as a guarantee.
- `mpnn_timeout=None` (the default) means an unbounded ProteinMPNN call, which on a
  pod means unbounded billing. Set a value.

### 7.2 The code-version guard can be silently inert

The handoff manifest records `code_version` (package version and git commit) and the
designs step refuses a manifest written by different code, because a `git pull` between
the two steps could change layout planning without changing the scaffold length.
The run report records the same `code_version`.

The guard does nothing if both sides record `unknown`. The git commit comes from running
`git rev-parse HEAD` in the repository root; it is `"unknown"` when the deployed tree has
no `.git` (a tarball or `rsync`ed copy), when `git` is not on the pod's `PATH`, or when
git refuses the directory (the "dubious ownership" error, which arises when the checkout
is owned by a different user than the one running; whether a Runpod volume produces this
is not recorded). The package version is always the constant `0.1.0` once installed
(`unknown` when not installed), so it does not distinguish commits; **the commit is what
carries the guard**. Then both steps record the same value and the guard compares equal
no matter what changed.

To avoid it:

- Deploy as a git checkout, not a copy.
- Make sure `git` is on `PATH` (`git --version`; the 2026-11-18 image had git 2.43.0) and the directory is trusted (`git config --global --add safe.directory
  "$REPO"`).
- Check before running, and again in the report:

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

See 1.3, 4.4 and 4.3. CPU-only torch is reported by the `torch-cuda` preflight check
(1.3), though a run started with `skip_preflight=True` bypasses it. It was not hit on
the recorded A40 run. Whole-stack preflight refuses a designs step on a partially
staged copy (4.4). The openfold path is handled in code (4.3) but not yet confirmed on a
GPU.

### 7.5 The image's own torch is not the environment's torch

The recorded image's tag says torch 2.8.0 (read from the tag; the image's contents were
not inspected). If `python` resolves to the image's interpreter instead of the
`antigenify-scaffold` environment, you are on a torch above the `<2.6` ceiling, where
`torch.load` defaults to `weights_only=True` and may reject the pickled FrameDiff and
ESMFold checkpoints (the reasoning recorded in `environment.yml`, not observed).
`torch-cuda` would still pass. Check `which python` in every new shell (1.3); a new SSH
or web-terminal session does not necessarily inherit an activated environment
(general shell behaviour, not observed on a pod).

### 7.6 The bf16 / fp16 / autocast landmine (deepspeed)

[recorded, A40, unlogged, measured] No deepspeed version that imports on torch 2.5 still has
`deepspeed.utils.is_initialized`. The vendored `openfold/model/primitives.py` calls it at
lines 182 and 209, behind `d is torch.bfloat16 and not deepspeed.utils.is_initialized()`.
Python's `and` short-circuits, so at fp32 the missing attribute is never reached
(confirmed: fp32 ran, bf16 raised `AttributeError`).

The scaffold path survives only because it is fp32: `refold.py:131` builds ESMFold with
`.eval().to(device)` and no `.half()`, and nothing under
`src/antigenify_surface/scaffold/` mentions bfloat16, float16, `.half()` or autocast
(per the `environment.yml` header). **If anything introduces bf16, fp16 or autocast on
that path, it will break at runtime with an `AttributeError` inside openfold, and
neither the environment check nor preflight will warn you.** That includes a "speed-up"
that halves the model to fit a smaller or cheaper GPU. Do not make that change without
first dealing with these two call sites, which are in `vendor/` and must not be edited
(report it instead).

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

Two things the trace does not see: `pydantic` (a deepspeed requirement, not a direct
import; now `>=1.10.27,<2`, changed from the snapshot's `==1.10.4` because deepspeed
0.14.4 resolves pydantic to 1.10.27 [recorded, A40, unlogged]), and `setuptools<81` (for
`pkg_resources`, imported by mdtraj and wandb; added by the import-check run). The
remaining exact versions are the snapshot's own where they do not collide with the
project. The deepspeed pin is `0.14.4`, not the snapshot's `0.8.0`.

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
line together when editing either. Record any import-check run or pin change in the
`environment.yml` header, in the style of the 2026-11-10 entry: hardware, driver, image,
what was run and, as importantly, what was not.

Current state, checked mechanically against the tags when this section was first
written (before the Runpod retarget; `preflight.py` has since been edited, so re-check
before relying on these numbers):

- Every one of the 19 modules preflight probes is provided by a line in
  `environment.yml`. `simtk` is the one with no tag of its own: it is the legacy namespace
  that the `openmm=8.0.0` line provides, and it is probed separately because it is a
  separate import (it is what breaks if OpenMM is upgraded past its compatibility shim).
- The reverse: modules tagged in the file but not probed by preflight are `pydantic`
  (deliberately; see 3.2), `torch`, `numpy`, `pandas` (omitted on purpose, the package
  hard-imports them; see the preflight docstring), and `pytest`, `trimesh`, `rtree`,
  `torch_geometric` (project and test dependencies). The `pkg_resources` tag (on
  `setuptools<81`) postdates that check; whether preflight probes it was not re-checked.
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

### 8.4 Open Runpod TODOs, collected

Every `TODO(runpod)` above, so a maintainer can close them against current Runpod
documentation. **Still open:** console steps and wording for creating a pod and attaching
a volume; what survives stop versus terminate; current disk rates; datacenter and host
availability and driver versions beyond the two on record; outbound access to the
repository host; the file-transfer command to use; multi-GPU pod behaviour.

**Closed by the 2026-11-18 pod session** (CA-MTL-1, A40) [recorded 2026-11-18, A40
CA-MTL-1, logged — evidence under `docs/evidence/2026-11-18-a40/`, except the A40 price
(a catalog read) and the image's tool versions (an unsaved shell check)]:

- Outbound access to `dl.fbaipublicfiles.com`: reachable (2.2).
- CPU architecture and installer: the pod was x86_64 and
  `Miniforge3-Linux-x86_64.sh` from the conda-forge latest-release URL installed
  correctly to the volume (1.1).
- A40 hourly price: $0.59/hr secure cloud (community $0.35/hr, serverless $1.22/hr), from
  a catalog read on 2026-11-18. Availability at that read, CA-MTL-1 LOW and EU-SE-1
  MEDIUM, is point-in-time only (0.1, 4.6).
- Volume mount path: `/workspace` (0.1).

Also confirmed that day, and not a TODO — but **observed live and never saved, so these
three have no committed artifact** behind them, unlike everything above: `$WORK` and
`$REPO` were EMPTY over a non-interactive SSH session although the pod set them as
container variables (0.1); `mamba` is not on `PATH` after sourcing `conda.sh`, so the
absolute-path form in 1.1 is required; the image had git 2.43.0, curl 8.5.0 and rsync
3.2.7 but no `tmux` (0.1). Treat them as an operator's report, at the standing of the
2026-11-10 figures rather than the 2026-11-18 ones.
