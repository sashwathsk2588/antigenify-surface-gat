# Runpod operator scripts for the M3a real path

The commands `docs/scaffold-hpc-runbook.md` carries as prose, as scripts that log what
they did. Each phase records its own exit code rather than inferring success from the
absence of an error, because runbook 1.4 step 1 is *expected* to fail and a script that
aborted there would look like a broken session.

These were used for the 2026-11-20 A40 session; every log in
`docs/evidence/2026-11-20-a40/` was produced by them. They are **operator scripts, not
part of the package**: nothing under `src/` imports them and the test suite does not run
them.

## The environment contract

Runbook 0.1's trap is real and these scripts are built around it: over a
non-interactive SSH session `$WORK` and `$REPO` read as **empty** even when the pod has
them set as container environment variables. Every script therefore exports them itself
rather than inheriting them. If you change the mount path, change it in all of them.

    WORK=/workspace                 # the persistent mount
    REPO=$WORK/Antigenify-SE3       # the git checkout
    POOL=$WORK/synthetic-smoke.pool.json

## Order

| Script | What it does | Runbook |
|---|---|---|
| `00-bootstrap.sh` | `nvidia-smi`, clone the repo from a git bundle, check the weights survived, install Miniforge | 0.1, 1.1, 2.1 |
| `01-env.sh` | `mamba env create`, `pip install -e . --no-deps`, `pip check`, the CUDA-build probes | 1.1, 1.3 |
| `02-import-smoke.sh` | The two-step import smoke test. **Step 1 is expected to fail**; step 2 is the import as the pipeline performs it | 1.4 |
| `03-stage.sh` | Download the three ESMFold files, build the synthetic pool, run preflight | 2.2, 3 |
| `04-run.sh` | `backbones`, then `designs`, as separate processes | 4.1 |
| `05-tests.sh` | The `RUN_SCAFFOLD=1` gated tests | 6 |
| `06-capture.sh` | Collect the evidence set into `$WORK/evidence` for transfer | 1.5 |

`run_m3a.py` is the driver script from runbook section 4, copied verbatim; `04-run.sh`
invokes it. Run it from `$WORK`, not from the repo: the vendored FrameDiff sampler reads
`pt_hub_dir` as `./.cache/torch` **relative to the process's working directory** and the
driver does not override it, so only a run from `$WORK` lets one staged ESMFold cache
serve both steps (2.2).

## Transport

There is no git remote, so the repo reaches the pod as a bundle. A bundle is clonable,
which matters: runbook 2.1 warns that the FrameDiff and ProteinMPNN weights are committed
*despite* `.gitignore` listing `*.pth`/`*.pt`, so anything that copies the tree while
honouring ignore rules drops them silently. `00-bootstrap.sh` checks both weight files
exist after cloning, for exactly that reason.

    # on the laptop
    git bundle create antigenify.bundle <branch>
    rsync -a -e "ssh -i <key> -p <port>" antigenify.bundle scripts/pod/* root@<ip>:/workspace/

    # on the pod, in order
    cd /workspace && chmod +x *.sh
    ./00-bootstrap.sh && ./01-env.sh
    ./02-import-smoke.sh
    ./03-stage.sh
    ./04-run.sh          # long; use nohup/tmux
    ./05-tests.sh
    ./06-capture.sh

Use `nohup` or `tmux` for `04-run.sh` and `05-tests.sh`. Detach stdin
(`setsid nohup ./04-run.sh > out.log 2>&1 < /dev/null &`) or the SSH channel will not
close when the command returns.

## Two things to know before reading the numbers

- **`05-tests.sh` redirects `TMPDIR` onto the persistent mount.** Those tests pass
  `cache_dir=tmp_path/"torch_hub"` and offer no way to point at the staged cache, so each
  one re-fetches the full ESMFold set (7.87 GiB, runbook 6). Two such fetches will fill a
  small container disk.
- **Timings vary with the data centre.** The same download took ~24 s in CA-MTL-1
  (2026-11-18) and ~4 min in EU-SE-1 (2026-11-20). Neither is a property of the pipeline.

## What these scripts do not do

They provision nothing and they delete nothing: creating and terminating the pod is done
from the operator's side. Nothing here claims the environment is validated — runbook 1.5
sets that bar at sections 1.3, 1.4 **and** the section 6 gated tests passing, and
`06-capture.sh` only collects the evidence for someone to judge that against.
