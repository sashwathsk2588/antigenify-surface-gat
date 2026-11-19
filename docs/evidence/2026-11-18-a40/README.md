# Evidence: 2026-11-18 Runpod A40 session

Artifacts from the pod session recorded in `environment.yml`'s 2026-11-18 header entry
and in `docs/scaffold-hpc-runbook.md`'s Status section. They exist because both of those
files previously carried figures a reader could not check — the standing instruction in
runbook 1.5 is to capture this set and commit it.

**What the session did.** Built the `antigenify-scaffold` conda environment from the
current `environment.yml` on a persistent network volume, then ran runbook 1.4's import
smoke test. The create succeeded; 1.4 failed. No part of the M3a pipeline ran: no
diffusion, no design, no fold, and the GPU stayed at 0% utilisation throughout.

**Host.** Runpod A40 (48 GB), data center CA-MTL-1, driver 595.112.07, host CUDA 13.2,
image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, Miniforge with mamba 2.9.0.

**How these files were taken.** The session itself ran on 2026-11-18. The pod was stopped
before the artifacts were copied off, so they were captured on 2026-11-19 by restarting
the same pod against the same volume-resident environment; it still reported driver
595.112.07. The logs are the session's own, written on 2026-11-18. The probes
(`conda-list-export.txt`, `pip-freeze.txt`, `nvidia-smi.txt`, `torch-probe.txt`,
`esmfold-cache-sha256.txt`, `repo-head.txt`) were run at capture time against the
environment the session built, not during the session.

| File | What it is |
|---|---|
| `env-create.log` | The `mamba env create` run. Carries `MAMBA_ENV_CREATE_EXIT=0 after 397s` and START/END stamps 04:00:07Z to 04:06:44Z. This is the evidence for the clean create. |
| `verify-env.log` | `pip install -e . --no-deps`, `pip check`, the 1.3 CUDA checks, and runbook 1.4. Carries the `ValueError: mutable default ... StructureModuleConfig ...` traceback and `### DONE rc=1`. |
| `conda-list-export.txt` | `conda list -n antigenify-scaffold --export`, 196 packages. Includes `python=3.11.18`, `pytorch=2.5.1=cuda118_py311hb9b6578_303`, `numpy=1.26.4`. |
| `pip-freeze.txt` | `pip freeze` from the env, 88 packages. Includes `fair-esm==2.0.0`, `deepspeed==0.14.4`, `pydantic==1.10.27`, `torch-geometric==2.8.1`. |
| `nvidia-smi.txt` | Full `nvidia-smi`. Driver 595.112.07, CUDA 13.2, A40. |
| `torch-probe.txt` | Python 3.11.18; torch 2.5.1.post303 built for CUDA 11.8; `is_available` True; device `NVIDIA A40`. |
| `esmfold-fetch.log` | Download of the three ESMFold cache files. |
| `miniforge-install.log` | Miniforge install onto the volume. |
| `esmfold-cache-sha256.txt` | sha256 of the ESMFold `.pt` files, so a later run can confirm it has the same weights. |
| `repo-head.txt` | The commit the pod's clone was at: `49368bdaaa0ca3b0e1aff1e24f4abfd2b61e8372`. |

## What this evidence does and does not establish

It establishes that the current `environment.yml` creates an environment cleanly, and
that in that environment `import esm.esmfold.v1.esmfold` fails under Python 3.11.

It establishes nothing about the pipeline. Per runbook 1.5, a solve is not a run and an
import check is not validation. Section 1.4 failed here, so the environment is further
from validated than before this session, not closer. No scRMSD, pLDDT, yield, timing or
memory figure exists in this directory or anywhere in the repository, and none can be
derived from these files.

This is one run on one host. It has not been reproduced.
