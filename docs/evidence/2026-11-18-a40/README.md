# Evidence: 2026-11-18 Runpod A40 session

Artifacts from the pod session recorded in `environment.yml`'s 2026-11-18 header entry
and in `docs/scaffold-hpc-runbook.md`'s Status section. They exist because both of those
files previously carried figures a reader could not check — the standing instruction in
runbook 1.5 is to capture this set and commit it.

All dates and times here are **UTC**.

**What the session did.** Built the `antigenify-scaffold` conda environment from
`environment.yml` as of commit `49368bd` on a persistent network volume, then ran runbook
1.4's import smoke test. The create exited 0; 1.4 failed. **No pipeline step was run** —
`verify-env.log` contains only the install, `pip check`, the 1.3 torch probes and the 1.4
import, which stopped at its first exception. GPU utilisation during the session was
never sampled, so nothing here measures it; `nvidia-smi.txt` is an idle reading taken at
capture time, a day later, and says nothing about the session.

**Host.** Runpod A40, data center CA-MTL-1, driver 595.112.07, host CUDA 13.2, image
`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, Miniforge with mamba 2.9.0.
`nvidia-smi.txt` reports 46068 MiB of device memory.

**How these files were taken.** The session ran 2026-11-18 03:58–04:07. The pod was
stopped before anything was copied off, so the artifacts were recovered 2026-11-19 03:07
— about 23 hours later — by restarting the same pod against the same volume-resident
environment; it still reported driver 595.112.07.

- **Written by the session itself:** `env-create.log`, `verify-env.log`,
  `esmfold-fetch.log`, `miniforge-install.log`.
- **Produced at capture time, a day later:** `conda-list-export.txt`, `pip-freeze.txt`,
  `nvidia-smi.txt`, `torch-probe.txt`, `esmfold-cache-sha256.txt`, `repo-head.txt`. These
  describe the environment the session built, but were not observed during it. In
  particular `repo-head.txt` was read at capture time, so the link between that commit
  and the create is inferred, not recorded by the create.

| File | What it is |
|---|---|
| `env-create.log` | The `mamba env create` run. Carries `MAMBA_ENV_CREATE_EXIT=0 after 397s` and START/END stamps 04:00:07Z to 04:06:44Z. This is the evidence for the clean create. |
| `verify-env.log` | `pip install -e . --no-deps`, `pip check`, the 1.3 CUDA checks, and runbook 1.4. Carries `Successfully installed antigenify-surface-0.1.0`, `No broken requirements found.`, `torch 2.5.1.post303 \| built for CUDA 11.8`, `True 1 NVIDIA A40`, then the `ValueError: mutable default ... StructureModuleConfig ...` traceback and `### DONE rc=1`. Note `pip check` passed in the same run that 1.4 failed: it checks declared metadata, not importability. |
| `conda-list-export.txt` | `conda list -n antigenify-scaffold --export`, 196 packages. Includes `python=3.11.18`, `pytorch=2.5.1=cuda118_py311hb9b6578_303`, `numpy=1.26.4`. |
| `pip-freeze.txt` | `pip freeze` from the env, 88 packages. Includes `fair-esm==2.0.0`, `deepspeed==0.14.4`, `pydantic==1.10.27`, `torch-geometric==2.8.1`. |
| `nvidia-smi.txt` | Full `nvidia-smi`. Driver 595.112.07, CUDA 13.2, A40. |
| `torch-probe.txt` | Python 3.11.18; torch 2.5.1.post303 built for CUDA 11.8; `is_available` True; device `NVIDIA A40`. |
| `esmfold-fetch.log` | Download of the three ESMFold cache files. |
| `miniforge-install.log` | Miniforge install onto the volume. |
| `esmfold-cache-sha256.txt` | sha256 of the ESMFold `.pt` files, computed at capture time, so a later run can confirm it has the same files as these local copies. **Not compared against any upstream digest** — these are local sums only. The byte sizes in `esmfold-fetch.log` match runbook 2.2. |
| `repo-head.txt` | The commit the pod's clone was at: `49368bdaaa0ca3b0e1aff1e24f4abfd2b61e8372`. |

## What this evidence does and does not establish

It establishes that on one host, once, `mamba env create -f environment.yml` **exited 0**
for `environment.yml` as of commit `49368bd`, and that in the resulting environment
`import esm.esmfold.v1.esmfold` fails under Python 3.11. One exit-0 create is not a
property of the file. "Exited 0" is also the accurate phrasing rather than "cleanly":
`verify-env.log` carries deepspeed, `pdbfixer`/`pkg_resources` and pip warnings.

Before relying on any of this, confirm the file has not moved underneath it — the header
comments have changed since `49368bd`, so compare the dependency lines with
`git diff 49368bd -- environment.yml`.

It establishes nothing about the pipeline. Per runbook 1.5, a solve is not a run and an
import check is not validation. Section 1.4 failed here, so the environment is further
from validated than before this session, not closer. No scRMSD, pLDDT, yield, timing or
memory figure exists in this directory or anywhere in the repository, and none can be
derived from these files.

This is one run on one host. It has not been reproduced.
