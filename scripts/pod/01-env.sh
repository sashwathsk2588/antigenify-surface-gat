#!/usr/bin/env bash
# Phase 1: create the conda environment and install the project (runbook 1.1),
# then runbook 1.3's CUDA-build checks.
# Records the create's exit code and wall time explicitly, as the 2026-11-18
# env-create.log did (MAMBA_ENV_CREATE_EXIT=0 after 397s).
set -uo pipefail

export WORK=/workspace
export REPO="$WORK/Antigenify-SE3"
LOG="$WORK/logs/01-env-create.log"
VLOG="$WORK/logs/01-verify-env.log"
mkdir -p "$WORK/logs"

{
  echo "### START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  cd "$REPO"
  START=$(date +%s)
  # mamba lives in miniforge3/bin, which sourcing conda.sh does NOT add to PATH.
  "$WORK/miniforge3/bin/mamba" env create -f environment.yml
  RC=$?
  END=$(date +%s)
  echo "MAMBA_ENV_CREATE_EXIT=$RC after $((END-START))s"
  echo "### DONE rc=$RC $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} 2>&1 | tee "$LOG"

{
  echo "### START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  set -x
  . "$WORK/miniforge3/etc/profile.d/conda.sh"
  conda activate antigenify-scaffold
  cd "$REPO"
  which python
  python -V
  pip install -e . --no-deps
  pip check

  # 1.3: verify torch is a CUDA build. A CPU-only build installs without error
  # and silently puts ESMFold and FrameDiff's sampler on the CPU.
  python -c "import torch; print(torch.__version__, '| built for CUDA', torch.version.cuda)"
  conda list '^pytorch'
  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0))"
  set +x
  echo "### DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} 2>&1 | tee "$VLOG"
