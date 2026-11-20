#!/usr/bin/env bash
# Phase 4: the two-step driver run (runbook 4.1). backbones, then designs,
# as SEPARATE processes so the dead ESMFold in FrameDiff's Sampler and the real
# refolding ESMFold never coexist on one card (4.1, 7.3).
#
# Both steps run with cwd == $WORK so the staged cache serves both (2.2).
# The driver re-raises on failure, so the rc gate between steps is real.
set -uo pipefail

export WORK=/workspace
export REPO="$WORK/Antigenify-SE3"
# POOL is overridable so a second run can vary the pool while holding everything
# else fixed. run_m3a.py writes to ./out relative to cwd (it is runbook-verbatim
# and takes no out_dir), so ARCHIVE THE PREVIOUS out/ BEFORE a second run: the
# designs step refuses a manifest whose pool hash differs from its own.
export POOL="${POOL:-$WORK/synthetic-smoke.pool.json}"
LOG="$WORK/logs/04-run${RUN_TAG:+-$RUN_TAG}.log"
mkdir -p "$WORK/logs"

{
  echo "### START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  . "$WORK/miniforge3/etc/profile.d/conda.sh"
  conda activate antigenify-scaffold
  cd "$WORK"
  echo "cwd=$(pwd)  REPO=$REPO  POOL=$POOL"
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv

  echo
  echo "===== step 1: backbones ====="
  START=$(date +%s)
  python run_m3a.py backbones
  BB_RC=$?
  echo "BACKBONES_RC=$BB_RC after $(( $(date +%s) - START ))s"

  if [ "$BB_RC" -ne 0 ]; then
    echo "backbones failed; NOT running designs (4.5)."
  else
    echo
    echo "===== step 2: designs ====="
    START=$(date +%s)
    python run_m3a.py designs
    DS_RC=$?
    echo "DESIGNS_RC=$DS_RC after $(( $(date +%s) - START ))s"
  fi

  echo
  echo "===== outputs (4.1) ====="
  find "$WORK/out" -type f 2>/dev/null | sort
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
  echo "### DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} 2>&1 | tee "$LOG"
