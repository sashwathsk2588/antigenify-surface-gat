#!/usr/bin/env bash
# Phase 0: unpack the repo from the transported git bundle and install Miniforge.
# Runbook 0.1 (the $WORK/$REPO export trap), 1.1, 2.1 (clone, never copy).
set -euo pipefail

export WORK=/workspace
export REPO="$WORK/Antigenify-SE3"
BRANCH=chore/agent-team-and-runpod-consistency
LOG="$WORK/logs/00-bootstrap.log"
mkdir -p "$WORK/logs" "$WORK/tmp"

{
  echo "### START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  set -x
  uname -m
  nvidia-smi
  df -h "$WORK"

  # 2.1: clone, so the committed-but-gitignored FrameDiff/ProteinMPNN weights
  # come through and the 7.2 code-version guard has real git metadata.
  test -f "$WORK/antigenify.bundle"
  git clone -b "$BRANCH" "$WORK/antigenify.bundle" "$REPO"
  git -C "$REPO" log --oneline -1
  git -C "$REPO" rev-parse HEAD
  git -C "$REPO" status --porcelain

  # The weights must have survived the bundle transport (2.1).
  ls -l "$REPO/vendor/se3_diffusion/weights/best_weights.pth"
  ls -l "$REPO/vendor/se3_diffusion/ProteinMPNN/vanilla_model_weights/v_48_020.pt"
  test -d "$REPO/vendor/se3_diffusion/openfold"

  cd "$WORK"
  curl -fLO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash Miniforge3-Linux-x86_64.sh -b -p "$WORK/miniforge3"
  "$WORK/miniforge3/bin/mamba" --version
  set +x
  echo "### DONE rc=0 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} 2>&1 | tee "$LOG"
