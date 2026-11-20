#!/usr/bin/env bash
# Phase 2: runbook 1.4's two-step import smoke test. THE POINT OF THIS SESSION.
#
# Step 1 is EXPECTED TO FAIL at its last import (fair-esm 2.0.0's ESMFold under
# Python 3.11). Step 2 is the same import the way the pipeline performs it, via
# the in-repo repair, and has never run against real fair-esm. Both exit codes
# are recorded; neither aborts the phase.
set -uo pipefail

export WORK=/workspace
export REPO="$WORK/Antigenify-SE3"
LOG="$WORK/logs/02-import-smoke.log"
mkdir -p "$WORK/logs"

{
  echo "### START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  . "$WORK/miniforge3/etc/profile.d/conda.sh"
  conda activate antigenify-scaffold
  cd "$REPO"
  echo "repo HEAD: $(git rev-parse HEAD)"
  echo "fair-esm:  $(pip show fair-esm 2>/dev/null | sed -n 's/^Version: //p')"
  echo "python:    $(python -V 2>&1)"

  echo
  echo "===== 1.4 STEP 1: the environment as the libraries ship it ====="
  echo "===== (expected to raise ValueError at the ESMFold import)  ====="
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
  STEP1_RC=$?
  echo "STEP1_RC=$STEP1_RC   (1 == the expected pre-repair failure; 0 would be new information)"

  echo
  echo "===== 1.4 STEP 2: the same import the way this code performs it ====="
  python - <<'EOF'
import sys
sys.path.insert(0, "vendor/se3_diffusion")   # the repair's import needs openfold
from antigenify_surface.scaffold.esm_compat import ensure_esmfold_importable
repaired = ensure_esmfold_importable()
import esm.esmfold.v1.esmfold
print("esmfold module imported; repair was applied:", repaired)
EOF
  STEP2_RC=$?
  echo "STEP2_RC=$STEP2_RC   (0 == the repair got the import through on real fair-esm)"

  echo
  echo "SUMMARY step1_rc=$STEP1_RC step2_rc=$STEP2_RC"
  echo "### DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} 2>&1 | tee "$LOG"
