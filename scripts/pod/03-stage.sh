#!/usr/bin/env bash
# Phase 3: stage the ESMFold cache (runbook 2.2), build the synthetic M2 pool,
# and run preflight (runbook 3).
#
# One cache at $WORK/.cache/torch serves both steps only if every step runs
# with cwd == $WORK: the vendored Sampler reads pt_hub_dir ./.cache/torch
# RELATIVE TO CWD and the driver does not override it (2.2).
set -uo pipefail

export WORK=/workspace
export REPO="$WORK/Antigenify-SE3"
export POOL="$WORK/synthetic-smoke.pool.json"
LOG="$WORK/logs/03-stage.log"
mkdir -p "$WORK/logs"

{
  echo "### START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  . "$WORK/miniforge3/etc/profile.d/conda.sh"
  conda activate antigenify-scaffold

  echo "===== ESMFold cache (2.2) ====="
  set -x
  mkdir -p "$WORK/.cache/torch/checkpoints"
  cd "$WORK/.cache/torch/checkpoints"
  for u in \
    https://dl.fbaipublicfiles.com/fair-esm/models/esmfold_3B_v1.pt \
    https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t36_3B_UR50D.pt \
    https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t36_3B_UR50D-contact-regression.pt
  do
    curl -fL --retry 3 --retry-delay 5 -C - -O "$u"
  done
  ls -l "$WORK/.cache/torch/checkpoints"
  du -sh "$WORK/.cache/torch/checkpoints"
  set +x
  echo "=== ESMFOLD CACHE COMPLETE ==="

  echo
  echo "===== synthetic M2 pool ====="
  echo "NOTE: this pool is SYNTHETIC placeholder input. Its sequences are"
  echo "single-residue runs and its ranks/scores are arbitrary. It exists only"
  echo "to drive the structural stack; it carries no patient or cohort meaning."
  set -x
  cd "$REPO"
  PYTHONPATH=src python scripts/make_synthetic_pool.py "$POOL"
  set +x
  python - <<EOF
import json
d = json.load(open("$POOL"))
print("pool top-level keys:", sorted(d))
print("provenance.origin:", d.get("provenance", {}).get("origin"))
EOF

  echo
  echo "===== preflight (runbook 3) ====="
  cd "$WORK"
  python - <<EOF
from pathlib import Path
from antigenify_surface.scaffold import run_preflight
report = run_preflight(Path("$POOL"))
print(report.format())
raise SystemExit(0 if report.ok else 1)
EOF
  echo "PREFLIGHT_RC=$?   (0 == every check passed; the driver refuses to start on any finding)"
  echo "### DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} 2>&1 | tee "$LOG"
