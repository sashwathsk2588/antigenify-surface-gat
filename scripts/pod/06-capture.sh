#!/usr/bin/env bash
# Phase 6: capture the evidence set, in the same shape as
# docs/evidence/2026-11-18-a40/, which runbook 1.5's standing instruction asks
# every pod session to produce. Everything lands in $WORK/evidence for transfer.
#
# Capture-time artifacts are labelled as such: the 2026-11-18 README had to
# distinguish what the session wrote from what was read back afterwards, and
# that distinction is the whole value of the directory.
set -uo pipefail

export WORK=/workspace
export REPO="$WORK/Antigenify-SE3"
OUT="$WORK/evidence"
mkdir -p "$OUT"

. "$WORK/miniforge3/etc/profile.d/conda.sh"
conda activate antigenify-scaffold

# Written by the session itself.
cp -v "$WORK"/logs/*.log "$OUT"/ 2>/dev/null

# Produced at capture time.
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  echo "--- every figure in the capture-time files below was read AFTER the"
  echo "--- session's runs, not observed during them ---"
} > "$OUT/capture-stamp.txt"
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1
conda list -n antigenify-scaffold --export > "$OUT/conda-list-export.txt" 2>&1
pip freeze > "$OUT/pip-freeze.txt" 2>&1
git -C "$REPO" rev-parse HEAD > "$OUT/repo-head.txt" 2>&1
git -C "$REPO" status --porcelain >> "$OUT/repo-head.txt" 2>&1

python - > "$OUT/torch-probe.txt" 2>&1 <<'EOF'
import sys, torch
print("python", sys.version)
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
print("is_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device_count", torch.cuda.device_count())
    print("device_name", torch.cuda.get_device_name(0))
EOF

( cd "$WORK/.cache/torch/checkpoints" 2>/dev/null && sha256sum ./*.pt && ls -l ) \
  > "$OUT/esmfold-cache-sha256.txt" 2>&1

# The run outputs themselves (4.1) -- the substantive result, if the run got there.
if [ -d "$WORK/out" ]; then
  mkdir -p "$OUT/out"
  cp -rv "$WORK/out"/* "$OUT/out"/ 2>/dev/null
  find "$WORK/out" -type f -exec sha256sum {} \; > "$OUT/out-sha256.txt" 2>&1
fi
cp -v "$WORK/synthetic-smoke.pool.json" "$OUT"/ 2>/dev/null

echo
echo "=== evidence set ==="
ls -la "$OUT"
du -sh "$OUT"
