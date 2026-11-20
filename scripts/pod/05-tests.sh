#!/usr/bin/env bash
# Phase 5: the section 6 gated integration tests. This is runbook 1.5's bar.
#
# These tests pass cache_dir=tmp_path/"torch_hub" and offer no way to point at
# the staged cache, so each one re-fetches the 7.87 GiB ESMFold set. At the
# 2026-11-18 measured throughput (~285-380 MB/s) that is seconds, not minutes.
# TMPDIR is redirected onto the 100 GB persistent disk so two such fetches
# cannot fill the 60 GB container disk.
#
# Armed, they fail loudly and never skip. Check the summary says `passed`,
# not `skipped`: a green run with RUN_SCAFFOLD unset proves nothing.
set -uo pipefail

export WORK=/workspace
export REPO="$WORK/Antigenify-SE3"
export TMPDIR="$WORK/tmp"
LOG="$WORK/logs/05-gated-tests.log"
mkdir -p "$WORK/logs" "$TMPDIR"

{
  echo "### START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  . "$WORK/miniforge3/etc/profile.d/conda.sh"
  conda activate antigenify-scaffold
  cd "$REPO"
  echo "TMPDIR=$TMPDIR"
  df -h "$WORK"

  START=$(date +%s)
  RUN_SCAFFOLD=1 python -m pytest \
    tests/integration/test_scaffold_pipeline.py \
    tests/integration/test_scaffold_driver.py -q -rs
  RC=$?
  echo "GATED_TESTS_RC=$RC after $(( $(date +%s) - START ))s"
  echo "(the summary above must say passed, not skipped)"
  echo "### DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} 2>&1 | tee "$LOG"
