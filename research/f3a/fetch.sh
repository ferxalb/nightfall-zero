#!/usr/bin/env bash
# Download the small text evidence of the F3-A arms from the nz-checkpoints volume (primary source), never the checkpoints.
# Missing files are reported, not fatal: the verifier decides. Usage: fetch.sh <arm> [<arm> ...]
set -u
D=research/f3a/results
R=rina-f3a-20261210
mkdir -p "$D"
get() { python -m modal volume get --force nz-checkpoints "$R/$1" "$D/$1" 2>/dev/null || echo "MISSING $1"; }
for arm in "$@"; do
  mkdir -p "$D/$arm"
  for f in manifest.json metrics.jsonl summary.json integrity.json status.json init_report.json; do
    get "$arm/$f"
  done
done
get job-train.json
echo "== volume listing"
python -m modal volume ls nz-checkpoints "$R" || true
for arm in "$@"; do python -m modal volume ls nz-checkpoints "$R/$arm" || true; done
