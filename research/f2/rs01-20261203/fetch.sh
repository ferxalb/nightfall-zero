#!/usr/bin/env bash
# Download the small text evidence of the requested arms from the nz-checkpoints volume (primary source), never the
# checkpoints. Missing files are reported, not fatal: the verifier decides. Usage: fetch.sh <arm> [<arm> ...]
set -u
D=research/f2/rs01-20261203/results
R=rina-rs01-20261203
mkdir -p "$D"
get() { python -m modal volume get --force nz-checkpoints "$R/$1" "$D/$1" 2>/dev/null || echo "MISSING $1"; }
for arm in "$@"; do
  mkdir -p "$D/$arm"
  for f in manifest.json metrics.jsonl summary.json integrity.json status.json init_report.json init_gate.json; do
    get "$arm/$f"
  done
done
mkdir -p "$D/comparators"
for c in f1ref-s20261202 f1ref-s20261203; do
  mkdir -p "$D/comparators/$c"
  get "comparators/$c/init_report.json"
done
for f in job-tier1.json job-tier2.json baselines.json; do get "$f"; done
echo "== volume listing"
python -m modal volume ls nz-checkpoints "$R" || true
