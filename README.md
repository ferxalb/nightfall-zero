# NIGHTFALL ZERO — RINA Genesis

Research scaffold v0.2.0. No pretrained weights. **Approved corpus: 0 documents** (no source registered, nothing reviewed). The pipeline exists; the corpus does not.

## Verify

```sh
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -e '.[dev,cloud]'        # torch>=2.5 needs Linux, Apple-silicon macOS, or Modal
pytest -q                               # add --ignore=tests/unit/test_cell.py without torch
ruff check . && ruff format --check .
python -m rina.data.cli status
```

## Layout

`src/rina/data/` acquisition → extraction → quality → dedup/contamination → snapshots; `infra/modal/` cost-gated cloud definitions; `research/` audit, ADRs, governance, runbook, roadmap. See `CLAUDE.md` for constraints and `research/audit-m01.2.md` for the verified state and limitations.

The canonical architecture is specified in `research/architecture.md` (F1; design only, not yet implemented). `src/rina/architecture/foundation.py` is the F0 reference oracle and `cell.py` a legacy control; no scientific claim is made. No training command exists; do not train before the gates in `research/roadmap.md`.
