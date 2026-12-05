# NIGHTFALL ZERO — durable project constraints

Experimental research repo (RINA architecture). Evidence over appearance of progress.

## Hard rules

- No synthetic training data (LLM text, Q&A, traces, code). Test-only tensors/strings never enter a corpus.
- No pretrained weights/adapters/distillation in RINA Genesis.
- Unknown provenance/rights/authorship => quarantine. Admission is fail-closed (`admission_violations`).
- Acquisition never approves. Only a human `ReviewDecision` + frozen snapshot can admit data.
- Training reads ONLY `rina.data.snapshots.load_snapshot` (verified). Never raw/quarantine dirs.
- No paid cloud job without owner authorization (`infra/modal/plan.py::require_authorization` or explicit session scope authorization).
  CPU work never gets a GPU. GPU id is `A100-80GB`; no silent substitution.
  - **2026-12-05 bounded autonomous Genesis 27M scope (owner-authorized):** Up to **$10.00 total** on single `A100-80GB` for optimization profiling, parity validation, and initial Genesis 27M training. Direct Modal execution or GitHub Actions may be chosen autonomously without redundant per-operation approval ceremonies within that cap, while preserving spending limits, billing checks, and all data/provenance/snapshot/checkpoint governance rules.
  - **Third-party kernels (owner-authorized 2026-12-05):** Triton, FLA (`flash-linear-attention`), Liger (`liger-kernel`), Cut Cross-Entropy, TorchInductor/CUDA Graphs, and required build dependencies (`gcc`/`g++`) are approved for integration subject to license compatibility and numerical + training-quality parity validation against FP32.
- No credentials in Git. No public endpoints. No autonomous self-modification.
- Never claim a test/benchmark/cost result that was not actually run/read from a primary source.
- Approved corpus size is 0 until real documents are reviewed and frozen. Never fabricate one.

## End-of-session commit + push (owner-authorized, durable)

At the end of every work session, whether it succeeded or failed, commit and push so the
state can be debugged remotely. This is standing authorization; don't ask first.

- Stage only intended files (`git add <paths>`, never `git add -A` blindly); check `git status` first.
- Never commit secrets (`.env*`, `.claude/settings.local.json`, tokens) or data from
  gitignored corpus dirs (`data/raw`, `data/quarantine`, `artifacts`, ...). Never force-add ignored paths.
- Never edit/reformat `research/foundation/f1/` to make a commit pass.
- Message prefix states the outcome: `feat|fix|docs|test(scope): ...` on success,
  `wip(scope): FAILED <what broke> — <last error, one line>` on failure. Include real test/lint
  results only if actually run (`tests: N passed / M failed` or `tests: not run`).
- Failing tests or lint do not block a `wip` commit; don't skip hooks (`--no-verify`) unless told to.
- Push to the current branch (`git push origin HEAD`). If push fails, report it; never `--force`.

## Commands (verified 2026-11-30)

- Data tests (no torch): `pytest -q --ignore=tests/unit/test_cell.py`
- Torch tests (`test_cell.py`, `test_foundation.py`) skip without torch; run them on Linux/arm64/Modal: `pytest tests/unit/test_cell.py tests/unit/test_foundation.py`
- Lint: `ruff check . && ruff format --check .`
- Corpus status / verify: `python -m rina.data.cli status` / `python -m rina.data.cli verify-snapshot <dir>`
- Cost plan (dry run): `python -c "import infra.modal.plan"`; `modal run infra/modal/app.py::plan_gpu`
- Local machine is Intel macOS: PyTorch >=2.5 has no wheel here; torch tests need Linux/arm64/Modal.

## Checkpoint and evolution history (owner-authorized, durable)

Every trained checkpoint is saved and its history preserved. Never delete, overwrite or rewrite it.

- Store: private HF model repo `ferxalb/nightfall-zero-checkpoints` (append-only). Never public, never in Git.
- One directory and one git tag per experiment version (e.g. `f3a-20261210/<arm>/`): `checkpoint.pt`, `summary.json`,
  `manifest.json`, `integrity.json`, `status.json`, `init_report.json`, `metrics.jsonl`. A new version gets a NEW path and tag; an existing tag is never reused.
- Record sha256 of each checkpoint and bind it to its snapshot id, tokenizer hash, config and seed (in `integrity.json`/`manifest.json`);
  verify the hub's LFS sha256 against it after upload and report mismatches.
- Publishing is a CPU-only job with its own plan digest and owner authorization (`infra/modal/f3a_publish.py`). Never force-push or delete hub history.
- Historical checkpoints stay protected: list them in the run's `protected.json` and verify them unchanged before and after each run.

## Map

`src/rina/data/{acquisition,extraction,provenance,quality,deduplication,contamination,snapshots}`,
`infra/modal/`, `research/` (audit, ADRs, governance, runbook, roadmap). Details live there.
Canonical architecture: `research/architecture.md` (wins over older specs). `research/foundation/f1/` is hash-pinned evidence (`SHA256SUMS`): never edit or reformat.

## F3 corpus (private copy, not in Git)

The Hugging Face dataset `ferxalb/nightfall-zero-corpus` is the permanent home of the Nightfall Zero corpus (US rights scope only). Publish every approved expansion there as a versioned release. Use release versions and snapshot IDs for current work. F3-A and F3-B are historical labels. Keep immutable snapshots and their provenance, and keep candidates awaiting technical admission outside training splits. Restore the corpus with `python scripts/f3_hf.py pull`. See `research/data-policy.md` and `research/f3/DATASET-HF.md`. Never commit corpus text.

For every Genesis variant, publish incremental releases only in the canonical dataset above. Use Firecrawl intake for registered HTML with independently archived original bytes and human extraction evidence. Use the existing source adapters for pinned files and structured formats. Start each update with the latest verified corpus release and follow the admission, freeze and publication checklist in `research/data-policy.md`. Each run records the Hub commit, snapshot ID and tokenizer hash.

## Read Code and Context

Never use memorys only read the scential never read others files, be precise in all.
