# Repository audit (M01.2.A) — 2026-11-30, commit 73034df

Method: read every tracked file; ran tests/lint in a scratch venv. Prior descriptions of the repo were **not** trusted.

## Verified state at audit time
| Area | State |
|---|---|
| Recursive cell (`architecture/cell.py`, 19 lines) | Implemented: LayerNorm → linear + zero-init low-rank → `GRUCell` → residual output. Not the RCF/ANR/MSM/PC/KCE/IEE. |
| Tests | 1 test (shape + finite gradients). **Passed** (1 passed) under torch 2.2.2 — *outside* the declared `torch>=2.5`, because PyTorch has no macOS-x86_64 wheel ≥2.5 (local Intel Mac). Not run on the declared range or any GPU. |
| Lint | `ruff` reported 3 import-order errors in existing files (fixed, whitespace-only). |
| Corpus validator (`scripts/validate_corpus.py`) | Existing, 31 lines; checked required strings, hash, curated path. Crashed with raw `FileNotFoundError` when no manifest (fixed). |
| **"Curated Data Engine", exact + near-duplicate detection** | **Did not exist** in the repo. The directive's premise was incorrect; all of it was built new in this milestone. |
| Dependencies | `torch` only; unlocked; no pydantic/pyarrow/yaml. |
| Docs | `research/*.md` stubs (3–5 lines). `references.md`: 4 URLs, none verified. |
| Configs | Hardware YAMLs (`status: requires_profiling`), `genesis.yaml` (`experimental_target_not_implemented`). |
| Secrets/CI | No CI, no lockfile. `.gitignore` covered only `src/.DS_Store`. |

## Scientific limitations / unverified claims
- No result exists for H1–H3 (`research/hypotheses.md`); all remain untested.
- Cell has no separate stable/plastic update schedule (stated in `architecture.md`); "plastic" low-rank branch trains jointly.
- Reference list is not an evidence registry; the 10 directive-listed papers are **not yet verified or registered**.
- A100 throughput/memory: no measurement exists.

## Highest-priority defects (all addressed except where noted)
1. No acquisition/extraction/dedup/snapshot machinery → built (see ADRs).
2. Legacy validator lacked authorship/rights/review evidence and family/split-leak checks → superseded by schema v2 + snapshot verifier; v1 records migrate as `pending_review`, never admissible.
3. Gitignore did not protect data/credentials → fixed.
4. Torch tests unrunnable on dev machine → documented; open.
