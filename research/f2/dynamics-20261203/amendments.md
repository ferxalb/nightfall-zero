# Implementation amendments (made before any successful execution; scientific protocol unchanged)

`protocol.md`, the arms, configs (`configs/f2/dynamics-20261203/*.json`, digests unchanged), measurements,
ESA-100 thresholds and the USD 1.50 total limit are NOT amended. Workflow runs 47147166578 and 47147202520 failed with
zero jobs (YAML ScannerError); no Modal call, A100 allocation or spend occurred in either attempt.

| # | Defect | Amendment |
|---|---|---|
| 1 | Workflow step name `…uv.lock: 1.6.4` was an unquoted YAML mapping | Step names quoted; a no-GPU `f2-dynamics-validate` workflow and a `preflight` job parse every workflow with PyYAML |
| 2 | `state_sha256()` used `Tensor.numpy()` (NumPy reported unavailable) | Deterministic hash of name, dtype, shape and raw tensor bytes via `view(torch.uint8)`; no NumPy, no new dependency |
| 3 | Failed/incomplete arms exited 0 | Evidence (partial files, status, tracebacks) is written first; the launcher then exits nonzero if any arm is not `completed`, an arm has an integrity violation (nonfinite or reload mismatch) or the first checkpoint hash changed; the workflow commits evidence with `if: always()` |
| 4 | Deterministic CUDA unverified (`CUBLAS_WORKSPACE_CONFIG`) | Image env sets `:4096:8` (same as `infra/modal/app.py`); launcher and runner refuse to run unless it is `:4096:8`/`:16:8`; runner asserts `use_deterministic_algorithms`, TF32 off and records them in each manifest. The original first-learning image did not set this variable, so the replication check (updates 1–10) may differ from the original for that reason; any difference is reported exactly, not tolerated |
| 5 | No pre-GPU validation | CI `preflight` job (needs-gated before the A100 job): YAML syntax, launcher imports, plan/authorization binding, config validity, execution-source and config digests, py_compile, token presence, and a check that Modal has no active `nightfall-zero-dynamics` app |

Execution-source digests (architecture, training, data/learning, `infra/modal/dynamics.py`, `plan.py`) and
configuration digests are bound in `authorization.json` (`execution_sources`, `configs`, `plan_sha256`) and re-verified
locally in CI and again inside the container before any arm starts. The runtime `run_id` of each arm additionally hashes
the sources, config, torch and CUDA versions.

## Post-launch note (launch 2, commit c2a51ac)
The preflight passed and the A100 job ran, but `launch` failed while deserializing the remote return value: the
payload contained `torch.__version__` (a `TorchVersion` object), so the CI runner (no torch) raised
`DeserializationError`. Consequence: nothing was written to `results/` by the launcher and the job-level fields
(first-checkpoint hash before/after, job wall seconds) were not returned. The experiment code was NOT changed or
rerun (the output root is write-once, so a rerun would be refused and a duplicate would double-spend). Evidence is
recovered by the no-GPU `f2-dynamics-fetch` workflow, which downloads the small text files from the volume and
re-hashes the first checkpoint. Failure is reported here as it occurred.
