# F4-02 pre-launch CPU gate — FAILED (2026-12-04)

Launcher: `modal run -m infra.modal.app::run_job --job cpu_test_suite --authorization research/f4/authorization-cpu-suite-f4-02.json`.
Attempt 1 with `infra/modal/app.py::run_job` (file path) failed at container start (`No module named 'app'`); the `-m` form is the working launcher. Full outputs are local only (`research/f4/results/cpu-suite-f4-02*.txt`, gitignored).

Result (pinned Linux image): **920 passed / 8 failed / 2 skipped** (skips: 2x `test_h1_history`, git absent, declared in `ENVIRONMENT_SKIPS`).

Failures:
- NEURAL (block F4-02): `tests/unit/test_growth.py::test_grown_experts_are_exactly_inert_until_activated_and_then_train`; `tests/unit/test_h1.py::test_run_seed_end_to_end_on_fake_data` (`expert_growth.inert_ce_equal` False). Both concern function-preserving growth, the premise of arm g3.
- Image mount (non-neural): 6 in `test_f4_02_plan` — `research/f4/**` files (drafts, F4-01 results, billing.json) are not in the image (`EVIDENCE_DIRS` lacks them).

Not run: F4-01 checkpoint publication, budget recheck, F4-02 GPU. No GPU spend. numpy: `numpy_is_declared_locked_and_installed_in_the_image` was not among the failures.

## Follow-up (F4-00-R, 2026-12-04; appended, the record above is unchanged)

Root cause of the 2 neural failures: inert growth changed GEMM shapes (router output width; fused reduction length after rank growth), so
MKL's kernel/summation order changed on the image's code path. Reproduced locally only with MKL forced off AVX2/AVX-512
(`MKL_CBWR=COMPATIBLE`). Fixed by excluding inert components from every computed shape; image-mount failures fixed by shipping exactly the
27 needed `research/f4` files. See `research/f4/growth-integrity/ROOT-CAUSE.md`. The pinned-image suite has NOT been re-run (needs a new
owner-signed authorization); F4-02 stays blocked.
