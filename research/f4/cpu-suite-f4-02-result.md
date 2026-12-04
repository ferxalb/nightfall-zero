# F4-02 pre-launch CPU gate — FAILED (2026-12-04)

Launcher: `modal run -m infra.modal.app::run_job --job cpu_test_suite --authorization research/f4/authorization-cpu-suite-f4-02.json`.
Attempt 1 with `infra/modal/app.py::run_job` (file path) failed at container start (`No module named 'app'`); the `-m` form is the working launcher. Full outputs are local only (`research/f4/results/cpu-suite-f4-02*.txt`, gitignored).

Result (pinned Linux image): **920 passed / 8 failed / 2 skipped** (skips: 2x `test_h1_history`, git absent, declared in `ENVIRONMENT_SKIPS`).

Failures:
- NEURAL (block F4-02): `tests/unit/test_growth.py::test_grown_experts_are_exactly_inert_until_activated_and_then_train`; `tests/unit/test_h1.py::test_run_seed_end_to_end_on_fake_data` (`expert_growth.inert_ce_equal` False). Both concern function-preserving growth, the premise of arm g3.
- Image mount (non-neural): 6 in `test_f4_02_plan` — `research/f4/**` files (drafts, F4-01 results, billing.json) are not in the image (`EVIDENCE_DIRS` lacks them).

Not run: F4-01 checkpoint publication, budget recheck, F4-02 GPU. No GPU spend. numpy: `numpy_is_declared_locked_and_installed_in_the_image` was not among the failures.
