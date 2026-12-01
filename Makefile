# Dev commands. Data tests need no torch; the cell test needs torch (Linux/Apple-silicon/Modal).
.PHONY: test test-data test-neural lint plan-cpu plan-gpu plan-all
test-data:
	pytest -q --ignore=tests/unit/test_cell.py
test:
	pytest -q
test-neural:  # needs torch from the neural extra (Linux/arm64 Mac)
	pytest -q tests/unit/test_cell.py
lint:
	ruff check . && ruff format --check .
plan-cpu plan-gpu:  # local dry-run cost plans; no cloud calls
	modal run infra/modal/app.py::$(subst plan-,plan_,$@)
plan-all:  # dry-run plans for the six M01.3 validation jobs; no cloud calls
	modal run infra/modal/app.py::plan_all
