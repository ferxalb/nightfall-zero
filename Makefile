# Dev commands. Data tests need no torch; the cell test needs torch (Linux/Apple-silicon/Modal).
.PHONY: test test-data lint plan-cpu plan-gpu
test-data:
	pytest -q --ignore=tests/unit/test_cell.py
test:
	pytest -q
lint:
	ruff check . && ruff format --check .
plan-cpu plan-gpu:  # local dry-run cost plans; no cloud calls
	modal run infra/modal/app.py::$(subst plan-,plan_,$@)
