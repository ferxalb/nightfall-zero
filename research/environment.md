# Canonical execution environment (M01.3 §2)

**Canonical:** Linux x86-64 on Modal, built from `uv.lock` (`Image.uv_sync(..., extras=["neural","dev"], frozen=True)`), CPython 3.11 in the image (lock supports ≥3.11).
**Development:** local Intel macOS — data layer only. Not an authoritative ML runtime.

Dependency groups (`pyproject.toml`): core = `pydantic, pyyaml, pyarrow` (data); `neural` = `torch>=2.5,<3` (**unchanged official constraint**, only moved out of the core set); `dev` = pytest, ruff; `cloud` = modal.
- Data env (any machine): `uv sync --frozen --extra dev` → `pytest -q --ignore=tests/unit/test_cell.py`
- Unified Linux env: `uv sync --frozen --extra neural --extra dev --extra cloud` → `pytest -q`

## Verification status (what was and was not shown)
| Claim | Status | How |
|---|---|---|
| `uv.lock` consistent with `pyproject.toml` | **Verified** | `uv lock --check` / `uv lock` re-resolved 71 packages; diff = extras metadata only, no version change |
| Lock pins torch 2.15.0 with hashes for Linux x86-64 wheels (cp311–cp315 `manylinux_2_28_x86_64`) | **Verified (static)** | parsed lock; asserted in `tests/unit/test_infra_jobs.py` |
| Hash-pinned Linux x86-64 install resolves | **Verified (dry run)** | `uv pip install --dry-run --require-hashes --python-platform x86_64-manylinux_2_28` over 1263 hashed requirements; nothing downloaded or executed |
| PyTorch ≥2.5 has no macOS-x86_64 wheel | **Verified** | lock wheels list (only macOS arm64) and uv's own error on `uv sync` with the neural extra |
| Data layer reproducible from the lock on the dev Mac | **Verified** | fresh env via `uv sync --frozen --extra dev --extra cloud`: 162 passed, 1 skipped (see report) |
| Neural test under declared torch on Linux | **NOT verified** | no Docker/Podman locally; job `cpu_test_suite` (Modal CPU, ≈$0.01) prepared, awaiting authorization |
| Modal image builds from the lock | **NOT verified** | never built |
| Torch 2.15 CUDA-13 wheels work on Modal's A100 hosts | **NOT verified** | driver version not documented on pages read; `gpu_hardware` job will show |
The earlier 1-test neural result (torch 2.2.2) remains **non-conforming**; the exploratory cell probe is the same build and is labelled so.
**Remaining blocker:** a Linux execution of the neural test needs owner authorization (Modal CPU) or a Linux machine.
