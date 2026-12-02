from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest
from infra.modal import checks
from infra.modal.jobs import JOBS
from infra.modal.plan import GPU_ID_A100_80GB, require_authorization


def test_registered_jobs_each_valid_bounded_and_gpu_only_where_needed():
    assert set(JOBS) == {
        "cpu_env_verify",
        "cpu_test_suite",
        "volume_integrity",
        "gpu_hardware",
        "gpu_bf16",
        "gpu_cell_fwd_bwd",
        "gpu_foundation_parity",
        "gpu_bf16_calibration",
        "gpu_bf16_acceptance",
    }
    for key, plan in JOBS.items():
        plan.validate()
        assert plan.max_retries == 0 and plan.timeout_s <= 900, key
        assert plan.kind == ("gpu" if key.startswith("gpu_") else "cpu"), key
        assert (plan.gpu == GPU_ID_A100_80GB) == (plan.kind == "gpu")
        assert plan.worst_case_usd() < 2.0, key


def test_plan_digests_are_unique_and_authorization_is_per_plan(tmp_path):
    assert len({p.digest() for p in JOBS.values()}) == len(JOBS)
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"plan_sha256": JOBS["gpu_bf16"].digest(), "approver": "owner"}))
    require_authorization(JOBS["gpu_bf16"], f)
    with pytest.raises(PermissionError):
        require_authorization(JOBS["gpu_hardware"], f)  # approval of one job does not cover another


def test_volume_roundtrip_detects_corruption(tmp_path):
    w = checks.volume_roundtrip(tmp_path, "r1")
    assert checks.volume_verify(tmp_path, "r1", w["sha256"])["match"]
    Path(w["path"]).write_bytes(b"x")
    assert not checks.volume_verify(tmp_path, "r1", w["sha256"])["match"]
    assert not checks.volume_verify(tmp_path, "missing", w["sha256"])["exists"]


def test_modal_image_is_lock_governed_and_app_imports():
    pytest.importorskip("modal")
    import infra.modal.app as app_mod  # defining the app launches nothing

    assert app_mod.app.name == "nightfall-zero"
    src = Path(app_mod.__file__).read_text()
    assert "uv_sync" in src and "frozen=True" in src and "pip_install(" not in src


def test_lock_declares_torch_for_linux_x86_64_wheels():
    lock = tomllib.loads(Path("uv.lock").read_text())
    torch = next(p for p in lock["package"] if p["name"] == "torch")
    assert any("manylinux_2_28_x86_64" in w["url"] and "cp311" in w["url"] for w in torch["wheels"])
    assert not any(
        "macosx" in w["url"] and "x86_64" in w["url"] for w in torch["wheels"]
    )  # documents the dev-Mac limit
    assert all(w["hash"].startswith("sha256:") for w in torch["wheels"])


def test_image_ships_every_file_the_neural_suite_reads():
    src = (Path(__file__).resolve().parents[2] / "infra" / "modal" / "app.py").read_text()
    for needed in ("uv.lock", "configs/models/foundation.yaml", "research/foundation/accounting.py", "init_report.py"):
        assert needed in src, needed


def test_app_module_imports_inside_the_container_layout(monkeypatch):
    """Regression (first Modal run, 2026-12-01): the container imports this file as /root/app.py, where
    Path(__file__).parents[2] raised IndexError. It must import without any repo-relative path."""
    modal = pytest.importorskip("modal")
    monkeypatch.setattr(modal, "is_local", lambda: False)
    src = (Path(__file__).resolve().parents[2] / "infra" / "modal" / "app.py").read_text()
    ns = {"__file__": "/root/app.py", "__name__": "app_in_container"}
    exec(compile(src, "/root/app.py", "exec"), ns)  # noqa: S102
    assert ns["app"].name == "nightfall-zero"
