from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest
from infra.modal import checks
from infra.modal.jobs import JOBS
from infra.modal.plan import GPU_ID_A100_80GB, require_authorization


def test_six_jobs_each_valid_bounded_and_gpu_only_where_needed():
    assert set(JOBS) == {
        "cpu_env_verify",
        "cpu_test_suite",
        "volume_integrity",
        "gpu_hardware",
        "gpu_bf16",
        "gpu_cell_fwd_bwd",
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
