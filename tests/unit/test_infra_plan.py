import dataclasses
import json

import pytest
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan, PlanError, require_authorization
from infra.modal.storage import inventory

GPU = JobPlan("g", "gpu", GPU_ID_A100_80GB, 1, 2.0, 8.0, 60, 300, 0, 0.0, 0.0, "stops at timeout")
CPU = JobPlan("c", "cpu", None, 0, 1.0, 2.0, 60, 300, 1, 0.0, 0.0, "stops at timeout")


def test_cost_arithmetic():
    assert GPU.expected_usd() == pytest.approx(60 * (0.000694 + 2 * 0.0000131 + 8 * 0.00000222))
    assert GPU.worst_case_usd() > GPU.expected_usd()
    assert CPU.worst_case_usd() == pytest.approx(300 * 2 * (0.0000131 + 2 * 0.00000222))


def test_cpu_task_cannot_take_gpu_and_no_substitution():
    with pytest.raises(PlanError):
        dataclasses.replace(CPU, gpu=GPU_ID_A100_80GB, gpu_count=1).validate()
    with pytest.raises(PlanError):
        dataclasses.replace(GPU, gpu="A100-40GB").validate()
    with pytest.raises(PlanError):
        dataclasses.replace(GPU, est_duration_s=999).validate()
    with pytest.raises(PlanError):
        dataclasses.replace(GPU, max_retries=9).validate()


def test_authorization_required_and_bound_to_plan(tmp_path):
    f = tmp_path / "auth.json"
    with pytest.raises(PermissionError):
        require_authorization(GPU, f)
    f.write_text(json.dumps({"plan_sha256": GPU.digest(), "approver": "owner"}))
    require_authorization(GPU, f)
    changed = dataclasses.replace(GPU, timeout_s=3000)
    with pytest.raises(PermissionError):
        require_authorization(changed, f)
    f.write_text(json.dumps({"plan_sha256": GPU.digest(), "approver": " "}))
    with pytest.raises(PermissionError):
        require_authorization(GPU, f)


def test_storage_inventory_requires_limit(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a").write_bytes(b"x" * 10)
    usage, problems = inventory(tmp_path, None)
    assert any("not configured" in p for p in problems) and usage[0].bytes == 10
    assert inventory(tmp_path, 5)[1] and not inventory(tmp_path, 100)[1]
