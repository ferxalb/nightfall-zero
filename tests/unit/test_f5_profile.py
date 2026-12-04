"""F5 A0 profile body (infra/modal/f5_profile.py) on CPU: it runs, measures and refuses; random-token test tensors only."""

import pytest

torch = pytest.importorskip("torch")

from infra.modal import f5_profile  # noqa: E402
from infra.modal.jobs import JOBS  # noqa: E402


def test_profile_runs_every_phase_a_arm_on_cpu_and_checks_sei_parity():
    out = f5_profile.run("cpu", arms=f5_profile.PHASE_A, steps=1, warmup=0, batch=1)
    assert out["ok"] and [r["arm"] for r in out["rows"]] == list(f5_profile.PHASE_A)
    assert all(r["tokens_per_second"] > 0 and r["forward_flops_per_token"] > 0 for r in out["rows"])
    assert [p["arm"] for p in out["sei_dense_parity"]] == ["UT-128/384-SEI-r32"]
    assert out["sei_dense_parity"][0]["max_abs_logit_diff"] < 1e-4
    f = {r["arm"]: r["forward_flops_per_token"] for r in out["rows"]}
    assert f["Thin-128"] < f["UT-128/384-SEI-r32"] < f["UT-128/384"] < f["F1"] < f["EC-256/512"]


def test_every_arm_builds_and_phase_a_is_registered():
    assert set(f5_profile.PHASE_A) <= set(f5_profile.ARMS) and len(f5_profile.PHASE_A) == 6
    for name in f5_profile.ARMS:
        f5_profile.build(name, "cpu")
    plan = JOBS["gpu_f5_profile"]
    assert plan.max_retries == 0 and plan.timeout_s <= 900 and plan.gpu == "A100-80GB"
