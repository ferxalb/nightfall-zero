"""OPT-05 job bodies run on CPU at tiny shapes (logic only; no GPU claim). Random-token test tensors only."""

from types import SimpleNamespace

import pytest

from tests.torchgate import require_torch

torch = require_torch()

from infra.modal import opt05  # noqa: E402
from rina.architecture.policy import select_execution  # noqa: E402

SMALL = {
    "model": {"batch": 2, "seq": 24},
    "determinism": {"n_tokens": 300},
    "dispatch": {"n_tokens": 256},
    "trace": {"batch": 1, "seq": 16},
    "components": {"n_tokens": (200,)},
}


def test_opt05_parity_logic_on_cpu_covers_every_matrix_execution():
    out = opt05.opt05_parity("cpu", **SMALL)
    assert out["ok"] and set(out["executions"]) == {"B", "C", "D", "E", "F"}
    for name, r in out["executions"].items():
        assert r["grad_param_sets"]["ok"] and r["route_flips_per_loop"] == [0, 0], name
    assert out["determinism"]["ok"] and out["grouped_v2_sync_free"]["host_sync_ops"] == 0
    comp = out["grouped_components"]["n200"]
    assert comp["slots_equal"] and comp["blocks_v2"] <= comp["blocks_v1"]
    assert "expert_update_grouped_v2_fwd_bwd" in comp["ms"]


def test_opt05_parity_failure_raises(monkeypatch):
    monkeypatch.setattr(opt05, "model_parity", lambda *a, **k: {"ok": False})
    with pytest.raises(RuntimeError):
        opt05.opt05_parity("cpu", **SMALL)


def test_exec_matrix_logic_identical_inputs_repeats_and_calibration():
    res = opt05.exec_matrix(
        "cpu", batches=(2, 1), chunks=(8, 16), seq=16, repeats=2, iters=1, warmup=1, attribution=("A",)
    )
    assert res["optimizer"] is None and not res["skipped"]
    assert {(r["variant"], r["batch"], r["chunk_size"]) for r in res["rows"]} == {
        (v, b, c) for v in opt05.MATRIX_VARIANTS for b in (2, 1) for c in (8, 16)
    }
    sup = {(r["batch"], r["variant"]): r["supervised_tokens_per_step"] for r in res["rows"]}
    assert len({sup[(2, v)] for v in opt05.MATRIX_VARIANTS}) == 1  # identical inputs across variants
    assert all(len(r["step_ms"]["repeats_ms"]) == 2 for r in res["rows"])
    sp = res["summary"]["speedup_vs_A"]
    assert res["summary"]["base_chunk"] == 8 and {"E@b2c8", "E@b2c16", "A@b2c16"} <= set(sp) and "A@b2c8" not in sp
    assert all(v["speedup_low"] <= v["speedup_median"] <= v["speedup_high"] for v in sp.values())
    cal = opt05.calibration_from_matrix({**res, "device": "cpu"})
    d = select_execution(2, 16, cal, device_name="cpu")
    assert d.source in ("calibration", "canonical")


def test_exec_matrix_time_budget_records_skips():
    res = opt05.exec_matrix(
        "cpu",
        variants=("A", "C"),
        batches=(1,),
        chunks=(8,),
        seq=8,
        repeats=2,
        iters=1,
        warmup=1,
        time_budget_s=-1.0,
        attribution=("A",),
    )
    assert not res["rows"] and {s.get("reason") for s in res["skipped"]} == {"time budget"}


def test_train_step_validation_logic_on_cpu():
    res = opt05.train_step_validation(
        "cpu", variants=("A", "E", "F"), eff=4, splits=(1, 2, 4), seq=16, warmup=1, iters=1
    )
    eq = res["equivalence"]
    assert eq["ok"]
    assert all(v["bitwise_resume"] for v in eq["checkpoint_resume"].values())  # CPU is deterministic
    rows = {(r["variant"], r["microbatches"]): r for r in res["timing"]}
    assert set(rows) == {(v, k) for v in ("A", "E", "F") for k in (1, 2, 4)}
    r = rows[("E", 2)]
    assert r["phase_ms_median"]["release"] > 0 and r["phase_ms_median"]["optimizer"] > 0
    assert rows[("A", 2)]["phase_ms_median"]["release"] == 0.0  # loop: no activity, no host read
    assert r["optimizer_state_bytes"] >= 2 * r["param_bytes"]
    assert len({rows[(v, k)]["supervised_tokens_per_step"] for v in ("A", "E") for k in (1, 2, 4)}) == 1


def test_attribute_api_events_groups_by_parent_chain():
    def ev(name, parent=None, us=1.0):
        return SimpleNamespace(name=name, cpu_parent=parent, cpu_time_total=us)

    solve = ev("aten::linalg_solve_triangular", ev("LinalgSolveTriangularBackward0"))
    fwd = ev("aten::linalg_solve_triangular", ev("aten::linalg_solve_triangular"))
    events = [
        ev("cudaStreamSynchronize", solve, 5.0),
        ev("cudaStreamSynchronize", solve, 7.0),
        ev("cudaStreamSynchronize", fwd),
        ev("cudaLaunchKernel", solve),
    ]
    out = opt05.attribute_api_events(events)
    key = "cudaStreamSynchronize < aten::linalg_solve_triangular < LinalgSolveTriangularBackward0"
    assert out[key] == {"count": 2, "host_us": 12.0}
    assert sum(v["count"] for v in out.values()) == 3


def test_sync_trace_is_cuda_only_and_harmless_on_cpu():
    out = opt05.sync_trace("cpu", *opt05.MATRIX_VARIANTS["E"], batch=1, seq=8)
    assert out["note"] == "CUDA only"
