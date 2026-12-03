"""The A100 validation check bodies, exercised on tiny CPU shapes (logic only; no GPU claim)."""

import json

import pytest

from tests.torchgate import require_torch

torch = require_torch()

from infra.modal import checks  # noqa: E402

from rina.architecture.config import FoundationConfig  # noqa: E402

CFG = FoundationConfig(vocab=48, width=16, heads=2, experts=3, hidden=32, rank=4, chunk_size=8)
SMALL = {"cfg": CFG, "batch": 4, "seq": 40}


def test_operator_parity_logic_on_cpu():
    r = checks.operator_parity("cpu", batch=2, heads=2, seq=40, dim=8, chunks=(8, 16))
    assert r["ok"] and "chunk8_vs_fp64_oracle" in r and "chunk8_vs_fp32_sequential" in r


def test_foundation_parity_runs_and_reports():
    r = checks.foundation_parity(
        "cpu",
        operator={"batch": 2, "heads": 2, "seq": 40, "dim": 8, "chunks": (8,)},
        model={**SMALL, "batch": 4},
        inv={"cfg": CFG},
    )
    assert r["ok"] and r["model"]["grad_rel_l2_worst"]["ok"] and len(r["model"]["route_flips_per_loop"]) == 2


def test_parity_failure_raises(monkeypatch):
    monkeypatch.setattr(checks, "FP32_ATOL", -1.0)  # impossible threshold must fail the job, not pass quietly
    with pytest.raises(RuntimeError):
        checks.foundation_parity(
            "cpu", operator={"batch": 1, "heads": 1, "seq": 16, "dim": 4, "chunks": (4,)}, model=SMALL, inv={"cfg": CFG}
        )


def test_bf16_calibration_has_no_thresholds_to_fail_and_is_deterministic():
    a = checks.bf16_calibration("cpu", **SMALL)
    b = checks.bf16_calibration("cpu", **SMALL)
    assert set(a["runs"]) == {"0", "1", "2"} and a["runs"] == b["runs"]
    assert set(a["thresholds"]) == set(checks.BF16_METRICS)
    for m, t in a["thresholds"].items():
        assert t >= 2.0 * max(r[m] for r in a["runs"].values()) - 1e-12
    assert set(checks.BF16_CAL_SEEDS).isdisjoint(checks.BF16_ACCEPT_SEEDS)


def test_threshold_file_must_be_the_preregistered_function_of_calibration(tmp_path):
    cal = checks.bf16_calibration("cpu", **SMALL)
    assert checks.validate_threshold_file(cal) == cal["thresholds"]
    for tamper in (
        lambda c: c["thresholds"].__setitem__("logits_rel_l2", 1.0),  # loosened after the fact
        lambda c: c.__setitem__("rule", "something else"),
        lambda c: c.__setitem__("seeds", [5, 6, 7]),
    ):
        bad = json.loads(json.dumps(cal))
        tamper(bad)
        with pytest.raises(ValueError):
            checks.validate_threshold_file(bad)


def test_bf16_acceptance_pass_and_fail(tmp_path):
    cal = checks.bf16_calibration("cpu", **SMALL)
    loose = json.loads(json.dumps(cal))
    for r in loose["runs"].values():  # make a *valid* record with generous measured values
        r.update({m: 1.0 for m in checks.BF16_METRICS})
    loose["thresholds"] = checks.derive_bf16_thresholds(loose["runs"])
    p = tmp_path / "loose.json"
    p.write_text(json.dumps(loose))
    assert checks.bf16_acceptance(p, "cpu", **SMALL)["ok"]
    tight = json.loads(json.dumps(cal))
    for r in tight["runs"].values():
        r.update({m: 0.0 for m in checks.BF16_METRICS})
    tight["thresholds"] = checks.derive_bf16_thresholds(tight["runs"])  # floors only
    q = tmp_path / "tight.json"
    q.write_text(json.dumps(tight))
    with pytest.raises(RuntimeError):
        checks.bf16_acceptance(q, "cpu", **SMALL)


def test_junit_summary_rejects_neural_skips_and_shrinkage():
    xml = (
        "<testsuites><testsuite>"
        + "".join(f'<testcase classname="tests.unit.test_temporal" name="t{i}"/>' for i in range(40))
        + '<testcase classname="tests.unit.test_foundation" name="s"><skipped message="no torch"/></testcase>'
        + '<testcase classname="tests.unit.test_other" name="o"><skipped message="x"/></testcase>'
        + "</testsuite></testsuites>"
    )
    sm = checks.summarize_junit(xml)
    assert sm["per_module"]["test_temporal"]["executed"] == 40 and "test_other::o" in sm["skipped"]
    problems = checks.neural_problems(sm, "2.15.0+cpu")
    joined = " | ".join(problems)
    assert "test_foundation: 1 skipped" in joined and "test_cell: not collected" in joined
    assert any("outside the declared" in p for p in checks.neural_problems(sm, "2.2.2"))


def test_junit_failures_carry_their_message():
    xml = (
        '<testsuites><testsuite><testcase classname="tests.unit.test_x" name="t">'
        '<failure message="boom">AssertionError: no</failure></testcase></testsuite></testsuites>'
    )
    sm = checks.summarize_junit(xml)
    assert sm["failed"] == ["test_x::t -> boom AssertionError: no"]


def test_fp32_profile_logic_on_cpu_has_no_optimizer():
    r = checks.fp32_profile("cpu", cfg=CFG, shapes=((2, 24),), warmup=1, iters=2, top=5)
    assert r["optimizer"] is None and r["precision"].startswith("fp32")
    row = r["shapes"][0]
    assert row["forward_backward_ms"]["n"] == 2 and row["train_tokens_per_s_median"] > 0
    assert r["operators"]["top_ops"] and r["reference_backend_comparison"]["batch"] == 2
    json.dumps(checks.plain(r))


def test_optimizer_step_profile_is_finite_and_isolated_on_cpu():
    r = checks.fp32_optimizer_step_profile("cpu", cfg=CFG, batch=2, seq=24, warmup=1, iters=2)
    assert r["finite"] and r["optimizer_state_bytes"] > 0 and r["optimizer_step_ms"]["n"] == 2
    json.dumps(checks.plain(r))


def test_fp32_sweep_logic_on_cpu_records_every_shape_and_no_optimizer():
    r = checks.fp32_sweep("cpu", cfg=CFG, batches=(1, 2), chunks=(4, 8), seq=24, warmup=1, iters=2)
    assert r["optimizer"] is None and r["precision"].startswith("fp32") and not r["skipped"]
    variants = {row["variant"] for row in r["rows"]}
    assert {"baseline", "optimized", "grouped_only", "chunk_wy_only", "loss_only"} <= variants
    for row in r["rows"]:
        assert row["supervised_tokens_per_step"] < row["tokens_per_step"]  # padding/resets are not counted
        assert row["supervised_tokens_per_s_median"] > 0 and row["cold_first_step_ms"] > 0
        assert row["ops_per_train_step"]["aten_ops"] > 0
    opt = [x for x in r["rows"] if x["variant"] == "optimized"]
    base = [x for x in r["rows"] if x["variant"] == "baseline"]
    assert all(x["ops_per_train_step"]["host_sync_ops"] == 0 for x in opt)
    assert all(x["ops_per_train_step"]["host_sync_ops"] > 0 for x in base)  # nonzero/one_hot in the oracle loop
    best = r["summary"]["best_optimized"]["batch"]  # CPU timing decides it; the chunk sweep must cover it
    assert {(x["batch"], x["chunk_size"]) for x in opt} >= {(1, 8), (2, 8), (best, 4)}
    json.dumps(checks.plain(r))


def test_fp32_sweep_time_budget_skips_are_recorded_not_dropped():
    r = checks.fp32_sweep("cpu", cfg=CFG, batches=(1, 2), chunks=(4,), seq=16, warmup=0, iters=1, time_budget_s=0.0)
    assert not r["rows"] and r["skipped"] and all(s["reason"] == "time budget" for s in r["skipped"])


def test_memory_prediction_is_linear_and_conservative():
    assert checks.predicted_peak_bytes(16, 1_759_777_280, 256) == 16 * 1_759_777_280
    assert checks.predicted_peak_bytes(8, 100, 12) == 150


def test_optimized_parity_logic_on_cpu():
    import dataclasses

    small = {
        "cfg": CFG,
        "operator": {"batch": 2, "heads": 2, "seq": 40, "dim": 8, "chunks": (8, 16)},
        "model": {"batch": 2, "seq": 24},
        "inv": {},
        "dispatch": {"n_tokens": 64},
    }
    r = checks.optimized_parity("cpu", **small)
    assert r["ok"] and r["dispatch_sync_free"]["host_sync_ops"] == 0
    assert r["model_optimized_vs_oracle"]["grad_param_sets"]["ok"]
    assert dataclasses.replace(CFG).expert_backend == "loop"


def test_optimized_parity_failure_raises(monkeypatch):
    monkeypatch.setattr(checks, "FP32_ATOL", 0.0)
    monkeypatch.setattr(checks, "FP32_RTOL", 0.0)
    with pytest.raises(RuntimeError):
        checks.optimized_parity(
            "cpu",
            cfg=CFG,
            operator={"batch": 1, "heads": 1, "seq": 20, "dim": 4, "chunks": (8,)},
            model={"batch": 2, "seq": 16},
            dispatch={"n_tokens": 32},
        )


# ---- Preflight 2026-12-02: memory guard in every phase, busy time without double counting -----------------------
class _Ev:
    def __init__(self, name, start, end):
        self.name = name
        self.time_range = type("R", (), {"start": start, "end": end})()


def test_device_busy_is_the_union_of_intervals_not_the_sum():
    evs = [
        _Ev("ampere_sgemm", 0, 10),
        _Ev("Memcpy DtoD (Device -> Device)", 5, 12),  # overlaps the kernel: counted once
        _Ev("elementwise_kernel", 12, 15),  # touches the previous interval
        _Ev("elementwise_kernel", 2, 4),  # nested inside the first
        _Ev("reduce_kernel", 20, 25),  # after a 5 us gap
    ]
    s = checks.device_interval_stats(evs)
    assert s["busy_union_us"] == 20.0 and s["busy_sum_us"] == 27.0 and s["overlap_us"] == 7.0
    assert s["span_us"] == 25.0 and s["device_events"] == 5 and s["kernels"] == 4 and s["memcpy_memset"] == 1
    assert checks.device_interval_stats([])["busy_union_us"] == 0.0
    nested = checks.device_interval_stats([_Ev("k", 0, 100), _Ev("k", 10, 20), _Ev("k", 30, 40)])
    assert nested["span_us"] == 100.0 and nested["busy_union_us"] == 100.0  # the latest START is not the last END


def _row(variant, batch, chunk, peak):
    return {"variant": variant, "batch": batch, "chunk_size": chunk, "peak_alloc_bytes_all_phases": peak}


def test_memory_guard_covers_batch_chunk_and_cross_variant_phases():
    budget = 1000
    rows = [_row("baseline", 8, 64, 100), _row("baseline", 16, 64, 190)]
    g = checks.memory_guard(rows, "baseline", 64, 64, 8, budget)  # batch ascent: 190 * 4 = 760
    assert g["ok"] and g["predicted_bytes"] == 760 and g["basis"] == ("baseline", 16, 64)
    assert not checks.memory_guard(rows, "baseline", 128, 64, 8, budget)["ok"]  # 1520 > 1000
    g = checks.memory_guard(rows, "baseline", 64, 128, 8, budget)  # chunk sweep: x2 for the larger chunk
    assert g["predicted_bytes"] == 1520 and not g["ok"]
    g = checks.memory_guard(rows, "loss_only", 16, 64, 8, budget)  # ablation: other variant's row x2
    assert g["predicted_bytes"] == 380 and g["ok"]
    assert not checks.memory_guard(rows, "loss_only", 64, 64, 8, budget)["ok"]  # 190*4*2
    assert checks.memory_guard([], "baseline", 8, 64, 8, budget)["ok"]  # first row at the smallest batch
    g = checks.memory_guard(rows, "baseline", 4, 64, 2, budget)  # nothing measured at <= 4 and 4 is not the smallest
    assert checks.memory_guard(rows, "baseline", 4, 64, 4, budget)["ok"] and not g["ok"]
    assert checks.memory_guard([_row("baseline", 8, 64, None)], "x", 256, 64, 8, budget)["ok"]  # CPU: no peaks


def test_fp32_sweep_applies_the_memory_guard_to_every_phase(monkeypatch):
    """Fake rows whose all-phase peak grows with batch x chunk; budget admits batch<=32 at chunk 64 only."""
    calls = []

    def fake(device, cfg, impl, batch, seq, warmup, iters, seed):
        calls.append((cfg.expert_backend, cfg.temporal_backend, impl, batch, cfg.chunk_size))
        ms = 10.0 + batch / 16
        stat = {"median": ms, "min": ms, "max": ms, "n": 1}
        return {
            "batch": batch,
            "chunk_size": cfg.chunk_size,
            "supervised_tokens_per_s_median": batch * 1000 / ms,
            "train_tokens_per_s_median": batch * 1000 / ms,
            "forward_ms": stat,
            "backward_ms": stat,
            "forward_backward_ms": stat,
            "inference_forward_ms": stat,
            "peak_alloc_bytes_forward_backward": batch * cfg.chunk_size,
            "peak_alloc_bytes_all_phases": batch * cfg.chunk_size,
        }

    monkeypatch.setattr(checks, "sweep_one", fake)
    budget = 32 * 64
    import dataclasses

    cfg = dataclasses.replace(CFG, chunk_size=64)
    r = checks.fp32_sweep("cpu", cfg=cfg, batches=(8, 16, 32, 64), chunks=(32, 64, 128), memory_budget_bytes=budget)
    assert all(b * c <= budget for *_, b, c in calls)  # nothing over budget was ever started
    reasons = {(s["variant"], s["batch"], s["chunk"]): s["reason"] for s in r["skipped"]}
    assert reasons[("baseline", 64, 64)].startswith("predicted peak")  # phase A stops the ascent
    assert ("optimized", 32, 128) in reasons  # phase B (chunk sweep at the best batch) is guarded
    assert all(r_["peak_alloc_bytes_all_phases"] <= budget for r_ in r["rows"])
    s = r["summary"]["speedup_vs_baseline_same_shape"]
    assert s and all(k.split("@")[1] in {f"b{x['batch']}c{x['chunk_size']}" for x in r["rows"]} for k in s)
    assert {"grouped_only", "chunk_wy_only", "loss_only"} <= {x["variant"] for x in r["rows"]}


def test_sweep_summary_reports_speedups_only_at_identical_shapes():
    def row(v, b, c, ms):
        st = {"median": ms}
        return {
            "variant": v,
            "batch": b,
            "chunk_size": c,
            "forward_ms": st,
            "backward_ms": st,
            "forward_backward_ms": st,
            "inference_forward_ms": st,
            "supervised_tokens_per_s_median": b / ms,
            "train_tokens_per_s_median": b / ms,
            "peak_alloc_bytes_all_phases": 1,
        }

    rows = [row("baseline", 16, 64, 50.0), row("optimized", 16, 64, 25.0), row("optimized", 64, 64, 40.0)]
    s = checks.sweep_summary(rows, 64)
    assert s["speedup_vs_baseline_same_shape"] == {
        "optimized@b16c64": {"forward_backward": 2.0, "forward": 2.0, "backward": 2.0, "inference": 2.0}
    }
    assert s["speedup_at_batch16_chunk64"] == 2.0 and s["best_optimized"]["batch"] == 64
