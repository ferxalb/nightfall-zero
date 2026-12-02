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
    assert {(x["batch"], x["chunk_size"]) for x in opt} >= {(1, 8), (2, 8), (2, 4)}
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
