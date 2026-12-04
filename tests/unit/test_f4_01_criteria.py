"""F4-01 pre-registered criteria and plan binding (torch-free: runs without torch)."""

import json

import pytest

from rina.training import f4_01_criteria as C

# ------------------------------------------------------------------ torch-free: criteria


def run_dict(ce_by_step, *, child_load=0.05, preservation=0.0, **over):
    """A synthetic arm result: ce_by_step = {step: (programming_ce, other_ce)}."""
    out = {
        "eval": {s: {"ce": (p + 3 * o) / 4, "by_domain": {"programming": {"ce": p}, "a": {"ce": o}, "b": {"ce": o}, "c": {"ce": o}}} for s, (p, o) in ce_by_step.items()},
        "diag": {s: {"child_load": [child_load, child_load], "load_sum_min": 1.0, "load_sum_max": 1.0} for s in ce_by_step if s},
        "preservation": [{"max_abs_logit_delta": preservation}], "frozen_unchanged": True,
        "integrity": {"causality_max_abs_diff": 0.0, "eval_deterministic": True, "roundtrip_bit_identical": True, "topology_digest_verified": True},
    }  # fmt: skip
    out.update(over)
    return out


CONTROL = {0: (3.0, 2.0), 150: (2.98, 2.01), 300: (2.96, 2.02)}  # learning 0.04, forgetting 0.02


def test_thresholds_are_fixed_and_digest_is_stable():
    assert C.THRESHOLDS["learning_ratio_min"] == 2.0 and C.THRESHOLDS["seeds_required"] == 3
    assert C.thresholds_digest() == C.thresholds_digest() and len(C.thresholds_digest()) == 64


def test_learning_forgetting_definitions_match_h1():
    r = run_dict(CONTROL)
    learn, forget = C.learning_forgetting(r, 300)
    assert learn == pytest.approx(0.04) and forget == pytest.approx(0.02)
    as_json = json.loads(json.dumps(r))  # keys become strings after a JSON round trip
    assert C.learning_forgetting(as_json, 300) == (learn, forget)


def test_judge_arm_pass_and_each_failure_is_named():
    control = run_dict(CONTROL)
    good = run_dict(
        {0: (3.0, 2.0), 150: (2.95, 2.01), 300: (2.90, 2.015)}
    )  # learning 0.10 (2.5x), forgetting 0.015 <= 0.02
    j = C.judge_arm(good, control, baseline_ce=2.25)
    assert j["all_ok"] and j["learning_ratio"] == pytest.approx(2.5) and j["forgetting_margin"] == pytest.approx(0.005)
    cases = {
        "learning_ratio_ok": run_dict({0: (3.0, 2.0), 300: (2.93, 2.015)}),  # 1.75x
        "forgetting_ok": run_dict({0: (3.0, 2.0), 300: (2.90, 2.03)}),
        "preservation_ok": run_dict({0: (3.0, 2.0), 300: (2.90, 2.015)}, preservation=1e-3),
        "child_load_ok": run_dict({0: (3.0, 2.0), 150: (2.95, 2.01), 300: (2.90, 2.015)}, child_load=0.001),
        "frozen_unchanged": run_dict({0: (3.0, 2.0), 300: (2.90, 2.015)}, frozen_unchanged=False),
        "baseline_ok": run_dict({0: (3.1, 2.0), 300: (2.90, 2.015)}),
    }
    for key, run in cases.items():
        got = C.judge_arm(run, control, baseline_ce=2.25)
        assert not got["all_ok"] and key in got["failed"], key
    bad_int = run_dict({0: (3.0, 2.0), 300: (2.90, 2.015)})
    bad_int["integrity"]["causality_max_abs_diff"] = 1e-2
    assert "causality_ok" in C.judge_arm(bad_int, control, 2.25)["failed"]
    bad_top1 = run_dict({0: (3.0, 2.0), 150: (2.95, 2.01), 300: (2.90, 2.015)})
    bad_top1["diag"][150]["load_sum_max"] = 1.2
    assert "top1_ok" in C.judge_arm(bad_top1, control, 2.25)["failed"]


def test_a_child_that_receives_nothing_fails_even_if_it_learns():
    control = run_dict(CONTROL)
    starved = run_dict({0: (3.0, 2.0), 150: (2.95, 2.01), 300: (2.90, 2.015)}, child_load=0.0)
    got = C.judge_arm(starved, control, 2.25)
    assert not got["child_load_ok"] and got["child_load_min"] == 0.0


def test_frontier_interpolation_has_no_extrapolation_and_compares_at_levels():
    pts = [(0.0, 0.0), (0.1, 0.1), (0.2, 0.4)]
    assert C.forgetting_at(pts, 0.05) == pytest.approx(0.05) and C.forgetting_at(pts, 0.15) == pytest.approx(0.25)
    assert C.forgetting_at(pts, 0.3) is None and C.forgetting_at(pts, -0.1) is None
    better = [(0.0, 0.0), (0.2, 0.2)]
    cmp = C.frontier_compare(better, pts)
    assert cmp["comparable"] and cmp["share_not_worse"] == 1.0 and len(cmp["levels"]) == C.THRESHOLDS["frontier_levels"]
    worse = [(0.0, 0.0), (0.2, 0.9)]
    assert C.frontier_compare(worse, pts)["share_not_worse"] < 1.0
    assert (
        C.frontier_compare([(0.0, 0.0), (0.0005, 0.0)], pts)["comparable"] is False
    )  # overlap narrower than the registered minimum


def full_seed(ratio_ok=True):
    mk = lambda f: {0: (3.0, 2.0), 60: (3 - 0.2 * f, 2.0 + 0.1 * f), 300: (3 - f, 2.0 + 0.5 * f)}  # noqa: E731
    runs = {
        C.CONTROL: run_dict(mk(0.04)), C.CONTROL_HIGH_LR: run_dict(mk(0.2)), C.GLOBAL_REPLAY: run_dict(mk(0.5)),
        "a2_subrouter_lr3e-4": run_dict({0: (3.0, 2.0), 60: (2.97, 2.001), 300: (2.9 if ratio_ok else 2.98, 2.005)}),
        "a3_subrouter_explore_lr3e-4": run_dict({0: (3.0, 2.0), 60: (2.97, 2.001), 300: (2.9, 2.005)}),
        "a2b_subrouter_lr1e-3": run_dict(mk(0.3)), "a3b_subrouter_explore_lr1e-3": run_dict(mk(0.3)),
    }  # fmt: skip
    return {"runs": runs, "baseline": {"ce": 2.25}, "f3a_checkpoint_unchanged": True}


def test_judge_needs_three_seeds_and_every_criterion():
    seeds = {s: full_seed() for s in (1, 2, 3)}
    out = C.judge(seeds)
    assert out["verdict"]["a2_subrouter_lr3e-4"] == "criteria met" and out["thresholds_digest"] == C.thresholds_digest()
    two = C.judge({1: full_seed(), 2: full_seed()})
    assert two["verdict"]["a2_subrouter_lr3e-4"] == "criteria NOT met"  # two seeds are not enough
    seeds[3] = full_seed(ratio_ok=False)
    assert C.judge(seeds)["verdict"]["a2_subrouter_lr3e-4"] == "criteria NOT met"
    seeds[3] = {**full_seed(), "f3a_checkpoint_unchanged": False}
    assert C.judge(seeds)["verdict"]["a2_subrouter_lr3e-4"] == "criteria NOT met"
    assert set(out["frontier"]) == set(C.FRONTIER_CANDIDATES) and all(
        set(v) == {1, 2, 3} for v in out["frontier"].values()
    )


# ------------------------------------------------------------------ torch-free: plan and authorization binding


def test_plan_bounds_and_refusals(tmp_path):
    from decimal import Decimal

    from infra.modal import f4_01_plan as p

    r = p.budget_report()
    assert (
        Decimal(str(r["worst_case_total_usd"])) <= p.LIMIT_USD
        and len(r["jobs"]) == 3
        and r["expected_total_usd"] < r["worst_case_total_usd"]
    )
    assert all(j["timeout_s"] == 900 for j in r["jobs"].values())
    assert all(pl.gpu == "A100-80GB" and pl.max_retries == 0 and pl.kind == "gpu" for pl in p.PLANS.values())
    root = __import__("pathlib").Path(__file__).resolve().parents[2]
    assert set(p.execution_sources(root)) == set(p.SOURCES) and all((root / s).exists() for s in p.SOURCES)
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"action": p.ACTION, "owner": p.OWNER}))
    with pytest.raises(PermissionError):
        p.require_approval(f, 20261210, root)  # unsigned: refused
