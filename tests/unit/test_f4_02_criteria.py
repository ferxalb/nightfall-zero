"""F4-02 pre-registered criteria, budget plan and exposure ledger (torch-free; test-only numbers, no corpus)."""

import copy

import pytest

from rina.training import f4_02_criteria as C

DOMS = ("programming", "legal", "narrative_essays", "natural_sciences")


def run_of(gain_prog, gain_other, steps, flops_per_update, kind="global_replay", gap=0.5, start=5.0):
    """Synthetic run: CE of every domain falls linearly to the given total gain at the last step."""
    last = steps[-1]
    ev, ledger = {}, {}
    for s in steps:
        f = s / last
        by = {d: {"ce": start - f * (gain_prog if d == "programming" else gain_other)} for d in DOMS}
        ev[s] = {
            "ce": sum(v["ce"] for v in by.values()) / 4,
            "by_domain": by,
            "train_probe": {d: {"ce": by[d]["ce"] - gap} for d in DOMS},
        }
        ledger[s] = {"train_flops": s * flops_per_update, "replay_tokens": s * 100}
    diag = {s: {"load_sum_min": 1.0, "load_sum_max": 1.0, "child_load": [0.05, 0.04]} for s in steps}
    return {
        "kind": kind, "eval": ev, "ledger": ledger, "diag": diag, "preservation": [{"max_abs_logit_delta": 0.0}], "growth_phase_originals_unchanged": True,
        "integrity": {"causality_max_abs_diff": 0.0, "roundtrip_bit_identical": True, "topology_digest_verified": True}, "interference": [{"cosine": {"legal": 0.2, "narrative_essays": -0.1}}],
    }  # fmt: skip


def seed_result(l3=0.25, l4=0.20, g3=0.04, g4=0.04, gap3=0.5, gap4=0.5, l2=0.21, g2=0.04):
    steps1 = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300]
    r1 = run_of(0.218, 0.03, steps1, 6.0)
    steps3 = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360]
    r3 = run_of(l3, g3, steps3, 6.0, "grow_global", gap3)
    steps4 = [*steps1, 321]
    r4 = run_of(l4, g4, steps4, 6.0, "global_replay", gap4)
    for s in steps4:  # A4 FLOPs reach A3's total
        r4["ledger"][s]["train_flops"] = s * 6.0 * (360 * 6.0 / (321 * 6.0))
    steps2 = [*range(0, 511, 30), 513]
    r2 = run_of(l2 * 513 / 300, g2 * 513 / 300, steps2, 3.75)  # at 300 updates: l2
    runs = {C.A1: r1, C.A2: r2, C.A3: r3, C.A4: r4}
    for r in runs.values():
        r["interference"] = [{"cosine": {"legal": 0.2, "narrative_essays": -0.1}}]
    return {"runs": runs, "baseline": {"ce": 5.0}, "f3a_checkpoint_unchanged": True}


def test_digest_binds_thresholds_and_arm_names():
    d = C.thresholds_digest()
    assert len(d) == 64 and d == C.thresholds_digest()
    C.THRESHOLDS["growth_min_learning_gain"] = 0.011
    try:
        assert C.thresholds_digest() != d
    finally:
        C.THRESHOLDS["growth_min_learning_gain"] = 0.010
    assert C.thresholds_digest() == d and len(set(C.ARM_NAMES)) == 4


def test_planned_budget_matches_the_registered_design():
    a1, a2, a3, a4 = (C.planned_budget(a) for a in C.ARM_NAMES)
    assert a1["budget_units"] == 1800 and a3["growth_updates"] == 60
    assert a3["budget_units"] == 60 * 2 + 300 * 6 + 4  # growth phase + global phase + calibration forwards
    assert a4["global_updates"] == 321 and a4["budget_units"] >= a3["budget_units"] > a1["budget_units"]
    assert (
        a2["budget_units"] >= a3["budget_units"] and a2["global_updates"] > C.REFERENCE_UPDATES * 1.5
    )  # cheaper per update, so it runs longer


def test_eval_schedule_always_includes_start_end_and_every_30():
    assert C.eval_updates(300) == [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300]
    assert C.eval_updates(321)[-2:] == [300, 321] and C.eval_updates(360)[2] == 60 and C.eval_updates(513)[-1] == 513


def test_exposure_split_by_epoch_and_prior_exposure():
    s = C.split_exposure([0, 0, 1, 2], [10, 20, 30, 40])
    assert s == {"first_pass": 30, "repeated": 70, "total": 100}
    with pytest.raises(ValueError):
        C.split_exposure([0], [1, 2])
    p = C.f3a_prior_exposure(
        {
            "passes_over_training_data": 4.9,
            "unique_supervised_exposures": 100,
            "repeated_supervised_exposures": 400,
            "supervised_target_exposures": 500,
        }
    )
    assert p["repeated_share"] == 0.8 and p["tokens_never_seen_by_the_checkpoint_available_for_training"] == 0


def test_gains_separate_adaptation_from_generic_improvement():
    g = C.gains(run_of(0.2, 0.05, [0, 300], 6.0), 300)
    assert g["learning"] == pytest.approx(0.2) and g["generic_gain"] == pytest.approx(0.05)
    assert g["specific_gain"] == pytest.approx(0.15) and g["forgetting"] == pytest.approx(-0.05)


def test_interpolation_at_equal_flops_does_not_extrapolate():
    pts = [(0.0, 0, 0.0), (10.0, 10, 1.0), (20.0, 20, 3.0)]
    assert (
        C.at_flops(pts, 15.0) == pytest.approx(2.0) and C.at_flops(pts, 25.0) is None and C.at_flops(pts, -1.0) is None
    )


def test_judge_growth_advantage_requires_every_criterion_in_every_seed():
    good = {s: seed_result() for s in (1, 2, 3)}
    v = C.judge(good)["verdict"]
    assert (
        v["growth"] == "advantage supported" and v["reduced_replay"] == "viable" and v["reproduction"] == "not checked"
    )
    one_bad = {**good, 3: seed_result(l3=0.205)}  # learning gain 0.005 < 0.010 in one seed
    assert C.judge(one_bad)["verdict"]["growth"] == "not supported (mixed)"
    memorising = {s: seed_result(gap3=0.6) for s in (1, 2, 3)}  # generalisation gap grows by 0.10 > 0.02
    assert C.judge(memorising)["verdict"]["growth"] == "not supported (mixed)"
    forgetting = {
        s: seed_result(g3=0.02) for s in (1, 2, 3)
    }  # other domains improve 0.02 less than in A4 = extra forgetting 0.02 > 0.005
    assert C.judge(forgetting)["verdict"]["growth"] == "not supported (mixed)"


def test_judge_keeps_the_negative_result():
    neg = {s: seed_result(l3=0.19, l4=0.20) for s in (1, 2, 3)}
    out = C.judge(neg)
    assert out["verdict"]["growth"] == "no advantage (growth <= continued training)"
    assert all(p["growth"]["learning_gain"] < 0 for p in out["per_seed"].values())


def test_judge_reduced_replay_and_integrity_failures_are_reported():
    bad = {s: seed_result(l2=0.15) for s in (1, 2, 3)}  # 0.15/0.218 < 0.90
    assert C.judge(bad)["verdict"]["reduced_replay"] == "not viable"
    broken = {s: seed_result() for s in (1, 2, 3)}
    broken[2]["runs"][C.A3]["preservation"] = [{"max_abs_logit_delta": 1e-3}]
    out = C.judge(broken)
    assert not out["per_seed"][2]["integrity_ok"] and out["verdict"]["growth"] == "not supported (mixed)"
    moved = copy.deepcopy(broken)
    moved[2]["f3a_checkpoint_unchanged"] = False
    assert not C.judge(moved)["per_seed"][2]["integrity_ok"]


def test_reproduction_check_uses_the_f4_01_arm():
    res = {s: seed_result() for s in (1, 2, 3)}
    for r in res.values():
        r["f4_01_a4"] = {
            "eval": {
                s: {
                    "by_domain": {d: {"ce": v["ce"] + 1e-5} for d, v in r["runs"][C.A1]["eval"][s]["by_domain"].items()}
                }
                for s in (60, 120, 180, 240, 300)
            }
        }
    assert C.judge(res)["verdict"]["reproduction"] == "reproduced"
    res[1]["f4_01_a4"]["eval"][300]["by_domain"]["legal"]["ce"] += 0.01
    assert C.judge(res)["verdict"]["reproduction"] == "NOT reproduced"


def test_gradient_summary_reports_conflict_share():
    s = C.gradient_summary({"interference": [{"cosine": {"a": 0.5, "b": -0.2}}, {"cosine": {"a": 0.1, "b": 0.3}}]})
    assert (
        s["conflict_share"] == {"a": 0.0, "b": 0.5}
        and s["mean_cosine"]["a"] == pytest.approx(0.3)
        and C.gradient_summary({})["n_probes"] == 0
    )
