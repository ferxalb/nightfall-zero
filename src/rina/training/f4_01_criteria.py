# ruff: noqa: E501
"""F4-01 pre-registered criteria and their evaluation (torch-free, so it is tested everywhere and used by the analysis script).

The thresholds below were fixed BEFORE any F4-01 training (research/f4/f4-01-preregistration.md; their digest is bound by the owner's authorization). Nothing here
reads data. ``judge`` takes the per-seed results written by ``rina.training.f4_01.run_seed`` and returns every criterion for every candidate arm and seed, pass
or fail, with the margins. A criterion is never dropped or re-defined after the fact; a failing one is reported as failing.
"""

from __future__ import annotations

import hashlib
import json

ADAPT_DOMAIN = "programming"
CONTROL = (
    "a1_h1c_child_lr3e-4"  # H1c branching, fixed random gate: the primary paired control (same code path, same batches)
)
CONTROL_HIGH_LR = (
    "a1b_h1c_child_lr1e-3"  # same, higher lr: extends the control's learning range for the frontier comparison
)
GLOBAL_REPLAY = "a4_global_replay_lr1e-4"
CANDIDATES = ("a2_subrouter_lr3e-4", "a3_subrouter_explore_lr3e-4")
FRONTIER_CANDIDATES = (*CANDIDATES, "a2b_subrouter_lr1e-3", "a3b_subrouter_explore_lr1e-3")
FINAL_STEP = 300

THRESHOLDS = {
    "learning_ratio_min": 2.0,  # learning(candidate) / learning(CONTROL), every seed (paired)
    "forgetting_budget": "forgetting(candidate) <= forgetting(CONTROL) of the same seed, at the final step",
    "max_logit_delta_at_branching": 1e-6,  # function preservation when a child is incorporated (H1c measured exactly 0.0)
    "min_child_load": 0.005,  # every new expert holds >= 0.5% of the validation tokens (mean over loops) at every evaluation from update 100 on
    "min_child_load_from_step": 100,
    "top1_load_sum_tolerance": 1e-5,  # every token computed by exactly one expert: sum of loads == 1
    "causality_max_abs_diff": 1e-4,  # logits at positions <= t unchanged when tokens > t are changed
    "baseline_ce_tolerance": 1e-9,  # step-0 evaluation of every arm equals the shared baseline (no regression at incorporation)
    "frontier_levels": 5,  # comparable-learning levels, evenly spaced over the overlap of the two curves
    "frontier_min_overlap": 0.002,  # CE units: an overlap narrower than this is reported as "not comparable"
    "seeds_required": 3,
}


def thresholds_digest() -> str:
    return hashlib.sha256(json.dumps(THRESHOLDS, sort_keys=True).encode()).hexdigest()


def _at(d, step):
    return d[step] if step in d else d[str(step)]


def learning_forgetting(run: dict, step: int, adapt_domain: str = ADAPT_DOMAIN) -> tuple[float, float]:
    """Learning = CE drop on the adaptation domain; forgetting = mean CE rise over the other validation domains (same definitions as H1/H1b/H1c)."""
    e0, e1 = _at(run["eval"], 0)["by_domain"], _at(run["eval"], step)["by_domain"]
    others = [d for d in e0 if d != adapt_domain]
    return e0[adapt_domain]["ce"] - e1[adapt_domain]["ce"], sum(e1[d]["ce"] - e0[d]["ce"] for d in others) / len(others)


def curve(run: dict, adapt_domain: str = ADAPT_DOMAIN) -> list[tuple[float, float]]:
    """(learning, forgetting) at every evaluated step, origin included, sorted by learning."""
    steps = sorted(int(k) for k in run["eval"])
    return sorted(learning_forgetting(run, s, adapt_domain) for s in steps)


def forgetting_at(points: list[tuple[float, float]], level: float) -> float | None:
    """Forgetting at a learning ``level`` by linear interpolation between the two neighbouring measured points; None outside the measured range (no extrapolation)."""
    pts = sorted(points)
    if not pts or level < pts[0][0] or level > pts[-1][0]:
        return None
    for (l0, f0), (l1, f1) in zip(pts, pts[1:], strict=False):
        if l0 <= level <= l1:
            return f0 if l1 == l0 else f0 + (f1 - f0) * (level - l0) / (l1 - l0)
    return pts[-1][1]


def frontier_compare(
    candidate: list,
    control: list,
    levels: int = THRESHOLDS["frontier_levels"],
    min_overlap: float = THRESHOLDS["frontier_min_overlap"],
) -> dict:
    """Forgetting of both curves at ``levels`` evenly spaced learning levels over the overlap of their measured learning ranges (origin excluded from the lower end:
    levels start above 0). ``candidate_not_worse`` = share of levels where the candidate forgets no more than the control."""
    lo = max(min(p[0] for p in candidate), min(p[0] for p in control), 0.0)
    hi = min(max(p[0] for p in candidate), max(p[0] for p in control))
    if hi - lo < min_overlap:
        return {"comparable": False, "overlap": [lo, hi], "levels": []}
    grid = [lo + (hi - lo) * (i + 1) / levels for i in range(levels)]
    rows = []
    for lv in grid:
        fc, f0 = forgetting_at(candidate, lv), forgetting_at(control, lv)
        rows.append(
            {"learning": lv, "candidate_forgetting": fc, "control_forgetting": f0, "candidate_not_worse": fc <= f0}
        )
    return {
        "comparable": True,
        "overlap": [lo, hi],
        "levels": rows,
        "share_not_worse": sum(r["candidate_not_worse"] for r in rows) / len(rows),
    }


def _child_loads(diag: dict) -> list[float]:
    return list(diag.get("child_load", []))  # per child: validation load, mean over loops


def judge_arm(run: dict, control: dict, baseline_ce: float, adapt_domain: str = ADAPT_DOMAIN) -> dict:
    """Every pre-registered criterion for one candidate arm in one seed."""
    t = THRESHOLDS
    learn, forget = learning_forgetting(run, FINAL_STEP, adapt_domain)
    c_learn, c_forget = learning_forgetting(control, FINAL_STEP, adapt_domain)
    ratio = learn / c_learn if c_learn > 0 else float("inf") if learn > 0 else 0.0
    diag = {int(k): v for k, v in run["diag"].items()}
    loads = {s: min(_child_loads(d), default=0.0) for s, d in diag.items() if s >= t["min_child_load_from_step"]}
    integrity = run["integrity"]
    out = {
        "learning": learn, "forgetting": forget, "control_learning": c_learn, "control_forgetting": c_forget, "learning_ratio": ratio,
        "learning_ratio_ok": ratio >= t["learning_ratio_min"], "forgetting_ok": forget <= c_forget, "forgetting_margin": c_forget - forget,
        "preservation_ok": all(p["max_abs_logit_delta"] <= t["max_logit_delta_at_branching"] for p in run["preservation"]),
        "frozen_unchanged": bool(run["frozen_unchanged"]),
        "child_load_min": min(loads.values(), default=0.0), "child_load_ok": bool(loads) and min(loads.values()) >= t["min_child_load"],
        "top1_ok": all(abs(d["load_sum_min"] - 1.0) <= t["top1_load_sum_tolerance"] and abs(d["load_sum_max"] - 1.0) <= t["top1_load_sum_tolerance"] for d in diag.values()),
        "causality_ok": integrity["causality_max_abs_diff"] <= t["causality_max_abs_diff"],
        "eval_deterministic": bool(integrity["eval_deterministic"]),
        "persistence_ok": bool(integrity["roundtrip_bit_identical"]) and bool(integrity["topology_digest_verified"]),
        "baseline_ok": abs(_at(run["eval"], 0)["ce"] - baseline_ce) <= t["baseline_ce_tolerance"],
    }  # fmt: skip
    keys = (
        "learning_ratio_ok",
        "forgetting_ok",
        "preservation_ok",
        "frozen_unchanged",
        "child_load_ok",
        "top1_ok",
        "causality_ok",
        "eval_deterministic",
        "persistence_ok",
        "baseline_ok",
    )
    out["all_ok"] = all(out[k] for k in keys)
    out["failed"] = [k for k in keys if not out[k]]
    return out


def judge(results: dict[int, dict]) -> dict:
    """``results``: seed -> run_seed output (``runs`` keyed by arm name, ``baseline``, ``f3a_checkpoint_unchanged``). Returns per-arm, per-seed criteria, the
    frontier comparisons and the verdict. The verdict is "met" for an arm only if every criterion holds in every seed AND three seeds were run."""
    out: dict = {"thresholds_digest": thresholds_digest(), "seeds": sorted(results), "arms": {}, "frontier": {}}
    for arm in CANDIDATES:
        per_seed = {}
        for seed, res in results.items():
            runs = res["runs"]
            j = judge_arm(runs[arm], runs[CONTROL], res["baseline"]["ce"], res.get("adapt_domain", ADAPT_DOMAIN))
            j["f3a_unchanged"] = bool(res["f3a_checkpoint_unchanged"])
            j["all_ok"] = j["all_ok"] and j["f3a_unchanged"]
            per_seed[seed] = j
        out["arms"][arm] = {
            "per_seed": per_seed,
            "met": len(per_seed) == THRESHOLDS["seeds_required"] and all(v["all_ok"] for v in per_seed.values()),
        }
    for arm in FRONTIER_CANDIDATES:
        out["frontier"][arm] = {}
        for seed, res in results.items():
            runs = res["runs"]
            cand = curve(runs[arm])
            out["frontier"][arm][seed] = {
                "vs_h1c": frontier_compare(cand, curve(runs[CONTROL]) + curve(runs[CONTROL_HIGH_LR])),
                "vs_global_replay": frontier_compare(cand, curve(runs[GLOBAL_REPLAY])),
            }
    out["verdict"] = {arm: ("criteria met" if v["met"] else "criteria NOT met") for arm, v in out["arms"].items()}
    return out
