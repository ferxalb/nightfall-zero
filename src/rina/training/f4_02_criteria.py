# ruff: noqa: E501
"""F4-02 pre-registered hypotheses, thresholds and their evaluation (torch-free: tested everywhere, used by the analysis script).

Fixed BEFORE any F4-02 training (research/f4/f4-02-preregistration.md); the owner's authorization binds ``thresholds_digest()``. Nothing here reads data.
``judge`` consumes the per-seed ``f4-02-result.json`` and returns every criterion for every hypothesis and seed, passing or failing, with margins. A criterion is
never dropped or redefined after the fact; a failing one is reported as failing; every negative result is kept.

Terms (all CE in nats, validation split, per domain; ``programming`` is the adaptation domain):
  learning L(t)    = CE0(programming) - CE_t(programming)
  generic gain G(t) = mean over the 3 other domains of CE0 - CE_t   (= -forgetting; > 0 means the other domains IMPROVE)
  specific gain S  = L - G  (adaptation-domain gain net of what generic extra training gives every domain: separates "the checkpoint is under-trained" from
                     "the arm acquired something specific to the new domain")
"""

from __future__ import annotations

import hashlib
import json
import math

ADAPT_DOMAIN = "programming"
A1, A2, A3, A4 = (
    "g1_replay_full_lr1e-4",
    "g2_replay_quarter_lr1e-4",
    "g3_grow_then_global_replay_lr1e-4",
    "g4_global_no_growth_matched_lr1e-4",
)
ARM_NAMES = (A1, A2, A3, A4)
F4_01_A4 = "a4_global_replay_lr1e-4"  # the F4-01 arm that A1 replicates
REFERENCE_UPDATES = 300  # global-adaptation updates of A1 and A3 (as F4-01 a4)
GROWTH_UPDATES = 60  # A3 only: child-only updates before the global phase
GROWTH_LR = 3e-4  # H1c / F4-01 a1 child-only lr
GLOBAL_LR = 1e-4  # F4-01 a4
REPLAY_FRACTION_REDUCED = 0.25  # A2: rows of the replay microbatch relative to the full replay microbatch
CALIBRATION_BATCHES = (
    4  # growth: adaptation train batches used to choose the branched experts and the gate bias (as F4-01)
)
EVAL_EVERY = 30  # intermediate evaluation cadence, in optimizer updates; the final update is always evaluated
PROBE_EVERY = 30  # gradient-interference probe cadence (global phase)
GROWTH_STREAM_OFFSET = (
    600  # adaptation stream index of the growth phase (> every global-phase index of every arm; disjoint from them)
)
TRAIN_UNITS = {
    "child_only": 2.0,
    "global": 3.0,
}  # forward + activation gradients (+ weight gradients of everything): the H1 / F4-01 convention

THRESHOLDS = {
    # H0 reproduction: A1 replicates F4-01 a4 (same checkpoint, batches, optimizer, schedule)
    "reproduction_max_abs_ce_diff": 1e-3,  # |CE(A1) - CE(F4-01 a4)|, every validation domain, every update in {60,120,180,240,300}
    # H1 reduced replay (A2 vs A1, 300 global updates, equal new-data batches)
    "reduced_replay_min_learning_ratio": 0.90,  # L(A2)/L(A1)
    "reduced_replay_max_extra_forgetting": 0.010,  # F(A2) - F(A1) <= 0.010 CE, F = mean CE rise of the 3 other domains
    # H2 growth advantage over continued training of the existing capacity (A3 vs A4, equal analytic compute)
    "growth_min_learning_gain": 0.010,  # L(A3) - L(A4) >= 0.010 CE
    "growth_min_specific_gain": 0.010,  # S(A3) - S(A4) >= 0.010 CE
    "growth_max_extra_forgetting": 0.005,  # F(A3) - F(A4) <= 0.005 CE
    "growth_max_generalization_gap_increase": 0.020,  # (val - train-probe CE of programming) of A3 minus that of A4 <= 0.020 (the gain must not be memorisation)
    # integrity
    "max_logit_delta_at_growth": 1e-6,
    "min_child_load": 0.005,  # every grown child holds >= 0.5% of validation tokens at every evaluation of the global phase
    "top1_load_sum_tolerance": 1e-5,
    "causality_max_abs_diff": 1e-4,
    "baseline_ce_tolerance": 1e-9,  # step-0 evaluation of every arm equals the shared baseline
    "compute_match_tolerance": 0.02,  # |FLOPs(A4)/FLOPs(A3) - 1| <= 2% and FLOPs(A4) >= FLOPs(A3); A2 final FLOPs >= FLOPs(A1) likewise
    "seeds_required": 3,
}


def thresholds_digest() -> str:
    return hashlib.sha256(
        json.dumps({"thresholds": THRESHOLDS, "arms": ARM_NAMES}, sort_keys=True).encode()
    ).hexdigest()


# ------------------------------------------------------------------------------------------------------------------- planning
def per_update_batch_units(replay_fraction: float, phase: str) -> float:
    """Analytic training cost of one update in units of (one adaptation batch's supervised tokens x forward FLOPs/token): a global update trains on the adaptation
    batch plus ``replay_fraction`` of a replay batch at 3 units; a child-only update trains on the adaptation batch at 2 units."""
    return (1.0 + replay_fraction) * TRAIN_UNITS["global"] if phase == "global" else TRAIN_UNITS["child_only"]


def planned_budget(arm: str) -> dict:
    """Planned updates and analytic budget in batch units, from the registered design (the executed FLOPs use the real supervised token counts)."""
    ref = REFERENCE_UPDATES * per_update_batch_units(1.0, "global")
    a3 = (
        GROWTH_UPDATES * per_update_batch_units(1.0, "child_only")
        + REFERENCE_UPDATES * per_update_batch_units(1.0, "global")
        + CALIBRATION_BATCHES
    )  # + the calibration forwards (1 unit each: forward only)
    if arm == A1:
        return {"growth_updates": 0, "global_updates": REFERENCE_UPDATES, "budget_units": ref}
    if arm == A3:
        return {"growth_updates": GROWTH_UPDATES, "global_updates": REFERENCE_UPDATES, "budget_units": a3}
    if arm == A4:  # no growth, full replay, the smallest number of updates whose analytic budget is >= A3's
        n = math.ceil(a3 / per_update_batch_units(1.0, "global"))
        return {"growth_updates": 0, "global_updates": n, "budget_units": n * per_update_batch_units(1.0, "global")}
    if (
        arm == A2
    ):  # reduced replay, cheaper per update: run until the budget reaches A3's, which also passes A1's (equal-data point is at update 300)
        n = math.ceil(a3 / per_update_batch_units(REPLAY_FRACTION_REDUCED, "global"))
        return {
            "growth_updates": 0,
            "global_updates": n,
            "budget_units": n * per_update_batch_units(REPLAY_FRACTION_REDUCED, "global"),
        }
    raise KeyError(arm)


def eval_updates(total_updates: int) -> list[int]:
    """Evaluations at 0, every EVAL_EVERY updates and the final update (counted over ALL optimizer updates of the arm, growth phase included)."""
    return sorted({0, *range(EVAL_EVERY, total_updates + 1, EVAL_EVERY), total_updates})


# ------------------------------------------------------------------------------------------------------------------- exposure ledger
def split_exposure(row_epochs: list[int], row_targets: list[int]) -> dict:
    """Split the supervised target tokens of one batch by the stream epoch of each row: epoch 0 = first exposure in THIS run's stream, later epochs = repeats within
    the run. (Every adaptation and replay document was ALSO seen by F3-A, 4.9 passes over the train split: see ``f3a_prior_exposure``.)"""
    if len(row_epochs) != len(row_targets):
        raise ValueError("one epoch label per row")
    first = sum(t for e, t in zip(row_epochs, row_targets, strict=True) if e == 0)
    total = sum(row_targets)
    return {"first_pass": first, "repeated": total - first, "total": total}


def f3a_prior_exposure(summary_exposure: dict) -> dict:
    """What F3-A already did to the same train split (from its committed ``summary.json['exposure']``): the F3-A snapshot has NO train token that the F3-A checkpoint
    has not been trained on, so every F4-02 training token is a repeated exposure relative to the checkpoint."""
    e = summary_exposure
    return {
        "passes_over_train_split": e["passes_over_training_data"],
        "unique_supervised_positions": e["unique_supervised_exposures"],
        "repeated_supervised_exposures": e["repeated_supervised_exposures"],
        "repeated_share": e["repeated_supervised_exposures"] / e["supervised_target_exposures"],
        "tokens_never_seen_by_the_checkpoint_available_for_training": 0,
    }


# ------------------------------------------------------------------------------------------------------------------- measures
def _at(d, step):
    return d[step] if step in d else d[str(step)]


def gains(run: dict, step: int, adapt_domain: str = ADAPT_DOMAIN) -> dict:
    """L, G, S, F and per-domain CE change (positive = CE fell = improved) at ``step``."""
    e0, e1 = _at(run["eval"], 0)["by_domain"], _at(run["eval"], step)["by_domain"]
    per = {d: e0[d]["ce"] - e1[d]["ce"] for d in e0}
    others = [d for d in per if d != adapt_domain]
    g = sum(per[d] for d in others) / len(others)
    return {
        "learning": per[adapt_domain],
        "generic_gain": g,
        "specific_gain": per[adapt_domain] - g,
        "forgetting": -g,
        "per_domain_gain": per,
        "global_ce_gain": _at(run["eval"], 0)["ce"] - _at(run["eval"], step)["ce"],
    }


def final_step(run: dict) -> int:
    return max(int(k) for k in run["eval"])


def curve(run: dict, key: str = "learning") -> list[tuple[float, float, float]]:
    """(cumulative analytic training FLOPs, update, measure) at every evaluated step."""
    pts = []
    for s in sorted(int(k) for k in run["eval"]):
        pts.append((float(_at(run["ledger"], s)["train_flops"]), s, gains(run, s)[key]))
    return pts


def at_flops(points: list[tuple[float, float, float]], target: float) -> float | None:
    """Measure at cumulative FLOPs ``target`` by linear interpolation between neighbouring evaluations; None outside the measured range (no extrapolation)."""
    pts = sorted(points)
    if target < pts[0][0] or target > pts[-1][0]:
        return None
    for (f0, _, m0), (f1, _, m1) in zip(pts, pts[1:], strict=False):
        if f0 <= target <= f1:
            return m0 if f1 == f0 else m0 + (m1 - m0) * (target - f0) / (f1 - f0)
    return pts[-1][2]


def generalization_gap(run: dict, step: int, domain: str = ADAPT_DOMAIN) -> float:
    """validation CE - train-probe CE of ``domain`` (grows when the arm memorises train documents instead of generalising)."""
    ev = _at(run["eval"], step)
    return ev["by_domain"][domain]["ce"] - ev["train_probe"][domain]["ce"]


def gradient_summary(run: dict) -> dict:
    """Mean cosine between the adaptation gradient and each replay domain's gradient over the probes, share of conflicting probes (cos < 0)."""
    probes = run.get("interference", [])
    if not probes:
        return {"n_probes": 0}
    doms = sorted(probes[0]["cosine"])
    return {
        "n_probes": len(probes),
        "mean_cosine": {d: sum(p["cosine"][d] for p in probes) / len(probes) for d in doms},
        "conflict_share": {d: sum(p["cosine"][d] < 0 for p in probes) / len(probes) for d in doms},
        "mean_cosine_all": sum(p["cosine"][d] for p in probes for d in doms) / (len(probes) * len(doms)),
    }


# ------------------------------------------------------------------------------------------------------------------- judgement
def judge_seed(res: dict) -> dict:
    """Every pre-registered criterion for one seed. ``res`` = the run_seed output (``runs`` keyed by arm, ``baseline``, ``f3a_checkpoint_unchanged``, optional ``f4_01_a4``)."""
    t, runs = THRESHOLDS, res["runs"]
    r1, r2, r3, r4 = (runs[a] for a in ARM_NAMES)
    out: dict = {}
    # H0 reproduction (needs the F4-01 a4 evaluations, committed in research/f4/results)
    ref = res.get("f4_01_a4")
    if ref is None:
        out["reproduction"] = {"available": False, "ok": None}
    else:
        diffs = {
            str(s): max(
                abs(_at(r1["eval"], s)["by_domain"][d]["ce"] - _at(ref["eval"], s)["by_domain"][d]["ce"])
                for d in _at(ref["eval"], s)["by_domain"]
            )
            for s in (60, 120, 180, 240, 300)
        }
        out["reproduction"] = {
            "available": True,
            "max_abs_ce_diff_by_step": diffs,
            "ok": max(diffs.values()) <= t["reproduction_max_abs_ce_diff"],
        }
    # H1 reduced replay at equal new-data batches (update 300)
    g1, g2 = gains(r1, REFERENCE_UPDATES), gains(r2, REFERENCE_UPDATES)
    ratio = g2["learning"] / g1["learning"] if g1["learning"] > 0 else float("inf") if g2["learning"] > 0 else 0.0
    out["reduced_replay"] = {
        "learning_a1": g1["learning"], "learning_a2": g2["learning"], "learning_ratio": ratio, "forgetting_a1": g1["forgetting"], "forgetting_a2": g2["forgetting"],
        "extra_forgetting": g2["forgetting"] - g1["forgetting"], "ratio_ok": ratio >= t["reduced_replay_min_learning_ratio"],
        "forgetting_ok": g2["forgetting"] - g1["forgetting"] <= t["reduced_replay_max_extra_forgetting"],
        "replay_tokens_a1": _at(r1["ledger"], REFERENCE_UPDATES)["replay_tokens"], "replay_tokens_a2": _at(r2["ledger"], REFERENCE_UPDATES)["replay_tokens"],
        "equal_compute": {  # A2 run on to A1's compute: learning at the FLOPs A1 spent in 300 updates
            "flops": float(_at(r1["ledger"], REFERENCE_UPDATES)["train_flops"]),
            "learning_a2": at_flops(curve(r2, "learning"), float(_at(r1["ledger"], REFERENCE_UPDATES)["train_flops"])), "learning_a1": g1["learning"],
        },
    }  # fmt: skip
    out["reduced_replay"]["ok"] = out["reduced_replay"]["ratio_ok"] and out["reduced_replay"]["forgetting_ok"]
    # H2 growth vs continued training of the existing capacity, at equal analytic compute (A4 was RUN to A3's budget)
    s3, s4 = final_step(r3), final_step(r4)
    f3, f4 = float(_at(r3["ledger"], s3)["train_flops"]), float(_at(r4["ledger"], s4)["train_flops"])
    g3, g4 = gains(r3, s3), gains(r4, s4)
    gap3, gap4 = generalization_gap(r3, s3), generalization_gap(r4, s4)
    growth = {
        "flops_a3": f3, "flops_a4": f4, "flops_ratio_a4_over_a3": f4 / f3, "compute_matched": f4 >= f3 and abs(f4 / f3 - 1) <= t["compute_match_tolerance"],
        "learning_a3": g3["learning"], "learning_a4": g4["learning"], "learning_gain": g3["learning"] - g4["learning"],
        "specific_a3": g3["specific_gain"], "specific_a4": g4["specific_gain"], "specific_gain": g3["specific_gain"] - g4["specific_gain"],
        "forgetting_a3": g3["forgetting"], "forgetting_a4": g4["forgetting"], "extra_forgetting": g3["forgetting"] - g4["forgetting"],
        "generalization_gap_a3": gap3, "generalization_gap_a4": gap4, "gap_increase": gap3 - gap4,
        "per_domain_gain_a3": g3["per_domain_gain"], "per_domain_gain_a4": g4["per_domain_gain"],
        "equal_data": {  # A3 vs A1 at the global-phase update 300 (identical global-phase batches): reported, not a criterion
            "learning_a3": gains(r3, GROWTH_UPDATES + REFERENCE_UPDATES)["learning"], "learning_a1": g1["learning"],
            "specific_a3": gains(r3, GROWTH_UPDATES + REFERENCE_UPDATES)["specific_gain"], "specific_a1": g1["specific_gain"],
        },
    }  # fmt: skip
    growth["learning_ok"] = growth["learning_gain"] >= t["growth_min_learning_gain"]
    growth["specific_ok"] = growth["specific_gain"] >= t["growth_min_specific_gain"]
    growth["forgetting_ok"] = growth["extra_forgetting"] <= t["growth_max_extra_forgetting"]
    growth["memorisation_ok"] = growth["gap_increase"] <= t["growth_max_generalization_gap_increase"]
    out["growth"] = growth
    # integrity (per arm)
    integ = {}
    for a in ARM_NAMES:
        r = runs[a]
        diag = {int(k): v for k, v in r["diag"].items()}
        child = {s: min(d.get("child_load", []), default=None) for s, d in diag.items() if s >= GROWTH_UPDATES}
        grown = r["kind"] == "grow_global"
        i = r["integrity"]
        integ[a] = {
            "preservation_ok": (not grown) or all(p["max_abs_logit_delta"] <= t["max_logit_delta_at_growth"] for p in r["preservation"]),
            "originals_frozen_in_growth_phase": (not grown) or bool(r["growth_phase_originals_unchanged"]),
            "child_load_ok": (not grown) or all(v is not None and v >= t["min_child_load"] for v in child.values()),
            "child_load_min": min((v for v in child.values() if v is not None), default=None) if grown else None,
            "top1_ok": all(abs(d["load_sum_min"] - 1.0) <= t["top1_load_sum_tolerance"] and abs(d["load_sum_max"] - 1.0) <= t["top1_load_sum_tolerance"] for d in diag.values()),
            "causality_ok": i["causality_max_abs_diff"] <= t["causality_max_abs_diff"],
            "persistence_ok": bool(i["roundtrip_bit_identical"]) and bool(i["topology_digest_verified"]),
            "baseline_ok": abs(_at(r["eval"], 0)["ce"] - res["baseline"]["ce"]) <= t["baseline_ce_tolerance"],
        }  # fmt: skip
    integ["f3a_unchanged"] = bool(res["f3a_checkpoint_unchanged"])
    out["integrity"] = integ
    out["integrity_ok"] = integ["f3a_unchanged"] and all(
        all(v for k, v in x.items() if k.endswith("_ok") or k.startswith("originals"))
        for a, x in integ.items()
        if a in ARM_NAMES
    )
    out["compute_matched_a2"] = float(_at(r2["ledger"], final_step(r2))["train_flops"]) >= float(
        _at(r1["ledger"], REFERENCE_UPDATES)["train_flops"]
    )
    out["gradient_interference"] = {a: gradient_summary(runs[a]) for a in ARM_NAMES}
    return out


def judge(results: dict[int, dict]) -> dict:
    """Across seeds. Verdicts (never 'proven': 3 seeds, one domain, one checkpoint family, no significance claim):
    * reduced_replay: "viable" iff both criteria hold in 3/3 seeds; "not viable" otherwise.
    * growth: "advantage supported" iff learning, specific, forgetting, memorisation criteria, compute match and integrity hold in 3/3 seeds; "no advantage (growth <= continued training)"
      iff the learning gain AND the specific gain are <= 0 in 3/3 seeds; otherwise "not supported (mixed)"."""
    per = {seed: judge_seed(res) for seed, res in results.items()}
    n_ok = len(per) == THRESHOLDS["seeds_required"]
    rr = [p["reduced_replay"]["ok"] for p in per.values()]
    gr = per.values()
    adv = [
        p["growth"]["learning_ok"]
        and p["growth"]["specific_ok"]
        and p["growth"]["forgetting_ok"]
        and p["growth"]["memorisation_ok"]
        and p["growth"]["compute_matched"]
        and p["integrity_ok"]
        for p in gr
    ]
    none = [p["growth"]["learning_gain"] <= 0 and p["growth"]["specific_gain"] <= 0 for p in gr]
    verdict = {
        "reproduction": "reproduced"
        if all(p["reproduction"]["ok"] for p in per.values())
        else ("not checked" if any(p["reproduction"]["ok"] is None for p in per.values()) else "NOT reproduced"),
        "reduced_replay": "viable" if n_ok and all(rr) else "not viable",
        "growth": "advantage supported"
        if n_ok and all(adv)
        else ("no advantage (growth <= continued training)" if n_ok and all(none) else "not supported (mixed)"),
    }
    return {"thresholds_digest": thresholds_digest(), "seeds": sorted(per), "per_seed": per, "verdict": verdict}
