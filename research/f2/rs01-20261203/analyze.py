"""Analysis of F2-RS01 from the FETCHED volume evidence (stdlib only; no cloud call, no torch).

    python research/f2/rs01-20261203/analyze.py

Reads research/f2/rs01-20261203/results/**, the committed dynamics evidence (for the replication check) and writes
analysis.json + analysis.md next to this file. Every number in the report is read from those primary files. Missing
evidence is reported as missing, never filled in."""

import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OLD = HERE.parent / "dynamics-20261203" / "results"
F1_SEEDS = (20261202, 20261203, 20261204)
CONTROL_SEEDS = (20261202, 20261203)
ORIGINAL = ("0", "10", "20", "50", "100")
TOLERANCE_NATS = 0.05  # registered learning-quality tolerance (protocol section 2)
HARD_NATS = 0.10


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def read_jsonl(path):
    try:
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        return []


def load_arm(name):
    d = RES / name
    summary = read_json(d / "summary.json")
    if not summary:
        return None
    metrics = read_jsonl(d / "metrics.jsonl")
    return {
        "name": name,
        "summary": summary,
        "status": read_json(d / "status.json"),
        "manifest": read_json(d / "manifest.json"),
        "steps": [r for r in metrics if "train_ce" in r],
        "evals": [r for r in metrics if "evaluation" in r],
    }


def val(arm, step, key="ce", sched="original_schedule", part="validation"):
    try:
        return arm["summary"][sched][str(step)][part][key]
    except KeyError:
        return None


def window(arm, lo, hi):
    return [r for r in arm["steps"] if lo <= r["step"] <= hi]


def routing_window(arm, lo=10, hi=35):
    """Per-loop routing summary over updates lo..hi (training batches; hard routing from the training forward and
    router statistics from the separate no-grad diagnostic forward on the same batch and parameters)."""
    out = {}
    recs = window(arm, lo, hi)
    for loop in (0, 1):
        tr = [r["routing_train"][loop] for r in recs]
        rd = [r["router_by_loop"][loop] for r in recs]
        if not recs:
            continue
        first_flag = next((r["step"] for r in recs if r["routing_train"][loop]["collapse_flag"]), None)
        out[f"loop{loop}"] = {
            "collapse_flag_updates": sum(t["collapse_flag"] for t in tr),
            "first_collapse_update": first_flag,
            "min_normalized_hard_entropy": min(t["normalized_entropy"] for t in tr),
            "max_expert_load": max(t["max_load"] for t in tr),
            "min_expert_load": min(t["min_load"] for t in tr),
            "min_softmax_entropy_normalized": min(d["softmax_entropy_normalized"] for d in rd),
            "min_mean_prob_margin": min(d["prob_margin_mean"] for d in rd),
            "max_logit_rms": max(d["logit_rms"] for d in rd),
            "max_logit_abs": max(d["logit_max_abs"] for d in rd),
            "max_top1_prob_mean": max(d["top1_prob_mean"] for d in rd),
        }
    return out


def plasticity(arm):
    out = {}
    for group in ("plastic_a", "plastic_b", "stable", "shared", "router"):
        rows = [r["plasticity"][group] for r in arm["steps"] if group in r.get("plasticity", {})]
        if not rows:
            continue
        rel = [x["update_relative"] for x in rows if x["update_relative"] is not None]
        grel = [x["grad_norm_relative"] for x in rows if x["grad_norm_relative"] is not None]
        out[group] = {
            "peak_update_l2": max(x["update_l2"] for x in rows),
            "peak_update_relative": max(rel) if rel else None,
            "peak_update_step": next((arm["steps"][i]["step"] for i, x in enumerate(rows) if rel and x["update_relative"] == max(rel)), None),
            "peak_grad_norm": max(x["grad_norm"] for x in rows),
            "peak_grad_norm_relative": max(grel) if grel else None,
            "final_param_norm": rows[-1]["param_norm"],
            "final_displacement_l2": rows[-1]["displacement_l2"],
            "final_displacement_relative": rows[-1]["displacement_relative"],
        }
    return out


def f1_report(arm):
    s, steps = arm["summary"], arm["steps"]
    decomp = [
        {
            "step": r["step"],
            "lm_grad_norm": r["router_gradient_decomposition"]["total"]["lm_grad_norm"],
            "aux_grad_norm": r["router_gradient_decomposition"]["total"]["aux_grad_norm"],
            "aux_over_lm": r["router_gradient_decomposition"]["total"]["aux_over_lm"],
            "cosine_lm_aux": r["router_gradient_decomposition"]["total"]["cosine_lm_aux"],
            "combined_vs_step_router_grad_rel_diff": abs(
                r["router_gradient_decomposition"]["total"]["combined_grad_norm"] - r["plasticity"]["router"]["grad_norm"]
            )
            / max(r["plasticity"]["router"]["grad_norm"], 1e-30),
            "per_loop": [
                {k: p[k] for k in ("loop", "lm_grad_norm", "aux_grad_norm", "aux_over_lm", "cosine_lm_aux")}
                for p in r["router_gradient_decomposition"]["per_loop"]
            ],
        }
        for r in steps
        if "router_gradient_decomposition" in r
    ]
    return {
        "validation_ce": {k: val(arm, k) for k in ORIGINAL},
        "validation_bpb": {k: val(arm, k, "bits_per_byte") for k in ORIGINAL},
        "subset_ce": {k: val(arm, k, part="train_subset16") for k in ORIGINAL},
        "train_full_ce": {k: val(arm, k, part="train_full") for k in ORIGINAL},
        "validation_ce_diagnostic_points": {
            k: v["validation"]["ce"] for k, v in s.get("diagnostic_points", {}).items()
        },
        "esa100": s.get("esa100"),
        "routing_train_collapse_loop_steps_total_of_200": s.get("routing_train_collapse_loop_steps"),
        "routing_train_collapse_loop_steps_10_35_of_52": s.get("routing_train_collapse_loop_steps_10_35"),
        "routing_updates_10_35": routing_window(arm),
        "router_gradient_decomposition": decomp,
        "max_router_grad_norm": max(r["plasticity"]["router"]["grad_norm"] for r in steps),
        "max_router_update_relative": max(
            (r["plasticity"]["router"]["update_relative"] or 0.0) for r in steps
        ),
        "clipped_updates": sum(r["clipped"] for r in steps),
        "pre_clip_grad_norm_range": [min(r["gradient_norm_before_clip"] for r in steps), max(r["gradient_norm_before_clip"] for r in steps)],
        "plasticity": plasticity(arm),
        "core_tokens_per_s_mean": s["throughput"]["core_train_step_tokens_per_s_mean"],
        "init_state_sha256": s["init_state_sha256"],
        "data_order_sha256": s["data_order_sha256"],
    }


def replication_check():
    """Bitwise comparison of f1ref-s20261202 with the committed launch-2 record (full-f1)."""
    new = load_arm("f1ref-s20261202")
    old_manifest = read_json(OLD / "full-f1" / "manifest.json")
    old_metrics = read_jsonl(OLD / "full-f1" / "metrics.jsonl")
    if not new or not old_manifest or not old_metrics:
        return {"available": False}
    old_steps = [r for r in old_metrics if "train_ce" in r]
    old_evals = {r["step"]: r["evaluation"] for r in old_metrics if "evaluation" in r}
    new_evals = {r["step"]: r["evaluation"] for r in new["evals"] if r.get("schedule") == "original"}
    pairs = [(a["train_ce"], b["train_ce"]) for a, b in zip(old_steps, new["steps"], strict=False)]
    eval_pairs = [
        (old_evals[s][k]["ce"], new_evals[s][k]["ce"])
        for s in sorted(old_evals)
        for k in ("validation", "train_subset16", "train_full")
        if s in new_evals and k in new_evals[s]
    ]
    return {
        "available": True,
        "init_state_sha256_equal": old_manifest["init_state_sha256"] == new["summary"]["init_state_sha256"],
        "train_ce_updates_compared": len(pairs),
        "train_ce_bitwise_equal": sum(a == b for a, b in pairs),
        "train_ce_max_abs_diff": max((abs(a - b) for a, b in pairs), default=None),
        "eval_ce_compared": len(eval_pairs),
        "eval_ce_bitwise_equal": sum(a == b for a, b in eval_pairs),
        "eval_ce_max_abs_diff": max((abs(a - b) for a, b in eval_pairs), default=None),
        "old_torch": old_manifest.get("torch"),
        "new_torch": new["manifest"].get("torch"),
    }


def control_report(arm):
    s = arm["summary"]
    return {
        "parameters": s["parameters"],
        "init_report": s["init_report"],
        "init_gate": read_json(RES / arm["name"] / "init_gate.json"),
        "validation_ce": {k: val(arm, k) for k in ORIGINAL},
        "validation_bpb": {k: val(arm, k, "bits_per_byte") for k in ORIGINAL},
        "subset_ce": {k: val(arm, k, part="train_subset16") for k in ORIGINAL},
        "train_full_ce": {"0": val(arm, 0, part="train_full"), "100": val(arm, 100, part="train_full")},
        "pre_clip_grad_norm_range": [min(r["gradient_norm_before_clip"] for r in arm["steps"]), max(r["gradient_norm_before_clip"] for r in arm["steps"])],
        "clipped_updates": sum(r["clipped"] for r in arm["steps"]),
        "core_tokens_per_s_mean": s["throughput"]["core_train_step_tokens_per_s_mean"],
        "loop_wall_seconds": s["throughput"]["loop_wall_seconds"],
        "data_order_sha256": s["data_order_sha256"],
    }


def decide(pairs):
    """Registered decision rule (protocol section 2)."""
    if len(pairs) < 3 or any(p is None for p in pairs):
        return {"verdict": "incomplete", "reason": "fewer than three complete pairs"}
    deltas = [p["delta_val_ce_100"] for p in pairs]
    mean = statistics.fmean(deltas)
    esa_all = all(p["rs01_esa100_pass"] for p in pairs)
    routing_better = sum(p["rs01_collapse_loop_steps_10_35"] for p in pairs) < sum(p["ref_collapse_loop_steps_10_35"] for p in pairs)
    if esa_all and mean <= TOLERANCE_NATS and max(deltas) <= HARD_NATS:
        verdict = "supported"
    elif routing_better and mean > TOLERANCE_NATS:
        verdict = "trade-off"
    else:
        verdict = "not supported"
    return {"verdict": verdict, "mean_delta_val_ce_100": mean, "max_delta_val_ce_100": max(deltas), "rs01_esa100_pass_in_all_seeds": esa_all, "routing_indicators_better_in_10_35": routing_better}


def billing():
    text = (RES / "billing-and-apps.log").read_text() if (RES / "billing-and-apps.log").is_file() else ""
    out = {"available": bool(text), "rs01_app_cost_usd": None, "entries": []}
    start = text.find("== billing report (today)")
    if start < 0:
        return out
    body = text[start:].split("\n", 1)[1]
    try:
        rows = json.JSONDecoder().raw_decode(body[body.index("[") :])[0]
    except (ValueError, json.JSONDecodeError):
        return out
    mine = [r for r in rows if r.get("description") == "nightfall-zero-rs01"]
    out["entries"] = mine
    out["rs01_app_cost_usd"] = sum(float(r["cost"]) for r in mine) if mine else None
    out["all_apps_today_usd"] = sum(float(r["cost"]) for r in rows)
    return out


def main():
    report = {"f1": {}, "pairs": {}, "controls": {}, "baselines": read_json(RES / "baselines.json"), "replication": replication_check()}
    arms = {n: load_arm(n) for n in [f"{r}-s{s}" for s in F1_SEEDS for r in ("f1ref", "f1rs01")]}
    for name, arm in arms.items():
        report["f1"][name] = f1_report(arm) if arm else None
    pairs = []
    for seed in F1_SEEDS:
        ref, half = arms.get(f"f1ref-s{seed}"), arms.get(f"f1rs01-s{seed}")
        if not ref or not half:
            pairs.append(None)
            continue
        fr, fh = report["f1"][ref["name"]], report["f1"][half["name"]]
        pair = {
            "seed": seed,
            "same_init": ref["summary"]["init_state_sha256"] == half["summary"]["init_state_sha256"],
            "same_data_order": ref["summary"]["data_order_sha256"] == half["summary"]["data_order_sha256"],
            "delta_val_ce": {k: fh["validation_ce"][k] - fr["validation_ce"][k] for k in ORIGINAL},
            "delta_val_bpb_100": fh["validation_bpb"]["100"] - fr["validation_bpb"]["100"],
            "delta_val_ce_100": fh["validation_ce"]["100"] - fr["validation_ce"]["100"],
            "delta_val_ce_diagnostic_points": {
                k: fh["validation_ce_diagnostic_points"][k] - fr["validation_ce_diagnostic_points"][k]
                for k in fr["validation_ce_diagnostic_points"]
                if k in fh["validation_ce_diagnostic_points"]
            },
            "ref_esa100_pass": fr["esa100"]["ESA100_PASS"],
            "rs01_esa100_pass": fh["esa100"]["ESA100_PASS"],
            "ref_collapse_loop_steps_10_35": fr["routing_train_collapse_loop_steps_10_35_of_52"],
            "rs01_collapse_loop_steps_10_35": fh["routing_train_collapse_loop_steps_10_35_of_52"],
        }
        pairs.append(pair)
    report["pairs"] = {"per_seed": [p for p in pairs if p], "decision": decide(pairs)}
    for seed in CONTROL_SEEDS:
        for kind in ("gru", "dense"):
            arm = load_arm(f"{kind}-s{seed}")
            report["controls"][f"{kind}-s{seed}"] = control_report(arm) if arm else None
    report["comparators"] = {
        s: read_json(RES / "comparators" / f"f1ref-s{s}" / "init_report.json") for s in CONTROL_SEEDS
    }
    report["jobs"] = {k: read_json(RES / f"job-{k}.json") or read_json(RES / f"{k}-job.json") for k in ("tier1", "tier2")}
    report["integrity_pass"] = read_json(RES / "integrity-job.json")
    report["billing"] = billing()
    (HERE / "analysis.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    (HERE / "analysis.md").write_text(render(report))
    print("analysis written:", HERE / "analysis.json")


def fmt(x, nd=4):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def render(r):
    lines = ["# F2-RS01 analysis (generated by analyze.py from fetched evidence)", ""]
    rep = r["replication"]
    lines += ["## Replication of the committed reference (seed 20261202)", "", json.dumps(rep, indent=1), ""]
    lines += ["## F1 arms: validation CE at the original schedule", "", "| arm | 0 | 10 | 20 | 50 | 100 | bpb@100 | ESA-100 | b (collapse) | flags 10-35 (of 52 loop-steps) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, a in r["f1"].items():
        if not a:
            lines.append(f"| {name} | missing |||||||||")
            continue
        e = a["esa100"]
        lines.append(
            f"| {name} | " + " | ".join(fmt(a["validation_ce"][k]) for k in ORIGINAL) + f" | {fmt(a['validation_bpb']['100'])} | "
            f"{'PASS' if e['ESA100_PASS'] else 'FAIL'} | {e['b_no_collapse_indicator_at_any_original_evaluation_point']} | {a['routing_train_collapse_loop_steps_10_35_of_52']} |"
        )
    lines += ["", "## Paired differences (F1-RS01 minus reference)", "", "| seed | same init | same data | dCE@20 | dCE@50 | dCE@100 | dbpb@100 | ref ESA | rs01 ESA |", "|---|---|---|---|---|---|---|---|---|"]
    for p in r["pairs"]["per_seed"]:
        d = p["delta_val_ce"]
        lines.append(f"| {p['seed']} | {p['same_init']} | {p['same_data_order']} | {fmt(d['20'])} | {fmt(d['50'])} | {fmt(d['100'])} | {fmt(p['delta_val_bpb_100'])} | {p['ref_esa100_pass']} | {p['rs01_esa100_pass']} |")
    lines += ["", f"Registered decision: **{r['pairs']['decision']['verdict']}**", "", json.dumps(r["pairs"]["decision"], indent=1), ""]
    lines += ["## Controls and baselines (validation CE nats / bits-per-byte)", "", "| arm | params | CE@0 | CE@100 | bpb@100 | init gate |", "|---|---|---|---|---|---|"]
    for name, c in r["controls"].items():
        if not c:
            lines.append(f"| {name} | missing ||||")
            continue
        gate = (c["init_gate"] or {}).get("passed")
        lines.append(f"| {name} | {c['parameters']} | {fmt(c['validation_ce']['0'])} | {fmt(c['validation_ce']['100'])} | {fmt(c['validation_bpb']['100'])} | {gate} |")
    b = r["baselines"]
    if b:
        v = b["validation"]
        lines += ["", f"Baselines (fitted on TRAIN only): uniform CE {fmt(v['uniform']['ce'])}; unigram CE {fmt(v['unigram']['ce'])} / bpb {fmt(v['unigram']['bits_per_byte'])}; bigram CE {fmt(v['bigram']['ce'])} / bpb {fmt(v['bigram']['bits_per_byte'])}."]
    lines += ["", "## Billing view", "", json.dumps(r["billing"], indent=1), ""]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
