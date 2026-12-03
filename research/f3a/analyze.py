"""F3-A analysis (stdlib only): applies the registered rules L0-L4 mechanically to the committed evidence and writes
research/f3a/analysis.json and analysis.md. Nothing is tuned after the fact; baselines are the full-precision committed values.

    python research/f3a/analyze.py [results-dir]
"""

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "research/f3a/results"
BASE = json.loads((ROOT / "research/f3/corpus-20261203/frozen/baselines-validation.json").read_text())
SEEDS = (20261210, 20261211, 20261212)
ORIGINAL = (0, 10, 20, 50, 100)
GROUPS = ("shared", "router", "stable", "plastic_a", "plastic_b")


def load(arm):
    d = RES / arm
    summary = json.loads((d / "summary.json").read_text())
    steps = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()]
    return summary, [s for s in steps if "evaluation" not in s]


def mean(xs):
    xs = list(xs)
    return statistics.fmean(xs) if xs else None


def main():
    arms, out = {}, {"seeds": list(SEEDS), "baselines_validation": BASE["validation"]}
    for seed in SEEDS:
        try:
            arms[seed] = load(f"f1-s{seed}")
        except OSError:
            out.setdefault("missing_arms", []).append(f"f1-s{seed}")
    if not arms:
        out["conclusion"] = "no completed arm: no statement can be made"
        (ROOT / "research/f3a/analysis.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        print(out["conclusion"])
        return 1
    bigram, trigram, unigram = (BASE["validation"][k]["ce"] for k in ("bigram", "trigram", "unigram"))
    by_src = BASE["validation_by_source_ce"]
    src_of = {  # source = domain (one to one in this snapshot)
        "legal": "govinfo-bills-118-scale",
        "narrative_essays": "standard-ebooks-github",
        "natural_sciences": "pmc-oa-cloud",
        "programming": "cpython-docs-v3-10-0",
    }
    curves, final, rules = {}, {}, {}
    for seed, (summary, _steps) in arms.items():
        pts = summary["evaluation_points"]
        curves[seed] = {
            int(s): {
                "validation_ce": p["validation"]["ce"],
                "validation_perplexity": p["validation"]["perplexity"],
                "validation_bpb": p["validation"]["bits_per_byte"],
                "train_probe_ce": p["train_subset16"]["ce"],
                "train_probe_bpb": p["train_subset16"]["bits_per_byte"],
                "validation_by_domain_ce": {d: v["ce"] for d, v in p["validation"]["by_domain"].items()},
                "train_probe_by_domain_ce": {d: v["ce"] for d, v in p["train_subset16"]["by_domain"].items()},
                "schedule": p["schedule"],
            }
            for s, p in pts.items()
        }
        last = max(curves[seed])
        f = curves[seed][last]
        final[seed] = {"step": last, **f, "initial_ce": curves[seed][0]["validation_ce"]}
    seeds_done = [s for s in SEEDS if s in arms and final[s]["step"] == 1000]
    # ---- L0 ----------------------------------------------------------------------------------------------------
    l0 = {}
    for seed, (summary, steps) in arms.items():
        none_flags = [any(r["expert_grad_none"]) for r in steps]
        finite = all(math.isfinite(r["train_ce"]) and math.isfinite(r["gradient_norm_before_clip"]) for r in steps)
        l0[seed] = {
            "updates": len(steps),
            "finite_losses_and_gradients": finite,
            "updates_with_an_expert_without_gradient": sum(none_flags),
            "checkpoint_finite_and_matches_live_state": summary["integrity"]["all_loadable_finite"]
            and summary["integrity"]["final_model_matches_live_state"],
            "exposure_matches_preflight_accounting": summary["exposure"]["matches_preflight_accounting"],
            "pass": len(steps) == 1000 and finite and not any(none_flags),
        }
    # ---- L1-L3 -------------------------------------------------------------------------------------------------
    rules["L1_learning"] = {
        str(s): {
            "final_over_initial": final[s]["validation_ce"] / final[s]["initial_ce"],
            "pass": final[s]["validation_ce"] <= 0.8 * final[s]["initial_ce"],
        }
        for s in seeds_done
    }
    rules["L1_pass_all_seeds"] = len(seeds_done) == 3 and all(v["pass"] for v in rules["L1_learning"].values())
    rules["L2_beyond_bigram"] = {
        "threshold_ce": bigram - 0.10,
        "per_seed": {
            str(s): {
                "ce": final[s]["validation_ce"],
                "margin_to_bigram": bigram - final[s]["validation_ce"],
                "pass": final[s]["validation_ce"] <= bigram - 0.10,
            }
            for s in seeds_done
        },
    }
    rules["L2_beyond_bigram"]["supported"] = len(seeds_done) == 3 and all(
        v["pass"] for v in rules["L2_beyond_bigram"]["per_seed"].values()
    )
    rules["L2_beyond_trigram_stricter"] = {
        "threshold_ce": trigram - 0.10,
        "per_seed": {
            str(s): {
                "ce": final[s]["validation_ce"],
                "margin_to_trigram": trigram - final[s]["validation_ce"],
                "pass": final[s]["validation_ce"] <= trigram - 0.10,
            }
            for s in seeds_done
        },
    }
    rules["L2_beyond_trigram_stricter"]["supported"] = len(seeds_done) == 3 and all(
        v["pass"] for v in rules["L2_beyond_trigram_stricter"]["per_seed"].values()
    )
    rules["L3_domain_breadth"] = {
        str(s): {
            d: {
                "ce": final[s]["validation_by_domain_ce"][d],
                "bigram": by_src["bigram"][src_of[d]],
                "trigram": by_src["trigram"][src_of[d]],
                "unigram": by_src["unigram"][src_of[d]],
                "below_bigram": final[s]["validation_by_domain_ce"][d] < by_src["bigram"][src_of[d]],
                "below_trigram": final[s]["validation_by_domain_ce"][d] < by_src["trigram"][src_of[d]],
                "above_unigram": final[s]["validation_by_domain_ce"][d] > by_src["unigram"][src_of[d]],
            }
            for d in src_of
        }
        for s in seeds_done
    }
    for s in seeds_done:
        dom = rules["L3_domain_breadth"][str(s)]
        dom["_domains_below_bigram"] = sum(v["below_bigram"] for k, v in dom.items() if not k.startswith("_"))
    # ---- L4 exposure, gap ----------------------------------------------------------------------------------------
    l4 = {}
    for s in seeds_done:
        summary, steps = arms[s]
        l4[str(s)] = {
            "exposure": summary["exposure"],
            "train_probe_minus_validation_ce_at_1000": final[s]["train_probe_ce"] - final[s]["validation_ce"],
            "validation_minus_train_probe_ce_at_1000": final[s]["validation_ce"] - final[s]["train_probe_ce"],
            "gap_by_domain_validation_minus_probe": {
                d: final[s]["validation_by_domain_ce"][d] - final[s]["train_probe_by_domain_ce"][d] for d in src_of
            },
            "train_ce_last50_updates_mean": summary["train_ce_last50_updates_mean"],
            "device_seconds_loop_wall": summary["throughput"]["loop_wall_seconds"],
        }
    # ---- routing -------------------------------------------------------------------------------------------------
    routing = {}
    for s, (summary, steps) in arms.items():
        windows = {}
        for lo in range(1, 1001, 100):
            part = [r for r in steps if lo <= r["step"] < lo + 100]
            if not part:
                continue
            loops = len(part[0]["routing_train"])
            windows[f"{lo}-{lo + 99}"] = {
                "collapse_flag_loop_steps": sum(st["collapse_flag"] for r in part for st in r["routing_train"]),
                "per_loop": [
                    {
                        "normalized_entropy_mean": mean(r["routing_train"][i]["normalized_entropy"] for r in part),
                        "normalized_entropy_min": min(r["routing_train"][i]["normalized_entropy"] for r in part),
                        "max_load_max": max(r["routing_train"][i]["max_load"] for r in part),
                        "min_load_min": min(r["routing_train"][i]["min_load"] for r in part),
                        "mean_expert_load": [
                            mean(r["router_load_train_by_loop"][i][e] for r in part)
                            for e in range(len(part[0]["router_load_train_by_loop"][i]))
                        ],
                    }
                    for i in range(loops)
                ],
            }
        routing[str(s)] = {
            "training_windows": windows,
            "training_collapse_loop_steps_total": summary["routing_train_collapse_loop_steps"],
            "evaluation_points": {
                st: {
                    name: [
                        {
                            "normalized_entropy": x["normalized_entropy"],
                            "min_load": x["min_load"],
                            "max_load": x["max_load"],
                            "collapse_flag": x["collapse_flag"],
                        }
                        for x in p[name]["routing"]
                    ]
                    for name in ("validation", "train_subset16")
                }
                for st, p in summary["evaluation_points"].items()
            },
            "esa100_original_schedule": summary["esa100_original_schedule"],
            "eval_collapse_indicators_after_step_100": summary["routing_eval_collapse_indicators_later_points"],
        }
    # ---- stable / plastic diagnostics ------------------------------------------------------------------------------
    plasticity = {}
    for s, (summary, steps) in arms.items():
        plasticity[str(s)] = {
            "final_displacement_from_init": summary["final_displacement_from_init"],
            "mean_relative_update_by_group_per_100_updates": {
                g: {
                    f"{lo}-{lo + 99}": mean(
                        r["plasticity"][g]["update_relative"]
                        for r in steps
                        if lo <= r["step"] < lo + 100 and r["plasticity"][g]["update_relative"] is not None
                    )
                    for lo in range(1, 1001, 100)
                }
                for g in GROUPS
            },
            "final_param_norm_by_group": {g: steps[-1]["plasticity"][g]["param_norm"] for g in GROUPS},
            "mean_grad_norm_by_group_last_100": {
                g: mean(r["plasticity"][g]["grad_norm"] for r in steps[-100:]) for g in GROUPS
            },
            "clipped_updates": sum(r["clipped"] for r in steps),
        }
    # ---- throughput and cost -----------------------------------------------------------------------------------------
    job = {}
    jp = RES / "train-job.json"
    if jp.is_file():
        job = json.loads(jp.read_text())
    throughput = {str(s): arms[s][0]["throughput"] for s in arms}
    out |= {
        "arms_with_results": [int(s) for s in arms],
        "arms_completed_1000_updates": seeds_done,
        "curves": {str(s): {str(k): v for k, v in c.items()} for s, c in curves.items()},
        "mean_validation_curve": {
            str(st): {
                "ce_mean": mean(curves[s][st]["validation_ce"] for s in curves if st in curves[s]),
                "bpb_mean": mean(curves[s][st]["validation_bpb"] for s in curves if st in curves[s]),
                "perplexity_mean": mean(curves[s][st]["validation_perplexity"] for s in curves if st in curves[s]),
            }
            for st in sorted({k for c in curves.values() for k in c})
        },
        "L0_integrity": {str(s): v for s, v in l0.items()},
        "L0_pass_all_seeds": len(seeds_done) == 3 and all(v["pass"] for v in l0.values()),
        "rules": rules,
        "L4_exposure_and_gap": l4,
        "routing": routing,
        "stable_and_plastic": plasticity,
        "throughput": throughput,
        "job": {
            k: job.get(k)
            for k in (
                "job_wall_seconds",
                "job_estimated_compute_usd_at_config_rate",
                "modal_region",
                "gpu",
                "torch",
                "cuda",
            )
        },
        "checkpoint_sha256": {str(s): arms[s][0]["integrity"]["files"]["checkpoint.pt"]["sha256"] for s in arms},
        "esa100_f2_failures": "preserved: see research/f2 evidence; F3 indicators are reported per arm under routing.*.esa100_original_schedule and are not an acceptance gate",
        "test_split_read": False,
    }
    (ROOT / "research/f3a/analysis.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # ---- markdown ----------------------------------------------------------------------------------------------------
    md = ["# F3-A analysis (generated by research/f3a/analyze.py from committed evidence)", ""]
    md.append(
        f"Arms with 1,000 updates: {seeds_done}. L0 integrity (all seeds): **{out['L0_pass_all_seeds']}**. L1 learning: **{rules['L1_pass_all_seeds']}**. L2 beyond bigram (by >= 0.10 nats, 3/3): **{rules['L2_beyond_bigram']['supported']}**; beyond trigram (stricter): **{rules['L2_beyond_trigram_stricter']['supported']}**."
    )
    md += [
        "",
        f"Validation baselines (nats): uniform {BASE['validation']['uniform']['ce']:.4f}, unigram {unigram:.4f}, bigram {bigram:.4f}, trigram {trigram:.4f}.",
        "",
        "## Validation CE (nats) / perplexity / bits per byte by update",
        "",
        "| update | schedule | " + " | ".join(f"s{s} CE" for s in curves) + " | mean CE | mean PPL | mean bpb |",
        "|" + "---|" * (5 + len(curves)),
    ]
    for st in sorted({k for c in curves.values() for k in c}):
        sched = next(c[st]["schedule"] for c in curves.values() if st in c)
        m = out["mean_validation_curve"][str(st)]
        md.append(
            f"| {st} | {sched} | "
            + " | ".join(f"{curves[s][st]['validation_ce']:.4f}" if st in curves[s] else "-" for s in curves)
            + f" | {m['ce_mean']:.4f} | {m['perplexity_mean']:.1f} | {m['bpb_mean']:.4f} |"
        )
    md += [
        "",
        "## Per-domain validation CE by update (mean over seeds) against the train-fitted baselines",
        "",
        "| update | " + " | ".join(src_of) + " |",
        "|" + "---|" * (1 + len(src_of)),
    ]
    for st in sorted({k for c in curves.values() for k in c}):
        md.append(
            f"| {st} | "
            + " | ".join(
                f"{mean(curves[s][st]['validation_by_domain_ce'][d] for s in curves if st in curves[s]):.4f}"
                for d in src_of
            )
            + " |"
        )
    md.append("| bigram | " + " | ".join(f"{by_src['bigram'][src_of[d]]:.4f}" for d in src_of) + " |")
    md.append("| trigram | " + " | ".join(f"{by_src['trigram'][src_of[d]]:.4f}" for d in src_of) + " |")
    md.append("| unigram | " + " | ".join(f"{by_src['unigram'][src_of[d]]:.4f}" for d in src_of) + " |")
    md += [
        "",
        "## Rules",
        "",
        "```json",
        json.dumps(
            {
                "L1": rules["L1_learning"],
                "L2_bigram": rules["L2_beyond_bigram"],
                "L2_trigram": rules["L2_beyond_trigram_stricter"],
            },
            indent=1,
        ),
        "```",
        "",
        "Details (L3, L4, routing, plasticity, throughput, checkpoints) are in `analysis.json`.",
    ]
    (ROOT / "research/f3a/analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:6]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
