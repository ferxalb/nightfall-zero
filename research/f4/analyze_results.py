"""Tables for F4-01 from the committed per-seed results (torch-free). Usage: python research/f4/analyze_results.py > research/f4/results/analysis-output.txt"""

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rina.training import f4_01_criteria as C  # noqa: E402

ROOT = Path(__file__).parent / "results"
SEEDS = (20261210, 20261211, 20261212)
R = {s: json.loads((ROOT / f"s{s}" / "f4-01-result.json").read_text()) for s in SEEDS}
for s in SEEDS:  # the job file carries the protected-checkpoint check written after the arms
    R[s]["f3a_checkpoint_unchanged"] = json.loads((ROOT / f"s{s}" / "f4-01-job.json").read_text())["f3a_checkpoint_unchanged"]
ARMS = R[SEEDS[0]]["arms"]
m = lambda xs: sum(xs) / len(xs)  # noqa: E731


def lf(run, step=300):
    return C.learning_forgetting(run, step)


def per_domain(run, step=300):
    e0, e1 = run["eval"]["0"]["by_domain"], run["eval"][str(step)]["by_domain"]
    return {d: e1[d]["ce"] - e0[d]["ce"] for d in e0 if d != C.ADAPT_DOMAIN}


print("== identity / integrity")
for s in SEEDS:
    r = R[s]
    print(s, "snapshot", r["identity"]["snapshot"][:12], "tok", r["identity"]["tokenizer_manifest_sha256"][:12], "thresholds", r["thresholds_digest"][:12], "adapt_docs", r["adapt_documents"], "replay_docs", r["replay_documents"])
    for a in ARMS:
        i = r["runs"][a]["integrity"]
        print("  ", a, "roundtrip", i["roundtrip_bit_identical"], "digest", i["topology_digest_verified"], "causality", f"{i['causality_max_abs_diff']:.1e}", "evaldet", i["eval_deterministic"], "frozen", r["runs"][a]["frozen_unchanged"], "preserve", [f"{p['max_abs_logit_delta']:.1e}" for p in r["runs"][a]["preservation"]])

print("\n== learning / forgetting @300 (per seed; mean) | F/L | max single-domain forgetting | per-domain mean")
for a in ARMS:
    L = [lf(R[s]["runs"][a])[0] for s in SEEDS]
    F = [lf(R[s]["runs"][a])[1] for s in SEEDS]
    mx = [max(per_domain(R[s]["runs"][a]).values()) for s in SEEDS]
    pd = {d: m([per_domain(R[s]["runs"][a])[d] for s in SEEDS]) for d in per_domain(R[SEEDS[0]]["runs"][a])}
    print(f"{a:32s} L {[round(x, 4) for x in L]} mean {m(L):.4f} | F {[round(x, 4) for x in F]} mean {m(F):.4f} | F/L {m(F) / m(L):.2f} | maxdom {m(mx):.4f} | " + " ".join(f"{d}:{v:+.4f}" for d, v in pd.items()))

print("\n== learning curves (mean over seeds): step -> (L, F)")
for a in ARMS:
    print(f"{a:32s}", " ".join(f"{k}:({m([lf(R[s]['runs'][a], int(k))[0] for s in SEEDS]):.4f},{m([lf(R[s]['runs'][a], int(k))[1] for s in SEEDS]):.4f})" for k in (60, 120, 180, 240, 300)))

print("\n== experts: child load (validation, mean over loops) at 300, child share of parent traffic, gate drift")
for a in ARMS[:6]:
    for s in SEEDS:
        d = R[s]["runs"][a]["diag"]["300"]
        d0 = R[s]["runs"][a]["diag_branched_0"]
        print(f"{a:32s} s{s}", "child_load", [round(x, 4) for x in d["child_load"]], "(init", [round(x, 4) for x in d0["child_load"]], ") share_of_parent", [round(x, 3) for x in d["child_share_of_parent"]], "router_H", [round(x, 3) for x in d["router_entropy"]], "load_H", [round(x, 3) for x in d["load_entropy"]], "cos", {k: round(v["cosine_to_initial"], 3) for k, v in R[s]["runs"][a].get("gate_drift", {}).items()})

print("\n== subrouter refits (seed mean over parents): update, share delta>0, mean delta, agreement before->after, utility before->after, child_share after")
for a in ARMS[2:6]:
    for s in SEEDS[:1]:
        for rec in R[s]["runs"][a]["refits"]:
            for p, v in rec["per_parent"].items():
                if v.get("no_signal"):
                    print(a, s, rec["update"], p, "no_signal")
                else:
                    print(f"{a} s{s} u{rec['update']} p{p} tok {v['tokens']} pos {v['share_delta_positive']:.3f} mean_d {v['mean_delta']:+.5f} agree {v['before']['agreement']:.3f}->{v['after']['agreement']:.3f} util {v['before']['utility']:+.5f}->{v['after']['utility']:+.5f} child_share {v['after']['child_share']:.3f}")

print("\n== cost (mean over seeds)")
for a in ARMS:
    c = [R[s]["runs"][a]["cost"] for s in SEEDS]
    g = [R[s]["runs"][a]["gradients"] for s in SEEDS]
    Ls = m([lf(R[s]["runs"][a])[0] for s in SEEDS])
    tf = m([x["total_flops_analytic"] for x in c])
    print(f"{a:32s} train_s {m([x['train_seconds'] for x in c]):.1f} probe_s {m([x['probe_seconds'] for x in c]):.1f} tok/s train {m([x['supervised_tokens_per_second_train'] for x in c]):.0f} incl_probe {m([x['supervised_tokens_per_second_incl_probe'] for x in c]):.0f} | FLOPs {tf:.3e} (probe share {m([x['probe_share_of_total'] for x in c]):.3f}) | L per 1e15 FLOP {Ls / tf * 1e15:.3f} | new_tok {c[0]['new_data_supervised_tokens']} replay_tok {c[0]['replay_supervised_tokens']} probe_fwd {c[0]['probe_forwards']} | gradnorm mean {m([x['norm_mean'] for x in g]):.3f} max {max(x['norm_max'] for x in g):.3f} clipped {m([x['clipped_fraction'] for x in g]):.2f} | peakMiB {m([x['peak_cuda_memory_bytes'] for x in c]) / 2**20:.0f} opt MiB {m([x['optimizer_state_bytes'] for x in c]) / 2**20:.1f} trainable {c[0]['trainable_parameters']} | latency ms {m([R[s]['runs'][a]['latency_ms_base'] for s in SEEDS]):.1f}->{m([R[s]['runs'][a]['latency_ms_final'] for s in SEEDS]):.1f}")

print("\n== pre-registered verdict")
J = C.judge(R)
print("thresholds", J["thresholds_digest"])
for arm, v in J["arms"].items():
    print(arm, "->", J["verdict"][arm])
    for s, j in v["per_seed"].items():
        print("   ", s, f"ratio {j['learning_ratio']:.2f} (L {j['learning']:.4f} vs {j['control_learning']:.4f})", f"F {j['forgetting']:.4f} vs {j['control_forgetting']:.4f}", "child_load_min", round(j["child_load_min"], 4), "failed", j["failed"])
print("\n== frontier (share of comparable levels where candidate forgets no more)")
for arm, v in J["frontier"].items():
    for s, f in v.items():
        for ctl in ("vs_h1c", "vs_global_replay"):
            x = f[ctl]
            print(arm, s, ctl, "comparable" if x["comparable"] else "NOT comparable", "overlap", [round(o, 4) for o in x["overlap"]], "share_not_worse", round(x.get("share_not_worse", float("nan")), 2))

print("\n== paired per-seed contrasts at 300: subrouter vs fixed gate (a2-a1), exploration vs subrouter (a3-a2), same for lr 1e-3")
for name, x, y in (("a2-a1", "a2_subrouter_lr3e-4", "a1_h1c_child_lr3e-4"), ("a3-a2", "a3_subrouter_explore_lr3e-4", "a2_subrouter_lr3e-4"), ("a2b-a1b", "a2b_subrouter_lr1e-3", "a1b_h1c_child_lr1e-3"), ("a3b-a2b", "a3b_subrouter_explore_lr1e-3", "a2b_subrouter_lr1e-3")):
    dl = [lf(R[s]["runs"][x])[0] - lf(R[s]["runs"][y])[0] for s in SEEDS]
    df = [lf(R[s]["runs"][x])[1] - lf(R[s]["runs"][y])[1] for s in SEEDS]
    print(f"{name:8s} dLearning {[round(v, 4) for v in dl]} dForgetting {[round(v, 4) for v in df]}")
print("\n== a4 (global replay) per-domain CE change @300, mean over seeds, and a2/a3 for scale")
for a in ("a4_global_replay_lr1e-4", "a2_subrouter_lr3e-4"):
    print(a, {d: round(m([per_domain(R[s]["runs"][a])[d] for s in SEEDS]), 4) for d in per_domain(R[SEEDS[0]]["runs"][a])})
