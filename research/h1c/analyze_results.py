"""Paired H1c analysis from the logs. Controls (H1 full arms lr 1e-4/3e-4 at 300 updates, H1 plastic rank16 lr1e-3 at 450) share checkpoints, seeds and batch stream.
Run: python research/h1c/analyze_results.py"""

import glob
import json
import statistics as st

DOM = "programming"


def load(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        for line in open(f):
            if line.startswith('{"') and '"runs"' in line:
                out[f.split("-")[-1][:8]] = json.loads(line)
    return out


def lf(run, step):
    e0, e1 = run["eval"]["0"]["by_domain"], run["eval"][str(step)]["by_domain"]
    other = [d for d in e0 if d != DOM]
    return e0[DOM]["ce"] - e1[DOM]["ce"], sum(e1[d]["ce"] - e0[d]["ce"] for d in other) / len(other)


h1, h1b, h1c = load("research/h1/results/local/seed-*.log"), load("research/h1b/results/seed-*.log"), load("research/h1c/results/seed-*.log")
seeds = sorted(h1c)
pick = lambda d, f: {s: next(r for r in d[s]["runs"] if f(r)) for s in seeds}  # noqa: E731
rows = [  # (label, runs per seed, step, control label, control runs)
    ("child_plastic_d1 lr1e-3", pick(h1c, lambda r: r["name"].startswith("child_plastic_d1")), 450, "H1 plastic r16 lr1e-3", pick(h1, lambda r: r["mode"] == "plastic" and r["lr"] == 1e-3)),
    ("child_full_d1 lr1e-4", pick(h1c, lambda r: r["name"] == "child_full_d1_lr1e-4"), 300, "H1 full lr1e-4", pick(h1, lambda r: r["mode"] == "full" and r["lr"] == 1e-4)),
    ("child_full_d1 lr3e-4", pick(h1c, lambda r: r["name"] == "child_full_d1_lr3e-4"), 300, "H1 full lr3e-4", pick(h1, lambda r: r["mode"] == "full" and r["lr"] == 3e-4)),
    ("child_full_d3 lr3e-4", pick(h1c, lambda r: r["name"] == "child_full_d3_lr3e-4"), 300, "H1 full lr3e-4", pick(h1, lambda r: r["mode"] == "full" and r["lr"] == 3e-4)),
    ("child_full_d3 lr3e-4 vs d1", pick(h1c, lambda r: r["name"] == "child_full_d3_lr3e-4"), 300, "child_full_d1 lr3e-4", pick(h1c, lambda r: r["name"] == "child_full_d1_lr3e-4")),
]
ms = lambda v: f"{st.mean(v):.4f} ({st.stdev(v):.4f})"  # noqa: E731
print("arm @step | learning | forgetting | F/L | wall s | control | ctrl learning | ctrl forgetting | ctrl F/L | paired learning diff | paired forgetting diff")
for lab, a, step, clab, c in rows:
    va, vc = [lf(a[s], step) for s in seeds], [lf(c[s], step) for s in seeds]
    print(f"{lab} @{step} | {ms([x[0] for x in va])} | {ms([x[1] for x in va])} | {st.mean(f / l for l, f in va):.2f} | {st.mean(a[s]['wall_seconds'] for s in seeds):.1f} | {clab} | {ms([x[0] for x in vc])} | {ms([x[1] for x in vc])} | {st.mean(f / l for l, f in vc):.2f} | {[round(x[0] - y[0], 4) for x, y in zip(va, vc)]} | {[round(x[1] - y[1], 4) for x, y in zip(va, vc)]}")
print("\nH1b reference @450 (plastic): see research/h1b/analysis.md (control 0.0371/0.0852 F/L 2.31; growth 0.0515/0.1111 F/L 2.17; fixed-64 0.0649/0.1523 F/L 2.36)")
print("\nFunction preservation and integrity per seed/arm: max |logit delta| over all branchings | max |CE delta| | frozen_unchanged | final leaf validation load")
for s in seeds:
    for r in h1c[s]["runs"]:
        p = r["preservation"]
        print(s, r["name"], f"{max(x['max_abs_logit_delta'] for x in p):.2e}", f"{max(abs(x['ce_delta']) for x in p):.2e}", r["frozen_unchanged"], [round(x, 4) for x in r["final_leaf_load_validation"]], "trainable", r["trainable_parameters_per_phase"])
