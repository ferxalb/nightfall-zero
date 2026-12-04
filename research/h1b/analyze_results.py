"""Paired H1b analysis from the logs (H1 control = H1 plastic arm, rank 16, lr 1e-3, same seeds/checkpoints/batch stream). Run: python research/h1b/analyze_results.py"""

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


h1, h1b = load("research/h1/results/local/seed-*.log"), load("research/h1b/results/seed-*.log")
arms = {"H1 control rank16 lr1e-3": [(s, next(r for r in h1[s]["runs"] if r["mode"] == "plastic" and r["lr"] == 1e-3)) for s in h1]}
for name in ("growth_16_32_64", "fixed_64", "rank16_lr3e-3"):
    arms[name] = [(s, next(r for r in h1b[s]["runs"] if r["name"] == name)) for s in h1b]
ctrl = dict(arms["H1 control rank16 lr1e-3"])
print("arm | step | learning mean(sd) | forgetting mean(sd) | F/L | wall s | paired learning diff vs control (per seed)")
for name, rs in arms.items():
    for step in (150, 300, 450):
        v = [lf(r, step) for _, r in rs]
        L, F = [x[0] for x in v], [x[1] for x in v]
        diff = [round(lf(r, step)[0] - lf(ctrl[s], step)[0], 4) for s, r in rs]
        wall = st.mean(r["wall_seconds"] for _, r in rs)
        print(f"{name} | {step} | {st.mean(L):.4f} ({st.stdev(L):.4f}) | {st.mean(F):.4f} ({st.stdev(F):.4f}) | {st.mean(f / l for l, f in v):.2f} | {wall:.1f} | {diff}")
print("\nactivation (per seed): target | calib load | validation load new | donor load | ce_delta | per-domain delta range")
for s, d in h1b.items():
    for q, v in d["activation"]["levels"].items():
        bd = v["by_domain_delta"]
        print(s, q, [round(x, 3) for x in v["calibration_load"]], [round(x, 4) for x in v["validation_load_new"]], [round(x, 3) for x in v["validation_load_donor"]], round(v["ce_delta"], 4), (round(min(bd.values()), 4), round(max(bd.values()), 4)))
    print(s, "donors", d["activation"]["donors"], "donor calib load", [round(x, 3) for x in d["activation"]["donor_calibration_load"]])
