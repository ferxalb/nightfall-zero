"""F4-02 analysis (torch-free): reads research/f4/results-f4-02/s<seed>/f4-02-result.json, applies the pre-registered judge, prints tables.

    PYTHONPATH=src python research/f4/analyze_f4_02.py [results_dir]
Nothing is selected or re-defined here; all thresholds live in rina.training.f4_02_criteria."""

import json
import sys
from pathlib import Path

from rina.training import f4_02_criteria as C

root = Path(sys.argv[1] if len(sys.argv) > 1 else "research/f4/results-f4-02")
results = {}
for p in sorted(root.glob("s*/f4-02-result.json")):
    res = json.loads(p.read_text())
    job = p.parent / "f4-02-job.json"  # infra/modal/f4_02.py writes the job-level integrity fields here, after run_seed
    if job.exists():
        for k, v in json.loads(job.read_text()).items():
            if k in res and res[k] != v:
                sys.exit(f"{job}: {k} conflicts with f4-02-result.json")
            res[k] = v
    results[int(p.parent.name[1:])] = res
if not results:
    sys.exit(f"no results under {root}")
j = C.judge(results)
print(json.dumps({"seeds": j["seeds"], "verdict": j["verdict"], "thresholds_digest": j["thresholds_digest"]}, indent=1))
print(
    "\nseed arm updates | L  G  S  forgetting | gap(val-trainprobe) | FLOPs | first-pass/repeated new tok | replay tok | tok/s | wall s"
)
for seed, res in sorted(results.items()):
    for a in C.ARM_NAMES:
        r = res["runs"][a]
        s = C.final_step(r)
        g, c = C.gains(r, s), r["cost"]
        print(
            f"{seed} {a:36s} {s:4d} | {g['learning']:.4f} {g['generic_gain']:.4f} {g['specific_gain']:.4f} {g['forgetting']:+.4f} | {C.generalization_gap(r, s):.3f} | "
            f"{c['train_flops_analytic']:.3e} | {c['new_first_pass_tokens']}/{c['new_repeated_tokens']} | {c['replay_tokens']} | {c['supervised_tokens_per_second_train']:.0f} | {c['arm_wall_seconds']:.0f}"
        )
for seed, p in sorted(j["per_seed"].items()):
    print(f"\nseed {seed}: reproduction={p['reproduction']}")
    print(
        " reduced_replay",
        json.dumps({k: v for k, v in p["reduced_replay"].items() if k != "equal_compute"}, default=str),
    )
    print(" growth", json.dumps({k: v for k, v in p["growth"].items() if not k.startswith("per_domain")}, default=str))
    print(" per-domain gain a3/a4", p["growth"]["per_domain_gain_a3"], p["growth"]["per_domain_gain_a4"])
    print(" interference", json.dumps(p["gradient_interference"]))
    print(" integrity_ok", p["integrity_ok"])
