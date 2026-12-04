"""F5 independent budget PROPOSAL (research/f5/f5-preregistration.md §7). Nothing here is registered in infra/modal/jobs.py or launchable.

Durations are ESTIMATES from MEASURED F4-02 numbers: an F1 arm processed ~19.6M tokens (new + repeated + replay) in 123-166 s of
arm wall time on one A100-80GB, including evaluations (research/f4/results-f4-02/analysis.out), i.e. ~70 s per 10M training
tokens. Each F5 arm is scaled by its measured forward-FLOP ratio (research/f5/accounting.json), floored at 0.6: thin models
are launch-bound on an A100 and will not speed up in proportion. The A0 profiling job replaces these estimates with
measurements before any training authorization is signed.

    PYTHONPATH=src:. python research/f5/budget.py --json research/f5/budget.json
"""

import argparse
import json
from pathlib import Path

from infra.modal.f3a_plan import expected_usd, worst_case_usd
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan

ROOT = Path(__file__).resolve().parents[2]
SEEDS = 3
TOKENS_PER_ARM = (
    10_000_000  # one pass over the train split of the first release after v1 (data gate D1); sensitivity at 20M below
)
F1_SECONDS_PER_10M = 70.0
OVERHEAD_PER_JOB_S = 250.0  # image start, snapshot/tokenizer load, final evals, checkpoint write + reload per arm (F4-02: ~536-604 s for 4 arms)
FLOOR = 0.6
PRIMARY = ("F1", "EC-256/512", "UT-128/512", "HiNorm-256", "Thin-128", "UT-128/384")
SECONDARY = ("F1-dense", "EC-dense", "F1-loop1", "EC-loop1", "EC-256/512-paper")


def gpu(name: str, est: int, timeout: int) -> JobPlan:
    return JobPlan(name=name, kind="gpu", gpu=GPU_ID_A100_80GB, gpu_count=1, cpu_cores=2.0, memory_gib=16.0, est_duration_s=est,
                   timeout_s=timeout, max_retries=0, est_extra_infra_usd=0.05, est_storage_gib=0.5,
                   termination="proposal only; region us; one A100-80GB; no retries; provider timeout")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = json.loads((ROOT / "research/f5/accounting.json").read_text())["rows"]

    def job_seconds(arms, tokens):
        return OVERHEAD_PER_JOB_S + sum(
            max(rows[x]["forward_flops_vs_F1"], FLOOR) * F1_SECONDS_PER_10M * tokens / 10_000_000 for x in arms
        )

    out = {"assumptions": {"tokens_per_arm": TOKENS_PER_ARM, "seeds": SEEDS, "f1_seconds_per_10M_tokens": F1_SECONDS_PER_10M,
                           "overhead_per_job_s": OVERHEAD_PER_JOB_S, "flop_ratio_floor": FLOOR,
                           "rate": "A100-80GB 0.000747 USD/s x 1.15 region multiplier + CPU/memory, infra/modal/plan.py"},
           "phases": {}}  # fmt: skip
    total_e = total_w = 0.0
    for phase, arms, tokens, count in (
        ("A0 profile (throughput, memory, 50 steps per arm, all 11 arms, 1 seed)", (), 0, 1),
        ("A primary: 6 arms x 3 seeds, 10M tokens per arm", PRIMARY, TOKENS_PER_ARM, SEEDS),
        ("B controls (only if A is judged): 5 arms x 3 seeds", SECONDARY, TOKENS_PER_ARM, SEEDS),
        ("A sensitivity: 20M tokens per arm (if v2 is larger)", PRIMARY, 2 * TOKENS_PER_ARM, SEEDS),
    ):
        est = 300 if not arms else int(job_seconds(arms, tokens))
        plan = gpu(phase.split()[0], est, max(2 * est, 900))
        e, w = expected_usd(plan) * count, worst_case_usd(plan) * count
        out["phases"][phase] = {"jobs": count, "est_s_per_job": est, "timeout_s": plan.timeout_s, "expected_usd": round(e, 3),
                                "worst_case_usd": round(w, 3)}  # fmt: skip
        if "sensitivity" not in phase:
            total_e, total_w = total_e + e, total_w + w
    publish = JobPlan(name="f5-publish", kind="cpu", gpu=None, gpu_count=0, cpu_cores=2.0, memory_gib=4.0, est_duration_s=600,
                      timeout_s=1800, max_retries=0, est_extra_infra_usd=0.0, est_storage_gib=0.0, termination="proposal only")  # fmt: skip
    out["phases"]["checkpoint publication (CPU)"] = {
        "expected_usd": round(expected_usd(publish), 3),
        "worst_case_usd": round(worst_case_usd(publish), 3),
    }
    total_e += expected_usd(publish)
    total_w += worst_case_usd(publish)
    out["total_A0_A_B_publish"] = {"expected_usd": round(total_e, 2), "worst_case_usd": round(total_w, 2)}
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
