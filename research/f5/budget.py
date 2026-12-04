"""F5 independent budget PROPOSAL, amendment 1 (research/f5/f5-preregistration.md §A). Only A0 is registered in
infra/modal/jobs.py (``gpu_f5_profile``); the training phases are proposals, not launchable.

Amendment 1 protocol (equal compute):
- Main runs: every arm of a phase gets the SAME training compute C = 3 * f_min * N_train, where f_min is the forward FLOPs per
  token of the phase's cheapest arm and N_train is the train split's size. An arm with forward cost f trains on the first
  N_arm = C / (3 f) tokens of the same ordered stream (<= one pass, never a repeated token), with its own complete cosine schedule.
- LR sweeps: every arm, lr in {3e-4, 1e-3, 3e-3}, seed 20261210, each sweep run at 25% of C with its own complete schedule.
  If the best LR is at a grid edge, ONE extension point (x sqrt(10) beyond the edge) is run. The worst case counts that
  extension for every arm; the expected case counts it for half of them.

Durations are ESTIMATES from MEASURED F4-02 throughput: an F1 arm processed ~19.6M tokens in 123-166 s of arm wall time on
one A100-80GB, including evaluations (research/f4/results-f4-02/analysis.out), i.e. ~70 s per 10M F1 tokens. Wall time
per token scales with the measured forward-FLOP ratio (research/f5/accounting.json), floored at 0.6, because thin models
are launch-bound. A0 (``gpu_f5_profile``) replaces these estimates with measurements before any training authorization.

    PYTHONPATH=src:. python research/f5/budget.py --json research/f5/budget.json
"""

import argparse
import json
from pathlib import Path

from infra.modal.f3a_plan import expected_usd, worst_case_usd
from infra.modal.jobs import JOBS
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan

ROOT = Path(__file__).resolve().parents[2]
SEEDS = 3
N_TRAIN = 10_000_000  # train split of the first release after v1 (data gate D1); sensitivity at 20M
F1_SECONDS_PER_TOKEN = 70.0 / 10_000_000
FLOOR = 0.6
OVERHEAD_PER_JOB_S = 250.0  # image start, snapshot/tokenizer load and verification
OVERHEAD_PER_RUN_S = 40.0  # model build, final evaluations, checkpoint write + reload
SWEEP_FRACTION = 0.25
LRS = 3
PHASE_A = ("F1", "Thin-128", "HiNorm-128", "UT-128/384", "UT-128/384-SEI-r32", "EC-256/512")
PHASE_B = (
    "UT-128/512",
    "UT-128/384-block",
    "HiNorm-256",
    "F1-dense",
    "EC-dense",
    "F1-loop1",
    "EC-loop1",
    "EC-256/512-paper",
)


def gpu(name: str, est: int) -> JobPlan:
    return JobPlan(name=name, kind="gpu", gpu=GPU_ID_A100_80GB, gpu_count=1, cpu_cores=2.0, memory_gib=16.0, est_duration_s=est,
                   timeout_s=max(2 * est, 900), max_retries=0, est_extra_infra_usd=0.05, est_storage_gib=0.5,
                   termination="proposal only; region us; one A100-80GB; no retries; provider timeout")  # fmt: skip


def phase(rows: dict, arms: tuple, n_train: int) -> dict:
    f = {a: rows[a]["forward_flops_vs_F1"] for a in arms}
    f_min = min(f.values())
    tokens = {a: int(n_train * f_min / f[a]) for a in arms}  # equal compute C = 3 f_min N_train (in F1 units)
    secs = {a: tokens[a] * F1_SECONDS_PER_TOKEN * max(f[a], FLOOR) for a in arms}
    main_job = OVERHEAD_PER_JOB_S + sum(secs[a] + OVERHEAD_PER_RUN_S for a in arms)
    sweep_run = {a: SWEEP_FRACTION * secs[a] + OVERHEAD_PER_RUN_S for a in arms}
    sweep_expected = OVERHEAD_PER_JOB_S + sum((LRS + 0.5) * sweep_run[a] for a in arms)
    sweep_worst = OVERHEAD_PER_JOB_S + sum((LRS + 1) * sweep_run[a] for a in arms)
    main, sw_e, sw_w = gpu("main", int(main_job)), gpu("sweep", int(sweep_expected)), gpu("sweep", int(sweep_worst))
    return {
        "compute_per_arm_F1_token_equivalents": int(n_train * f_min),
        "tokens_per_arm": tokens,
        "est_train_seconds_per_arm": {a: round(s, 1) for a, s in secs.items()},
        "lr_sweep": {"runs_expected": LRS * len(arms) + len(arms) / 2, "runs_worst": (LRS + 1) * len(arms),
                     "est_s_expected": int(sweep_expected), "est_s_worst": int(sweep_worst),
                     "expected_usd": round(expected_usd(sw_e), 3), "worst_case_usd": round(worst_case_usd(sw_w), 3)},
        "main": {"jobs": SEEDS, "est_s_per_job": int(main_job), "expected_usd": round(SEEDS * expected_usd(main), 3),
                 "worst_case_usd": round(SEEDS * worst_case_usd(main), 3)},
        "expected_usd": round(expected_usd(sw_e) + SEEDS * expected_usd(main), 3),
        "worst_case_usd": round(worst_case_usd(sw_w) + SEEDS * worst_case_usd(main), 3),
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = json.loads((ROOT / "research/f5/accounting.json").read_text())["rows"]
    a0 = JOBS["gpu_f5_profile"]
    publish = JobPlan(name="f5-publish", kind="cpu", gpu=None, gpu_count=0, cpu_cores=2.0, memory_gib=4.0, est_duration_s=600,
                      timeout_s=1800, max_retries=0, est_extra_infra_usd=0.0, est_storage_gib=0.0, termination="proposal only")  # fmt: skip
    out = {
        "assumptions": {"n_train_tokens": N_TRAIN, "seeds": SEEDS, "f1_seconds_per_10M_tokens": 70.0, "flop_ratio_floor": FLOOR,
                        "overhead_per_job_s": OVERHEAD_PER_JOB_S, "overhead_per_run_s": OVERHEAD_PER_RUN_S,
                        "sweep_fraction_of_main_compute": SWEEP_FRACTION, "lrs": [3e-4, 1e-3, 3e-3],
                        "rate": "A100-80GB 0.000747 USD/s x 1.15 region multiplier + CPU/memory, infra/modal/plan.py"},
        "A0 profile (registered job gpu_f5_profile)": {"plan_sha256": a0.digest(), "expected_usd": round(a0.expected_usd(), 3),
                                                        "worst_case_usd": round(a0.worst_case_usd(), 3)},
        "A primary (6 arms, equal compute, sweep + 3 seeds)": phase(rows, PHASE_A, N_TRAIN),
        "B controls (8 arms, only after A is judged)": phase(rows, PHASE_B, N_TRAIN),
        "A sensitivity: 20M train tokens": phase(rows, PHASE_A, 2 * N_TRAIN),
        "checkpoint publication (CPU)": {"expected_usd": round(expected_usd(publish), 3), "worst_case_usd": round(worst_case_usd(publish), 3)},
    }  # fmt: skip
    keys = ("A0 profile (registered job gpu_f5_profile)", "A primary (6 arms, equal compute, sweep + 3 seeds)",
            "B controls (8 arms, only after A is judged)", "checkpoint publication (CPU)")  # fmt: skip
    out["total_A0_A_B_publish"] = {
        k: round(sum(out[p][k] for p in keys), 2) for k in ("expected_usd", "worst_case_usd")
    }
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
