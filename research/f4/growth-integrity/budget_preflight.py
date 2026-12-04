"""F4-00-R budget pre-flight: billed spend + worst/expected cost of every pending job vs the F4-02 registered limits.
Reads committed records only; changes no limit. Usage: PYTHONPATH=src:. python research/f4/growth-integrity/budget_preflight.py --json out"""

import argparse
import json
from decimal import Decimal
from pathlib import Path

from infra.modal import f4_01_publish_plan as pub
from infra.modal import f4_02_plan as plan
from infra.modal.jobs import JOBS

ROOT = Path(__file__).resolve().parents[3]
MARGIN = Decimal("0.20")  # the delayed-billing margin tests/unit/test_f4_02_plan.py applies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    billed = sum(Decimal(str(r["cost"])) for r in json.loads((ROOT / "research/f4/results/billing.json").read_text()))
    pending = {
        "cpu_test_suite": JOBS["cpu_test_suite"],
        "gpu_growth_integrity": JOBS["gpu_growth_integrity"],
        "f4_01_publish": pub.PLAN,
    }
    exp = {k: Decimal(str(round(p.expected_usd(), 4))) for k, p in pending.items()}
    worst = {k: Decimal(str(round(p.worst_case_usd(), 4))) for k, p in pending.items()}
    r = plan.budget_report()
    f4w, f4e = Decimal(str(r["worst_case_total_usd"])), Decimal(str(r["expected_total_usd"]))
    out = {
        "billed_usd_per_billing_json": str(billed),
        "not_in_billing_json": "the two 2026-12-04 cpu_test_suite attempts (research/f4/cpu-suite-f4-02-result.md); billing may lag",
        "pending_expected_usd": {k: str(v) for k, v in exp.items()},
        "pending_worst_case_usd": {k: str(v) for k, v in worst.items()},
        "f4_02_expected_usd": str(f4e),
        "f4_02_worst_case_usd": str(f4w),
        "f4_02_registered": {
            "limit_usd": str(plan.LIMIT_USD),
            "cumulative_limit_usd": str(plan.CUMULATIVE_LIMIT_USD),
            "prior_spend_basis_usd": str(plan.PRIOR_SPEND_BASIS_USD),
        },
        "projected_cumulative_worst_usd": str(billed + sum(worst.values()) + MARGIN + f4w),
        "projected_cumulative_if_pending_cost_expected_usd": str(billed + sum(exp.values()) + MARGIN + f4w),
        "fits_cumulative_limit_worst": billed + sum(worst.values()) + MARGIN + f4w <= plan.CUMULATIVE_LIMIT_USD,
        "fits_cumulative_limit_if_pending_cost_expected": billed + sum(exp.values()) + MARGIN + f4w
        <= plan.CUMULATIVE_LIMIT_USD,
        "note": "Projection only. Recompute from the real Modal billing after the publication; F4-02 limits are owner-registered and NOT changed here.",
    }
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
