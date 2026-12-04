"""Exposure check before each paid F4 step (.github/workflows/f4.yml). Fail-closed: exits non-zero when billing cannot be read
or the projected cumulative spend of this line of work exceeds the registered limit. Changes no limit.

billed = union of research/f4/results/billing.json and live Modal billing (`modal billing report`), per (app id, interval),
taking the larger cost, over apps named nightfall-zero*. F4-02's own spend is bounded by its worst case and counted once.
Before F4-02 it also requires prior spend (excluding F4-02) + delayed-billing margin
<= the prior spend stated in the signed F4-02 authorization, which is the amount the authorization binds.

Projected = prior spend + margin + WORST CASE of every step still to run (--remaining) + F4-02 worst case.

Usage: python research/f4/ci_exposure.py --out <json> --remaining cpu_suite,publish,growth_gate [--f4-02-authorization <signed.json>]
"""

import argparse
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from infra.modal import f4_01_publish_plan as pub
from infra.modal import f4_02_plan as plan
from infra.modal.jobs import JOBS

ROOT = Path(__file__).resolve().parents[2]
MARGIN = Decimal("0.20")


def _report(*args: str) -> list[dict]:
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "modal", "billing", "report", "--json", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"modal billing report {' '.join(args)}: exit {out.returncode}: {out.stderr.strip()[-800:]}")
    return json.loads(out.stdout)


def _live() -> tuple[list[dict], list[str]]:
    """This month's rows (all earlier spend of this line is in billing.json); falls back to today, the form H1 CI used."""
    errors = []
    for args in (("--for", "this month"), ("--for", "today")):
        try:
            return _report(*args), errors + [f"used {' '.join(args)}"]
        except (RuntimeError, json.JSONDecodeError) as exc:
            errors.append(str(exc))
    raise RuntimeError(" | ".join(errors))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--f4-02-authorization")
    ap.add_argument("--remaining", default="", help="comma list of steps not yet run: cpu_suite,publish,growth_gate")
    a = ap.parse_args()
    rows = json.loads((ROOT / "research/f4/results/billing.json").read_text())
    try:
        live, billing_notes = _live()
    except RuntimeError as exc:
        print(f"billing unreadable, refusing to launch: {exc}", file=sys.stderr)
        Path(a.out).write_text(json.dumps({"ok": False, "billing_error": str(exc)}, indent=1) + "\n")
        return 1
    best: dict[tuple, Decimal] = {}
    for r in [*rows, *live]:
        if not str(r.get("description", "")).startswith("nightfall-zero"):
            continue
        k = (r["object_id"], r["interval_start"])
        best[k] = max(best.get(k, Decimal(0)), Decimal(str(r["cost"])))
    billed = sum(best.values(), Decimal(0))
    f4_02_ids = {r["object_id"] for r in live if str(r.get("description", "")).startswith("nightfall-zero-f4-02")}
    f4_02_billed = sum((v for (oid, _), v in best.items() if oid in f4_02_ids), Decimal(0))
    prior = billed - f4_02_billed  # F4-02's own spend is bounded by its worst case, counted once below
    other = sum(
        (Decimal(str(r["cost"])) for r in live if not str(r.get("description", "")).startswith("nightfall-zero")),
        Decimal(0),
    )
    f4w = Decimal(str(plan.budget_report()["worst_case_total_usd"]))
    steps = {
        "cpu_suite": JOBS["cpu_test_suite"].worst_case_usd(),
        "publish": pub.PLAN.worst_case_usd(),
        "growth_gate": JOBS["gpu_growth_integrity"].worst_case_usd(),
    }
    remaining = [x for x in a.remaining.split(",") if x]
    if unknown := set(remaining) - set(steps):
        print(f"unknown remaining steps {unknown}", file=sys.stderr)
        return 1
    pending_worst = Decimal(str(round(sum(steps[x] for x in remaining), 4)))
    projected = prior + MARGIN + pending_worst + f4w
    rec = {
        "billed_nightfall_zero_usd": str(billed),
        "billed_f4_02_so_far_usd": str(f4_02_billed),
        "prior_spend_excluding_f4_02_usd": str(prior),
        "other_workspace_apps_usd_not_counted": str(other),
        "delayed_billing_margin_usd": str(MARGIN),
        "f4_02_worst_case_usd": str(f4w),
        "remaining_steps": remaining,
        "remaining_steps_worst_case_usd": str(pending_worst),
        "projected_cumulative_usd": str(projected),
        "cumulative_limit_usd": str(plan.CUMULATIVE_LIMIT_USD),
        "f4_02_limit_usd": str(plan.LIMIT_USD),
        "billing_query": billing_notes,
        "live_rows": live,
    }
    ok = projected <= plan.CUMULATIVE_LIMIT_USD and f4w <= plan.LIMIT_USD
    if a.f4_02_authorization:
        stated = Decimal(str(json.loads(Path(a.f4_02_authorization).read_text())["prior_spend_usd_with_margin"]))
        rec["signed_prior_spend_usd_with_margin"] = str(stated)
        ok = ok and prior + MARGIN <= stated
    rec["ok"] = ok
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "live_rows"}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
