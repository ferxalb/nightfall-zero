"""F3-B1 plans: bounds, digests and authorization binding (no cloud SDK, no torch)."""

from decimal import Decimal

import pytest
from infra.modal import f3b1_plan as p


def approval(action):
    keys = p.stage_keys(action)
    return {
        "action": action,
        "owner": p.OWNER,
        "approver": "o",
        "signed_on": "2026-12-05",
        "spend_limit_usd": str(p.stage_limit(action)),
        "plans": {k: p.PLANS[k].digest() for k in keys},
    }


def test_worst_cases_fit_their_limits_and_gpu_plans_are_a100_80gb_in_us():
    for action in (p.ACTION_PREFLIGHT, p.ACTION_TRAIN):
        t = p.stage_totals(action)
        assert 0 < t["expected_usd"] < t["worst_case_usd"] <= float(p.stage_limit(action))
    assert p.PLANS["preflight"].kind == "cpu" and p.PLANS["preflight"].gpu is None  # CPU work never gets a GPU
    assert all(pl.gpu == "A100-80GB" for k, pl in p.PLANS.items() if k != "preflight") and p.REGION == ["us"]


def test_authorization_must_bind_action_owner_digest_and_exact_limit():
    for action in (p.ACTION_PREFLIGHT, p.ACTION_TRAIN):
        for key in p.stage_keys(action):
            p.require_plan_approval(action, key, approval(action))
    bad = approval(p.ACTION_TRAIN)
    with pytest.raises(PermissionError):
        p.require_plan_approval(p.ACTION_PREFLIGHT, "preflight", bad)  # wrong action
    with pytest.raises(PermissionError):
        p.require_plan_approval(p.ACTION_TRAIN, "preflight", bad)  # key not in the stage
    for field, value in (("owner", "x"), ("approver", ""), ("signed_on", ""), ("spend_limit_usd", "11.00")):
        with pytest.raises(PermissionError):
            p.require_plan_approval(p.ACTION_TRAIN, "sampling", {**bad, field: value})
    with pytest.raises(PermissionError):
        p.require_plan_approval(p.ACTION_TRAIN, "sampling", {**bad, "plans": {**bad["plans"], "sampling": "0" * 64}})
    assert Decimal(str(p.stage_totals(p.ACTION_TRAIN)["worst_case_usd"])) <= p.LIMIT_TRAIN_USD
