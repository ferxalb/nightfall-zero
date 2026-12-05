import json
from pathlib import Path

import pytest
from infra.modal.genesis27m_train import (
    GITHUB_ACTIONS_LINUX_USD_PER_MINUTE,
    GITHUB_ACTIONS_MAX_COST_USD,
    GITHUB_ACTIONS_MAX_JOB_MINUTES,
    STAGE_LIMITS,
    execution_digests,
    verify_training_approval,
)
from scripts.genesis27m_training_authorization import config_sha256


def test_modal_and_actions_caps_are_bound_for_each_stage():
    assert GITHUB_ACTIONS_MAX_JOB_MINUTES == 390
    assert GITHUB_ACTIONS_LINUX_USD_PER_MINUTE == 0.006
    assert GITHUB_ACTIONS_MAX_COST_USD == 2.34
    assert STAGE_LIMITS["A"]["combined_max_cost_usd"] == 22.65
    assert STAGE_LIMITS["B-dialogue"]["combined_max_cost_usd"] == 5.91
    assert STAGE_LIMITS["C-instruction"]["combined_max_cost_usd"] == 5.91


def test_training_approval_rejects_a_plan_without_the_actions_cost_cap():
    config = json.loads(Path("configs/fi/genesis-27m-stage-a.json").read_text(encoding="utf-8"))
    approval = {
        "action": STAGE_LIMITS["A"]["action"],
        "owner": "Fernando Albornoz",
        "approver": "Fernando Albornoz",
        "signed_on": "2026-12-04",
        "tag": "genesis27m-auth-test",
        "execution_sources": execution_digests("A"),
        "config_sha256": config_sha256("A", config),
        "timeout_seconds": STAGE_LIMITS["A"]["timeout"],
        "startup_timeout_seconds": STAGE_LIMITS["A"]["startup_timeout"],
        "max_cost_usd": STAGE_LIMITS["A"]["max_cost_usd"],
        "github_actions_max_job_minutes": GITHUB_ACTIONS_MAX_JOB_MINUTES,
        "github_actions_rate_usd_per_minute": GITHUB_ACTIONS_LINUX_USD_PER_MINUTE,
        "github_actions_max_cost_usd": 0,
        "combined_max_cost_usd": STAGE_LIMITS["A"]["combined_max_cost_usd"],
    }
    with pytest.raises(PermissionError, match="github_actions_max_cost_usd"):
        verify_training_approval("A", approval, config)
