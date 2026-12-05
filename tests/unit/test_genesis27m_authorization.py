import json
from pathlib import Path

import pytest
from infra.modal.genesis27m_train import (
    GITHUB_ACTIONS_LINUX_USD_PER_MINUTE,
    GITHUB_ACTIONS_MAX_COST_USD,
    GITHUB_ACTIONS_MAX_JOB_MINUTES,
    STAGE_LIMITS,
    execution_digests,
    execution_environment,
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
        "snapshot": "a" * 64,
        "snapshot_manifest_sha256": "b" * 64,
        "tokenizer_manifest_sha256": "c" * 64,
        "tokenizer_sha256": "d" * 64,
        "parent_checkpoint_path": None,
        "parent_checkpoint_sha256": None,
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
    approval["execution_environment"] = execution_environment("A", approval)
    with pytest.raises(PermissionError, match="github_actions_max_cost_usd"):
        verify_training_approval("A", approval, config)


def test_training_approval_binds_private_snapshot_and_checkpoint_scope():
    config = json.loads(Path("configs/fi/genesis-27m-stage-a.json").read_text(encoding="utf-8"))
    approval = {
        "action": STAGE_LIMITS["A"]["action"],
        "owner": "Fernando Albornoz",
        "approver": "Fernando Albornoz",
        "signed_on": "2026-12-04",
        "tag": "genesis27m-auth-test",
        "snapshot": "a" * 64,
        "snapshot_manifest_sha256": "b" * 64,
        "tokenizer_manifest_sha256": "c" * 64,
        "tokenizer_sha256": "d" * 64,
        "parent_checkpoint_path": None,
        "parent_checkpoint_sha256": None,
        "execution_sources": execution_digests("A"),
        "config_sha256": config_sha256("A", config),
    }
    approval["execution_environment"] = execution_environment("A", approval)
    approval["execution_environment"]["inputs"]["snapshot"]["test_split_read"] = True

    with pytest.raises(PermissionError, match="private data and checkpoint scope"):
        verify_training_approval("A", approval, config)


def test_conversation_stage_scope_pins_parent_and_read_only_inputs():
    approval = {
        "tag": "genesis27m-campaign",
        "snapshot": "a" * 64,
        "snapshot_manifest_sha256": "b" * 64,
        "tokenizer_manifest_sha256": "c" * 64,
        "tokenizer_sha256": "d" * 64,
        "parent_checkpoint_path": "genesis27m-campaign/A/model.pt",
        "parent_checkpoint_sha256": "e" * 64,
    }
    scope = execution_environment("B-dialogue", approval)

    assert scope["network_access"] == "blocked"
    assert scope["inputs"]["snapshot"]["access"] == "read_only"
    assert scope["inputs"]["snapshot"]["test_split_read"] is False
    assert scope["inputs"]["tokenizer"]["access"] == "read_only"
    assert scope["output"]["path"] == "/vol/genesis27m/genesis27m-campaign/B"
    assert scope["output"]["parent_checkpoint_path"] == "genesis27m-campaign/A/model.pt"

    approval["parent_checkpoint_path"] = "another-campaign/A/model.pt"
    with pytest.raises(ValueError, match="same-campaign parent"):
        execution_environment("B-dialogue", approval)


def test_stage_a_allows_proportionate_caps_and_optional_continuation():
    scope = execution_environment(
        "A",
        {
            "tag": "genesis27m-stage-a-v2",
            "snapshot": "a" * 64,
            "snapshot_manifest_sha256": "b" * 64,
            "tokenizer_manifest_sha256": "c" * 64,
            "tokenizer_sha256": "d" * 64,
            "parent_checkpoint_path": "genesis27m-stage-a-v1/A/checkpoint.pt",
            "parent_checkpoint_sha256": "e" * 64,
        },
    )
    assert scope["output"]["parent_checkpoint_path"] == "genesis27m-stage-a-v1/A/checkpoint.pt"
    assert scope["output"]["parent_checkpoint_sha256"] == "e" * 64

    with pytest.raises(ValueError, match="both parent_checkpoint_path"):
        execution_environment(
            "A",
            {
                "tag": "genesis27m-stage-a-v2",
                "snapshot": "a" * 64,
                "snapshot_manifest_sha256": "b" * 64,
                "tokenizer_manifest_sha256": "c" * 64,
                "tokenizer_sha256": "d" * 64,
                "parent_checkpoint_path": "genesis27m-stage-a-v1/A/checkpoint.pt",
            },
        )
