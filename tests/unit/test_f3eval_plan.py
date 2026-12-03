"""F3 evaluation plan: cost bound, authorization binding and read-only/no-write guarantees (no cloud, no torch)."""

import json
import re
from decimal import Decimal
from pathlib import Path

import pytest
from infra.modal import f3eval_plan as plan

ROOT = Path(__file__).resolve().parents[2]


def _approval(**over):
    base = {
        "action": plan.ACTION,
        "owner": plan.OWNER,
        "approver": "test-only",
        "signed_on": "2000-01-01",
        "spend_limit_usd": "1.00",
        "plans": plan.plan_digests(),
    }
    return {**base, **over}


def test_worst_case_is_below_one_dollar_and_cpu_never_gets_a_gpu():
    assert Decimal(str(round(plan.worst_case_total_usd(), 6))) < plan.SPEND_LIMIT_USD == Decimal("1.00")
    assert plan.expected_total_usd() < plan.worst_case_total_usd()
    assert plan.HF_SAVE.kind == "cpu" and plan.HF_SAVE.gpu is None
    assert (
        plan.EVAL.gpu == "A100-80GB"
        and plan.EVAL.gpu_count == 1
        and plan.EVAL.max_retries == 0
        and plan.HF_SAVE.max_retries == 0
    )


@pytest.mark.parametrize("key", ["hf_save", "eval"])
def test_authorization_is_required_and_exact(key):
    plan.require_plan_approval(key, _approval())
    for bad in (
        _approval(approver=""),
        _approval(signed_on=None),
        _approval(spend_limit_usd="1.01"),
        _approval(action="f3a-f1"),
        _approval(plans={**plan.plan_digests(), key: "0" * 64}),
    ):
        with pytest.raises(PermissionError):
            plan.require_plan_approval(key, bad)


def test_modal_job_source_guarantees():
    src = (ROOT / "infra/modal/f3eval.py").read_text()
    assert src.count(".read_only()") == 3  # checkpoints, snapshots, tokenizers
    gpu_block = src[src.index("def eval_remote") - 700 : src.index("def eval_remote")]
    flat = re.sub(r"\s+", " ", gpu_block)
    assert (
        "block_network=True" in flat
        and '"/vol/checkpoints": checkpoints_ro' in flat
        and '"/vol/snapshots": snapshots_ro' in flat
    )
    assert "nz-checkpoints" in src and 'Volume.from_name("nz-checkpoints").read_only()' in src
    assert re.search(r"retries=0", src)


def test_eval_module_never_trains_or_touches_test_split():
    text = (ROOT / "src/rina/training/f3_eval.py").read_text()
    assert ".backward(" not in text and "torch.save" not in text and "AdamW" not in text and ".step()" not in text
    assert '"test"' not in text.replace('"test_split_read"', "")
    job = (ROOT / "infra/modal/f3eval.py").read_text()
    assert 'verified_rows(snapshot, "test")' not in job


def test_committed_f3a_evidence_binds_three_completed_checkpoints():
    recorded = plan.recorded_checkpoints(ROOT)
    assert sorted(recorded) == ["f1-s20261210", "f1-s20261211", "f1-s20261212"]
    assert all(len(v["checkpoint_sha256"]) == 64 and 5.0 < v["validation_ce_at_1000"] < 5.5 for v in recorded.values())
    assert json.loads((ROOT / "research/f3a/results/f1-s20261210/status.json").read_text())["status"] == "completed"


def test_git_bound_result_never_contains_corpus_derived_text():
    from infra.modal.f3eval import git_safe

    item = {
        "domain": "legal",
        "prompt_ids": [5, 6],
        "generated_ids": [7],
        "prompt_text": "secret corpus words",
        "generated_text": "more words",
        "distinct_bigram_fraction": 1.0,
    }
    out = git_safe({"arms": {"a": {"generation": {"items": [item]}}}})
    kept = out["arms"]["a"]["generation"]["items"][0]
    assert (
        "prompt_text" not in kept
        and "generated_text" not in kept
        and "prompt_ids" not in kept
        and "generated_ids" not in kept
    )
    assert (
        kept["distinct_bigram_fraction"] == 1.0 and len(kept["prompt_sha256"]) == 64 and "secret" not in json.dumps(out)
    )
    assert item["prompt_text"] == "secret corpus words"  # the original (volume) copy is untouched
