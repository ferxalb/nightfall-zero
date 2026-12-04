"""First Intelligence trainer guards and campaign plan (no data, no GPU)."""

import json
import math

import pytest

torch = pytest.importorskip("torch")

from infra.modal import fi_plan  # noqa: E402

from rina.training import fi  # noqa: E402


def test_stopper_early_stop_and_divergence():
    s = fi.Stopper(patience=2, min_delta=0.01, diverge_margin=0.5)
    assert s.update(0, 3.0) is None and s.update(1, 2.0) is None
    assert s.update(2, 1.995) is None  # below min_delta: stale 1, best moves
    assert s.best == 1.995 and s.update(3, 2.0) == "early_stop"
    d = fi.Stopper(patience=10, min_delta=0.0, diverge_margin=0.5)
    d.update(0, 2.0)
    assert d.update(1, 2.6) == "divergence"
    assert fi.Stopper(1, 0, 1).update(0, math.nan) == "nonfinite_validation"


def test_config_validation_and_authorization_refusals():
    cfg = fi_plan.LADDER["F1-d256"]
    fi.validate_config(cfg)
    with pytest.raises(ValueError):
        fi.validate_config({**cfg, "precision": "bf16"})
    with pytest.raises(ValueError):
        fi.validate_config({k: v for k, v in cfg.items() if k != "patience"})
    binding = {
        "config_sha256": fi.config_sha256(cfg),
        "snapshot": "s",
        "snapshot_manifest_sha256": "m",
        "tokenizer_manifest_sha256": "t",
    }
    with pytest.raises(PermissionError):
        fi.check_authorization(None, cfg, binding, smoke=False)
    with pytest.raises(PermissionError):  # smoke runs are CPU-only
        fi.check_authorization(None, cfg, binding, smoke=True)
    unsigned = {
        "owner": "o",
        "approver": "",
        "signed_on": "",
        "action": fi.ACTION,
        "configs": {"x": binding["config_sha256"]},
        **binding,
    }
    with pytest.raises(PermissionError):
        fi.check_authorization(unsigned, cfg, binding, smoke=False)
    signed = {**unsigned, "approver": "o", "signed_on": "2026-12-05"}
    fi.check_authorization(signed, cfg, binding, smoke=False)
    with pytest.raises(PermissionError):
        fi.check_authorization({**signed, "snapshot": "other"}, cfg, binding, smoke=False)


def test_campaign_plans_are_bounded_and_a100_only():
    for p in fi_plan.PLANS.values():
        p.validate()
        assert p.gpu == "A100-80GB" and p.max_retries == 0
    assert fi_plan.worst_case_campaign_usd() <= float(fi_plan.LIMIT_USD)
    for cfg in fi_plan.all_configs().values():
        fi.validate_config(cfg)
        assert cfg["max_supervised_tokens"] == fi_plan.MAX_EPOCHS * fi_plan.UNIQUE_TRAIN_TOKENS


def test_choose_main_rule():
    spread, best = fi_plan.F3A_SEED_SPREAD_BPB, fi_plan.BEST_EXISTING_BPB
    names = list(fi_plan.WIDTHS)
    no_gain = dict.fromkeys(names, best - spread / 2)
    assert fi_plan.choose_main(no_gain) is None
    scores = dict(zip(names, (1.80, 1.75, 1.74, 1.73), strict=True))
    assert fi_plan.choose_main(scores) == "W-d384"  # smallest within the spread of the lowest
    assert fi_plan.choose_main({**scores, "W-d768": math.nan}) is None
    assert fi_plan.choose_main({"F1-d256": 1.0}) is None


def test_unsigned_draft_refused(tmp_path):
    d = fi_plan.draft()
    p = tmp_path / "a.json"
    p.write_text(json.dumps(d))
    with pytest.raises(PermissionError):
        fi_plan.require_approval(p, "ladder/F1-d256")
    p.write_text(json.dumps({**d, "approver": "Owner", "signed_on": "2026-12-05"}))
    assert fi_plan.require_approval(p, "ladder/F1-d256")["action"] == fi_plan.ACTION
    p.write_text(json.dumps({**d, "approver": "Owner", "signed_on": "2026-12-05", "spend_limit_usd": "1.00"}))
    with pytest.raises(PermissionError):
        fi_plan.require_approval(p, "ladder/F1-d256")
