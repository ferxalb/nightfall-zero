"""F2-RS01 unit tests (CPU, random test-only tensors; none of this ever enters a corpus)."""

import json
import math

import pytest

from tests.torchgate import require_torch

torch = require_torch()
from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.foundation import Foundation, foundation_loss  # noqa: E402
from rina.training.controls import Control  # noqa: E402
from rina.training.rs01 import (  # noqa: E402
    StepRunner,
    esa100,
    group_of_name,
    loop_router_stats,
    make_optimizer,
    make_schedule,
    router_forward_diagnostics,
    router_gradient_decomposition,
)
from rina.training.rs01_controls import (  # noqa: E402
    BOUNDS,
    LN_VOCAB,
    TARGET_LOGIT_RMS,
    FairControl,
    check_control_gate,
    control_embed_std,
    init_statistics,
)
from rina.training.step import train_step  # noqa: E402

TINY = FoundationConfig(
    vocab=64,
    width=32,
    heads=4,
    experts=8,
    hidden=16,
    rank=4,
    loops=2,
    chunk_size=8,
    train_seq_len=32,
    temporal_backend="chunk",
    expert_backend="loop",
)
CFG = {
    "clip_norm": 1.0,
    "balance_coef": 0.01,
    "loss_impl": "ignore_index",
    "lr": 1e-3,
    "router_lr": 5e-4,
    "betas": [0.9, 0.95],
    "eps": 1e-8,
    "weight_decay": 0.1,
    "warmup_steps": 3,
    "max_steps": 8,
    "min_lr_ratio": 0.1,
}


def batch(cfg, seed, b=3, t=32):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, cfg.vocab, (b, t), generator=g)
    valid = torch.ones(b, t, dtype=torch.bool)
    valid[:, -5:] = False  # padding
    reset = torch.zeros(b, t, dtype=torch.bool)
    reset[:, 0] = True
    reset[:, 13] = True
    return ids, valid, reset


def tiny(seed=1):
    torch.manual_seed(seed)
    return Foundation(TINY)


# -------------------------------------------------------------------------------------------- controls
def test_parameter_counts_unchanged_by_the_corrected_initialization():
    cfg = FoundationConfig(train_seq_len=512)
    for kind, width, hidden, expected in (("recurrent", 252, 926, 5_576_028), ("dense", 292, 4599, 5_575_959)):
        old = sum(p.numel() for p in Control(cfg, kind, width, hidden).parameters())
        new = sum(p.numel() for p in FairControl(cfg, kind, width, hidden).parameters())
        assert old == new == expected


def test_embedding_and_position_scale_follow_the_registered_rule():
    cfg = FoundationConfig(train_seq_len=512)
    assert TARGET_LOGIT_RMS == pytest.approx(0.32)
    for kind, width, hidden in (("recurrent", 252, 926), ("dense", 292, 4599)):
        torch.manual_seed(3)
        model = FairControl(cfg, kind, width, hidden)
        assert float(model.embedding.weight.std()) == pytest.approx(control_embed_std(width), rel=0.01)
        assert control_embed_std(width) * math.sqrt(width) == pytest.approx(0.32)
        if kind == "dense":
            assert float(model.position.weight.std()) == pytest.approx(control_embed_std(width), rel=0.01)


def test_corrected_controls_start_near_uniform_and_pass_the_gate_old_controls_fail_it():
    cfg = FoundationConfig(train_seq_len=512, temporal_backend="chunk", expert_backend="loop")
    mb = batch(cfg, 11, b=4, t=96)
    torch.manual_seed(5)
    f1 = Foundation(cfg)
    ref = init_statistics(f1, mb)
    ref["validation_ce"] = ref["batch_ce"]  # random test tokens stand in for the validation set on CPU
    assert abs(ref["batch_ce"] - LN_VOCAB) < 0.15
    for kind, width, hidden in (("recurrent", 252, 926), ("dense", 292, 4599)):
        torch.manual_seed(5)
        fair = FairControl(cfg, kind, width, hidden)
        stats = init_statistics(fair, mb)
        stats["validation_ce"] = stats["batch_ce"]
        passed, checks = check_control_gate(stats, ref)
        assert passed, checks
        torch.manual_seed(5)
        old = Control(cfg, kind, width, hidden)
        bad = init_statistics(old, mb)
        bad["validation_ce"] = bad["batch_ce"]
        assert not check_control_gate(bad, ref)[0]
        assert bad["batch_ce"] > 15 or bad["logit_rms"] > 2.0  # the defect the gate must catch


def test_gate_applies_every_registered_bound():
    ref = {"validation_ce": 9.05, "logit_rms": 0.30, "logit_max_abs": 1.9, "grad_norm": 0.6}
    ok = {"validation_ce": 9.06, "logit_rms": 0.31, "logit_max_abs": 1.8, "grad_norm": 0.7}
    assert check_control_gate(ok, ref)[0]
    for field, value in (("validation_ce", 9.30), ("logit_rms", 0.5), ("logit_max_abs", 5.0), ("grad_norm", 9.0)):
        passed, checks = check_control_gate({**ok, field: value}, ref)
        assert not passed and any(not c["pass"] for c in checks)
    assert BOUNDS["ce_abs_low"] < LN_VOCAB < BOUNDS["ce_abs_high"]


# -------------------------------------------------------------------------------------------- optimizer
def test_reference_arm_param_groups_are_bitwise_identical_to_single_group_adamw():
    mb = batch(TINY, 2)
    ref_cfg = {**CFG, "router_lr": CFG["lr"]}
    a, b = tiny(7), tiny(7)
    opt_a = make_optimizer(a, ref_cfg)
    opt_b = torch.optim.AdamW(
        b.parameters(), lr=CFG["lr"], betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, foreach=False
    )
    sch_a = torch.optim.lr_scheduler.LambdaLR(opt_a, make_schedule(ref_cfg))
    sch_b = torch.optim.lr_scheduler.LambdaLR(opt_b, make_schedule(ref_cfg))
    for _ in range(5):
        for m, o, s in ((a, opt_a, sch_a), (b, opt_b, sch_b)):
            train_step(
                m,
                o,
                [mb],
                loss_impl="ignore_index",
                balance_coef=0.01,
                before_optimizer=lambda mm: torch.nn.utils.clip_grad_norm_(mm.parameters(), 1.0),
            )
            s.step()
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


def test_router_group_has_half_peak_lr_and_the_same_schedule_multiplier():
    model = tiny()
    opt = make_optimizer(model, CFG)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, make_schedule(CFG))
    names = [g["name"] for g in opt.param_groups]
    assert names == ["global", "router"]
    for _ in range(CFG["warmup_steps"] - 1):
        sch.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(CFG["lr"])  # peak reached at the end of warmup
    assert opt.param_groups[1]["lr"] == pytest.approx(CFG["router_lr"])
    assert sum(len(g["params"]) for g in opt.param_groups) == len(list(model.parameters()))


# -------------------------------------------------------------------------------------------- diagnostics
def test_plastic_a_and_b_are_separate_groups():
    assert group_of_name("experts.3.plastic_a.weight") == "plastic_a"
    assert group_of_name("experts.3.plastic_b.weight") == "plastic_b"
    assert group_of_name("experts.0.gate.weight") == "stable"
    assert group_of_name("router.weight") == "router"
    assert group_of_name("embedding.weight") == "shared"


def test_router_statistics_are_consistent():
    mb = batch(TINY, 4)
    model = tiny()
    loops = router_forward_diagnostics(model, mb)
    assert len(loops) == TINY.loops
    for s in loops:
        assert sum(s["hard_load"]) == pytest.approx(1.0)
        assert sum(s["mean_prob"]) == pytest.approx(1.0, abs=1e-5)
        assert 0 <= s["prob_margin_mean"] <= 1 and s["logit_margin_mean"] >= 0
        assert 0 <= s["softmax_entropy_normalized"] <= 1 + 1e-6 and 0 <= s["hard_entropy_normalized"] <= 1 + 1e-6
        assert s["logit_max_abs"] >= s["logit_rms"] > 0
    flat = torch.zeros(6, 8)
    one = loop_router_stats(flat, torch.tensor([True] * 6))
    assert one["softmax_entropy_normalized"] == pytest.approx(1.0) and one["prob_margin_mean"] == pytest.approx(0.0)
    assert all(p.grad is None for p in model.parameters())  # the diagnostic pass leaves no gradients


def test_lm_and_aux_router_gradient_parts_sum_to_the_training_gradient():
    mb = batch(TINY, 5)
    model = tiny(9)
    parts = router_gradient_decomposition(model, mb, 0.01, "ignore_index")
    assert all(p.grad is None for p in model.parameters())  # autograd.grad does not touch .grad
    ids, valid, reset = mb
    logits, _, balance, _ = model(ids, reset=reset, valid=valid)
    loss, _ = foundation_loss(logits, balance, ids, valid, reset, balance_coef=0.01, impl="ignore_index")
    loss.backward()
    actual = float(model.router.weight.grad.norm())
    assert parts["total"]["combined_grad_norm"] == pytest.approx(actual, rel=1e-4)
    assert parts["total"]["lm_grad_norm"] > 0 and parts["total"]["aux_grad_norm"] > 0
    assert len(parts["per_loop"]) == TINY.loops


def test_instrumented_step_is_bitwise_identical_to_plain_training_and_serializes():
    mb = batch(TINY, 6)
    inst, plain = tiny(3), tiny(3)
    opt_i, opt_p = make_optimizer(inst, CFG), make_optimizer(plain, CFG)
    sch_i = torch.optim.lr_scheduler.LambdaLR(opt_i, make_schedule(CFG))
    sch_p = torch.optim.lr_scheduler.LambdaLR(opt_p, make_schedule(CFG))
    runner = StepRunner(inst, opt_i, CFG, "cpu", decomposition_steps=(1, 3))
    records = []
    for step in range(1, 6):
        records.append(runner.run_step(step, mb))
        sch_i.step()
        out = train_step(
            plain,
            opt_p,
            [mb],
            loss_impl="ignore_index",
            balance_coef=0.01,
            before_optimizer=lambda m: torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0),
        )
        sch_p.step()
        assert records[-1]["train_ce"] == float(out["ce"])
    runner.close()
    assert all(torch.equal(p, q) for p, q in zip(inst.parameters(), plain.parameters(), strict=True))
    json.dumps(records, allow_nan=False)  # every record is strictly JSON-serializable
    first = records[0]
    assert first["plasticity"]["plastic_b"]["update_relative"] is None  # plastic_b starts exactly at zero
    assert first["plasticity"]["plastic_a"]["update_relative"] is not None
    assert first["learning_rate_router"] == pytest.approx(first["learning_rate_global"] / 2)
    assert "router_gradient_decomposition" in records[0] and "router_gradient_decomposition" not in records[1]
    assert len(first["expert_grad_norm_pre_clip"]) == 8 and len(first["router_row_grad_norm_pre_clip"]) == 8
    assert len(first["router_by_loop"]) == 2 and first["step_seconds_core"] <= first["step_seconds_total"]
    # decomposition of the first step reproduces the router gradient norm measured inside the real step
    assert records[0]["router_gradient_decomposition"]["total"]["combined_grad_norm"] == pytest.approx(
        first["plasticity"]["router"]["grad_norm"], rel=1e-4
    )


# -------------------------------------------------------------------------------------------- ESA-100
def _esa_inputs(collapse_at=None):
    curve = {
        s: {"validation": v, "train_subset16": v} for s, v in ((0, 9.0), (10, 8.7), (20, 7.8), (50, 6.2), (100, 5.4))
    }
    ok = {"collapse_flag": False, "normalized_entropy": 0.95, "min_load": 0.06, "max_load": 0.2}
    routing = {s: {k: [dict(ok), dict(ok)] for k in ("validation", "train_subset16", "train_full")} for s in curve}
    if collapse_at is not None:
        routing[collapse_at]["validation"][1] = {**ok, "collapse_flag": True, "normalized_entropy": 0.6}
    return curve, routing, [[False] * 8] * 100


def test_esa100_unchanged_criteria():
    curve, routing, none = _esa_inputs()
    assert esa100(curve, routing, True, none)["ESA100_PASS"]
    curve, routing, none = _esa_inputs(collapse_at=20)
    verdict = esa100(curve, routing, True, none)
    assert not verdict["ESA100_PASS"] and not verdict["b_no_collapse_indicator_at_any_original_evaluation_point"]
    assert verdict["collapse_indicators"][0]["step"] == 20
    curve, routing, none = _esa_inputs()
    curve[50]["validation"] = 8.0  # validation rises 20 -> 50: violates non-increasing
    assert not esa100(curve, routing, True, none)["d_validation_reduction_at_least_10pct_and_nonincreasing"]
    assert not esa100(*_esa_inputs()[:2], True, [[False, True] + [False] * 6])[
        "a_finite_and_every_expert_received_gradient_every_update"
    ]
