"""OPT-05 training readiness: one effective optimizer step, gradient accumulation at a fixed effective batch,
backend equivalence through AdamW, checkpoint/resume. Random-token TEST tensors only (never a corpus).

Tolerances are inherited: FP32 2e-4 (values), 5e-4 (parameter gradients, as test_foundation/test_optimized).
"""

import dataclasses

import pytest

from tests.torchgate import require_torch

torch = require_torch()

from rina.architecture.foundation import Foundation, FoundationConfig, foundation_loss  # noqa: E402
from rina.training.step import (  # noqa: E402
    build,
    checkpoint_state,
    optimizer_state_bytes,
    restore_checkpoint,
    train_step,
)

V = 32
SMALL = dict(vocab=V, width=16, heads=2, experts=4, hidden=24, rank=4, chunk_size=4)
BACKENDS = {
    "loop": {},
    "loop_fused": {"expert_backend": "loop_fused", "temporal_backend": "chunk_wy"},
    "grouped": {"expert_backend": "grouped", "temporal_backend": "chunk_wy"},
    "grouped_v2": {
        "expert_backend": "grouped",
        "grouped_select": "index",
        "grouped_layout": "v2",
        "temporal_backend": "chunk_wy",
    },
}


def close(a, b, tol=2e-4):
    torch.testing.assert_close(a, b, atol=tol, rtol=tol)


def batch(b=4, t=19, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V, (b, t), generator=g)
    valid = torch.rand(b, t, generator=g) > 0.1
    valid[:, 0] = True
    valid[b // 2 :, t - 3 :] = False
    reset = (torch.rand(b, t, generator=g) < 0.1) & valid
    return ids, valid, reset


def split(full, k):
    ids, valid, reset = full
    n = ids.shape[0] // k
    return [(ids[i * n : (i + 1) * n], valid[i * n : (i + 1) * n], reset[i * n : (i + 1) * n]) for i in range(k)]


class _Capture:
    """Optimizer stand-in that records the gradients the step would apply (and applies nothing)."""

    def __init__(self, model):
        self.model, self.grads = model, None

    def zero_grad(self, set_to_none=True):
        self.model.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.grads = {n: None if p.grad is None else p.grad.clone() for n, p in self.model.named_parameters()}


def _model(backend="loop", seed=3, **kw):
    torch.manual_seed(seed)
    m = Foundation(FoundationConfig(**SMALL, **BACKENDS[backend], **kw))
    with torch.no_grad():
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.2)
    return m


def test_single_microbatch_step_is_exactly_the_canonical_objective_plus_adamw():
    full = batch()
    a, b = _model(), _model()
    oa = torch.optim.AdamW(a.parameters(), lr=1e-3, weight_decay=0.1)
    ob = torch.optim.AdamW(b.parameters(), lr=1e-3, weight_decay=0.1)
    out = train_step(a, oa, [full])
    ob.zero_grad(set_to_none=True)
    logits, _, bal, _ = b(full[0], reset=full[2], valid=full[1])
    total, ce = foundation_loss(logits, bal, full[0], full[1], full[2])
    total.backward()
    ob.step()
    assert torch.equal(out["ce"], ce.detach()) and torch.equal(out["loss"], total.detach())
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(p, q)


@pytest.mark.parametrize("backend", list(BACKENDS))
@pytest.mark.parametrize("k", [2, 4])
def test_accumulation_at_fixed_effective_batch_is_exact_for_ce(backend, k):
    """balance_coef=0: K microbatches give the same CE and the same gradient as one call on the whole batch."""
    full = batch()
    grads, ces = [], []
    for parts in ([full], split(full, k)):
        m = _model(backend)
        cap = _Capture(m)
        out = train_step(m, cap, parts, balance_coef=0.0, loss_impl="ignore_index")
        grads.append(cap.grads)
        ces.append(out["ce"])
        assert int(out["supervised_tokens"]) == int((full[1][:, :-1] & full[1][:, 1:] & ~full[2][:, 1:]).sum())
    close(ces[1], ces[0])
    for n in grads[0]:
        assert (grads[0][n] is None) == (grads[1][n] is None), n
        if grads[0][n] is not None:
            close(grads[1][n], grads[0][n], 5e-4)


def test_accumulated_balance_is_the_valid_weighted_mean_of_per_call_balances():
    """The documented estimator (step.py docstring): not the balance of the concatenated batch."""
    full = batch()
    parts = split(full, 2)
    m = _model()
    out = train_step(m, _Capture(m), parts)
    with torch.no_grad():
        bals = [m(ids, reset=r, valid=v)[2] for ids, v, r in parts]
        whole = m(full[0], reset=full[2], valid=full[1])[2]
    w = torch.stack([v.sum() for _, v, _ in parts]).float()
    close(out["balance"], (torch.stack(bals) * w / w.sum()).sum(), 1e-6)
    assert float((out["balance"] - whole).abs()) > 0  # differs from the whole-batch statistic, as documented


@pytest.mark.parametrize("backend", ["loop_fused", "grouped", "grouped_v2"])
def test_full_step_backend_equivalence_none_sets_gradients_and_adamw_structure(backend):
    """Router collapsed onto expert 0..1 in microbatch 1 only (expert 3 can never win): the release must keep
    the oracle's None-set across microbatches; AdamW state structure and step counts must match over 3 steps."""
    full = batch(seed=1)
    parts = split(full, 2)
    runs = {}
    for name in ("loop", backend):
        m = _model(name)
        with torch.no_grad():
            m.router.weight[3] = m.router.weight[0]
        cap = _Capture(m)
        train_step(m, cap, parts, loss_impl="ignore_index")
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
        for s in range(3):
            train_step(m, opt, split(batch(seed=10 + s), 2), loss_impl="ignore_index")
        runs[name] = (cap.grads, {n: opt.state.get(p, {}) for n, p in m.named_parameters()})
    (ga, sa), (gb, sb) = runs["loop"], runs[backend]
    for n in ga:
        assert (ga[n] is None) == (gb[n] is None), n
        if ga[n] is not None:
            close(gb[n], ga[n], 5e-4)
    assert ga["experts.3.gate.weight"] is None
    for n in sa:
        assert sa[n].keys() == sb[n].keys(), n
        if sa[n]:
            assert float(sa[n]["step"]) == float(sb[n]["step"]), n


@pytest.mark.parametrize("backend", list(BACKENDS))
def test_checkpoint_resume_is_bit_identical_to_uninterrupted(backend, tmp_path):
    cfg = FoundationConfig(**SMALL, **BACKENDS[backend])
    data = [split(batch(seed=20 + s), 2) for s in range(4)]
    m, opt = build(cfg, seed=5)
    for mbs in data:
        train_step(m, opt, mbs)
    r, ropt = build(cfg, seed=5)
    for mbs in data[:2]:
        train_step(r, ropt, mbs)
    path = tmp_path / "ckpt.pt"
    torch.save(checkpoint_state(r, ropt, 2), path)
    del r, ropt
    fresh, fopt = build(cfg, seed=99)  # different init: the restore must overwrite everything
    step = restore_checkpoint(fresh, fopt, torch.load(path, weights_only=True))
    assert step == 2
    for mbs in data[2:]:
        train_step(fresh, fopt, mbs)
    for (n, p), q in zip(m.named_parameters(), fresh.parameters(), strict=True):
        assert torch.equal(p, q), n
    sa, sb = opt.state_dict(), fopt.state_dict()
    assert sa["param_groups"] == sb["param_groups"]
    for i in sa["state"]:
        for key in sa["state"][i]:
            assert torch.equal(sa["state"][i][key], sb["state"][i][key]), (i, key)


def test_cross_backend_resume_and_architecture_guard(tmp_path):
    cfg = FoundationConfig(**SMALL)
    m, opt = build(cfg, seed=5)
    train_step(m, opt, split(batch(), 2))
    state = checkpoint_state(m, opt, 1)
    g_cfg = dataclasses.replace(cfg, **BACKENDS["grouped_v2"])
    g, gopt = build(g_cfg, seed=7)
    assert restore_checkpoint(g, gopt, state) == 1  # execution fields may change at resume
    for p, q in zip(m.parameters(), g.parameters(), strict=True):
        assert torch.equal(p, q)
    out_a = train_step(m, opt, split(batch(seed=3), 2))
    out_b = train_step(g, gopt, split(batch(seed=3), 2))
    close(out_b["loss"], out_a["loss"])
    bad, bopt = build(dataclasses.replace(cfg, rank=2), seed=1)
    with pytest.raises(ValueError, match="rank"):
        restore_checkpoint(bad, bopt, state)


def test_optimizer_state_memory_is_two_moments_per_parameter():
    m, opt = build(FoundationConfig(**SMALL), seed=0)
    train_step(m, opt, [batch()])
    param_bytes = sum(p.numel() * p.element_size() for p in m.parameters() if p in opt.state)
    moments = sum(s["exp_avg"].numel() * 4 + s["exp_avg_sq"].numel() * 4 for s in opt.state.values())
    assert moments == 2 * param_bytes
    assert optimizer_state_bytes(opt) >= moments


def test_step_rejects_empty_microbatches():
    m, opt = build(FoundationConfig(**SMALL))
    with pytest.raises(ValueError):
        train_step(m, opt, [])
