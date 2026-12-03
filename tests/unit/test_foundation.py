"""Foundation integration tests: causality, isolation, reset, streaming, padding, routing, init, parity."""

import importlib.util
import math
from pathlib import Path

import pytest

from tests.torchgate import require_torch

torch = require_torch()
from torch.nn import functional as F  # noqa: E402

from rina.architecture.foundation import (  # noqa: E402
    Foundation,
    FoundationConfig,
    foundation_loss,
    multiscale_half_lives,
    target_mask,
)

V = 32
VARIANTS = {
    "canonical-chunk": {},
    "canonical-reference": {"temporal_backend": "reference"},
    "f0-control": "f0",
    # optimized backends (OPT-02/03/04): every invariant below must hold for them too
    "grouped-chunk": {"expert_backend": "grouped"},
    "grouped-chunk_wy": {"expert_backend": "grouped", "temporal_backend": "chunk_wy"},
    # OPT-05 candidates
    "grouped_v2-chunk_wy": {
        "expert_backend": "grouped",
        "grouped_select": "index",
        "grouped_layout": "v2",
        "temporal_backend": "chunk_wy",
    },
    "loop_fused-chunk_wy": {"expert_backend": "loop_fused", "temporal_backend": "chunk_wy"},
}


def cfg_for(variant, **kw):
    base = {"vocab": V, "width": 16, "heads": 2, "experts": 3, "hidden": 32, "rank": 4, "chunk_size": 4}
    v = VARIANTS[variant]
    return FoundationConfig.f0(**base, **kw) if v == "f0" else FoundationConfig(**base, **v, **kw)


def tiny(variant="canonical-chunk", seed=42, **kw):
    torch.manual_seed(seed)
    m = Foundation(cfg_for(variant, **kw)).eval()
    with torch.no_grad():  # plastic_b is zero-initialised; randomise so the plastic path is exercised
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.2)
        m.depth.normal_(0, 0.3)
        m.temporal.gates.weight.normal_(0, 0.5)
    return m


def ids_(b=2, t=13, seed=0):
    return torch.randint(0, V, (b, t), generator=torch.Generator().manual_seed(seed))


@pytest.fixture(params=list(VARIANTS))
def variant(request):
    return request.param


def close(a, b, tol=2e-4):
    torch.testing.assert_close(a, b, atol=tol, rtol=tol)


def test_causal_prefix(variant):
    m, x = tiny(variant), ids_()
    y = m(x)[0]
    alt = x.clone()
    alt[:, 7:] = (alt[:, 7:] + 5) % V
    close(y[:, :7], m(alt)[0][:, :7], 1e-5)
    assert (y[:, 7:] - m(alt)[0][:, 7:]).abs().max() > 1e-3  # the perturbation is visible later


def test_streaming_parity_irregular_splits_with_reset(variant):
    m, x = tiny(variant), ids_(t=21)
    reset = torch.zeros_like(x, dtype=torch.bool)
    reset[0, 9] = reset[1, 4] = True
    y, state, bal, load = m(x, reset=reset)
    st, ys = None, []
    for lo, hi in [(0, 1), (1, 5), (5, 6), (6, 14), (14, 21)]:
        yy, st, _, _ = m(x[:, lo:hi], st, reset[:, lo:hi])
        ys.append(yy)
    close(torch.cat(ys, 1), y)
    close(st, state)


def test_batch_isolation(variant):
    m, x = tiny(variant), ids_(b=3)
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[2, 8:] = False
    y = m(x, valid=valid)[0]
    other = x.clone()
    other[1:] = ids_(b=2, seed=9)  # change the other sequences entirely
    other_valid = valid.clone()
    other_valid[1, 3:] = False
    close(m(other, valid=other_valid)[0][0], y[0], 1e-5)
    close(m(x[:1])[0][0], y[0], 1e-5)


def test_document_reset_equals_fresh(variant):
    m, x = tiny(variant), ids_(t=12)
    reset = torch.zeros_like(x, dtype=torch.bool)
    reset[:, 5] = True
    y, state = m(x, reset=reset)[:2]
    y2, state2 = m(x[:, 5:])[:2]
    close(y[:, 5:], y2)
    close(state, state2)


def test_padding_invariance(variant):
    """Right and interior padding: valid-position logits, returned state, loss, load and balance are unchanged."""
    m = tiny(variant)
    clean = ids_(b=1, t=11, seed=1)
    reset = torch.zeros_like(clean, dtype=torch.bool)
    reset[0, 6] = True
    padded = torch.randint(0, V, (1, 17), generator=torch.Generator().manual_seed(2))
    valid = torch.zeros(1, 17, dtype=torch.bool)
    keep = torch.tensor([0, 1, 2, 4, 5, 6, 7, 10, 11, 12, 13])
    valid[0, keep] = True
    padded[0, keep] = clean[0]
    preset = torch.zeros_like(valid)
    preset[0, keep[6]] = True
    ya, sa, ba, la = m(clean, reset=reset)
    yb, sb, bb, lb = m(padded, reset=preset, valid=valid)
    close(yb[0, keep], ya[0], 1e-5)
    close(sb, sa, 1e-5)
    close(bb, ba, 1e-5)
    close(lb, la, 1e-6)
    # loss over the packed positions equals the loss of the clean run
    (_, ce_a), (_, ce_b) = foundation_loss(ya, ba, clean, None, reset), foundation_loss(yb, bb, padded, valid, preset)
    # padded targets that straddle a gap are masked, so compare only on adjacent valid pairs
    pair = valid[0, :-1] & valid[0, 1:] & ~preset[0, 1:]
    manual = F.cross_entropy(yb[0, :-1][pair], padded[0, 1:][pair])
    assert math.isclose(float(ce_b), float(manual), rel_tol=1e-5)
    assert torch.isfinite(ce_a)


def test_target_mask_rules():
    ids = torch.arange(6)[None]
    valid = torch.tensor([[1, 1, 1, 0, 1, 1]], dtype=torch.bool)
    reset = torch.tensor([[1, 0, 0, 0, 1, 0]], dtype=torch.bool)
    # 0->1 ok, 1->2 ok, 2->3 invalid next, 3->4 invalid current, 4->5 ok (a reset on the *current* token is irrelevant)
    assert target_mask(ids, valid, reset).tolist() == [[True, True, False, False, True]]
    assert target_mask(ids, None, torch.tensor([[0, 0, 1, 0, 0, 0]], dtype=torch.bool)).tolist() == [
        [True, False, True, True, True]
    ]


def test_loss_matches_manual_cross_entropy():
    m, x = tiny(), ids_(t=9)
    reset = torch.zeros_like(x, dtype=torch.bool)
    reset[0, 4] = True
    logits, _, bal, _ = m(x, reset=reset)
    total, ce = foundation_loss(logits, bal, x, None, reset, balance_coef=0.25)
    mask = target_mask(x, None, reset)
    manual = F.cross_entropy(logits[:, :-1][mask], x[:, 1:][mask])
    close(ce, manual, 1e-6)
    close(total, ce + 0.25 * bal, 1e-6)
    assert not mask[0, 3] and mask.sum() == 2 * 8 - 1


def test_interleaved_reaches_earlier_positions_single_does_not():
    for variant, expect_positive in [("canonical-reference", True), ("f0-control", False)]:
        m = tiny(variant).train()
        store = []
        m.loop_norm.register_forward_hook(lambda mod, i, o, s=store: s.append(o))
        logits = m(ids_(b=1, t=10))[0]
        store[0].retain_grad()
        logits[:, -1].square().mean().backward()
        earlier = store[0].grad.reshape(1, 10, -1)[:, :-1].norm()
        assert (earlier > 0) == expect_positive, (variant, float(earlier))


def test_backend_parity_forward_and_gradients():
    ref, chk = tiny("canonical-reference"), tiny("canonical-chunk")
    chk.load_state_dict(ref.state_dict())
    x = ids_(t=19)
    reset = torch.zeros_like(x, dtype=torch.bool)
    reset[:, 8] = True
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[0, 15:] = False
    outs, grads = [], []
    for m in (ref, chk):
        m.train()
        logits, st, bal, load = m(x, reset=reset, valid=valid)
        total, _ = foundation_loss(logits, bal, x, valid, reset)
        total.backward()
        outs.append((logits[valid], st, bal, load))
        grads.append({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
    for a, b in zip(outs[0], outs[1], strict=True):
        close(a, b)
    assert grads[0].keys() == grads[1].keys()
    for n in grads[0]:
        close(grads[0][n], grads[1][n], 5e-4)


def dense_forward(m, ids, reset=None, valid=None):
    """Independent oracle: every expert runs on every token; routing selects by mask (spec §3)."""
    c = m.cfg
    b, t = ids.shape
    state = m.initial_state(b)
    h, new = m.embedding(ids), []
    for r in range(c.loops):
        if c.temporal_schedule == "interleaved" or r == 0:
            s = r if c.temporal_schedule == "interleaved" else 0
            mem, ns = m.temporal(m.temporal_norm(h), state[:, s], reset, valid)
            h = h + mem
            new.append(ns)
        z = m.loop_norm(h + m.depth[r])
        p = m.router(z).float().softmax(-1)
        w, i = p.max(-1)
        allout = torch.stack([e(z) for e in m.experts], -2)  # [B,T,E,d]
        sel = F.one_hot(i, c.experts).to(z.dtype)
        h = h + (allout * sel[..., None]).sum(-2) * w[..., None] / c.loops
    return F.linear(m.final_norm(h), m.embedding.weight), torch.stack(new, 1)


class FixedRouter(torch.nn.Module):
    def __init__(self, hot, experts):
        super().__init__()
        self.hot, self.experts = hot, experts

    def forward(self, z):
        out = torch.zeros(*z.shape[:-1], self.experts)
        out[..., self.hot] = 4.0
        return out


@pytest.mark.parametrize("hot", [None, 0, 2])  # random router, all-on-one, and experts that stay empty
def test_sparse_routing_equals_dense_oracle(variant, hot):
    m, x = tiny(variant), ids_(t=15)
    if hot is not None:
        m.router = FixedRouter(hot, m.cfg.experts)
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[1, 11:] = False
    y, st, _, load = m(x, valid=valid)
    yd, sd = dense_forward(m, x, valid=valid)
    close(y[valid], yd[valid], 1e-5)
    close(st, sd, 1e-5)
    if hot is not None:
        assert (load[:, hot] == 1).all() and load.sum() == m.cfg.loops


def test_balance_uses_valid_tokens_only():
    m, x = tiny(), ids_(b=1, t=14)
    valid = torch.zeros_like(x, dtype=torch.bool)
    valid[0, :6] = True
    _, _, bal_a, load_a = m(x, valid=valid)
    _, _, bal_b, load_b = m(x[:, :6])
    close(bal_a, bal_b, 1e-6)
    close(load_a, load_b, 1e-6)
    close(load_a.sum(-1), torch.ones(2), 1e-6)


def test_input_validation():
    m, x = tiny(), ids_()
    with pytest.raises(ValueError):
        m(x, reset=torch.zeros(2, 13))
    with pytest.raises(ValueError):
        m(x, valid=torch.ones(2, 12, dtype=torch.bool))
    with pytest.raises(ValueError):
        m(x, state=torch.zeros(2, 1, 2, 8, 8))
    with pytest.raises(ValueError):
        m(x[:, :0])


def test_state_layout_and_fp32():
    for variant, depth in [("canonical-chunk", 2), ("f0-control", 1)]:
        m = tiny(variant)
        st = m(ids_())[1]
        assert st.shape == (2, depth, 2, 8, 8) and st.dtype == torch.float32


# ---- initialisation, validated on the complete default-size model (5.58M parameters) ----------------------------


@pytest.fixture(scope="module")
def full():
    torch.manual_seed(0)
    return Foundation(FoundationConfig())


def test_full_model_parameter_budget(full):
    spec = importlib.util.spec_from_file_location(
        "accounting", Path(__file__).resolve().parents[2] / "research" / "foundation" / "accounting.py"
    )
    acc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acc)
    assert sum(p.numel() for p in full.parameters()) == sum(acc.accounting()[0].values()) == 5_575_944


def test_full_model_gate_initialisation(full):
    g = full.temporal.gates
    assert torch.count_nonzero(g.weight) == 0 and torch.count_nonzero(g.bias[4:]) == 0
    alpha = g.bias[:4].sigmoid()
    half_lives = torch.tensor(multiscale_half_lives(4))
    assert [round(h) for h in half_lives.tolist()] == [8, 32, 128, 512]
    close(alpha**half_lives, torch.full((4,), 0.5), 1e-5)  # retention^half_life = 1/2
    close(g.bias[4:].sigmoid(), torch.full((4,), 0.5), 1e-7)
    x = torch.randn(3, 5, 256)
    gates = g(x).sigmoid()  # input independent at init
    close(gates[0, 0], gates[2, 4], 1e-7)


def test_full_model_embedding_init_and_initial_loss(full):
    assert abs(float(full.embedding.weight.std()) - 0.02) < 1e-3
    x = torch.randint(0, 8192, (2, 128), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        logits, state, bal, load = full(x)
        total, ce = foundation_loss(logits, bal, x)
    assert abs(float(ce) - math.log(8192)) < 0.25, float(ce)
    assert torch.isfinite(state).all() and 1.0 <= float(bal) <= 8.0


def test_f0_default_init_is_far_from_uniform():
    torch.manual_seed(0)
    m = Foundation(FoundationConfig.f0())
    x = torch.randint(0, 8192, (2, 128), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        logits, _, bal, _ = m(x)
        _, ce = foundation_loss(logits, bal, x)
    assert float(ce) > 2 * math.log(8192), float(ce)


def test_full_model_state_stability_and_gradients(full):
    x = torch.randint(0, 8192, (2, 512), generator=torch.Generator().manual_seed(2))
    full.zero_grad()
    logits, state, bal, load = full(x)
    total, ce = foundation_loss(logits, bal, x)
    total.backward()
    assert torch.isfinite(state).all() and torch.isfinite(total)
    bound = float(state.flatten(2).norm(dim=-1).max())
    assert bound < 1e3, bound
    for n, p in full.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
    for e in full.experts:
        assert torch.count_nonzero(e.plastic_a.weight.grad) == 0  # dead until plastic_b moves (LoRA init)
    assert sum(float(e.plastic_b.weight.grad.abs().sum()) for e in full.experts) > 0
    for n in ("router.weight", "temporal.qkv.weight", "temporal.gates.weight", "temporal.gates.bias", "depth"):
        assert float(dict(full.named_parameters())[n].grad.abs().sum()) > 0, n


def test_router_and_gates_are_fp32_under_autocast():
    m, x = tiny(), ids_()
    seen = {}
    for name, mod in (("router", m.router), ("gates", m.temporal.gates)):
        mod.register_forward_hook(lambda _m, _i, o, n=name: seen.__setitem__(n, o.dtype))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits, state, bal, _ = m(x)
    assert seen == {"router": torch.float32, "gates": torch.float32}
    assert state.dtype == torch.float32 and bal.dtype == torch.float32 and torch.isfinite(logits.float()).all()


def test_plastic_a_receives_gradient_once_plastic_b_is_nonzero_isolated_expert():
    """Isolated fixture: one expert, no router/temporal. Zero-init B kills dA exactly; after B moves, dA > 0."""
    from rina.architecture.foundation import RinaExpert

    torch.manual_seed(0)
    e = RinaExpert(FoundationConfig(vocab=8, width=16, heads=2, experts=2, hidden=32, rank=4))
    x = torch.randn(32, 16)
    target = torch.randn(32, 16)
    loss = (e(x) - target).square().mean()
    loss.backward()
    assert torch.count_nonzero(e.plastic_a.weight.grad) == 0  # dL/dA == 0 exactly while B == 0
    assert e.plastic_b.weight.grad.abs().sum() > 0  # B is the only plastic parameter that learns first
    with torch.no_grad():
        e.plastic_b.weight -= 0.1 * e.plastic_b.weight.grad  # one plain SGD step on B alone
    assert e.plastic_b.weight.abs().sum() > 0
    e.zero_grad()
    (e(x) - target).square().mean().backward()
    ga = e.plastic_a.weight.grad
    assert torch.isfinite(ga).all() and ga.abs().sum() > 0 and torch.count_nonzero(ga) == ga.numel()


def test_plastic_a_gradient_in_full_model_after_b_nonzero():
    m = tiny("canonical-chunk").train()  # tiny() randomises plastic_b (nonzero)
    x = ids_(b=3, t=16)
    logits, _, bal, _ = m(x)
    foundation_loss(logits, bal, x)[0].backward()
    routed = [i for i, e in enumerate(m.experts) if e.plastic_a.weight.grad is not None]
    assert routed and all(torch.isfinite(m.experts[i].plastic_a.weight.grad).all() for i in routed)
    assert sum(float(m.experts[i].plastic_a.weight.grad.abs().sum()) for i in routed) > 0
