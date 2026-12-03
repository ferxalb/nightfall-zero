"""OPT-05 dispatch refinements vs the oracle and vs the A100-validated OPT-02 grouped path.

Tolerances are inherited (FP64 1e-12 as test_optimized; FP32 2e-4). Where the claim is bit-identity (index vs
one-hot weight selection; repeated-index backward run twice), the test uses torch.equal.
"""

import pytest

from tests.torchgate import require_torch

torch = require_torch()
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from rina.architecture.dispatch import (  # noqa: E402
    _SelectRows,
    _slots_v2,
    block_bound,
    block_size,
    grouped_expert_update,
    loop_expert_update,
    loop_fused_expert_update,
    route_onehot,
    stacked_expert_weights,
)
from rina.architecture.foundation import FoundationConfig, RinaExpert  # noqa: E402

SMALL = {"vocab": 32, "width": 16, "heads": 2, "experts": 4, "hidden": 24, "rank": 4, "chunk_size": 4}
VARIANTS = {
    "grouped_index_v1": {"select": "index", "layout": "v1"},
    "grouped_onehot_v2": {"select": "onehot", "layout": "v2"},
    "grouped_index_v2": {"select": "index", "layout": "v2"},
    "loop_fused": None,
}
ROUTINGS = {
    "random": lambda n, e, g: torch.randint(0, e, (n,), generator=g),
    "collapsed": lambda n, e, g: torch.zeros(n, dtype=torch.int64),
    "empty-experts": lambda n, e, g: torch.randint(0, 2, (n,), generator=g) * 2 + 1,
    "last-only": lambda n, e, g: torch.full((n,), e - 1, dtype=torch.int64),
}


def experts_(cfg, dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    ex = torch.nn.ModuleList(RinaExpert(cfg) for _ in range(cfg.experts)).to(dtype)
    with torch.no_grad():
        for e in ex:
            e.plastic_b.weight.normal_(0, 0.3)
    return ex


def _update(name, z, idx, w, valid, ex, cfg, block=None):
    if name == "loop":
        return loop_expert_update(z, idx, w, valid, ex)
    if name == "loop_fused":
        return loop_fused_expert_update(z, idx, w, valid, ex, cfg.hidden)
    if name == "grouped_v1":
        return grouped_expert_update(z, idx, w, valid, *stacked_expert_weights(ex), cfg.hidden, block)
    return grouped_expert_update(z, idx, w, valid, *stacked_expert_weights(ex), cfg.hidden, block, **VARIANTS[name])


def _run(name, z0, w0, idx, valid, cot, ex, cfg, block=None):
    ex.zero_grad(set_to_none=True)
    z, w = z0.clone().requires_grad_(), w0.clone().requires_grad_()
    y = _update(name, z, idx, w, valid, ex, cfg, block)
    (y * cot).sum().backward()
    grads = {k: p.grad for k, p in ex.named_parameters()}
    return y.detach(), z.grad, w.grad, grads


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("routing", list(ROUTINGS))
@pytest.mark.parametrize("n,block", [(1, 16), (37, 4), (64, 16), (100, 7), (5, None), (33, 1)])
@pytest.mark.parametrize("padded", [False, True])
def test_opt05_dispatch_matches_loop_fp64(variant, routing, n, block, padded):
    cfg = FoundationConfig(**SMALL)
    ex = experts_(cfg)
    g = torch.Generator().manual_seed(n)
    z0 = torch.randn(n, cfg.width, generator=g, dtype=torch.float64)
    w0 = torch.rand(n, generator=g, dtype=torch.float64)
    idx = ROUTINGS[routing](n, cfg.experts, g)
    valid = torch.rand(n, generator=g) > 0.3 if padded else torch.ones(n, dtype=torch.bool)
    valid[0] = True
    cot = torch.randn(n, cfg.width, generator=g, dtype=torch.float64)
    ya, za, wa, ga = _run("loop", z0, w0, idx, valid, cot, ex, cfg)
    yb, zb, wb, gb = _run(variant, z0, w0, idx, valid, cot, ex, cfg, block)
    for a, b in ((ya, yb), (za, zb), (wa, wb)):
        torch.testing.assert_close(b, a, atol=1e-12, rtol=1e-12)
    for k in ga:
        if variant == "loop_fused":  # graph-native oracle semantics: unrouted experts get no gradient at all
            assert (ga[k] is None) == (gb[k] is None), k
        if ga[k] is None:
            assert gb[k] is None or torch.equal(gb[k], torch.zeros_like(gb[k])), k  # grouped: exact zeros
        else:
            torch.testing.assert_close(gb[k], ga[k], atol=1e-12, rtol=1e-12)
    assert (yb[~valid] == 0).all() and (zb[~valid] == 0).all() and (wb[~valid] == 0).all()


@pytest.mark.parametrize("layout", ["v1", "v2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_index_selection_is_bit_identical_to_onehot_selection(layout, dtype):
    """Same values and same gradients BIT FOR BIT: the copy equals 1*w + 0*others, the backward is the same GEMM."""
    cfg = FoundationConfig(**SMALL)
    ex = experts_(cfg, dtype)
    g = torch.Generator().manual_seed(5)
    n = 301
    z0, w0 = torch.randn(n, cfg.width, generator=g, dtype=dtype), torch.rand(n, generator=g, dtype=dtype)
    idx, valid = torch.randint(0, cfg.experts, (n,), generator=g), torch.rand(n, generator=g) > 0.1
    cot = torch.randn(n, cfg.width, generator=g, dtype=dtype)
    outs = {}
    for select in ("onehot", "index"):
        ex.zero_grad(set_to_none=True)
        z, w = z0.clone().requires_grad_(), w0.clone().requires_grad_()
        y = grouped_expert_update(
            z, idx, w, valid, *stacked_expert_weights(ex), cfg.hidden, 16, select=select, layout=layout
        )
        (y * cot).sum().backward()
        outs[select] = [y.detach(), z.grad, w.grad] + [p.grad for p in ex.parameters()]
    for a, b in zip(outs["onehot"], outs["index"], strict=True):
        assert torch.equal(a, b)


def test_select_rows_repeated_index_backward_is_the_exact_sum_and_deterministic():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(4, 3, 5, generator=g, dtype=torch.float64).requires_grad_()
    idx = torch.tensor([0, 0, 0, 2, 2, 3, 3, 3, 3, 3])  # repeated, expert 1 absent (as for an empty expert)
    grad = torch.randn(len(idx), 3, 5, generator=g, dtype=torch.float64)
    out = _SelectRows.apply(w, idx)
    assert torch.equal(out, w.detach()[idx])
    (gw,) = torch.autograd.grad(out, w, grad)
    expect = torch.stack([grad[idx == e].sum(0) for e in range(4)])
    torch.testing.assert_close(gw, expect, atol=1e-12, rtol=1e-12)
    assert torch.equal(gw[1], torch.zeros_like(gw[1]))
    (gw2,) = torch.autograd.grad(_SelectRows.apply(w, idx), w, grad)
    assert torch.equal(gw, gw2)
    assert torch.autograd.gradcheck(lambda t: _SelectRows.apply(t, idx), (w,))


def _slots_v1(index, e_count, m):
    onehot = route_onehot(index, e_count, torch.int64)
    counts = onehot.sum(0)
    rank = (onehot.cumsum(0) * onehot).sum(1) - 1
    padded = (counts + m - 1) // m * m
    start = torch.cumsum(padded, 0) - padded
    return start[index] + rank, padded


@pytest.mark.parametrize("routing", list(ROUTINGS))
@pytest.mark.parametrize("n,m", [(1, 16), (37, 4), (257, 16), (1000, 64), (64, 1)])
def test_v2_slots_equal_v1_slots_are_unique_and_fit_the_tight_bound(routing, n, m):
    e = 4
    idx = ROUTINGS[routing](n, e, torch.Generator().manual_seed(n))
    s1, p1 = _slots_v1(idx, e, m)
    s2, p2 = _slots_v2(idx, e, m)
    assert torch.equal(s1, s2) and torch.equal(p1, p2)
    assert len(torch.unique(s2)) == n
    assert int(s2.max()) < block_bound(n, e, m, "v2") * m <= block_bound(n, e, m, "v1") * m


def test_tight_block_bound_is_attained_and_never_exceeded():
    """Exhaustive over all count vectors of 3 experts for N <= 12 and M in 1..5: used blocks <= bound, and the
    bound is attained by some routing (it cannot be tightened further without knowing the routing)."""
    e = 3
    for m in range(1, 6):
        for n in range(1, 13):
            used_max = 0
            for c0 in range(n + 1):
                for c1 in range(n + 1 - c0):
                    c2 = n - c0 - c1
                    used = sum(-(-c // m) for c in (c0, c1, c2))
                    used_max = max(used_max, used)
            assert used_max == block_bound(n, e, m, "v2"), (n, m)
            assert block_bound(n, e, m, "v2") <= block_bound(n, e, m, "v1")


def test_block_size_rule_parameter():
    assert block_size(131072, 8) == 2048 and block_size(131072, 8, 16) == 1024 and block_size(8192, 8) == 128
    with pytest.raises(ValueError):
        grouped_expert_update(
            torch.zeros(2, 4),
            torch.zeros(2, dtype=torch.int64),
            torch.ones(2),
            None,
            torch.zeros(2, 5, 4),
            torch.zeros(2, 4, 3),
            2,
            select="sorted",
        )


class _OpLog(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []
        self.index_add_indices = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func.overloadpacket)
        self.ops.append(name)
        if name in ("aten.index_add", "aten.index_add_"):
            self.index_add_indices.append(args[2].clone())
        return func(*args, **(kwargs or {}))


HOST_SYNC_OPS = {
    "aten.nonzero",
    "aten._local_scalar_dense",
    "aten.item",
    "aten.bincount",
    "aten.unique",
    "aten._unique2",
    "aten.masked_select",
    "aten.one_hot",
    "aten.repeat_interleave",
    "aten.is_nonzero",
}


@pytest.mark.parametrize("variant", ["grouped_index_v1", "grouped_onehot_v2", "grouped_index_v2"])
def test_opt05_grouped_has_no_host_sync_and_no_repeated_index_accumulation(variant):
    cfg = FoundationConfig(**SMALL)
    ex = experts_(cfg, torch.float32)
    z = torch.randn(50, cfg.width, requires_grad=True)
    w = torch.rand(50, requires_grad=True)
    idx, valid = torch.randint(0, cfg.experts, (50,)), torch.rand(50) > 0.2
    with _OpLog() as log:
        _update(variant, z, idx, w, valid, ex, cfg).sum().backward()
    assert not HOST_SYNC_OPS & set(log.ops), HOST_SYNC_OPS & set(log.ops)
    if VARIANTS[variant]["layout"] == "v2":
        # no gather through repeated indices => no accumulating index_put in the backward
        assert "aten.index_put" not in log.ops and "aten.index_put_" not in log.ops, sorted(set(log.ops))
    # any index_add in the backward (index_select's native backward) must scatter to UNIQUE rows: no colliding float
    # atomics, so the result does not depend on execution order. Weight selection never uses it (_SelectRows).
    for ix in log.index_add_indices:
        assert len(torch.unique(ix)) == len(ix)
    if VARIANTS[variant]["layout"] == "v1":
        assert not log.index_add_indices


def test_loop_fused_keeps_unrouted_experts_out_of_the_graph_and_shares_weights_across_loops():
    cfg = FoundationConfig(**SMALL)
    ex = experts_(cfg, torch.float32)
    z = torch.randn(12, cfg.width)
    w = torch.rand(12)
    valid = torch.ones(12, dtype=torch.bool)
    cache: dict = {}
    y1 = loop_fused_expert_update(z, torch.full((12,), 1), w, valid, ex, cfg.hidden, cache)
    y2 = loop_fused_expert_update(z, torch.full((12,), 1), w, valid, ex, cfg.hidden, cache)
    assert set(cache) == {1}
    (y1 + y2).sum().backward()
    assert all(p.grad is None for i, e in enumerate(ex) if i != 1 for p in e.parameters())
    assert all(p.grad is not None for p in ex[1].parameters())
