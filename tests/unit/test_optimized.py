"""Optimized backends (OPT-02/03/04) vs the retained oracles: dispatch, fused projections, WY operator, loss.

Tolerances are inherited, not new: FP64 algebra at 1e-12 (dispatch) / 1e-9 (operator, as test_temporal), FP32 at the
established atol=rtol=2e-4 (CONTRACT §3, test_foundation) and 5e-4 for model parameter gradients (as
test_foundation.test_backend_parity_forward_and_gradients).
"""

import dataclasses

import pytest

from tests.torchgate import require_torch

torch = require_torch()
from torch.nn import functional as F  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from rina.architecture.dispatch import (  # noqa: E402
    block_size,
    grouped_expert_update,
    loop_expert_update,
    stacked_expert_weights,
)
from rina.architecture.foundation import Foundation, FoundationConfig, RinaExpert, foundation_loss  # noqa: E402

V = 32
SMALL = {"vocab": V, "width": 16, "heads": 2, "experts": 4, "hidden": 24, "rank": 4, "chunk_size": 4}
ORACLE = {"expert_backend": "loop", "temporal_backend": "reference"}
OPTIMIZED = {
    "grouped": {"expert_backend": "grouped", "temporal_backend": "reference"},
    "chunk_wy": {"expert_backend": "loop", "temporal_backend": "chunk_wy"},
    "grouped+chunk_wy": {"expert_backend": "grouped", "temporal_backend": "chunk_wy"},
    # OPT-05 candidates
    "grouped_v2+chunk_wy": {
        "expert_backend": "grouped",
        "grouped_select": "index",
        "grouped_layout": "v2",
        "temporal_backend": "chunk_wy",
    },
    "grouped_index_v1": {"expert_backend": "grouped", "grouped_select": "index", "temporal_backend": "reference"},
    "grouped_v2_onehot": {"expert_backend": "grouped", "grouped_layout": "v2", "temporal_backend": "reference"},
    "loop_fused+chunk_wy": {"expert_backend": "loop_fused", "temporal_backend": "chunk_wy"},
}


def close(a, b, tol=2e-4):
    torch.testing.assert_close(a, b, atol=tol, rtol=tol)


def experts_(cfg, dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    ex = torch.nn.ModuleList(RinaExpert(cfg) for _ in range(cfg.experts)).to(dtype)
    with torch.no_grad():
        for e in ex:
            e.plastic_b.weight.normal_(0, 0.3)  # exercise the plastic path (zero-init otherwise)
    return ex


ROUTINGS = {
    "random": lambda n, e, g: torch.randint(0, e, (n,), generator=g),
    "collapsed": lambda n, e, g: torch.zeros(n, dtype=torch.int64),
    "empty-experts": lambda n, e, g: torch.randint(0, 2, (n,), generator=g) * 2 + 1,  # only experts 1 and 3
    "last-only": lambda n, e, g: torch.full((n,), e - 1, dtype=torch.int64),
}


@pytest.mark.parametrize("routing", list(ROUTINGS))
@pytest.mark.parametrize("n,block", [(1, 16), (37, 4), (64, 16), (100, 7), (5, None)])
@pytest.mark.parametrize("padded", [False, True])
def test_grouped_dispatch_matches_loop_fp64_values_and_gradients(routing, n, block, padded):
    cfg = FoundationConfig(**SMALL)
    ex = experts_(cfg)
    g = torch.Generator().manual_seed(n)
    z0 = torch.randn(n, cfg.width, generator=g, dtype=torch.float64)
    w0 = torch.rand(n, generator=g, dtype=torch.float64)
    index = ROUTINGS[routing](n, cfg.experts, g)
    valid = torch.rand(n, generator=g) > 0.3 if padded else torch.ones(n, dtype=torch.bool)
    valid[0] = True  # at least one routed token, so the oracle builds a graph
    cot = torch.randn(n, cfg.width, generator=g, dtype=torch.float64)
    outs = {}
    for name in ("loop", "grouped"):
        ex.zero_grad(set_to_none=True)
        z, w = z0.clone().requires_grad_(), w0.clone().requires_grad_()
        if name == "loop":
            y = loop_expert_update(z, index, w, valid, ex)
        else:
            y = grouped_expert_update(z, index, w, valid, *stacked_expert_weights(ex), cfg.hidden, block)
        (y * cot).sum().backward()
        grads = {k: (p.grad if p.grad is not None else torch.zeros_like(p)) for k, p in ex.named_parameters()}
        outs[name] = (y.detach(), z.grad, w.grad, grads)
    (ya, za, wa, ga), (yb, zb, wb, gb) = outs["loop"], outs["grouped"]
    tol = 1e-12
    close(yb, ya, tol)
    close(zb, za, tol)
    close(wb, wa, tol)  # router-probability gradient path
    for k in ga:
        close(gb[k], ga[k], tol)
    assert (yb[~valid] == 0).all() and (zb[~valid] == 0).all() and (wb[~valid] == 0).all()


def test_grouped_dispatch_fp32_and_block_bound():
    cfg = FoundationConfig(**SMALL)
    ex = experts_(cfg, torch.float32)
    g = torch.Generator().manual_seed(1)
    n = 513
    z, w = torch.randn(n, cfg.width, generator=g), torch.rand(n, generator=g)
    idx, valid = torch.randint(0, cfg.experts, (n,), generator=g), torch.ones(n, dtype=torch.bool)
    for block in (None, 1, 16, 1024):
        close(
            grouped_expert_update(z, idx, w, valid, *stacked_expert_weights(ex), cfg.hidden, block),
            loop_expert_update(z, idx, w, valid, ex),
        )
    for n_tok in (1, 4096, 8192, 131072):
        m = block_size(n_tok, 8)
        assert 16 <= m <= 4096 and m & (m - 1) == 0
        assert 8 * (m - 1) <= max(n_tok // 4, 8 * 15)  # padding waste bounded (~N/8 at this target)


class _OpLog(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func.overloadpacket))
        return func(*args, **(kwargs or {}))


# aten ops that copy a device value to the host (or need its value to size an output): CUDA synchronisation points.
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


def test_grouped_dispatch_issues_no_host_synchronising_op_forward_or_backward():
    cfg = FoundationConfig(**SMALL)
    ex = experts_(cfg, torch.float32)
    z = torch.randn(50, cfg.width, requires_grad=True)
    w = torch.rand(50, requires_grad=True)
    idx, valid = torch.randint(0, cfg.experts, (50,)), torch.rand(50) > 0.2
    with _OpLog() as log:
        grouped_expert_update(z, idx, w, valid, *stacked_expert_weights(ex), cfg.hidden).sum().backward()
    assert not HOST_SYNC_OPS & set(log.ops), HOST_SYNC_OPS & set(log.ops)
    with _OpLog() as oracle_log:  # the detector is live: the oracle loop does synchronise
        loop_expert_update(z, idx, w, valid, ex).sum().backward()
    assert "aten.nonzero" in oracle_log.ops


def test_full_model_grouped_forward_has_no_host_sync_in_routing():
    m = Foundation(FoundationConfig(**SMALL, expert_backend="grouped", temporal_backend="chunk_wy"))
    x = torch.randint(0, V, (2, 11))
    with _OpLog() as log:
        logits, _, bal, _ = m(x)
        foundation_loss(logits, bal, x, impl="ignore_index")[0].backward()
    assert not HOST_SYNC_OPS & set(log.ops), HOST_SYNC_OPS & set(log.ops)


def pair(variant, seed=3, **kw):
    torch.manual_seed(seed)
    ref = Foundation(FoundationConfig(**SMALL, **ORACLE, **kw)).train()
    with torch.no_grad():
        for e in ref.experts:
            e.plastic_b.weight.normal_(0, 0.2)
        ref.depth.normal_(0, 0.3)
        ref.temporal.gates.weight.normal_(0, 0.5)
    opt = Foundation(FoundationConfig(**SMALL, **OPTIMIZED[variant], **kw)).train()
    opt.load_state_dict(ref.state_dict())  # checkpoint compatibility: identical keys and shapes
    return ref, opt


def run(m, x, reset=None, valid=None, state=None, impl="reference"):
    m.zero_grad(set_to_none=True)
    logits, st, bal, load = m(x, state, reset, valid)
    total, ce = foundation_loss(logits, bal, x, valid, reset, impl=impl)
    total.backward()
    m.release_unrouted_expert_grads(load)
    grads = {n: (None if p.grad is None else p.grad.clone()) for n, p in m.named_parameters()}
    return logits.detach(), st.detach(), bal.detach(), load, ce.detach(), grads


def fixture(b=3, t=23, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, V, (b, t), generator=g)
    reset = torch.zeros(b, t, dtype=torch.bool)
    reset[0, 9] = reset[1, 4] = reset[1, 8] = reset[2, 0] = True  # 4 and 8 sit on chunk boundaries (chunk=4)
    valid = torch.ones(b, t, dtype=torch.bool)
    valid[0, 18:] = False  # right padding
    valid[1, 6] = valid[2, 12] = False  # interior padding
    valid[2, 16] = False
    reset[2, 16] = True  # reset on a padded token is ignored
    return x, reset, valid


@pytest.mark.parametrize("variant", list(OPTIMIZED))
@pytest.mark.parametrize("loss_impl", ["reference", "ignore_index"])
@pytest.mark.parametrize("schedule", ["interleaved", "single"])
def test_model_parity_outputs_states_routing_losses_gradients(variant, loss_impl, schedule):
    ref, opt = pair(variant, temporal_schedule=schedule)
    x, reset, valid = fixture()
    a = run(ref, x, reset, valid)
    b = run(opt, x, reset, valid, impl=loss_impl)
    close(b[0][valid], a[0][valid])  # logits at valid positions
    close(b[1], a[1])  # every loop's recurrent state
    close(b[2], a[2])  # balance
    assert torch.equal(b[3], a[3])  # load: identical routing decisions
    close(b[4], a[4])  # cross-entropy
    for n in a[5]:
        assert (a[5][n] is None) == (b[5][n] is None), n  # same set of parameters receive gradients
        if a[5][n] is not None:
            close(b[5][n], a[5][n], 5e-4)


@pytest.mark.parametrize("variant", list(OPTIMIZED))
def test_streaming_irregular_chunks_equal_single_call(variant):
    _, opt = pair(variant)
    x, reset, _ = fixture(t=29)
    full = opt(x, reset=reset)
    st, ys = None, []
    for lo, hi in [(0, 1), (1, 4), (4, 5), (5, 13), (13, 22), (22, 29)]:
        y, st, _, _ = opt(x[:, lo:hi], st, reset[:, lo:hi])
        ys.append(y)
    close(torch.cat(ys, 1), full[0])
    close(st, full[1])


@pytest.mark.parametrize("variant", list(OPTIMIZED))
def test_collapsed_and_empty_routing_in_full_model(variant):
    """Router weights zero: all probabilities tie, argmax picks expert 0 for every token; others stay empty."""
    ref, opt = pair(variant)
    with torch.no_grad():
        ref.router.weight.zero_()
        opt.router.weight.zero_()
    x, reset, valid = fixture()
    a, b = run(ref, x, reset, valid), run(opt, x, reset, valid)
    assert (b[3][:, 0] == 1).all() and torch.equal(b[3], a[3])
    close(b[0][valid], a[0][valid])
    for i in range(1, ref.cfg.experts):  # empty experts: no gradient at all, as in the oracle
        assert all(b[5][f"experts.{i}.{p}"] is None for p in ("gate.weight", "up.weight", "plastic_a.weight"))
    for n in a[5]:
        if a[5][n] is not None:
            close(b[5][n], a[5][n], 5e-4)


def test_plastic_ownership_zero_init_b_gives_exactly_zero_a_gradient():
    torch.manual_seed(0)
    m = Foundation(FoundationConfig(**SMALL, expert_backend="grouped", temporal_backend="chunk_wy"))
    x = torch.randint(0, V, (2, 17))
    logits, _, bal, load = m(x)
    foundation_loss(logits, bal, x)[0].backward()
    m.release_unrouted_expert_grads(load)
    routed = load.sum(0) > 0
    for i, e in enumerate(m.experts):
        if routed[i]:
            assert torch.equal(e.plastic_a.weight.grad, torch.zeros_like(e.plastic_a.weight))  # B=0 => dL/dA=0
            assert e.plastic_b.weight.grad.abs().sum() > 0 and e.gate.weight.grad.abs().sum() > 0


def test_checkpoint_keys_and_parameter_count_identical_across_backends():
    names = None
    for eb in ("loop", "loop_fused", "grouped"):
        for tb in ("chunk", "chunk_wy", "reference"):
            m = Foundation(FoundationConfig(expert_backend=eb, temporal_backend=tb))
            assert sum(p.numel() for p in m.parameters()) == 5_575_944
            sd = {k: tuple(v.shape) for k, v in m.state_dict().items()}
            names = names or sd
            assert sd == names
    assert "experts.7.plastic_a.weight" in names and "experts.7.plastic_b.weight" in names


def test_release_unrouted_grads_is_noop_for_loop_oracle():
    ref, _ = pair("grouped")
    x, reset, valid = fixture()
    logits, _, bal, load = ref(x, reset=reset, valid=valid)
    foundation_loss(logits, bal, x, valid, reset)[0].backward()
    before = {n: p.grad for n, p in ref.named_parameters()}
    ref.release_unrouted_expert_grads(load)
    assert all((before[n] is None) == (p.grad is None) for n, p in ref.named_parameters())


def test_ignore_index_loss_equals_reference_including_all_masked():
    g = torch.Generator().manual_seed(0)
    logits0 = torch.randn(2, 7, V, generator=g, dtype=torch.float64)
    x = torch.randint(0, V, (2, 7), generator=g)
    reset = torch.zeros(2, 7, dtype=torch.bool)
    reset[0, 3] = True
    valid = torch.ones(2, 7, dtype=torch.bool)
    valid[1, 5:] = False
    bal = torch.tensor(1.3, dtype=torch.float64)
    for v in (valid, torch.zeros_like(valid)):  # the second case supervises nothing: ce must be exactly 0
        outs = []
        for impl in ("reference", "ignore_index"):
            lg = logits0.clone().requires_grad_()
            total, ce = foundation_loss(lg, bal, x, v, reset, impl=impl)
            total.backward()
            outs.append((total.detach(), ce.detach(), lg.grad))
        for p, q in zip(*outs, strict=True):
            close(q, p, 1e-12)
    with pytest.raises(ValueError):
        foundation_loss(logits0, bal, x, impl="sampled")


def test_invalid_expert_backend_rejected():
    with pytest.raises(ValueError):
        FoundationConfig(expert_backend="fused")


def test_grouped_under_autocast_matches_loop_routing():
    """Precision is FP32, but the backends must not diverge in which experts run under autocast either."""
    ref, opt = pair("grouped")
    x, reset, valid = fixture()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        la = ref(x, reset=reset, valid=valid)[3]
        lb = opt(x, reset=reset, valid=valid)[3]
    assert torch.equal(la, lb)


def test_dense_algebra_of_fused_projection():
    """[W_down|B] [SiLU(W_gate z)*W_up z ; A z] == W_down(SiLU(W_gate z)*W_up z) + B A z (the expert's own forward)."""
    cfg = FoundationConfig(**SMALL)
    ex = experts_(cfg)
    w1, w2 = stacked_expert_weights(ex)
    z = torch.randn(9, cfg.width, dtype=torch.float64)
    for i, e in enumerate(ex):
        g, u, a = (z @ w1[i].T).split((cfg.hidden, cfg.hidden, cfg.rank), -1)
        close(torch.cat((F.silu(g) * u, a), -1) @ w2[i].T, e(z), 1e-12)
    assert w1.shape == (cfg.experts, 2 * cfg.hidden + cfg.rank, cfg.width)
    assert w2.shape == (cfg.experts, cfg.width, cfg.hidden + cfg.rank)


def test_optimized_config_round_trip():
    c = FoundationConfig(expert_backend="grouped", temporal_backend="chunk_wy")
    assert dataclasses.replace(c, expert_backend="loop").expert_backend == "loop"
    assert FoundationConfig().expert_backend == "loop"  # the oracle stays the default until A100 parity passes


# ---- Preflight 2026-12-02: gradient accumulation + AdamW equivalence of the unrouted-expert release ----------------
from rina.architecture.dispatch import loop_fused_expert_update, route_onehot  # noqa: E402
from rina.architecture.foundation import ExpertActivity, release_unrouted_expert_grads  # noqa: E402

N_TOK = 29
# step -> microbatches -> per-loop expert sets (tokens are routed uniformly within each set). E = 4.
ACCUM_SCHEDULE = (
    (({0, 1, 2, 3}, {0, 1, 2, 3}),),  # step 1: every expert active -> AdamW moments exist for all
    (({0}, {1}), ({2}, {2})),  # step 2: 0,1 only in microbatch 1, 2 only in the LAST one, 3 never (has moments)
    (({3}, {3}), ({0}, {0})),  # step 3: 1 and 2 inactive with existing moments, 3 only in the first microbatch
)


def _accum_data(seed=11):
    g = torch.Generator().manual_seed(seed)
    out = []
    for step in ACCUM_SCHEDULE:
        mbs = []
        for loops in step:
            z = torch.randn(N_TOK, SMALL["width"], generator=g, dtype=torch.float64)
            w = torch.rand(N_TOK, generator=g, dtype=torch.float64)
            valid = torch.rand(N_TOK, generator=g) > 0.2
            valid[0] = True
            idx = []
            for allowed in loops:
                a = torch.tensor(sorted(allowed))
                idx.append(a[torch.randint(0, len(a), (N_TOK,), generator=g)])
            cot = torch.randn(N_TOK, SMALL["width"], generator=g, dtype=torch.float64)
            mbs.append((z, w, valid, idx, cot))
        out.append(mbs)
    return out


def _adamw_accumulate(backend, set_to_none=True, release="accumulated"):
    """Several AdamW steps with gradient accumulation over microbatches and two 'loops' per microbatch (FP64)."""
    cfg = FoundationConfig(**SMALL)
    ex = experts_(cfg)
    opt = torch.optim.AdamW(ex.parameters(), lr=1e-2, weight_decay=0.1)
    grads_seen = []
    for step in _accum_data():
        opt.zero_grad(set_to_none=set_to_none)
        act = ExpertActivity(ex)
        last = None
        for z, w, valid, idx, cot in step:
            total, loads = 0, []
            stacked = stacked_expert_weights(ex) if backend.startswith("grouped") else None
            cache: dict = {}
            for index in idx:  # two loops share the expert weights, as in the Foundation
                if backend == "loop":
                    y = loop_expert_update(z, index, w, valid, ex)
                elif backend == "loop_fused":
                    y = loop_fused_expert_update(z, index, w, valid, ex, cfg.hidden, cache)
                elif backend == "grouped_v2":
                    y = grouped_expert_update(z, index, w, valid, *stacked, cfg.hidden, select="index", layout="v2")
                else:
                    y = grouped_expert_update(z, index, w, valid, *stacked, cfg.hidden)
                total = total + (y * cot).sum()
                loads.append((route_onehot(index, cfg.experts, torch.float64) * valid[:, None]).sum(0))
            total.backward()
            last = torch.stack(loads)
            act.add(last)
        if backend.startswith("grouped"):
            release_unrouted_expert_grads(ex, act if release == "accumulated" else last)
        grads_seen.append({n: p.grad is None for n, p in ex.named_parameters()})
        opt.step()
    return ex, opt, grads_seen


def _opt_state(ex, opt):
    return {n: opt.state.get(p, {}) for n, p in ex.named_parameters()}


@pytest.mark.parametrize("backend", ["grouped", "grouped_v2", "loop_fused"])
@pytest.mark.parametrize("set_to_none", [True, False])
def test_adamw_equivalence_with_accumulation_inactive_experts_and_existing_moments(set_to_none, backend):
    ref, ropt, rnone = _adamw_accumulate("loop", set_to_none)
    opt, oopt, onone = _adamw_accumulate(backend, set_to_none)
    assert onone == rnone  # identical grad=None sets before every optimizer step
    if set_to_none:  # the schedule really exercises the skip path: expert 3 skipped in step 2, 1 and 2 in step 3
        assert rnone[1]["3.gate.weight"] and rnone[2]["1.up.weight"] and rnone[2]["2.down.weight"]
    for p, q in zip(ref.parameters(), opt.parameters(), strict=True):
        close(q, p, 1e-12)
    rs, os_ = _opt_state(ref, ropt), _opt_state(opt, oopt)
    for n in rs:
        assert rs[n].keys() == os_[n].keys(), n
        if rs[n]:
            assert float(rs[n]["step"]) == float(os_[n]["step"]), n  # skipped steps are not counted
            close(os_[n]["exp_avg"], rs[n]["exp_avg"], 1e-12)
            close(os_[n]["exp_avg_sq"], rs[n]["exp_avg_sq"], 1e-12)
    if set_to_none:
        # expert 1: active in steps 1-2 only -> its AdamW step count stays 2 (oracle semantics), not 3
        assert float(rs["1.gate.weight"]["step"]) == 2.0


def test_release_with_only_last_microbatch_load_is_detected_as_wrong():
    """Negative control: the pre-fix usage (last microbatch's load) drops experts 0 and 1 in step 2."""
    ref, _, rnone = _adamw_accumulate("loop")
    bad, _, bnone = _adamw_accumulate("grouped", release="last")
    assert rnone[1]["0.gate.weight"] is False and bnone[1]["0.gate.weight"] is True
    assert not torch.allclose(bad[0].gate.weight, ref[0].gate.weight, atol=1e-6)


def test_expert_activity_validation():
    cfg = FoundationConfig(**SMALL)
    ex = experts_(cfg)
    with pytest.raises(ValueError):
        release_unrouted_expert_grads(ex, ExpertActivity(ex))  # nothing recorded
    with pytest.raises(ValueError):
        release_unrouted_expert_grads(ex, torch.ones(2, cfg.experts + 1))  # wrong expert count
    act = ExpertActivity(ex).add(torch.tensor([[0.0, 0.5, 0, 0], [0, 0, 0, 0]]))
    act.add(torch.tensor([[[0.0, 0, 0, 0.25]]]))  # any leading dims
    assert act.active.tolist() == [False, True, False, True]


def test_full_model_gradient_accumulation_matches_oracle_fp32():
    """Two microbatches; expert 3 can never win (its router row equals expert 0's and argmax takes the first);
    microbatch 2 has two valid tokens, so its own load misses experts that microbatch 1 used."""
    ref, opt = pair("grouped+chunk_wy")
    with torch.no_grad():
        for m in (ref, opt):
            m.router.weight[3] = m.router.weight[0]
    x1, reset1, valid1 = fixture(seed=1)
    x2, reset2, _ = fixture(seed=2)
    valid2 = torch.zeros_like(valid1)
    valid2[0, 3:5] = True
    out = {}
    for name, m in (("ref", ref), ("opt", opt)):
        m.zero_grad(set_to_none=True)
        act = m.expert_activity()
        loads = []
        for x, reset, valid in ((x1, reset1, valid1), (x2, reset2, valid2)):
            logits, _, bal, load = m(x, reset=reset, valid=valid)
            foundation_loss(logits, bal, x, valid, reset, impl="ignore_index")[0].backward()
            act.add(load)
            loads.append(load)
        out[name + "_last"] = {n: (p.grad is None) for n, p in m.named_parameters()}
        m.release_unrouted_expert_grads(act)
        out[name] = {n: (None if p.grad is None else p.grad.clone()) for n, p in m.named_parameters()}
        out[name + "_loads"] = loads
    assert torch.equal(out["opt_loads"][0], out["ref_loads"][0]) and torch.equal(
        out["opt_loads"][1], out["ref_loads"][1]
    )
    first, second = ((ld.sum(0) > 0) for ld in out["ref_loads"])
    assert not first[3] and not second[3] and (first & ~second).any()  # the fixture exercises the hazard
    for n in out["ref"]:
        assert (out["ref"][n] is None) == (out["opt"][n] is None), n
        if out["ref"][n] is not None:
            close(out["opt"][n], out["ref"][n], 5e-4)
    assert all(out["opt"][f"experts.3.{p}"] is None for p in ("gate.weight", "up.weight", "down.weight"))
    # one AdamW step on each: identical state structure, and the never-routed expert is untouched bit for bit
    snap = {n: p.detach().clone() for n, p in opt.named_parameters()}
    states = []
    for m in (ref, opt):
        o = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
        o.step()
        states.append({n for n, p in m.named_parameters() if p in o.state})
    assert states[0] == states[1]
    assert all(torch.equal(p, snap[n]) for n, p in opt.named_parameters() if n.startswith("experts.3."))
    assert not torch.equal(opt.experts[0].gate.weight, snap["experts.0.gate.weight"])
