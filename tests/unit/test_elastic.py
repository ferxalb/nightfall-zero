"""F5 Elastic Core prototype (src/rina/architecture/elastic.py): properties that must hold BEFORE any training. Test-only tensors."""

import copy
import io

import pytest

torch = pytest.importorskip("torch")

from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.elastic import (  # noqa: E402
    ElasticFoundation,
    interface_forward_flops_per_token,
    interface_parameter_count,
    sei_forward_flops_per_token,
    sei_parameter_count,
)
from rina.architecture.foundation import Foundation, foundation_loss  # noqa: E402
from rina.architecture.growth import grow_experts, grow_rank  # noqa: E402

TINY = {
    "vocab": 40,
    "width": 16,
    "heads": 2,
    "experts": 3,
    "hidden": 32,
    "rank": 4,
    "chunk_size": 4,
    "temporal_backend": "chunk_wy",
}
BACKENDS = [{"expert_backend": "loop"}, {"expert_backend": "loop_fused"}, {"expert_backend": "grouped"}]


def _ids(cfg, b=2, t=11, seed=3):
    return torch.randint(0, cfg.vocab, (b, t), generator=torch.Generator().manual_seed(seed))


def _params(m):
    return sum(p.numel() for p in m.parameters())


@pytest.mark.parametrize("backend", BACKENDS)
def test_vanilla_mode_is_bitwise_foundation(backend):
    """The duplicated loop body is exactly Foundation's: logits, state, balance, load and every gradient."""
    cfg = FoundationConfig(**TINY, **backend)
    torch.manual_seed(0)
    ref = Foundation(cfg)
    el = ElasticFoundation(cfg, mode="vanilla")
    el.load_state_dict(ref.state_dict())
    ids = _ids(cfg)
    outs = []
    for m in (ref, el):
        logits, state, bal, load = m(ids)
        foundation_loss(logits, bal, ids)[0].backward()
        outs.append((logits, state, bal, load, {n: p.grad for n, p in m.named_parameters()}))
    for a, b in zip(outs[0][:4], outs[1][:4], strict=True):
        assert torch.equal(a, b)
    assert outs[0][4].keys() == outs[1][4].keys()
    assert all(torch.equal(outs[0][4][n], outs[1][4][n]) for n in outs[0][4])


@pytest.mark.parametrize(("d", "D", "loops"), [(16, 32, 2), (16, 16, 2), (8, 32, 3)])
def test_parameter_overhead_is_eq8_exactly(d, D, loops):
    cfg = FoundationConfig(**{**TINY, "width": d, "hidden": 2 * d, "loops": loops})
    base = _params(Foundation(cfg))
    assert _params(ElasticFoundation(cfg, residual_width=D)) - base == interface_parameter_count(d, D, loops)
    assert _params(ElasticFoundation(cfg, mode="hinorm")) - base == loops * d


def test_canonical_configs_parameter_counts():
    """The three F5 candidates at canonical shapes (research/f5/accounting.json is generated from the same formulas)."""
    f1 = _params(Foundation(FoundationConfig()))
    assert f1 == 5_575_944
    ec = _params(ElasticFoundation(FoundationConfig(), residual_width=512))
    assert ec - f1 == interface_parameter_count(256, 512, 2) == 2 * 2 * 256 * 512 + 2 * 256 * 512 + 2 * 512 + 6
    thin_cfg = FoundationConfig(width=128, heads=2, hidden=256)
    ut = _params(ElasticFoundation(thin_cfg, residual_width=512))
    assert ut - _params(Foundation(thin_cfg)) == interface_parameter_count(128, 512, 2)


def test_interface_flops_match_flop_counter():
    """Analytic interface FLOPs (paper eq. 9, forward) = measured difference between HiRes and the same core."""
    from torch.utils.flop_counter import FlopCounterMode

    cfg = FoundationConfig(**TINY)
    ids = _ids(cfg, b=2, t=8)

    def flops(m):
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m(ids)
        return fc.get_total_flops()

    torch.manual_seed(0)
    base = flops(ElasticFoundation(cfg, mode="vanilla"))
    hires = flops(ElasticFoundation(cfg, residual_width=48))
    assert hires - base == ids.numel() * interface_forward_flops_per_token(16, 48, cfg.loops)


def test_identity_biased_init_and_outer_scale():
    cfg = FoundationConfig(**TINY)
    m = ElasticFoundation(cfg, residual_width=32)
    assert torch.allclose(torch.sigmoid(m.interface_logits), torch.full_like(m.interface_logits, 0.1))
    read, write, embed, head = m._interfaces()
    eye = torch.eye(16, 32)
    assert (read[0] - 0.9 * eye).abs().max() < 0.1 * 0.02 * 8  # 0.9 Pi + 0.1 R~, R~ ~ N(0, 0.02^2)
    seen = []
    for n in m.outer_norms:
        n.register_forward_hook(lambda mod, i, o: seen.append(o.detach()))
    m(_ids(cfg))
    for o in seen:  # PostNorm resets the outer scale at every loop boundary (paper Fig. 6b)
        assert torch.allclose(o.pow(2).mean(-1).sqrt(), torch.ones(o.shape[:-1]), atol=1e-3)


def test_every_parameter_receives_gradient_and_gates_learn():
    cfg = FoundationConfig(**TINY)
    torch.manual_seed(0)
    m = ElasticFoundation(cfg, residual_width=32)
    with torch.no_grad():
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.1)
    ids = _ids(cfg, b=4, t=16)
    logits, _, bal, load = m(ids)
    foundation_loss(logits, bal, ids)[0].backward()
    routed = set(load.sum(0).nonzero().flatten().tolist())
    for name, p in m.named_parameters():
        if name.startswith("experts.") and int(name.split(".")[1]) not in routed:
            continue
        assert p.grad is not None and bool(p.grad.abs().sum() > 0), name
    assert bool((m.interface_logits.grad != 0).all())


def test_causal():
    cfg = FoundationConfig(**TINY)
    m = ElasticFoundation(cfg, residual_width=32).eval()
    ids = _ids(cfg, b=1, t=12)
    alt = ids.clone()
    alt[0, 8:] = (alt[0, 8:] + 1) % cfg.vocab
    with torch.no_grad():
        assert torch.equal(m(ids)[0][:, :8], m(alt)[0][:, :8])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("growth", ["experts+2", "rank x2"])
def test_growth_is_exactly_inert_inside_the_elastic_core(backend, growth):
    """F4-00-R guarantee carries over: inert growth changes no output, state or gradient bit."""
    cfg = FoundationConfig(**TINY, **backend)
    torch.manual_seed(1)
    m = ElasticFoundation(cfg, residual_width=32).train()
    with torch.no_grad():
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.1)
    ids = _ids(cfg, b=3, t=13)

    def run(model):
        model.zero_grad(set_to_none=True)
        logits, state, bal, _ = model(ids)
        foundation_loss(logits, bal, ids)[0].backward()
        return (
            logits.detach(),
            state.detach(),
            {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None},
        )

    before = run(copy.deepcopy(m))
    grow_experts(m, 2) if growth == "experts+2" else grow_rank(m, 2 * cfg.rank, seed=1)
    after = run(m)
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
    for n, g in before[2].items():
        h = after[2][n]
        if h.shape != g.shape:
            h = h[tuple(slice(0, s) for s in g.shape)]
        assert torch.equal(g, h), n


def test_state_dict_round_trip_is_bitwise():
    cfg = FoundationConfig(**TINY)
    torch.manual_seed(2)
    m = ElasticFoundation(cfg, residual_width=32).eval()
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    buf.seek(0)
    n = ElasticFoundation(cfg, residual_width=32).eval()
    n.load_state_dict(torch.load(buf, weights_only=True))
    ids = _ids(cfg)
    with torch.no_grad():
        assert torch.equal(m(ids)[0], n(ids)[0])
    assert m.elastic_dict() == n.elastic_dict()


def test_refuses_invalid_shapes():
    cfg = FoundationConfig(**TINY)
    with pytest.raises(ValueError):
        ElasticFoundation(cfg, residual_width=8)
    with pytest.raises(ValueError):
        ElasticFoundation(cfg, residual_width=32, mode="hinorm")


def test_outer_state_rank_is_bounded_by_loops_plus_one_times_compute_width():
    """Structural bound (research/f5/DESIGN.md §3.4): before each boundary norm the outer state is E e + sum_r W_r x_r, so it spans
    at most (B+1) d dimensions (RMSNorm's gain is diagonal and keeps the dimension). With d=8, D=40, B=2: rank <= 24 < 40."""
    cfg = FoundationConfig(**{**TINY, "width": 8, "heads": 2, "hidden": 16})
    torch.manual_seed(0)
    m = ElasticFoundation(cfg, residual_width=40).eval()
    with torch.no_grad():
        m.interface_logits.fill_(0.0)  # sigma = 0.5: fully mixed, dense interfaces
        for n in m.outer_norms:
            n.weight.uniform_(0.5, 1.5)
    seen = []
    m.outer_norms[-1].register_forward_hook(lambda mod, i, o: seen.append(o.detach().reshape(-1, 40)))
    with torch.no_grad():
        m(torch.randint(0, cfg.vocab, (8, 32), generator=torch.Generator().manual_seed(1)))
    s = torch.linalg.svdvals(seen[0].double())
    rank = int((s > s[0] * 1e-5).sum())  # float32 forward: the tail below is rounding noise (~1e-7 absolute)
    assert rank <= (cfg.loops + 1) * cfg.width == 24 and bool(s[24] < s[0] * 1e-6)


@pytest.mark.parametrize(("mode", "D"), [("hinorm", None), ("hires", 32)])
def test_entry_norm_gives_every_shared_loop_the_same_input_scale(mode, D):
    """A1: with entry_norm both weight-shared loops read a unit-RMS state; without it loop 0 reads the ~0.02-RMS embedding."""
    cfg = FoundationConfig(**TINY)
    for entry, expect_equal in ((True, True), (False, False)):
        torch.manual_seed(0)
        m = ElasticFoundation(cfg, residual_width=D, mode=mode, entry_norm=entry)
        rms, orig = [], m._loop

        def wrap(h, r, *a, _orig=orig, _rms=rms, **k):
            _rms.append(h.pow(2).mean().sqrt().item())
            return _orig(h, r, *a, **k)

        m._loop = wrap
        with torch.no_grad():
            m(_ids(cfg, b=4, t=32))
        ratio = rms[0] / rms[1]
        assert (0.5 < ratio < 2.0) == expect_equal, (entry, rms)


def test_entry_norm_parameter_count_and_identity():
    cfg = FoundationConfig(**TINY)
    a = ElasticFoundation(cfg, residual_width=32)
    b = ElasticFoundation(cfg, residual_width=32, entry_norm=True)
    assert _params(b) - _params(a) == 32 and b.elastic_dict()["entry_norm"] and not a.elastic_dict()["entry_norm"]
    with pytest.raises(ValueError):
        ElasticFoundation(cfg, mode="vanilla", entry_norm=True)


# ---------------------------------------------------------------- SEI: structured elastic interfaces (research/f5/SEI.md)
SEI_KINDS = [("lowrank", {"interface_rank": 4}), ("monarch", {"monarch_blocks": 4})]


def _sei(cfg, D=48, kind="lowrank", perturb=0.3, seed=0, **kw):
    torch.manual_seed(seed)
    opts = dict(SEI_KINDS)[kind]
    m = ElasticFoundation(cfg, residual_width=D, mode="sei", correction=kind, entry_norm=True,
                          **{"projection": "block", **opts, **kw})  # fmt: skip
    if perturb:
        with torch.no_grad():
            for c in m.corrections.values():
                for p in c.parameters():
                    p.normal_(0, perturb)
    return m


@pytest.mark.parametrize(("kind", "opts"), SEI_KINDS)
@pytest.mark.parametrize(("d", "D", "loops"), [(16, 48, 2), (16, 32, 2), (8, 32, 3)])
def test_sei_parameter_count_is_exact(kind, opts, d, D, loops):
    cfg = FoundationConfig(**{**TINY, "width": d, "hidden": 2 * d, "loops": loops})
    base = _params(Foundation(cfg))
    m = ElasticFoundation(cfg, residual_width=D, mode="sei", correction=kind, **opts)
    k = opts.get("interface_rank", 32)
    b = opts.get("monarch_blocks", 4)
    assert _params(m) - base == sei_parameter_count(d, D, loops, kind, k, b)


@pytest.mark.parametrize(("kind", "opts"), SEI_KINDS)
@pytest.mark.parametrize("projection", ["trunc", "block"])
def test_sei_flops_match_flop_counter_and_projection_is_free(kind, opts, projection):
    from torch.utils.flop_counter import FlopCounterMode

    cfg = FoundationConfig(**TINY)
    ids = _ids(cfg, b=2, t=8)

    def flops(m):
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m(ids)
        return fc.get_total_flops()

    base = flops(ElasticFoundation(cfg, mode="vanilla"))
    m = ElasticFoundation(cfg, residual_width=48, mode="sei", projection=projection, correction=kind, **opts)
    k, b = opts.get("interface_rank", 32), opts.get("monarch_blocks", 4)
    assert flops(m) - base == ids.numel() * sei_forward_flops_per_token(16, 48, cfg.loops, kind, k, b)


@pytest.mark.parametrize(("kind", "opts"), SEI_KINDS)
@pytest.mark.parametrize("projection", ["trunc", "block"])
def test_sei_materialises_into_dense_hires(kind, opts, projection):
    """Checkpoint compatibility: SEI -> dense HiRes (same projection) computes the same logits, state and loss."""
    cfg = FoundationConfig(**TINY)
    m = _sei(cfg, kind=kind, projection=projection).eval()
    dense = m.to_dense_hires().eval()
    ids = _ids(cfg)
    with torch.no_grad():
        a, b = m(ids), dense(ids)
    for x, y in zip(a, b, strict=True):
        assert torch.allclose(x, y, atol=1e-5, rtol=1e-5)
    ra, rb = m._interfaces(), dense._interfaces()
    for x, y in zip(ra, rb, strict=True):
        assert torch.allclose(x, y, atol=1e-6)


def test_sei_starts_at_the_structural_projection():
    """Zero-initialised last factors: every SEI interface is exactly (1-s) Pi at init; dense HiRes with R~ = 0 is the same."""
    cfg = FoundationConfig(**TINY)
    m = ElasticFoundation(cfg, residual_width=48, mode="sei", projection="block", interface_rank=4)
    for c in m.correction_matrices():
        assert bool((c == 0).all())
    read, write, embed, head = m._interfaces()
    assert torch.equal(read[1], 0.9 * m._projection_matrix(1))
    assert torch.equal(write[0], 0.9 * m._projection_matrix(1).T) and torch.equal(head, 0.9 * m._projection_matrix(2))


def test_block_projection_reaches_the_rank_bound_at_init_and_trunc_does_not():
    """At init (zero corrections) block Pi stores e, x_0', x_1' in disjoint blocks: rank (B+1) d = D; trunc Pi: rank d."""
    cfg = FoundationConfig(**{**TINY, "width": 8, "heads": 2, "hidden": 16})
    ranks = {}
    for projection in ("trunc", "block"):
        torch.manual_seed(0)
        m = ElasticFoundation(cfg, residual_width=24, mode="sei", projection=projection, interface_rank=4).eval()
        seen = []
        m.outer_norms[-1].register_forward_hook(lambda mod, i, o, _s=seen: _s.append(o.detach().reshape(-1, 24)))
        with torch.no_grad():
            m(torch.randint(0, cfg.vocab, (8, 32), generator=torch.Generator().manual_seed(1)))
        s = torch.linalg.svdvals(seen[0].double())
        ranks[projection] = int((s > s[0] * 1e-5).sum())
    assert ranks == {"trunc": 8, "block": 24}


@pytest.mark.parametrize(("kind", "opts"), SEI_KINDS)
def test_sei_every_parameter_receives_gradient(kind, opts):
    cfg = FoundationConfig(**TINY)
    m = _sei(cfg, kind=kind)
    with torch.no_grad():
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.1)
    ids = _ids(cfg, b=4, t=16)
    logits, _, bal, load = m(ids)
    foundation_loss(logits, bal, ids)[0].backward()
    routed = set(load.sum(0).nonzero().flatten().tolist())
    for name, p in m.named_parameters():
        if name.startswith("experts.") and int(name.split(".")[1]) not in routed:
            continue
        assert p.grad is not None and bool(p.grad.abs().sum() > 0), name


def test_sei_at_init_trains_the_last_factor_and_the_gates():
    """U = 0 / L = 0 at init: the first gradient reaches U (resp. L) and the gates; V (resp. R) gets exactly zero."""
    cfg = FoundationConfig(**TINY)
    m = ElasticFoundation(cfg, residual_width=48, mode="sei", projection="block", interface_rank=4)
    ids = _ids(cfg, b=4, t=16)
    logits, _, bal, _ = m(ids)
    foundation_loss(logits, bal, ids)[0].backward()
    assert bool((m.interface_logits.grad != 0).all())
    for c in m.corrections.values():
        assert bool(c.u.grad.abs().sum() > 0) and bool((c.v.grad == 0).all())


@pytest.mark.parametrize(("kind", "opts"), SEI_KINDS)
def test_sei_causal_and_round_trip(kind, opts):
    cfg = FoundationConfig(**TINY)
    m = _sei(cfg, kind=kind).eval()
    ids = _ids(cfg, b=1, t=12)
    alt = ids.clone()
    alt[0, 8:] = (alt[0, 8:] + 1) % cfg.vocab
    with torch.no_grad():
        assert torch.equal(m(ids)[0][:, :8], m(alt)[0][:, :8])
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    buf.seek(0)
    n = _sei(cfg, kind=kind, perturb=0, seed=9).eval()
    n.load_state_dict(torch.load(buf, weights_only=True))
    with torch.no_grad():
        assert torch.equal(m(ids)[0], n(ids)[0])
    assert m.elastic_dict() == n.elastic_dict()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("growth", ["experts+2", "rank x2"])
def test_growth_is_exactly_inert_inside_sei(backend, growth):
    cfg = FoundationConfig(**TINY, **backend)
    m = _sei(cfg, seed=1).train()
    with torch.no_grad():
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.1)
    ids = _ids(cfg, b=3, t=13)

    def run(model):
        model.zero_grad(set_to_none=True)
        logits, state, bal, _ = model(ids)
        foundation_loss(logits, bal, ids)[0].backward()
        return (
            logits.detach(),
            state.detach(),
            {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None},
        )

    before = run(copy.deepcopy(m))
    grow_experts(m, 2) if growth == "experts+2" else grow_rank(m, 2 * cfg.rank, seed=1)
    after = run(m)
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
    for n, g in before[2].items():
        h = after[2][n]
        if h.shape != g.shape:
            h = h[tuple(slice(0, s) for s in g.shape)]
        assert torch.equal(g, h), n


def test_interface_rank_growth_preserves_the_function():
    """r -> 2r: new U columns are zero, so the function is preserved (equal up to matmul accumulation order)."""
    cfg = FoundationConfig(**TINY)
    m = _sei(cfg).eval()
    ids = _ids(cfg)
    with torch.no_grad():
        before = m(ids)[0]
        m.grow_interface_rank(8, seed=3)
        after = m(ids)[0]
    assert m.interface_rank == 8 and all(c.v.shape[0] == 8 for c in m.corrections.values())
    assert torch.allclose(before, after, atol=1e-6, rtol=0)
    with pytest.raises(ValueError):
        m.grow_interface_rank(8)


def test_structure_aware_lr_multipliers():
    """arXiv:2406.06248 sec. 3.2 with delta = 1/k (k = 2 factors): kappa = (d_in / d_in^i) / 2."""
    cfg = FoundationConfig(**TINY)
    m = ElasticFoundation(cfg, residual_width=48, mode="sei", interface_rank=4)
    k = m.structure_aware_lr_multipliers()
    assert k["corrections.read0.v"] == 0.5 and k["corrections.read0.u"] == 48 / 4 / 2
    assert k["corrections.write1.u"] == 16 / 4 / 2 and set(k) == {
        n for n, _ in m.named_parameters() if n.startswith("corrections.")
    }
    assert ElasticFoundation(cfg, residual_width=48).structure_aware_lr_multipliers() == {}


def test_sei_refuses_invalid_shapes():
    cfg = FoundationConfig(**TINY)
    with pytest.raises(ValueError):
        ElasticFoundation(cfg, residual_width=40, mode="sei", projection="block")  # 40 % 16 != 0
    with pytest.raises(ValueError):
        ElasticFoundation(cfg, residual_width=48, mode="sei", interface_rank=17)  # > min(16, 48)
    with pytest.raises(ValueError):
        ElasticFoundation(cfg, residual_width=48, mode="sei", correction="monarch", monarch_blocks=5)
    with pytest.raises(ValueError):
        ElasticFoundation(cfg, residual_width=48, mode="sei", correction="butterfly")
