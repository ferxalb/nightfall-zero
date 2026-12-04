"""Utility-guided subrouter on test-only tensors: counterfactual probe, gate fit, exploration, function preservation, top-1 and causality."""

import pytest

torch = pytest.importorskip("torch")

from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.foundation import Foundation  # noqa: E402
from rina.architecture.growth import branch_expert  # noqa: E402
from rina.architecture.subrouter import counterfactual_probe, fit_gate, set_gate  # noqa: E402
from rina.training import f4_01, h1c  # noqa: E402
from tests.unit.test_h1 import V, batch  # noqa: E402


def make(backend="loop"):
    torch.manual_seed(1)
    cfg = FoundationConfig(
        vocab=V,
        width=16,
        heads=2,
        experts=3,
        hidden=32,
        rank=4,
        chunk_size=4,
        expert_backend=backend,
        temporal_backend="chunk_wy",
    )
    m = Foundation(cfg)
    with torch.no_grad():
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.1)
    return m


def branched(backend="loop", n_roots=1):
    m = make(backend)
    calib = [batch(i) for i in range(4)]
    pairs = h1c.branch_leaves(m, None, calib, share=0.5, n_roots=n_roots, seed=0)
    return m, pairs, calib


def perturb_child(m, child, scale=0.5):
    with torch.no_grad():
        for p in m.experts[child].parameters():
            p.add_(torch.randn(p.shape, generator=torch.Generator().manual_seed(5)) * scale)


@pytest.mark.parametrize("backend", ["loop", "loop_fused", "grouped"])
def test_any_gate_update_preserves_function_while_child_is_a_clone(backend):
    m, pairs, calib = branched(backend)
    parent, _ = pairs[0]
    ref = [h1c.logits_of(m, b) for b in calib]
    g = torch.Generator().manual_seed(3)
    for _ in range(4):
        set_gate(m, parent, torch.randn(16, generator=g), float(torch.randn(1, generator=g)) * 3)
        for b, r in zip(calib, ref, strict=True):
            assert float((h1c.logits_of(m, b) - r).abs().max()) < 1e-5


def test_probe_forced_modes_cost_and_state_restoration():
    m, pairs, calib = branched()
    parent, child = pairs[0]
    perturb_child(m, child)
    m.train()
    out = counterfactual_probe(m, calib[:2], [parent])
    assert out["cost"]["forwards"] == 2 * (1 + 2) and m.training and m.branch_force is None and m.branch_trace is None
    got = out["by_parent"][parent]
    assert (
        got["z"].shape[0] == got["delta"].shape[0] == got["loop"].shape[0] > 0 and float(got["delta"].abs().sum()) > 0
    )
    # forced modes equal the all-parent / all-child functions
    m.branch_force = {parent: 0}
    all_parent = h1c.logits_of(m, calib[0])
    m.branch_force = {parent: 1}
    all_child = h1c.logits_of(m, calib[0])
    m.branch_force = None
    assert float((all_parent - all_child).abs().max()) > 1e-4
    set_gate(m, parent, torch.zeros(16), -1.0)  # gate never fires: natural == forced parent
    assert torch.equal(h1c.logits_of(m, calib[0]), all_parent)
    set_gate(m, parent, torch.zeros(16), 1.0)  # gate always fires: natural == forced child
    assert torch.equal(h1c.logits_of(m, calib[0]), all_child)


def test_probe_delta_is_the_parent_minus_child_cross_entropy_per_position():
    m, pairs, calib = branched()
    parent, child = pairs[0]
    perturb_child(m, child)
    ids, valid, reset = calib[0]
    ces = []
    for side in (0, 1):
        m.branch_force = {parent: side}
        lg = h1c.logits_of(m, calib[0])
        ces.append(
            torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1), reduction="none").view(
                ids.shape[0], -1
            )
        )
    m.branch_force = None
    expected = torch.nn.functional.pad(ces[0] - ces[1], (0, 1)).reshape(-1)
    z, rl = __import__("rina.training.h1b", fromlist=["x"]).routing_stats(m, calib[:1])
    got = counterfactual_probe(m, calib[:1], [parent])["by_parent"][parent]
    route_first_loop = (rl[: ids.numel()] + 0).argmax(-1)  # raw router choice of loop 0 (offsets are None here)
    keep0 = route_first_loop == parent
    keep0[ids.shape[1] - 1 :: ids.shape[1]] = False  # last position of every row has no target
    n0 = int(got["loop"].eq(0).sum())
    assert n0 == int(keep0.sum())
    assert torch.allclose(got["delta"][got["loop"] == 0], expected[keep0], atol=1e-5)


def test_fit_gate_learns_a_separable_utility_and_respects_the_anchor():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4000, 16, generator=g)
    w_true = torch.randn(16, generator=g)
    delta = torch.tanh(z @ w_true) * 0.3  # child better where z.w_true > 0
    w0, b0 = torch.randn(16, generator=g), 0.0
    fit = fit_gate(w0, b0, z, delta, steps=300, lr=1e-2, anchor=0.01)
    assert (
        not fit["no_signal"]
        and fit["after"]["agreement"] > fit["before"]["agreement"]
        and fit["after"]["agreement"] > 0.95
    )
    assert (
        fit["after"]["utility"] > fit["before"]["utility"] and fit["after"]["utility"] <= fit["oracle_utility"] + 1e-6
    )
    tight = fit_gate(w0, b0, z, delta, steps=300, lr=1e-2, anchor=1e4)
    assert float((tight["w"] - w0).norm()) < 0.5 * float((fit["w"] - w0).norm())


def test_fit_gate_without_signal_returns_the_gate_unchanged():
    w0 = torch.randn(16)
    fit = fit_gate(w0, 0.25, torch.randn(50, 16), torch.zeros(50))
    assert fit["no_signal"] and torch.equal(fit["w"], w0) and fit["b"] == 0.25


def test_exploration_is_training_only_bounded_and_function_preserving_for_a_clone():
    m, pairs, calib = branched()
    parent, child = pairs[0]
    set_gate(m, parent, torch.zeros(16), -1.0)  # gate keeps everything on the parent
    ids, valid, reset = calib[0]
    ref = h1c.logits_of(m, calib[0])
    m.branch_explore_eps, m.branch_explore_gen = 1.0, torch.Generator().manual_seed(0)
    assert torch.equal(h1c.logits_of(m, calib[0]), ref)  # eval: pure gate
    m.train()
    _, _, _, load = m(ids, valid=valid, reset=reset)
    assert (
        float(load[:, parent].max()) == 0.0 and float(load[:, child].min()) > 0
    )  # eps=1 sends every parent-kept token to the child
    with torch.no_grad():
        explored = m(ids, valid=valid, reset=reset)[0]
    assert float((explored - ref).abs().max()) < 1e-5  # the child is still a clone: exploring costs nothing yet
    m.branch_explore_eps = 0.3
    _, _, _, load = m(ids, valid=valid, reset=reset)
    assert 0.0 < float(load[:, child].mean()) < float(load[:, parent].mean() + load[:, child].mean())
    m.branch_explore_eps = 0.0
    _, _, _, load0 = m(ids, valid=valid, reset=reset)
    assert float(load0[:, child].max()) == 0.0  # eps=0: nothing explored


def test_exploration_schedule_is_linear_and_ends():
    assert f4_01.explore_eps_at(1) == pytest.approx(f4_01.EXPLORE_EPS)
    assert f4_01.explore_eps_at(f4_01.EXPLORE_UNTIL // 2) < f4_01.EXPLORE_EPS
    assert f4_01.explore_eps_at(f4_01.EXPLORE_UNTIL + 1) == 0.0 and f4_01.explore_eps_at(300) == 0.0


@pytest.mark.parametrize("backend", ["loop", "grouped"])
def test_top1_and_causality_with_a_learned_gate(backend):
    m, pairs, calib = branched(backend, n_roots=2)
    for parent, child in pairs:
        perturb_child(m, child)
        set_gate(m, parent, torch.randn(16, generator=torch.Generator().manual_seed(parent)), 0.0)
    ids, valid, reset = calib[0]
    _, _, _, load = m(ids, valid=valid, reset=reset)
    assert torch.allclose(
        load.sum(-1), torch.ones(load.shape[0]), atol=1e-6
    )  # every token computed by exactly one expert
    assert f4_01.causality_diff(m, calib[0]) < 1e-4
    d = f4_01.routing_diagnostics(m, calib)
    assert (
        d["load_sum_min"] == pytest.approx(1.0, abs=1e-6)
        and len(d["child_load"]) == 2
        and all(0 <= s <= 1 for s in d["child_share_of_parent"])
    )


def test_branch_expert_still_rejects_recursion_by_default():
    m = make()
    c = branch_expert(m, 0, torch.randn(64, 16), 0.5)
    with pytest.raises(ValueError, match="experimental"):
        branch_expert(m, c, torch.randn(64, 16), 0.5)
