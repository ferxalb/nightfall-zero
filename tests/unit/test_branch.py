"""Recursive expert branching on test-only tensors: function preservation, router untouched, child-only training, plan bounds."""

import copy
from decimal import Decimal

import pytest

torch = pytest.importorskip("torch")

from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.foundation import Foundation  # noqa: E402
from rina.architecture.growth import branch_expert, set_child_only  # noqa: E402
from rina.training import h1c  # noqa: E402
from tests.unit.test_h1 import HP, V, batch  # noqa: E402


def make(backend):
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


def ev(m):
    ids, valid, reset = batch(999)
    with torch.no_grad():
        m.eval()
        logits, _, _, load = m(ids, valid=valid, reset=reset)
        ce = float(torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1)))
        m.train()
    return {"ce": ce, "by_domain": {"a": {"ce": ce}, "b": {"ce": ce * 1.1}}, "router_load": load.tolist()}


@pytest.mark.parametrize("backend", ["loop", "loop_fused", "grouped"])
def test_branching_preserves_function_recursively_and_leaves_router_alone(backend):
    m = make(backend)
    calib = [batch(i) for i in range(4)]
    ref = [h1c.logits_of(m, b) for b in calib]
    router_before = m.router.weight.detach().clone()
    leaves = None
    for phase in range(3):  # depth 3 chain
        pairs = h1c.branch_leaves(m, leaves, calib, share=0.5, n_roots=1, seed=10 * phase)
        leaves = [c for _, c in pairs]
        for b, r in zip(calib, ref, strict=True):
            assert float((h1c.logits_of(m, b) - r).abs().max()) < 1e-5
    assert m.cfg.experts == 6 and m.branch_depth == 3
    assert torch.equal(m.router.weight[:3], router_before)  # router rows untouched
    ids, valid, reset = batch(0)
    _, _, _, load = m(ids, valid=valid, reset=reset)
    assert float(load.sum(-1).min()) == pytest.approx(1.0, abs=1e-5)  # every token still computed by exactly one expert
    assert float(load[:, 3:].sum()) > 0  # the branches receive traffic


def test_branch_share_and_validation_errors():
    m = make("loop")
    z, rl = __import__("rina.training.h1b", fromlist=["x"]).routing_stats(m, [batch(i) for i in range(4)])
    idx = h1c.route_indices(m, z, rl)
    parent = int(torch.bincount(idx).argmax())
    child = branch_expert(m, parent, z[idx == parent], 0.5)
    z2, rl2 = __import__("rina.training.h1b", fromlist=["x"]).routing_stats(m, [batch(i) for i in range(4)])
    new_idx = h1c.route_indices(m, z2, rl2)
    reach = int((idx == parent).sum())
    assert abs(int((new_idx == child).sum()) - round(0.5 * reach)) <= 1
    with pytest.raises(ValueError):
        branch_expert(m, parent, z[idx == parent], 0.5)  # already branched
    with pytest.raises(ValueError):
        branch_expert(m, child, z[:1], 0.5)  # too few tokens


def test_recursion_is_experimental_and_opt_in():
    m = make("loop")
    z = torch.randn(64, 16)
    c = branch_expert(m, 0, z, 0.5)
    with pytest.raises(ValueError, match="experimental"):
        branch_expert(m, c, z, 0.5)
    assert branch_expert(m, c, z, 0.5, allow_recursion=True) == c + 1


def test_child_only_training_freezes_every_original_tensor():
    m = make("grouped")
    before = copy.deepcopy(m.state_dict())
    arm = {"name": "t", "lr": 1e-2, "plastic_only": False, "branch_at": (0, 3), "updates": 6, "eval_at": (3, 6)}
    r = h1c.adapt_branch(m, arm, batch, HP, ev, [batch(i) for i in range(4)], n_roots=1)
    assert r["frozen_unchanged"] and len(r["loss"]) == 6 and set(r["eval"]) == {0, 3, 6}
    assert all(p["max_abs_logit_delta"] < 1e-5 for p in r["preservation"]) and len(r["branch_trace"]) == 2
    after = m.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before if k != "router.weight")
    first_child = r["branch_trace"][0][1][0][1]  # trained in phase 1 only, frozen afterwards
    parent0 = r["branch_trace"][0][1][0][0]
    assert not torch.equal(m.experts[first_child].up.weight, m.experts[parent0].up.weight)
    assert not any(p.requires_grad for p in m.parameters())
    assert len(h1c.summarise_rank([r], "a")) == 2


def test_plastic_only_child_trains_only_plastic_paths():
    m = make("loop")
    arm = {"name": "p", "lr": 1e-2, "plastic_only": True, "branch_at": (0,), "updates": 3, "eval_at": (3,)}
    r = h1c.adapt_branch(m, arm, batch, HP, ev, [batch(i) for i in range(4)], n_roots=1)
    child = r["branch_trace"][0][1][0][1]
    parent = r["branch_trace"][0][1][0][0]
    assert torch.equal(m.experts[child].up.weight, m.experts[parent].up.weight)
    assert not torch.equal(m.experts[child].plastic_b.weight, m.experts[parent].plastic_b.weight)
    assert r["trainable_parameters_per_phase"] == [2 * 4 * 16]


def test_set_child_only_returns_child_params():
    m = make("loop")
    z = torch.randn(64, 16)
    c = branch_expert(m, 0, z, 0.5)
    assert {id(p) for p in set_child_only(m, [c])} == {id(p) for p in m.experts[c].parameters()}


def test_plan_bounds():
    from infra.modal import h1c_plan as p

    r = p.budget_report()
    assert Decimal(str(r["worst_case_total_usd"])) <= p.LIMIT_USD and len(r["jobs"]) == 3
    assert all(j["timeout_s"] == 600 for j in r["jobs"].values())
