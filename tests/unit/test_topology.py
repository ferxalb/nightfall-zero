"""Persistence of the neural topology (growth + branching) on test-only tensors: a grown/branched checkpoint rebuilds bit-identically."""

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.foundation import Foundation  # noqa: E402
from rina.architecture.growth import grow_experts, grow_rank, set_child_only, set_expert_offset  # noqa: E402
from rina.architecture.topology import (  # noqa: E402
    apply_topology,
    branched_checkpoint_state,
    capture_topology,
    restore_branched_checkpoint,
    topology_digest,
    topology_summary,
)
from rina.training import h1c  # noqa: E402
from rina.training.h1 import make_opt  # noqa: E402
from rina.training.step import checkpoint_state, restore_checkpoint, train_step  # noqa: E402
from tests.unit.test_h1 import HP, V, batch  # noqa: E402


def base_cfg(backend="loop"):
    return FoundationConfig(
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


def make(backend="loop"):
    torch.manual_seed(1)
    m = Foundation(base_cfg(backend))
    with torch.no_grad():
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.1)
    return m


def grown_and_trained(backend="loop"):
    m = make(backend)
    calib = [batch(i) for i in range(4)]
    grow_rank(m, 8, seed=3)
    pairs = h1c.branch_leaves(m, None, calib, share=0.5, n_roots=2, seed=0)
    params = set_child_only(m, [c for _, c in pairs])
    opt = make_opt(params, HP, 1e-2)
    for i in range(3):
        train_step(m, opt, [batch(i)], loss_impl="ignore_index", balance_coef=0.01)
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    return m, opt, names, pairs


@pytest.mark.parametrize("backend", ["loop", "grouped"])
def test_branched_checkpoint_roundtrip_is_bit_identical(tmp_path, backend):
    m, opt, names, pairs = grown_and_trained(backend)
    state = branched_checkpoint_state(m, opt, 3, base_cfg(backend), trainable_names=names)
    torch.save(state, tmp_path / "c.pt")
    loaded = torch.load(tmp_path / "c.pt", map_location="cpu", weights_only=False)
    factory = lambda mod, ns: make_opt([dict(mod.named_parameters())[n] for n in ns], HP, 1e-2)  # noqa: E731
    rebuilt, ropt, step = restore_branched_checkpoint(make(backend), loaded, factory)
    assert (
        step == 3
        and rebuilt.cfg.experts == 3 + len(pairs)
        and rebuilt.cfg.rank == 8
        and rebuilt.branch_depth == m.branch_depth
    )
    ids, valid, reset = batch(77)
    assert torch.equal(h1c.logits_of(rebuilt, (ids, valid, reset)), h1c.logits_of(m, (ids, valid, reset)))
    assert topology_digest(capture_topology(rebuilt, base_cfg(backend))) == state["topology_digest"]
    for k in ("branch_child", "branch_dir", "branch_bias", "router_offset"):
        assert torch.equal(getattr(rebuilt, k).cpu(), getattr(m, k).cpu())
    # optimizer state restored: a further step from the rebuilt pair equals a further step from the original pair
    for mod, o in ((m, opt), (rebuilt, ropt)):
        train_step(mod, o, [batch(9)], loss_impl="ignore_index", balance_coef=0.01)
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), rebuilt.state_dict().values(), strict=True))


def test_topology_digest_detects_alteration_and_summary_reads_pairs():
    m, opt, names, pairs = grown_and_trained()
    state = branched_checkpoint_state(m, opt, 3, base_cfg(), trainable_names=names)
    s = topology_summary(state["topology"])
    assert (
        s["base_experts"] == 3
        and s["experts"] == 3 + len(pairs)
        and sorted(s["branched_pairs"]) == sorted([list(p) for p in pairs])
    )
    assert s["inactive_router_experts"] == [c for _, c in pairs]  # children are never chosen by the router
    state["topology"]["branch_bias"][0] += 1.0
    with pytest.raises(ValueError, match="digest"):
        restore_branched_checkpoint(make(), state)


def test_inactive_offsets_and_ungrown_model_roundtrip():
    m = make()
    plain = capture_topology(m, base_cfg())
    assert plain["router_offset"] is None and plain["branch_child"] is None and plain["experts"] == 3
    grow_experts(m, 2)
    set_expert_offset(m, 4, -2.0)
    topo = capture_topology(m, base_cfg())
    fresh = make()
    apply_topology(fresh, topo)
    assert (
        fresh.cfg.experts == 5
        and torch.equal(fresh.router_offset, m.router_offset)
        and float(fresh.router_offset[3]) == float("-inf")
    )
    assert fresh.router.weight.shape == (5, 16) and len(fresh.experts) == 5


def test_apply_topology_refuses_wrong_base_grown_model_and_unknown_format():
    m = make()
    grow_experts(m, 1)
    topo = capture_topology(m, base_cfg())
    with pytest.raises(ValueError, match="base architecture|ungrown"):
        apply_topology(m, topo)
    other = Foundation(dataclasses.replace(base_cfg(), width=32, hidden=64))
    with pytest.raises(ValueError, match="base architecture"):
        apply_topology(other, topo)
    with pytest.raises(ValueError, match="format"):
        apply_topology(make(), {**topo, "format": 99})
    with pytest.raises(ValueError, match="smaller"):
        capture_topology(make(), dataclasses.replace(base_cfg(), experts=5))


def test_legacy_checkpoint_without_topology_still_restores():
    m = make()
    opt = make_opt(m.parameters(), HP, 1e-3)
    train_step(m, opt, [batch(0)], loss_impl="ignore_index", balance_coef=0.01)
    state = checkpoint_state(m, opt, 1)
    assert "topology" not in state
    other = make()
    assert restore_checkpoint(other, make_opt(other.parameters(), HP, 1e-3), state) == 1
