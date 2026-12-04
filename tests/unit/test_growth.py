"""Rank growth is function-preserving and optimizer-continuous; the plasticity schedule touches only the plastic paths. Test-only tensors."""

import pytest

torch = pytest.importorskip("torch")

from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.foundation import Foundation, foundation_loss  # noqa: E402
from rina.architecture.growth import grow_rank, plastic_parameters, set_plastic_only  # noqa: E402

V = 40


def make(**kw):
    torch.manual_seed(0)
    cfg = FoundationConfig(vocab=V, width=16, heads=2, experts=3, hidden=32, rank=4, chunk_size=4, **kw)
    return Foundation(cfg)


def step(m, opt, ids):
    logits, _, bal, _ = m(ids)
    loss, _ = foundation_loss(logits, bal, ids)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return float(loss.detach())


def nonzero_plastic(m):
    with torch.no_grad():
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.1)


def test_grow_rank_preserves_function_exactly_and_trains_on():
    m = make()
    nonzero_plastic(m)
    ids = torch.randint(0, V, (2, 12))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    step(m, opt, ids)
    step(m, opt, ids)
    before = m.eval()(ids)[0].detach().clone()
    exp_avg = {id(p): opt.state[p]["exp_avg"].clone() for p in plastic_parameters(m)}
    grow_rank(m, 8, optimizer=opt)
    assert torch.equal(m.eval()(ids)[0], before)  # bit-identical
    assert (
        m.cfg.rank == 8
        and m.experts[0].plastic_a.weight.shape == (8, 16)
        and m.experts[0].plastic_b.weight.shape == (16, 8)
    )
    for p in plastic_parameters(m):  # old moments kept, new rows zero
        st = opt.state[p]["exp_avg"]
        assert st.shape == p.shape and torch.allclose(st.abs().sum(), exp_avg[id(p)].abs().sum())
    m.train()
    losses = [step(m, opt, ids) for _ in range(5)]
    assert all(map(torch.isfinite, map(torch.tensor, losses))) and losses[-1] < losses[0]
    assert any(e.plastic_b.weight[:, 4:].abs().sum() > 0 for e in m.experts)  # the new capacity is used


def test_grow_rank_rejects_shrink():
    with pytest.raises(ValueError):
        grow_rank(make(), 4)


def test_plastic_only_changes_only_plastic_paths():
    m = make()
    nonzero_plastic(m)
    train = set_plastic_only(m)
    assert {id(p) for p in train} == {id(p) for p in plastic_parameters(m)}
    frozen = {n: p.detach().clone() for n, p in m.named_parameters() if "plastic" not in n}
    plastic = [p.detach().clone() for p in plastic_parameters(m)]
    opt = torch.optim.AdamW(train, lr=1e-2)
    ids = torch.randint(0, V, (2, 12))
    for _ in range(3):
        step(m, opt, ids)
    assert all(torch.equal(frozen[n], p) for n, p in m.named_parameters() if "plastic" not in n)
    assert any(not torch.equal(a, b) for a, b in zip(plastic, plastic_parameters(m), strict=True))
    assert len(set_plastic_only(m, False)) == len(list(m.parameters()))
