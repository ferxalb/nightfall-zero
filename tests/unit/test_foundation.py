import pytest

torch = pytest.importorskip("torch")  # torch>=2.5 is unavailable on the Intel-macOS dev machine
from torch.nn import functional as F

from rina.architecture.foundation import Foundation, FoundationConfig


def tiny():
    torch.manual_seed(42)
    return Foundation(FoundationConfig(vocab=32, width=16, heads=2, experts=3, hidden=32, rank=4))


def test_causal_and_streaming():
    m = tiny().eval()
    x = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    y, state, _, _ = m(x)
    altered = x.clone()
    altered[:, 3:] = 11
    torch.testing.assert_close(y[:, :3], m(altered)[0][:, :3])
    first, carry, _, _ = m(x[:, :3])
    last, carry, _, _ = m(x[:, 3:], carry)
    torch.testing.assert_close(y, torch.cat([first, last], dim=1))
    torch.testing.assert_close(state, carry)
    torch.testing.assert_close(y[0], m(x[:1])[0][0])


def test_document_reset():
    m = tiny().eval()
    x = torch.tensor([[1, 2, 3, 4, 5]])
    reset = torch.tensor([[False, False, False, True, False]])
    torch.testing.assert_close(m(x, reset=reset)[0][:, 3:], m(x[:, 3:])[0])


def test_gradients_and_routing():
    m = tiny()
    x = torch.arange(24).reshape(3, 8)
    logits, state, balance, loads = m(x[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, 32), x[:, 1:].reshape(-1))
    loss.backward()
    for p in m.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    assert m.router.weight.grad.abs().sum() > 0
    assert any(e.plastic_b.weight.grad is not None and e.plastic_b.weight.grad.abs().sum() > 0 for e in m.experts)
    assert torch.isfinite(state).all() and torch.isfinite(balance)
    torch.testing.assert_close(loads.sum(-1), torch.ones(m.cfg.loops))
