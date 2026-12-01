import pytest

torch = pytest.importorskip("torch")  # torch>=2.5 is unavailable on the Intel-macOS dev machine

from rina.architecture.cell import RecursiveCell


def test_shape_and_gradients():
    cell = RecursiveCell(32, 4)
    x = torch.ones(2, 32)
    y, h = cell(x, torch.zeros_like(x))
    assert y.shape == h.shape == x.shape
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in cell.parameters())
