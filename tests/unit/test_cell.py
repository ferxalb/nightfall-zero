from tests.torchgate import require_torch

torch = require_torch()  # skips locally without torch; hard error when RINA_REQUIRE_TORCH=1

from rina.architecture.cell import RecursiveCell


def test_shape_and_gradients():
    cell = RecursiveCell(32, 4)
    x = torch.ones(2, 32)
    y, h = cell(x, torch.zeros_like(x))
    assert y.shape == h.shape == x.shape
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in cell.parameters())
