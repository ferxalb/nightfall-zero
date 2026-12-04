"""Exact chunked CE (src/rina/training/fused_ce.py) vs foundation_loss on CPU; random-token test tensors only."""

import pytest

torch = pytest.importorskip("torch")

from torch.nn import functional as F  # noqa: E402

from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.foundation import Foundation, foundation_loss, target_mask  # noqa: E402
from rina.training.fused_ce import (  # noqa: E402
    HiddenFoundation,
    chunked_linear_cross_entropy,
    foundation_loss_chunked,
)


def _case(dtype, seed=0, b=3, t=37, d=16, v=53):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(b, t, d, generator=g, dtype=dtype, requires_grad=True)
    w = torch.randn(v, d, generator=g, dtype=dtype, requires_grad=True)
    ids = torch.randint(0, v, (b, t), generator=g)
    valid = torch.rand(b, t, generator=g) > 0.2
    valid[:, 0] = True
    reset = (torch.rand(b, t, generator=g) < 0.1) & valid
    bal = torch.rand((), generator=g, dtype=dtype, requires_grad=True)
    return h, w, ids, valid, reset, bal


def _ref_loss(logits, bal, ids, valid, reset):
    """foundation_loss(impl="ignore_index") without its FP32 cast (it calls logits.float()), for FP64 comparisons."""
    if logits.dtype == torch.float32:
        return foundation_loss(logits, bal, ids, valid, reset, impl="ignore_index")
    mask = target_mask(ids, valid, reset)
    targets = torch.full_like(ids, -100)
    targets[:, :-1] = torch.where(mask, ids[:, 1:], -100)
    s = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100, reduction="sum")
    ce = s / mask.sum().clamp(min=1)
    return ce + 0.01 * bal, ce


def _both(dtype, chunk, masks=True, **kw):
    h, w, ids, valid, reset, bal = _case(dtype, **kw)
    vr = (valid, reset) if masks else (None, None)
    out = []
    for fn in ("ref", "chunked"):
        hh, ww, bb = (x.detach().clone().requires_grad_() for x in (h, w, bal))
        if fn == "ref":
            total, ce = _ref_loss(F.linear(hh, ww), bb, ids, *vr)
        else:
            total, ce = foundation_loss_chunked(hh, ww, bb, ids, *vr, chunk_rows=chunk)
        total.backward()
        out.append((total.detach(), ce.detach(), hh.grad, ww.grad, bb.grad))
    return out


@pytest.mark.parametrize("chunk", [1, 7, 37, 111, 4096])
@pytest.mark.parametrize("masks", [True, False])
def test_fp64_value_and_gradients_match_foundation_loss(chunk, masks):
    ref, got = _both(torch.float64, chunk, masks)
    for a, b in zip(got, ref, strict=True):
        assert torch.allclose(a, b, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("chunk", [5, 64])
def test_fp32_matches_within_fp32_rounding(chunk):
    ref, got = _both(torch.float32, chunk, seed=3, b=4, t=64, d=32, v=257)
    for a, b in zip(got, ref, strict=True):
        assert torch.allclose(a, b, atol=2e-6, rtol=2e-5)


def test_no_supervised_target_gives_exact_zero_and_zero_gradients():
    h, w, ids, valid, reset, bal = _case(torch.float64)
    targets = torch.full((h.shape[0] * h.shape[1],), -100)
    total = chunked_linear_cross_entropy(h.reshape(-1, h.shape[-1]), w, targets, 5)
    total.backward()
    assert float(total) == 0.0 and float(h.grad.abs().max()) == 0.0 and float(w.grad.abs().max()) == 0.0
    nz = torch.zeros_like(ids, dtype=torch.bool)
    _, ce = foundation_loss_chunked(h.detach(), w.detach(), bal.detach(), ids, valid=nz)
    assert float(ce) == 0.0


def test_no_grad_path_equals_grad_path_and_rejects_bad_shapes():
    h, w, ids, valid, reset, bal = _case(torch.float64)
    targets = ids.reshape(-1)
    with torch.no_grad():
        a = chunked_linear_cross_entropy(h.reshape(-1, 16), w, targets, 9)
    b = chunked_linear_cross_entropy(h.reshape(-1, 16), w, targets, 9)
    assert torch.allclose(a, b.detach(), atol=1e-12)
    with pytest.raises(ValueError):
        chunked_linear_cross_entropy(h, w, targets)
    with pytest.raises(ValueError):
        chunked_linear_cross_entropy(h.reshape(-1, 16), w, targets, 0)


def test_bf16_head_is_close_but_labelled_approximate():
    h, w, ids, valid, reset, bal = _case(torch.float32, b=2, t=32, d=32, v=128)
    exact, _ = foundation_loss_chunked(h, w, bal, ids, valid, reset, chunk_rows=16)
    approx, _ = foundation_loss_chunked(h, w, bal, ids, valid, reset, chunk_rows=16, matmul_dtype=torch.bfloat16)
    assert approx.dtype == torch.float32 and abs(float(approx - exact)) < 0.05 * abs(float(exact))


@pytest.mark.parametrize("backends", [("chunk_wy", "grouped"), ("chunk", "loop")])
def test_hidden_foundation_with_chunked_loss_equals_the_model_and_its_loss(backends):
    cfg = FoundationConfig(vocab=97, width=32, heads=2, hidden=64, experts=4, rank=4,
                           temporal_backend=backends[0], expert_backend=backends[1], chunk_size=16)  # fmt: skip
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, 97, (2, 40), generator=g)
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[1, 30:] = False
    reset = torch.zeros_like(valid)
    reset[0, 17] = True
    torch.manual_seed(0)
    ref = Foundation(cfg)
    torch.manual_seed(0)
    hid = HiddenFoundation(Foundation(cfg))
    logits, s0, b0, l0 = ref(ids, reset=reset, valid=valid)
    hidden, s1, b1, l1 = hid(ids, reset=reset, valid=valid)
    assert hidden.shape == (2, 40, 32) and torch.equal(F.linear(hidden, hid.head_weight), logits)
    assert torch.equal(s0, s1) and torch.equal(b0, b1) and torch.equal(l0, l1)
    t0, _ = foundation_loss(logits, b0, ids, valid, reset, impl="ignore_index")
    t1, _ = foundation_loss_chunked(hidden, hid.head_weight, b1, ids, valid, reset, chunk_rows=13)
    assert abs(float(t0 - t1)) < 1e-6
    t0.backward()
    t1.backward()
    g0 = dict(ref.named_parameters())
    for name, p in hid.unwrap().named_parameters():
        a, b = p.grad, g0[name].grad
        assert (a is None) == (b is None), name
        if a is not None:
            assert torch.allclose(a, b, atol=1e-6, rtol=1e-5), name
