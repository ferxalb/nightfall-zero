"""Operator tests: chunk backends (chunk, chunk_wy) vs sequential oracle vs an independent explicit-matrix oracle."""

import pytest

from tests.torchgate import require_torch

torch = require_torch()
import torch.nn.functional as F  # noqa: E402

from rina.architecture.temporal import effective_gates, gated_delta  # noqa: E402


def make(b=2, h=2, t=19, dk=8, dv=6, seed=0, dtype=torch.float64, lo=0.5):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=dtype)  # noqa: E731
    q, k = F.normalize(r(b, h, t, dk), dim=-1), F.normalize(r(b, h, t, dk), dim=-1)
    v = r(b, h, t, dv)
    a = torch.rand(b, h, t, generator=g, dtype=dtype) * (1 - lo) + lo
    be = torch.rand(b, h, t, generator=g, dtype=dtype)
    s = r(b, h, dv, dk)
    return q, k, v, a, be, s


def oracle(q, k, v, a, be, s, reset, valid):
    """Textbook recurrence with explicit matrices; reset implemented by zeroing the state (not via alpha=0)."""
    b, h, t, dk = q.shape
    s = s.clone()
    ys = torch.zeros(b, h, t, v.shape[-1], dtype=q.dtype)
    eye = torch.eye(dk, dtype=q.dtype)
    for i in range(b):
        for hd in range(h):
            S = s[i, hd]
            for j in range(t):
                if not valid[i, j]:
                    continue
                if reset[i, j]:
                    S = torch.zeros_like(S)
                kj = k[i, hd, j]
                S = a[i, hd, j] * S @ (eye - be[i, hd, j] * torch.outer(kj, kj)) + be[i, hd, j] * torch.outer(
                    v[i, hd, j], kj
                )
                ys[i, hd, j] = S @ q[i, hd, j]
            s[i, hd] = S
    return ys, s


def masks(b, t, resets=(), right_pad=0):
    reset, valid = torch.zeros(b, t, dtype=torch.bool), torch.ones(b, t, dtype=torch.bool)
    for i, j in resets:
        reset[i, j] = True
    if right_pad:
        valid[-1, t - right_pad :] = False
    return reset, valid


CASES = [(1, 1), (7, 3), (19, 4), (64, 64), (65, 64), (130, 16)]


@pytest.mark.parametrize("t,chunk", CASES)
def test_chunk_matches_oracle_fp64(t, chunk):
    q, k, v, a, be, s = make(t=t)
    reset, valid = masks(2, t, resets=[(0, 0), (0, t // 2), (1, min(t - 1, chunk)), (1, chunk - 1 if chunk > 1 else 0)])
    valid[1, t // 3] = False  # interior padding
    valid[0, t - 1] = False if t > 2 else True  # right padding
    reset &= valid
    y0, s0 = oracle(q, k, v, a, be, s, reset, valid)
    for backend in ("reference", "chunk", "chunk_wy"):
        y, sn = gated_delta(q, k, v, a, be, s, reset, valid, backend=backend, chunk_size=chunk)
        torch.testing.assert_close(sn, s0, atol=1e-9, rtol=1e-9)
        m = valid[:, None, :, None].expand_as(y)
        torch.testing.assert_close(y[m], y0[m], atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-9), (torch.float32, 2e-4)])
@pytest.mark.parametrize("t,chunk", CASES)
def test_chunk_gradient_parity(dtype, tol, t, chunk):
    base = make(t=t, dtype=dtype, seed=3)
    reset, valid = masks(2, t, resets=[(0, t // 2), (1, 0)], right_pad=min(3, t - 1))
    valid[0, t // 4] = False
    cot = torch.randn(2, 2, t, 6, dtype=dtype, generator=torch.Generator().manual_seed(4))
    cot = cot * valid[:, None, :, None]
    gs = torch.randn(2, 2, 6, 8, dtype=dtype, generator=torch.Generator().manual_seed(5))
    out = {}
    for backend in ("reference", "chunk", "chunk_wy"):
        ins = [x.clone().requires_grad_() for x in base]
        y, s = gated_delta(*ins, reset, valid, backend=backend, chunk_size=chunk)
        g = torch.autograd.grad((y, s), ins, (cot, gs))
        out[backend] = (y * valid[:, None, :, None], s, g)
    ya, sa, ga = out["reference"]
    for cand in ("chunk", "chunk_wy"):
        yb, sb, gb = out[cand]
        torch.testing.assert_close(yb, ya, atol=tol, rtol=tol)
        torch.testing.assert_close(sb, sa, atol=tol, rtol=tol)
        for u, w in zip(ga, gb, strict=True):
            torch.testing.assert_close(w, u, atol=tol, rtol=tol)


@pytest.mark.parametrize("backend", ["chunk", "chunk_wy"])
def test_chunk_size_has_no_semantic_effect(backend):
    q, k, v, a, be, s = make(t=70)
    reset, valid = masks(2, 70, resets=[(0, 33), (1, 7)], right_pad=5)
    runs = [gated_delta(q, k, v, a, be, s, reset, valid, backend, c) for c in (1, 5, 16, 64, 200)]
    for y, sn in runs[1:]:
        torch.testing.assert_close(sn, runs[0][1], atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(y[:, :, :65], runs[0][0][:, :, :65], atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("backend", ["reference", "chunk", "chunk_wy"])
def test_streaming_equals_single_call(backend):
    q, k, v, a, be, s = make(t=40)
    reset, valid = masks(2, 40, resets=[(0, 17), (1, 8)])
    y, sn = gated_delta(q, k, v, a, be, s, reset, valid, backend=backend, chunk_size=8)
    cuts, st, ys = [0, 5, 13, 14, 29, 40], s, []
    for lo, hi in zip(cuts, cuts[1:], strict=False):
        sl = slice(lo, hi)
        yy, st = gated_delta(
            q[:, :, sl],
            k[:, :, sl],
            v[:, :, sl],
            a[:, :, sl],
            be[:, :, sl],
            st,
            reset[:, sl],
            valid[:, sl],
            backend=backend,
            chunk_size=8,
        )
        ys.append(yy)
    torch.testing.assert_close(torch.cat(ys, 2), y, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(st, sn, atol=1e-9, rtol=1e-9)


def test_reset_equals_fresh_start():
    q, k, v, a, be, s = make(t=30)
    reset = torch.zeros(2, 30, dtype=torch.bool)
    reset[:, 12] = True
    y, _ = gated_delta(q, k, v, a, be, s, reset, chunk_size=8)
    fresh, _ = gated_delta(
        q[:, :, 12:], k[:, :, 12:], v[:, :, 12:], a[:, :, 12:], be[:, :, 12:], torch.zeros_like(s), chunk_size=8
    )
    torch.testing.assert_close(y[:, :, 12:], fresh, atol=1e-9, rtol=1e-9)


def test_invalid_tokens_are_identity_and_ignore_reset():
    a, be = torch.full((1, 1, 4), 0.3), torch.full((1, 1, 4), 0.7)
    valid = torch.tensor([[True, False, False, True]])
    reset = torch.tensor([[False, True, False, False]])
    ea, eb = effective_gates(a, be, reset, valid)
    assert ea[0, 0].tolist() == pytest.approx([0.3, 1.0, 1.0, 0.3]) and eb[0, 0].tolist() == pytest.approx(
        [0.7, 0, 0, 0.7]
    )
    ea, _ = effective_gates(a, be, torch.tensor([[False, False, False, True]]), valid)
    assert ea[0, 0, 3] == 0  # valid reset zeroes alpha; the write (beta) is kept
    _, eb = effective_gates(a, be, torch.tensor([[False, False, False, True]]), valid)
    assert eb[0, 0, 3] == pytest.approx(0.7)


@pytest.mark.parametrize("backend", ["reference", "chunk", "chunk_wy"])
def test_padding_does_not_change_state(backend):
    q, k, v, a, be, s = make(t=24)
    valid = torch.ones(2, 24, dtype=torch.bool)
    valid[:, 16:] = False
    valid[0, 5] = False
    _, padded = gated_delta(q, k, v, a, be, s, None, valid, backend=backend, chunk_size=8)
    keep = valid[0]
    for i in range(2):
        idx = valid[i].nonzero().squeeze(-1)
        _, clean = gated_delta(
            q[i : i + 1][:, :, idx],
            k[i : i + 1][:, :, idx],
            v[i : i + 1][:, :, idx],
            a[i : i + 1][:, :, idx],
            be[i : i + 1][:, :, idx],
            s[i : i + 1],
            backend=backend,
            chunk_size=8,
        )
        torch.testing.assert_close(padded[i : i + 1], clean, atol=1e-9, rtol=1e-9)
    assert keep.sum() == 15


@pytest.mark.parametrize("backend", ["reference", "chunk", "chunk_wy"])
def test_extreme_gates_finite_and_parity(backend):
    q, k, v, _, _, s = make(t=33, dtype=torch.float32)
    for av, bv in [(0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)]:
        a, be = torch.full((2, 2, 33), av), torch.full((2, 2, 33), bv)
        ins = [x.clone().requires_grad_() for x in (q, k, v, a, be, s)]
        y, sn = gated_delta(*ins, backend=backend, chunk_size=8)
        (y.square().sum() + sn.square().sum()).backward()
        assert torch.isfinite(y).all() and all(torch.isfinite(x.grad).all() for x in ins)
        yr, sr = gated_delta(q, k, v, a, be, s, backend="reference")
        torch.testing.assert_close(y, yr, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(sn, sr, atol=2e-4, rtol=2e-4)


def test_input_validation():
    q, k, v, a, be, s = make(t=4)
    with pytest.raises(ValueError):
        gated_delta(q, k, v, a, be, s[:, :1])
    with pytest.raises(ValueError):
        gated_delta(q, k, v, a, be, s, reset=torch.zeros(2, 4))
    with pytest.raises(ValueError):
        gated_delta(q, k, v, a, be, s, backend="fused")


@pytest.mark.parametrize("backend", ["reference", "chunk", "chunk_wy"])
def test_operator_stays_fp32_under_autocast(backend):
    q, k, v, a, be, s = make(t=40, dtype=torch.float32)
    plain = gated_delta(q, k, v, a, be, s, backend=backend, chunk_size=8)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        mixed = gated_delta(q, k, v, a, be, s, backend=backend, chunk_size=8)
    assert mixed[0].dtype == mixed[1].dtype == torch.float32
    torch.testing.assert_close(mixed[0], plain[0], atol=0, rtol=0)
    torch.testing.assert_close(mixed[1], plain[1], atol=0, rtol=0)


@pytest.mark.parametrize("chunk", [1, 3, 8, 16, 64])
def test_chunk_wy_resets_on_chunk_boundaries_and_irregular_tails(chunk):
    """Resets exactly at, just before and just after chunk boundaries; T never a multiple of the chunk (tail pad)."""
    t = 4 * chunk + 3
    q, k, v, a, be, s = make(t=t, seed=7)
    edges = [(0, chunk), (0, 2 * chunk - 1), (1, chunk + 1), (1, 3 * chunk)]
    reset, valid = masks(2, t, resets=[(i, j) for i, j in edges if j < t], right_pad=2)
    if chunk > 1:
        valid[0, chunk] = False  # a padded boundary token carrying a reset: the reset must be ignored (R4)
    y0, s0 = oracle(q, k, v, a, be, s, reset, valid)
    y, sn = gated_delta(q, k, v, a, be, s, reset, valid, backend="chunk_wy", chunk_size=chunk)
    m = valid[:, None, :, None].expand_as(y)
    torch.testing.assert_close(sn, s0, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(y[m], y0[m], atol=1e-9, rtol=1e-9)
