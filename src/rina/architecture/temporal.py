"""Gated delta-rule operator: sequential oracle and chunk-parallel backend (one semantics).

Row convention, per head: state S [Dv, Dk];  S_j = a_j S_{j-1} (I - b_j k_j k_j^T) + b_j v_j k_j^T;  y_j = S_j q_j.
All arithmetic is FP32 or wider. Authority: research/architecture.md §2-§4.
"""

from __future__ import annotations

import torch

BACKENDS = ("chunk", "reference")


def effective_gates(alpha, beta, reset=None, valid=None):
    """Apply R3/R4. alpha, beta [B,H,T]; reset, valid [B,T] bool.

    Invalid token: identity (alpha=1, beta=0), reset ignored. Valid reset token: alpha=0 (the write still happens).
    """
    if valid is not None:
        v = valid[:, None, :]
        alpha = torch.where(v, alpha, torch.ones_like(alpha))
        beta = torch.where(v, beta, torch.zeros_like(beta))
    if reset is not None:
        r = reset if valid is None else reset & valid
        alpha = torch.where(r[:, None, :], torch.zeros_like(alpha), alpha)
    return alpha, beta


def _check(q, k, v, alpha, beta, state):
    b, h, t, dk = q.shape
    dv = v.shape[-1]
    if k.shape != q.shape or v.shape[:3] != (b, h, t) or alpha.shape != (b, h, t) or beta.shape != alpha.shape:
        raise ValueError("inconsistent q/k/v/alpha/beta shapes")
    if state.shape != (b, h, dv, dk):
        raise ValueError("invalid recurrent state shape")


def _sequential(q, k, v, a, b, s):
    ys = []
    for j in range(q.shape[-2]):
        old = s * a[..., j, None, None]
        key = k[..., j, :]
        err = b[..., j, None] * (v[..., j, :] - (old @ key.unsqueeze(-1)).squeeze(-1))
        s = old + err.unsqueeze(-1) * key.unsqueeze(-2)
        ys.append((s @ q[..., j, :, None]).squeeze(-1))
    return torch.stack(ys, -2), s


def _chunked(q, k, v, a, b, s, chunk):
    ys = []
    for st in range(0, q.shape[-2], chunk):
        Q, K, V = q[..., st : st + chunk, :], k[..., st : st + chunk, :], v[..., st : st + chunk, :]
        A, B = a[..., st : st + chunk], b[..., st : st + chunk]
        n = Q.shape[-2]
        ix = torch.arange(n, device=q.device)
        lower = ix[:, None] > ix[None, :]
        causal = ix[:, None] >= ix[None, :]
        # D[j,i] = prod_{i<l<=j} A_l (products, never ratios: zero gates/resets break ratios).
        D = torch.where(lower, A.unsqueeze(-1), 1.0).cumprod(-2)
        prefix = A.cumprod(-1)
        L = torch.eye(n, dtype=q.dtype, device=q.device) + (
            B.unsqueeze(-1) * D * (K @ K.transpose(-1, -2))
        ).masked_fill(~lower, 0)
        rhs = B.unsqueeze(-1) * (V - prefix.unsqueeze(-1) * (K @ s.transpose(-1, -2)))
        E = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
        Y = (
            prefix.unsqueeze(-1) * (Q @ s.transpose(-1, -2))
            + ((Q @ K.transpose(-1, -2)) * D).masked_fill(~causal, 0) @ E
        )
        s = prefix[..., -1, None, None] * s + E.transpose(-1, -2) @ (K * D[..., -1, :, None])
        ys.append(Y)
    return torch.cat(ys, -2), s


def gated_delta(q, k, v, alpha, beta, state, reset=None, valid=None, backend="chunk", chunk_size=64):
    """q,k [B,H,T,Dk] (already L2-normalised); v [B,H,T,Dv]; alpha,beta [B,H,T] in [0,1]; state [B,H,Dv,Dk].

    Returns (y [B,H,T,Dv], new_state). Outputs at invalid positions are unspecified (identical across backends).
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    _check(q, k, v, alpha, beta, state)
    for name, m in (("reset", reset), ("valid", valid)):
        if m is not None and (m.dtype != torch.bool or m.shape != (q.shape[0], q.shape[2])):
            raise ValueError(f"{name} must be bool [batch, time]")
    dt = torch.promote_types(q.dtype, torch.float32)
    q, k, v, alpha, beta, state = (x.to(dt) for x in (q, k, v, alpha, beta, state))
    a, b = effective_gates(alpha, beta, reset, valid)
    with torch.autocast(device_type=q.device.type, enabled=False):  # recurrence stays FP32 under mixed precision
        if backend == "reference":
            return _sequential(q, k, v, a, b, state)
        return _chunked(q, k, v, a, b, state, chunk_size)
