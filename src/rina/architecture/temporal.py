"""Gated delta-rule operator: sequential oracle and two chunk-parallel backends (one semantics).

Row convention, per head: state S [Dv, Dk];  S_j = a_j S_{j-1} (I - b_j k_j k_j^T) + b_j v_j k_j^T;  y_j = S_j q_j.
All arithmetic is FP32 or wider. Authority: research/architecture.md §2-§4.
"""

from __future__ import annotations

import torch

BACKENDS = ("chunk", "reference", "chunk_wy", "triton_wy", "fla")

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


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


def _chunked_wy(q, k, v, a, b, s, chunk):
    """Same chunk algebra as `_chunked`, with every state-independent term batched over all chunks at once.

    The chunk solve is linear in the incoming state s:  E = L^{-1} B (V - P (K s^T)) = U - W s^T  with
    U = L^{-1}(B V), W = L^{-1}(B P K)  (the WY/UT form of Yang et al., arXiv:2412.06464 §3). U, W, the intra-chunk
    output operator and the decayed keys are computed for all chunks in one batched pass; only
    s_{c+1} = P_last s_c + E_c^T (K D_last)  remains sequential (one matmul pair per chunk). The tail is padded with
    identity tokens (alpha=1, beta=0, q=k=v=0: state unchanged, output 0) and cut off, so T need not divide `chunk`.
    """
    bsz, h, t, dk = q.shape
    dv = v.shape[-1]
    pad = (-t) % chunk
    if pad:
        z3 = lambda x: torch.cat((x, x.new_zeros(*x.shape[:2], pad, x.shape[-1])), 2)  # noqa: E731
        q, k, v = z3(q), z3(k), z3(v)
        a = torch.cat((a, a.new_ones(bsz, h, pad)), 2)
        b = torch.cat((b, b.new_zeros(bsz, h, pad)), 2)
    c = q.shape[2] // chunk
    Q, K, V = (x.reshape(bsz, h, c, chunk, x.shape[-1]) for x in (q, k, v))
    A, B = a.reshape(bsz, h, c, chunk), b.reshape(bsz, h, c, chunk)
    ix = torch.arange(chunk, device=q.device)
    lower = ix[:, None] > ix[None, :]
    causal = ix[:, None] >= ix[None, :]
    D = torch.where(lower, A.unsqueeze(-1), 1.0).cumprod(-2)  # D[j,i] = prod_{i<l<=j} A_l, products only
    prefix = A.cumprod(-1)
    L = torch.eye(chunk, dtype=q.dtype, device=q.device) + (
        B.unsqueeze(-1) * D * (K @ K.transpose(-1, -2))
    ).masked_fill(~lower, 0)
    UW = torch.linalg.solve_triangular(
        L, torch.cat((B.unsqueeze(-1) * V, (B * prefix).unsqueeze(-1) * K), -1), upper=False, unitriangular=True
    )
    U, W = UW.split((dv, dk), -1)
    intra = ((Q @ K.transpose(-1, -2)) * D).masked_fill(~causal, 0)  # [b,h,c,n,n]
    Qp = prefix.unsqueeze(-1) * Q
    Kd = K * D[..., -1, :, None]
    last = prefix[..., -1]  # [b,h,c]
    starts, es = [], []
    for i in range(c):
        starts.append(s)
        e = U[:, :, i] - W[:, :, i] @ s.transpose(-1, -2)
        es.append(e)
        s = last[:, :, i, None, None] * s + e.transpose(-1, -2) @ Kd[:, :, i]
    S0 = torch.stack(starts, 2)  # [b,h,c,dv,dk] state entering each chunk
    Y = Qp @ S0.transpose(-1, -2) + intra @ torch.stack(es, 2)
    return Y.reshape(bsz, h, c * chunk, dv)[:, :, :t], s


def _inv_unit_lower_tri(L: torch.Tensor) -> torch.Tensor:
    """Sync-free exact inverse of unit lower-triangular L [..., N, N] via recursive power-of-2 block Schur merge."""
    n = L.shape[-1]
    if n == 1:
        return torch.ones_like(L)
    p = 1 << (n - 1).bit_length()
    if p != n:
        eye_pad = torch.eye(p, dtype=L.dtype, device=L.device)
        Lp = eye_pad.expand(*L.shape[:-2], p, p).clone()
        Lp[..., :n, :n] = L
    else:
        Lp = L
    lead = Lp.shape[:-2]
    inv_k = torch.ones((*lead, p, 1, 1), dtype=Lp.dtype, device=Lp.device)
    k = 1
    while k < p:
        m = p // (2 * k)
        diag_2k = Lp.reshape(*lead, m, 2 * k, m, 2 * k).diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
        c_blk = diag_2k[..., k:, :k]
        a_inv = inv_k[..., 0::2, :, :]
        b_inv = inv_k[..., 1::2, :, :]
        off = -(b_inv @ (c_blk @ a_inv))
        zeros = torch.zeros_like(off)
        inv_k = torch.cat((torch.cat((a_inv, zeros), -1), torch.cat((off, b_inv), -1)), -2)
        k *= 2
    out = inv_k.squeeze(-3)
    return out[..., :n, :n] if p != n else out


class _UnitTriSolve(torch.autograd.Function):
    """Exact sync-free unit lower-triangular solve Y = L^{-1} X."""

    @staticmethod
    def forward(ctx, L, X):
        L_inv = _inv_unit_lower_tri(L)
        Y = L_inv @ X
        ctx.save_for_backward(L_inv, Y)
        return Y

    @staticmethod
    def backward(ctx, dY):
        L_inv, Y = ctx.saved_tensors
        dX = L_inv.transpose(-1, -2) @ dY
        dL = -(dX @ Y.transpose(-1, -2)).tril(-1)
        return dL, dX


if _HAS_TRITON:

    @triton.jit
    def _state_scan_fwd_kernel(
        U_ptr,
        W_ptr,
        Kd_ptr,
        last_ptr,
        s0_ptr,
        S0_ptr,
        E_ptr,
        sf_ptr,
        C,
        N: tl.constexpr,
        DV: tl.constexpr,
        DK: tl.constexpr,
        BN: tl.constexpr,
        BDV: tl.constexpr,
        BDK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_n = tl.arange(0, BN)
        offs_v = tl.arange(0, BDV)
        offs_k = tl.arange(0, BDK)
        mask_n = offs_n < N
        mask_v = offs_v < DV
        mask_k = offs_k < DK
        mask_nv = mask_n[:, None] & mask_v[None, :]
        mask_nk = mask_n[:, None] & mask_k[None, :]
        mask_vk = mask_v[:, None] & mask_k[None, :]

        s_off = bh * DV * DK + offs_v[:, None] * DK + offs_k[None, :]
        s = tl.load(s0_ptr + s_off, mask=mask_vk, other=0.0).to(tl.float32)

        stride_u_c = N * DV
        stride_w_c = N * DK
        stride_s_c = DV * DK
        u_base = bh * C * stride_u_c
        w_base = bh * C * stride_w_c
        s_base = bh * C * stride_s_c

        for i in range(C):
            tl.store(S0_ptr + s_base + i * stride_s_c + offs_v[:, None] * DK + offs_k[None, :], s, mask=mask_vk)
            u_off = u_base + i * stride_u_c + offs_n[:, None] * DV + offs_v[None, :]
            w_off = w_base + i * stride_w_c + offs_n[:, None] * DK + offs_k[None, :]
            u = tl.load(U_ptr + u_off, mask=mask_nv, other=0.0).to(tl.float32)
            w = tl.load(W_ptr + w_off, mask=mask_nk, other=0.0).to(tl.float32)
            e = u - tl.dot(w, tl.trans(s), allow_tf32=False)
            tl.store(E_ptr + u_off, e, mask=mask_nv)
            kd = tl.load(Kd_ptr + w_off, mask=mask_nk, other=0.0).to(tl.float32)
            lam = tl.load(last_ptr + bh * C + i).to(tl.float32)
            s = lam * s + tl.dot(tl.trans(e), kd, allow_tf32=False)

        tl.store(sf_ptr + s_off, s, mask=mask_vk)

    @triton.jit
    def _state_scan_bwd_kernel(
        W_ptr,
        Kd_ptr,
        last_ptr,
        S0_ptr,
        E_ptr,
        dS0_ptr,
        dE_ptr,
        dsf_ptr,
        dU_ptr,
        dW_ptr,
        dKd_ptr,
        dlast_ptr,
        ds0_ptr,
        C,
        N: tl.constexpr,
        DV: tl.constexpr,
        DK: tl.constexpr,
        BN: tl.constexpr,
        BDV: tl.constexpr,
        BDK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_n = tl.arange(0, BN)
        offs_v = tl.arange(0, BDV)
        offs_k = tl.arange(0, BDK)
        mask_n = offs_n < N
        mask_v = offs_v < DV
        mask_k = offs_k < DK
        mask_nv = mask_n[:, None] & mask_v[None, :]
        mask_nk = mask_n[:, None] & mask_k[None, :]
        mask_vk = mask_v[:, None] & mask_k[None, :]

        s_off = bh * DV * DK + offs_v[:, None] * DK + offs_k[None, :]
        ds = tl.load(dsf_ptr + s_off, mask=mask_vk, other=0.0).to(tl.float32)

        stride_u_c = N * DV
        stride_w_c = N * DK
        stride_s_c = DV * DK
        u_base = bh * C * stride_u_c
        w_base = bh * C * stride_w_c
        s_base = bh * C * stride_s_c

        for step in range(C):
            i = C - 1 - step
            u_off = u_base + i * stride_u_c + offs_n[:, None] * DV + offs_v[None, :]
            w_off = w_base + i * stride_w_c + offs_n[:, None] * DK + offs_k[None, :]
            s_c_off = s_base + i * stride_s_c + offs_v[:, None] * DK + offs_k[None, :]

            de_up = tl.load(dE_ptr + u_off, mask=mask_nv, other=0.0).to(tl.float32)
            ds0_up = tl.load(dS0_ptr + s_c_off, mask=mask_vk, other=0.0).to(tl.float32)
            kd = tl.load(Kd_ptr + w_off, mask=mask_nk, other=0.0).to(tl.float32)
            w = tl.load(W_ptr + w_off, mask=mask_nk, other=0.0).to(tl.float32)
            s_prev = tl.load(S0_ptr + s_c_off, mask=mask_vk, other=0.0).to(tl.float32)
            e_val = tl.load(E_ptr + u_off, mask=mask_nv, other=0.0).to(tl.float32)
            lam = tl.load(last_ptr + bh * C + i).to(tl.float32)

            d_lam = tl.sum(ds * s_prev)
            tl.store(dlast_ptr + bh * C + i, d_lam)
            d_kd = tl.dot(e_val, ds, allow_tf32=False)
            tl.store(dKd_ptr + w_off, d_kd, mask=mask_nk)

            de = de_up + tl.dot(kd, tl.trans(ds), allow_tf32=False)
            tl.store(dU_ptr + u_off, de, mask=mask_nv)
            d_w = -tl.dot(de, s_prev, allow_tf32=False)
            tl.store(dW_ptr + w_off, d_w, mask=mask_nk)

            ds = ds0_up + lam * ds - tl.dot(tl.trans(de), w, allow_tf32=False)

        tl.store(ds0_ptr + s_off, ds, mask=mask_vk)


class _TritonStateScan(torch.autograd.Function):
    """Fused inter-chunk state scan over chunks c with exact FP32 backward."""

    @staticmethod
    def forward(ctx, U, W, Kd, last, s):
        bsz, h, c, n, dv = U.shape
        dk = W.shape[-1]
        bh = bsz * h
        Uc = U.reshape(bh, c, n, dv).contiguous()
        Wc = W.reshape(bh, c, n, dk).contiguous()
        Kdc = Kd.reshape(bh, c, n, dk).contiguous()
        lc = last.reshape(bh, c).contiguous()
        sc = s.reshape(bh, dv, dk).contiguous()

        S0 = torch.empty((bh, c, dv, dk), dtype=U.dtype, device=U.device)
        E = torch.empty((bh, c, n, dv), dtype=U.dtype, device=U.device)
        sf = torch.empty((bh, dv, dk), dtype=U.dtype, device=U.device)

        bn = max(16, 1 << (n - 1).bit_length())
        bdv = max(16, 1 << (dv - 1).bit_length())
        bdk = max(16, 1 << (dk - 1).bit_length())
        _state_scan_fwd_kernel[(bh,)](
            Uc, Wc, Kdc, lc, sc, S0, E, sf, c, n, dv, dk, bn, bdv, bdk, num_warps=4
        )
        ctx.save_for_backward(Wc, Kdc, lc, S0, E)
        ctx.dims = (bsz, h, c, n, dv, dk, bn, bdv, bdk)
        return S0.view(bsz, h, c, dv, dk), E.view(bsz, h, c, n, dv), sf.view(bsz, h, dv, dk)

    @staticmethod
    def backward(ctx, dS0, dE, dsf):
        Wc, Kdc, lc, S0, E = ctx.saved_tensors
        bsz, h, c, n, dv, dk, bn, bdv, bdk = ctx.dims
        bh = bsz * h
        dS0c = dS0.reshape(bh, c, dv, dk).contiguous()
        dEc = dE.reshape(bh, c, n, dv).contiguous()
        dsfc = dsf.reshape(bh, dv, dk).contiguous()

        dU = torch.empty((bh, c, n, dv), dtype=Wc.dtype, device=Wc.device)
        dW = torch.empty((bh, c, n, dk), dtype=Wc.dtype, device=Wc.device)
        dKd = torch.empty((bh, c, n, dk), dtype=Wc.dtype, device=Wc.device)
        dlast = torch.empty((bh, c), dtype=lc.dtype, device=lc.device)
        ds0 = torch.empty((bh, dv, dk), dtype=Wc.dtype, device=Wc.device)

        _state_scan_bwd_kernel[(bh,)](
            Wc, Kdc, lc, S0, E, dS0c, dEc, dsfc, dU, dW, dKd, dlast, ds0, c, n, dv, dk, bn, bdv, bdk, num_warps=4
        )
        return (
            dU.view(bsz, h, c, n, dv),
            dW.view(bsz, h, c, n, dk),
            dKd.view(bsz, h, c, n, dk),
            dlast.view(bsz, h, c),
            ds0.view(bsz, h, dv, dk),
        )


def _chunked_triton_wy(q, k, v, a, b, s, chunk):
    """Sync-free WY/UT chunk form: block-inversion triangular solve + fused Triton inter-chunk state scan."""
    bsz, h, t, dk = q.shape
    dv = v.shape[-1]
    pad = (-t) % chunk
    if pad:
        z3 = lambda x: torch.cat((x, x.new_zeros(*x.shape[:2], pad, x.shape[-1])), 2)  # noqa: E731
        q, k, v = z3(q), z3(k), z3(v)
        a = torch.cat((a, a.new_ones(bsz, h, pad)), 2)
        b = torch.cat((b, b.new_zeros(bsz, h, pad)), 2)
    c = q.shape[2] // chunk
    Q, K, V = (x.reshape(bsz, h, c, chunk, x.shape[-1]) for x in (q, k, v))
    A, B = a.reshape(bsz, h, c, chunk), b.reshape(bsz, h, c, chunk)
    ix = torch.arange(chunk, device=q.device)
    lower = ix[:, None] > ix[None, :]
    causal = ix[:, None] >= ix[None, :]
    D = torch.where(lower, A.unsqueeze(-1), 1.0).cumprod(-2)
    prefix = A.cumprod(-1)
    L = torch.eye(chunk, dtype=q.dtype, device=q.device) + (
        B.unsqueeze(-1) * D * (K @ K.transpose(-1, -2))
    ).masked_fill(~lower, 0)
    UW = _UnitTriSolve.apply(L, torch.cat((B.unsqueeze(-1) * V, (B * prefix).unsqueeze(-1) * K), -1))
    U, W = UW.split((dv, dk), -1)
    intra = ((Q @ K.transpose(-1, -2)) * D).masked_fill(~causal, 0)
    Qp = prefix.unsqueeze(-1) * Q
    Kd = K * D[..., -1, :, None]
    last = prefix[..., -1]
    if _HAS_TRITON and q.is_cuda and max(chunk, dv, dk) <= 128:
        S0, E, s = _TritonStateScan.apply(U, W, Kd, last, s)
    else:
        starts, es = [], []
        for i in range(c):
            starts.append(s)
            e = U[:, :, i] - W[:, :, i] @ s.transpose(-1, -2)
            es.append(e)
            s = last[:, :, i, None, None] * s + e.transpose(-1, -2) @ Kd[:, :, i]
        S0 = torch.stack(starts, 2)
        E = torch.stack(es, 2)
    Y = Qp @ S0.transpose(-1, -2) + intra @ E
    return Y.reshape(bsz, h, c * chunk, dv)[:, :, :t], s


def _chunked_fla(q, k, v, a, b, s, io_dtype=None):
    """Flash Linear Attention chunk_gated_delta_rule wrapper preserving exact RiNA R1-R6 semantics."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    # RiNA uses [B, H, T, D] and state [B, H, Dv, Dk] with scale=1.0 (q/k already L2-normalized).
    # FLA uses [B, T, H, D] and state [B, H, Dk, Dv].
    qkv_dt = q.dtype if io_dtype is None else io_dtype
    q_t = q.to(qkv_dt).transpose(1, 2).contiguous()
    k_t = k.to(qkv_dt).transpose(1, 2).contiguous()
    v_t = v.to(qkv_dt).transpose(1, 2).contiguous()
    # Clamp alpha away from exact 0 so log(alpha) stays finite (-46.05 => exp(-46.05) = 1e-20 ~ 0).
    g_t = torch.log(a.clamp_min(1e-20)).transpose(1, 2).contiguous()
    beta_t = b.transpose(1, 2).contiguous()
    s_in = s.transpose(-1, -2).contiguous()
    out, final_state = chunk_gated_delta_rule(
        q_t,
        k_t,
        v_t,
        g_t,
        beta_t,
        scale=1.0,
        initial_state=s_in,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
    )
    return out.float().transpose(1, 2).contiguous(), final_state.float().transpose(-1, -2).contiguous()


def gated_delta(q, k, v, alpha, beta, state, reset=None, valid=None, backend="chunk", chunk_size=64, *, io_dtype=None):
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
        if backend == "chunk_wy":
            return _chunked_wy(q, k, v, a, b, state, chunk_size)
        if backend == "triton_wy":
            return _chunked_triton_wy(q, k, v, a, b, state, chunk_size)
        if backend == "fla":
            return _chunked_fla(q, k, v, a, b, state, io_dtype=io_dtype)
        return _chunked(q, k, v, a, b, state, chunk_size)
