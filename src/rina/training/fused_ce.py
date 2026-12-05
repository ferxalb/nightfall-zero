"""Exact chunked cross-entropy for the tied 8192-way head, without full [B*T, V] FP32 logits.

``foundation_loss`` receives logits [B, T, V] (FP32 at F1: 64 x 512 x 8192 x 4 B = 1 GiB per step, plus the softmax
and its gradient of the same size). Here the head is fused with the loss: rows of the final hidden state are processed
``chunk_rows`` at a time, ``logits_c = h_c W^T`` (FP32 by default, the precision of research/architecture.md §5), and
the per-row log-sum-exp, target logit and loss sum are reduced inside the chunk. When a gradient is needed it is
formed in the same pass (``dlogits_c = softmax_c - onehot_c`` on supervised rows, then ``dh_c = dlogits_c W`` and
``dW += dlogits_c^T h_c``), so the head GEMM is never recomputed and only one [chunk_rows, V] block lives at a time.

Exact algebra, NOT an approximation: every vocabulary entry of every supervised row enters the softmax and the
gradient (no filtering, no sampling, no truncation; unlike Cut Cross-Entropy's thresholded backward). Only the FP32
summation order differs from ``foundation_loss(impl="ignore_index")``. tests/unit/test_fused_ce.py proves agreement in
FP64 (1e-12) and FP32 on values and gradients, on padding, resets and chunk sizes that do not divide the row count.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from rina.architecture.foundation import foundation_loss, target_mask

IGNORE_INDEX = -100
DEFAULT_CHUNK_ROWS = 4096  # 4096 x 8192 x 4 B = 128 MiB of FP32 logits per chunk


def _dtypes(h, w, matmul_dtype):
    """(accumulation dtype: FP32 or wider, head GEMM input dtype: ``matmul_dtype`` or the accumulation dtype)."""
    acc = torch.promote_types(torch.promote_types(h.dtype, w.dtype), torch.float32)
    return acc, (acc if matmul_dtype is None else matmul_dtype)


def _chunk_loss(h, wm, t, acc, mm):
    """Loss sum of one chunk (``wm``: the weight already in GEMM dtype ``mm``), and what its gradient needs."""
    logits = (h.to(mm) @ wm.T).to(acc)
    keep = t != IGNORE_INDEX
    safe = torch.where(keep, t, torch.zeros_like(t))
    lse = torch.logsumexp(logits, -1)
    tgt = logits.gather(1, safe[:, None])[:, 0]
    return torch.where(keep, lse - tgt, torch.zeros_like(lse)).sum(), logits, lse, keep, safe


class _LinearCrossEntropy(torch.autograd.Function):
    """sum over supervised rows of CE(h W^T, target); gradients formed during the forward pass (no recompute)."""

    @staticmethod
    def forward(ctx, h, w, targets, chunk_rows: int, matmul_dtype):
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        acc, mm = _dtypes(h, w, matmul_dtype)
        total = torch.zeros((), dtype=acc, device=h.device)
        gh = torch.zeros(h.shape, dtype=acc, device=h.device) if need_h else None
        gw = torch.zeros(w.shape, dtype=acc, device=w.device) if need_w else None
        wm = w.to(mm)  # one cast per call (no copy when the dtype already matches)
        for s in range(0, h.shape[0], chunk_rows):
            hc, tc = h[s : s + chunk_rows], targets[s : s + chunk_rows]
            part, logits, lse, keep, safe = _chunk_loss(hc, wm, tc, acc, mm)
            total = total + part
            if need_h or need_w:
                g = torch.exp(logits - lse[:, None])  # softmax in the accumulation dtype
                g.scatter_add_(1, safe[:, None], torch.full_like(lse, -1.0)[:, None])
                gm = (g * keep[:, None]).to(mm)
                if need_h:
                    gh[s : s + chunk_rows] = (gm @ wm).to(acc)
                if need_w:
                    gw += (gm.T @ hc.to(mm)).to(acc)
            del logits
        ctx.save_for_backward(*(x for x in (gh, gw) if x is not None))
        ctx.has = (need_h, need_w)
        ctx.dtypes = (h.dtype, w.dtype)
        return total

    @staticmethod
    def backward(ctx, grad):
        saved = list(ctx.saved_tensors)
        gh = saved.pop(0) * grad if ctx.has[0] else None
        gw = saved.pop(0) * grad if ctx.has[1] else None
        return (
            None if gh is None else gh.to(ctx.dtypes[0]),
            None if gw is None else gw.to(ctx.dtypes[1]),
            None,
            None,
            None,
        )


def chunked_linear_cross_entropy(hidden, weight, targets, chunk_rows: int = DEFAULT_CHUNK_ROWS, matmul_dtype=None):
    """Sum of next-token CE of ``hidden @ weight.T`` over rows whose target != IGNORE_INDEX. hidden [N, d],
    weight [V, d], targets [N] int64. ``matmul_dtype``: head GEMM input dtype; None = FP32 or wider (canonical);
    BF16 only for the labelled BF16-head measurement arm. Log-sum-exp, softmax, CE and gradient accumulation are
    always FP32 or wider."""
    if hidden.ndim != 2 or weight.ndim != 2 or hidden.shape[1] != weight.shape[1] or targets.shape != hidden.shape[:1]:
        raise ValueError("hidden [N,d], weight [V,d], targets [N] required")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
        return _LinearCrossEntropy.apply(hidden, weight, targets, chunk_rows, matmul_dtype)
    acc, mm = _dtypes(hidden, weight, matmul_dtype)
    total = torch.zeros((), dtype=acc, device=hidden.device)
    wm = weight.to(mm)
    for s in range(0, hidden.shape[0], chunk_rows):
        total = total + _chunk_loss(hidden[s : s + chunk_rows], wm, targets[s : s + chunk_rows], acc, mm)[0]
    return total


def foundation_loss_chunked(
    hidden,
    weight,
    balance,
    ids,
    valid=None,
    reset=None,
    balance_coef=0.01,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    matmul_dtype=None,
):
    """Same objective as ``foundation_loss(F.linear(hidden, weight), balance, ids, valid, reset, impl=...)``.

    hidden [B, T, d] is the final-norm output (:class:`HiddenFoundation`), weight the tied
    embedding [V, d]. Returns (total, ce)."""
    mask = target_mask(ids, valid, reset)
    count = mask.sum()
    targets = torch.full_like(ids, IGNORE_INDEX)
    targets[:, :-1] = torch.where(mask, ids[:, 1:], IGNORE_INDEX)
    total_ce = chunked_linear_cross_entropy(
        hidden.reshape(-1, hidden.shape[-1]), weight, targets.reshape(-1), chunk_rows, matmul_dtype
    )
    ce = total_ce / count.clamp(min=1)
    return ce + balance_coef * balance, ce


LOSS_BACKENDS = ("ignore_index", "chunked", "liger", "cce")
_LIGER_FN = None


def _get_liger_loss():
    global _LIGER_FN
    if _LIGER_FN is None:
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

        _LIGER_FN = LigerFusedLinearCrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="sum")
    return _LIGER_FN


def foundation_loss_fused(
    hidden,
    weight,
    balance,
    ids,
    valid=None,
    reset=None,
    balance_coef=0.01,
    backend: str = "chunked",
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    matmul_dtype=None,
):
    """Exact R5 objective from final-norm ``hidden [B, T, d]`` and tied ``weight [V, d]``.

    Supports ``ignore_index``, ``chunked``, ``liger``, and ``cce`` (exact backward, ``filter_eps=None``).
    Softmax/CE reduction stays FP32; ``matmul_dtype`` controls the head GEMM input dtype when not None.
    """
    if backend not in LOSS_BACKENDS:
        raise ValueError(f"backend must be one of {LOSS_BACKENDS}")
    if backend == "chunked":
        return foundation_loss_chunked(
            hidden,
            weight,
            balance,
            ids,
            valid,
            reset,
            balance_coef=balance_coef,
            chunk_rows=chunk_rows,
            matmul_dtype=matmul_dtype,
        )
    if backend == "ignore_index":
        mm = matmul_dtype
        h_in = hidden.float() if mm is None else hidden.to(mm)
        w_in = weight.float() if mm is None else weight.to(mm)
        logits = F.linear(h_in, w_in)
        return foundation_loss(logits, balance, ids, valid, reset, balance_coef=balance_coef, impl="ignore_index")

    mask = target_mask(ids, valid, reset)
    count = mask.sum()
    targets = torch.full_like(ids, IGNORE_INDEX)
    targets[:, :-1] = torch.where(mask, ids[:, 1:], IGNORE_INDEX)
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = targets.reshape(-1)
    mm = (
        torch.promote_types(torch.promote_types(hidden.dtype, weight.dtype), torch.float32)
        if matmul_dtype is None
        else matmul_dtype
    )
    h_in = flat_h.to(mm)
    w_in = weight.to(mm)
    if backend == "liger":
        total_ce = _get_liger_loss()(w_in, h_in, flat_t)
    else:
        from cut_cross_entropy import linear_cross_entropy

        total_ce = linear_cross_entropy(h_in, w_in, flat_t, ignore_index=IGNORE_INDEX, reduction="sum", filter_eps=None)
    ce = total_ce.float() / count.clamp(min=1)
    return ce + balance_coef * balance, ce


class _EmptyHeadEmbedding(nn.Module):
    """The real embedding for the input lookup; ``weight`` is a [0, d] view, so Foundation's tied head
    ``F.linear(final_norm(h), embedding.weight)`` becomes an empty GEMM ([B, T, 0], no FLOPs, no gradient)."""

    def __init__(self, embedding):
        super().__init__()
        self.inner = embedding

    @property
    def weight(self):
        return self.inner.weight[:0]

    def forward(self, ids):
        return self.inner(ids)


class _CaptureNorm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.inner = norm
        self.out = None

    def forward(self, x):
        self.out = self.inner(x)
        return self.out


class HiddenFoundation(nn.Module):
    """Runs a ``Foundation`` unchanged up to its final norm and returns that output [B, T, d] in place of the logits.

    Non-invasive (``Foundation`` itself is not edited: its source is bound by earlier authorizations): the wrapped
    model's embedding and final norm are replaced by thin delegating modules, the parameters are the same tensors,
    and :attr:`head_weight` is the tied embedding. State-dict keys of the wrapped model change (``embedding.inner.``,
    ``final_norm.inner.``): measurement use on throwaway models only; :meth:`unwrap` restores the original modules.
    """

    def __init__(self, model):
        super().__init__()
        model.embedding = _EmptyHeadEmbedding(model.embedding)
        model.final_norm = _CaptureNorm(model.final_norm)
        self.model = model
        self.cfg = model.cfg

    @property
    def head_weight(self):
        return self.model.embedding.inner.weight

    def forward(self, ids, state=None, reset=None, valid=None):
        empty, state, balance, load = self.model(ids, state, reset, valid)
        hidden, self.model.final_norm.out = self.model.final_norm.out, None
        if empty.shape[-1] != 0:
            raise RuntimeError("the tied head was not bypassed")
        return hidden, state, balance, load

    def unwrap(self):
        m = self.model
        m.embedding, m.final_norm = m.embedding.inner, m.final_norm.inner
        return m
