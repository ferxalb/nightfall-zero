"""Expert dispatch backends for the Foundation's top-1 dropless MoE (one semantics, two implementations).

``loop``    — the original per-expert Python loop (``nonzero`` + ``index_copy``). Numerical oracle; unchanged.
``grouped`` — block-padded grouped dispatch with fused projections. No host synchronisation: every shape is a static
              function of the number of tokens, so it never calls ``nonzero``/``item``/``bincount``/``one_hot``.

Grouped algorithm (all on device, per loop):
  1. slot assignment: token i (routed to expert e_i) gets slot ``start[e_i] + rank_i`` where ``rank_i`` is its order
     among tokens of expert e_i (cumulative sum of the one-hot, no sort) and ``start`` is the exclusive cumulative sum
     of per-expert counts rounded *up* to a multiple of the block size M. Every expert's rows therefore occupy whole
     M-row blocks; the block count is bounded statically by ``ceil(N/M) + E`` (dropless for any routing).
  2. gather tokens into ``[NB, M, d]`` (empty slots read an appended zero row), select each block's expert weights
     with a one-hot matmul (exact copy; its backward is a deterministic matmul instead of an atomic scatter-add),
     run two batched matmuls, gather each token's output row back and scale by the selected probability.
  3. fused projections (exact algebra, real arithmetic):
         [g; u; a] = [W_gate; W_up; A] z ,   F(z) = [W_down | B] [SiLU(g) * u ; a]
                   = W_down (SiLU(W_gate z) * W_up z) + B A z .
     The concatenated weights are built once per forward call from the experts' own parameters (shared by both
     loops); the parameters themselves, their names, checkpoints and gradients stay per expert, stable/plastic.

Invalid (padding) tokens are computed and then masked to exactly zero output, so they contribute nothing to the
residual stream or to any gradient (R4). Only rounding differs from the oracle (different FP32 summation order).
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

EXPERT_BACKENDS = ("loop", "grouped")


def block_size(n_tokens: int, experts: int, blocks_per_expert: int = 8) -> int:
    """Static block size: a power of two near N / (blocks_per_expert * E), clamped to [16, 4096].

    Padding waste is at most E*(M-1) rows (<= ~1/blocks_per_expert of N); block count <= ceil(N/M) + E.
    """
    target = max(1, -(-n_tokens // (blocks_per_expert * experts)))
    m = 1 << (target - 1).bit_length()
    return int(min(max(m, 16), 4096))


def stacked_expert_weights(experts):
    """W1 [E, 2*hidden + r, d] = [gate; up; A], W2 [E, d, hidden + r] = [down | B]. Built from the live parameters."""
    w1 = torch.stack([torch.cat((e.gate.weight, e.up.weight, e.plastic_a.weight), 0) for e in experts])
    w2 = torch.stack([torch.cat((e.down.weight, e.plastic_b.weight), 1) for e in experts])
    return w1, w2


def route_onehot(index: torch.Tensor, experts: int, dtype=torch.float32) -> torch.Tensor:
    """One-hot via comparison (``F.one_hot`` validates its input on the host, i.e. synchronises on CUDA)."""
    return (index[:, None] == torch.arange(experts, device=index.device)).to(dtype)


def grouped_expert_update(z, index, weight, valid, w1, w2, hidden: int, block: int | None = None):
    """Top-1 dropless expert output ``weight * F_index(z)`` (zero where ``~valid``). z [N,d]; index/weight/valid [N].

    w1, w2 from :func:`stacked_expert_weights`. No host synchronisation.
    """
    n, d = z.shape
    e_count = w1.shape[0]
    m = block if block is not None else block_size(n, e_count)
    nb = -(-n // m) + e_count  # static bound on the number of blocks (each expert wastes < 1 block)
    onehot = route_onehot(index, e_count, torch.int64)  # [N, E]
    counts = onehot.sum(0)  # [E]
    rank = (onehot.cumsum(0) * onehot).sum(1) - 1  # order of each token within its expert, stable
    padded = (counts + m - 1) // m * m
    start = torch.cumsum(padded, 0) - padded  # exclusive cumulative sum
    slot = start[index] + rank  # [N], unique per token
    src = torch.full((nb * m,), n, dtype=torch.int64, device=z.device)
    src = src.scatter(0, slot, torch.arange(n, device=z.device))  # empty slots keep n -> the appended zero row
    blocks = torch.cat((z, z.new_zeros(1, d)), 0)[src].view(nb, m, d)
    block_end = torch.cumsum(padded, 0) // m  # [E] block index where each expert's range ends
    block_expert = (torch.arange(nb, device=z.device)[:, None] >= block_end[None, :]).sum(1).clamp(max=e_count - 1)
    sel = route_onehot(block_expert, e_count, w1.dtype)  # [NB, E]; trailing unused blocks read zero inputs
    bw1 = (sel @ w1.reshape(e_count, -1)).view(nb, *w1.shape[1:])
    bw2 = (sel @ w2.reshape(e_count, -1)).view(nb, *w2.shape[1:])
    gua = torch.bmm(blocks, bw1.transpose(1, 2))  # [NB, M, 2*hidden + r]
    g, u, a = gua.split((hidden, hidden, gua.shape[-1] - 2 * hidden), -1)
    out = torch.bmm(torch.cat((F.silu(g) * u, a), -1), bw2.transpose(1, 2)).reshape(nb * m, d)
    values = out[slot] * weight[:, None].to(z.dtype)
    return torch.where(valid[:, None], values, torch.zeros_like(values))


def loop_expert_update(z, index, weight, valid, experts):
    """The original oracle: one masked gather/compute/scatter per expert (host-synchronising ``nonzero``)."""
    update = torch.zeros_like(z)
    for i, expert in enumerate(experts):
        rows = ((index == i) & valid).nonzero(as_tuple=True)[0]
        if rows.numel():
            values = expert(z[rows]) * weight[rows, None].to(z.dtype)
            update = update.index_copy(0, rows, values.to(z.dtype))
    return update
