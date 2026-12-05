"""Expert dispatch backends for the Foundation's top-1 dropless MoE (one semantics, three implementations).

``loop``       — the original per-expert Python loop (``nonzero`` + ``index_copy``). Numerical oracle; unchanged.
``loop_fused`` — the same loop, rows and order (OPT-05): per routed expert two fused projections instead of five,
                 built lazily from that expert's own parameters (no weight replication; an expert with no routed
                 token is never put in the graph, so its gradients stay ``None`` exactly as in the oracle).
``grouped``    — block-padded grouped dispatch with fused projections. No host synchronisation: every shape is a
                 static function of the number of tokens, so it never calls ``nonzero``/``item``/``bincount``.
                 Two opt-in refinements (OPT-05; defaults reproduce the A100-validated OPT-02 path exactly):
                 ``select="index"`` copies each block's weights by index instead of a one-hot matmul (same values bit
                 for bit; the backward stays the deterministic one-hot matmul, see :class:`_SelectRows`), and
                 ``layout="v2"`` (rank from ONE 1-D scan instead of a column scan of an [N,E] one-hot; tokens
                 scattered to their unique slot with ``index_copy`` instead of gathered through a heavily repeated
                 "empty" index; output read with ``index_select``; tight static block bound).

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

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

EXPERT_BACKENDS = ("loop", "loop_fused", "grouped", "grouped_mm")


@dataclass(frozen=True)
class ExpertPlan:
    """Three nested expert sets (F4-00-R, research/f4/growth-integrity/ROOT-CAUSE.md):

    * registered — every expert in ``model.experts`` (parameters, checkpoints, ``load`` columns);
    * routable   — router offset finite: the router GEMM, softmax, argmax and balance statistic run over these ONLY;
    * executable — routable plus the branch children their hard gates can reach (``branch_route``): the only experts
      the dispatch stacks or visits.

    An inert expert (offset ``-inf``, not a reachable child) is in none of the computed shapes, so growing one leaves
    the computational plan (GEMM shapes, kernel choice, accumulation order, block bound) of the ungrown model
    unchanged, bit for bit, on any BLAS. ``*_prefix`` marks the common case where a set is ``range(k)``: the router
    then reads the view ``W[:k]`` and no index remapping is done at all.
    """

    registered: int
    routable: tuple[int, ...]
    executable: tuple[int, ...]
    routable_prefix: bool
    executable_prefix: bool
    routable_index: torch.Tensor | None  # [k] global ids (None when prefix)
    inert_index: torch.Tensor | None  # [E-k] global ids of non-routable experts (None when all routable)
    column_order: torch.Tensor | None  # [E] position of each global column in cat(routable, inert) (None when prefix)
    executable_position: torch.Tensor | None  # [E] global -> executable-local (-1 elsewhere; None when prefix)
    routable_offset: torch.Tensor | None  # [k] offsets of routable experts; None when absent or all exactly zero

    @property
    def all_routable(self) -> bool:
        return len(self.routable) == self.registered


def build_expert_plan(registered: int, router_offset, branch_child, branch_depth: int, device) -> ExpertPlan:
    """Derive the sets from the structural tensors. Host reads happen here only (once per topology change)."""
    if router_offset is None:
        routable = tuple(range(registered))
        offsets = None
    else:
        values = router_offset.tolist()
        if len(values) != registered:
            raise ValueError(f"router_offset covers {len(values)} experts, model has {registered}")
        if any(math.isnan(v) or v == math.inf for v in values):
            raise ValueError("router_offset must be finite or -inf (NaN/+inf would poison the softmax)")
        routable = tuple(i for i, v in enumerate(values) if v != -math.inf)
        offsets = [values[i] for i in routable]
    if not routable:
        raise ValueError("no routable expert (every router offset is -inf)")
    reach = set(routable)
    if branch_child is not None:
        child = branch_child.tolist()
        frontier = set(routable)
        for _ in range(branch_depth):  # branch_route descends at most branch_depth levels
            frontier = {child[e] for e in frontier if child[e] >= 0} - reach
            reach |= frontier
    executable = tuple(sorted(reach))
    routable_prefix = routable == tuple(range(len(routable)))
    executable_prefix = executable == tuple(range(len(executable)))
    inert = tuple(i for i in range(registered) if i not in set(routable))

    def ids(xs):
        return torch.tensor(xs, dtype=torch.long, device=device)

    column_order = None
    if not routable_prefix:
        order = [0] * registered
        for pos, e in enumerate((*routable, *inert)):
            order[e] = pos
        column_order = ids(order)
    position = None
    if not executable_prefix:
        pos = [-1] * registered
        for i, e in enumerate(executable):
            pos[e] = i
        position = ids(pos)
    routable_offset = None
    if offsets is not None and any(v != 0.0 for v in offsets):
        routable_offset = (
            router_offset.index_select(0, ids(routable)) if not routable_prefix else router_offset[: len(routable)]
        )
    return ExpertPlan(
        registered=registered,
        routable=routable,
        executable=executable,
        routable_prefix=routable_prefix,
        executable_prefix=executable_prefix,
        routable_index=None if routable_prefix else ids(routable),
        inert_index=ids(inert) if inert else None,
        column_order=column_order,
        executable_position=position,
        routable_offset=routable_offset,
    )


GROUPED_SELECTS = ("onehot", "index")
GROUPED_LAYOUTS = ("v1", "v2")


def block_size(n_tokens: int, experts: int, blocks_per_expert: int = 8) -> int:
    """Static block size: a power of two near N / (blocks_per_expert * E), clamped to [16, 4096].

    Padding waste is at most E*(M-1) rows (<= ~1/blocks_per_expert of N); block count <= ceil(N/M) + E.
    """
    target = max(1, -(-n_tokens // (blocks_per_expert * experts)))
    m = 1 << (target - 1).bit_length()
    return int(min(max(m, 16), 4096))


def block_bound(n_tokens: int, experts: int, block: int, layout: str = "v1") -> int:
    """Static number of M-row blocks that holds ANY top-1 routing of ``n_tokens`` without dropping a token.

    v1: ceil(N/M) + E.  v2 (tight): floor((N + k(M-1)) / M) with k = min(E, N) non-empty experts, because
    Σ_e ceil(c_e/M) <= Σ_{c_e>0} (c_e + M - 1)/M = (N + k(M-1))/M for Σ c_e = N and the left side is an integer.
    Never larger than v1; attained by some routing (tests/unit/test_opt05_dispatch.py, exhaustive small cases).
    """
    if layout == "v2":
        return (n_tokens + min(experts, n_tokens) * (block - 1)) // block
    return -(-n_tokens // block) + experts


def segment_bounds(segments) -> list[tuple[int, int]]:
    """Rank segment boundaries (r0, r1, ..., R) -> [(0, r0), (r0, r1), ...]."""
    lows = (0, *segments[:-1])
    return list(zip(lows, segments, strict=True))


def _segments(experts) -> tuple[int, ...] | None:
    segs = {getattr(e, "rank_segments", None) for e in experts}
    if len(segs) != 1:
        raise ValueError(f"experts disagree on rank segments: {segs}")
    return segs.pop()


def _base_rank(e) -> int:
    segs = getattr(e, "rank_segments", None)
    return e.plastic_a.weight.shape[0] if segs is None else segs[0]


def fused_expert_weights(expert):
    """One expert's own fused weights over its ORIGINAL rank segment: W1 [2*hidden + r0, d] = [gate; up; A0],
    W2 [d, hidden + r0] = [down | B0]. (r0 = the whole rank for a never-grown expert.)"""
    r0 = _base_rank(expert)
    a, b = expert.plastic_a.weight, expert.plastic_b.weight
    w1 = torch.cat((expert.gate.weight, expert.up.weight, a if r0 == a.shape[0] else a[:r0]), 0)
    w2 = torch.cat((expert.down.weight, b if r0 == b.shape[1] else b[:, :r0]), 1)
    return w1, w2


def plastic_extras(expert) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Grown rank segments of one expert: [(A_s [w, d], B_s [d, w])], empty for a never-grown expert."""
    segs = getattr(expert, "rank_segments", None)
    if segs is None:
        return []
    a, b = expert.plastic_a.weight, expert.plastic_b.weight
    return [(a[lo:hi], b[:, lo:hi].contiguous()) for lo, hi in segment_bounds(segs)[1:]]


def stacked_expert_weights(experts):
    """W1 [E, 2*hidden + r0, d] = [gate; up; A0], W2 [E, d, hidden + r0] = [down | B0], from the live parameters.
    r0 is the original rank segment (the whole rank unless grown); grown segments: :func:`stacked_plastic_extras`."""
    _segments(experts)
    w1, w2 = zip(*(fused_expert_weights(e) for e in experts), strict=True)
    return torch.stack(w1), torch.stack(w2)


def stacked_plastic_extras(experts) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per grown rank segment: (A_s [E, w, d], B_s [E, d, w]). Empty if the experts were never rank-grown."""
    if _segments(experts) is None:
        return []
    per = [plastic_extras(e) for e in experts]
    return [(torch.stack([p[s][0] for p in per]), torch.stack([p[s][1] for p in per])) for s in range(len(per[0]))]


def _add_extras(out, blocks, extra, block_expert, select):
    """out [NB, M, d] += sum_s B_s (A_s z) per block, in segment order (exactly +0 for a segment whose B_s is zero)."""
    for a_s, b_s in extra:
        ba = _select_block_weights(a_s, block_expert, select)
        bb = _select_block_weights(b_s, block_expert, select)
        out = out + torch.bmm(torch.bmm(blocks, ba.transpose(1, 2)), bb.transpose(1, 2))
    return out


def route_onehot(index: torch.Tensor, experts: int, dtype=torch.float32) -> torch.Tensor:
    """One-hot via comparison (``F.one_hot`` validates its input on the host, i.e. synchronises on CUDA)."""
    return (index[:, None] == torch.arange(experts, device=index.device)).to(dtype)


class _SelectRows(torch.autograd.Function):
    """``w[idx]`` for a stacked weight ``w`` [E, ...] and a block->expert map ``idx`` [NB] with repeated entries.

    Forward is an index copy (bit-identical to the one-hot matmul ``onehot(idx) @ w``: 1*w + 0*others is exact for
    finite weights). Backward is that matmul's own backward, ``onehot(idx)^T @ grad``: a fixed-order GEMM, so the
    accumulation over the repeated indices is deterministic (``index_select``'s native backward would use
    ``index_add_``, i.e. float atomics in a run-dependent order on CUDA).
    """

    @staticmethod
    def forward(ctx, w, idx):
        ctx.save_for_backward(idx)
        ctx.experts = w.shape[0]
        return w.index_select(0, idx)

    @staticmethod
    def backward(ctx, grad):
        (idx,) = ctx.saved_tensors
        sel = route_onehot(idx, ctx.experts, grad.dtype)  # [NB, E]
        gw = sel.transpose(0, 1) @ grad.reshape(grad.shape[0], -1)
        return gw.view(ctx.experts, *grad.shape[1:]), None


def _select_block_weights(w, block_expert, select: str):
    e_count = w.shape[0]
    if select == "index":
        return _SelectRows.apply(w, block_expert)
    sel = route_onehot(block_expert, e_count, w.dtype)  # [NB, E]; trailing unused blocks read zero inputs
    return (sel @ w.reshape(e_count, -1)).view(block_expert.shape[0], *w.shape[1:])


def _slots_v2(index, e_count: int, m: int):
    """Slot of every token and the per-expert padded counts, from one 1-D inclusive scan (no column scan).

    flat[e*N + i] = [index_i == e]; its inclusive cumulative sum at (e_i, i) is
    (tokens of experts < e_i) + (tokens j <= i of expert e_i), so rank_i = cum[e_i*N + i] - before[e_i] - 1.
    Integer arithmetic: exact.
    """
    n = index.shape[0]
    experts = torch.arange(e_count, device=index.device)
    flat = (experts[:, None] == index[None, :]).reshape(-1).to(torch.int64)
    cum = flat.cumsum(0)  # [E*N], ONE 1-D scan
    through = cum.view(e_count, n)[:, -1]  # tokens of experts <= e
    counts = torch.diff(through, prepend=through.new_zeros(1))
    before = through - counts
    rank = cum[index * n + torch.arange(n, device=index.device)] - before[index] - 1
    padded = (counts + m - 1) // m * m
    start = torch.cumsum(padded, 0) - padded  # exclusive cumulative sum
    return start[index] + rank, padded


def grouped_expert_update(
    z,
    index,
    weight,
    valid,
    w1,
    w2,
    hidden: int,
    block: int | None = None,
    select: str = "onehot",
    layout: str = "v1",
    blocks_per_expert: int = 8,
    extra=(),
):
    """Top-1 dropless expert output ``weight * F_index(z)`` (zero where ``~valid``). z [N,d]; index/weight/valid [N].

    w1, w2 from :func:`stacked_expert_weights`. No host synchronisation. ``select``/``layout``/``blocks_per_expert``
    are performance-only (module docstring); defaults reproduce the A100-validated OPT-02 path. ``extra``: grown rank
    segments from :func:`stacked_plastic_extras`, added after the original fused GEMM (never widen its reduction).
    """
    if select not in GROUPED_SELECTS or layout not in GROUPED_LAYOUTS:
        raise ValueError(f"select must be one of {GROUPED_SELECTS} and layout one of {GROUPED_LAYOUTS}")
    n, d = z.shape
    e_count = w1.shape[0]
    m = block if block is not None else block_size(n, e_count, blocks_per_expert)
    nb = block_bound(n, e_count, m, layout)
    if layout == "v2":
        slot, padded = _slots_v2(index, e_count, m)
        # unique slots: a scatter in, a gather out; neither direction accumulates over repeated indices
        blocks = z.new_zeros(nb * m, d).index_copy(0, slot, z).view(nb, m, d)
        block_end = torch.cumsum(padded, 0) // m
        block_expert = (torch.arange(nb, device=z.device)[:, None] >= block_end[None, :]).sum(1)
        block_expert = block_expert.clamp(max=e_count - 1)
        bw1 = _select_block_weights(w1, block_expert, select)
        bw2 = _select_block_weights(w2, block_expert, select)
        gua = torch.bmm(blocks, bw1.transpose(1, 2))
        g, u, a = gua.split((hidden, hidden, gua.shape[-1] - 2 * hidden), -1)
        out = torch.bmm(torch.cat((F.silu(g) * u, a), -1), bw2.transpose(1, 2))
        out = _add_extras(out, blocks, extra, block_expert, select).reshape(nb * m, d)
        values = out.index_select(0, slot) * weight[:, None].to(z.dtype)
        return torch.where(valid[:, None], values, torch.zeros_like(values))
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
    bw1 = _select_block_weights(w1, block_expert, select)
    bw2 = _select_block_weights(w2, block_expert, select)
    gua = torch.bmm(blocks, bw1.transpose(1, 2))  # [NB, M, 2*hidden + r]
    g, u, a = gua.split((hidden, hidden, gua.shape[-1] - 2 * hidden), -1)
    out = torch.bmm(torch.cat((F.silu(g) * u, a), -1), bw2.transpose(1, 2))
    out = _add_extras(out, blocks, extra, block_expert, select).reshape(nb * m, d)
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


def loop_fused_expert_update(z, index, weight, valid, experts, hidden: int, cache: dict | None = None):
    """The oracle loop (same rows, same order, same ``nonzero``/``index_copy``) with two fused projections per routed
    expert. ``cache`` (one dict per forward call) shares an expert's fused weights between loops; it is filled only
    for experts that receive rows, so an unrouted expert never enters the graph (its ``grad`` stays ``None``)."""
    cache = {} if cache is None else cache
    update = torch.zeros_like(z)
    for i, expert in enumerate(experts):
        rows = ((index == i) & valid).nonzero(as_tuple=True)[0]
        if rows.numel():
            if i not in cache:
                cache[i] = (*fused_expert_weights(expert), plastic_extras(expert))
            w1, w2, extras = cache[i]
            zr = z[rows]
            g, u, a = F.linear(zr, w1).split((hidden, hidden, w1.shape[0] - 2 * hidden), -1)
            out = F.linear(torch.cat((F.silu(g) * u, a), -1), w2)
            for a_s, b_s in extras:  # grown rank segments, after the original GEMM (F4-00-R)
                out = out + F.linear(F.linear(zr, a_s), b_s)
            values = out * weight[rows, None].to(z.dtype)
            update = update.index_copy(0, rows, values.to(z.dtype))
    return update


def _perm_by_expert(index: torch.Tensor, e_count: int):
    """Sync-free token permutation grouped by expert id; returns (order, inv_order, offs int32[E])."""
    n = index.shape[0]
    idx_i32 = index.to(torch.int32)
    order = torch.argsort(idx_i32)
    inv_order = torch.empty_like(order)
    inv_order.scatter_(0, order, torch.arange(n, device=index.device, dtype=order.dtype))
    counts = torch.zeros(e_count, dtype=torch.int32, device=index.device)
    counts.scatter_add_(0, index, torch.ones(n, dtype=torch.int32, device=index.device))
    offs = counts.cumsum(0, dtype=torch.int32)
    return order, inv_order, offs


def grouped_mm_expert_update(z, index, weight, valid, w1, w2, hidden: int, extra=()):
    """Top-1 dropless expert output using native ``F.grouped_mm`` without padding blocks or host syncs.

    Falls back to slice-wise matmul on CPU or when ``F.grouped_mm`` is unavailable for the tensor dtype/device.
    """
    n = z.shape[0]
    e_count = w1.shape[0]
    if n == 0:
        return torch.zeros_like(z)
    order, inv_order, offs = _perm_by_expert(index, e_count)
    z_sorted = z.index_select(0, order)
    w1_m = w1.to(z.dtype)
    w2_m = w2.to(z.dtype)
    use_native = z.is_cuda and hasattr(F, "grouped_mm") and z.dtype in (torch.bfloat16, torch.float16)
    if use_native:
        gua = F.grouped_mm(z_sorted, w1_m.transpose(1, 2), offs=offs)
        g, u, a = gua.split((hidden, hidden, gua.shape[-1] - 2 * hidden), -1)
        mid = torch.cat((F.silu(g) * u, a), -1)
        out_sorted = F.grouped_mm(mid, w2_m.transpose(1, 2), offs=offs)
        for a_s, b_s in extra:
            ha = F.grouped_mm(z_sorted, a_s.to(z.dtype).transpose(1, 2), offs=offs)
            out_sorted = out_sorted + F.grouped_mm(ha, b_s.to(z.dtype).transpose(1, 2), offs=offs)
    else:
        ends = offs.tolist()
        starts = [0, *ends[:-1]]
        chunks = []
        for i, (s, e) in enumerate(zip(starts, ends, strict=True)):
            if s == e:
                continue
            zs = z_sorted[s:e]
            gua = F.linear(zs, w1_m[i])
            g, u, a = gua.split((hidden, hidden, gua.shape[-1] - 2 * hidden), -1)
            out_e = F.linear(torch.cat((F.silu(g) * u, a), -1), w2_m[i])
            for a_s, b_s in extra:
                out_e = out_e + F.linear(F.linear(zs, a_s[i].to(z.dtype)), b_s[i].to(z.dtype))
            chunks.append(out_e)
        out_sorted = torch.cat(chunks, 0) if chunks else torch.zeros_like(z_sorted)
    values = out_sorted.index_select(0, inv_order) * weight[:, None].to(z.dtype)
    return torch.where(valid[:, None], values, torch.zeros_like(values))
