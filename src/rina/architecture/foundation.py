"""Foundation (canonical F1, research/architecture.md). Expert dispatch: `expert_backend` (loop = oracle, loop_fused,
grouped); all backends compute the same function (see dispatch.py). Registered / routable / executable experts:
dispatch.ExpertPlan (F4-00-R: an inert grown expert must not change any computed shape)."""

import torch
from torch import nn
from torch.nn import functional as F

from rina.architecture.config import FoundationConfig
from rina.architecture.dispatch import (
    ExpertPlan,
    build_expert_plan,
    grouped_expert_update,
    grouped_mm_expert_update,
    loop_expert_update,
    loop_fused_expert_update,
    route_onehot,
    segment_bounds,
    stacked_expert_weights,
    stacked_plastic_extras,
)
from rina.architecture.temporal import gated_delta

__all__ = [
    "ExpertActivity",
    "ExpertRouter",
    "Foundation",
    "FoundationConfig",
    "foundation_loss",
    "multiscale_half_lives",
    "release_unrouted_expert_grads",
    "target_mask",
]

HALF_LIFE_MIN, HALF_LIFE_MAX = 8.0, 512.0


def multiscale_half_lives(heads: int) -> list[float]:
    """Per-head retention half-lives, geometric from 8 to 512 tokens (8, 32, 128, 512 for four heads)."""
    if heads == 1:
        return [HALF_LIFE_MIN]
    ratio = HALF_LIFE_MAX / HALF_LIFE_MIN
    return [HALF_LIFE_MIN * ratio ** (i / (heads - 1)) for i in range(heads)]


def fp32_apply(module, x, **kwargs):
    """Run `module` in FP32 even inside torch.autocast (spec section 5: gates and router logits are FP32)."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        return module(x.float(), **kwargs)


class ExpertRouter(nn.Linear):
    """The router: ``nn.Linear(width, experts, bias=False)`` (same parameter, same ``router.weight`` name/checkpoint).

    With a :class:`ExpertPlan` whose experts are not all routable, the logits of the ROUTABLE rows come from a GEMM
    over exactly those rows (the view ``W[:k]`` when they are a prefix), i.e. the same GEMM shape, kernel and FP32
    accumulation order as a model that never had the other rows. A BLAS may pick its kernel (and its reduction
    blocking over ``width``) from the output width, so ``z @ [W; 0].T`` need not equal ``z @ W.T`` bit for bit on the
    shared columns (measured: MKL non-AVX2 path, research/f4/growth-integrity/). The non-routable columns are a second,
    detached GEMM, kept only so forward hooks still observe full-width raw logits ``[N, E]``; they carry no gradient
    and feed nothing back into routing.
    """

    def forward(self, z, plan: ExpertPlan | None = None):
        if plan is None or plan.all_routable:
            return F.linear(z, self.weight)
        w = self.weight
        if plan.routable_prefix:
            k = len(plan.routable)
            routed, rest = F.linear(z, w[:k]), F.linear(z.detach(), w[k:].detach())
            return torch.cat((routed, rest), 1)
        routed = F.linear(z, w.index_select(0, plan.routable_index))
        rest = F.linear(z.detach(), w.detach().index_select(0, plan.inert_index))
        return torch.cat((routed, rest), 1).index_select(1, plan.column_order)


class TemporalCore(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.heads = cfg.heads
        self.dim = cfg.width // cfg.heads
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.gates = nn.Linear(cfg.width, 2 * cfg.heads)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)

    def forward(self, x, state, reset=None, valid=None):
        """x [B,T,d]; state [B,H,Dh,Dh] fp32. Returns (memory [B,T,d], new state)."""
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, self.dim).permute(2, 0, 3, 1, 4).unbind(0)
        q = F.normalize(q.float(), dim=-1, eps=1e-6)
        k = F.normalize(k.float(), dim=-1, eps=1e-6)
        v = v.float()
        alpha, beta = fp32_apply(self.gates, x).sigmoid().reshape(b, t, 2, self.heads).permute(2, 0, 3, 1).unbind(0)
        y, state = gated_delta(
            q,
            k,
            v,
            alpha,
            beta,
            state,
            reset,
            valid,
            backend=self.cfg.temporal_backend,
            chunk_size=self.cfg.chunk_size,
            io_dtype=x.dtype if self.cfg.temporal_backend == "fla" else None,
        )
        return self.out(y.transpose(1, 2).reshape(b, t, d).to(x.dtype)), state


class RinaExpert(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg.width, cfg.hidden, bias=False)
        self.up = nn.Linear(cfg.width, cfg.hidden, bias=False)
        self.down = nn.Linear(cfg.hidden, cfg.width, bias=False)
        self.plastic_a = nn.Linear(cfg.width, cfg.rank, bias=False)
        self.plastic_b = nn.Linear(cfg.rank, cfg.width, bias=False)
        nn.init.zeros_(self.plastic_b.weight)
        # Rank segment boundaries set by growth.grow_rank, e.g. (4, 8): plastic rank columns [0,4) then [4,8). None =
        # one segment. Each segment is its own GEMM pair, added in order after the original one, so a grown segment
        # (B columns exactly zero) adds an exact zero and never changes the original GEMM's reduction length (F4-00-R).
        self.rank_segments: tuple[int, ...] | None = None

    def forward(self, x):
        stable = self.down(F.silu(self.gate(x)) * self.up(x))
        if self.rank_segments is None:
            return stable + self.plastic_b(self.plastic_a(x))
        a, b = self.plastic_a.weight, self.plastic_b.weight
        plastic = None
        for lo, hi in segment_bounds(self.rank_segments):
            part = F.linear(F.linear(x, a[lo:hi]), b[:, lo:hi].contiguous())
            plastic = part if plastic is None else plastic + part
        return stable + plastic


class ExpertActivity:
    """Which experts received >= 1 valid token in any loop of any microbatch of ONE effective optimizer step.

    Accumulates on the device (no host synchronisation per microbatch); :func:`release_unrouted_expert_grads`
    reads it once. Created right after ``zero_grad``, it also snapshots which experts had ``grad is None`` at the
    start of the step, so the release reproduces the oracle under either ``zero_grad`` mode: with
    ``set_to_none=True`` an unrouted expert ends at ``None`` (AdamW skips it: no moment update, no weight decay, no
    step count), with ``set_to_none=False`` it keeps its zero tensor (exactly what the oracle leaves).
    """

    def __init__(self, experts):
        self.experts = experts
        self.grad_was_none = [all(p.grad is None for p in e.parameters()) for e in experts]
        self.active = None

    def add(self, load):
        """Record one forward call's ``load`` ([L,E] or any [..., E] of non-negative per-expert loads)."""
        a = (load.detach() != 0).reshape(-1, load.shape[-1]).any(0)
        self.active = a if self.active is None else self.active | a
        return self


def release_unrouted_expert_grads(experts, activity):
    """Set ``grad = None`` on every parameter of experts with no routed valid token in the step (see Foundation).

    The loop oracle never puts such an expert in the graph, so its gradients are never created and AdamW skips it.
    The grouped backend touches every expert's weights and adds exact zeros instead; this undoes that. One host
    read per optimizer step, outside the dispatch. No-op for experts that received tokens and for the loop backend.
    """
    if isinstance(activity, ExpertActivity):
        if activity.active is None:
            raise ValueError("ExpertActivity has no recorded forward call; add() every microbatch's load")
        active, was_none = activity.active.tolist(), activity.grad_was_none
    else:
        active = (activity.detach() != 0).reshape(-1, activity.shape[-1]).any(0).tolist()
        was_none = [True] * len(active)
    if len(active) != len(experts):
        raise ValueError(f"activity covers {len(active)} experts, model has {len(experts)}")
    for expert, routed, none_at_start in zip(experts, active, was_none, strict=True):
        if not routed and none_at_start:
            for p in expert.parameters():
                p.grad = None


class Foundation(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = FoundationConfig() if cfg is None else cfg
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab, cfg.width)
        self.temporal_norm = nn.RMSNorm(cfg.width)
        self.temporal = TemporalCore(cfg)
        self.experts = nn.ModuleList(RinaExpert(cfg) for _ in range(cfg.experts))
        self.router = ExpertRouter(cfg.width, cfg.experts, bias=False)
        self.loop_norm = nn.RMSNorm(cfg.width)
        self.depth = nn.Parameter(torch.zeros(cfg.loops, cfg.width))
        self.final_norm = nn.RMSNorm(cfg.width)
        self.router_offset = (
            None  # [E] additive router logit offset set by growth (-inf = inactive expert); None = unchanged behaviour
        )
        # Recursive expert branching (growth.branch_expert): child index per expert (-1 = none), hard-gate hyperplane and bias per branching
        # expert. None = unchanged behaviour. Plain attributes (not buffers): a checkpoint's state_dict is unaffected.
        self.branch_child = None
        self.branch_dir = None
        self.branch_bias = None
        self.branch_depth = 0
        # F4-01 hooks, all inert by default (forward unchanged):
        #  branch_force {parent: 0|1}: that parent's gate sends every token to the parent (0) or the child (1).
        #  branch_explore_eps/_gen: this fraction of gate-kept-on-parent tokens goes to the child, only if training.
        #  branch_trace (a list): records (z, route_index) at every branch_route call.
        self.branch_force = None
        self.branch_explore_eps = 0.0
        self.branch_explore_gen = None
        self.branch_trace = None
        self._plan_cache = None  # (key, ExpertPlan); see expert_plan()
        self._init_canonical()

    def _init_canonical(self):
        cfg = self.cfg
        if cfg.embed_std is not None:
            nn.init.normal_(self.embedding.weight, mean=0.0, std=cfg.embed_std)
        if cfg.gate_init == "multiscale":
            with torch.no_grad():
                g = self.temporal.gates
                g.weight.zero_()
                retention = torch.tensor([2.0 ** (-1.0 / h) for h in multiscale_half_lives(cfg.heads)])
                g.bias[: cfg.heads] = torch.log(retention / (1 - retention))  # alpha = 2^(-1/half_life)
                g.bias[cfg.heads :] = 0.0  # beta = 0.5

    @torch.no_grad()
    def branch_route(self, z, index):
        """Subdivide each branched expert's traffic between itself (parent) and its child by a fixed hard gate ``z . dir + bias > 0``, repeated down the
        chain. The router probability (the output weight) is NOT touched, so a child that is a clone of its parent leaves the function unchanged."""
        if self.branch_child is None:
            return index
        with torch.autocast(device_type=z.device.type, enabled=False):
            s = z.float() @ self.branch_dir.T + self.branch_bias
        if self.branch_trace is not None:
            self.branch_trace.append((z.detach(), index.detach()))
        for _ in range(self.branch_depth):
            child = self.branch_child[index]
            go = (child >= 0) & (s.gather(1, index[:, None])[:, 0] > 0)
            if self.branch_force:
                for parent, side in self.branch_force.items():
                    go = torch.where(index == parent, torch.full_like(go, bool(side)), go) & (child >= 0)
            if self.training and self.branch_explore_eps > 0.0:
                draw = torch.rand(go.shape, device=go.device, generator=self.branch_explore_gen)
                go = ((go | (draw < self.branch_explore_eps)) & (child >= 0)) if not self.branch_force else go
            index = torch.where(go, child, index)
        return index

    def expert_plan(self) -> ExpertPlan:
        """Registered / routable / executable experts for the current topology (dispatch.ExpertPlan).

        Cached on the identity and in-place version counter of ``router_offset`` and ``branch_child`` (so
        ``set_expert_offset``, ``grow_experts``, ``branch_expert`` and ``apply_topology`` all invalidate it), the
        expert count, branch depth and device. Steady state: no host synchronisation per forward call.
        """
        off, child = self.router_offset, self.branch_child
        device = self.depth.device  # not router.weight: the router is replaceable by any module (tests do)
        if any(t is not None and t.is_inference() for t in (off, child)):
            # inference tensors have no version counter: an in-place edit could not be detected, so never cache
            self._plan_cache = None
            return build_expert_plan(len(self.experts), off, child, self.branch_depth, device)
        key = (
            len(self.experts),
            self.branch_depth,
            None if off is None else off._version,
            None if child is None else child._version,
            device,
        )
        cached = self._plan_cache
        if cached is not None and cached[0] == key and cached[1] is off and cached[2] is child:
            return cached[3]
        plan = build_expert_plan(len(self.experts), off, child, self.branch_depth, device)
        self._plan_cache = (key, off, child, plan)  # holds off/child: their ids cannot be reused while cached
        return plan

    def routable_logits(self, rl, plan: ExpertPlan):
        """Router output (full width, as hooks see it) -> the routable columns, contiguous, offsets applied."""
        if not plan.all_routable:
            k = len(plan.routable)
            rl = rl[:, :k].contiguous() if plan.routable_prefix else rl.index_select(1, plan.routable_index)
        return rl if plan.routable_offset is None else rl + plan.routable_offset

    def release_unrouted_expert_grads(self, activity):
        """Restore the loop oracle's ``grad=None`` for experts that received no valid token in the WHOLE effective
        optimizer step. Call once, after the last backward and before ``optimizer.step()``.

        ``activity``: an :class:`ExpertActivity` that was ``add``-ed the ``load`` of EVERY forward call
        (microbatch) of the step — required with gradient accumulation — or, for a step made of exactly one forward
        call, that call's ``load`` [L,E] (any tensor [..., E] of non-negative loads is reduced over leading dims).
        Passing only the last microbatch's load under accumulation is wrong: it would drop the gradients of experts
        routed only in earlier microbatches. See :func:`release_unrouted_expert_grads`.
        """
        release_unrouted_expert_grads(self.experts, activity)

    def expert_activity(self):
        """A fresh :class:`ExpertActivity` for one optimizer step. Create it right after ``zero_grad``."""
        return ExpertActivity(self.experts)

    def initial_state(self, batch, device=None):
        c = self.cfg
        dev = device if device is not None else self.embedding.weight.device
        return torch.zeros(batch, c.depth_states, c.heads, c.width // c.heads, c.width // c.heads, device=dev)

    def forward_hidden(self, ids, state=None, reset=None, valid=None):
        """Returns (hidden [B,T,d] after final_norm, state [B,S,H,Dh,Dh], balance [], load [L,E])."""
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("ids must be nonempty [batch, time]")
        b, t = ids.shape
        cfg = self.cfg
        for name, m in (("reset", reset), ("valid", valid)):
            if m is not None and (m.dtype != torch.bool or m.shape != (b, t) or m.device != ids.device):
                raise ValueError(f"{name} must be boolean [batch, time] on the ids device")
        state = self.initial_state(b, ids.device) if state is None else state.float()
        if state.shape != self.initial_state(b, ids.device).shape:
            raise ValueError("invalid recurrent state")
        flat_valid = torch.ones(b * t, dtype=torch.bool, device=ids.device) if valid is None else valid.reshape(-1)
        n_valid = flat_valid.sum().clamp(min=1)
        h = self.embedding(ids)
        new_states, balances, loads = [], [], []
        plan = self.expert_plan()
        n_routable = len(plan.routable)
        executable = [self.experts[i] for i in plan.executable]
        grouped = cfg.expert_backend in ("grouped", "grouped_mm")
        stacked = stacked_expert_weights(executable) if grouped else None  # once per call, shared by all loops
        extras = stacked_plastic_extras(executable) if grouped else ()  # grown rank segments (empty if never grown)
        fused_cache: dict = {}  # loop_fused: per routed expert, built on first use, shared by all loops
        for r in range(cfg.loops):
            if cfg.temporal_schedule == "interleaved" or r == 0:
                s = r if cfg.temporal_schedule == "interleaved" else 0
                memory, ns = self.temporal(self.temporal_norm(h), state[:, s], reset, valid)
                h = h + memory
                new_states.append(ns)
            z = self.loop_norm(h + self.depth[r]).reshape(-1, cfg.width)
            # hooks see [N, E] raw logits; an all-routable model calls the router as before (any nn.Module)
            rl = fp32_apply(self.router, z) if plan.all_routable else fp32_apply(self.router, z, plan=plan)
            p = self.routable_logits(rl, plan).softmax(-1)  # [N, k]: inert experts are not in the softmax
            weight, local = p.max(-1)
            route_index = local if plan.routable_prefix else plan.routable_index[local]
            index = route_index  # what the router chose; branching only changes which clone computes it
            if self.branch_child is not None:
                index = self.branch_route(z, index)
            exec_index = index if plan.executable_prefix else plan.executable_position[index]
            if cfg.expert_backend == "grouped":
                update = grouped_expert_update(
                    z,
                    exec_index,
                    weight,
                    flat_valid,
                    *stacked,
                    hidden=cfg.hidden,
                    select=cfg.grouped_select,
                    layout=cfg.grouped_layout,
                    blocks_per_expert=cfg.grouped_blocks_per_expert,
                    extra=extras,
                )
                onehot = route_onehot(index, cfg.experts) * flat_valid[:, None]
            elif cfg.expert_backend == "grouped_mm":
                update = grouped_mm_expert_update(
                    z,
                    exec_index,
                    weight,
                    flat_valid,
                    *stacked,
                    hidden=cfg.hidden,
                    extra=extras,
                )
                onehot = route_onehot(index, cfg.experts) * flat_valid[:, None]
            else:
                if cfg.expert_backend == "loop_fused":
                    update = loop_fused_expert_update(
                        z, exec_index, weight, flat_valid, executable, cfg.hidden, fused_cache
                    )
                else:
                    update = loop_expert_update(z, exec_index, weight, flat_valid, executable)
                onehot = F.one_hot(index, cfg.experts).float() * flat_valid[:, None]
            load = onehot.sum(0) / n_valid
            if self.branch_child is None and plan.all_routable:
                route_load = load
            else:  # balance statistic stays on the router's own choice, over the routable experts only
                route_load = (route_onehot(local, n_routable) * flat_valid[:, None]).sum(0) / n_valid
            mean_p = (p * flat_valid[:, None]).sum(0) / n_valid
            balances.append(n_routable * (route_load * mean_p).sum())
            loads.append(load.detach())
            h = h + update.reshape_as(h) / cfg.loops
        return self.final_norm(h), torch.stack(new_states, 1), torch.stack(balances).mean(), torch.stack(loads)

    def forward(self, ids, state=None, reset=None, valid=None):
        """Returns (logits [B,T,V], state [B,S,H,Dh,Dh], balance [], load [L,E]) per research/architecture.md §2."""
        hidden, state, balance, load = self.forward_hidden(ids, state, reset, valid)
        logits = F.linear(hidden, self.embedding.weight)
        return logits, state, balance, load


def target_mask(ids, valid=None, reset=None):
    """R5: position t supervises ids[t+1] iff valid[t] & valid[t+1] & ~reset[t+1]. Shape [B, T-1]."""
    mask = torch.ones_like(ids[:, 1:], dtype=torch.bool)
    if valid is not None:
        mask = mask & valid[:, :-1] & valid[:, 1:]
    if reset is not None:
        mask = mask & ~reset[:, 1:]
    return mask


LOSS_IMPLS = ("reference", "ignore_index")


def foundation_loss(logits, balance, ids, valid=None, reset=None, balance_coef=0.01, impl="reference"):
    """Token-mean next-token cross-entropy over target_mask plus balance_coef * balance. Returns (total, ce).

    impl="reference": slice logits[:, :-1] (a full copy of the logits), per-token losses, multiply by the mask.
    impl="ignore_index": same objective, exact algebra — targets shifted in place of the logits, unsupervised
    positions (mask false, and the last position) get ignore_index, summed CE / count. No logits copy, no [N] mask
    product; only the FP32 summation order differs. Same vocabulary, same full softmax, same gradients.
    """
    if impl not in LOSS_IMPLS:
        raise ValueError(f"impl must be one of {LOSS_IMPLS}")
    mask = target_mask(ids, valid, reset)
    count = mask.sum()
    if impl == "ignore_index":
        targets = torch.full_like(ids, -100)
        targets[:, :-1] = torch.where(mask, ids[:, 1:], -100)
        total_ce = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100, reduction="sum"
        )
        ce = total_ce / count.clamp(min=1)
        return ce + balance_coef * balance, ce
    losses = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none"
    )
    count = mask.sum()
    ce = (losses * mask.reshape(-1)).sum() / count.clamp(min=1)
    return ce + balance_coef * balance, ce
