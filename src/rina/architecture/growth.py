# ruff: noqa: E501
"""Controlled growth and localized plasticity for the Foundation (research/architecture.md §3, f1/CONTRACT.md §2).

* ``grow_rank``: function-preserving rank growth of every expert's plastic path, ``A' = [A; A_new]``, ``B' = [B, 0]``. The logits of the grown model
  equal those of the original bit-for-bit; ``Parameter`` objects keep their identity and optimizer moments are kept (zero for the new rows), so
  training continues without a restart. Bit-for-bit on ANY BLAS because the new rank is a separate segment (``RinaExpert.rank_segments``) computed
  after the original GEMMs, never a wider reduction (F4-00-R, research/f4/growth-integrity/ROOT-CAUSE.md).
* ``grow_experts``: appended experts are registered but neither routable nor executable (``dispatch.ExpertPlan``), so the router GEMM, softmax and
  dispatch keep the ungrown model's shapes exactly.
* ``branch_expert``: recursive branching. A trainable clone (child) of an expert takes a fixed share of the parent's traffic through a hard gate; the router
  (probabilities, rows, offsets) is untouched, so the function is preserved. ``set_child_only`` trains only the given children.
* ``set_plastic_only``: the plasticity schedule. Only the plastic paths train; the stable weights, router, memory and embeddings are frozen.
"""

from __future__ import annotations

import dataclasses

import torch


def plastic_parameters(model) -> list[torch.nn.Parameter]:
    return [p for e in model.experts for p in (e.plastic_a.weight, e.plastic_b.weight)]


def set_plastic_only(model, plastic_only: bool = True) -> list[torch.nn.Parameter]:
    """Freeze everything except the plastic paths (or unfreeze all). Returns the trainable parameters."""
    plastic = {id(p) for p in plastic_parameters(model)}
    for p in model.parameters():
        p.requires_grad_(not plastic_only or id(p) in plastic)
    return [p for p in model.parameters() if p.requires_grad]


def _replace(p: torch.nn.Parameter, new: torch.Tensor, dim: int, optimizer) -> None:
    """Swap ``p.data`` for ``new`` (old values first along ``dim``) and pad that parameter's Adam-style moments with zeros."""
    old_shape = p.shape
    if optimizer is not None and p in optimizer.state:
        for k, v in optimizer.state[p].items():
            if torch.is_tensor(v) and v.shape == old_shape:
                pad = torch.zeros_like(new)
                pad.narrow(dim, 0, old_shape[dim]).copy_(v)
                optimizer.state[p][k] = pad
    p.data = new.contiguous()
    p.grad = None


@torch.no_grad()
def grow_rank(model, new_rank: int, optimizer=None, init_std: float = 0.02, seed: int = 0) -> None:
    """Grow every expert's plastic rank to ``new_rank`` without changing the function."""
    old = model.cfg.rank
    if new_rank <= old or new_rank > model.cfg.width:
        raise ValueError(f"new_rank must be in ({old}, {model.cfg.width}]")
    g = torch.Generator().manual_seed(seed)
    for e in model.experts:
        e.rank_segments = (*(e.rank_segments or (old,)), new_rank)
        a, b = e.plastic_a.weight, e.plastic_b.weight  # a [r, d], b [d, r]
        extra = torch.randn(new_rank - old, a.shape[1], generator=g) * init_std
        _replace(a, torch.cat([a.data, extra.to(a)], 0), 0, optimizer)
        _replace(b, torch.cat([b.data, torch.zeros(b.shape[0], new_rank - old).to(b)], 1), 1, optimizer)
        e.plastic_a.out_features = e.plastic_b.in_features = new_rank
    model.cfg = dataclasses.replace(model.cfg, rank=new_rank)


@torch.no_grad()
def grow_experts(model, n_new: int, optimizer=None, seed: int = 0) -> list[int]:
    """Append ``n_new`` experts, INACTIVE (router offset -inf: excluded from the router softmax and the balance statistic), so the function is unchanged
    exactly. New experts and router rows are fresh (default expert init, zero router rows, plastic ``B`` zero); the optimizer gets the new parameters and
    zero-padded router moments. Returns the new expert indices; activate them with ``set_expert_offset``."""
    from rina.architecture.foundation import RinaExpert

    cfg, old = model.cfg, model.cfg.experts
    device = model.router.weight.device
    if model.router_offset is None:
        model.router_offset = torch.zeros(old, device=device)
    torch.manual_seed(seed)
    new = [RinaExpert(cfg).to(device) for _ in range(n_new)]
    for e in new:  # same rank segmentation as the existing experts (dispatch stacks them together)
        e.rank_segments = model.experts[0].rank_segments
    model.experts.extend(new)
    _replace(
        model.router.weight,
        torch.cat([model.router.weight.data, torch.zeros(n_new, cfg.width, device=device)], 0),
        0,
        optimizer,
    )
    model.router.out_features = old + n_new
    model.router_offset = torch.cat([model.router_offset, torch.full((n_new,), float("-inf"), device=device)])
    model.cfg = dataclasses.replace(cfg, experts=old + n_new)
    if optimizer is not None:
        optimizer.add_param_group(
            {
                **{k: v for k, v in optimizer.param_groups[0].items() if k != "params"},
                "params": [p for e in new for p in e.parameters()],
                "name": "grown",
            }
        )
    return list(range(old, old + n_new))


@torch.no_grad()
def set_expert_offset(model, index: int, offset: float) -> None:
    """Router logit offset of one expert: -inf inactive; a finite negative value is a probation level (bounded deviation, rises on a schedule); 0 = normal."""
    model.router_offset[index] = offset


@torch.no_grad()
def branch_expert(
    model, parent: int, z_reach: torch.Tensor, share: float = 0.5, seed: int = 0, allow_recursion: bool = False
) -> int:
    """Branch ``parent``: append a clone (the child) that takes ``share`` of the tokens that currently reach ``parent``. ``z_reach`` [n, d] are the router
    inputs of those tokens (TRAIN tokens), used only to set the gate bias so the child gets ``share`` of them. The gate is a fixed random hyperplane (no
    learning). The router is not changed; the child has router offset -inf (never chosen by the router), the output weight stays the router probability.
    Branching a child (recursion) is EXPERIMENTAL and needs ``allow_recursion=True``: H1c measured depth 3 worse than depth 1 (research/h1/SERIES-CLOSURE.md).
    Returns the child index."""
    old = model.cfg.experts
    if not 0.0 < share < 1.0:
        raise ValueError("share must be in (0, 1)")
    if model.branch_child is not None and not allow_recursion and parent in model.branch_child.tolist():
        raise ValueError(f"expert {parent} is a child; recursive branching is experimental (allow_recursion=True)")
    if model.branch_child is not None and int(model.branch_child[parent]) >= 0:
        raise ValueError(f"expert {parent} is already branched; branch its child instead")
    n = z_reach.shape[0]
    k = n - round(share * n)  # the top round(share*n) projections go to the child
    if not 0 < k < n:
        raise ValueError("too few tokens reach the parent to realise the share")
    (child,) = grow_experts(model, 1)
    model.experts[child].load_state_dict(model.experts[parent].state_dict())
    dev, width = model.router.weight.device, model.cfg.width
    if model.branch_child is None:
        model.branch_child = torch.full((old,), -1, dtype=torch.long, device=dev)
        model.branch_dir = torch.zeros(old, width, device=dev)
        model.branch_bias = torch.zeros(old, device=dev)
    model.branch_child = torch.cat([model.branch_child, torch.full((1,), -1, dtype=torch.long, device=dev)])
    model.branch_dir = torch.cat([model.branch_dir, torch.zeros(1, width, device=dev)])
    model.branch_bias = torch.cat([model.branch_bias, torch.zeros(1, device=dev)])
    u = torch.randn(width, generator=torch.Generator().manual_seed(seed))
    u = (u / u.norm()).to(dev)
    s = (z_reach.float().to(dev) @ u).sort().values
    model.branch_dir[parent] = u
    model.branch_bias[parent] = -(s[k - 1] + s[k]) / 2
    model.branch_child[parent] = child
    model.branch_depth = int((model.branch_child >= 0).sum())
    return child


def set_child_only(model, children, plastic_only: bool = False) -> list[torch.nn.Parameter]:
    """Train only ``children`` (all their weights, or only their plastic paths); everything else, router included, is frozen. Returns the trainable parameters."""
    keep: set[int] = set()
    for c in children:
        e = model.experts[c]
        keep |= {id(p) for p in ((e.plastic_a.weight, e.plastic_b.weight) if plastic_only else e.parameters())}
    for p in model.parameters():
        p.requires_grad_(id(p) in keep)
    return [p for p in model.parameters() if p.requires_grad]
