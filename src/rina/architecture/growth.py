# ruff: noqa: E501
"""Controlled growth and localized plasticity for the Foundation (research/architecture.md §3, f1/CONTRACT.md §2).

* ``grow_rank``: function-preserving rank growth of every expert's plastic path, ``A' = [A; A_new]``, ``B' = [B, 0]``. The logits of the grown model
  equal those of the original bit-for-bit; ``Parameter`` objects keep their identity and optimizer moments are kept (zero for the new rows), so
  training continues without a restart.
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
        a, b = e.plastic_a.weight, e.plastic_b.weight  # a [r, d], b [d, r]
        extra = torch.randn(new_rank - old, a.shape[1], generator=g) * init_std
        _replace(a, torch.cat([a.data, extra.to(a)], 0), 0, optimizer)
        _replace(b, torch.cat([b.data, torch.zeros(b.shape[0], new_rank - old).to(b)], 1), 1, optimizer)
        e.plastic_a.out_features = e.plastic_b.in_features = new_rank
    model.cfg = dataclasses.replace(model.cfg, rank=new_rank)
