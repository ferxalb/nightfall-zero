# ruff: noqa: E501
"""Persistence of the neural topology (F4-01, closes gap 1 of research/genesis-next-phase.md).

Growth changes the model's STRUCTURE: appended experts and router rows, a larger plastic rank, router offsets and the branch tables (child index, gate
direction, gate bias). Only the weights are in ``state_dict``; the rest are plain attributes, so a checkpoint of a grown or branched model could not be
rebuilt. ``capture_topology`` records all of it next to the weights, ``apply_topology`` rebuilds the structure on a model built from the BASE architecture,
and ``branched_checkpoint_state`` / ``restore_branched_checkpoint`` wrap the existing ``checkpoint_state`` / ``restore_checkpoint`` (their format is unchanged;
a checkpoint without a ``topology`` key still loads through ``restore_checkpoint``). Exploration and probe hooks are training-time only and are never saved.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

import torch

from rina.architecture.growth import grow_experts, grow_rank
from rina.training.step import checkpoint_state, restore_checkpoint

TOPOLOGY_FORMAT = 1
_TENSORS = ("router_offset", "branch_child", "branch_dir", "branch_bias")


def _cpu(t):
    return None if t is None else t.detach().cpu().clone()


def capture_topology(model, base_cfg) -> dict:
    """Structure of ``model`` relative to ``base_cfg`` (the config it was built from, before any growth)."""
    cfg = model.cfg
    base = base_cfg.architecture_dict()
    if cfg.experts < base["experts"] or cfg.rank < base["rank"]:
        raise ValueError("a model cannot be smaller than its base architecture")
    topo = {
        "format": TOPOLOGY_FORMAT,
        "base_architecture": base,
        "architecture": cfg.architecture_dict(),
        "experts": cfg.experts,
        "rank": cfg.rank,
        "branch_depth": int(model.branch_depth),
        **{k: _cpu(getattr(model, k)) for k in _TENSORS},
    }
    segments = model.experts[0].rank_segments
    if segments is not None and tuple(segments) != _default_segments(base["rank"], cfg.rank):
        topo["rank_segments"] = list(segments)  # only for repeated rank growth; absent = (base rank, rank)
    return topo


def _default_segments(base_rank: int, rank: int):
    """Rank segments that one ``grow_rank`` from the base produces (what ``apply_topology`` rebuilds by default)."""
    return None if rank == base_rank else (base_rank, rank)


def topology_digest(topo: dict) -> str:
    """sha256 over the canonical content (scalars as JSON, tensors as dtype/shape/exact float values). Stable across save/load."""
    h = hashlib.sha256()
    h.update(json.dumps({k: v for k, v in topo.items() if k not in _TENSORS}, sort_keys=True, default=str).encode())
    for k in _TENSORS:
        t = topo[k]
        h.update(k.encode())
        if t is None:
            h.update(b"none")
        else:
            h.update(f"{t.dtype}{tuple(t.shape)}".encode())
            h.update(repr(t.reshape(-1).tolist()).encode())  # float32 -> double is exact, repr round-trips
    return h.hexdigest()


def topology_summary(topo: dict) -> dict:
    child = topo["branch_child"]
    branched = [] if child is None else [[int(p), int(c)] for p, c in enumerate(child.tolist()) if c >= 0]
    inactive = (
        []
        if topo["router_offset"] is None
        else [i for i, v in enumerate(topo["router_offset"].tolist()) if v == float("-inf")]
    )
    return {
        "experts": topo["experts"], "base_experts": topo["base_architecture"]["experts"], "rank": topo["rank"], "branched_pairs": branched,
        "inactive_router_experts": inactive, "branch_depth": topo["branch_depth"], "digest": topology_digest(topo),
    }  # fmt: skip


@torch.no_grad()
def apply_topology(model, topo: dict) -> None:
    """Rebuild the structure on a model built from the topology's base architecture, BEFORE ``load_state_dict`` (weights are then loaded as usual).
    Refuses a model whose architecture differs from the recorded base, or one that is already grown."""
    if topo.get("format") != TOPOLOGY_FORMAT:
        raise ValueError(f"unsupported topology format {topo.get('format')}")
    if model.cfg.architecture_dict() != topo["base_architecture"]:
        raise ValueError("model architecture differs from the topology's base architecture")
    if model.branch_child is not None or model.router_offset is not None:
        raise ValueError("apply_topology needs an ungrown model")
    if topo["rank"] > model.cfg.rank:
        grow_rank(model, topo["rank"])
    n_new = topo["experts"] - model.cfg.experts
    if n_new > 0:
        grow_experts(model, n_new)
    dev = model.router.weight.device
    for k in _TENSORS:
        t = topo[k]
        setattr(model, k, None if t is None else t.to(dev))
    model.branch_depth = int(topo["branch_depth"])
    if "rank_segments" in topo:
        segments = tuple(int(x) for x in topo["rank_segments"])
        if (
            segments[0] != topo["base_architecture"]["rank"]
            or segments[-1] != topo["rank"]
            or list(segments) != sorted(set(segments))
        ):
            raise ValueError(f"invalid rank_segments {segments}")
        for e in model.experts:
            e.rank_segments = segments
    model.cfg = dataclasses.replace(model.cfg, experts=topo["experts"], rank=topo["rank"])
    if model.cfg.architecture_dict() != topo["architecture"]:
        raise ValueError("rebuilt architecture differs from the recorded one")


def branched_checkpoint_state(model, optimizer, step: int, base_cfg, trainable_names=None) -> dict:
    """``checkpoint_state`` of a grown/branched model plus its topology. ``trainable_names``: parameter names the optimizer covers, in order (needed to rebuild a
    sub-model optimizer)."""
    out = checkpoint_state(model, optimizer, step)
    out["topology"] = capture_topology(model, base_cfg)
    out["topology_digest"] = topology_digest(out["topology"])
    out["trainable_names"] = list(trainable_names) if trainable_names is not None else None
    return out


def restore_branched_checkpoint(base_model, state: dict, optimizer_factory=None):
    """Rebuild the topology on ``base_model`` (built from the BASE architecture), load the weights and, if ``optimizer_factory(model, trainable_names)`` is given,
    the optimizer state. Verifies the topology digest. Returns (model, optimizer_or_None, step)."""
    topo = state["topology"]
    if topology_digest(topo) != state["topology_digest"]:
        raise ValueError("topology digest mismatch: the saved topology was altered")
    apply_topology(base_model, topo)
    if optimizer_factory is None:
        if state["architecture"] != base_model.cfg.architecture_dict():
            raise ValueError("checkpoint architecture differs from the rebuilt model")
        base_model.load_state_dict(state["model"], strict=True)
        return base_model, None, int(state["step"])
    opt = optimizer_factory(base_model, state.get("trainable_names"))
    step = restore_checkpoint(base_model, opt, state)
    return base_model, opt, step
