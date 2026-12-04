"""F4-00-R growth-integrity gate (research/f4/growth-integrity/ROOT-CAUSE.md). Imports no cloud SDK.

Runs on any device; the registered job ``gpu_growth_integrity`` runs it on ONE A100-80GB BEFORE any F4-02
training, under its own owner authorization. For every expert backend x seed x growth configuration it compares,
with ``torch.equal``, the logits, recurrent state, balance, load, CE and EVERY gradient of a model before vs after
inert growth, then checks the ExpertPlan cache invalidation and the rank-segment topology round-trip. Any difference
is a regression: ``run`` raises, so the job stops (no retries). Test-only tensors (torch.randint); no data, no
checkpoint, nothing written.
"""

from __future__ import annotations

import copy

BACKENDS = (
    {"expert_backend": "loop"},
    {"expert_backend": "loop_fused"},
    {"expert_backend": "grouped"},
    {"expert_backend": "grouped", "grouped_select": "index", "grouped_layout": "v2"},
)
GROWTHS = ("experts+2", "experts+1+1", "rank x2", "rank x2 twice", "rank+experts")
TINY = {"vocab": 40, "width": 16, "heads": 2, "experts": 3, "hidden": 32, "rank": 4, "chunk_size": 4}
CANONICAL = {}  # FoundationConfig defaults: the 5,575,944-parameter Foundation (real kernel shapes)
SIZES = {"tiny": (TINY, (3, 13)), "canonical": (CANONICAL, (4, 256))}


def _grow(m, growth):
    from rina.architecture.growth import grow_experts, grow_rank

    r = m.cfg.rank
    if growth == "experts+2":
        grow_experts(m, 2)
    elif growth == "experts+1+1":
        grow_experts(m, 1)
        grow_experts(m, 1)
    elif growth == "rank x2":
        grow_rank(m, 2 * r, seed=1)
    elif growth == "rank x2 twice":
        grow_rank(m, r + r // 2, seed=1)
        grow_rank(m, 2 * r, seed=2)
    elif growth == "rank+experts":
        grow_rank(m, 2 * r, seed=1)
        grow_experts(m, 2)
    else:
        raise ValueError(growth)


def _outputs_and_grads(m, ids, valid):
    from rina.architecture.foundation import foundation_loss

    m.zero_grad(set_to_none=True)
    logits, state, bal, load = m(ids, valid=valid)
    loss, ce = foundation_loss(logits, bal, ids, valid)
    loss.backward()
    grads = {n: None if p.grad is None else p.grad.detach().clone() for n, p in m.named_parameters()}
    return {
        "logits": logits.detach(),
        "state": state.detach(),
        "balance": bal.detach(),
        "load": load,
        "ce": ce.detach(),
    }, grads


def compare(before, after, n_before: int) -> list[str]:
    """Names of every quantity that is not bit-identical (empty list = growth was exactly inert)."""
    import torch

    (o0, g0), (o1, g1) = before, after
    bad = [k for k in ("logits", "state", "balance", "ce") if not torch.equal(o0[k], o1[k])]
    if not (torch.equal(o1["load"][:, :n_before], o0["load"]) and bool((o1["load"][:, n_before:] == 0).all())):
        bad.append("load")
    for name, g in g0.items():
        h = g1[name]
        if g is None or h is None:
            if not (g is None and h is None):
                bad.append(f"grad:{name}")
            continue
        if name == "router.weight" and h.shape[0] != g.shape[0]:
            if not bool((h[g.shape[0] :] == 0).all()):
                bad.append("grad:router.weight[new rows]")
            h = h[: g.shape[0]]
        if h.shape != g.shape:  # rank-grown plastic tensors: the old block must be identical
            h = h[tuple(slice(0, s) for s in g.shape)]
        if not torch.equal(h, g):
            bad.append(f"grad:{name}")
    bad += [f"grad:{n} (grown expert in graph)" for n in set(g1) - set(g0) if g1[n] is not None]
    return bad


def case(device, size: str, backend: dict, seed: int, growth: str) -> dict:
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation

    shape_cfg, (b, t) = SIZES[size]
    torch.manual_seed(seed)
    m = Foundation(FoundationConfig(**shape_cfg, temporal_backend="chunk_wy", **backend)).to(device)
    with torch.no_grad():  # nonzero plastic paths, so rank growth is tested on a used plastic path
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.1)
    g = torch.Generator().manual_seed(100 + seed)
    ids = torch.randint(0, m.cfg.vocab, (b, t), generator=g).to(device)
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[-1, (3 * t) // 4 :] = False
    m.train()
    n_before = m.cfg.experts
    before = _outputs_and_grads(copy.deepcopy(m), ids, valid)
    _grow(m, growth)
    after = _outputs_and_grads(m, ids, valid)
    return {
        "size": size,
        "backend": "-".join(backend.values()),
        "seed": seed,
        "growth": growth,
        "not_bit_identical": compare(before, after, n_before),
    }


def plan_cache_and_segments(device) -> dict:
    """ExpertPlan invalidation on every structural change, and rank segments surviving a topology round-trip."""
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation
    from rina.architecture.growth import branch_expert, grow_experts, grow_rank, set_expert_offset
    from rina.architecture.topology import apply_topology, capture_topology

    cfg = FoundationConfig(**TINY, expert_backend="grouped")
    torch.manual_seed(0)
    m = Foundation(cfg).to(device)
    checks = {}
    p0 = m.expert_plan()
    checks["cached_when_unchanged"] = m.expert_plan() is p0
    grow_experts(m, 2)
    p1 = m.expert_plan()
    checks["invalidated_by_grow_experts"] = p1 is not p0 and p1.routable == (0, 1, 2)
    set_expert_offset(m, 4, 0.0)
    checks["invalidated_by_offset_edit"] = m.expert_plan().routable == (0, 1, 2, 4)
    set_expert_offset(m, 4, float("-inf"))
    checks["invalidated_by_offset_reset"] = m.expert_plan().routable == (0, 1, 2)
    child = branch_expert(m, 0, torch.randn(64, cfg.width, device=device))
    p2 = m.expert_plan()
    checks["invalidated_by_branch"] = child in p2.executable and child not in p2.routable
    m.to("cpu")
    moved = m.expert_plan()  # inert experts 3, 4 exist, so inert_index is a tensor that must follow the model
    checks["invalidated_by_device_move"] = moved.inert_index is not None and moved.inert_index.device.type == "cpu"
    m.to(device)
    torch.manual_seed(1)
    r = Foundation(cfg).to(device)
    grow_rank(r, 6, seed=1)
    grow_rank(r, 8, seed=2)
    topo = capture_topology(r, cfg)
    fresh = Foundation(cfg).to(device)
    apply_topology(fresh, topo)
    fresh.load_state_dict(r.state_dict())
    ids = torch.randint(0, cfg.vocab, (2, 9), generator=torch.Generator().manual_seed(3)).to(device)
    with torch.no_grad():
        same = torch.equal(fresh.eval()(ids)[0], r.eval()(ids)[0])
    checks["rank_segments_round_trip"] = topo.get("rank_segments") == [4, 6, 8] and same
    return checks


def run(device, sizes=("tiny", "canonical"), seeds=(0, 1, 2), growths=GROWTHS, backends=BACKENDS) -> dict:
    """The whole gate. Raises RuntimeError (with the full record) on ANY regression."""
    import json

    import torch

    cases = [case(device, s, b, seed, g) for s in sizes for b in backends for seed in seeds for g in growths]
    plan_checks = plan_cache_and_segments(device)
    failures = [c for c in cases if c["not_bit_identical"]] + [k for k, v in plan_checks.items() if not v]
    out = {
        "ok": not failures,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "cases": len(cases),
        "failures": failures,
        "plan_checks": plan_checks,
        "results": cases,
    }
    if failures:
        raise RuntimeError(json.dumps(out, indent=1))
    return out
