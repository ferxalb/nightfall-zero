"""OPT-05 job bodies (run inside Modal; imports no cloud SDK). Random-token TEST tensors only; nothing is kept.

* ``opt05_parity``      — PARITY + DIAGNOSTICS, no optimizer: every execution of the matrix vs the full oracle at the
                          real shape (thresholds of gpu_foundation_parity), determinism of repeated-index backward,
                          host-sync freedom of the new grouped layout, the remaining-synchronisation trace, and
                          isolated component timings of the grouped dispatch (v1 vs v2) and loop vs loop_fused.
* ``exec_matrix``       — MEASUREMENT, no optimizer: executions A-F x batch 16..256 x chunk 64/128 at T=512 with
                          repeated, round-robin measurements on identical inputs; per-operator attribution at B256.
* ``train_step_validation`` — SEPARATE: full optimizer steps (forward, loss, backward, ExpertActivity, release,
                          AdamW, gradient reset) on throwaway random-init models; accumulation strategies at a fixed
                          effective batch; checkpoint/resume equivalence. Nothing is saved outside a temp dir.
"""

from __future__ import annotations

import json
import time
from collections import Counter

from infra.modal.checks import (
    MODEL_GRAD_REL_L2,
    ORACLE_BACKENDS,
    SYNC_APIS,
    _fixture,
    _no_tf32,
    _rel_l2,
    _stats,
    _Timer,
    aten_op_counts,
    device_interval_stats,
    model_parity,
)

# name -> (FoundationConfig execution overrides, loss impl). A-D are the brief's matrix; E, F are OPT-05 candidates.
MATRIX_VARIANTS = {
    "A": ({"expert_backend": "loop", "temporal_backend": "chunk"}, "reference"),
    "B": ({"expert_backend": "loop", "temporal_backend": "chunk"}, "ignore_index"),
    "C": ({"expert_backend": "loop", "temporal_backend": "chunk_wy"}, "ignore_index"),
    "D": ({"expert_backend": "grouped", "temporal_backend": "chunk_wy"}, "ignore_index"),
    "E": (
        {
            "expert_backend": "grouped",
            "grouped_select": "index",
            "grouped_layout": "v2",
            "temporal_backend": "chunk_wy",
        },
        "ignore_index",
    ),
    "F": ({"expert_backend": "loop_fused", "temporal_backend": "chunk_wy"}, "ignore_index"),
}
MATRIX_LABELS = {
    "A": "loop + chunk + reference loss (canonical)",
    "B": "loop + chunk + ignore_index",
    "C": "loop + chunk_wy + ignore_index",
    "D": "grouped(onehot,v1) + chunk_wy + ignore_index",
    "E": "grouped(index,v2) + chunk_wy + ignore_index  [OPT-05]",
    "F": "loop_fused + chunk_wy + ignore_index  [OPT-05]",
}
MATRIX_BATCHES = (256, 128, 64, 32, 16)  # large first: configuration C at large batch is the open question
MATRIX_CHUNKS = (64, 128)  # bounded: chunk 32 was slower for every variant in the OPT-01..04 sweep
MATRIX_SEQ = 512
MATRIX_REPEATS = 5
MATRIX_ITERS = 5
MATRIX_WARMUP = 2
MATRIX_TIME_BUDGET_S = 450.0
MATRIX_MEMORY_BUDGET_BYTES = 60 * 2**30
PARITY_REL = "research/foundation/gpu/gpu_opt05_parity.json"


def _cfg(overrides: dict, chunk: int | None = None):
    import dataclasses

    from rina.architecture.config import FoundationConfig

    c = dataclasses.replace(FoundationConfig(), **overrides)
    return dataclasses.replace(c, chunk_size=chunk) if chunk is not None else c


# ---- synchronisation attribution ---------------------------------------------------------------------------------
def attribute_api_events(events, names=SYNC_APIS, depth: int = 6) -> dict:
    """Group profiler events whose name is in ``names`` by their CPU parent chain (innermost first). Duck-typed
    (``.name``, ``.cpu_parent``, optional ``.cpu_time_total`` in us) so the logic is testable without CUDA."""
    chains: Counter = Counter()
    host_us: Counter = Counter()
    for e in events:
        if str(e.name) not in names:
            continue
        parts, p = [str(e.name)], getattr(e, "cpu_parent", None)
        while p is not None and len(parts) <= depth:
            parts.append(str(p.name))
            p = getattr(p, "cpu_parent", None)
        key = " < ".join(parts)
        chains[key] += 1
        host_us[key] += float(getattr(e, "cpu_time_total", 0.0) or 0.0)
    return {k: {"count": n, "host_us": host_us[k]} for k, n in chains.most_common()}


def sync_trace(device: str, overrides: dict, loss_impl: str, batch=16, seq=512, seed=0) -> dict:
    """Where the synchronisations of one fwd+bwd step come from: (1) CUDA sync-debug warnings with the Python
    location that issued them; (2) profiler runtime sync/memcpy calls attributed to their parent op chain; (3) the
    isolated triangular solve at the chunk_wy shape. Harness syncs (before/after the step) are outside the window."""
    import warnings

    import torch
    from torch.profiler import ProfilerActivity, profile

    from rina.architecture.foundation import Foundation, foundation_loss
    from rina.architecture.temporal import gated_delta

    cfg = _cfg(overrides)
    torch.manual_seed(seed)
    m = Foundation(cfg).to(device)
    ids, valid, reset = (x.to(device) for x in _fixture(seed, batch, seq, cfg.vocab))

    def step():
        m.zero_grad(set_to_none=True)
        logits, _, bal, _ = m(ids, reset=reset, valid=valid)
        foundation_loss(logits, bal, ids, valid, reset, impl=loss_impl)[0].backward()

    for _ in range(2):
        step()
    out: dict = {"execution": overrides, "loss_impl": loss_impl, "batch": batch, "seq": seq}
    if device != "cuda":
        out["note"] = "CUDA only"
        return out

    def warned(fn) -> list:
        torch.cuda.synchronize()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                fn()
            finally:
                torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        return [w for w in caught if "synchroniz" in str(w.message).lower()]

    ws = warned(step)
    out["sync_debug_events"] = len(ws)
    out["sync_debug_locations"] = dict(Counter(f"{w.filename.split('/repo/')[-1]}:{w.lineno}" for w in ws))
    out["sync_debug_messages"] = sorted({str(w.message)[:160] for w in ws})
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step()
    torch.cuda.synchronize()
    events = list(prof.events())
    out["sync_api_by_parent"] = attribute_api_events(events, SYNC_APIS)
    out["memcpy_api_by_parent"] = attribute_api_events(events, ("cudaMemcpyAsync", "cudaMemcpy"))
    # (3) isolated: the chunk_wy triangular solve, forward and backward, at this run's shape
    b, h, dh, c = batch, cfg.heads, cfg.width // cfg.heads, cfg.chunk_size
    n_chunks = -(-seq // c)
    L = torch.eye(c, device=device).expand(b, h, n_chunks, c, c).contiguous()
    L = L + torch.randn(b, h, n_chunks, c, c, device=device).tril(-1) * 0.01
    rhs = torch.randn(b, h, n_chunks, c, 2 * dh, device=device, requires_grad=True)

    def solve():
        x = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
        x.sum().backward()

    solve()
    out["isolated_solve_triangular_fwd_bwd_sync_events"] = len(warned(solve))

    def operator():  # the whole chunk_wy operator, forward and backward: same count => the solve is the source
        q = torch.nn.functional.normalize(torch.randn(b, h, seq, dh, device=device), dim=-1).requires_grad_()
        a = (torch.rand(b, h, seq, device=device) * 0.2 + 0.8).requires_grad_()
        y, s = gated_delta(q, q, q, a, a, torch.zeros(b, h, dh, dh, device=device), backend="chunk_wy", chunk_size=c)
        (y.sum() + s.sum()).backward()

    operator()
    out["chunk_wy_operator_fwd_bwd_sync_events"] = len(warned(operator))
    return out


# ---- parity + diagnostics ------------------------------------------------------------------------------------------
def _cuda_ms(device, fn, iters=20, warmup=3) -> dict:
    import torch

    t = _Timer(device)
    for _ in range(warmup):
        fn()
    xs = []
    for _ in range(iters):
        a = t.mark()
        fn()
        xs.append(t.ms(a, t.mark()))
    if device == "cuda":
        torch.cuda.synchronize()
    return _stats(xs)


def grouped_components(device: str, n_tokens=(8192, 131072), seed=0) -> dict:
    """Isolated timings (fwd+bwd where differentiable) of each grouped-dispatch stage, v1 vs v2, and of the
    whole expert update for loop / loop_fused / grouped v1 / grouped v2 at the canonical expert shape."""
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation

    cfg = FoundationConfig()
    torch.manual_seed(seed)
    experts = Foundation(cfg).to(device).experts
    return {f"n{n}": _components_at(device, cfg, experts, n, seed) for n in n_tokens}


def _components_at(device, cfg, experts, n, seed) -> dict:
    import torch

    from rina.architecture.dispatch import (
        _select_block_weights,
        _slots_v2,
        block_bound,
        block_size,
        grouped_expert_update,
        loop_expert_update,
        loop_fused_expert_update,
        route_onehot,
        stacked_expert_weights,
    )

    g = torch.Generator().manual_seed(seed + n)
    z = torch.randn(n, cfg.width, generator=g).to(device).requires_grad_()
    w = torch.rand(n, generator=g).to(device).requires_grad_()
    idx = torch.randint(0, cfg.experts, (n,), generator=g).to(device)
    valid = (torch.rand(n, generator=g) > 0.05).to(device)
    e, m = cfg.experts, block_size(n, cfg.experts)

    def slots_v1():  # the OPT-02 code path: column scan of an [N, E] one-hot
        onehot = route_onehot(idx, e, torch.int64)
        counts = onehot.sum(0)
        rank = (onehot.cumsum(0) * onehot).sum(1) - 1
        padded = (counts + m - 1) // m * m
        return (torch.cumsum(padded, 0) - padded)[idx] + rank, padded

    s1, p1 = slots_v1()
    s2, _ = _slots_v2(idx, e, m)
    nb1, nb2 = block_bound(n, e, m, "v1"), block_bound(n, e, m, "v2")
    w1 = stacked_expert_weights(experts)[0].detach().requires_grad_()
    be = (torch.arange(nb1, device=device)[:, None] >= (torch.cumsum(p1, 0) // m)[None, :]).sum(1).clamp(max=e - 1)

    def gather_v1():  # OPT-02: empty slots gather an appended zero row (heavily repeated index)
        src = torch.full((nb1 * m,), n, dtype=torch.int64, device=device)
        src = src.scatter(0, s1, torch.arange(n, device=device))
        torch.cat((z, z.new_zeros(1, cfg.width)), 0)[src].sum().backward()

    def scatter_v2():
        z.new_zeros(nb2 * m, cfg.width).index_copy(0, s2, z).sum().backward()

    def select(mode):
        return lambda: _select_block_weights(w1, be, mode).sum().backward()

    def whole(name):
        def fn():
            experts.zero_grad(set_to_none=True)
            zz = z.detach().requires_grad_()
            if name == "loop":
                y = loop_expert_update(zz, idx, w, valid, experts)
            elif name == "loop_fused":
                y = loop_fused_expert_update(zz, idx, w, valid, experts, cfg.hidden)
            else:
                kw = {} if name == "grouped_v1" else {"select": "index", "layout": "v2"}
                y = grouped_expert_update(zz, idx, w, valid, *stacked_expert_weights(experts), cfg.hidden, **kw)
            y.sum().backward()

        return fn

    return {
        "block": m,
        "blocks_v1": nb1,
        "blocks_v2": nb2,
        "slots_equal": bool(torch.equal(s1, s2)),
        "padded_rows_v1": nb1 * m - n,
        "padded_rows_v2": nb2 * m - n,
        "ms": {
            "slots_v1_column_scan": _cuda_ms(device, slots_v1),
            "slots_v2_flat_scan": _cuda_ms(device, lambda: _slots_v2(idx, e, m)),
            "gather_v1_repeated_index_fwd_bwd": _cuda_ms(device, gather_v1),
            "scatter_v2_unique_slots_fwd_bwd": _cuda_ms(device, scatter_v2),
            "select_onehot_fwd_bwd": _cuda_ms(device, select("onehot")),
            "select_index_fwd_bwd": _cuda_ms(device, select("index")),
            **{
                f"expert_update_{k}_fwd_bwd": _cuda_ms(device, whole(k), iters=10)
                for k in ("loop", "loop_fused", "grouped_v1", "grouped_v2")
            },
        },
    }


def determinism(device: str, n_tokens=131072, seed=0) -> dict:
    """Grouped dispatch v1 and v2, fwd+bwd twice on identical inputs: bitwise equality of outputs and every
    gradient (repeated-index accumulation: block->expert weight selection, v1 empty-slot gather)."""
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.dispatch import grouped_expert_update, stacked_expert_weights
    from rina.architecture.foundation import Foundation

    cfg = FoundationConfig()
    torch.manual_seed(seed)
    experts = Foundation(cfg).to(device).experts
    g = torch.Generator().manual_seed(seed)
    z0 = torch.randn(n_tokens, cfg.width, generator=g).to(device)
    w0 = torch.rand(n_tokens, generator=g).to(device)
    idx = torch.randint(0, cfg.experts, (n_tokens,), generator=g).to(device)
    valid = (torch.rand(n_tokens, generator=g) > 0.05).to(device)
    cot = torch.randn(n_tokens, cfg.width, generator=g).to(device)
    res = {}
    for name, kw in (("v1_onehot", {}), ("v2_index", {"select": "index", "layout": "v2"})):
        runs = []
        for _ in range(2):
            experts.zero_grad(set_to_none=True)
            z, w = z0.clone().requires_grad_(), w0.clone().requires_grad_()
            y = grouped_expert_update(z, idx, w, valid, *stacked_expert_weights(experts), cfg.hidden, **kw)
            (y * cot).sum().backward()
            runs.append([y.detach(), z.grad, w.grad] + [p.grad.clone() for p in experts.parameters()])
        res[name] = {"bitwise_identical": all(torch.equal(a, b) for a, b in zip(*runs, strict=True))}
    res["ok"] = all(v["bitwise_identical"] for v in res.values())
    return res


def new_dispatch_sync_free(device: str, n_tokens=8192, seed=0) -> dict:
    """grouped(index, v2) fwd+bwd under CUDA sync-debug 'error' (raises on any synchronisation) + aten-op check."""
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.dispatch import grouped_expert_update, stacked_expert_weights
    from rina.architecture.foundation import Foundation

    cfg = FoundationConfig()
    torch.manual_seed(seed)
    m = Foundation(cfg).to(device)
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n_tokens, cfg.width, generator=g).to(device).requires_grad_()
    w = torch.rand(n_tokens, generator=g).to(device).requires_grad_()
    idx = torch.randint(0, cfg.experts, (n_tokens,), generator=g).to(device)
    valid = (torch.rand(n_tokens, generator=g) > 0.05).to(device)

    def step():
        y = grouped_expert_update(
            z, idx, w, valid, *stacked_expert_weights(m.experts), cfg.hidden, select="index", layout="v2"
        )
        y.sum().backward()

    counts = aten_op_counts(step)
    raised = None
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            step()
        except RuntimeError as exc:
            raised = str(exc)[:300]
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
    return {**counts, "cuda_sync_error": raised, "ok": counts["host_sync_ops"] == 0 and raised is None}


def opt05_parity(device: str = "cuda", **small) -> dict:
    """Every non-canonical matrix execution vs the FULL oracle (loop + sequential temporal + reference loss) at the
    real shape, thresholds of gpu_foundation_parity (atol=rtol=2e-4; worst parameter-gradient rel-L2 1e-3); plus
    determinism, sync freedom of grouped v2, the synchronisation trace and component timings. Raises on any
    parity violation. No optimizer."""
    if device == "cuda":
        _no_tf32()
    model_kw = small.get("model", {})
    out: dict = {"executions": {}}
    for name, (overrides, impl) in MATRIX_VARIANTS.items():
        if name == "A":
            continue  # canonical; its parity vs the oracle is gpu_foundation_parity (2026-12-02)
        out["executions"][name] = model_parity(
            device, _cfg(overrides), ref_overrides=ORACLE_BACKENDS, loss_impl=impl, **model_kw
        )
    out["determinism"] = determinism(device, **small.get("determinism", {}))
    out["grouped_v2_sync_free"] = new_dispatch_sync_free(device, **small.get("dispatch", {}))
    gates = [v["ok"] for v in out["executions"].values()] + [
        out["determinism"]["ok"],
        out["grouped_v2_sync_free"]["ok"],
    ]
    out["ok"] = all(gates)
    if not out["ok"]:
        raise RuntimeError(json.dumps(out, indent=2, default=str))
    # diagnostics (no gate): run only after parity passed
    trace_kw = small.get("trace", {})
    out["sync_trace"] = {
        k: sync_trace(device, MATRIX_VARIANTS[k][0], MATRIX_VARIANTS[k][1], **trace_kw) for k in ("C", "D", "E")
    }
    out["grouped_components"] = grouped_components(device, **small.get("components", {}))
    out["validated_executions"] = {k: {"overrides": o, "loss_impl": i} for k, (o, i) in MATRIX_VARIANTS.items()}
    return out


# ---- execution matrix ----------------------------------------------------------------------------------------------
def _repeat_stats(xs: list) -> dict:
    import statistics

    return {
        "repeats_ms": xs,
        "median": statistics.median(xs),
        "mean": statistics.fmean(xs),
        "sd": statistics.stdev(xs) if len(xs) > 1 else 0.0,
        "min": min(xs),
        "max": max(xs),
    }


def operator_attribution(device: str, overrides: dict, loss_impl: str, batch: int, seq: int, seed=0, top=25) -> dict:
    """Self device time per aten op for one fwd+bwd step. Only ``aten::`` rows are summed (a kernel's time is
    attributed once, to the innermost aten op that launched it); coverage = their sum / union device busy time."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    from rina.architecture.foundation import Foundation, foundation_loss

    cfg = _cfg(overrides)
    torch.manual_seed(seed)
    m = Foundation(cfg).to(device)
    ids, valid, reset = (x.to(device) for x in _fixture(seed, batch, seq, cfg.vocab))

    def step():
        m.zero_grad(set_to_none=True)
        logits, _, bal, _ = m(ids, reset=reset, valid=valid)
        foundation_loss(logits, bal, ids, valid, reset, impl=loss_impl)[0].backward()

    for _ in range(2):
        step()
    if device != "cuda":
        return {"note": "CUDA only"}
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step()
    torch.cuda.synchronize()
    dev = device_interval_stats([e for e in prof.events() if str(getattr(e, "device_type", "")).endswith("CUDA")])
    avg = prof.key_averages()
    key = "self_device_time_total" if hasattr(avg[0], "self_device_time_total") else "self_cuda_time_total"
    rows = sorted(
        ({"op": e.key, "count": e.count, "self_device_us": getattr(e, key)} for e in avg if e.key.startswith("aten::")),
        key=lambda r: -r["self_device_us"],
    )
    total = sum(r["self_device_us"] for r in rows)
    return {
        "batch": batch,
        "seq": seq,
        "busy_union_us": dev["busy_union_us"],
        "aten_self_device_us_total": total,
        "coverage": total / dev["busy_union_us"] if dev["busy_union_us"] else None,
        "top": [{**r, "pct": 100.0 * r["self_device_us"] / total} for r in rows[:top]],
    }


def exec_matrix(
    device="cuda",
    variants=tuple(MATRIX_VARIANTS),
    batches=MATRIX_BATCHES,
    chunks=MATRIX_CHUNKS,
    seq=MATRIX_SEQ,
    repeats=MATRIX_REPEATS,
    iters=MATRIX_ITERS,
    warmup=MATRIX_WARMUP,
    seed=0,
    time_budget_s=MATRIX_TIME_BUDGET_S,
    memory_budget_bytes=MATRIX_MEMORY_BUDGET_BYTES,
    attribution=("A", "D", "E"),
    attribution_batch=256,
) -> dict:
    """FP32 (TF32 off), NO optimizer. For each (chunk, batch): every variant's model is built from the SAME seed
    (identical weights) and run on the SAME fixture; ``repeats`` rounds, each timing ``iters`` back-to-back fwd+bwd
    steps of every variant in rotated order (host and device clocks: one sync before and one after a round, none
    between steps — the pipelined steady state a training loop sees). Uncertainty = spread across rounds.
    Phase order: chunk 64 over all batches (large first), then the per-operator attribution, then chunk 128.
    OOM or the time budget skips configurations and records them; nothing is dropped silently."""
    import torch

    from rina.architecture.foundation import Foundation, foundation_loss, target_mask

    cuda = device == "cuda"
    cap = None
    if cuda:
        _no_tf32()
        cap = min(1.0, memory_budget_bytes / torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.set_per_process_memory_fraction(cap)
    oom = (torch.cuda.OutOfMemoryError,) if cuda else (MemoryError,)
    t0 = time.monotonic()
    rows, skipped, attr = [], [], {}

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def run_cell(chunk, batch):
        if time.monotonic() - t0 > time_budget_s:
            skipped.append({"chunk": chunk, "batch": batch, "reason": "time budget"})
            return
        ids, valid, reset = (x.to(device) for x in _fixture(seed, batch, seq, 8192))
        supervised = int(target_mask(ids, valid, reset).sum())
        models = {}
        for v in variants:
            torch.manual_seed(seed)
            models[v] = Foundation(_cfg(MATRIX_VARIANTS[v][0], chunk)).to(device)

        def step(v):
            m = models[v]
            m.zero_grad(set_to_none=True)
            logits, _, bal, _ = m(ids, reset=reset, valid=valid)
            foundation_loss(logits, bal, ids, valid, reset, impl=MATRIX_VARIANTS[v][1])[0].backward()

        times = {v: [] for v in variants}
        peaks = {}
        try:
            for v in variants:
                if cuda:
                    sync()
                    torch.cuda.reset_peak_memory_stats()
                for _ in range(warmup):
                    step(v)
                sync()
                peaks[v] = torch.cuda.max_memory_allocated() if cuda else None
            for r in range(repeats):
                order = list(variants[r % len(variants) :]) + list(variants[: r % len(variants)])
                for v in order:
                    sync()
                    a = time.perf_counter()
                    for _ in range(iters):
                        step(v)
                    sync()
                    times[v].append((time.perf_counter() - a) * 1000.0 / iters)
        except oom as exc:
            skipped.append({"chunk": chunk, "batch": batch, "reason": f"OOM: {exc}"[:300]})
            return
        finally:
            for mdl in models.values():
                mdl.zero_grad(set_to_none=True)
            models.clear()
            if cuda:
                torch.cuda.empty_cache()
        for v in variants:
            st = _repeat_stats(times[v])
            rows.append(
                {
                    "variant": v,
                    "label": MATRIX_LABELS[v],
                    "execution": {**MATRIX_VARIANTS[v][0], "chunk_size": chunk, "loss_impl": MATRIX_VARIANTS[v][1]},
                    "batch": batch,
                    "seq": seq,
                    "chunk_size": chunk,
                    "tokens_per_step": batch * seq,
                    "supervised_tokens_per_step": supervised,
                    "step_ms": st,
                    "supervised_tokens_per_s_median": supervised / (st["median"] / 1000.0),
                    "peak_alloc_bytes": peaks.get(v),
                }
            )
            if peaks.get(v) is not None and peaks[v] > memory_budget_bytes:
                raise RuntimeError(f"{v}@b{batch}c{chunk}: peak {peaks[v]} B exceeded the budget")

    try:
        for batch in batches:
            run_cell(64 if 64 in chunks else chunks[0], batch)
        for v in attribution:
            if time.monotonic() - t0 > time_budget_s:
                skipped.append({"attribution": v, "reason": "time budget"})
                continue
            try:
                attr[v] = operator_attribution(device, *MATRIX_VARIANTS[v], attribution_batch, seq, seed)
            except oom as exc:
                skipped.append({"attribution": v, "reason": f"OOM: {exc}"[:300]})
            finally:
                if cuda:
                    torch.cuda.empty_cache()
        for chunk in chunks:
            if chunk == (64 if 64 in chunks else chunks[0]):
                continue
            for batch in batches:
                run_cell(chunk, batch)
    finally:
        if cuda:
            torch.cuda.set_per_process_memory_fraction(1.0)
    return {
        "precision": "fp32 (TF32 off)",
        "optimizer": None,
        "compilation": "none (eager PyTorch only)",
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "torch": str(torch.__version__),
        "method": f"{repeats} rotated rounds x {iters} back-to-back steps after {warmup} warm-up steps per variant",
        "variants": {
            k: {"label": MATRIX_LABELS[k], "overrides": o, "loss_impl": i}
            for k, (o, i) in MATRIX_VARIANTS.items()
            if k in variants
        },
        "elapsed_s": time.monotonic() - t0,
        "allocator_memory_fraction_cap": cap,
        "rows": rows,
        "skipped": skipped,
        "attribution": attr,
        "summary": matrix_summary(rows, 64 if 64 in chunks else chunks[0]),
    }


def matrix_summary(rows: list, base_chunk: int = 64) -> dict:
    """Speedup vs canonical A (at ``base_chunk``, the canonical chunk) at the same batch: median ratio and
    conservative bounds over repeat pairings (low = min(A) / max(variant))."""
    by = {(r["variant"], r["batch"], r["chunk_size"]): r for r in rows}
    out = {}
    for (v, b, c), r in sorted(by.items()):
        base = by.get(("A", b, base_chunk))
        if base is None or (v == "A" and c == base_chunk):
            continue
        rb, rv = base["step_ms"]["repeats_ms"], r["step_ms"]["repeats_ms"]
        out[f"{v}@b{b}c{c}"] = {
            "speedup_median": base["step_ms"]["median"] / r["step_ms"]["median"],
            "speedup_low": min(rb) / max(rv),
            "speedup_high": max(rb) / min(rv),
        }
    best = {}
    for b in sorted({r["batch"] for r in rows}):
        at = [r for r in rows if r["batch"] == b]
        top = min(at, key=lambda r: r["step_ms"]["median"])
        best[f"b{b}"] = {
            "variant": top["variant"],
            "chunk": top["chunk_size"],
            "sup_tok_s": top["supervised_tokens_per_s_median"],
        }
    return {"base_chunk": base_chunk, "speedup_vs_A": out, "fastest_by_batch": best}


def calibration_from_matrix(result: dict, parity_evidence: str = PARITY_REL) -> dict:
    """Policy calibration (rina.architecture.policy) from an exec_matrix result whose executions all passed
    opt05_parity. Pure function: the caller decides whether the parity evidence exists."""
    from rina.architecture.policy import CALIBRATION_SCHEMA

    rows = [
        {
            "variant": r["variant"],
            "execution": r["execution"],
            "batch": r["batch"],
            "seq": r["seq"],
            "step_ms_repeats": r["step_ms"]["repeats_ms"],
            "peak_bytes": r["peak_alloc_bytes"],
        }
        for r in result["rows"]
    ]
    seen, validated = set(), []
    for r in rows:
        k = json.dumps(r["execution"], sort_keys=True)
        if k not in seen:
            seen.add(k)
            validated.append({"execution": r["execution"], "parity_evidence": parity_evidence})
    return {
        "schema": CALIBRATION_SCHEMA,
        "device": result["device"],
        "precision": result["precision"],
        "torch": result.get("torch"),
        "validated": validated,
        "rows": rows,
    }


# ---- full optimizer step (SEPARATE job: constructs AdamW) -------------------------------------------------------
TRAIN_VARIANTS = ("A", "C", "D", "E", "F")
TRAIN_EFFECTIVE_BATCH = 64
TRAIN_SPLITS = (1, 2, 4)  # microbatches per optimizer step at the fixed effective batch
TRAIN_SEQ = 512
TRAIN_LR = 1e-3
TRAIN_WEIGHT_DECAY = 0.1


def _microbatches(device, seed, eff, k, seq, vocab):
    ids, valid, reset = (x.to(device) for x in _fixture(seed, eff, seq, vocab))
    n = eff // k
    return [(ids[i * n : (i + 1) * n], valid[i * n : (i + 1) * n], reset[i * n : (i + 1) * n]) for i in range(k)]


def _phase_ms(t, marks) -> dict:
    out: dict = {}
    for (_, a), (label, b) in zip(marks, marks[1:], strict=False):
        out[label] = out.get(label, 0.0) + t.ms(a, b)
    return out


def train_step_validation(
    device="cuda",
    variants=TRAIN_VARIANTS,
    eff=TRAIN_EFFECTIVE_BATCH,
    splits=TRAIN_SPLITS,
    seq=TRAIN_SEQ,
    warmup=2,
    iters=5,
    seed=0,
) -> dict:
    """SEPARATE, separately authorized. Throwaway random-init models, random-token test tensors, AdamW
    (lr 1e-3, wd 0.1, no schedule: a timing/equivalence harness, not a training recipe). Nothing is kept: the
    checkpoint round-trip uses a temporary directory that is deleted."""
    import os
    import tempfile

    import torch

    from rina.training.step import build, checkpoint_state, optimizer_state_bytes, restore_checkpoint, train_step

    cuda = device == "cuda"
    if cuda:
        _no_tf32()
    t = _Timer(device)
    timing = []
    for v in variants:
        overrides, impl = MATRIX_VARIANTS[v]
        for k in splits:
            model, opt = build(_cfg(overrides), device, TRAIN_LR, TRAIN_WEIGHT_DECAY, seed)
            mbs = _microbatches(device, seed, eff, k, seq, model.cfg.vocab)
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            phases, steps, sup = [], [], None
            for i in range(warmup + iters):
                out = train_step(model, opt, mbs, loss_impl=impl, clock=t)
                if i >= warmup:
                    ph = _phase_ms(t, out["marks"])
                    phases.append(ph)
                    steps.append(sum(ph.values()))
                    sup = int(out["supervised_tokens"])
            if not torch.isfinite(out["loss"]):
                raise RuntimeError(f"{v} k={k}: non-finite loss")
            fb = [p.get("forward", 0) + p.get("loss", 0) + p.get("backward", 0) for p in phases]
            med = _stats(steps)["median"]
            timing.append(
                {
                    "variant": v,
                    "label": MATRIX_LABELS[v],
                    "microbatches": k,
                    "microbatch_size": eff // k,
                    "effective_batch": eff,
                    "seq": seq,
                    "supervised_tokens_per_step": sup,
                    "full_step_ms": _stats(steps),
                    "forward_loss_backward_ms": _stats(fb),
                    "phase_ms_median": {
                        lb: _stats([p.get(lb, 0.0) for p in phases])["median"]
                        for lb in ("zero_grad", "forward", "loss", "backward", "activity", "release", "optimizer")
                    },
                    "effective_supervised_tokens_per_s": sup / (med / 1000.0),
                    "forward_backward_only_supervised_tokens_per_s": sup / (_stats(fb)["median"] / 1000.0),
                    "optimizer_state_bytes": optimizer_state_bytes(opt),
                    "param_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
                    "peak_alloc_bytes": torch.cuda.max_memory_allocated() if cuda else None,
                }
            )
            del model, opt
            if cuda:
                torch.cuda.empty_cache()

    # equivalence gates
    class _Capture:
        def __init__(self, m):
            self.m, self.grads = m, None

        def zero_grad(self, set_to_none=True):
            self.m.zero_grad(set_to_none=set_to_none)

        def step(self):
            self.grads = {n: None if p.grad is None else p.grad.clone() for n, p in self.m.named_parameters()}

    def grads_of(v, k, coef):
        model, _ = build(_cfg(MATRIX_VARIANTS[v][0]), device, seed=seed)
        cap = _Capture(model)
        train_step(
            model,
            cap,
            _microbatches(device, seed, eff, k, seq, model.cfg.vocab),
            loss_impl=MATRIX_VARIANTS[v][1],
            balance_coef=coef,
        )
        return cap.grads

    def compare(ga, gb):
        nones = sorted(n for n in ga if (ga[n] is None) != (gb[n] is None))
        worst = max(
            (_rel_l2(gb[n], ga[n]), n)
            for n in ga
            if ga[n] is not None and gb[n] is not None and float(ga[n].norm()) > 0
        )
        return {
            "none_set_mismatch": nones,
            "worst_rel_l2": worst[0],
            "param": worst[1],
            "ok": not nones and worst[0] <= MODEL_GRAD_REL_L2,
        }

    eq: dict = {"accumulation_ce_only": {}, "backend_vs_A": {}}
    for v in ("A", "E"):
        if v in variants:
            eq["accumulation_ce_only"][v] = compare(grads_of(v, 1, 0.0), grads_of(v, max(splits), 0.0))
    ref = grads_of("A", 2, 0.01)
    for v in variants:
        if v != "A":
            eq["backend_vs_A"][v] = compare(ref, grads_of(v, 2, 0.01))

    def run(v, n_steps, resume_at=None, tmp=None):
        model, opt = build(_cfg(MATRIX_VARIANTS[v][0]), device, TRAIN_LR, TRAIN_WEIGHT_DECAY, seed)
        for s in range(n_steps):
            if resume_at is not None and s == resume_at:
                path = os.path.join(tmp, "ckpt.pt")
                torch.save(checkpoint_state(model, opt, s), path)
                model, opt = build(_cfg(MATRIX_VARIANTS[v][0]), device, TRAIN_LR, TRAIN_WEIGHT_DECAY, seed + 1)
                restore_checkpoint(model, opt, torch.load(path, weights_only=True))
            mbs = _microbatches(device, seed + 100 + s, eff, 2, seq, model.cfg.vocab)
            train_step(model, opt, mbs, loss_impl=MATRIX_VARIANTS[v][1])
        return model, opt

    def max_diff(a, b):
        (ma, oa), (mb, ob) = a, b
        d = max(float((p - q).abs().max()) for p, q in zip(ma.parameters(), mb.parameters(), strict=True))
        sa, sb = oa.state_dict()["state"], ob.state_dict()["state"]
        if sa.keys() != sb.keys():
            return float("inf")
        for i in sa:
            for key in ("exp_avg", "exp_avg_sq", "step"):
                d = max(d, float((sa[i][key].float() - sb[i][key].float()).abs().max()))
        return d

    eq["checkpoint_resume"] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for v in ("A", "E"):
            if v not in variants:
                continue
            base = run(v, 4)
            again = run(v, 4)
            resumed = run(v, 4, resume_at=2, tmp=tmp)
            rr, res = max_diff(base, again), max_diff(base, resumed)
            eq["checkpoint_resume"][v] = {
                "run_to_run_max_abs": rr,
                "resume_vs_uninterrupted_max_abs": res,
                "bitwise_resume": res == 0.0,
                "ok": res <= rr,
            }
    gates = [x["ok"] for grp in eq.values() for x in grp.values()]
    eq["ok"] = all(gates)
    result = {
        "precision": "fp32 (TF32 off)",
        "optimizer": f"AdamW(lr={TRAIN_LR}, weight_decay={TRAIN_WEIGHT_DECAY}) on throwaway random-init models",
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "torch": str(torch.__version__),
        "timing": timing,
        "equivalence": eq,
    }
    if not eq["ok"]:
        raise RuntimeError(json.dumps(result, indent=2, default=str))
    return result
