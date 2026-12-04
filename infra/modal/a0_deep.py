"""A0-deep profiling body (First Intelligence, Objective 2). Imports no cloud SDK; returns one JSON-able record.

The registered job ``gpu_a0_deep`` (plan: infra/modal/a0_deep_plan.py) runs :func:`run` on ONE A100-80GB under its own
owner authorization. Questions: how to use the A100 substantially better for RiNA Genesis training, and what larger
configurations than F1 cost per training token (the capability side needs a fixed-USD training campaign; see
research/first-intelligence/a0/README.md). Every arm builds a THROWAWAY random-init Foundation and steps AdamW on
``torch.randint`` test tensors (``checks._fixture``): no data, no snapshot, no tokenizer, no checkpoint, weights
discarded, nothing written. Per arm: step time, tokens/s, peak memory, counted FLOPs and achieved TFLOP/s vs A100
peaks; for detail arms a torch.profiler kernel breakdown (categories, top kernels, Tensor Core share by kernel name,
launches, device-busy union vs wall, input-read bandwidth lower bounds); for parity arms a step-0 comparison against
FP32 (TF32 off) eager on identical weights and batch, judged by pre-registered tolerances (:data:`FP32_THRESHOLDS`
for FP32-class arms, research/foundation/bf16_thresholds.json for TF32/BF16 arms). Failed, OOM or timed-out arms are
recorded and the job continues; arms that cannot start within the internal budget are recorded as skipped.
"""

from __future__ import annotations

import contextlib
import gc
import json
import re
import signal
import statistics
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

SCHEMA = "a0-deep/1"
ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS_REL = "research/foundation/bf16_thresholds.json"
# NVIDIA A100 dense peaks (datasheet figures; not re-read this session [U]) and A100-SXM4-80GB HBM2e bandwidth.
A100_PEAK_TFLOPS = {"fp32": 19.5, "tf32": 156.0, "bf16": 312.0}
A100_80GB_HBM_GBPS = 2039.0
NOMINAL_PEAK = {"fp32": "fp32", "tf32": "tf32", "bf16sel": "bf16", "bf16": "bf16"}
BATCH, SEQ, WARMUP, STEPS, SEED = 64, 512, 3, 10, 0
MEMORY_BUDGET_BYTES = 60 * 2**30
RESERVE_S = {"eager": 20.0, "default": 150.0, "max-autotune-no-cudagraphs": 240.0}  # needed to START an arm
ARM_CAP_S = {"eager": 120.0, "default": 300.0, "max-autotune-no-cudagraphs": 420.0}  # per-arm alarm
BASE_EXEC = {
    "temporal_backend": "chunk_wy",
    "expert_backend": "grouped",
    "grouped_select": "index",
    "grouped_layout": "v2",
    "chunk_size": 64,
}  # the F2 acceptance execution path (A100-parity-validated)
SIZES = {  # head dim 64, hidden 2d, 8 experts, rank 16, V 8192 everywhere
    "d256": {},  # F1: 5,575,944 parameters
    "d384": {"width": 384, "heads": 6, "hidden": 768},
    "d512": {"width": 512, "heads": 8, "hidden": 1024},
    "d768": {"width": 768, "heads": 12, "hidden": 1536},
    "d256-L4": {"loops": 4},
    "d512-L4": {"width": 512, "heads": 8, "hidden": 1024, "loops": 4},
}
PRECISIONS = ("fp32", "tf32", "bf16sel", "bf16")
# Pre-registered step-0 parity tolerances vs FP32 eager. FP32-class: the architecture's FP32 operator gate (2e-4) and
# the A100 acceptance gradient gate (rel-L2 1e-3). TF32/BF16: the calibrated BF16 envelope (bf16_thresholds.json).
FP32_THRESHOLDS = {
    "ce_abs_diff": 2e-4,
    "balance_abs_diff": 2e-4,
    "route_flip_frac": 1e-3,
    "grad_rel_l2_global": 1e-3,
    "grad_rel_l2_max_param": 1e-3,
}
PARITY_KEYS = tuple(FP32_THRESHOLDS)


@dataclass(frozen=True)
class Arm:
    name: str
    group: str
    size: str = "d256"
    precision: str = "fp32"  # fp32 | tf32 (global TF32 matmuls) | bf16sel (§5-strict, FP32 head) | bf16 (BF16 head)
    optimizer: str = "single"  # single = engine.py (foreach=False) | foreach | fused
    loss: str = "ignore_index"  # ignore_index (foundation_loss) | chunked (rina.training.fused_ce)
    compile: str | None = None  # None | default | max-autotune-no-cudagraphs
    exec: tuple = ()  # (key, value) overrides of BASE_EXEC
    detail: bool = False
    parity: bool = False

    @property
    def kind(self) -> str:
        return self.compile or "eager"

    @property
    def recipe(self) -> str:
        return f"{self.precision}/{self.optimizer}/{self.loss}/{self.kind}"


BASELINE = "F1/fp32/engine"
SCALING_RECIPES = (("fp32", "single", "ignore_index"), ("tf32", "fused", "chunked"), ("bf16", "fused", "chunked"))


def _arms() -> tuple[Arm, ...]:
    a = [
        Arm(BASELINE, "baseline", detail=True, parity=True),  # parity vs itself: a sanity zero
        Arm("F1/tf32", "precision", precision="tf32", detail=True, parity=True),
        Arm("F1/bf16sel", "precision", precision="bf16sel", detail=True, parity=True),
        Arm("F1/bf16", "precision", precision="bf16", detail=True, parity=True),
        Arm("F1/fp32/foreach-adamw", "fusion", optimizer="foreach"),
        Arm("F1/fp32/fused-adamw", "fusion", optimizer="fused"),
        Arm("F1/fp32/fused-adamw+chunked-ce", "fusion", optimizer="fused", loss="chunked", detail=True, parity=True),
        Arm("F1/tf32/fast", "fusion", precision="tf32", optimizer="fused", loss="chunked", detail=True, parity=True),
        Arm("F1/bf16sel/fast", "fusion", precision="bf16sel", optimizer="fused", loss="chunked", parity=True),
        Arm("F1/bf16/fast", "fusion", precision="bf16", optimizer="fused", loss="chunked", detail=True, parity=True),
    ]
    for size in (s for s in SIZES if s != "d256"):
        for prec, opt, loss in SCALING_RECIPES:
            tag = "engine" if prec == "fp32" else "fast"
            a.append(Arm(f"{size}/{prec}/{tag}", "scaling", size, prec, opt, loss, parity=prec != "fp32"))
    for tb, ch, eb in (
        ("chunk_wy", 32, "grouped"),
        ("chunk_wy", 128, "grouped"),
        ("chunk", 64, "grouped"),
        ("chunk", 128, "grouped"),
        ("chunk_wy", 64, "loop"),
        ("chunk_wy", 128, "loop"),
    ):
        ex = (("temporal_backend", tb), ("chunk_size", ch), ("expert_backend", eb))
        a.append(Arm(f"F1/fp32/{tb}-C{ch}-{eb}", "backend", exec=ex, parity=True))
    a += [
        Arm("F1/fp32/compile", "compile", optimizer="fused", compile="default", detail=True, parity=True),
        Arm(
            "F1/bf16/compile",
            "compile",
            precision="bf16",
            optimizer="fused",
            compile="default",
            detail=True,
            parity=True,
        ),
        Arm(
            "F1/bf16/compile-max-autotune",
            "compile",
            precision="bf16",
            optimizer="fused",
            compile="max-autotune-no-cudagraphs",
            detail=True,
            parity=True,
        ),
    ]
    return tuple(a)


ARMS = _arms()


# ---------------------------------------------------------------------------------------------------- model pieces
def cfg_for(arm: Arm, cfg_overrides=None):
    from rina.architecture.config import FoundationConfig

    return FoundationConfig(**{**BASE_EXEC, **SIZES[arm.size], **dict(arm.exec), **(cfg_overrides or {})})


def set_precision(precision: str) -> None:
    import torch

    tf32 = precision == "tf32"  # BF16 arms keep TF32 off, so their FP32 parts are true FP32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")


def _objective_cls():
    import torch
    from torch import nn
    from torch.nn import functional as F

    from rina.architecture.foundation import foundation_loss
    from rina.training.fused_ce import foundation_loss_chunked

    class Objective(nn.Module):
        """ids, valid, reset -> (total, ce, balance, load). The tied head and CE are FP32 except in ``bf16``, where
        the head GEMM runs under BF16 autocast (the repo's gpu_bf16_calibration definition); CE is FP32 always."""

        def __init__(self, hidden_model, precision: str, loss: str, chunk_rows: int):
            super().__init__()
            self.model, self.precision, self.loss, self.chunk_rows = hidden_model, precision, loss, chunk_rows

        def forward(self, ids, valid, reset):
            amp = self.precision in ("bf16", "bf16sel")
            w = self.model.head_weight
            logits = None
            with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16, enabled=amp):
                hidden, _, bal, load = self.model(ids, reset=reset, valid=valid)
                if self.loss == "ignore_index" and self.precision == "bf16":
                    logits = F.linear(hidden, w)
            if self.loss == "chunked":
                mm = torch.bfloat16 if self.precision == "bf16" else None
                total, ce = foundation_loss_chunked(
                    hidden, w, bal, ids, valid, reset, chunk_rows=self.chunk_rows, matmul_dtype=mm
                )
            else:
                if logits is None:
                    logits = F.linear(hidden.float(), w)
                total, ce = foundation_loss(logits, bal, ids, valid, reset, impl="ignore_index")
            return total, ce, bal, load

    return Objective


def build(arm: Arm, device: str, cfg_overrides=None, chunk_rows: int = 4096, precision: str | None = None):
    import torch

    from rina.architecture.foundation import Foundation
    from rina.training.fused_ce import HiddenFoundation

    cfg = cfg_for(arm, cfg_overrides)
    torch.manual_seed(SEED)
    hm = HiddenFoundation(Foundation(cfg)).to(device)
    obj = _objective_cls()(hm, precision or arm.precision, arm.loss, chunk_rows)
    return cfg, obj


def _route_capture(obj):
    store: list = []
    h = obj.model.model.router.register_forward_hook(lambda m, i, o, s=store: s.append(o.detach().argmax(-1)))
    return store, h


def _fwd_bwd(call, obj, batch):
    """One forward+backward (no optimizer). Returns ce, balance, grads by parameter name, router choices."""
    obj.zero_grad(set_to_none=True)
    routes, h = _route_capture(obj)
    try:
        total, ce, bal, _ = call(*batch)
        total.backward()
    finally:
        h.remove()
    grads = {n: p.grad.detach().float().clone() for n, p in obj.named_parameters() if p.grad is not None}
    return float(ce.detach()), float(bal.detach()), grads, routes


def _rel_l2(a, b) -> float:
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def parity_metrics(ref, out, valid) -> dict:
    import torch

    (c0, b0, g0, r0), (c1, b1, g1, r1) = ref, out
    names = sorted(set(g0) | set(g1))
    z = lambda g, n, o: g[n] if n in g else torch.zeros_like(o[n])  # noqa: E731  (an unrouted expert: None == 0)
    a = torch.cat([z(g1, n, g0).flatten() for n in names])
    b = torch.cat([z(g0, n, g1).flatten() for n in names])
    per = [_rel_l2(z(g1, n, g0), z(g0, n, g1)) for n in names if float(z(g0, n, g1).norm()) > 0]
    flips = None
    if len(r0) and len(r0) == len(r1):
        flat = valid.reshape(-1)
        flips = sum(int((x[flat] != y[flat]).sum()) for x, y in zip(r0, r1, strict=True)) / (
            len(r0) * max(1, int(flat.sum()))
        )
    return {
        "ce_abs_diff": abs(c1 - c0),
        "balance_abs_diff": abs(b1 - b0),
        "route_flip_frac": flips,
        "grad_rel_l2_global": _rel_l2(a, b),
        "grad_rel_l2_max_param": max(per) if per else 0.0,
    }


def judge_parity(metrics: dict, precision: str, bf16_thresholds: dict) -> dict:
    thr = FP32_THRESHOLDS if precision == "fp32" else {k: bf16_thresholds[k] for k in PARITY_KEYS}
    checks = {k: (None if metrics[k] is None else bool(metrics[k] <= thr[k])) for k in PARITY_KEYS}
    return {
        "class": "fp32" if precision == "fp32" else "reduced (bf16_thresholds.json)",
        "thresholds": thr,
        "checks": checks,
        "ok": all(v is not False for v in checks.values()) and checks["ce_abs_diff"] is not None,
    }


def load_bf16_thresholds() -> dict:
    return json.loads((ROOT / THRESHOLDS_REL).read_text(encoding="utf-8"))["thresholds"]


# ---------------------------------------------------------------------------------------------- profile analysis
GEMM_RE = re.compile(r"gemm|cutlass|xmma|cublas|gemv|_mm_|triton_tem|bmm|matmul", re.I)
GEMM_OPS = {"aten::mm", "aten::bmm", "aten::addmm", "aten::baddbmm", "aten::addbmm", "aten::_scaled_mm"}
TENSOR_CORE_HINTS = ("tensorop", "16816", "1688", "tf32", "bf16", "fp16", "wmma", "hmma", "_mma", "s16816")
_RULES = (  # (category, substrings of the launching op or any ancestor); first match wins
    (
        "softmax_ce_logits",
        ("cross_entropy", "log_softmax", "nll_loss", "logsumexp", "_LinearCrossEntropy", "LogSoftmax"),
    ),
    ("gated_delta_solve_scan", ("solve_triangular", "triangular_solve", "cumprod", "Cumprod", "SolveTriangular")),
    ("embedding", ("embedding",)),
    (
        "moe_dispatch_gather_scatter",
        (
            "index_copy",
            "index_select",
            "scatter",
            "gather",
            "aten::index",
            "index_put",
            "cumsum",
            "_SelectRows",
            "IndexCopy",
            "IndexSelect",
            "IndexBackward",
            "Scatter",
            "Gather",
        ),
    ),  # fmt: skip
    ("router_softmax", ("softmax", "Softmax")),
    ("norms", ("rms_norm", "RmsNorm", "norm", "Norm", "normalize")),
)
_DTYPE_BYTES = {"float": 4, "double": 8, "c10::BFloat16": 2, "c10::Half": 2, "long int": 8, "int": 4, "bool": 1}


def is_tensor_core(kernel: str) -> bool:
    k = kernel.lower()
    return any(h in k for h in TENSOR_CORE_HINTS)


def classify(kernel: str, ancestry: list[str], shapes: list, vocab: int) -> str:
    """Category of one device kernel from its name and the names (innermost first) and input shapes of the CPU op
    that launched it and that op's ancestors. Order: clip, optimizer, copies, GEMM (head / recurrence / other),
    then op-name rules, compiled Triton, elementwise/other. Backward GEMMs of the recurrence run as 3-D bmm and land
    in gemm_other; the forward split is exact."""
    joined = " | ".join(ancestry)
    if "a0::clip" in joined:
        return "grad_clip"
    if "Optimizer." in joined or "a0::optimizer" in joined or "adam" in kernel.lower():
        return "optimizer"
    if kernel.startswith(("Memcpy", "Memset")) or "memcpy" in kernel.lower() or "memset" in kernel.lower():
        return "copy_memset"
    if GEMM_RE.search(kernel) or (ancestry and ancestry[0] in GEMM_OPS):
        dims = [d for s in shapes for d in (s or [])]
        if vocab in dims:
            return "gemm_head"
        if any(len(s or []) >= 4 for s in shapes):
            return "gemm_recurrence"
        return "gemm_other"
    for cat, keys in _RULES:
        if any(k in joined for k in keys):
            return cat
    if kernel.startswith("triton_"):
        return "compiled_triton_fused"
    return "elementwise_other"


def _bytes_in(e) -> int:
    total = 0
    for shape, dt in zip(e.input_shapes or [], getattr(e, "input_dtypes", None) or [], strict=False):
        if shape and dt in _DTYPE_BYTES:
            n = 1
            for d in shape:
                n *= d
            total += n * _DTYPE_BYTES[dt]
    return total


def analyze_profile(events, device: str, vocab: int, wall_ms: float, top: int = 25) -> dict:
    """Kernel table of one profiled step. CUDA: kernels linked to their launching op; CPU (dry run only): all
    CPU ops with their self CPU time stand in for kernels (labelled)."""
    from infra.modal import checks

    rows = []  # (kernel name, us, category, op name, bytes_in)
    cuda = device == "cuda"
    for e in events:
        if str(getattr(e, "device_type", "")).endswith("CUDA"):
            continue
        if cuda:
            items = [(k.name, float(k.duration)) for k in e.kernels]
        elif e.self_cpu_time_total > 0:  # self time excludes children: no double counting
            items = [(e.name, float(e.self_cpu_time_total))]
        else:
            items = []
        if not items:
            continue
        anc, shapes, p = [], [], e
        while p is not None:
            anc.append(p.name)
            shapes.extend(p.input_shapes or [])
            p = p.cpu_parent
        b = _bytes_in(e)
        for name, us in items:
            rows.append((name, us, classify(name, anc, shapes, vocab), e.name, b))
    out: dict = {"kernel_source": "cuda kernels" if cuda else "CPU DRY RUN: CPU ops (self time) stand in for kernels"}
    linked = sum(r[1] for r in rows)
    if cuda:
        dev = [e for e in events if str(getattr(e, "device_type", "")).endswith("CUDA")]
        stats = checks.device_interval_stats(dev)
        host = [str(e.name) for e in events if not str(getattr(e, "device_type", "")).endswith("CUDA")]
        out["device"] = {
            **stats,
            "busy_ms": stats["busy_union_us"] / 1000.0,
            "wall_ms": wall_ms,
            "busy_fraction": stats["busy_union_us"] / 1000.0 / wall_ms if wall_ms else None,
            "kernel_launch_api_calls": sum(host.count(k) for k in checks.LAUNCH_APIS),
            "sync_api_calls": {k: host.count(k) for k in checks.SYNC_APIS},
            "launch_api_cpu_ms": sum(e.self_cpu_time_total for e in events if "LaunchKernel" in str(e.name)) / 1e3,
            "unattributed_us": max(0.0, stats["busy_sum_us"] - linked),
        }
    cats: dict = {}
    for _, us, cat, _, _ in rows:
        c = cats.setdefault(cat, {"time_us": 0.0, "kernels": 0})
        c["time_us"] += us
        c["kernels"] += 1
    for c in cats.values():
        c["share"] = c["time_us"] / linked if linked else None
    out["categories"] = dict(sorted(cats.items(), key=lambda kv: -kv[1]["time_us"]))
    gemm = [r for r in rows if r[2].startswith("gemm")]
    tc = sum(r[1] for r in gemm if is_tensor_core(r[0]))
    g_us = sum(r[1] for r in gemm)
    out["gemm"] = {
        "time_us": g_us,
        "share_of_attributed": g_us / linked if linked else None,
        "tensor_core_time_us": tc,
        "tensor_core_frac_of_gemm": tc / g_us if g_us else None,
        "method": "kernel-name heuristic (tensorop/16816/1688/tf32/bf16/wmma/mma)",
    }
    agg: dict = {}
    for name, us, cat, _, _ in rows:
        k = agg.setdefault(name, {"calls": 0, "time_us": 0.0, "category": cat})
        k["calls"] += 1
        k["time_us"] += us
    out["top_kernels"] = [
        {"name": n[:160], **v, "avg_us": v["time_us"] / v["calls"], "tensor_core": is_tensor_core(n)}
        for n, v in sorted(agg.items(), key=lambda kv: -kv[1]["time_us"])[:top]
    ]
    ops: dict = {}
    for _, us, cat, op, b in rows:
        if cat.startswith("gemm") or cat == "copy_memset":
            continue
        o = ops.setdefault(op, {"category": cat, "time_us": 0.0, "bytes_in": 0})
        o["time_us"] += us
        o["bytes_in"] += b
    bw = []
    for op, v in sorted(ops.items(), key=lambda kv: -kv[1]["time_us"])[:10]:
        gbps = v["bytes_in"] / (v["time_us"] * 1e-6) / 1e9 if v["time_us"] and v["bytes_in"] else None
        bw.append({"op": op, **v, "input_read_GBps_lower_bound": gbps,
                   "frac_of_hbm_peak": gbps / A100_80GB_HBM_GBPS if gbps and cuda else None})  # fmt: skip
    out["memory_bound_ops"] = {
        "method": "bytes = input tensors read once (outputs not counted) / summed kernel time: a LOWER bound",
        "rows": bw,
    }
    out["attributed_time_us"] = linked
    return out


# ------------------------------------------------------------------------------------------------------ measuring
class ArmTimeout(Exception):
    pass


@contextlib.contextmanager
def _alarm(seconds):
    """SIGALRM-based per-arm deadline (main thread only; otherwise only the start reserves bound the arm)."""
    if seconds is None or threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
        yield False
        return

    def handler(signum, frame):
        raise ArmTimeout(f"arm exceeded its {seconds:.0f} s cap")

    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, max(float(seconds), 1.0))
    try:
        yield True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _sync(device):
    import torch

    if device == "cuda":
        torch.cuda.synchronize()


def _batches(cfg, device, batch, seq):
    from infra.modal import checks

    return [tuple(x.to(device) for x in checks._fixture(s, batch, seq, cfg.vocab)) for s in (1, 2)]


def _optimizer(params, kind: str):
    import torch

    kw = {"lr": 1e-3, "betas": (0.9, 0.95), "weight_decay": 0.1}
    if kind == "single":
        return torch.optim.AdamW(params, foreach=False, **kw)  # engine.py's setting
    if kind == "foreach":
        return torch.optim.AdamW(params, foreach=True, **kw)
    if kind == "fused":
        return torch.optim.AdamW(params, fused=True, **kw)
    raise ValueError(kind)


def _graph_breaks():
    try:
        from torch._dynamo.utils import counters

        gb = counters["graph_break"]
        return {"count": int(sum(gb.values())), "reasons": [str(k)[:200] for k, _ in gb.most_common(5)]}
    except Exception as exc:  # noqa: BLE001  (diagnostic only)
        return {"count": None, "error": str(exc)[:200]}


def measure(arm: Arm, device: str, *, batch=BATCH, seq=SEQ, warmup=WARMUP, steps=STEPS, cfg_overrides=None,
            chunk_rows=4096, bf16_thresholds=None, rates=None, persist=None) -> dict:  # fmt: skip
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    from torch.utils.flop_counter import FlopCounterMode

    from rina.architecture.foundation import target_mask

    cuda = device == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    cfg, obj = build(arm, device, cfg_overrides, chunk_rows)
    params = [p for p in obj.parameters()]
    batches = _batches(cfg, device, batch, seq)
    row: dict = {"arm": arm.name, **asdict(arm), "exec": dict(arm.exec), "recipe": arm.recipe, "config": cfg.to_dict(),
                 "params": sum(p.numel() for p in params)}  # fmt: skip
    supervised = statistics.mean(float(target_mask(*b).sum()) for b in (x for x in batches))
    parity = None
    if arm.parity:  # FP32 (TF32 off) eager reference on the same weights and batch
        set_precision("fp32")
        ref_arm = Arm("ref", "ref", arm.size)
        _, ref = build(ref_arm, device, cfg_overrides, chunk_rows)
        ref_out = _fwd_bwd(ref, ref, batches[0])
        del ref
    set_precision(arm.precision)
    call = obj
    if arm.compile:
        import torch._dynamo

        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        call = torch.compile(obj, mode=None if arm.compile == "default" else arm.compile)
    t0 = time.perf_counter()
    first = _fwd_bwd(call, obj, batches[0])  # compiles for compiled arms
    _sync(device)
    row["first_call_s"] = time.perf_counter() - t0
    if arm.compile:
        row["graph_breaks"] = _graph_breaks()
    if arm.parity:
        m = parity_metrics(ref_out, first, batches[0][1])
        parity = {"metrics": m, **judge_parity(m, arm.precision, bf16_thresholds or load_bf16_thresholds())}
        del ref_out
        if persist is not None:
            persist("parity", {"parity": parity, "first_call_s": row["first_call_s"]})
    del first
    obj.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False) as fc:  # eager: the same math the compiled graph runs
        total, *_ = obj(*batches[0])
        total.backward()
    flops = fc.get_total_flops()
    row["flops_by_op"] = {str(k): int(v) for k, v in fc.get_flop_counts().get("Global", {}).items()}
    obj.zero_grad(set_to_none=True)
    opt = _optimizer(params, arm.optimizer)
    grouped = cfg.expert_backend == "grouped"
    foundation = obj.model.model

    def step(b):
        opt.zero_grad(set_to_none=True)
        with record_function("a0::forward_loss"):
            total, _, _, load = call(*b)
        with record_function("a0::backward"):
            total.backward()
        if grouped:
            with record_function("a0::release"):
                foundation.release_unrouted_expert_grads(load)
        with record_function("a0::clip"):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        with record_function("a0::optimizer"):
            opt.step()
        return total.detach()

    times, host, losses = [], [], []
    for i in range(warmup + steps):
        _sync(device)
        t0 = time.perf_counter()
        losses.append(step(batches[i % 2]))
        t1 = time.perf_counter()
        _sync(device)
        t2 = time.perf_counter()
        if i >= warmup:
            times.append(t2 - t0)
            host.append(t1 - t0)
    finite = bool(torch.isfinite(torch.stack(losses)).all())
    med = statistics.median(times)
    tokens = batch * seq
    tflops = flops / med / 1e12
    usd_s = rates or {}
    row.update({
        "status": "ok" if finite else "nonfinite",
        "batch": batch, "seq": seq, "warmup": warmup, "timed_steps": steps,
        "step_s_median": med, "step_s_min": min(times), "step_s_max": max(times),
        "host_issue_s_median": statistics.median(host),
        "compile_s_estimate": (row["first_call_s"] - med) if arm.compile else None,
        "tokens_per_s": tokens / med, "supervised_tokens_per_s": supervised / med,
        "flops_per_step": flops, "flops_per_token": flops / tokens,
        "achieved_tflops": tflops,
        "util_vs_fp32_peak": tflops / A100_PEAK_TFLOPS["fp32"],
        "util_vs_nominal_peak": tflops / A100_PEAK_TFLOPS[NOMINAL_PEAK[arm.precision]],
        "nominal_peak": NOMINAL_PEAK[arm.precision],
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30 if cuda else None,
        "usd_per_1b_tokens": {k: v * 1e9 / (tokens / med) for k, v in usd_s.items()},
        "loss_first_last": [float(losses[0]), float(losses[-1])],
        "parity": parity,
    })  # fmt: skip
    row["eligible"] = eligible(row)
    if persist is not None:
        persist("timing", row)
    if arm.detail:
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
        _sync(device)
        with profile(activities=acts, record_shapes=True) as prof:
            t0 = time.perf_counter()
            step(batches[0])
            _sync(device)
            wall_ms = (time.perf_counter() - t0) * 1000.0
        row["profile"] = analyze_profile(list(prof.events()), device, cfg.vocab, wall_ms)
    return row


def eligible(row: dict) -> bool:
    """May this F1 arm be chosen as the training execution? Measured OK, and either passed its pre-registered step-0
    parity, or differs from the FP32 engine baseline only in the AdamW implementation (same algorithm)."""
    if row.get("status") != "ok":
        return False
    if row.get("parity") is not None:
        return bool(row["parity"]["ok"])
    return row["precision"] == "fp32" and row["loss"] == "ignore_index" and row["compile"] is None and not row["exec"]


def summarize(rows: list[dict]) -> dict:
    """Pre-registered decision inputs (README §Decision rules). Pure function of the rows."""
    ok = [r for r in rows if r.get("status") == "ok"]
    base = next((r for r in ok if r["arm"] == BASELINE), None)
    f1 = [r for r in ok if r["size"] == "d256" and r.get("eligible")]

    def best(rs):
        return max(rs, key=lambda r: r["tokens_per_s"]) if rs else None

    def brief(r):
        if r is None:
            return None
        return {
            "arm": r["arm"],
            "recipe": r["recipe"],
            "exec": r["exec"],
            "tokens_per_s": r["tokens_per_s"],
            "speedup_vs_baseline": r["tokens_per_s"] / base["tokens_per_s"] if base else None,
            "peak_memory_gib": r["peak_memory_gib"],
            "usd_per_1b_tokens": r["usd_per_1b_tokens"],
        }

    scaling: dict = {}
    for r in ok:
        if r["group"] not in ("scaling", "baseline", "fusion") or r["compile"] or r["exec"]:
            continue
        key = f"{r['precision']}/{r['optimizer']}/{r['loss']}"
        if (r["precision"], r["optimizer"], r["loss"]) not in SCALING_RECIPES:
            continue
        scaling.setdefault(key, {})[r["size"]] = {
            "params": r["params"],
            "tokens_per_s": r["tokens_per_s"],
            "step_s_median": r["step_s_median"],
            "achieved_tflops": r["achieved_tflops"],
            "peak_memory_gib": r["peak_memory_gib"],
            "usd_per_1b_tokens": r["usd_per_1b_tokens"],
            "parity_ok": None if r["parity"] is None else r["parity"]["ok"],
        }
    for sizes in scaling.values():
        ref = sizes.get("d256")
        for v in sizes.values():
            v["cost_per_token_vs_d256"] = ref["tokens_per_s"] / v["tokens_per_s"] if ref else None
            v["params_vs_d256"] = v["params"] / ref["params"] if ref else None
    return {
        "baseline": brief(base),
        "best_f1_eligible": brief(best(f1)),
        "best_f1_fp32_class": brief(best([r for r in f1 if r["precision"] == "fp32"])),
        "best_f1_by_precision": {p: brief(best([r for r in f1 if r["precision"] == p])) for p in PRECISIONS},
        "parity_failures": [r["arm"] for r in ok if r["parity"] is not None and not r["parity"]["ok"]],
        "not_ok": [{"arm": r["arm"], "status": r.get("status"), "error": r.get("error")} for r in rows if r not in ok],
        "scaling": scaling,
    }


def run(device: str = "cuda", arms=None, *, batch=BATCH, seq=SEQ, warmup=WARMUP, steps=STEPS, cfg_overrides=None,
        chunk_rows=4096, time_budget_s=None, hard_deadline_s=None) -> dict:  # fmt: skip
    """Measure every selected arm in priority order; never raises for an arm (the record says what happened)."""
    import shutil

    import torch

    from infra.modal import a0_deep_plan

    start = time.monotonic()
    budget = a0_deep_plan.INTERNAL_BUDGET_S if time_budget_s is None else time_budget_s
    deadline = a0_deep_plan.HARD_DEADLINE_S if hard_deadline_s is None else hard_deadline_s
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, MEMORY_BUDGET_BYTES / total))
    thresholds = load_bf16_thresholds()
    rates = a0_deep_plan.train_usd_per_second()
    selected = [a for a in ARMS if arms is None or a.name in arms]
    rows, skipped, alarm_armed = [], [], None
    for arm in selected:
        elapsed = time.monotonic() - start
        if budget - elapsed < RESERVE_S[arm.kind]:
            skipped.append(
                {"arm": arm.name, "reason": f"{budget - elapsed:.0f} s left < reserve {RESERVE_S[arm.kind]} s"}
            )
            continue
        cap = min(ARM_CAP_S[arm.kind], deadline - elapsed)
        t0 = time.monotonic()
        try:
            with _alarm(cap) as armed:
                alarm_armed = armed
                row = measure(arm, device, batch=batch, seq=seq, warmup=warmup, steps=steps,
                              cfg_overrides=cfg_overrides, chunk_rows=chunk_rows, bf16_thresholds=thresholds,
                              rates=rates)  # fmt: skip
        except ArmTimeout as exc:
            row = {"arm": arm.name, **asdict(arm), "status": "timeout", "error": str(exc)}
        except torch.OutOfMemoryError as exc:
            row = {"arm": arm.name, **asdict(arm), "status": "oom", "error": str(exc)[:500]}
        except Exception as exc:  # noqa: BLE001  (recorded; the next arm still runs)
            row = {"arm": arm.name, **asdict(arm), "status": "error", "error": f"{type(exc).__name__}: {exc}"[:800]}
        row["arm_wall_s"] = time.monotonic() - t0
        rows.append(row)
        # Stream every finished arm to the log at once: a provider timeout can no longer discard measured arms
        # (run 47411773222 lost every arm that way). The CI log (a0.out) keeps these lines as evidence.
        print("A0_ARM " + json.dumps(row, default=str, allow_nan=True), flush=True)
        set_precision("fp32")
        if arm.compile:
            torch._dynamo.reset()
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    try:
        import triton

        triton_version = triton.__version__
    except ImportError:
        triton_version = None
    return {
        "ok": any(r["arm"] == BASELINE and r.get("status") == "ok" for r in rows),
        "schema": SCHEMA,
        "device": device,
        "protocol": {
            "batch": batch,
            "seq": seq,
            "warmup": warmup,
            "timed_steps": steps,
            "seed": SEED,
            "data": "torch.randint test tensors (infra.modal.checks._fixture: padding + resets); no data",
            "base_exec": BASE_EXEC,
            "cfg_overrides": cfg_overrides,
            "chunk_rows": chunk_rows,
            "optimizer": "AdamW lr 1e-3 betas (0.9, 0.95) wd 0.1, clip 1.0 (throwaway)",
            "tokens": "tokens/s counts all B*T positions; supervised_tokens_per_s counts target_mask",
            "internal_budget_s": budget,
            "hard_deadline_s": deadline,
            "per_arm_alarm": alarm_armed,
            "memory_budget_bytes": MEMORY_BUDGET_BYTES if device == "cuda" else None,
        },  # fmt: skip
        "peaks": {"tflops": A100_PEAK_TFLOPS, "hbm_GBps": A100_80GB_HBM_GBPS, "source": "NVIDIA datasheet [U]"},
        "pricing": {"usd_per_second": rates, "container": a0_deep_plan.TRAIN_CONTAINER, "basis": "plan.py list prices"},
        "thresholds": {"fp32": FP32_THRESHOLDS, "reduced": {k: thresholds[k] for k in PARITY_KEYS}},
        "environment": {
            "torch": torch.__version__,
            "triton": triton_version,
            "cc": shutil.which("gcc") or shutil.which("cc"),
        },
        "arms": rows,
        "skipped": skipped,
        "summary": summarize(rows),
        "elapsed_s": time.monotonic() - start,
    }


DRYRUN = {  # tiny CPU shapes: proves the body runs end to end; NOT A100 evidence
    "batch": 2,
    "seq": 64,
    "warmup": 0,
    "steps": 2,
    "cfg_overrides": {"vocab": 512, "width": 64, "heads": 1, "hidden": 128},
    "chunk_rows": 37,
}


def main(argv=None) -> None:
    import argparse

    p = argparse.ArgumentParser(description="CPU dry run of the A0-deep body (no GPU, no cloud)")
    p.add_argument("--cpu-dryrun", required=True, metavar="OUT")
    p.add_argument("--arms", nargs="*", default=None)
    args = p.parse_args(argv)
    rec = run("cpu", args.arms, time_budget_s=1e9, hard_deadline_s=1e9, **DRYRUN)
    out = {
        "label": "CPU DRY RUN on tiny shapes (width 64, vocab 512, batch 2, seq 64, 2 steps): proves the job body "
        "executes and emits the schema. NOT A100 evidence; no number here is a GPU measurement.",
        "dryrun_settings": DRYRUN,
        "record": rec,
    }
    Path(args.cpu_dryrun).write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    print(args.cpu_dryrun, "ok:", rec["ok"], "arms:", len(rec["arms"]), "skipped:", len(rec["skipped"]))


if __name__ == "__main__":
    main()
