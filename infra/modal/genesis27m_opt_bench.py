# ruff: noqa: E501
"""Bounded A100-80GB optimization benchmark, step-0 parity, and real-data multi-step parity for Genesis 27M.

Runs directly via ``modal run -m infra.modal.genesis27m_opt_bench`` under the 2026-12-05 owner-authorized
$10.00 Genesis 27M budget. Persists every completed arm incrementally to Modal volume ``nz-genesis27m``.
"""

from __future__ import annotations

import gc
import importlib.metadata
import json
import math
import os
import statistics
import time
from pathlib import Path

import modal
from infra.modal.plan import GPU_ID_A100_80GB

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")
SNAPSHOT_ID = "217e858ec352ec1e3eea65a747dc435e80a0d707cbe4ee0066ea3f7729cfb121"
TOKENIZER_NAME = "tokenizer-bpe8192-a1"

ENV = {
    "PYTHONHASHSEED": "0",
    "PYTHONPATH": "/repo/src:/repo",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
}

app = modal.App("nightfall-zero-genesis27m-opt-bench")

if modal.is_local():
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("gcc", "g++", "git")
        .uv_sync(str(ROOT), extras=["neural", "tokenizer", "cloud", "dev"], frozen=True, extra_options="--no-install-project")
        .run_commands(
            "printf 'torch==2.15.0\\ntriton==3.9.0\\n' > /tmp/c.txt"
            " && /.uv/uv pip install --python /.uv/.venv/bin/python -c /tmp/c.txt flash-linear-attention liger-kernel"
            " && (/.uv/uv pip install --python /.uv/.venv/bin/python -c /tmp/c.txt cut-cross-entropy || true)"
            " && rm -f /tmp/c.txt /.uv/pyproject.toml /.uv/uv.lock"
        )
        .env(ENV)
        .workdir("/repo")
    )
    for _dir in ("src", "infra", "scripts", "configs", "research/foundation", "tests"):
        image = image.add_local_dir(ROOT / _dir, f"/repo/{_dir}")
    image = image.add_local_file(ROOT / "pyproject.toml", "/repo/pyproject.toml").add_local_file(
        ROOT / "uv.lock", "/repo/uv.lock"
    )
    # Owner-frozen manifest of snapshot 217e858e... (metadata only, no corpus text). The volume's copy has the same
    # corpus.parquet but different created_at/git_commit bytes, so the job pairs this manifest with the volume's parquet.
    image = image.add_local_file(
        ROOT / "data/f3/snapshots/217e858ec352ec1e3eea65a747dc435e80a0d707cbe4ee0066ea3f7729cfb121/manifest.json",
        "/repo/frozen_snapshot_manifest.json",
    )
else:
    image = modal.Image.debian_slim(python_version="3.11")

output_volume = modal.Volume.from_name("nz-genesis27m", create_if_missing=True)
snapshots_volume = modal.Volume.from_name("nz-snapshots").read_only()
tokenizers_volume = modal.Volume.from_name("nz-tokenizers").read_only()


def _check_a100():
    import torch

    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_properties(0).name:
        raise RuntimeError("benchmark requires NVIDIA A100-80GB")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory < 75 * 1024**3:
        raise RuntimeError("benchmark requires 80 GB A100")
    return gpu


def _pkg_info() -> dict:
    info = {}
    for name in ("torch", "triton", "flash-linear-attention", "liger-kernel", "cut-cross-entropy"):
        try:
            meta = importlib.metadata.metadata(name)
            info[name] = {"version": meta.get("Version"), "license": meta.get("License") or meta.get("License-Expression")}
        except importlib.metadata.PackageNotFoundError:
            info[name] = None
    return info


def _set_precision(precision: str) -> None:
    import torch

    tf32 = precision == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")


def _rel_l2(a, b) -> float:
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def _max_abs(a, b) -> float:
    return float((a - b).abs().max())


def _test_temporal_backends() -> dict:
    import torch

    from rina.architecture.temporal import gated_delta

    results = {}
    device = "cuda"
    torch.manual_seed(42)
    b, h, t, d = 4, 10, 512, 64

    cases = []
    # Case 1: clean inputs, no resets, no padding
    q = torch.nn.functional.normalize(torch.randn(b, h, t, d, device=device), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(b, h, t, d, device=device), dim=-1)
    v = torch.randn(b, h, t, d, device=device) * 0.5
    alpha = torch.sigmoid(torch.randn(b, h, t, device=device) + 2.0)
    beta = torch.sigmoid(torch.randn(b, h, t, device=device))
    s0 = torch.randn(b, h, d, d, device=device) * 0.1
    cases.append(("clean", q, k, v, alpha, beta, s0, None, None))

    # Case 2: resets at chunk boundaries + mid-chunk + t=0
    reset = torch.zeros(b, t, dtype=torch.bool, device=device)
    reset[:, 0] = True
    reset[:, 63] = True
    reset[:, 64] = True
    reset[:, 65] = True
    reset[:, 255] = True
    valid = torch.ones(b, t, dtype=torch.bool, device=device)
    valid[1, 450:] = False
    valid[3, 300:310] = False
    cases.append(("reset_pad", q, k, v, alpha, beta, s0, reset, valid))

    # Reference outputs + grads in FP64
    for cname, cq, ck, cv, ca, cb, cs, creset, cvalid in cases:
        ref_inputs = [x.detach().double().requires_grad_(True) for x in (cq, ck, cv, ca, cb, cs)]
        ry, rs = gated_delta(*ref_inputs, reset=creset, valid=cvalid, backend="reference")
        cot_y = torch.randn_like(ry)
        cot_s = torch.randn_like(rs)
        (ry * cot_y).sum().add((rs * cot_s).sum()).backward()
        r_grads = [x.grad.detach().float() for x in ref_inputs]

        for backend, io_dt in (("chunk_wy", None), ("triton_wy", None), ("fla", None), ("fla", torch.bfloat16)):
            key = f"{cname}/{backend}" + ("_bf16io" if io_dt is not None else "")
            try:
                cur_inputs = [x.detach().float().requires_grad_(True) for x in (cq, ck, cv, ca, cb, cs)]
                y, s = gated_delta(*cur_inputs, reset=creset, valid=cvalid, backend=backend, io_dtype=io_dt)
                (y * cot_y.float()).sum().add((s * cot_s.float()).sum()).backward()
                c_grads = [x.grad.detach().float() for x in cur_inputs]
                m_mask = cvalid[:, None, :, None].expand_as(y) if cvalid is not None else slice(None)
                y_err = _rel_l2(y[m_mask].float(), ry[m_mask].float())
                s_err = _rel_l2(s.float(), rs.float())
                g_errs = [_rel_l2(cg, rg) for cg, rg in zip(c_grads, r_grads, strict=True)]
                results[key] = {
                    "ok": bool(torch.isfinite(y).all() and torch.isfinite(s).all() and all(math.isfinite(g) for g in g_errs)),
                    "y_rel_l2": y_err,
                    "s_rel_l2": s_err,
                    "max_grad_rel_l2": max(g_errs),
                    "grad_rel_l2_by_input": g_errs,
                }
            except Exception as exc:
                results[key] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return results


def _test_expert_backends() -> dict:
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.dispatch import grouped_mm_expert_update, loop_expert_update, stacked_expert_weights
    from rina.architecture.foundation import RinaExpert

    results = {}
    cfg = FoundationConfig(width=640, heads=10, experts=8, hidden=1280, rank=16)
    device = "cuda"
    torch.manual_seed(7)
    experts = torch.nn.ModuleList(RinaExpert(cfg) for _ in range(cfg.experts)).to(device)
    # Give plastic_b small nonzero values so plastic path is exercised too
    with torch.no_grad():
        for e in experts:
            e.plastic_b.weight.normal_(0, 0.01)

    n, d = 8192, cfg.width
    z = torch.randn(n, d, device=device)
    w = torch.rand(n, device=device)
    valid = torch.ones(n, dtype=torch.bool, device=device)
    valid[-123:] = False

    routings = {
        "balanced": torch.randint(0, cfg.experts, (n,), device=device),
        "empty_experts": torch.tensor([0, 1, 3, 4, 6, 7], device=device)[torch.randint(0, 6, (n,), device=device)],
        "collapsed": torch.full((n,), 3, dtype=torch.long, device=device),
    }

    for rname, idx in routings.items():
        z_ref = z.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        for p in experts.parameters():
            p.grad = None
        out_ref = loop_expert_update(z_ref, idx, w_ref, valid, experts)
        cot = torch.randn_like(out_ref)
        (out_ref * cot).sum().backward()
        ref_z_grad = z_ref.grad.detach().clone()
        ref_w_grad = w_ref.grad.detach().clone()
        ref_p_grads = {i: [p.grad.detach().clone() if p.grad is not None else None for p in ex.parameters()] for i, ex in enumerate(experts)}

        for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            key = f"{rname}/grouped_mm/{dt_name}"
            try:
                z_cur = z.detach().to(dt).requires_grad_(True)
                w_cur = w.detach().clone().requires_grad_(True)
                for p in experts.parameters():
                    p.grad = None
                w1, w2 = stacked_expert_weights(experts)
                out_cur = grouped_mm_expert_update(z_cur, idx, w_cur, valid, w1, w2, cfg.hidden)
                (out_cur * cot.to(dt)).sum().backward()
                out_err = _rel_l2(out_cur.float(), out_ref.float())
                zg_err = _rel_l2(z_cur.grad.float(), ref_z_grad)
                wg_err = _rel_l2(w_cur.grad.float(), ref_w_grad)
                pg_errs = []
                for i, ex in enumerate(experts):
                    for cp, rp in zip(ex.parameters(), ref_p_grads[i], strict=True):
                        if rp is None:
                            pg_errs.append(0.0 if cp.grad is None else float(cp.grad.abs().max()))
                        else:
                            pg_errs.append(_rel_l2(cp.grad.float(), rp))
                results[key] = {
                    "ok": bool(torch.isfinite(out_cur).all()),
                    "out_rel_l2": out_err,
                    "z_grad_rel_l2": zg_err,
                    "w_grad_rel_l2": wg_err,
                    "max_param_grad_err": max(pg_errs),
                }
            except Exception as exc:
                results[key] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return results


def _test_loss_backends() -> dict:
    import torch
    from torch.nn import functional as F

    from rina.architecture.foundation import foundation_loss
    from rina.training.fused_ce import foundation_loss_fused

    results = {}
    device = "cuda"
    torch.manual_seed(9)
    b, t, d, v = 16, 512, 640, 8192
    hidden = torch.randn(b, t, d, device=device) * 0.5
    weight = torch.randn(v, d, device=device) * 0.02
    ids = torch.randint(0, v, (b, t), device=device)
    valid = torch.ones(b, t, dtype=torch.bool, device=device)
    valid[0, 400:] = False
    reset = torch.zeros(b, t, dtype=torch.bool, device=device)
    reset[:, 0] = True
    reset[2, 200] = True
    bal = torch.tensor(1.05, device=device)

    href = hidden.detach().clone().requires_grad_(True)
    wref = weight.detach().clone().requires_grad_(True)
    tot_ref, ce_ref = foundation_loss(F.linear(href, wref), bal, ids, valid, reset, impl="ignore_index")
    tot_ref.backward()
    gh_ref, gw_ref = href.grad.detach(), wref.grad.detach()

    for backend, mm in (
        ("chunked", None),
        ("chunked", torch.bfloat16),
        ("liger", None),
        ("liger", torch.bfloat16),
        ("cce", torch.bfloat16),
    ):
        key = f"{backend}/" + ("bf16" if mm is not None else "fp32")
        try:
            hcur = hidden.detach().to(mm or torch.float32).requires_grad_(True)
            wcur = weight.detach().clone().requires_grad_(True)
            tot_cur, ce_cur = foundation_loss_fused(hcur, wcur, bal, ids, valid, reset, backend=backend, matmul_dtype=mm)
            tot_cur.backward()
            # Also test all-invalid zero count
            h0 = hidden[:1, :4].detach().to(mm or torch.float32).requires_grad_(True)
            w0 = weight.detach().clone().requires_grad_(True)
            z_tot, z_ce = foundation_loss_fused(
                h0, w0, torch.tensor(0.0, device=device), ids[:1, :4], torch.zeros(1, 4, dtype=torch.bool, device=device), reset[:1, :4], backend=backend, matmul_dtype=mm
            )
            z_tot.backward()
            results[key] = {
                "ok": bool(torch.isfinite(ce_cur) and float(z_ce) == 0.0),
                "ce_abs_diff": abs(float(ce_cur) - float(ce_ref)),
                "h_grad_rel_l2": _rel_l2(hcur.grad.float(), gh_ref),
                "w_grad_rel_l2": _rel_l2(wcur.grad.float(), gw_ref),
                "zero_count_ce": float(z_ce),
            }
        except Exception as exc:
            results[key] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return results


def _build_g27m(temporal_backend: str, expert_backend: str, device: str = "cuda"):
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation

    cfg = FoundationConfig(
        vocab=8192,
        width=640,
        heads=10,
        experts=8,
        hidden=1280,
        rank=16,
        loops=2,
        temporal_schedule="interleaved",
        temporal_backend=temporal_backend,
        expert_backend=expert_backend,
        chunk_size=64,
        grouped_select="index",
        grouped_layout="v2",
        grouped_blocks_per_expert=8,
        gate_init="multiscale",
        embed_std=0.02,
        train_seq_len=512,
    )
    torch.manual_seed(20261204)
    torch.cuda.manual_seed_all(20261204)
    return cfg, Foundation(cfg).to(device)


def _step0_model_parity() -> dict:
    import torch

    from rina.architecture.foundation import foundation_loss
    from rina.training.fused_ce import foundation_loss_fused

    bf16_thr = json.loads((ROOT / "research/foundation/bf16_thresholds.json").read_text(encoding="utf-8"))["thresholds"]
    device = "cuda"
    b, t = 16, 512
    gen = torch.Generator(device=device).manual_seed(123)
    ids = torch.randint(2, 8192, (b, t), device=device, generator=gen)
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[1, 460:] = False
    reset = torch.zeros_like(valid)
    reset[:, 0] = True
    reset[3, 128] = True
    reset[7, 300] = True

    def run_one(precision: str, temporal_backend: str, expert_backend: str, loss_backend: str):
        _set_precision(precision)
        _, model = _build_g27m(temporal_backend, expert_backend, device)
        model.train()
        model.zero_grad(set_to_none=True)
        routes = []
        h = model.router.register_forward_hook(lambda m, i, o, s=routes: s.append(o.detach().argmax(-1)))
        try:
            amp = precision in ("bf16_sel", "bf16_sel_fp32head")
            mm = torch.bfloat16 if precision == "bf16_sel" else None
            if precision in ("fp32", "tf32") and loss_backend == "ignore_index":
                logits, state, bal, _ = model(ids, valid=valid, reset=reset)
                tot, ce = foundation_loss(logits, bal, ids, valid, reset, balance_coef=0.01, impl="ignore_index")
            else:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                    hidden, state, bal, _ = model.forward_hidden(ids, valid=valid, reset=reset)
                tot, ce = foundation_loss_fused(
                    hidden, model.embedding.weight, bal, ids, valid, reset, balance_coef=0.01, backend=loss_backend, matmul_dtype=mm
                )
            tot.backward()
        finally:
            h.remove()
        grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
        # Verify plastic_a has zero grad at init when plastic_b == 0
        pa_max = max(float(g.abs().max()) for n, g in grads.items() if "plastic_a" in n)
        return float(ce.detach()), float(bal.detach()), state.detach().float(), grads, routes, pa_max

    ref = run_one("fp32", "chunk_wy", "grouped", "ignore_index")
    c0, b0, s0, g0, r0, pa0 = ref
    out = {"ref_ce": c0, "ref_balance": b0, "ref_plastic_a_max_grad": pa0, "arms": {}}
    configs = [
        ("tf32/chunk_wy/grouped/ignore_index", "tf32", "chunk_wy", "grouped", "ignore_index"),
        ("bf16_sel_fp32head/triton_wy/grouped/chunked", "bf16_sel_fp32head", "triton_wy", "grouped", "chunked"),
        ("bf16_sel/triton_wy/grouped/chunked", "bf16_sel", "triton_wy", "grouped", "chunked"),
        ("bf16_sel/triton_wy/grouped_mm/liger", "bf16_sel", "triton_wy", "grouped_mm", "liger"),
        ("bf16_sel/fla/grouped_mm/liger", "bf16_sel", "fla", "grouped_mm", "liger"),
        ("bf16_sel/fla/grouped/liger", "bf16_sel", "fla", "grouped", "liger"),
        ("bf16_sel/fla/grouped_mm/chunked", "bf16_sel", "fla", "grouped_mm", "chunked"),
        ("bf16_sel_fp32head/fla/grouped_mm/liger", "bf16_sel_fp32head", "fla", "grouped_mm", "liger"),
    ]
    flat = valid.reshape(-1)
    for label, prec, tb, eb, lb in configs:
        try:
            c1, b1, s1, g1, r1, pa1 = run_one(prec, tb, eb, lb)
            names = sorted(set(g0) | set(g1))
            z = lambda g, n, o: g[n] if n in g else torch.zeros_like(o[n])  # noqa: E731
            a = torch.cat([z(g1, n, g0).flatten() for n in names])
            bv = torch.cat([z(g0, n, g1).flatten() for n in names])
            per = [_rel_l2(z(g1, n, g0), z(g0, n, g1)) for n in names if float(z(g0, n, g1).norm()) > 0]
            flips = sum(int((x[flat] != y[flat]).sum()) for x, y in zip(r0, r1, strict=True)) / (len(r0) * int(flat.sum()))
            m = {
                "ce_abs_diff": abs(c1 - c0),
                "balance_abs_diff": abs(b1 - b0),
                "state_rel_l2": _rel_l2(s1, s0),
                "route_flip_frac": flips,
                "grad_rel_l2_global": _rel_l2(a, bv),
                "grad_rel_l2_max_param": max(per),
                "plastic_a_init_max_grad": pa1,
            }
            thr = {k: bf16_thr[k] for k in ("ce_abs_diff", "balance_abs_diff", "state_rel_l2", "route_flip_frac", "grad_rel_l2_global", "grad_rel_l2_max_param")}
            ok = all(m[k] <= thr[k] for k in thr) and pa1 == 0.0
            out["arms"][label] = {"ok": ok, "metrics": m}
        except Exception as exc:
            out["arms"][label] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return out


def _bench_step(
    *,
    name: str,
    precision: str,
    temporal_backend: str,
    expert_backend: str,
    loss_backend: str,
    optimizer_mode: str,
    batch_size: int,
    compile_mode: str | None = None,
    use_cudagraph: bool = False,
    warmup: int = 8,
    steps: int = 25,
    do_profile: bool = False,
) -> dict:
    import torch

    from rina.architecture.foundation import foundation_loss
    from rina.training.fused_ce import foundation_loss_fused

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    _set_precision(precision)
    device = "cuda"
    seq_len = 512
    cfg, model = _build_g27m(temporal_backend, expert_backend, device)
    model.train()

    router = [p for n, p in model.named_parameters() if n.startswith("router.")]
    other = [p for n, p in model.named_parameters() if not n.startswith("router.")]
    groups = [{"params": other, "lr": 4e-4}, {"params": router, "lr": 4e-4}]
    if optimizer_mode == "single":
        opt = torch.optim.AdamW(groups, lr=4e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, foreach=False)
    elif optimizer_mode == "fused":
        opt = torch.optim.AdamW(
            groups, lr=4e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, fused=True, capturable=use_cudagraph
        )
    else:
        raise ValueError(optimizer_mode)

    # Pinned CPU batch to include realistic H2D transfer cost
    gen = torch.Generator(device="cpu").manual_seed(20261204)
    ids_cpu = torch.randint(2, cfg.vocab, (batch_size, seq_len), dtype=torch.long, generator=gen).pin_memory()
    valid_cpu = torch.ones((batch_size, seq_len), dtype=torch.bool).pin_memory()
    reset_cpu = torch.zeros((batch_size, seq_len), dtype=torch.bool).pin_memory()
    sup_tokens = batch_size * (seq_len - 1)
    tot_tokens = batch_size * seq_len

    amp = precision in ("bf16_sel", "bf16_sel_fp32head")
    mm = torch.bfloat16 if precision == "bf16_sel" else None
    grouped = expert_backend in ("grouped", "grouped_mm")
    use_hidden = amp or loss_backend != "ignore_index" or compile_mode is not None or use_cudagraph

    fwd_fn = torch.compile(model.forward_hidden, mode=compile_mode) if compile_mode else model.forward_hidden

    if use_cudagraph:
        static_ids = ids_cpu.to(device)
        static_valid = valid_cpu.to(device)
        static_reset = reset_cpu.to(device)

        def run_step_body(ids_d, valid_d, reset_d):
            opt.zero_grad(set_to_none=False)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                hidden, _, bal, load = model.forward_hidden(ids_d, valid=valid_d, reset=reset_d)
            tot, ce = foundation_loss_fused(
                hidden, model.embedding.weight, bal, ids_d, valid_d, reset_d, balance_coef=0.01, backend=loss_backend, matmul_dtype=mm
            )
            tot.backward()
            if grouped:
                # GPU-only mask (no .tolist() host sync inside graph): unrouted experts get exact 0 grad
                active = (load.detach() != 0).any(0)
                for i, ex in enumerate(model.experts):
                    flag = active[i]
                    for p in ex.parameters():
                        if p.grad is not None:
                            p.grad.mul_(flag)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            return ce

        # Warmup on side stream before CUDA graph capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                run_step_body(static_ids, static_valid, static_reset)
        torch.cuda.current_stream().wait_stream(s)

        t_cap0 = time.perf_counter()
        g = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=False)
        with torch.cuda.graph(g):
            static_ce = run_step_body(static_ids, static_valid, static_reset)
        torch.cuda.synchronize()
        compile_s = time.perf_counter() - t_cap0

        def one_step():
            static_ids.copy_(ids_cpu, non_blocking=True)
            static_valid.copy_(valid_cpu, non_blocking=True)
            static_reset.copy_(reset_cpu, non_blocking=True)
            g.replay()
            return static_ce
    else:
        compile_s = 0.0

        def one_step():
            ids_d = ids_cpu.to(device, non_blocking=True)
            valid_d = valid_cpu.to(device, non_blocking=True)
            reset_d = reset_cpu.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            activity = model.expert_activity() if grouped else None
            if use_hidden:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                    hidden, _, bal, load = fwd_fn(ids_d, valid=valid_d, reset=reset_d)
                tot, ce = foundation_loss_fused(
                    hidden, model.embedding.weight, bal, ids_d, valid_d, reset_d, balance_coef=0.01, backend=loss_backend, matmul_dtype=mm
                )
            else:
                logits, _, bal, load = model(ids_d, valid=valid_d, reset=reset_d)
                tot, ce = foundation_loss(logits, bal, ids_d, valid_d, reset_d, balance_coef=0.01, impl="ignore_index")
            tot.backward()
            if grouped:
                model.release_unrouted_expert_grads(activity.add(load))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            return ce

    # Step 0 (captures compile time if torch.compile is used)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ce0 = one_step()
    torch.cuda.synchronize()
    first_step_s = time.perf_counter() - t0
    if compile_mode:
        compile_s = first_step_s

    for _ in range(max(0, warmup - 1)):
        ce0 = one_step()
    torch.cuda.synchronize()

    times = []
    for _ in range(steps):
        torch.cuda.synchronize()
        ts = time.perf_counter()
        ce0 = one_step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - ts)

    med = statistics.median(times)
    p95 = sorted(times)[math.ceil(0.95 * len(times)) - 1]
    res = {
        "name": name,
        "status": "ok",
        "precision": precision,
        "temporal_backend": temporal_backend,
        "expert_backend": expert_backend,
        "loss_backend": loss_backend,
        "optimizer_mode": optimizer_mode,
        "compile_mode": compile_mode,
        "use_cudagraph": use_cudagraph,
        "batch_size": batch_size,
        "supervised_tokens_per_step": sup_tokens,
        "total_tokens_per_step": tot_tokens,
        "first_step_seconds": first_step_s,
        "compile_seconds": compile_s,
        "median_step_ms": med * 1000.0,
        "p95_step_ms": p95 * 1000.0,
        "supervised_tokens_per_sec": sup_tokens / med,
        "total_tokens_per_sec": tot_tokens / med,
        "peak_alloc_gib": torch.cuda.max_memory_allocated() / (1024**3),
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024**3),
        "last_ce": float(ce0),
        "finite": bool(math.isfinite(float(ce0))),
    }

    if do_profile:
        from infra.modal.a0_deep import analyze_profile

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
        ) as prof:
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            _ = one_step()
            torch.cuda.synchronize()
            prof_wall_ms = (time.perf_counter() - tp0) * 1000.0
        res["profile"] = analyze_profile(prof.events(), "cuda", 8192, prof_wall_ms, top=15)

    return res


@app.function(
    image=image,
    gpu=GPU_ID_A100_80GB,
    region=["us"],
    cpu=(4.0, 4.0),
    memory=(24576, 24576),
    timeout=900,
    startup_timeout=300,
    retries=0,
    max_containers=1,
    volumes={"/vol/genesis27m": output_volume},
    block_network=True,
)
def run_opt_bench(run_id: str) -> str:
    import torch

    gpu = _check_a100()
    out_dir = Path("/vol/genesis27m/opt-bench") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    arms_path = out_dir / "arms.jsonl"

    def persist(kind: str, payload: dict):
        row = {"kind": kind, "ts": time.time(), **payload}
        with arms_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        output_volume.commit()
        print(f"[PERSIST] {kind}: {json.dumps(payload)[:240]}")

    meta = {
        "run_id": run_id,
        "gpu": gpu.name,
        "gpu_memory_bytes": gpu.total_memory,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "packages": _pkg_info(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    output_volume.commit()

    # Phase 3A: Operator & Step-0 Parity
    t_res = _test_temporal_backends()
    persist("temporal_parity", t_res)
    e_res = _test_expert_backends()
    persist("expert_parity", e_res)
    l_res = _test_loss_backends()
    persist("loss_parity", l_res)
    m_res = _step0_model_parity()
    persist("step0_model_parity", m_res)

    # Phase 3B: Focused sweep comparing chunk_wy & triton_wy (sync-free) with grouped_mm / grouped and liger / chunked
    arms_spec = [
        dict(name="bf16sel_chunkwy_gmm_liger_B64", precision="bf16_sel", temporal_backend="chunk_wy", expert_backend="grouped_mm", loss_backend="liger", optimizer_mode="fused", batch_size=64, warmup=4, steps=15),
        dict(name="bf16sel_tritonwy_gmm_liger_B64", precision="bf16_sel", temporal_backend="triton_wy", expert_backend="grouped_mm", loss_backend="liger", optimizer_mode="fused", batch_size=64, warmup=4, steps=15),
        dict(name="bf16sel_chunkwy_gmm_liger_B64_compile_default", precision="bf16_sel", temporal_backend="chunk_wy", expert_backend="grouped_mm", loss_backend="liger", optimizer_mode="fused", batch_size=64, compile_mode="default", warmup=5, steps=20, do_profile=True),
        dict(name="bf16sel_chunkwy_gmm_liger_B64_compile_reduce_overhead", precision="bf16_sel", temporal_backend="chunk_wy", expert_backend="grouped_mm", loss_backend="liger", optimizer_mode="fused", batch_size=64, compile_mode="reduce-overhead", warmup=5, steps=20, do_profile=True),
        dict(name="bf16sel_tritonwy_gmm_liger_B64_compile_default", precision="bf16_sel", temporal_backend="triton_wy", expert_backend="grouped_mm", loss_backend="liger", optimizer_mode="fused", batch_size=64, compile_mode="default", warmup=5, steps=20),
        dict(name="bf16sel_tritonwy_gmm_liger_B64_compile_reduce_overhead", precision="bf16_sel", temporal_backend="triton_wy", expert_backend="grouped_mm", loss_backend="liger", optimizer_mode="fused", batch_size=64, compile_mode="reduce-overhead", warmup=5, steps=20),
        dict(name="bf16sel_chunkwy_grouped_liger_B64_compile_reduce_overhead", precision="bf16_sel", temporal_backend="chunk_wy", expert_backend="grouped", loss_backend="liger", optimizer_mode="fused", batch_size=64, compile_mode="reduce-overhead", warmup=5, steps=20),
        dict(name="bf16sel_chunkwy_gmm_chunked_B64_compile_reduce_overhead", precision="bf16_sel", temporal_backend="chunk_wy", expert_backend="grouped_mm", loss_backend="chunked", optimizer_mode="fused", batch_size=64, compile_mode="reduce-overhead", warmup=5, steps=20),
    ]

    bench_results = []
    for spec in arms_spec:
        try:
            r = _bench_step(**spec)
        except Exception as exc:
            r = {"name": spec["name"], "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        bench_results.append(r)
        persist("bench_arm", r)

    ok_all = [r for r in bench_results if r.get("status") == "ok" and r.get("precision") == "bf16_sel"]
    best_b64 = max(ok_all, key=lambda r: r["supervised_tokens_per_sec"]) if ok_all else None
    if best_b64 is not None:
        winner = best_b64
        tb, eb, lb = winner["temporal_backend"], winner["expert_backend"], winner["loss_backend"]

        # Batch sweep on the overall winner
        for bsz in (32, 96, 128, 192, 256, 384):
            try:
                r = _bench_step(
                    name=f"sweep_{winner['name']}_B{bsz}",
                    precision="bf16_sel",
                    temporal_backend=tb,
                    expert_backend=eb,
                    loss_backend=lb,
                    optimizer_mode="fused",
                    batch_size=bsz,
                    compile_mode=winner["compile_mode"],
                    use_cudagraph=winner["use_cudagraph"],
                    warmup=4,
                    steps=18,
                    do_profile=(bsz in (128, 256)),
                )
                bench_results.append(r)
                persist("bench_arm", r)
            except torch.OutOfMemoryError:
                persist("bench_arm", {"name": f"sweep_{winner['name']}_B{bsz}", "status": "oom", "batch_size": bsz})
                break
            except Exception as exc:
                persist("bench_arm", {"name": f"sweep_{winner['name']}_B{bsz}", "status": "error", "batch_size": bsz, "error": f"{type(exc).__name__}: {exc}"})
                if "out of memory" in str(exc).lower():
                    break

    summary = {"meta": meta, "best_b64": best_b64["name"] if best_b64 else None, "arms_count": len(bench_results)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    output_volume.commit()
    return json.dumps(summary)


@app.function(
    image=image,
    gpu=GPU_ID_A100_80GB,
    region=["us"],
    cpu=(4.0, 4.0),
    memory=(24576, 24576),
    timeout=900,
    startup_timeout=300,
    retries=0,
    max_containers=1,
    volumes={"/vol/snapshots": snapshots_volume, "/vol/tokenizers": tokenizers_volume, "/vol/genesis27m": output_volume},
    block_network=True,
)
def run_real_parity(run_id: str, candidate_json: str, steps: int = 200) -> str:
    """Real-data multi-step training quality parity on frozen v1+A1 snapshot between FP32 and fastest candidate."""
    import random

    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation, foundation_loss
    from rina.data.learning import fast
    from rina.data.learning.packing import pack
    from rina.data.learning.tokenizer import Tokenizer
    from rina.training.f3a import EvalSet, evaluate_f3
    from rina.training.fused_ce import foundation_loss_fused
    from rina.training.rs01 import make_optimizer, make_schedule

    gpu = _check_a100()
    cand = json.loads(candidate_json)
    out_dir = Path("/vol/genesis27m/opt-bench") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshot = Path("/vol/snapshots") / SNAPSHOT_ID
    tok_dir = Path("/vol/tokenizers") / TOKENIZER_NAME
    train_docs = fast.verified_rows(snapshot, "train")
    val_docs = fast.verified_rows(snapshot, "validation")
    tok = fast.CachedTokenizer(Tokenizer(tok_dir, snapshot.name))
    domains = fast.domain_map([*train_docs, *val_docs])
    eval_set = EvalSet("validation", list(pack(val_docs, tok, 512)), tok, val_docs, domains, "cuda")
    packed_train = list(pack(train_docs, tok, 512, 20261204, 0))

    def run_arm(
        arm_name: str,
        precision: str,
        temporal_backend: str,
        expert_backend: str,
        loss_backend: str,
        optimizer_fused: bool,
        batch_size: int,
        lr: float,
        arm_steps: int,
        compile_mode: str | None = None,
        warmup_steps: int | None = None,
        schedule_max_steps: int | None = None,
    ):
        _set_precision(precision)
        random.seed(20261204)
        torch.manual_seed(20261204)
        torch.cuda.manual_seed_all(20261204)
        mcfg = FoundationConfig(
            vocab=8192,
            width=640,
            heads=10,
            experts=8,
            hidden=1280,
            rank=16,
            loops=2,
            temporal_schedule="interleaved",
            temporal_backend=temporal_backend,
            expert_backend=expert_backend,
            chunk_size=64,
            grouped_select="index",
            grouped_layout="v2",
            grouped_blocks_per_expert=8,
            gate_init="multiscale",
            embed_std=0.02,
            train_seq_len=512,
        )
        model = Foundation(mcfg).to("cuda")
        init_pa = {n: p.detach().clone() for n, p in model.named_parameters() if "plastic_a" in n}
        init_pb = {n: p.detach().clone() for n, p in model.named_parameters() if "plastic_b" in n}

        run_cfg = {
            "lr": lr,
            "router_lr": lr,
            "betas": [0.9, 0.95],
            "eps": 1e-8,
            "weight_decay": 0.1,
            "warmup_steps": max(1, arm_steps // 4) if warmup_steps is None else int(warmup_steps),
            "max_steps": arm_steps if schedule_max_steps is None else int(schedule_max_steps),
            "min_lr_ratio": 0.1,
            "optimizer_fused": optimizer_fused,
        }
        opt = make_optimizer(model, run_cfg)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, make_schedule(run_cfg))

        ids_all = torch.tensor([p.ids for p in packed_train], dtype=torch.long).pin_memory()
        valid_all = torch.tensor([p.valid for p in packed_train], dtype=torch.bool).pin_memory()
        reset_all = torch.tensor([p.reset for p in packed_train], dtype=torch.bool).pin_memory()
        sup_counts = [int(p.supervised_tokens) for p in packed_train]

        amp = precision in ("bf16_sel", "bf16_sel_fp32head")
        mm = torch.bfloat16 if precision == "bf16_sel" else None
        grouped = expert_backend in ("grouped", "grouped_mm")
        fwd_fn = torch.compile(model.forward_hidden, mode=compile_mode) if compile_mode else model.forward_hidden

        evals = {}
        evals["0"] = evaluate_f3(model, eval_set, min(batch_size, 64))
        eval_interval = max(1, arm_steps // 4)
        total_sup = 0
        train_s = 0.0
        steady_sup = 0
        steady_s = 0.0
        losses = []
        state_stats = None
        torch.cuda.reset_peak_memory_stats()

        t_e2e_start = time.perf_counter()
        n_rows = len(packed_train)
        for step in range(1, arm_steps + 1):
            offset = ((step - 1) * batch_size) % max(1, n_rows - batch_size)
            end = offset + batch_size
            n_sup = sum(sup_counts[offset:end])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ids = ids_all[offset:end].to("cuda", non_blocking=True)
            valid = valid_all[offset:end].to("cuda", non_blocking=True)
            reset = reset_all[offset:end].to("cuda", non_blocking=True)
            opt.zero_grad(set_to_none=True)
            act = model.expert_activity() if grouped else None
            if amp or loss_backend != "ignore_index" or compile_mode:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                    hidden, state, bal, load = fwd_fn(ids, valid=valid, reset=reset)
                tot, ce = foundation_loss_fused(
                    hidden, model.embedding.weight, bal, ids, valid, reset, balance_coef=0.01, backend=loss_backend, matmul_dtype=mm
                )
            else:
                logits, state, bal, load = model(ids, valid=valid, reset=reset)
                tot, ce = foundation_loss(logits, bal, ids, valid, reset, balance_coef=0.01, impl="ignore_index")
            tot.backward()
            if grouped:
                model.release_unrouted_expert_grads(act.add(load))
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            torch.cuda.synchronize()
            dt_step = time.perf_counter() - t0
            train_s += dt_step
            total_sup += n_sup
            if step > 5:
                steady_s += dt_step
                steady_sup += n_sup
            losses.append(float(ce.detach()))
            if step == arm_steps:
                s_det = state.detach().float()
                state_stats = {
                    "rms": float(s_det.square().mean().sqrt()),
                    "max_abs": float(s_det.abs().max()),
                    "finite": bool(torch.isfinite(s_det).all()),
                    "grad_norm": float(gn),
                }
            if step % eval_interval == 0 or step == arm_steps:
                evals[str(step)] = evaluate_f3(model, eval_set, min(batch_size, 64))
        e2e_s = time.perf_counter() - t_e2e_start

        pa_disp = float(torch.cat([(p.detach() - init_pa[n]).flatten() for n, p in model.named_parameters() if "plastic_a" in n]).norm())
        pb_disp = float(torch.cat([(p.detach() - init_pb[n]).flatten() for n, p in model.named_parameters() if "plastic_b" in n]).norm())

        return {
            "arm": arm_name,
            "precision": precision,
            "temporal_backend": temporal_backend,
            "expert_backend": expert_backend,
            "loss_backend": loss_backend,
            "batch_size": batch_size,
            "lr": lr,
            "steps": arm_steps,
            "supervised_tokens": total_sup,
            "train_seconds": train_s,
            "end_to_end_seconds": e2e_s,
            "train_tokens_per_sec": total_sup / max(train_s, 1e-9),
            "steady_train_tokens_per_sec": steady_sup / max(steady_s, 1e-9),
            "end_to_end_tokens_per_sec": total_sup / max(e2e_s, 1e-9),
            "peak_alloc_gib": torch.cuda.max_memory_allocated() / (1024**3),
            "final_train_ce_last10": sum(losses[-10:]) / len(losses[-10:]),
            "evals": evals,
            "state_stats": state_stats,
            "plastic_a_displacement_l2": pa_disp,
            "plastic_b_displacement_l2": pb_disp,
        }

    b_ref = int(cand.get("parity_batch_size", 64))
    lr_cand = float(cand.get("lr", 6e-4))
    warmup_cand = cand.get("warmup_steps", 60)
    sched_steps = cand.get("schedule_max_steps", 1208)
    fp32_res = run_arm(
        "fp32_ref",
        "fp32",
        "chunk_wy",
        "grouped",
        "ignore_index",
        False,
        b_ref,
        lr_cand,
        steps,
        warmup_steps=warmup_cand,
        schedule_max_steps=sched_steps,
    )
    cand_same_b = run_arm(
        "cand_same_batch",
        cand["precision"],
        cand["temporal_backend"],
        cand["expert_backend"],
        cand["loss_backend"],
        True,
        b_ref,
        lr_cand,
        steps,
        cand.get("compile_mode"),
        warmup_steps=warmup_cand,
        schedule_max_steps=sched_steps,
    )
    out = {"gpu": gpu.name, "fp32_ref": fp32_res, "cand_same_batch": cand_same_b}

    opt_b = int(cand.get("optimal_batch_size", b_ref))
    if opt_b != b_ref:
        scaled_steps = max(20, round(steps * b_ref / opt_b))
        scaled_lr = lr_cand * math.sqrt(opt_b / b_ref)
        cand_opt_b = run_arm(
            f"cand_opt_B{opt_b}",
            cand["precision"],
            cand["temporal_backend"],
            cand["expert_backend"],
            cand["loss_backend"],
            True,
            opt_b,
            scaled_lr,
            scaled_steps,
            cand.get("compile_mode"),
            warmup_steps=warmup_cand,
            schedule_max_steps=sched_steps,
        )
        out["cand_opt_batch"] = cand_opt_b

    (out_dir / "parity.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    output_volume.commit()
    return json.dumps(out)


@app.function(
    image=image,
    gpu=GPU_ID_A100_80GB,
    region=["us"],
    cpu=(4.0, 4.0),
    memory=(24576, 24576),
    timeout=900,
    startup_timeout=300,
    retries=0,
    max_containers=1,
    volumes={"/vol/genesis27m": output_volume},
    block_network=True,
)
def run_validate(run_id: str) -> str:
    """Operator/step-0 parity vs the FP64 reference and the torch unit tests, on the committed code (no sweep)."""
    import subprocess

    gpu = _check_a100()
    out_dir = Path("/vol/genesis27m/opt-bench") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "gpu": gpu.name,
        "packages": _pkg_info(),
        "temporal_parity": _test_temporal_backends(),
        "expert_parity": _test_expert_backends(),
        "loss_parity": _test_loss_backends(),
        "step0_model_parity": _step0_model_parity(),
    }
    proc = subprocess.run(
        ["python", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
         "tests/unit/test_temporal.py", "tests/unit/test_cell.py", "tests/unit/test_foundation.py",
         "tests/unit/test_fused_ce.py", "tests/unit/test_optimized.py", "tests/unit/test_train_step.py", "tests/unit/test_fi.py"],
        cwd="/repo", capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "src:."},
    )
    out["pytest"] = {"returncode": proc.returncode, "tail": (proc.stdout + proc.stderr)[-3000:]}
    (out_dir / "validate.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    output_volume.commit()
    return json.dumps(out)


SNAPSHOT_MANIFEST_SHA256 = "e0815ddc5361c8816786259f33e3ce7f8cf947beb0a7e73c3175b4eff328691a"
TOKENIZER_MANIFEST_SHA256 = "1af063e3eb153fcee739d23ea8d47aa63e1397579d1039103bb4401db6fdf54b"
OPEN_PROMPTS = (
    "The history of the city begins",
    "In this study we measured the concentration of",
    "The court held that",
    "She opened the door and saw",
    "Water boils at",
    "The most important reason to read is",
    "Once upon a time",
    "The first law of thermodynamics states that",
)


@app.function(
    image=image,
    gpu=GPU_ID_A100_80GB,
    region=["us"],
    cpu=(4.0, 4.0),
    memory=(24576, 24576),
    timeout=2400,
    startup_timeout=300,
    retries=0,
    max_containers=1,
    volumes={"/vol/snapshots": snapshots_volume, "/vol/tokenizers": tokenizers_volume, "/vol/genesis27m": output_volume},
    block_network=True,
)
def run_stage_a(tag: str, config_json: str) -> str:
    """Genesis 27M Stage A with the validated B64 stack on the frozen v1+A1 snapshot, then real generations."""
    import hashlib

    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation
    from rina.data.learning import fast
    from rina.data.learning.tokenizer import Tokenizer
    from rina.training.f3_eval import _repetition, generate_incremental, generation_prompts
    from rina.training.f3_sampling import sample_incremental
    from rina.training.fi import config_sha256, run

    gpu = _check_a100()
    cfg = json.loads(config_json)
    import shutil

    tok_dir = Path("/vol/tokenizers") / TOKENIZER_NAME
    out = Path("/vol/genesis27m") / tag / "A"
    frozen = Path("/repo/frozen_snapshot_manifest.json")
    if hashlib.sha256(frozen.read_bytes()).hexdigest() != SNAPSHOT_MANIFEST_SHA256:
        raise PermissionError("shipped frozen manifest differs from the owner-frozen digest")
    snapshot = Path("/tmp/snap") / SNAPSHOT_ID  # read-only copy; the shared volume is not modified
    snapshot.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path("/vol/snapshots") / SNAPSHOT_ID / "corpus.parquet", snapshot / "corpus.parquet")
    shutil.copyfile(frozen, snapshot / "manifest.json")
    if out.exists():
        raise FileExistsError(f"{out} exists; a new experiment version needs a new tag")
    auth = {
        "owner": "Fernando Albornoz",
        "approver": "owner, interactive session-scope authorization (CLAUDE.md 2026-12-05 scope; chat: resume remote execution within original $10)",
        "signed_on": "2026-12-05",
        "action": "first-intelligence-campaign",
        "configs": {cfg["name"]: config_sha256(cfg)},
        "snapshot": SNAPSHOT_ID,
        "snapshot_manifest_sha256": SNAPSHOT_MANIFEST_SHA256,
        "tokenizer_manifest_sha256": TOKENIZER_MANIFEST_SHA256,
    }
    t0 = time.perf_counter()
    summary = run(cfg, snapshot, tok_dir, out, authorization=auth, persist=output_volume.commit)
    train_wall = time.perf_counter() - t0
    (out / "authorization.json").write_text(json.dumps(auth, indent=1, sort_keys=True) + "\n")

    # real generations from the best-validation checkpoint (weights loaded into a chunk_wy/grouped copy; parity validated)
    best = out / summary["best_checkpoint"]
    ck = torch.load(best, map_location="cpu", weights_only=False)
    mcfg = FoundationConfig(**{**cfg["model"], "temporal_backend": "chunk_wy", "expert_backend": "grouped"})
    model = Foundation(mcfg).to("cuda").eval()
    model.load_state_dict(ck["model"])
    base = Tokenizer(tok_dir, SNAPSHOT_ID)
    ctok = fast.CachedTokenizer(base)
    banned = (base.pad_id, base.sp.unk_id())
    val_docs = fast.verified_rows(snapshot, "validation")
    domains = fast.domain_map([*fast.verified_rows(snapshot, "train"), *val_docs])
    items = []
    for pr in generation_prompts(val_docs, ctok, domains, new_tokens=96):
        g, _ = generate_incremental(model, pr["prompt_ids"], 96, "cuda", banned)
        ref = pr["reference_ids"]
        items.append({
            "kind": "validation", "domain": pr["domain"], "document_id": pr["document_id"],
            "prompt": base.decode(pr["prompt_ids"]), "reference": base.decode(ref), "greedy": base.decode(g),
            "token_agreement_with_reference": sum(a == b for a, b in zip(g, ref, strict=False)) / max(len(ref), 1),
            **_repetition(g),
        })
    for text in OPEN_PROMPTS:
        ids = base.encode(text)
        g, _ = generate_incremental(model, ids, 96, "cuda", banned)
        samples = []
        for seed in (1, 2, 3):
            sid, lp = sample_incremental(model, ids, 96, "cuda", banned, seed, 0.8, 0.95)
            samples.append({"seed": seed, "text": base.decode(sid), **_repetition(sid)})
        items.append({"kind": "open", "prompt": text, "greedy": base.decode(g), **_repetition(g), "sampled_T0.8_p0.95": samples})
    gens = {
        "checkpoint": summary["best_checkpoint"], "checkpoint_sha256": summary["best_checkpoint_sha256"],
        "corpus_eligible": False, "items": items,
    }
    (out / "generations.json").write_text(json.dumps(gens, indent=1, ensure_ascii=False) + "\n")
    manifest = {
        "tag": tag, "config_sha256": config_sha256(cfg), "seed": cfg["seed"], "snapshot_id": SNAPSHOT_ID,
        "snapshot_manifest_sha256": SNAPSHOT_MANIFEST_SHA256, "tokenizer_manifest_sha256": TOKENIZER_MANIFEST_SHA256,
        "gpu": gpu.name, "checkpoint_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.pt"))},
        "packages": _pkg_info(), "run_wall_seconds": train_wall,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    output_volume.commit()
    return json.dumps({"summary": summary, "manifest_tag": tag})


@app.function(
    image=image,
    cpu=(4.0, 4.0),
    memory=(8192, 8192),
    timeout=900,
    retries=0,
    max_containers=1,
    volumes={"/vol/tokenizers": tokenizers_volume, "/vol/genesis27m": output_volume},
    block_network=True,
)
def run_infer_check(ckpt_rel: str, config_json: str) -> str:
    """CPU only. Incremental (state-carrying) decoding vs full-sequence logits on a saved checkpoint, hand-written prompts."""
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation
    from rina.data.learning.tokenizer import Tokenizer
    from rina.training.f3_eval import generate_incremental

    cfg = json.loads(config_json)
    torch.set_num_threads(4)
    ck = torch.load(Path("/vol/genesis27m") / ckpt_rel, map_location="cpu", weights_only=False)
    base = Tokenizer(Path("/vol/tokenizers") / TOKENIZER_NAME, SNAPSHOT_ID)
    banned = (base.pad_id, base.sp.unk_id())
    results = {}
    for backend in ("chunk_wy", "reference"):
        mcfg = FoundationConfig(**{**cfg["model"], "temporal_backend": backend, "expert_backend": "grouped"})
        model = Foundation(mcfg).eval()
        model.load_state_dict(ck["model"])
        rows = []
        for text in OPEN_PROMPTS[:5]:
            ids = base.encode(text)
            gen, step_logits = generate_incremental(model, ids, 64, "cpu", banned)
            full_ids = torch.tensor([ids + gen], dtype=torch.long)
            with torch.no_grad():
                logits, _, _, _ = model(full_ids)
            full = logits[0, len(ids) - 1 : len(ids) + len(gen) - 1].float().clone()
            for b in banned:
                full[:, b] = -torch.inf
            inc = step_logits.float()
            finite = torch.isfinite(inc) & torch.isfinite(full)
            diff = (inc - full).abs()[finite]
            # teacher-forced greedy from full-sequence logits must reproduce the incrementally generated tokens
            full_arg = full.argmax(-1).tolist()
            # greedy with NO carried state: full forward on the growing prefix each step
            cur = list(ids)
            nostate = []
            for _ in range(24):
                with torch.no_grad():
                    lg, _, _, _ = model(torch.tensor([cur], dtype=torch.long))
                sc = lg[0, -1].float().clone()
                for b in banned:
                    sc[b] = -torch.inf
                nxt = int(sc.argmax())
                nostate.append(nxt)
                cur.append(nxt)
            rows.append({
                "prompt": text,
                "max_abs_logit_diff": float(diff.max()),
                "mean_abs_logit_diff": float(diff.mean()),
                "teacher_forced_argmax_matches_incremental": sum(a == b for a, b in zip(full_arg, gen, strict=True)) / len(gen),
                "incremental_equals_no_state_greedy_first24": nostate == gen[:24],
                "incremental_text": base.decode(gen),
                "no_state_text": base.decode(nostate),
            })
        results[backend] = rows
    return json.dumps(results)


@app.function(
    image=image,
    cpu=(4.0, 4.0),
    memory=(8192, 8192),
    timeout=900,
    retries=0,
    max_containers=1,
    volumes={"/vol/tokenizers": tokenizers_volume, "/vol/genesis27m": output_volume},
    block_network=True,
)
def run_generate(ckpts_json: str, prompts_json: str, config_json: str, new_tokens: int = 80) -> str:
    """CPU only. Plain decoding (greedy, and nucleus T0.8/p0.95 seeds 1-2; no repetition penalty) of hand-written prompts
    from several saved checkpoints. Inference only; outputs are never corpus-eligible."""
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation
    from rina.data.learning.tokenizer import Tokenizer
    from rina.training.f3_eval import _repetition, generate_incremental
    from rina.training.f3_sampling import sample_incremental

    cfg = json.loads(config_json)
    torch.set_num_threads(4)
    base = Tokenizer(Path("/vol/tokenizers") / TOKENIZER_NAME, SNAPSHOT_ID)
    banned = (base.pad_id, base.sp.unk_id())
    out = {}
    for rel in json.loads(ckpts_json):
        ck = torch.load(Path("/vol/genesis27m") / rel, map_location="cpu", weights_only=False)
        model = Foundation(FoundationConfig(**{**cfg["model"], "temporal_backend": "chunk_wy", "expert_backend": "grouped"})).eval()
        model.load_state_dict(ck["model"])
        rows = []
        for text in json.loads(prompts_json):
            ids = base.encode(text)
            g, _ = generate_incremental(model, ids, new_tokens, "cpu", banned)
            smp = []
            for seed in (1, 2):
                sid, _ = sample_incremental(model, ids, new_tokens, "cpu", banned, seed, 0.8, 0.95)
                smp.append({"seed": seed, "text": base.decode(sid), **_repetition(sid)})
            rows.append({"prompt": text, "greedy": base.decode(g), **_repetition(g), "sampled": smp})
        out[rel] = rows
    return json.dumps(out, ensure_ascii=False)


@app.local_entrypoint()
def main(mode: str = "bench", run_id: str = "r1", candidate_json: str = "{}", steps: int = 200) -> None:
    if mode == "bench":
        print(run_opt_bench.remote(run_id))
    elif mode == "generate":
        payload = json.loads(candidate_json)  # run_id = JSON list of checkpoint paths on the volume
        print(run_generate.remote(run_id, json.dumps(payload["prompts"]), json.dumps(payload["config"])))
    elif mode == "infer_check":
        print(run_infer_check.remote(run_id, candidate_json))
    elif mode == "stage_a":
        print(run_stage_a.remote(run_id, candidate_json))
    elif mode == "validate":
        print(run_validate.remote(run_id))
    elif mode == "parity":
        print(run_real_parity.remote(run_id, candidate_json, steps))
    else:
        raise ValueError("mode must be bench, validate or parity")
