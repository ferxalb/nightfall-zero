"""F5 A0 profiling body (research/f5/f5-preregistration.md §7, amendment 1). Imports no cloud SDK.

The registered job ``gpu_f5_profile`` runs it on ONE A100-80GB under its own owner authorization, BEFORE any F5 training
authorization is signed. For every F5 arm it measures the training-step cost that the budget currently only estimates:
AdamW steps of the canonical shape (batch 64, T 512, FP32, TF32 off) on a THROWAWAY random-init model with random-token
test tensors (``torch.randint``). It records step time, tokens/s, peak memory and the forward FLOPs per token.
No data, no snapshot, no tokenizer, no checkpoint; weights are discarded; nothing is written but the returned record.
It also checks that every SEI arm materialises into dense HiRes on cuda with the same logits, which is the checkpoint
compatibility check of research/f5/SEI.md.
"""

from __future__ import annotations

import statistics
import time

# name: (FoundationConfig overrides, ElasticFoundation kwargs). Phase A (amendment 1) first, then phase B controls.
THIN = {"width": 128, "heads": 2, "hidden": 256}
ARMS: dict[str, tuple[dict, dict]] = {
    "F1": ({}, {"mode": "vanilla"}),
    "Thin-128": (THIN, {"mode": "vanilla"}),
    "HiNorm-128": (THIN, {"mode": "hinorm", "entry_norm": True}),
    "UT-128/384": (THIN, {"mode": "hires", "residual_width": 384, "entry_norm": True}),
    "UT-128/384-SEI-r32": (
        THIN,
        {
            "mode": "sei",
            "residual_width": 384,
            "entry_norm": True,
            "projection": "block",
            "correction": "lowrank",
            "interface_rank": 32,
        },
    ),  # fmt: skip
    "EC-256/512": ({}, {"mode": "hires", "residual_width": 512, "entry_norm": True}),
    # phase B controls (secondary)
    "UT-128/512": (THIN, {"mode": "hires", "residual_width": 512, "entry_norm": True}),
    "UT-128/384-block": (THIN, {"mode": "hires", "residual_width": 384, "entry_norm": True, "projection": "block"}),
    "HiNorm-256": ({}, {"mode": "hinorm", "entry_norm": True}),
    "F1-loop1": ({"loops": 1}, {"mode": "vanilla"}),
    "EC-256/512-paper": ({}, {"mode": "hires", "residual_width": 512}),
}
PHASE_A = ("F1", "Thin-128", "HiNorm-128", "UT-128/384", "UT-128/384-SEI-r32", "EC-256/512")
BATCH, SEQ, WARMUP, STEPS = 64, 512, 5, 45


def build(name: str, device: str, seed: int = 0):
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.elastic import ElasticFoundation

    over, kw = ARMS[name]
    cfg = FoundationConfig(**{"temporal_backend": "chunk_wy", "expert_backend": "grouped", **over})
    torch.manual_seed(seed)
    return cfg, ElasticFoundation(cfg, **kw).to(device)


def forward_flops_per_token(model, cfg, device) -> float:
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    ids = torch.randint(0, cfg.vocab, (1, SEQ), device=device, generator=torch.Generator(device).manual_seed(7))
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(ids)
    return fc.get_total_flops() / SEQ


def profile_arm(name: str, device: str, steps: int = STEPS, warmup: int = WARMUP, batch: int = BATCH) -> dict:
    import torch

    from rina.architecture.foundation import foundation_loss

    cfg, m = build(name, device)
    flops = forward_flops_per_token(m, cfg, device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator(device).manual_seed(11)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    times, losses = [], []
    for i in range(warmup + steps):
        ids = torch.randint(0, cfg.vocab, (batch, SEQ), device=device, generator=g)
        t0 = time.perf_counter()
        logits, _, bal, _ = m(ids)
        loss = foundation_loss(logits, bal, ids)[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
        losses.append(loss.item())
    if not all(x == x and abs(x) < float("inf") for x in losses):
        raise RuntimeError(f"{name}: non-finite loss in the profile")
    med = statistics.median(times)
    out = {"arm": name, "params": sum(p.numel() for p in m.parameters()), "forward_flops_per_token": flops,
           "step_seconds_median": med, "step_seconds_p90": sorted(times)[int(0.9 * (len(times) - 1))],
           "tokens_per_second": batch * SEQ / med, "batch": batch, "seq": SEQ, "timed_steps": steps,
           "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None}  # fmt: skip
    del m, opt
    return out


def sei_dense_parity(name: str, device: str) -> dict:
    """SEI -> dense HiRes on ``device``: max |logit difference| with perturbed corrections (tolerance 1e-4)."""
    import torch

    cfg, m = build(name, device)
    with torch.no_grad():
        for c in m.corrections.values():
            for p in c.parameters():
                p.normal_(0, 0.05)
    ids = torch.randint(0, cfg.vocab, (4, SEQ), device=device, generator=torch.Generator(device).manual_seed(3))
    with torch.no_grad():
        a, b = m.eval()(ids)[0], m.to_dense_hires().eval()(ids)[0]
    diff = float((a - b).abs().max())
    if not diff < 1e-4:
        raise RuntimeError(f"{name}: SEI and dense HiRes disagree by {diff}")
    return {"arm": name, "max_abs_logit_diff": diff}


def run(device: str = "cuda", arms=None, steps: int = STEPS, warmup: int = WARMUP, batch: int = BATCH) -> dict:
    """Profile every arm (raises on a non-finite loss or a failed SEI parity, so the job stops)."""
    arms = tuple(ARMS) if arms is None else tuple(arms)
    rows = [profile_arm(a, device, steps, warmup, batch) for a in arms]
    parity = [sei_dense_parity(a, device) for a in arms if ARMS[a][1]["mode"] == "sei"]
    protocol = {"batch": batch, "seq": SEQ, "warmup": warmup, "steps": steps, "precision": "fp32", "tf32": False,
                "optimizer": "AdamW lr 1e-3 (throwaway)", "data": "torch.randint test tensors"}  # fmt: skip
    return {"ok": True, "device": device, "rows": rows, "sei_dense_parity": parity, "protocol": protocol}
