"""F5 accounting: parameters, FLOPs, memory, gradient flow and interface cost of the Elastic Core candidates and controls.

Everything is either exact (parameter counts from instantiated models, eq. 8) or MEASURED on CPU with test-only token ids
(FlopCounterMode for matmul FLOPs, saved-tensor hooks for activation memory, autograd for gradient norms). No data, no training.

    PYTHONPATH=src:. python research/f5/accounting.py --json research/f5/accounting.json
"""

from __future__ import annotations

import argparse
import json
import math

import torch
from torch.utils.flop_counter import FlopCounterMode

from rina.architecture.config import FoundationConfig
from rina.architecture.elastic import (
    ElasticFoundation,
    interface_forward_flops_per_token,
    interface_parameter_count,
    sei_forward_flops_per_token,
    sei_parameter_count,
)
from rina.architecture.foundation import foundation_loss
from rina.architecture.growth import set_expert_offset

T = 512  # train_seq_len of F3-A
CANDIDATES = {
    # name: (FoundationConfig overrides, residual width, mode, dense_control)
    "F1": ({}, None, "vanilla", False),
    "EC-256/512": ({}, 512, "hires", False),
    "UT-128/512": ({"width": 128, "heads": 2, "hidden": 256}, 512, "hires", False),
    # controls
    "HiNorm-256": ({}, None, "hinorm", False),  # regulation only (paper eq. 6)
    "Thin-128": ({"width": 128, "heads": 2, "hidden": 256}, None, "vanilla", False),  # width control for UT
    "UT-128/384": ({"width": 128, "heads": 2, "hidden": 256}, 384, "hires", False),  # D = (B+1)d, the rank bound
    "F1-dense": ({"experts": 2}, None, "vanilla", True),  # one routable expert: dense SwiGLU, same kernels
    "EC-dense": ({"experts": 2}, 512, "hires", True),
    "F1-loop1": ({"loops": 1}, None, "vanilla", False),  # no weight-shared recurrence (half the compute)
    "EC-loop1": ({"loops": 1}, 512, "hires", False),
    "EC-256/512-paper": ({}, 512, "hires", False),  # paper-faithful: no entry norm (A1 off)
    # amendment 1 (research/f5/SEI.md): structured elastic interfaces and the thin regulation-only control
    "HiNorm-128": ({"width": 128, "heads": 2, "hidden": 256}, None, "hinorm", False),
    "UT-128/384-SEI-r32": ({"width": 128, "heads": 2, "hidden": 256}, 384, "sei", False),
    "UT-128/384-block": ({"width": 128, "heads": 2, "hidden": 256}, 384, "hires", False),  # dense, block projection
}
EXTRA = {
    "UT-128/384-SEI-r32": {"projection": "block", "correction": "lowrank", "interface_rank": 32},
    "UT-128/384-block": {"projection": "block"},
}
NO_ENTRY = {"EC-256/512-paper"}


def build(name):
    over, D, mode, dense = CANDIDATES[name]
    cfg = FoundationConfig(**{"temporal_backend": "chunk_wy", **over})
    torch.manual_seed(0)
    m = ElasticFoundation(cfg, residual_width=D, mode=mode, entry_norm=mode != "vanilla" and name not in NO_ENTRY,
                          **EXTRA.get(name, {}))  # fmt: skip
    if dense:
        m.router_offset = torch.zeros(cfg.experts)
        set_expert_offset(m, 1, float("-inf"))  # expert 1 never routed: a dense FFN control
    return cfg, m


def counts(cfg, m, dense):
    total = sum(p.numel() for p in m.parameters())
    expert = sum(p.numel() for p in m.experts[0].parameters())
    n_experts = 1 if dense else cfg.experts
    inert = sum(p.numel() for p in m.experts[1].parameters()) if dense else 0
    active = total - inert - (n_experts - 1) * expert  # top-1: one expert's weights per token
    emb = cfg.vocab * cfg.width
    return {"total": total - inert, "active_per_token": active, "embedding_tied": emb, "non_embedding_active": active - emb,
            "per_expert": expert}  # fmt: skip


def measure(cfg, m):
    ids = torch.randint(0, cfg.vocab, (1, T), generator=torch.Generator().manual_seed(7))
    m.train()
    per_loop, orig = [], m._loop

    def wrap(h, r, *args, **kw):
        out = orig(h, r, *args, **kw)
        per_loop.append({"loop": r, "input_rms": h.pow(2).mean().sqrt().item(),
                         "relative_update": ((out[0] - h).pow(2).mean().sqrt() / h.pow(2).mean().sqrt()).item()})  # fmt: skip
        return out

    m._loop = wrap
    with torch.no_grad():
        m(ids)
    del m._loop
    saved = []

    def pack(t):
        saved.append(t.numel() * t.element_size())
        return t

    with FlopCounterMode(display=False) as fc, torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        logits, state, bal, _ = m(ids)
        loss = foundation_loss(logits, bal, ids)[0]
    fwd = fc.get_total_flops()
    grads = {}

    def keep(key, which):
        def hook(mod, gi, go):
            g = (gi if which == "in" else go)[0]
            grads.setdefault(key, g.norm().item())  # first call in backward = last loop in forward

        return hook

    hooks = [m.temporal_norm.register_full_backward_hook(keep("temporal_input_last_loop", "in"))]
    if m.mode in ("hires", "sei"):
        hooks.append(m.outer_norms[0].register_full_backward_hook(keep("outer_after_loop0", "out")))
    emb_out = {}
    hooks.append(m.embedding.register_forward_hook(lambda mod, i, o: emb_out.setdefault("x", o)))
    m.zero_grad(set_to_none=True)
    logits, state, bal, _ = m(ids)
    emb_out["x"].retain_grad()
    loss = foundation_loss(logits, bal, ids)[0]
    loss.backward()
    for h in hooks:
        h.remove()
    out = {
        "forward_flops_per_token_measured": fwd / T,
        "train_flops_per_token_measured_3x": 3 * fwd / T,
        "saved_activation_bytes_per_token_measured": sum(saved) / T,
        "recurrent_state_bytes_per_sequence": state.numel() * 4,
        "loss_at_init": loss.item(),
        "per_loop_at_init": per_loop,
        "grad_norm_embedding_output": emb_out["x"].grad.norm().item(),
        **{f"grad_norm_{k}": v for k, v in grads.items()},
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = {}
    for name, (_over, D, mode, dense) in CANDIDATES.items():
        cfg, m = build(name)
        d, b = cfg.width, cfg.loops
        Dw = D or d
        c = counts(cfg, m, dense)
        meas = measure(cfg, m)
        iface_p = interface_parameter_count(d, Dw, b) if mode == "hires" else (b * d if mode == "hinorm" else 0)
        iface_f = interface_forward_flops_per_token(d, Dw, b) if mode == "hires" else 0
        if mode == "sei":
            k = EXTRA[name]["interface_rank"]
            iface_p, iface_f = (
                sei_parameter_count(d, Dw, b, "lowrank", k),
                sei_forward_flops_per_token(d, Dw, b, "lowrank", k),
            )
        head_f = 2 * d * cfg.vocab
        rows[name] = {
            "compute_width_d": d, "residual_width_D": Dw, "loops_B": b, "heads": cfg.heads, "head_dim": d // cfg.heads,
            "expert_hidden": cfg.hidden, "experts": 1 if dense else cfg.experts, "mode": mode,
            "params": c, "interface_params": iface_p, "interface_param_share_of_active": iface_p / c["active_per_token"],
            "interface_forward_flops_per_token": iface_f, "lm_head_forward_flops_per_token": head_f,
            "interface_flop_share": iface_f / meas["forward_flops_per_token_measured"],
            "entry_norm": m.entry_norm is not None,
            "outer_rank_bound_min_D_Bplus1_d": min(Dw, (b + 1) * d) if mode in ("hires", "sei") else d,
            "weight_and_adamw_bytes_fp32": 16 * c["total"],
            **meas,
        }  # fmt: skip
    base = rows["F1"]["forward_flops_per_token_measured"]
    for r in rows.values():
        r["forward_flops_vs_F1"] = r["forward_flops_per_token_measured"] / base
    out = {"T": T, "ln_vocab": math.log(8192), "torch": torch.__version__, "rows": rows,
           "notes": ["FLOPs counted by torch FlopCounterMode on CPU (matmul-type ops incl. the chunk_wy delta rule); "
                     "train = 3x forward is the usual estimate, not a measurement",
                     "saved activation bytes: tensors saved for backward in one fp32 forward at batch 1, T=512 (upper bound: views may be counted twice)",
                     "dense controls: experts=2 with expert 1 inert (router offset -inf), so it is a dense SwiGLU+plastic FFN; its parameters are excluded"]}  # fmt: skip
    print(json.dumps({k: {kk: r[kk] for kk in ("params", "forward_flops_vs_F1", "interface_flop_share", "outer_rank_bound_min_D_Bplus1_d", "loss_at_init")} for k, r in rows.items()}, indent=1, default=str))  # fmt: skip
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
