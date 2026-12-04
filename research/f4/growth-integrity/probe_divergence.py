"""F4-00-R probe: localise the FIRST operation whose value differs before vs after `grow_experts` (inert experts).

Run on the pinned lock (torch 2.15.0). Reproduces the pinned-image failure locally by forcing MKL off its AVX2/AVX-512
code path, e.g. `MKL_CBWR=COMPATIBLE`. Test-only tensors (torch.randint); nothing here enters a corpus.

    MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=2 PYTHONPATH=src:. python research/f4/growth-integrity/probe_divergence.py [--json out]

The trace is taken through forward hooks and by wrapping the dispatch entry points imported by foundation.py, so
the model's own forward is what runs (no mirrored copy of it).
"""

import argparse
import copy
import json
import os
import sys

import torch

from rina.architecture import foundation as fnd
from rina.architecture.config import FoundationConfig
from rina.architecture.foundation import Foundation, foundation_loss
from rina.architecture.growth import grow_experts

V = 40
CFG = dict(vocab=V, width=16, heads=2, experts=3, hidden=32, rank=4, chunk_size=4, temporal_backend="chunk_wy")


def traced(model, ids):
    rec = []
    hooks = [
        model.temporal.register_forward_hook(lambda m, i, o: rec.append(("temporal.memory", o[0]))),
        model.temporal.register_forward_hook(lambda m, i, o: rec.append(("temporal.state", o[1]))),
        model.loop_norm.register_forward_hook(lambda m, i, o: rec.append(("router_input z", o))),
        model.router.register_forward_hook(lambda m, i, o: rec.append(("router_logits", o))),
        model.final_norm.register_forward_hook(lambda m, i, o: rec.append(("final_norm", o))),
    ]
    saved = {n: getattr(fnd, n) for n in ("grouped_expert_update", "loop_expert_update", "loop_fused_expert_update")}

    def wrap(name, fn):
        def w(z, index, weight, valid, *a, **k):
            rec.append(("route_weight (max prob)", weight))
            rec.append(("route_index", index))
            out = fn(z, index, weight, valid, *a, **k)
            rec.append((f"expert_update [{name}]", out.detach()))
            return out

        return w

    for n, fn in saved.items():
        setattr(fnd, n, wrap(n, fn))
    try:
        logits, state, bal, load = model(ids)
    finally:
        for n, fn in saved.items():
            setattr(fnd, n, fn)
        for h in hooks:
            h.remove()
    loss, ce = foundation_loss(logits, bal, ids)
    rec += [("logits", logits), ("state", state), ("balance", bal), ("CE", ce)]
    return rec, loss


def compare(a, b, experts_before):
    rows, first = [], None
    for (na, ta), (nb, tb) in zip(a, b, strict=True):
        assert na == nb, (na, nb)
        if na == "router_logits":
            tb = tb[..., :experts_before]
        same = ta.shape == tb.shape and torch.equal(ta, tb)
        diff = (
            None if same or ta.shape != tb.shape else float((ta.detach().double() - tb.detach().double()).abs().max())
        )
        rows.append({"op": na, "bit_identical": same, "max_abs_diff": diff})
        if not same and first is None:
            first = na
    return rows, first


def run(backend, seed):
    torch.manual_seed(seed)
    m = Foundation(FoundationConfig(**CFG, expert_backend=backend))
    ids = torch.randint(0, V, (2, 12), generator=torch.Generator().manual_seed(seed))
    m.eval()
    m0 = copy.deepcopy(m)  # 'before' graph on a copy: growth swaps p.data, which a live graph's accumulators pin
    ra, la = traced(m0, ids)
    names0 = [n for n, _ in m0.named_parameters()]
    ga = dict(zip(names0, torch.autograd.grad(la, list(m0.parameters()), allow_unused=True), strict=True))
    n_before = m.cfg.experts
    grow_experts(m, 2)
    rb, lb = traced(m, ids)
    names1 = [n for n, _ in m.named_parameters()]
    gb = dict(zip(names1, torch.autograd.grad(lb, list(m.parameters()), allow_unused=True), strict=True))
    rows, first = compare(ra, rb, n_before)
    grad_rows = []
    for n in names0:  # parameters that exist before growth; the new experts must get no gradient at all
        x, y = ga[n], gb[n]
        if x is None or y is None:
            grad_rows.append({"param": n, "bit_identical": x is None and y is None})
            continue
        y = y[:n_before] if n == "router.weight" else y
        grad_rows.append(
            {"param": n, "bit_identical": bool(torch.equal(x, y)), "max_abs_diff": float((x - y).abs().max())}
        )
    new_expert_grads = [n for n in names1 if n not in ga and gb[n] is not None and bool(gb[n].abs().sum() > 0)]
    router_new_rows = gb["router.weight"][n_before:]
    grad_rows.append(
        {
            "param": "router.weight[new rows]",
            "bit_identical": router_new_rows is None or bool((router_new_rows == 0).all()),
        }
    )
    return {
        "backend": backend,
        "seed": seed,
        "first_divergent_op": first,
        "ops": rows,
        "grads_differ": [g["param"] for g in grad_rows if not g["bit_identical"]],
        "new_expert_nonzero_grads": new_expert_grads,
        "grads": grad_rows,
    }


def primitives():
    """The router GEMM in isolation: is column j of z @ W[:3].T equal to column j of z @ W[:5].T (W[3:] = 0)?"""
    torch.manual_seed(0)
    z, w = torch.randn(24, 16), torch.randn(3, 16)
    w5 = torch.cat([w, torch.zeros(2, 16)])
    r3, r5 = torch.nn.functional.linear(z, w), torch.nn.functional.linear(z, w5)[:, :3]
    return {
        "router_gemm_N3_vs_N5_bit_identical": bool(torch.equal(r3, r5)),
        "router_gemm_max_abs_diff": float((r3 - r5).abs().max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    env = {
        k: os.environ.get(k) for k in ("MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS", "ATEN_CPU_CAPABILITY", "OMP_NUM_THREADS")
    }
    out = {
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "env": env,
        "primitives": primitives(),
        "runs": [],
    }
    for backend in ("loop", "loop_fused", "grouped"):
        for seed in args.seeds:
            r = run(backend, seed)
            out["runs"].append(r)
            print(
                f"{backend:10s} seed={seed} first_divergent_op={r['first_divergent_op']} grads_differ={r['grads_differ']} new_expert_grads={len(r['new_expert_nonzero_grads'])}"
            )
    print("primitives:", out["primitives"])
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
