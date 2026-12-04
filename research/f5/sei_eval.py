"""F5 SEI CPU evaluation: structured elastic interfaces vs dense HiRes at UT-128/384 (and EC-256/512 for reference).

No data and no training. Test-only random token ids. Everything is either exact (parameter counts, analytic FLOPs verified by
FlopCounterMode) or measured on CPU (activation memory via saved-tensor hooks, wall time, gradients via autograd).
Rank selection rule: research/f5/SEI-RULE.md (written before this script was run).

    PYTHONPATH=src:. python research/f5/sei_eval.py --json research/f5/sei_eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time

import torch
from torch.func import jvp, vjp

from rina.architecture.config import FoundationConfig
from rina.architecture.elastic import (
    ElasticFoundation,
    interface_forward_flops_per_token,
    interface_parameter_count,
    sei_forward_flops_per_token,
    sei_parameter_count,
)
from rina.architecture.foundation import Foundation, foundation_loss

try:
    from research.f5.accounting import measure
except ImportError:  # run as a script from research/f5
    from accounting import measure

T = 512
SEEDS = (0, 1, 2)
RANKS = (16, 32, 64)
SHAPES = {"UT-128/384": ({"width": 128, "heads": 2, "hidden": 256}, 384), "EC-256/512": ({}, 512)}


def variants():
    v = {
        "dense-trunc (paper)": dict(mode="hires", projection="trunc"),
        "dense-block": dict(mode="hires", projection="block"),
    }
    for r in RANKS:
        v[f"sei-block-r{r}"] = dict(mode="sei", projection="block", correction="lowrank", interface_rank=r)
        v[f"sei-trunc-r{r}"] = dict(mode="sei", projection="trunc", correction="lowrank", interface_rank=r)
    v["sei-block-monarch4"] = dict(mode="sei", projection="block", correction="monarch", monarch_blocks=4)
    return v


def build(over, D, opts, seed):
    cfg = FoundationConfig(**{"temporal_backend": "chunk_wy", **over})
    torch.manual_seed(seed)
    return cfg, ElasticFoundation(cfg, residual_width=D, entry_norm=True, **opts)


def perturb(m, seed):
    """The 'perturbed point' of SEI-RULE.md: last factors drawn at unit-variance-per-input scale instead of zero."""
    g = torch.Generator().manual_seed(1000 + seed)
    with torch.no_grad():
        for c in m.corrections.values():
            if m.correction == "lowrank":
                c.u.copy_(torch.randn(c.u.shape, generator=g) / c.u.shape[1] ** 0.5)
            else:
                c.l.copy_(torch.randn(c.l.shape, generator=g) / c.m**0.5)


def ids_for(cfg, seed, b=4):
    return torch.randint(0, cfg.vocab, (b, T), generator=torch.Generator().manual_seed(77 + seed))


def dense_interface_grads(m, ids):
    """G for every interface, in gate order, from the dense materialisation (dL/dR~ = s * dL/dR_eff: same direction)."""
    dense = m.to_dense_hires() if m.mode == "sei" else m
    dense.zero_grad(set_to_none=True)
    logits, _, bal, _ = dense(ids)
    foundation_loss(logits, bal, ids)[0].backward()
    b = dense.cfg.loops
    return [dense.read.grad[i] for i in range(b)] + [dense.write.grad[i] for i in range(b)] + [
        dense.embed_proj.grad, dense.head_proj.grad]  # fmt: skip


def alignment(m, grads):
    """Per interface: cosine(G, J K J^T G) with K = structure-aware LR multipliers (and K = I), and for low rank the
    fraction of ||G||^2 inside the tangent space {A V + U B} (orthogonal projection)."""
    mult = m.structure_aware_lr_multipliers()
    out = []
    for (name, c), G in zip(m.corrections.items(), grads, strict=True):
        params = {k: v.detach() for k, v in c.named_parameters()}

        def f(p, _c=c):
            return _matrix(_c, p)

        _, pull = vjp(f, params)
        (gp,) = pull(G)
        row = {}
        for label, scale in (("identity", None), ("structure_aware", mult)):
            tang = {k: gp[k] * (scale[f"corrections.{name}.{k}"] if scale else 1.0) for k in gp}
            _, dM = jvp(f, (params,), (tang,))
            row[f"cos_{label}"] = torch.nn.functional.cosine_similarity(dM.flatten(), G.flatten(), dim=0).item()
        if hasattr(c, "u"):
            U, Vm = params["u"].double(), params["v"].double()
            Gd = G.double()
            Pv = Vm.T @ torch.linalg.pinv(Vm @ Vm.T) @ Vm
            Pu = (
                U @ torch.linalg.pinv(U.T @ U) @ U.T
                if U.abs().sum() > 0
                else torch.zeros(U.shape[0], U.shape[0]).double()
            )
            proj = Gd @ Pv + Pu @ Gd - Pu @ Gd @ Pv
            row["tangent_energy_fraction"] = (proj.norm() ** 2 / Gd.norm() ** 2).item()
        out.append(row)
    return out


def _matrix(c, p):
    if hasattr(c, "u"):
        return p["u"] @ p["v"]
    eye = torch.eye(c.d_in, dtype=p["r"].dtype)
    m, q = c.m, c.d_out // c.m
    y = torch.matmul(eye.reshape(-1, m, c.d_in // m).transpose(0, 1), p["r"].transpose(1, 2))
    y = torch.matmul(y.permute(2, 1, 0), p["l"].transpose(1, 2))
    return y.permute(1, 2, 0).reshape(c.d_in, m * q).T


def outer_rank(m, ids):
    seen = []
    h = m.outer_norms[-1].register_forward_hook(lambda mod, i, o: seen.append(o.detach().reshape(-1, o.shape[-1])))
    with torch.no_grad():
        m(ids)
    h.remove()
    s = torch.linalg.svdvals(seen[0].double())
    p = s[s > 0] / s.sum()  # exact zeros (trunc projection at init) contribute 0 * log 0 = 0
    return {
        "numerical_rank_1e-5": int((s > s[0] * 1e-5).sum()),
        "entropy_effective_rank": float(torch.exp(-(p * p.log()).sum())),
    }


def spectral(m):
    with torch.no_grad():
        mats = m._interfaces()
    flat = list(mats[0]) + list(mats[1]) + [mats[2], mats[3]]
    return [torch.linalg.matrix_norm(x, ord=2).item() for x in flat]


def wall_time(m, cfg, reps=5):
    ids = ids_for(cfg, 0, b=1)
    times = []
    for i in range(reps + 1):
        m.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        logits, _, bal, _ = m(ids)
        foundation_loss(logits, bal, ids)[0].backward()
        if i:
            times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    result = {"T": T, "seeds": SEEDS, "torch": torch.__version__, "threads": torch.get_num_threads(), "shapes": {}}
    for shape, (over, D) in SHAPES.items():
        rows = {}
        thin_cfg = FoundationConfig(**{"temporal_backend": "chunk_wy", **over})
        core_params = sum(p.numel() for p in Foundation(thin_cfg).parameters())
        for name, opts in variants().items():
            if shape != "UT-128/384" and "trunc-r" in name:
                continue  # the trunc-projection SEI ablation is only evaluated at the priority shape
            cfg, m = build(over, D, opts, 0)
            d, b = cfg.width, cfg.loops
            if opts["mode"] == "sei":
                k, blocks = opts.get("interface_rank", 32), opts.get("monarch_blocks", 4)
                overhead = sei_parameter_count(d, D, b, opts["correction"], k, blocks) + D
                iflops = sei_forward_flops_per_token(d, D, b, opts["correction"], k, blocks)
            else:
                overhead, iflops = interface_parameter_count(d, D, b) + D, interface_forward_flops_per_token(d, D, b)
            assert sum(p.numel() for p in m.parameters()) - core_params == overhead
            meas = measure(cfg, m)
            row = {"interface_params_incl_norms_gates_entry": overhead, "interface_forward_flops_per_token": iflops,
                   "interface_flops_vs_dense": iflops / interface_forward_flops_per_token(d, D, b),
                   "forward_flops_per_token_measured": meas["forward_flops_per_token_measured"],
                   "saved_activation_bytes_per_token_measured": meas["saved_activation_bytes_per_token_measured"],
                   "per_loop_at_init": meas["per_loop_at_init"],
                   "grad_norm_embedding_output_init": meas["grad_norm_embedding_output"],
                   "grad_norm_temporal_input_last_loop_init": meas.get("grad_norm_temporal_input_last_loop"),
                   "cpu_fwd_bwd_seconds_median_b1_T512": wall_time(m, cfg)}  # fmt: skip
            per_seed = []
            for seed in SEEDS:
                _, ms = build(over, D, opts, seed)
                ids = ids_for(cfg, seed)
                rec = {"outer_rank_init": outer_rank(ms, ids), "spectral_norms_init": spectral(ms)}
                if ms.mode == "sei":
                    perturb(ms, seed)
                    rec["outer_rank_perturbed"] = outer_rank(ms, ids)
                    rec["spectral_norms_perturbed"] = spectral(ms)
                    rec["alignment_perturbed"] = alignment(ms, dense_interface_grads(ms, ids))
                    _, mi = build(over, D, opts, seed)
                    rec["alignment_init"] = alignment(mi, dense_interface_grads(mi, ids))
                    rec["per_loop_perturbed"] = measure(cfg, ms)["per_loop_at_init"]
                per_seed.append(rec)
            row["per_seed"] = per_seed
            if opts["mode"] == "sei":
                for point in ("perturbed", "init"):
                    for key in ("cos_structure_aware", "cos_identity", "tangent_energy_fraction"):
                        vals = [x[key] for s in per_seed for x in s[f"alignment_{point}"] if key in x]
                        if vals:
                            row[f"mean_{key}_{point}"] = statistics.fmean(vals)
            row["all_finite"] = all(math.isfinite(v) for v in _numbers(row))
            rows[name] = row
            print(
                shape,
                name,
                {k: row[k] for k in row if k.startswith(("mean_", "interface_flops_vs", "cpu_"))},
                flush=True,
            )
        result["shapes"][shape] = rows
    result["rank_selection"] = select(result["shapes"]["UT-128/384"])
    print(json.dumps(result["rank_selection"], indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=1)
            f.write("\n")


def _numbers(x):
    if isinstance(x, bool):
        return []
    if isinstance(x, (int, float)):
        return [x]
    if isinstance(x, dict):
        return [n for v in x.values() for n in _numbers(v)]
    if isinstance(x, (list, tuple)):
        return [n for v in x for n in _numbers(v)]
    return []


def select(rows):
    """SEI-RULE.md, applied mechanically."""
    A = {r: rows[f"sei-block-r{r}"]["mean_cos_structure_aware_perturbed"] for r in RANKS}
    F = {r: rows[f"sei-block-r{r}"]["interface_flops_vs_dense"] for r in RANKS}
    dense_rms = [x["input_rms"] for x in rows["dense-trunc (paper)"]["per_loop_at_init"]]
    stable = {}
    for r in RANKS:
        row = rows[f"sei-block-r{r}"]
        rms = [x["input_rms"] for s in row["per_seed"] for x in s["per_loop_perturbed"]] + [
            x["input_rms"] for x in row["per_loop_at_init"]]  # fmt: skip
        stable[r] = row["all_finite"] and all(
            0.5 <= v / dense_rms[i % len(dense_rms)] <= 2.0 for i, v in enumerate(rms)
        )
    ok = [r for r in RANKS if A[r] >= 0.9 * A[64] and F[r] <= 0.5 and stable[r]]
    return {"A": A, "F": F, "stable": stable, "qualifying": ok, "r_star": ok[0] if ok else 32, "rule_met": bool(ok)}


if __name__ == "__main__":
    main()
