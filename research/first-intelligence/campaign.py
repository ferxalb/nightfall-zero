"""First Intelligence campaign analysis (deterministic; CPU only; no data read). Writes campaign.json.

Measured inputs:
  * F3-A validation bits/byte at 12 points x 3 seeds (research/f3a/results/f1-s*/summary.json, A100, FP32), supervised tokens
    per update from the same files;
  * F1 A100 FP32 core training throughput (summary.json "throughput");
  * the selection evaluation (selection.json).
Derived: parameter counts of instantiated Foundation models (CPU, random init); forward MACs/token from module shapes.
Assumed (labelled): throughput of larger widths at the SAME achieved FLOP/s as F1 FP32 (conservative; A0 replaces it).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
SEEDS = (20261210, 20261211, 20261212)
USD_PER_GPU_HOUR = 0.000747 * 3600 * 1.15  # plan.py list price x broad-region multiplier (infra/modal/f3a_plan.py)
LADDER = {  # Foundation architecture unchanged; width scaled at head dim 64, hidden = 2 x width
    "F1-d256": {"width": 256, "heads": 4, "hidden": 512},
    "W-d384": {"width": 384, "heads": 6, "hidden": 768},
    "W-d512": {"width": 512, "heads": 8, "hidden": 1024},
    "W-d768": {"width": 768, "heads": 12, "hidden": 1536},
}


def f3a_curves() -> dict:
    out = {}
    for s in SEEDS:
        d = json.loads((ROOT / f"research/f3a/results/f1-s{s}/summary.json").read_text())
        per_step = d["exposure"]["supervised_target_exposures"] / d["steps"]
        pts = sorted(
            (int(k), v["validation"]["bits_per_byte"]) for k, v in d["evaluation_points"].items() if "validation" in v
        )
        out[str(s)] = {"tokens_per_update": per_step, "points": [[k * per_step, b] for k, b in pts]}
    return out


def fit_power(points, e_grid=None) -> dict:
    """bpb(D) = E + A * D^-alpha, least squares in log space over a grid of E (robust, dependency-free)."""
    pts = [(d, b) for d, b in points if d >= 3e6]  # past warmup (>= ~100 updates)
    best = None
    lo = min(b for _, b in pts)
    for i in range(1, 400):
        e = lo * i / 400
        xs = [math.log(d) for d, _ in pts]
        ys = [math.log(b - e) for _, b in pts]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
        icpt = my - slope * mx
        sse = sum((e + math.exp(icpt + slope * x) - b) ** 2 for x, (_, b) in zip(xs, pts, strict=True))
        if best is None or sse < best[0]:
            best = (sse, e, math.exp(icpt), -slope)
    sse, e, a, alpha = best
    return {"E": e, "A": a, "alpha": alpha, "rmse": math.sqrt(sse / len(pts)), "points_used": len(pts)}


def ladder() -> dict:
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation

    f1 = json.loads((ROOT / "research/f3a/results/f1-s20261210/summary.json").read_text())
    f1_tps = f1["throughput"]["core_train_step_tokens_per_s_median"]
    rows, f1_flop = {}, None
    for name, over in LADDER.items():
        torch.manual_seed(0)
        m = Foundation(FoundationConfig(**over))
        cnt = lambda mod: sum(p.numel() for p in mod.parameters())  # noqa: E731
        c = m.cfg
        temporal, expert, router = cnt(m.temporal), cnt(m.experts[0]), cnt(m.router)
        macs = c.vocab * c.width + c.loops * (temporal + expert + router)
        state = c.loops * c.heads * 4 * (c.width // c.heads) ** 2  # delta-rule state update + readout per token
        flop = 6 * (macs + state)
        f1_flop = f1_flop or flop
        tps = f1_tps * f1_flop / flop  # ASSUMPTION: same achieved FLOP/s as measured F1 FP32
        rows[name] = {
            "config": over,
            "parameters": cnt(m),
            "non_embedding_parameters": cnt(m) - c.vocab * c.width,
            "forward_macs_per_token": macs + state,
            "train_flop_per_token": flop,
            "assumed_fp32_tokens_per_s": tps,
            "usd_per_1b_tokens": 1e9 / tps / 3600 * USD_PER_GPU_HOUR,
        }
    return {
        "f1_measured_tokens_per_s": f1_tps,
        "basis": "F1 measured; larger widths assume equal achieved FLOP/s (A0 measures)",
        "rows": rows,
    }


def main() -> None:
    curves = f3a_curves()
    fits = {s: fit_power(c["points"]) for s, c in curves.items()}
    sel = json.loads((HERE / "selection.json").read_text())
    unique = json.loads((ROOT / "research/f3a/results/f1-s20261210/summary.json").read_text())["exposure"][
        "unique_supervised_exposures"
    ]
    proj = {}
    for s, f in fits.items():
        proj[s] = {f"{ep}_epochs": f["E"] + f["A"] * (ep * unique) ** -f["alpha"] for ep in (5, 8, 16)}
    out = {
        "f3a_curves": curves,
        "f3a_power_fits": fits,
        "f3a_projection_if_no_overfitting": proj,
        "projection_caveat": "fixed N=5.58M; extrapolates past 4.9 epochs, where repetition is known to lose value (Muennighoff et al. 2023); the cosine schedule also shapes the late curve; an upper bound on benefit, not a prediction",
        "unique_train_tokens_v1": unique,
        "selection": sel["selection"],
        "ladder": ladder(),
        "usd_per_gpu_hour": USD_PER_GPU_HOUR,
    }
    (HERE / "campaign.json").write_text(json.dumps(out, indent=1) + "\n")
    print(
        json.dumps(
            {
                "fits": fits,
                "proj": proj,
                "ladder": {
                    k: {x: v[x] for x in ("parameters", "train_flop_per_token", "usd_per_1b_tokens")}
                    for k, v in out["ladder"]["rows"].items()
                },
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
