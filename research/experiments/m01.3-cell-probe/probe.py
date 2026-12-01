"""EXPLORATORY probe of RecursiveCell (not evidence for any RINA hypothesis).

Run under torch 2.2.2 on a dev Intel Mac -> NON-CONFORMING to the declared torch>=2.5; results must be
re-run on the canonical Linux/Modal environment before being cited. Uses only random Gaussian tensors
(test-only; never part of any corpus). Usage: python probe.py > results.json
"""

import json
import sys

import torch

sys.path.insert(0, "src")
from rina.architecture.cell import RecursiveCell  # noqa: E402


def formula(d, r):
    return 8 * d * d + 10 * d + 2 * d * r


out = {"torch": torch.__version__, "note": "non-conforming version; exploratory"}

# 1. parameter count: closed form vs actual
out["params"] = [
    {
        "width": d,
        "rank": r,
        "actual": sum(p.numel() for p in RecursiveCell(d, r).parameters()),
        "formula": formula(d, r),
    }
    for d, r in [(32, 4), (256, 16), (1024, 64)]
]

# 2. branch distinguishability
torch.manual_seed(0)
c = RecursiveCell(64, 8)
z = torch.randn(5, 64)
y, h = c(torch.randn(5, 64), torch.zeros(5, 64))
y.square().mean().backward()
out["init_down_grad_abs_max"] = c.down.weight.grad.abs().max().item()  # exactly 0 because up == 0
out["init_up_grad_abs_max"] = c.up.weight.grad.abs().max().item()
with torch.no_grad():
    c.up.weight.normal_(0, 0.1)  # make the plastic branch active
    merged = torch.nn.Linear(64, 64)
    merged.weight.copy_(c.stable.weight + c.up.weight @ c.down.weight)
    merged.bias.copy_(c.stable.bias)
    zz = c.norm(torch.randn(5, 64))
    out["branch_vs_merged_linear_max_abs_diff"] = (c.stable(zz) + c.up(c.down(zz)) - merged(zz)).abs().max().item()

# 3. gradient propagation over long sequences (width 256, rank 16, 5 seeds), initial weights, random inputs
rows = []
for T in (16, 64, 256, 1024, 4096):
    jac, pg = [], []
    for seed in range(5):
        torch.manual_seed(seed)
        cell = RecursiveCell(256, 16)
        x = torch.randn(1, T, 256)
        h0 = torch.zeros(1, 256, requires_grad=True)
        h = h0
        for t in range(T):
            _, h = cell(x[:, t], h)
        v = torch.randn(256)
        g = torch.autograd.grad((h * v).sum(), h0, retain_graph=True)[0]
        jac.append(g.norm().item() / v.norm().item())  # ||v^T dh_T/dh_0|| / ||v||
        cell.zero_grad()
        (h.square().sum()).backward()
        pg.append(sum(p.grad.square().sum() for p in cell.parameters() if p.grad is not None).sqrt().item())
    rows.append(
        {
            "T": T,
            "dhT_dh0_norm_ratio_median": sorted(jac)[2],
            "dhT_dh0_range": [min(jac), max(jac)],
            "param_grad_norm_median": sorted(pg)[2],
            "all_finite": all(map(lambda a: a == a, jac + pg)),
        }
    )
out["gradient_vs_length"] = rows
print(json.dumps(out, indent=2))
