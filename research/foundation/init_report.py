"""Full-model initialisation report (random-token fixtures; no data, no training). Run: PYTHONPATH=src python research/foundation/init_report.py"""

import math, torch
from rina.architecture.foundation import Foundation, FoundationConfig, foundation_loss

x = torch.randint(0, 8192, (2, 512), generator=torch.Generator().manual_seed(2))
for name, cfg in [("canonical", FoundationConfig()), ("f0-control", FoundationConfig.f0())]:
    torch.manual_seed(0)
    m = Foundation(cfg)
    logits, st, bal, load = m(x)
    total, ce = foundation_loss(logits, bal, x)
    total.backward()
    g = m.temporal.gates
    print(
        name,
        "params",
        sum(p.numel() for p in m.parameters()),
        "| CE %.4f (lnV %.4f)" % (ce, math.log(8192)),
        "| balance %.3f" % bal,
        "| state fro-norm max %.3f min %.3f" % (st.flatten(2).norm(dim=-1).max(), st.flatten(2).norm(dim=-1).min()),
        "| logits std %.3f" % logits.std(),
    )
    with torch.no_grad():
        ab = g(m.temporal_norm(m.embedding(x))).float().sigmoid().reshape(2, 512, 2, 4)
    print(
        "   alpha per head mean",
        [round(v, 4) for v in ab[:, :, 0].mean((0, 1)).tolist()],
        "std",
        [round(v, 4) for v in ab[:, :, 0].std((0, 1)).tolist()],
        "| beta mean",
        [round(v, 3) for v in ab[:, :, 1].mean((0, 1)).tolist()],
        "std",
        [round(v, 4) for v in ab[:, :, 1].std((0, 1)).tolist()],
    )
    gn = {n: float(p.grad.norm()) for n, p in m.named_parameters() if p.grad is not None}
    print(
        "   grad norms: total %.3f | emb %.3f qkv %.3f gates.w %.4f router %.4f plastic_b %.4f plastic_a %.1f"
        % (
            math.sqrt(sum(v * v for v in gn.values())),
            gn["embedding.weight"],
            gn["temporal.qkv.weight"],
            gn["temporal.gates.weight"],
            gn["router.weight"],
            sum(v for n, v in gn.items() if "plastic_b" in n),
            sum(v for n, v in gn.items() if "plastic_a" in n),
        )
    )
    print("   load per loop (expert fractions):", [[round(v, 2) for v in row] for row in load.tolist()])
