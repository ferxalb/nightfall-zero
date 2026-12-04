"""F4-00-R CPU micro-benchmark: forward+backward wall time of a Foundation with inert grown experts (grouped and loop backends).
Test-only tensors. CPU timing only; says nothing about A100 time. Usage: PYTHONPATH=src:. python bench_inert_growth.py [--json out]"""

import argparse
import json
import time

import torch

from rina.architecture.config import FoundationConfig
from rina.architecture.foundation import Foundation, foundation_loss
from rina.architecture.growth import grow_experts


def bench(backend, n_new, reps=15):
    torch.manual_seed(0)
    m = Foundation(
        FoundationConfig(
            width=256,
            heads=4,
            experts=8,
            hidden=512,
            rank=16,
            chunk_size=64,
            expert_backend=backend,
            temporal_backend="chunk_wy",
        )
    )
    if n_new:
        grow_experts(m, n_new)
    ids = torch.randint(0, 8192, (4, 256), generator=torch.Generator().manual_seed(1))
    times = []
    for i in range(reps + 1):
        t0 = time.perf_counter()
        logits, _, bal, _ = m(ids)
        foundation_loss(logits, bal, ids)[0].backward()
        m.zero_grad(set_to_none=True)
        if i:
            times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {"torch": torch.__version__, "threads": torch.get_num_threads(), "median_seconds": {}}
    for backend in ("grouped", "loop"):
        for n_new in (0, 8):
            out["median_seconds"][f"{backend}/+{n_new} inert"] = round(bench(backend, n_new), 4)
    print(json.dumps(out, indent=1))
    if a.json:
        open(a.json, "w").write(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
