"""Write the three registered F3-A F1 arm configurations and the protected-checkpoint map (stdlib only, no cloud call).

Seeds, optimiser and schedule are those of research/f3/f3a-protocol.md section 2/4 and the owner authorization of
2026-12-03 (peak lr 1e-3, 50 warmup updates, cosine to 0.1 x peak, router lr = global lr, balance 0.01, B64 T512 chunk 64,
FP32, TF32 off, 1000 updates). The hourly rate includes the 1.15x multiplier of Modal's broad `us` region
(https://modal.com/docs/guide/region-selection, read 2026-12-03): 2.847456 USD/h x 1.15."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "configs/f3/f3a-20261210"
SEEDS = (20261210, 20261211, 20261212)
HOURLY_USD = round(2.847456 * 1.15, 6)
BASE = {
    "accumulation": 1,
    "balance_coef": 0.01,
    "batch_size": 64,
    "betas": [0.9, 0.95],
    "clip_norm": 1.0,
    "device": "cuda",
    "eps": 1e-08,
    "eval_steps_extended": [200, 300, 400, 500, 650, 800, 1000],
    "eval_steps_original": [10, 20, 50, 100],
    "foundation": "F1",
    "hourly_rate_usd": HOURLY_USD,
    "kind": "f1",
    "loss_impl": "ignore_index",
    "lr": 0.001,
    "max_cost_usd": 0.75,
    "max_epochs": 10,
    "max_seconds": 800,
    "max_steps": 1000,
    "max_supervised_tokens": 40000000,
    "min_lr_ratio": 0.1,
    "model": {
        "chunk_size": 64,
        "expert_backend": "grouped",
        "grouped_layout": "v2",
        "grouped_select": "index",
        "temporal_backend": "chunk_wy",
        "train_seq_len": 512,
        "vocab": 8192,
    },
    "precision": "fp32",
    "router_diag_every": 10,
    "router_diag_until": 100,
    "router_lr": 0.001,
    "subset_seed": 20261202,
    "target_parameters": 5575944,
    "tf32": False,
    "variant": "E",
    "warmup_steps": 50,
    "weight_decay": 0.1,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        cfg = {**BASE, "name": f"f1-s{seed}", "init_seed": seed, "data_seed": seed}
        (OUT / f"f1-s{seed}.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    prior = json.loads((ROOT / "configs/f2/rs01-20261203/protected.json").read_text(encoding="utf-8"))
    rs01 = {}
    for path in sorted((ROOT / "research/f2/rs01-20261203/results").glob("*/integrity.json")):
        for name, info in json.loads(path.read_text(encoding="utf-8"))["files"].items():
            rs01[f"rina-rs01-20261203/{path.parent.name}/{name}"] = info["sha256"]
    protected = {"first_checkpoint": prior["first_checkpoint"], "dynamics": prior["dynamics"], "rs01": rs01}
    (OUT / "protected.json").write_text(json.dumps(protected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("wrote", len(SEEDS), "configs; protected:", 1 + len(prior["dynamics"]) + len(rs01), "checkpoints")


if __name__ == "__main__":
    main()
