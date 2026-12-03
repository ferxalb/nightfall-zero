"""Generate the F2-RS01 arm configurations (stdlib only). Run once; outputs are committed and digest-bound."""

import json
from pathlib import Path

OUT = Path("configs/f2/rs01-20261203")
F1_SEEDS = (20261202, 20261203, 20261204)
CONTROL_SEEDS = (20261202, 20261203)
PROMPT_FREE = {
    "accumulation": 1,
    "balance_coef": 0.01,
    "batch_size": 64,
    "betas": [0.9, 0.95],
    "clip_norm": 1.0,
    "device": "cuda",
    "eps": 1e-08,
    "foundation": "F1",
    "hourly_rate_usd": 2.847456,
    "loss_impl": "ignore_index",
    "lr": 0.001,
    "max_epochs": 1000,
    "max_steps": 100,
    "max_supervised_tokens": 6500000,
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
    "parameter_tolerance": 0.01,
    "precision": "fp32",
    "subset_seed": 20261202,
    "target_parameters": 5575944,
    "tf32": False,
    "variant": "E",
    "warmup_steps": 20,
    "weight_decay": 0.1,
    "eval_steps": [10, 20, 50, 100],
}
F1_EXTRA = {
    "diagnostic_eval_steps": [5, 15, 25, 30, 35, 40, 60, 75],
    "decomposition_steps": [1, 5, 10, 15, 20, 25, 30, 35, 40, 50, 75, 100],
    "max_seconds": 200,
    "max_cost_usd": 0.16,
}
CONTROL_EXTRA = {"diagnostic_eval_steps": [], "decomposition_steps": [], "max_seconds": 340, "max_cost_usd": 0.27}
CONTROLS = {
    "gru": {"hidden": 926, "kind": "recurrent", "layers": 1, "width": 252},
    "dense": {"hidden": 4599, "kind": "dense", "layers": 1, "width": 292},
}


def write(name, cfg):
    cfg = {**PROMPT_FREE, **cfg, "name": name}
    (OUT / f"{name}.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")


OUT.mkdir(parents=True, exist_ok=True)
for seed in F1_SEEDS:
    base = {**F1_EXTRA, "kind": "f1", "init_seed": seed, "data_seed": seed, "pair": f"s{seed}"}
    write(f"f1ref-s{seed}", {**base, "router_lr": 0.001, "role": "reference"})
    write(f"f1rs01-s{seed}", {**base, "router_lr": 0.0005, "role": "router-lr-0.5"})
for seed in CONTROL_SEEDS:
    for key, control in CONTROLS.items():
        write(
            f"{key}-s{seed}",
            {
                **CONTROL_EXTRA,
                "kind": "control",
                "init_seed": seed,
                "data_seed": seed,
                "pair": f"s{seed}",
                "router_lr": None,
                "role": f"control-{key}",
                "control": control,
            },
        )
