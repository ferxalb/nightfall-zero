"""CPU initialization check for the F3-A F1 arms (random test-only tokens; never a corpus). Run in CI before any GPU:

    uv run --frozen python research/f3a/ci_init_report.py

Checks, per registered seed: exact parameter count 5,575,944 at vocabulary 8192; finite initial statistics; initial CE on
random tokens close to ln(vocab) (an untrained model with tied embeddings, embed_std 0.02); distinct initial states across seeds;
identical state for the same seed. The production arm additionally reports validation CE at update 0 on the real pack."""

import json
import math
import sys

import torch
from rina.architecture.config import FoundationConfig
from rina.architecture.foundation import Foundation
from rina.training.dynamics import state_sha256
from rina.training.rs01_controls import init_statistics

SEEDS = (20261210, 20261211, 20261212)
TARGET = 5_575_944
cfg = FoundationConfig(train_seq_len=512, vocab=8192, temporal_backend="chunk", expert_backend="loop")
report, failures, hashes = {"target_parameters": TARGET, "ln_vocab": math.log(cfg.vocab), "seeds": {}}, [], {}
for seed in SEEDS:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(2, cfg.vocab, (4, 128), generator=g)
    valid = torch.ones(4, 128, dtype=torch.bool)
    reset = torch.zeros(4, 128, dtype=torch.bool)
    reset[:, 0] = True
    reset[:, 77] = True
    torch.manual_seed(seed)
    model = Foundation(cfg)
    n = sum(p.numel() for p in model.parameters())
    stats = init_statistics(model, (ids, valid, reset))
    h = state_sha256({k: v.detach().cpu() for k, v in model.state_dict().items()})
    torch.manual_seed(seed)
    again = state_sha256({k: v.detach().cpu() for k, v in Foundation(cfg).state_dict().items()})
    hashes[seed] = h
    report["seeds"][str(seed)] = {"parameters": n, "init_state_sha256": h, "reproducible": h == again, **stats}
    if n != TARGET:
        failures.append(f"seed {seed}: parameters {n} != {TARGET}")
    if h != again:
        failures.append(f"seed {seed}: initialization is not reproducible")
    if not math.isfinite(stats["batch_ce"]) or abs(stats["batch_ce"] - math.log(cfg.vocab)) > 0.5:
        failures.append(f"seed {seed}: initial CE {stats['batch_ce']} is not near ln(vocab)")
if len(set(hashes.values())) != len(SEEDS):
    failures.append("initial states are not distinct across seeds")
print(json.dumps(report, indent=2, sort_keys=True))
if failures:
    sys.exit("INIT CHECK FAILED: " + "; ".join(failures))
print("INIT CHECK OK: parameter count, reproducibility, distinct seeds, initial CE near ln(vocab)")
