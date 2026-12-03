"""CPU initial-scale report (random test-only tokens; never a corpus). Applies the registered G1-G5 bounds to the
corrected controls (must pass) and to the OLD controls (must fail), against the same-seed Foundation.
Run in CI before any GPU allocation:  uv run --frozen python research/f2/rs01-20261203/ci_init_report.py"""

import json
import sys

import torch
from rina.architecture.config import FoundationConfig
from rina.architecture.foundation import Foundation
from rina.training.controls import Control
from rina.training.rs01_controls import BOUNDS, FairControl, check_control_gate, init_statistics

CONTROLS = (("gru", "recurrent", 252, 926), ("dense", "dense", 292, 4599))
cfg = FoundationConfig(train_seq_len=512, temporal_backend="chunk", expert_backend="loop")
report, failures = {"bounds": {k: list(v) if isinstance(v, tuple) else v for k, v in BOUNDS.items()}, "seeds": {}}, []
for seed in (20261202, 20261203):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(2, cfg.vocab, (4, 128), generator=g)
    valid = torch.ones(4, 128, dtype=torch.bool)
    reset = torch.zeros(4, 128, dtype=torch.bool)
    reset[:, 0] = True
    reset[:, 77] = True
    mb = (ids, valid, reset)
    torch.manual_seed(seed)
    ref = init_statistics(Foundation(cfg), mb)
    ref["validation_ce"] = ref["batch_ce"]
    entry = {"f1": ref}
    for label, kind, width, hidden in CONTROLS:
        for variant, cls in (("corrected", FairControl), ("old", Control)):
            torch.manual_seed(seed)
            stats = init_statistics(cls(cfg, kind, width, hidden), mb)
            stats["validation_ce"] = stats["batch_ce"]
            passed, checks = check_control_gate(stats, ref)
            entry[f"{label}-{variant}"] = {
                **stats,
                "gate_passed": passed,
                "failed_checks": [c for c in checks if not c["pass"]],
            }
            if (variant == "corrected") != passed:
                failures.append(f"seed {seed} {label}-{variant}: gate_passed={passed}")
    report["seeds"][str(seed)] = entry
print(json.dumps(report, indent=2, sort_keys=True))
if failures:
    sys.exit("INIT GATE CHECK FAILED: " + "; ".join(failures))
print("INIT GATE CHECK OK: corrected controls pass G1-G5, old controls fail")
