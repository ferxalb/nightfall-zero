# ruff: noqa: E501
"""First Intelligence campaign (research/first-intelligence/CAMPAIGN.md): configs, bounded GPU plans, ONE owner authorization.

Phase L (ladder): the validated Foundation architecture at widths 256 (F1) / 384 / 512 / 768, one seed each, on the bound frozen
snapshot, up to MAX_EPOCHS passes with validation early stopping. Phase M (main): the size chosen by ``choose_main`` from the
phase-L summaries, three fresh seeds, same settings. Nothing here launches or is authorized: the owner signs a copy of the draft
made by ``research/first-intelligence/make_authorization.py``; it binds every plan digest, every config sha256, the snapshot,
tokenizer, the selection rule and the limits.

Durations are ESTIMATES from the measured F1 A100 FP32 throughput scaled by FLOP/token (research/first-intelligence/campaign.json);
each arm also stops itself at ``max_seconds`` / ``max_cost_usd`` (rina.training.fi), and the provider timeout bounds the worst case.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

from infra.modal.f3a_plan import OWNER, REGION, REGION_MULTIPLIER, expected_usd, worst_case_usd
from infra.modal.plan import GPU_ID_A100_80GB, JobPlan

ACTION = "first-intelligence-campaign"
ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = "configs/fi"
VOLUME = "nz-fi"  # new volume; every arm writes a NEW directory (append-only)
SNAPSHOT = (
    "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"  # v1: the only frozen snapshot on 2026-12-04
)
TOKENIZER = "tokenizer-bpe8192-f3"  # volume name of data/f3/tokenizer-bpe8192 (manifest sha256 bound below)
TOKENIZER_MANIFEST_SHA256 = "1773d0c57d236cc8ee1286923d647454b7060a2584b2ee90a1624ed0c4c030f6"
SNAPSHOT_MANIFEST_SHA256 = "e1656371b50f900003987e73524a8435a822cc1448ce1ff9c558450cdc45aa78"
UNIQUE_TRAIN_TOKENS = 6_659_600  # v1 supervised positions per epoch (F3-A manifest exposure_basis)
TOKENS_PER_UPDATE = 64 * 511  # upper bound per update (batch 64 x 511 targets)
MAX_EPOCHS = (
    16  # data-constrained regime: value of repeats decays past ~4 and is ~gone by ~16 (Muennighoff et al. 2023)
)
F1_TOKENS_PER_S = 331_434  # measured F3-A median core FP32 (research/f3a/results/f1-s20261210/summary.json)
F1_FLOP = 21_381_216
SEEDS_MAIN = (20261220, 20261221, 20261222)
SEED_LADDER = 20261219
BEST_EXISTING_BPB = 1.886211395052245  # selected checkpoint (research/first-intelligence/selection.json)
F3A_SEED_SPREAD_BPB = 0.021550518562905685  # same file
WIDTHS = {  # name: (width, heads, hidden, peak lr, train FLOP/token from campaign.json)
    "F1-d256": (256, 4, 512, 1.0e-3, 21_381_216),
    "W-d384": (384, 6, 768, 8.0e-4, 37_988_496),
    "W-d512": (512, 8, 1024, 6.0e-4, 58_540_224),
    # W-d768 (37.2M params, 111.5M FLOP/token) is NOT in the ladder: with <= 15M unique train tokens it would see < 0.5 unique
    # tokens per parameter, far past the data-constrained optimum (research/first-intelligence/DECISION.md section 4).
}
MAX_STEPS = math.ceil(MAX_EPOCHS * UNIQUE_TRAIN_TOKENS / (64 * 509))  # >= MAX_EPOCHS passes even with packing slack
EVAL_EVERY = 100  # ~half an epoch of v1
# PROPOSAL: covers the worst case 11.48 (ladder F1/d384/d512 + 3 main seeds); the owner may change it only by editing this file
LIMIT_USD = Decimal("12.00")


def config(name: str, seed: int) -> dict:
    width, heads, hidden, lr, flop = WIDTHS[name]
    est_s = MAX_EPOCHS * UNIQUE_TRAIN_TOKENS / (F1_TOKENS_PER_S * F1_FLOP / flop)
    return {
        "name": f"{name}-s{seed}",
        "model": {"width": width, "heads": heads, "hidden": hidden, "experts": 8, "rank": 16, "loops": 2, "temporal_backend": "chunk_wy",
                  "expert_backend": "grouped", "grouped_layout": "v2", "grouped_select": "index", "train_seq_len": 512},
        "seed": seed, "data_seed": seed, "batch_size": 64, "seq_len": 512, "lr": lr, "router_lr": lr, "min_lr_ratio": 0.1,
        "warmup_steps": max(50, MAX_STEPS // 50), "weight_decay": 0.1, "betas": [0.9, 0.95], "eps": 1e-8, "clip_norm": 1.0,
        "balance_coef": 0.01, "precision": "fp32", "max_steps": MAX_STEPS, "max_epochs": MAX_EPOCHS,
        "max_supervised_tokens": MAX_EPOCHS * UNIQUE_TRAIN_TOKENS, "max_seconds": int(1.5 * est_s + 300),
        "max_cost_usd": round((1.5 * est_s + 300) * 0.000747 * REGION_MULTIPLIER, 2) + 0.01, "hourly_rate_usd": round(0.000747 * 3600 * REGION_MULTIPLIER, 4),
        "eval_every": EVAL_EVERY, "patience": 4, "min_delta_bpb": 0.002, "diverge_margin_bpb": 0.3, "device": "cuda",
    }  # fmt: skip


LADDER = {name: config(name, SEED_LADDER) for name in WIDTHS}
MAIN = {name: {seed: config(name, seed) for seed in SEEDS_MAIN} for name in WIDTHS}  # one of these four rows runs


def config_sha256(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _plan(cfg: dict) -> JobPlan:
    timeout = cfg["max_seconds"] + 600  # + setup, evaluation set build, checkpoint writes
    return JobPlan(
        name=f"fi-{cfg['name']}", kind="gpu", gpu=GPU_ID_A100_80GB, gpu_count=1, cpu_cores=2.0, memory_gib=16.0,
        est_duration_s=int((cfg["max_seconds"] - 300) / 1.5 + 300), timeout_s=timeout, max_retries=0, est_extra_infra_usd=0.05, est_storage_gib=1.0,
        termination=f"region us; one A100-80GB; no retries; network blocked; snapshot/tokenizer read-only; arm stops at {cfg['max_seconds']} s or USD {cfg['max_cost_usd']} estimated, {MAX_EPOCHS} epochs, early stop (patience 4 x {EVAL_EVERY} updates), divergence or non-finite loss; provider timeout {timeout} s; writes a NEW directory on volume {VOLUME}",
    )  # fmt: skip


PLANS = {f"ladder/{n}": _plan(c) for n, c in LADDER.items()} | {
    f"main/{n}/{s}": _plan(c) for n, row in MAIN.items() for s, c in row.items()
}


def worst_case_campaign_usd() -> float:
    """Ladder (all four) + the most expensive main row (three seeds of the largest width)."""
    ladder = sum(worst_case_usd(PLANS[f"ladder/{n}"]) for n in WIDTHS)
    main = max(sum(worst_case_usd(PLANS[f"main/{n}/{s}"]) for s in SEEDS_MAIN) for n in WIDTHS)
    return ladder + main


def budget_report() -> dict:
    return {
        "plans": {k: {"plan_sha256": p.digest(), "expected_usd": round(expected_usd(p), 4), "worst_case_usd": round(worst_case_usd(p), 4), "timeout_s": p.timeout_s} for k, p in PLANS.items()},
        "expected_ladder_usd": round(sum(expected_usd(PLANS[f"ladder/{n}"]) for n in WIDTHS), 4),
        "worst_case_campaign_usd": round(worst_case_campaign_usd(), 4),
        "limit_usd": str(LIMIT_USD),
        "basis": "A100-80GB list price x 1.15 region multiplier; durations ESTIMATED from measured F1 FP32 throughput scaled by FLOP/token; worst case = every timeout hit",
    }  # fmt: skip


def selection_rule() -> dict:
    return {
        "metric": "best validation bits/byte of each ladder arm (summary.json best_validation_bits_per_byte)",
        "rule": "smallest width whose best bpb is within F3A_SEED_SPREAD_BPB of the lowest ladder bpb",
        "go_condition": "the lowest ladder bpb is below BEST_EXISTING_BPB - F3A_SEED_SPREAD_BPB; otherwise phase M does not run (stop: no capability gain)",
        "best_existing_bpb": BEST_EXISTING_BPB,
        "f3a_seed_spread_bpb": F3A_SEED_SPREAD_BPB,
    }


def selection_rule_digest() -> str:
    return hashlib.sha256(json.dumps(selection_rule(), sort_keys=True).encode()).hexdigest()


def choose_main(ladder_best_bpb: dict[str, float]) -> str | None:
    """Pre-declared phase-L -> phase-M rule. Returns the width name, or None (campaign stops after the ladder)."""
    if set(ladder_best_bpb) != set(WIDTHS) or not all(math.isfinite(v) for v in ladder_best_bpb.values()):
        return None
    lowest = min(ladder_best_bpb.values())
    if lowest >= BEST_EXISTING_BPB - F3A_SEED_SPREAD_BPB:
        return None
    return next(
        n for n in WIDTHS if ladder_best_bpb[n] <= lowest + F3A_SEED_SPREAD_BPB
    )  # WIDTHS is ordered small -> large


def all_configs() -> dict[str, dict]:
    return {c["name"]: c for c in (*LADDER.values(), *(c for row in MAIN.values() for c in row.values()))}


SOURCES = (
    "src/rina/architecture/config.py", "src/rina/architecture/dispatch.py", "src/rina/architecture/foundation.py", "src/rina/architecture/temporal.py",
    "src/rina/data/learning/fast.py", "src/rina/data/learning/packing.py", "src/rina/data/learning/tokenizer.py",
    "src/rina/training/engine.py", "src/rina/training/f3a.py", "src/rina/training/fi.py", "src/rina/training/rs01.py", "src/rina/training/step.py",
    "infra/modal/fi.py", "infra/modal/fi_plan.py",
)  # fmt: skip


def execution_sources(root: Path = ROOT) -> dict[str, str]:
    return {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in SOURCES}


def draft(root: Path = ROOT) -> dict:
    return {
        "action": ACTION, "owner": OWNER, "approver": "", "signed_on": "", "tag": "fi-20261205",
        "snapshot": SNAPSHOT, "snapshot_manifest_sha256": SNAPSHOT_MANIFEST_SHA256, "tokenizer_manifest_sha256": TOKENIZER_MANIFEST_SHA256,
        "configs": {name: config_sha256(c) for name, c in sorted(all_configs().items())},
        "plans": {k: p.digest() for k, p in sorted(PLANS.items())},
        "selection_rule_sha256": selection_rule_digest(), "spend_limit_usd": str(LIMIT_USD),
        "worst_case_campaign_usd": round(worst_case_campaign_usd(), 4), "region": REGION,
        "execution_sources": execution_sources(root),
        "implies": "phase L (4 arms) and, only if choose_main() returns a width, phase M (3 seeds of that width); nothing else; publication of the checkpoints is a separate CPU job",
    }  # fmt: skip


def require_approval(approval_path, key: str, root: Path = ROOT) -> dict:
    """Owner-signed approval binding everything in ``draft()``; ``key`` is the plan key of the arm about to run."""
    a = json.loads(Path(approval_path).read_text(encoding="utf-8"))
    d = draft(root)
    if (
        a.get("action") != ACTION
        or a.get("owner") != OWNER
        or not str(a.get("approver", "")).strip()
        or not a.get("signed_on")
    ):
        raise PermissionError("not an owner-signed first-intelligence approval")
    for k in (
        "snapshot",
        "snapshot_manifest_sha256",
        "tokenizer_manifest_sha256",
        "configs",
        "plans",
        "selection_rule_sha256",
        "execution_sources",
        "region",
    ):
        if a.get(k) != d[k]:
            raise PermissionError(f"authorization does not bind the current {k}")
    if key not in PLANS or a["plans"].get(key) != PLANS[key].digest():
        raise PermissionError("authorization does not bind this plan")
    if Decimal(str(a.get("spend_limit_usd"))) != LIMIT_USD or Decimal(str(worst_case_campaign_usd())) > LIMIT_USD:
        raise PermissionError("limit differs from the registered limit or the worst case exceeds it")
    return a
