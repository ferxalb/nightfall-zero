# ruff: noqa: E501
"""H1b (follow-up of H1, research/h1/analysis.md): (1) plastic-rank growth 16 -> 32 -> 64 versus fixed rank 64 and a higher learning rate at rank 16,
(2) activation of grown experts by router-row splitting of a cloned donor, calibrated on TRAIN tokens only.

Control for the rank arms is the H1 plastic arm (rank 16, lr 1e-3, 450 updates; same checkpoint, batch stream and code path) read from the H1 evidence, not re-run.
Activation is evaluation-only: no grown expert is trained here. Nothing selects a model on validation or test data; validation is only measured."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from rina.architecture.growth import grow_experts, grow_rank, set_expert_offset, set_plastic_only
from rina.training.h1 import ADAPT_DOMAIN, COMPUTE_RATIO, make_opt, write
from rina.training.step import train_step

UPDATES = 450  # same count as the H1 plastic arm (matched-compute 1.5 x 300)
EVAL_AT = (150, 300, 450)
RANK_ARMS = (
    {"name": "growth_16_32_64", "lr": 1e-3, "start_rank": 16, "grow_at": {150: 32, 300: 64}},
    {"name": "fixed_64", "lr": 1e-3, "start_rank": 64, "grow_at": {}},
    {"name": "rank16_lr3e-3", "lr": 3e-3, "start_rank": 16, "grow_at": {}},
)
TARGET_LOADS = (0.05, 0.10)  # per grown expert, share of adaptation-domain TRAIN tokens
SPLIT_SCALE = 0.25  # |clone router row - donor row| = SPLIT_SCALE * |donor row|; fixed before running
CALIBRATION_BATCHES = 4  # adaptation-domain train batches
N_CLONES = 2


def adapt_rank(
    model, arm: dict, batch_at, hp: dict, evaluate, updates: int = UPDATES, eval_at=EVAL_AT, warmup: int = 20
) -> dict:
    """Plastic-only continuation with a rank schedule. Growth is function-preserving (``grow_rank``) and keeps optimizer moments (zero for new rows).
    A growth scheduled at update ``u`` happens after update ``u`` and its evaluation. Each growth uses a distinct init seed (= the new rank) so the new A rows
    are not copies of an earlier growth."""
    if arm["start_rank"] > model.cfg.rank:
        grow_rank(model, arm["start_rank"], seed=arm["start_rank"])
    params = set_plastic_only(model, True)
    opt = make_opt(params, hp, arm["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    clip = lambda m: torch.nn.utils.clip_grad_norm_(params, hp["clip_norm"], error_if_nonfinite=True)  # noqa: E731
    out = {
        "name": arm["name"], "lr": arm["lr"], "updates": updates, "start_rank": model.cfg.rank, "rank_trace": [[0, model.cfg.rank]],
        "trainable_parameters_start": sum(p.numel() for p in params), "eval": {0: evaluate(model)}, "loss": [],
    }  # fmt: skip
    started, supervised = time.monotonic(), 0
    model.train()
    for u in range(1, updates + 1):
        step = train_step(
            model,
            opt,
            [batch_at(u - 1)],
            loss_impl=hp["loss_impl"],
            balance_coef=hp["balance_coef"],
            before_optimizer=clip,
        )
        sched.step()
        loss = float(step["ce"])
        if not math.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at update {u}")
        out["loss"].append(loss)
        supervised += int(step["supervised_tokens"])
        if u in eval_at:
            out["eval"][u] = evaluate(model)
        if u in arm["grow_at"] and u < updates:
            grow_rank(model, arm["grow_at"][u], optimizer=opt, seed=arm["grow_at"][u])
            out["rank_trace"].append([u, model.cfg.rank])
    out["trainable_parameters_end"] = sum(p.numel() for p in params)
    out["supervised_tokens"] = supervised
    out["wall_seconds"] = time.monotonic() - started
    out["compute_units"] = (
        updates / COMPUTE_RATIO
    )  # analytic, as in H1; the extra cost of a larger rank is NOT in this number, wall_seconds is measured
    set_plastic_only(model, False)
    return out


def summarise_rank(runs: list[dict], adapt_domain: str = ADAPT_DOMAIN) -> list[dict]:
    """Learning = CE drop on the adaptation domain; forgetting = mean CE rise over the other validation domains, at every evaluated step."""
    rows = []
    for r in runs:
        e0 = r["eval"][0]["by_domain"]
        other = [d for d in e0 if d != adapt_domain]
        for step in sorted(k for k in r["eval"] if k):
            e1 = r["eval"][step]["by_domain"]
            rows.append({
                "name": r["name"], "lr": r["lr"], "step": step, "learning": e0[adapt_domain]["ce"] - e1[adapt_domain]["ce"],
                "forgetting": sum(e1[d]["ce"] - e0[d]["ce"] for d in other) / len(other), "wall_seconds": r["wall_seconds"],
            })  # fmt: skip
    return rows


@torch.no_grad()
def routing_stats(model, batches):
    """Router inputs ``z`` and raw logits over the valid tokens of ``batches`` (all loops pooled). Read-only; the model is left as it was."""
    calls: list = []
    hook = model.router.register_forward_hook(lambda m, i, o: calls.append((i[0].detach(), o.detach())))
    was = model.training
    model.eval()
    zs, rls = [], []
    try:
        for ids, valid, reset in batches:
            calls.clear()
            model(ids, valid=valid, reset=reset)
            mask = valid.reshape(-1)
            for z, rl in calls:
                zs.append(z[mask])
                rls.append(rl[mask])
    finally:
        hook.remove()
        model.train(was)
    return torch.cat(zs), torch.cat(rls)


def split_row(donor_row: torch.Tensor, seed: int, scale: float = SPLIT_SCALE) -> torch.Tensor:
    """Donor router row plus a fixed random direction (|offset| = scale * |donor row|): the clone's logit differs from the donor's per token (about half the
    tokens each side of the donor), so it can win some of the donor's traffic, which a zero row or an exact copy (tie -> first index) never does."""
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(donor_row.shape[0], generator=g).to(donor_row)
    return donor_row + scale * donor_row.norm() * (u / u.norm())


def calibrate_offset(
    z: torch.Tensor, top_old: torch.Tensor, row: torch.Tensor, target: float, iters: int = 60, bound: float = 100.0
):
    """Bisection on the logit offset ``d`` so that the share of tokens with ``z @ row + d > top old logit`` (the clone wins, argmax) reaches ``target``.
    Returns (offset, achieved share on the calibration tokens). Uses only the tokens given (TRAIN tokens)."""
    s = z @ row
    lo, hi = -bound, bound
    for _ in range(iters):
        mid = (lo + hi) / 2
        if float(((s + mid) > top_old).float().mean()) < target:
            lo = mid
        else:
            hi = mid
    return hi, float(((s + hi) > top_old).float().mean())


def activation_study(
    model, evaluate, base: dict, calib_batches, targets=TARGET_LOADS, n_clones: int = N_CLONES
) -> dict:
    """Clone the ``n_clones`` busiest experts (on the calibration tokens), give each clone a split router row and a calibrated offset for each target load,
    and measure on validation: achieved load of the clone and of its donor, CE perturbation (total and per domain). Evaluation only."""
    z, rl = routing_stats(model, calib_batches)
    top_old = rl.max(-1).values
    old_load = torch.nn.functional.one_hot(rl.argmax(-1), rl.shape[1]).float().mean(0)
    donors = [int(i) for i in old_load.argsort(descending=True)[:n_clones]]
    rows = [
        split_row(model.router.weight.detach()[d].cpu(), seed=1 + k).to(model.router.weight)
        for k, d in enumerate(donors)
    ]
    calib = {q: [calibrate_offset(z, top_old, row, q) for row in rows] for q in targets}
    grown = grow_experts(model, n_clones)
    with torch.no_grad():
        for g, d, row in zip(grown, donors, rows, strict=True):
            model.experts[g].load_state_dict(model.experts[d].state_dict())
            model.router.weight[g] = row
    out = {
        "donors": donors, "donor_calibration_load": [float(old_load[d]) for d in donors], "calibration_tokens": int(z.shape[0]),
        "split_scale": SPLIT_SCALE, "calibration_batches": len(calib_batches), "levels": {},
    }  # fmt: skip
    for q in targets:
        for k, g in enumerate(grown):
            set_expert_offset(model, g, calib[q][k][0])
        m = evaluate(model)
        loads = m["router_load"]  # [loops][experts]
        out["levels"][str(q)] = {
            "offsets": [calib[q][k][0] for k in range(n_clones)],
            "calibration_load": [calib[q][k][1] for k in range(n_clones)],
            "validation_load_new": [sum(r[g] for r in loads) / len(loads) for g in grown],
            "validation_load_donor": [sum(r[d] for r in loads) / len(loads) for d in donors],
            "ce": m["ce"], "ce_delta": m["ce"] - base["ce"],
            "by_domain_delta": {d: m["by_domain"][d]["ce"] - base["by_domain"][d]["ce"] for d in base["by_domain"]},
        }  # fmt: skip
    return out


def run_seed(f3a_cfg: str, snapshot: str, tokenizer_dir: str, checkpoint: str, out: str) -> dict:
    """One seed: activation study, then the three rank/lr arms. Reads the F3-A validation split and the TRAIN split of the adaptation domain; never test."""
    from rina.architecture.config import FoundationConfig
    from rina.data.learning import fast
    from rina.data.learning.packing import pack
    from rina.data.learning.tokenizer import Tokenizer
    from rina.training.engine import tensors
    from rina.training.f3a import EvalSet, evaluate_f3
    from rina.training.step import build

    cfg = json.loads(Path(f3a_cfg).read_text())
    snapshot, out_dir = Path(snapshot), Path(out)
    train, val = fast.verified_rows(snapshot, "train"), fast.verified_rows(snapshot, "validation")
    tok = fast.CachedTokenizer(Tokenizer(Path(tokenizer_dir), snapshot))
    domains = fast.domain_map([*train, *val])
    model_cfg = FoundationConfig(**cfg["model"])
    seq, bs, device = model_cfg.train_seq_len, cfg["batch_size"], cfg["device"]
    adapt_docs = [d for d in train if domains[d["source_id"]] == ADAPT_DOMAIN]
    es = EvalSet("validation", list(pack(val, tok, seq)), tok, val, domains, device)

    def evaluate(m):
        r = evaluate_f3(m, es, bs)
        return {
            "ce": r["ce"],
            "by_domain": {d: {"ce": v["ce"]} for d, v in r["by_domain"].items()},
            "router_load": r["router_load"],
        }

    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)  # hash-verified by the caller
    if blob["training"]["architecture"] != model_cfg.architecture_dict():
        raise ValueError("checkpoint architecture differs from the config")

    def fresh():
        m, _ = build(model_cfg, device=device, seed=cfg["init_seed"])
        m.load_state_dict(blob["training"]["model"])
        return m

    stream: list = []
    epoch = 0

    def batch_at(i):  # identical stream to H1 (same pack arguments), so H1 is the paired control
        nonlocal epoch
        while len(stream) < (i + 1) * bs:
            stream.extend(pack(adapt_docs, tok, seq, cfg["data_seed"], epoch))
            epoch += 1
        return tensors(stream[i * bs : (i + 1) * bs], device)

    hp = {k: cfg[k] for k in ("betas", "eps", "weight_decay", "clip_norm", "loss_impl", "balance_coef", "lr")}
    model = fresh()
    base = evaluate(model)
    result: dict = {"adapt_domain": ADAPT_DOMAIN, "adapt_documents": len(adapt_docs), "baseline": base}
    result["activation"] = activation_study(model, evaluate, base, [batch_at(i) for i in range(CALIBRATION_BATCHES)])
    del model
    runs = []
    for arm in RANK_ARMS:
        m = fresh()
        runs.append(adapt_rank(m, arm, batch_at, hp, evaluate))
        del m
        torch.cuda.empty_cache()
    result["runs"] = runs
    result["summary"] = summarise_rank(runs)
    result["epochs_used"] = epoch
    out_dir.mkdir(parents=True, exist_ok=False)
    write(out_dir / "h1b-result.json", result)
    return result
