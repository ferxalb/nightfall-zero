# ruff: noqa: E501
"""H1 (research/hypotheses.md): plastic-only versus full-weight adaptation of a trained Foundation, plus the growth gates on the trained model.

``adapt`` is data-agnostic (batches and evaluator are callables) so it is unit-tested with test-only tensors; ``run_seed`` binds it to the F3-A snapshot,
checkpoint and tokenizer (read-only). Arms share the batch stream, optimizer hyper-parameters and schedule; only the trainable set and the update count differ.
Matched compute: full update = forward + activation-gradients + weight-gradients (3 units); plastic-only skips the weight-gradients of every frozen weight
(2 units), so plastic-only gets ``round(1.5 N)`` updates [D]; measured wall seconds are recorded beside it. Nothing here selects a model on test data."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from rina.architecture.growth import grow_rank, plastic_parameters, set_plastic_only
from rina.training.step import train_step

COMPUTE_RATIO = 1.5  # full-update cost / plastic-only cost, analytic (3 units vs 2)


def make_opt(params, hp: dict, lr: float):
    return torch.optim.AdamW(
        params, lr=lr, betas=tuple(hp["betas"]), eps=hp["eps"], weight_decay=hp["weight_decay"], foreach=False
    )


def adapt(model, mode: str, batch_at, updates: int, lr: float, hp: dict, evaluate, eval_at, warmup: int = 20) -> dict:
    """Continue training ``model`` in place. ``mode``: ``full`` (all weights) or ``plastic`` (plastic paths only). ``batch_at(i)`` -> (ids, valid, reset);
    ``evaluate(model)`` -> dict. Returns the evaluations at ``eval_at`` (and 0), losses and cost accounting."""
    if mode not in ("full", "plastic"):
        raise ValueError("mode must be full or plastic")
    params = set_plastic_only(model, mode == "plastic")
    opt = make_opt(params, hp, lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    clip = lambda m: torch.nn.utils.clip_grad_norm_(params, hp["clip_norm"], error_if_nonfinite=True)  # noqa: E731
    out = {
        "mode": mode,
        "lr": lr,
        "updates": updates,
        "trainable_parameters": sum(p.numel() for p in params),
        "eval": {0: evaluate(model)},
        "loss": [],
    }
    started = time.monotonic()
    model.train()
    supervised = 0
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
    out["supervised_tokens"] = supervised
    out["wall_seconds"] = time.monotonic() - started
    out["compute_units"] = updates * (1.0 if mode == "full" else 1.0 / COMPUTE_RATIO)  # in full-update equivalents [D]
    set_plastic_only(model, False)
    return out


def growth_gate(model, optimizer, ids, valid, reset, new_rank: int, hp: dict, steps: int = 20) -> dict:
    """On the TRAINED model with its checkpoint optimizer state: grow, require bit-identical logits and carried moments, then train the grown plastic paths."""
    model.eval()
    with torch.no_grad():
        before = model(ids, valid=valid, reset=reset)[0].clone()
    old_rank = model.cfg.rank
    moments = {
        id(p): optimizer.state[p]["exp_avg"].abs().sum().item()
        for p in plastic_parameters(model)
        if p in optimizer.state
    }
    grow_rank(model, new_rank, optimizer=optimizer)
    with torch.no_grad():
        after = model(ids, valid=valid, reset=reset)[0]
    carried = all(
        abs(optimizer.state[p]["exp_avg"].abs().sum().item() - moments[id(p)]) <= 1e-6 * max(1.0, moments[id(p)])
        for p in plastic_parameters(model)
        if id(p) in moments
    )
    params = set_plastic_only(model)
    opt = make_opt(params, hp, hp["lr"] * 0.1)
    model.train()
    losses = [
        float(
            train_step(model, opt, [(ids, valid, reset)], loss_impl=hp["loss_impl"], balance_coef=hp["balance_coef"])[
                "ce"
            ]
        )
        for _ in range(steps)
    ]
    set_plastic_only(model, False)
    used = max(float(e.plastic_b.weight.detach()[:, old_rank:].abs().max()) for e in model.experts)
    return {
        "old_rank": old_rank, "new_rank": new_rank, "max_abs_logit_diff": float((after - before).abs().max()), "bit_identical": bool(torch.equal(after, before)),
        "checkpoint_moments_carried": carried, "grown_losses_first_last": [losses[0], losses[-1]], "new_rank_columns_used": used > 0, "finite": all(map(math.isfinite, losses)),
    }  # fmt: skip


def summarise(runs: list[dict], adapt_domain: str, step: int) -> dict:
    """Learning = CE drop on the adaptation domain; forgetting = mean CE rise over every other validation domain, both at ``step``."""
    out = []
    for r in runs:
        e0, e1 = r["eval"][0]["by_domain"], r["eval"][step]["by_domain"]
        other = [d for d in e0 if d != adapt_domain]
        out.append({
            "mode": r["mode"], "lr": r["lr"], "updates": r["updates"], "learning": e0[adapt_domain]["ce"] - e1[adapt_domain]["ce"],
            "forgetting": sum(e1[d]["ce"] - e0[d]["ce"] for d in other) / len(other), "wall_seconds": r["wall_seconds"], "compute_units": r["compute_units"],
        })  # fmt: skip
    return {"step": step, "rows": out}


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


ADAPT_DOMAIN = (
    "programming"  # pre-registered: the domain with the highest F3-A validation CE and the most distinct from prose
)
LRS = (1e-4, 3e-4, 1e-3)  # F3-A peak lr was 1e-3
UPDATES = 300  # equal supervised exposure: both arms see the same first 300 batches
PLASTIC_UPDATES = 450  # matched compute: round(COMPUTE_RATIO * 300)
OFFSETS = (-12.0, -8.0, -4.0, -2.0, 0.0)


def _slim(m: dict) -> dict:
    return {
        "ce": m["ce"],
        "by_domain": {d: {"ce": v["ce"]} for d, v in m["by_domain"].items()},
        "router_load": m["router_load"],
    }


def run_seed(f3a_cfg: str, snapshot: str, tokenizer_dir: str, checkpoint: str, out: str) -> dict:
    """One seed: growth gates on the trained model, then (3 lr) x (full 300 | plastic 450) adaptation to ``ADAPT_DOMAIN``. Reads the F3-A validation split and the
    TRAIN split of one domain; never the test split. The checkpoint is read, never written."""
    from rina.architecture.config import FoundationConfig
    from rina.architecture.growth import grow_experts, set_expert_offset
    from rina.data.learning import fast
    from rina.data.learning.packing import pack
    from rina.data.learning.tokenizer import Tokenizer
    from rina.training.engine import tensors
    from rina.training.f3a import EvalSet, evaluate_f3
    from rina.training.rs01 import make_optimizer
    from rina.training.step import build

    cfg = json.loads(Path(f3a_cfg).read_text())
    snapshot, out_dir = Path(snapshot), Path(out)
    train, val = fast.verified_rows(snapshot, "train"), fast.verified_rows(snapshot, "validation")
    tok = fast.CachedTokenizer(Tokenizer(Path(tokenizer_dir), snapshot))
    domains = fast.domain_map([*train, *val])
    seq, bs, device = FoundationConfig(**cfg["model"]).train_seq_len, cfg["batch_size"], cfg["device"]
    adapt_docs = [d for d in train if domains[d["source_id"]] == ADAPT_DOMAIN]
    es = EvalSet("validation", list(pack(val, tok, seq)), tok, val, domains, device)
    evaluate = lambda m: _slim(evaluate_f3(m, es, bs))  # noqa: E731
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)  # hash-verified by the caller
    model_cfg = FoundationConfig(**cfg["model"])
    if blob["training"]["architecture"] != model_cfg.architecture_dict():
        raise ValueError("checkpoint architecture differs from the config")

    def fresh(with_optimizer=False):
        m, _ = build(model_cfg, device=device, seed=cfg["init_seed"])
        m.load_state_dict(blob["training"]["model"])
        if not with_optimizer:
            return m
        opt = make_optimizer(m, cfg)
        opt.load_state_dict(blob["training"]["optimizer"])
        return m, opt

    stream: list = []
    epoch = 0

    def batch_at(i):
        nonlocal epoch
        while len(stream) < (i + 1) * bs:
            stream.extend(pack(adapt_docs, tok, seq, cfg["data_seed"], epoch))
            epoch += 1
        return tensors(stream[i * bs : (i + 1) * bs], device)

    ids, valid, reset = tensors(es.batches[:8], device)
    hp = {k: cfg[k] for k in ("betas", "eps", "weight_decay", "clip_norm", "loss_impl", "balance_coef", "lr")}
    model, opt = fresh(True)
    result: dict = {
        "adapt_domain": ADAPT_DOMAIN,
        "adapt_documents": len(adapt_docs),
        "baseline": evaluate(model),
        "rank_growth_gate": growth_gate(model, opt, ids, valid, reset, 2 * model_cfg.rank, hp),
    }
    model = fresh()
    base_ce = result["baseline"]["ce"]
    grown = grow_experts(model, 2)
    with torch.no_grad():
        model.eval()
        inert = evaluate(model)
        result["expert_growth"] = {
            "inert_ce_equal": inert["ce"] == base_ce,
            "inert_new_expert_load": [inert["router_load"][r][grown[0]] for r in range(2)],
            "probation": {},
        }
        for off in OFFSETS:
            for g in grown:
                set_expert_offset(model, g, off)
            m = evaluate(model)
            result["expert_growth"]["probation"][str(off)] = {
                "ce_delta": m["ce"] - base_ce,
                "new_expert_load_mean": sum(sum(r[g] for g in grown) for r in m["router_load"]) / len(m["router_load"]),
            }
    del model
    runs = []
    for lr in LRS:
        for mode, n in (("full", UPDATES), ("plastic", PLASTIC_UPDATES)):
            m = fresh()
            runs.append(adapt(m, mode, batch_at, n, lr, hp, evaluate, {150, UPDATES, n}))
            del m
            torch.cuda.empty_cache()
    result["runs"] = runs
    result["epochs_used"] = epoch
    result["summary_equal_exposure"] = summarise([r for r in runs if True], ADAPT_DOMAIN, UPDATES)
    result["summary_matched_compute"] = {
        "full_at": UPDATES,
        "plastic_at": PLASTIC_UPDATES,
        "plastic": summarise([r for r in runs if r["mode"] == "plastic"], ADAPT_DOMAIN, PLASTIC_UPDATES)["rows"],
    }
    out_dir.mkdir(parents=True, exist_ok=False)
    write(out_dir / "h1-result.json", result)
    return result
