# ruff: noqa: E501
"""H1c (follow-up of H1b, research/h1b/analysis.md): recursive expert branching with function-preserving initialisation.

A branched expert keeps the router probability (output weight) untouched and subdivides its traffic internally between the frozen parent and a trainable
clone (the child) through a fixed hard gate (``growth.branch_expert``). The question: does training ONLY the child improve the stability-plasticity
trade-off (forgetting per unit of learning, F/L) seen in H1/H1b? Controls are the H1 arms (same checkpoint, batch stream, seeds), read from the H1 evidence,
not re-run: full-weight arms at lr 1e-4 / 3e-4 (300 updates) and the plastic arm (rank 16, lr 1e-3, 450 updates).
Branching and the gate bias use only adaptation-domain TRAIN tokens. Validation is only measured; nothing is selected on validation or test data."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from rina.architecture.growth import branch_expert, set_child_only
from rina.training.h1 import ADAPT_DOMAIN, make_opt, write
from rina.training.h1b import routing_stats, summarise_rank
from rina.training.step import train_step

SHARE = 0.5  # fraction of a branched expert's tokens given to its child, fixed before running
N_ROOTS = 2  # the busiest experts on the calibration tokens (same count as the H1b clones)
CALIBRATION_BATCHES = 4  # adaptation-domain train batches
ARMS = (
    {"name": "child_plastic_d1_lr1e-3", "lr": 1e-3, "plastic_only": True, "branch_at": (0,), "updates": 450, "eval_at": (150, 300, 450)},
    {"name": "child_full_d1_lr1e-4", "lr": 1e-4, "plastic_only": False, "branch_at": (0,), "updates": 300, "eval_at": (100, 200, 300)},
    {"name": "child_full_d1_lr3e-4", "lr": 3e-4, "plastic_only": False, "branch_at": (0,), "updates": 300, "eval_at": (100, 200, 300)},
    {"name": "child_full_d3_lr3e-4", "lr": 3e-4, "plastic_only": False, "branch_at": (0, 100, 200), "updates": 300, "eval_at": (100, 200, 300)},
)  # fmt: skip


def route_indices(model, z: torch.Tensor, rl: torch.Tensor) -> torch.Tensor:
    """Expert that computes each calibration token now (router choice, then any existing branches)."""
    off = model.router_offset
    return model.branch_route(z, (rl if off is None else rl + off.to(rl)).argmax(-1))


@torch.no_grad()
def logits_of(model, batch) -> torch.Tensor:
    ids, valid, reset = batch
    was = model.training
    model.eval()
    try:
        return model(ids, valid=valid, reset=reset)[0].float()
    finally:
        model.train(was)


def branch_leaves(
    model, leaves: list[int] | None, calib_batches, share: float = SHARE, n_roots: int = N_ROOTS, seed: int = 0
):
    """Branch the busiest ``n_roots`` experts (``leaves`` None) or the given leaves. Returns [(parent, child)]. Uses TRAIN tokens only."""
    z, rl = routing_stats(model, calib_batches)
    idx = route_indices(model, z, rl)
    if leaves is None:
        count = torch.bincount(idx, minlength=model.cfg.experts)
        leaves = [int(i) for i in count.argsort(descending=True)[:n_roots]]
    pairs = []
    for k, p in enumerate(leaves):
        pairs.append((p, branch_expert(model, p, z[idx == p], share, seed=seed + 1 + k, allow_recursion=True)))
    return pairs


def adapt_branch(
    model,
    arm: dict,
    batch_at,
    hp: dict,
    evaluate,
    calib_batches,
    share: float = SHARE,
    n_roots: int = N_ROOTS,
    warmup: int = 20,
) -> dict:
    """Branch at the scheduled updates, train only the newest children (earlier children and every original weight stay frozen) with a fresh optimizer per phase.
    Records at each branching: CE change and max |logit change| (function preservation), measured with the same weights on both sides."""
    updates, eval_at = arm["updates"], tuple(arm["eval_at"])
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    out = {
        "name": arm["name"], "lr": arm["lr"], "updates": updates, "plastic_only": arm["plastic_only"], "share": share, "branch_trace": [], "preservation": [],
        "eval": {0: evaluate(model)}, "loss": [],
    }  # fmt: skip
    boundaries = [*arm["branch_at"], updates]
    leaves: list[int] | None = None
    started, supervised, phase_trainable = time.monotonic(), 0, []
    for phase, (u0, u1) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        pre_eval, pre_logits = evaluate(model), logits_of(model, calib_batches[0])
        pairs = branch_leaves(model, leaves, calib_batches, share, n_roots, seed=100 * phase)
        post_eval, post_logits = evaluate(model), logits_of(model, calib_batches[0])
        out["branch_trace"].append([u0, [list(p) for p in pairs]])
        out["preservation"].append({
            "update": u0, "ce_delta": post_eval["ce"] - pre_eval["ce"], "max_abs_logit_delta": float((post_logits - pre_logits).abs().max()),
            "max_domain_ce_delta": max(abs(post_eval["by_domain"][d]["ce"] - pre_eval["by_domain"][d]["ce"]) for d in pre_eval["by_domain"]),
            "child_load_validation": [sum(r[c] for r in post_eval["router_load"]) / len(post_eval["router_load"]) for _, c in pairs],
        })  # fmt: skip
        leaves = [c for _, c in pairs]
        params = set_child_only(model, leaves, arm["plastic_only"])
        phase_trainable.append(sum(p.numel() for p in params))
        opt = make_opt(params, hp, arm["lr"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
        clip = lambda m, ps=params: torch.nn.utils.clip_grad_norm_(ps, hp["clip_norm"], error_if_nonfinite=True)  # noqa: E731
        model.train()
        for u in range(u0 + 1, u1 + 1):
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
    after = model.state_dict()
    out["frozen_unchanged"] = all(
        torch.equal(v, after[k][: v.shape[0]]) if k == "router.weight" else torch.equal(v, after[k])
        for k, v in base_state.items()
    )  # every ORIGINAL tensor (router rows included) is bit-identical after training: only children were trained
    out["trainable_parameters_per_phase"] = phase_trainable
    out["supervised_tokens"] = supervised
    out["wall_seconds"] = time.monotonic() - started
    last = out["eval"][max(out["eval"])]["router_load"]
    out["final_leaf_load_validation"] = [sum(r[c] for r in last) / len(last) for c in leaves]
    set_child_only(model, [])
    return out


def run_seed(f3a_cfg: str, snapshot: str, tokenizer_dir: str, checkpoint: str, out: str) -> dict:
    """One seed: the branching arms. Reads the F3-A validation split and the TRAIN split of the adaptation domain; never test."""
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

    def batch_at(i):  # identical stream to H1/H1b (same pack arguments), so the H1 arms are the paired controls
        nonlocal epoch
        while len(stream) < (i + 1) * bs:
            stream.extend(pack(adapt_docs, tok, seq, cfg["data_seed"], epoch))
            epoch += 1
        return tensors(stream[i * bs : (i + 1) * bs], device)

    hp = {k: cfg[k] for k in ("betas", "eps", "weight_decay", "clip_norm", "loss_impl", "balance_coef", "lr")}
    calib = [batch_at(i) for i in range(CALIBRATION_BATCHES)]
    result: dict = {
        "adapt_domain": ADAPT_DOMAIN,
        "adapt_documents": len(adapt_docs),
        "share": SHARE,
        "n_roots": N_ROOTS,
    }
    runs = []
    for arm in ARMS:
        m = fresh()
        if not runs:
            result["baseline"] = evaluate(m)
        runs.append(adapt_branch(m, arm, batch_at, hp, evaluate, calib))
        del m
        torch.cuda.empty_cache()
    result["runs"] = runs
    result["summary"] = summarise_rank(runs)
    result["epochs_used"] = epoch
    out_dir.mkdir(parents=True, exist_ok=False)
    write(out_dir / "h1c-result.json", result)
    return result
