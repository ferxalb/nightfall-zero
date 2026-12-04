# ruff: noqa: E501
"""F4-01 (research/f4/f4-01-preregistration.md): utility-guided elastic MoE. Four mechanisms on the same F3-A checkpoints, batch stream and seeds:

1. ``h1c``            H1c branching: clone child, fixed random hyperplane gate, child-only training (the paired control).
2. ``subrouter``      the same branching, but the gate is REFIT during training from the counterfactual utility delta(x) = CE_parent(x) - CE_child(x) measured on TRAIN
                      tokens (``rina.architecture.subrouter``). Router probabilities, rows and offsets are never touched.
3. ``subrouter`` + exploration: as 2, plus training-only exploration (a decaying fraction of the tokens the gate keeps on the parent is sent to the child). Inference is
                      the pure top-1 gate.
4. ``global_replay``  global full-weight adaptation, each update = the adaptation batch + one replay batch of TRAIN tokens of the other domains (the control that
                      buys retention with data instead of structure).

Held constant across arms: checkpoint, adaptation batch stream (same ``batch_at``), updates (300), batch size, optimizer, clip, schedule. NOT constant, and reported:
the extra counterfactual forwards (arms 2, 3), the replay tokens (arm 4), the learning rate (the ``b`` arms and arm 4 run at the lr stated in their name).
Only the TRAIN split feeds any gradient, any gate label and any replay; validation is only measured, test is never read. No pretrained weights, no synthetic data.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from rina.architecture.foundation import target_mask
from rina.architecture.growth import set_child_only, set_plastic_only
from rina.architecture.subrouter import counterfactual_probe, fit_gate, set_gate
from rina.architecture.topology import (
    branched_checkpoint_state,
    capture_topology,
    restore_branched_checkpoint,
    topology_digest,
    topology_summary,
)
from rina.training import f4_01_criteria as criteria
from rina.training.f4_01_criteria import ADAPT_DOMAIN
from rina.training.h1 import make_opt, write
from rina.training.h1c import branch_leaves, logits_of
from rina.training.step import train_step

UPDATES = 300
EVAL_AT = (60, 120, 180, 240, 300)
REFIT_AT = (50, 100, 150, 200, 250)  # before update u+1; update 0 has no signal (the child is a clone, delta == 0)
CALIBRATION_BATCHES = 4
SHARE, N_ROOTS = 0.5, 2
PROBE_ADAPT_BATCHES, PROBE_REPLAY_BATCHES, KEEP_PROBES = 2, 2, 3
PROBE_REPLAY_OFFSET = UPDATES  # replay stream index where the probe batches start (arm 4 uses 0..UPDATES-1; disjoint)
EXPLORE_EPS, EXPLORE_UNTIL = (
    0.10,
    150,
)  # fraction of gate-kept-on-parent tokens sent to the child, linear to 0 at update 150
GATE_FIT = {"steps": 100, "lr": 3e-3, "anchor": 1.0}
DIAG_BATCH_FACTOR = 8  # validation diagnostics use the first 8 batch-sizes of validation rows
WARMUP = 20
ARMS = (
    {"name": "a1_h1c_child_lr3e-4", "kind": "h1c", "lr": 3e-4, "explore": False},
    {"name": "a1b_h1c_child_lr1e-3", "kind": "h1c", "lr": 1e-3, "explore": False},
    {"name": "a2_subrouter_lr3e-4", "kind": "subrouter", "lr": 3e-4, "explore": False},
    {"name": "a2b_subrouter_lr1e-3", "kind": "subrouter", "lr": 1e-3, "explore": False},
    {"name": "a3_subrouter_explore_lr3e-4", "kind": "subrouter", "lr": 3e-4, "explore": True},
    {"name": "a3b_subrouter_explore_lr1e-3", "kind": "subrouter", "lr": 1e-3, "explore": True},
    {"name": "a4_global_replay_lr1e-4", "kind": "global_replay", "lr": 1e-4, "explore": False},
)  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------- analytic cost
def forward_flops_per_token(cfg) -> int:
    """Analytic matmul FLOPs of one token's forward (2 per multiply-add): output projection, then per loop the temporal projections + gates, the router and ONE expert
    (top-1: gate, up, down and the plastic path). Elementwise ops and the delta-rule recurrence are not counted. A convention for comparing arms, not a measurement."""
    d, h, r, e, v = cfg.width, cfg.hidden, cfg.rank, cfg.experts, cfg.vocab
    temporal = 2 * (3 * d * d + d * d + 2 * cfg.heads * d)
    per_loop = temporal + 2 * d * e + 2 * (3 * d * h + 2 * d * r)
    return 2 * d * v + cfg.loops * per_loop


TRAIN_UNITS = {
    "child_only": 2.0,
    "global": 3.0,
}  # forward + activation gradients (+ weight gradients for the whole model): the H1 convention (3 vs 2)


# ---------------------------------------------------------------------------------------------------------------- measurements
def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _entropy(p: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return -(p * p.clamp_min(1e-12).log()).sum(dim)


@torch.no_grad()
def routing_diagnostics(model, batches) -> dict:
    """Router entropy, expert traffic and gate decisions over the valid tokens of ``batches`` (eval mode, natural gates, all loops pooled per loop index).
    ``router_entropy``: mean entropy of the router distribution (offsets applied) per loop; ``load_entropy``: entropy of the realised expert load; ``child_load``:
    validation load of every branch child (mean over loops); ``child_share_of_parent``: share of the tokens that reach a parent which its gate sends to the child."""
    was, saved = model.training, (model.branch_trace, model.branch_force)
    model.eval()
    calls: list = []
    hook = model.router.register_forward_hook(lambda m, i, o: calls.append(o.detach().float()))
    n_exp, loops = model.cfg.experts, model.cfg.loops
    ent = torch.zeros(loops, dtype=torch.float64)
    load = torch.zeros(loops, n_exp, dtype=torch.float64)
    reach = torch.zeros(loops, n_exp, dtype=torch.float64)
    sent = torch.zeros(loops, n_exp, dtype=torch.float64)
    n_valid = 0
    try:
        for ids, valid, reset in batches:
            calls.clear()
            model.branch_trace, model.branch_force = [], None
            model(ids, valid=valid, reset=reset)
            trace, model.branch_trace = model.branch_trace, None
            mask = valid.reshape(-1)
            n_valid += int(mask.sum())
            for r in range(loops):
                rl = calls[r]
                p = (rl if model.router_offset is None else rl + model.router_offset.to(rl)).softmax(-1)
                ent[r] += float((_entropy(p) * mask).sum())
                z, route = trace[r] if trace else (None, p.argmax(-1))
                actual = model.branch_route(z, route) if trace and model.branch_child is not None else route
                load[r] += (F.one_hot(actual, n_exp).double() * mask[:, None]).sum(0).cpu()
                if model.branch_child is not None:
                    for parent, child in enumerate(model.branch_child.tolist()):
                        if child >= 0:
                            at = (route == parent) & mask
                            reach[r, parent] += float(at.sum())
                            sent[r, parent] += float((at & (actual == child)).sum())
    finally:
        hook.remove()
        model.branch_trace, model.branch_force = saved
        model.train(was)
    n = max(n_valid, 1)
    load_frac = load / n
    out = {
        "router_entropy": (ent / n).tolist(), "load_entropy": [float(_entropy(load_frac[r])) for r in range(loops)], "load": load_frac.tolist(),
        "load_sum_min": float(load_frac.sum(-1).min()), "load_sum_max": float(load_frac.sum(-1).max()), "validation_tokens": n_valid,
        "experts_with_traffic": [int((load_frac[r] > 1e-3).sum()) for r in range(loops)],
    }  # fmt: skip
    if model.branch_child is not None:
        pairs = [(p, c) for p, c in enumerate(model.branch_child.tolist()) if c >= 0]
        out["pairs"] = [list(pc) for pc in pairs]
        out["child_load"] = [float(load_frac[:, c].mean()) for _, c in pairs]
        out["parent_traffic"] = [float((reach[:, p] / n).mean()) for p, _ in pairs]
        out["child_share_of_parent"] = [
            float(sent[:, p].sum() / reach[:, p].sum()) if reach[:, p].sum() > 0 else 0.0 for p, _ in pairs
        ]
    return out


@torch.no_grad()
def forward_latency_ms(model, batch, repeat: int = 5, warm: int = 2) -> float:
    """Median wall milliseconds of one eval-mode forward of ``batch`` (CUDA-synchronised)."""
    ids, valid, reset = batch
    was = model.training
    model.eval()
    times = []
    try:
        for i in range(warm + repeat):
            _sync()
            t0 = time.perf_counter()
            model(ids, valid=valid, reset=reset)
            _sync()
            if i >= warm:
                times.append((time.perf_counter() - t0) * 1e3)
    finally:
        model.train(was)
    return statistics.median(times)


@torch.no_grad()
def causality_diff(model, batch) -> float:
    """Max |logit difference| at positions <= t when every token after t is replaced (t = T // 2). 0 up to rounding for a causal model."""
    ids, valid, reset = batch
    t = ids.shape[1] // 2
    other = ids.clone()
    other[:, t + 1 :] = (other[:, t + 1 :] + 1) % model.cfg.vocab
    a, b = logits_of(model, (ids, valid, reset)), logits_of(model, (other, valid, reset))
    return float((a[:, : t + 1] - b[:, : t + 1]).abs().max())


def tensor_bytes(tensors) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for c in iter(lambda: f.read(1 << 23), b""):
            h.update(c)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------- one arm
def explore_eps_at(update: int) -> float:
    """Exploration fraction used for the batch of update ``update`` (1-based): linear from EXPLORE_EPS to 0 at EXPLORE_UNTIL, 0 after."""
    return max(0.0, EXPLORE_EPS * (1.0 - (update - 1) / EXPLORE_UNTIL)) if update <= EXPLORE_UNTIL else 0.0


def run_arm(
    model,
    arm: dict,
    *,
    batch_at,
    replay_at,
    calib_batches,
    hp: dict,
    evaluate,
    diag_batches,
    probe_batch,
    explore_seed: int,
    updates: int | None = None,
    eval_at=None,
    refit_at=None,
    warmup: int | None = None,
) -> dict:
    """Run one arm on a fresh F3-A model. Returns metrics plus the final model state for the caller to persist (``out['_final']``)."""
    updates, eval_at, refit_at = (
        UPDATES if updates is None else updates,
        EVAL_AT if eval_at is None else eval_at,
        REFIT_AT if refit_at is None else refit_at,
    )
    warmup = WARMUP if warmup is None else warmup
    kind, lr = arm["kind"], arm["lr"]
    cfg0 = model.cfg
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    flops_tok = forward_flops_per_token(cfg0)
    out: dict = {
        "name": arm["name"], "kind": kind, "lr": lr, "updates": updates, "explore": arm["explore"], "eval": {0: evaluate(model)}, "diag": {}, "loss": [],
        "preservation": [], "refits": [], "branch_trace": [], "cost": {},
    }  # fmt: skip
    out["diag"][0] = routing_diagnostics(model, diag_batches)
    out["latency_ms_base"] = forward_latency_ms(model, probe_batch)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    pairs: list = []
    if kind == "global_replay":
        params = set_plastic_only(model, False)
        units = TRAIN_UNITS["global"]
    else:
        pre_eval, pre_logits = out["eval"][0], logits_of(model, calib_batches[0])
        pairs = branch_leaves(model, None, calib_batches, SHARE, N_ROOTS, seed=0)
        post_eval, post_logits = evaluate(model), logits_of(model, calib_batches[0])
        out["branch_trace"] = [[p, c] for p, c in pairs]
        out["preservation"].append({
            "update": 0, "ce_delta": post_eval["ce"] - pre_eval["ce"], "max_abs_logit_delta": float((post_logits - pre_logits).abs().max()),
            "max_domain_ce_delta": max(abs(post_eval["by_domain"][d]["ce"] - pre_eval["by_domain"][d]["ce"]) for d in pre_eval["by_domain"]),
        })  # fmt: skip
        out["gate_initial"] = {str(p): {"bias": float(model.branch_bias[p])} for p, _ in pairs}
        gate0 = {p: (model.branch_dir[p].detach().clone(), float(model.branch_bias[p])) for p, _ in pairs}
        params = set_child_only(model, [c for _, c in pairs], False)
        units = TRAIN_UNITS["child_only"]
        out["diag_branched_0"] = routing_diagnostics(model, diag_batches)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    opt = make_opt(params, hp, lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    norms: list = []

    def clip(m):
        norms.append(torch.nn.utils.clip_grad_norm_(params, hp["clip_norm"], error_if_nonfinite=True))

    explore = arm["explore"]
    if explore:
        model.branch_explore_gen = torch.Generator(device=model.router.weight.device).manual_seed(explore_seed)
    probes: dict = {p: [] for p, _ in pairs}
    t_train = t_probe = t_eval = 0.0
    supervised = new_tokens = replay_tokens = 0
    probe_forwards = probe_tokens = 0
    model.train()
    for u in range(1, updates + 1):
        if kind == "subrouter" and (u - 1) in refit_at:
            _sync()
            t0 = time.perf_counter()
            pb = [batch_at(u - 1 - j) for j in range(1, PROBE_ADAPT_BATCHES + 1) if u - 1 - j >= 0] or [batch_at(0)]
            pb += [
                replay_at(PROBE_REPLAY_OFFSET + PROBE_REPLAY_BATCHES * len(out["refits"]) + j)
                for j in range(PROBE_REPLAY_BATCHES)
            ]
            probe = counterfactual_probe(model, pb, [p for p, _ in pairs])
            probe_forwards += probe["cost"]["forwards"]
            probe_tokens += probe["cost"]["forward_tokens"]
            rec = {"update": u - 1, "per_parent": {}}
            for p, _ in pairs:
                got = probe["by_parent"][p]
                probes[p] = [*probes[p], got][-KEEP_PROBES:]
                z, delta = torch.cat([g["z"] for g in probes[p]]), torch.cat([g["delta"] for g in probes[p]])
                fit = fit_gate(model.branch_dir[p], float(model.branch_bias[p]), z, delta, **GATE_FIT)
                if not fit["no_signal"]:
                    set_gate(model, p, fit["w"], fit["b"])
                rec["per_parent"][str(p)] = {
                    "tokens": int(got["delta"].numel()), "mean_delta": float(got["delta"].mean()) if got["delta"].numel() else 0.0,
                    "share_delta_positive": float((got["delta"] > 0).float().mean()) if got["delta"].numel() else 0.0,
                    **{k: v for k, v in fit.items() if k not in ("w",)},
                }  # fmt: skip
            out["refits"].append(rec)
            _sync()
            t_probe += time.perf_counter() - t0
        if explore:
            model.branch_explore_eps = explore_eps_at(u)
        _sync()
        t0 = time.perf_counter()
        adapt = batch_at(u - 1)
        micro = [adapt] + ([replay_at(u - 1)] if kind == "global_replay" else [])
        step = train_step(
            model, opt, micro, loss_impl=hp["loss_impl"], balance_coef=hp["balance_coef"], before_optimizer=clip
        )
        sched.step()
        _sync()
        t_train += time.perf_counter() - t0
        loss = float(step["ce"])
        if not math.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at update {u}")
        out["loss"].append(loss)
        n_new = int(target_mask(*adapt).sum())
        supervised += int(step["supervised_tokens"])
        new_tokens += n_new
        replay_tokens += int(step["supervised_tokens"]) - n_new
        if u in eval_at:
            _sync()
            t0 = time.perf_counter()
            model.branch_explore_eps = 0.0
            out["eval"][u] = evaluate(model)
            out["diag"][u] = routing_diagnostics(model, diag_batches)
            _sync()
            t_eval += time.perf_counter() - t0
    model.branch_explore_eps = 0.0
    model.branch_explore_gen = None
    gn = torch.stack(norms).float().cpu()
    after = model.state_dict()
    out["frozen_unchanged"] = (
        all(
            torch.equal(v, after[k][: v.shape[0]]) if k == "router.weight" else torch.equal(v, after[k])
            for k, v in base_state.items()
        )
        if kind != "global_replay"
        else None
    )  # every ORIGINAL tensor (router rows included) bit-identical: only children (and the gate tables, which are not weights) changed
    if pairs:
        out["gate_drift"] = {
            str(p): {"cosine_to_initial": float(F.cosine_similarity(model.branch_dir[p], gate0[p][0], dim=0)), "bias_initial": gate0[p][1], "bias_final": float(model.branch_bias[p])}
            for p, _ in pairs
        }  # fmt: skip
    tok_per_step = supervised / updates
    train_flops = supervised * flops_tok * units
    probe_flops = probe_tokens * flops_tok
    out["cost"] = {
        "supervised_tokens": supervised, "new_data_supervised_tokens": new_tokens, "replay_supervised_tokens": replay_tokens, "train_seconds": t_train, "probe_seconds": t_probe,
        "eval_seconds": t_eval, "supervised_tokens_per_second_train": supervised / t_train if t_train else None,
        "supervised_tokens_per_second_incl_probe": supervised / (t_train + t_probe) if t_train + t_probe else None, "probe_forwards": probe_forwards,
        "probe_forward_tokens": probe_tokens, "forward_flops_per_token": flops_tok, "train_flops_analytic": train_flops, "probe_flops_analytic": probe_flops,
        "total_flops_analytic": train_flops + probe_flops, "probe_share_of_total": probe_flops / (train_flops + probe_flops), "train_units": units,
        "supervised_tokens_per_step": tok_per_step, "trainable_parameters": sum(p.numel() for p in params), "total_parameters": sum(p.numel() for p in model.parameters()),
        "optimizer_state_bytes": sum(v.numel() * v.element_size() for s in opt.state.values() for v in s.values() if torch.is_tensor(v)),
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
    }  # fmt: skip
    out["gradients"] = {
        "norm_mean": float(gn.mean()), "norm_max": float(gn.max()), "norm_p95": float(gn.quantile(0.95)), "norm_first": float(gn[0]), "norm_last": float(gn[-1]),
        "clipped_fraction": float((gn > hp["clip_norm"]).float().mean()), "clip_norm": hp["clip_norm"],
    }  # fmt: skip
    out["latency_ms_final"] = forward_latency_ms(model, probe_batch)
    out["_trainable"] = (names, opt)
    set_child_only(model, [])
    return out


# ---------------------------------------------------------------------------------------------------------------- integrity + persistence
def persist_arm(
    model, arm_out: dict, base_cfg, base_fresh, hp, step: int, directory: Path, meta: dict, probe_batch
) -> dict:
    """Write one arm's append-only directory (checkpoint.pt, summary.json, manifest.json, integrity.json, status.json, init_report.json, metrics.jsonl), reload the
    checkpoint into a fresh BASE model and require bit-identical logits and a verified topology digest. Never overwrites: the directory must not exist."""
    directory.mkdir(parents=True, exist_ok=False)
    names, opt = arm_out.pop("_trainable")
    state = branched_checkpoint_state(model, opt, step, base_cfg, trainable_names=names)
    ckpt = directory / "checkpoint.pt"
    torch.save(state, ckpt)
    ref = logits_of(model, probe_batch)
    by_name = lambda m, ns: make_opt([dict(m.named_parameters())[n] for n in ns], hp, arm_out["lr"])  # noqa: E731
    rebuilt, _, got_step = restore_branched_checkpoint(
        base_fresh(), torch.load(ckpt, map_location="cpu", weights_only=False), by_name
    )
    topo = capture_topology(model, base_cfg)
    integrity = {
        "roundtrip_bit_identical": bool(torch.equal(logits_of(rebuilt, probe_batch), ref)), "roundtrip_step": got_step == step,
        "topology_digest": topology_digest(topo), "topology_digest_verified": topology_digest(capture_topology(rebuilt, base_cfg)) == topology_digest(topo),
        "topology": topology_summary(topo), "checkpoint_sha256": sha256_file(ckpt), "checkpoint_bytes": ckpt.stat().st_size,
        "causality_max_abs_diff": causality_diff(model, probe_batch),
    }  # fmt: skip
    a = logits_of(model, probe_batch)
    model.branch_explore_eps = 0.1  # eval ignores exploration: two eval forwards with it armed must be identical
    model.branch_explore_gen = torch.Generator(device=model.router.weight.device).manual_seed(0)
    integrity["eval_deterministic"] = bool(torch.equal(logits_of(model, probe_batch), a))
    model.branch_explore_eps, model.branch_explore_gen = 0.0, None
    manifest = {
        **meta,
        "arm": arm_out["name"],
        "kind": arm_out["kind"],
        "lr": arm_out["lr"],
        "explore": arm_out["explore"],
        "checkpoint_sha256": integrity["checkpoint_sha256"],
        "topology_digest": integrity["topology_digest"],
    }
    write(directory / "integrity.json", integrity)
    write(directory / "manifest.json", manifest)
    write(
        directory / "init_report.json",
        {
            "branch_trace": arm_out["branch_trace"],
            "preservation": arm_out["preservation"],
            "gate_initial": arm_out.get("gate_initial"),
        },
    )
    write(
        directory / "status.json",
        {
            "state": "complete",
            "update": step,
            "frozen_unchanged": arm_out["frozen_unchanged"],
            **{k: integrity[k] for k in ("roundtrip_bit_identical", "topology_digest_verified")},
        },
    )
    write(directory / "summary.json", {k: v for k, v in arm_out.items() if k not in ("loss",)})
    with (directory / "metrics.jsonl").open("w", encoding="utf-8") as f:
        for i, loss in enumerate(arm_out["loss"], 1):
            f.write(json.dumps({"update": i, "ce": loss}, allow_nan=False) + "\n")
        for u, e in sorted(arm_out["eval"].items()):
            f.write(
                json.dumps(
                    {
                        "update": u,
                        "validation_ce": e["ce"],
                        "by_domain": {d: v["ce"] for d, v in e["by_domain"].items()},
                    },
                    allow_nan=False,
                )
                + "\n"
            )
    arm_out["integrity"] = integrity
    return integrity


def verify_identity(binding: dict, snapshot: Path, tokenizer_dir: Path) -> dict:
    """Refuse unless the snapshot id and the snapshot/tokenizer manifests are exactly those bound by the F3-A run that trained the checkpoint."""
    got = {
        "snapshot": Path(snapshot).name,
        "snapshot_manifest_sha256": sha256_file(Path(snapshot) / "manifest.json"),
        "tokenizer_manifest_sha256": sha256_file(Path(tokenizer_dir) / "manifest.json"),
    }
    bad = [k for k, v in got.items() if binding.get(k) != v]
    if bad:
        raise PermissionError(f"identity differs from the F3-A binding: {bad}")
    return got


# ---------------------------------------------------------------------------------------------------------------- seed driver
def run_seed(
    f3a_cfg: str, snapshot: str, tokenizer_dir: str, checkpoint: str, out: str, f3a_manifest: str | None = None
) -> dict:
    """One seed: every arm on a fresh copy of the F3-A checkpoint. Reads the F3-A validation split and the TRAIN split (adaptation domain and replay domains)."""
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
    replay_docs = [d for d in train if domains[d["source_id"]] != ADAPT_DOMAIN]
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

    def stream_of(docs, seed):
        stream: list = []
        state = {"epoch": 0}

        def at(i):
            while len(stream) < (i + 1) * bs:
                stream.extend(pack(docs, tok, seq, seed, state["epoch"]))
                state["epoch"] += 1
            return tensors(stream[i * bs : (i + 1) * bs], device)

        return at, state

    batch_at, adapt_state = stream_of(adapt_docs, cfg["data_seed"])  # identical stream to H1/H1b/H1c
    replay_at, replay_state = stream_of(replay_docs, cfg["data_seed"] + 7919)
    hp = {k: cfg[k] for k in ("betas", "eps", "weight_decay", "clip_norm", "loss_impl", "balance_coef", "lr")}
    calib = [batch_at(i) for i in range(CALIBRATION_BATCHES)]
    diag_batches = [
        tensors(es.batches[i : i + bs], device) for i in range(0, min(len(es.batches), DIAG_BATCH_FACTOR * bs), bs)
    ]
    probe_batch = diag_batches[0]
    binding = json.loads(Path(f3a_manifest).read_text())["binding"] if f3a_manifest else None
    identity = verify_identity(binding, snapshot, Path(tokenizer_dir)) if binding else None
    meta = {
        "experiment": "f4-01-utility-guided-elastic-moe", "snapshot": snapshot.name, "tokenizer": Path(tokenizer_dir).name, "f3a_binding": binding, "f3a_checkpoint": str(checkpoint),
        "f3a_config": cfg, "data_seed": cfg["data_seed"], "init_seed": cfg["init_seed"], "thresholds_digest": criteria.thresholds_digest(),
    }  # fmt: skip
    result: dict = {
        "adapt_domain": ADAPT_DOMAIN, "adapt_documents": len(adapt_docs), "replay_documents": len(replay_docs), "share": SHARE, "n_roots": N_ROOTS, "baseline": evaluate(fresh()),
        "thresholds_digest": criteria.thresholds_digest(), "arms": [a["name"] for a in ARMS], "identity": identity,
    }  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=False)
    runs = {}
    for arm in ARMS:
        m = fresh()
        r = run_arm(
            m, arm, batch_at=batch_at, replay_at=replay_at, calib_batches=calib, hp=hp, evaluate=evaluate, diag_batches=diag_batches, probe_batch=probe_batch,
            explore_seed=cfg["data_seed"] + 104729,
        )  # fmt: skip
        persist_arm(m, r, model_cfg, fresh, hp, UPDATES, out_dir / arm["name"], meta, probe_batch)
        runs[arm["name"]] = r
        del m
        torch.cuda.empty_cache()
    result["runs"] = runs
    result["epochs_used"] = {"adapt": adapt_state["epoch"], "replay": replay_state["epoch"]}
    write(
        out_dir / "f4-01-result.json", result
    )  # criteria are judged across seeds by the analysis script, never inside one job
    return result
