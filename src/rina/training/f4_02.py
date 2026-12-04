# ruff: noqa: E501
"""F4-02 (research/f4/f4-02-preregistration.md): elastic continual learning. Does functional expert growth + global adaptation beat continuing to train the existing capacity?

Four arms on the same F3-A checkpoints, seeds and adaptation/replay batch streams (the streams of F4-01 a4, so arm 1 replicates it):

1. ``g1`` global adaptation + full replay (replicates F4-01 a4: lr 1e-4, one replay batch per adaptation batch, 300 updates).
2. ``g2`` global adaptation + reduced replay (25% of the replay rows), run to the compute that arm 3 spent.
3. ``g3`` functional growth (H1c branching, function-preserving, 2 busiest experts, share 0.5, fixed random gate) -> 60 child-only updates (originals frozen) -> 300 global
         updates with full replay on ALL weights (children included).
4. ``g4`` global adaptation + full replay, NO growth, run until its analytic training FLOPs reach those of arm 3 (equal-compute control of arm 3).

Not introduced: subrouter optimisation, SSA, HiRes, halting, exploration. Only TRAIN tokens feed any gradient; validation is only measured; test is never read.
Every arm is evaluated every 30 updates (validation CE per domain + CE on a fixed TRAIN-document probe per domain, to separate generalisation from memorisation), with routing
by domain, the cumulative exposure ledger (first pass vs repeated, in this run's streams) and cumulative analytic FLOPs, so arms are comparable at equal data and at equal compute.
Gradient interference (cosine of the adaptation gradient with the gradient of each replay domain) is measured on separate TRAIN probe batches every 30 global updates; the probes
cost forward+backward passes that are reported separately and never counted as training compute (identical cadence in every arm).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from rina.architecture.foundation import target_mask
from rina.architecture.growth import set_child_only, set_plastic_only
from rina.training import f4_02_criteria as C
from rina.training.f4_01 import (
    DIAG_BATCH_FACTOR,
    N_ROOTS,
    SHARE,
    WARMUP,
    _entropy,
    _sync,
    forward_flops_per_token,
    forward_latency_ms,
    persist_arm,
    routing_diagnostics,
    verify_identity,
)
from rina.training.h1 import make_opt, write
from rina.training.h1c import branch_leaves, logits_of
from rina.training.step import train_step

ARMS = (
    {"name": C.A1, "kind": "global_replay", "lr": C.GLOBAL_LR, "replay_fraction": 1.0},
    {"name": C.A3, "kind": "grow_global", "lr": C.GLOBAL_LR, "replay_fraction": 1.0},
    {"name": C.A4, "kind": "global_replay", "lr": C.GLOBAL_LR, "replay_fraction": 1.0},
    {"name": C.A2, "kind": "global_replay", "lr": C.GLOBAL_LR, "replay_fraction": C.REPLAY_FRACTION_REDUCED},
)  # fmt: skip  # execution order: A3 before A4 and A2 because they run until A3's compute is reached
MAX_UPDATES = 800  # hard cap of any arm (A2 needs ~513); a run that hits it is reported as not compute-matched, never silently stopped
PROBE_SEED_OFFSET = 15485863


# ---------------------------------------------------------------------------------------------------------------- streams and rows
class RowStream:
    """Packed rows of one document set, epoch after epoch (``make_epoch(e)`` -> packed rows, exactly the F4-01 construction), with the epoch of every row so a batch can be split
    into first exposure and repeats WITHIN this run."""

    def __init__(self, make_epoch, rows_per_batch: int, to_tensors):
        self.make_epoch, self.bs, self.to_tensors = make_epoch, rows_per_batch, to_tensors
        self.rows: list = []
        self.row_epoch: list[int] = []
        self.epoch = 0

    def _fill(self, i: int) -> None:
        while len(self.rows) < (i + 1) * self.bs:
            new = list(self.make_epoch(self.epoch))
            self.rows.extend(new)
            self.row_epoch.extend([self.epoch] * len(new))
            self.epoch += 1

    def batch(self, i: int):
        self._fill(i)
        return self.to_tensors(self.rows[i * self.bs : (i + 1) * self.bs])

    def epochs(self, i: int) -> list[int]:
        self._fill(i)
        return self.row_epoch[i * self.bs : (i + 1) * self.bs]


def take_rows(batch, k: int):
    """First ``k`` rows of (ids, valid, reset)."""
    return tuple(None if x is None else x[:k] for x in batch)


def row_targets(batch) -> list[int]:
    return target_mask(*batch).sum(1).tolist()


# ---------------------------------------------------------------------------------------------------------------- measurements
@torch.no_grad()
def routed_experts(model, batch) -> tuple[torch.Tensor, int]:
    """Expert that computes each token, per loop: LongTensor [loops, B*T] (natural gates, eval mode). Returns (experts, B*T). Read-only."""
    was, saved = model.training, (model.branch_trace, model.branch_force)
    model.eval()
    calls: list = []
    hook = model.router.register_forward_hook(lambda m, i, o: calls.append(o.detach().float()))
    ids, valid, reset = batch
    try:
        model.branch_trace, model.branch_force = [], None
        model(ids, valid=valid, reset=reset)
        trace, model.branch_trace = model.branch_trace, None
        out = []
        for r in range(model.cfg.loops):
            rl = calls[r]
            logits = rl if model.router_offset is None else rl + model.router_offset.to(rl)
            route = logits.argmax(-1)
            if trace and model.branch_child is not None:
                z, route = trace[r]
                actual = model.branch_route(z, route)
            else:
                actual = route
            out.append(actual)
        return torch.stack(out), ids.numel()
    finally:
        hook.remove()
        model.branch_trace, model.branch_force = saved
        model.train(was)


def js_divergence(p: list[float], q: list[float]) -> float:
    """Jensen-Shannon divergence (nats) of two distributions."""
    m = [(a + b) / 2 for a, b in zip(p, q, strict=True)]

    def kl(x, y):
        return sum(a * math.log(a / b) for a, b in zip(x, y, strict=True) if a > 0)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


@torch.no_grad()
def utilization_by_domain(model, eval_set, batch_size: int, device, tensors, n_chunks: int = DIAG_BATCH_FACTOR) -> dict:
    """Expert utilisation by validation domain: tokens are attributed to the domain of the target they predict (``EvalSet.rows_domain``; unsupervised positions skipped).
    Per domain: expert share pooled over loops, entropy of that share, share held by grown children, plus the mean pairwise Jensen-Shannon divergence between domains
    (0 = every domain routes alike). Read-only; first ``n_chunks * batch_size`` validation rows (the same rows as the routing diagnostics)."""
    n_dom, n_exp, loops = len(eval_set.domain_names), model.cfg.experts, model.cfg.loops
    counts = torch.zeros(n_dom, loops, n_exp, dtype=torch.float64)
    rows = eval_set.batches[: n_chunks * batch_size]
    for off in range(0, len(rows), batch_size):
        batch = tensors(rows[off : off + batch_size], device)
        experts, _ = routed_experts(model, batch)
        dom = torch.stack(eval_set.rows_domain[off : off + batch_size]).to(device).reshape(-1)
        for d in range(n_dom):
            sel = dom == d
            if sel.any():
                hot = F.one_hot(experts[:, sel], n_exp).double().sum(1)  # [loops, n_exp]
                counts[d] += hot.cpu()
    tokens = counts.sum((1, 2)) / loops
    share = counts.sum(1) / counts.sum((1, 2))[:, None].clamp(min=1)  # [dom, n_exp]
    children = [c for c in (model.branch_child.tolist() if model.branch_child is not None else []) if c >= 0]
    out = {
        "domains": list(eval_set.domain_names), "tokens": tokens.tolist(), "expert_share": share.tolist(), "entropy": [float(_entropy(share[d])) for d in range(n_dom)],
        "child_share": [float(share[d, children].sum()) if children else 0.0 for d in range(n_dom)], "experts_with_traffic": [int((share[d] > 1e-3).sum()) for d in range(n_dom)],
    }  # fmt: skip
    pairs = [(a, b) for a in range(n_dom) for b in range(a + 1, n_dom) if tokens[a] > 0 and tokens[b] > 0]
    out["mean_pairwise_js"] = (
        sum(js_divergence(share[a].tolist(), share[b].tolist()) for a, b in pairs) / len(pairs) if pairs else 0.0
    )
    return out


class _NoopOptimizer:
    """Lets ``train_step`` run forward + loss + backward (the identical loss path, ExpertActivity release included) and hands the gradients to ``before_optimizer``
    without changing a weight."""

    def __init__(self, params):
        self.params = list(params)

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def step(self):
        return None


def _flat_grad(model, params, batch, hp) -> tuple[torch.Tensor, int]:
    box: list = []

    def grab(m):
        box.append(
            torch.cat(
                [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float() for p in params]
            ).clone()
        )

    step = train_step(
        model, _NoopOptimizer(params), [batch], loss_impl=hp["loss_impl"], balance_coef=0.0, before_optimizer=grab
    )
    for p in params:
        p.grad = None
    return box[0], int(step["supervised_tokens"])


def gradient_interference(model, params, adapt_batch, domain_batches: dict, hp: dict) -> dict:
    """Cosine between the gradient of the adaptation batch and the gradient of one replay batch of each other domain (CE only, no balance term, all trainable weights),
    plus gradient norms and the cosine with the mean replay gradient. Negative cosine = the adaptation step undoes replay-domain loss to first order. No weight is changed.
    Returns (record, supervised tokens processed)."""
    was = model.training
    model.train()
    g_a, n_tok = _flat_grad(model, params, adapt_batch, hp)
    grads = {}
    for d, b in sorted(domain_batches.items()):
        grads[d], n = _flat_grad(model, params, b, hp)
        n_tok += n
    model.train(was)
    na = float(g_a.norm())
    cos = {d: float(torch.dot(g_a, g) / max(na * float(g.norm()), 1e-30)) for d, g in grads.items()}
    mean_g = torch.stack(list(grads.values())).mean(0)
    return {
        "cosine": cos, "cosine_mean_replay": float(torch.dot(g_a, mean_g) / max(na * float(mean_g.norm()), 1e-30)), "norm_adapt": na, "norm": {d: float(g.norm()) for d, g in grads.items()},
        "parameters": int(g_a.numel()),
    }, n_tok  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------- one arm
def _ledger(c: dict) -> dict:
    return {k: v for k, v in c.items()}


def run_arm(
    model,
    arm: dict,
    *,
    adapt,
    replay,
    calib_batches,
    hp: dict,
    evaluate,
    diag_batches,
    probe_batch,
    util_fn=None,
    domain_probe_at=None,
    until_flops: float | None = None,
    global_updates: int = C.REFERENCE_UPDATES,
    growth_updates: int = C.GROWTH_UPDATES,
    eval_every: int = C.EVAL_EVERY,
    probe_every: int = C.PROBE_EVERY,
    growth_offset: int = C.GROWTH_STREAM_OFFSET,
    warmup: int = WARMUP,
    max_updates: int = MAX_UPDATES,
) -> dict:
    """Run one arm on a fresh F3-A model; returns metrics plus ``_trainable`` for ``persist_arm``. ``adapt`` / ``replay`` are ``RowStream``-like (``batch(i)``, ``epochs(i)``).
    Global-phase update k (1-based) trains on adaptation batch k-1 and replay batch k-1 (the first ``replay_fraction`` of its rows), identically in every arm; the growth phase
    of arm 3 uses adaptation batches ``growth_offset``.. (disjoint). The arm stops after ``global_updates`` global updates, or (``until_flops`` given) at the first update whose
    cumulative analytic training FLOPs reach ``until_flops`` (never beyond ``max_updates``)."""
    kind, lr, frac = arm["kind"], arm["lr"], arm["replay_fraction"]
    grown = kind == "grow_global"
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    cfg0 = model.cfg
    c = {
        "update": 0, "global_updates": 0, "growth_updates": 0, "train_flops": 0.0, "growth_flops": 0.0, "diagnostic_flops": 0.0, "supervised_tokens": 0,
        "new_first_pass_tokens": 0, "new_repeated_tokens": 0, "replay_first_pass_tokens": 0, "replay_repeated_tokens": 0, "replay_tokens": 0, "train_seconds": 0.0, "growth_seconds": 0.0,
        "probe_seconds": 0.0, "eval_seconds": 0.0,
    }  # fmt: skip
    out: dict = {
        "name": arm["name"], "kind": kind, "lr": lr, "replay_fraction": frac, "explore": False, "eval": {}, "diag": {}, "util": {}, "ledger": {}, "loss": [], "preservation": [],
        "branch_trace": [], "interference": [], "gate_initial": None, "stop": None, "phase_boundaries": {},
    }  # fmt: skip
    started = time.perf_counter()

    def snapshot(u: int) -> None:
        t0 = time.perf_counter()
        _sync()
        out["eval"][u] = evaluate(model)
        out["diag"][u] = routing_diagnostics(model, diag_batches)
        if util_fn is not None:
            out["util"][u] = util_fn(model)
        _sync()
        c["eval_seconds"] += time.perf_counter() - t0
        out["ledger"][u] = {
            **_ledger(c),
            "update": u,
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "active_parameters_per_token": forward_flops_per_token(model.cfg) // 2,
        }

    snapshot(0)
    out["latency_ms_base"] = forward_latency_ms(model, probe_batch)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def count(step, adapt_idx, replay_idx, n_replay_rows, units, flops_tok):
        """Exposure + FLOPs ledger of one update from the real supervised tokens."""
        a_b, a_ep = adapt.batch(adapt_idx), adapt.epochs(adapt_idx)
        a = C.split_exposure(a_ep, row_targets(a_b))
        c["new_first_pass_tokens"] += a["first_pass"]
        c["new_repeated_tokens"] += a["repeated"]
        total = int(step["supervised_tokens"])
        r_total = total - a["total"]
        if replay_idx is not None:
            r = C.split_exposure(
                replay.epochs(replay_idx)[:n_replay_rows],
                row_targets(take_rows(replay.batch(replay_idx), n_replay_rows)),
            )
            if r["total"] != r_total:
                raise AssertionError("replay accounting differs from the step's supervised tokens")
            c["replay_first_pass_tokens"] += r["first_pass"]
            c["replay_repeated_tokens"] += r["repeated"]
        elif r_total:
            raise AssertionError("tokens beyond the adaptation batch without a replay batch")
        c["replay_tokens"] += r_total
        c["supervised_tokens"] += total
        c["train_flops"] += total * flops_tok * units

    def make_phase(params, lr_phase):
        opt = make_opt(params, hp, lr_phase)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
        norms: list = []

        def clip(m):
            norms.append(torch.nn.utils.clip_grad_norm_(params, hp["clip_norm"], error_if_nonfinite=True))

        return opt, sched, norms, clip

    names_final = None
    opt = None
    all_norms: list = []
    # ---------------------------------------------------------------- growth (arm 3): branch, then child-only updates with every original tensor frozen
    if grown:
        pre_eval, pre_logits = out["eval"][0], logits_of(model, calib_batches[0])
        flops_pre = forward_flops_per_token(model.cfg)
        t0 = time.perf_counter()
        pairs = branch_leaves(
            model, None, calib_batches, SHARE, N_ROOTS, seed=0
        )  # same call as F4-01 (same children for the same checkpoint)
        post_eval, post_logits = evaluate(model), logits_of(model, calib_batches[0])
        calib_tokens = sum(int(target_mask(*b).sum()) for b in calib_batches)
        c["growth_flops"] += calib_tokens * flops_pre  # the calibration forwards (router statistics on TRAIN tokens)
        c["train_flops"] += c["growth_flops"]
        c["growth_seconds"] += time.perf_counter() - t0
        out["branch_trace"] = [[p, ch] for p, ch in pairs]
        out["preservation"].append({
            "update": 0, "ce_delta": post_eval["ce"] - pre_eval["ce"], "max_abs_logit_delta": float((post_logits - pre_logits).abs().max()),
            "max_domain_ce_delta": max(abs(post_eval["by_domain"][d]["ce"] - pre_eval["by_domain"][d]["ce"]) for d in pre_eval["by_domain"]),
        })  # fmt: skip
        out["gate_initial"] = {str(p): {"bias": float(model.branch_bias[p])} for p, _ in pairs}
        out["diag_grown_0"] = routing_diagnostics(model, diag_batches)
        out["growth"] = {
            "parameters_before": sum(p.numel() for p in base_state.values()),
            "parameters_after": sum(p.numel() for p in model.parameters()),
            "children": [ch for _, ch in pairs],
        }
        params = set_child_only(model, [ch for _, ch in pairs], False)
        out["growth"]["child_trainable_parameters"] = sum(p.numel() for p in params)
        opt_g, sched_g, norms_g, clip_g = make_phase(params, C.GROWTH_LR)
        flops_tok = forward_flops_per_token(model.cfg)
        model.train()
        for k in range(1, growth_updates + 1):
            _sync()
            t0 = time.perf_counter()
            step = train_step(
                model,
                opt_g,
                [adapt.batch(growth_offset + k - 1)],
                loss_impl=hp["loss_impl"],
                balance_coef=hp["balance_coef"],
                before_optimizer=clip_g,
            )
            sched_g.step()
            _sync()
            dt = time.perf_counter() - t0
            c["train_seconds"] += dt
            c["growth_seconds"] += dt
            count(step, growth_offset + k - 1, None, 0, C.TRAIN_UNITS["child_only"], flops_tok)
            c["update"] += 1
            c["growth_updates"] += 1
            loss = float(step["ce"])
            if not math.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at growth update {k}")
            out["loss"].append(loss)
            if c["update"] % eval_every == 0 or k == growth_updates:
                snapshot(c["update"])
        after = model.state_dict()
        out["growth_phase_originals_unchanged"] = all(
            torch.equal(v, after[key][: v.shape[0]]) if key == "router.weight" else torch.equal(v, after[key])
            for key, v in base_state.items()
        )  # every ORIGINAL tensor (router rows included) is bit-identical after the child-only phase
        out["phase_boundaries"]["growth_end"] = c["update"]
        out["gate_drift"] = {str(p): {"bias": float(model.branch_bias[p])} for p, _ in pairs}
        all_norms.append(torch.stack(norms_g).float().cpu())
    # ---------------------------------------------------------------- global phase: all weights, adaptation batch + replay batch
    params = set_plastic_only(model, False)
    names_final = [n for n, p in model.named_parameters() if p.requires_grad]
    opt, sched, norms, clip = make_phase(params, lr)
    flops_tok = forward_flops_per_token(model.cfg)
    n_replay = max(1, round(frac * replay.bs)) if frac > 0 else 0
    out["phase_boundaries"]["global_start"] = c["update"]
    model.train()
    k = 0
    while True:
        k += 1
        if until_flops is None and k > global_updates:
            out["stop"] = {"reason": "global_updates", "global_updates": global_updates}
            break
        if until_flops is not None and (c["train_flops"] >= until_flops or k > max_updates):
            out["stop"] = {
                "reason": "until_flops" if c["train_flops"] >= until_flops else "max_updates",
                "until_flops": until_flops,
            }
            break
        if domain_probe_at is not None and (k - 1) % probe_every == 0:
            _sync()
            t0 = time.perf_counter()
            rec, n_tok = gradient_interference(
                model, params, adapt.batch(k - 1), domain_probe_at((k - 1) // probe_every), hp
            )
            out["interference"].append({"update": c["update"], "global_update": k - 1, **rec})
            c["diagnostic_flops"] += n_tok * flops_tok * C.TRAIN_UNITS["global"]
            _sync()
            c["probe_seconds"] += time.perf_counter() - t0
        _sync()
        t0 = time.perf_counter()
        micro = [adapt.batch(k - 1)] + ([take_rows(replay.batch(k - 1), n_replay)] if n_replay else [])
        step = train_step(
            model, opt, micro, loss_impl=hp["loss_impl"], balance_coef=hp["balance_coef"], before_optimizer=clip
        )
        sched.step()
        _sync()
        c["train_seconds"] += time.perf_counter() - t0
        count(step, k - 1, (k - 1) if n_replay else None, n_replay, C.TRAIN_UNITS["global"], flops_tok)
        c["update"] += 1
        c["global_updates"] += 1
        loss = float(step["ce"])
        if not math.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at global update {k}")
        out["loss"].append(loss)
        if c["update"] % eval_every == 0:
            snapshot(c["update"])
    if c["update"] not in out["eval"]:
        snapshot(c["update"])
    all_norms.append(torch.stack(norms).float().cpu())
    gn = torch.cat(all_norms)
    out["frozen_unchanged"] = (
        None  # global arms train every original weight by design; arm 3's frozen-phase check is ``growth_phase_originals_unchanged``
    )
    out["updates_total"] = c["update"]
    cfg_end = model.cfg
    out["cost"] = {
        **{k2: c[k2] for k2 in ("supervised_tokens", "new_first_pass_tokens", "new_repeated_tokens", "replay_first_pass_tokens", "replay_repeated_tokens", "replay_tokens", "train_seconds", "growth_seconds", "probe_seconds", "eval_seconds")},
        "arm_wall_seconds": time.perf_counter() - started, "supervised_tokens_per_second_train": c["supervised_tokens"] / c["train_seconds"] if c["train_seconds"] else None,
        "train_flops_analytic": c["train_flops"], "growth_flops_analytic": c["growth_flops"], "diagnostic_flops_analytic": c["diagnostic_flops"], "forward_flops_per_token_start": forward_flops_per_token(cfg0),
        "forward_flops_per_token_end": forward_flops_per_token(cfg_end), "active_parameters_per_token_start": forward_flops_per_token(cfg0) // 2, "active_parameters_per_token_end": forward_flops_per_token(cfg_end) // 2,
        "total_parameters_start": sum(v.numel() for v in base_state.values()), "total_parameters_end": sum(p.numel() for p in model.parameters()),
        "trainable_parameters_global_phase": sum(p.numel() for p in params),
        "optimizer_state_bytes": sum(v.numel() * v.element_size() for s in opt.state.values() for v in s.values() if torch.is_tensor(v)),
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
        "exposure_note": "first_pass = first epoch of THIS run's stream; every token is additionally a repeat of F3-A's training (see f3a_prior_exposure)",
    }  # fmt: skip
    out["gradients"] = {
        "norm_mean": float(gn.mean()), "norm_max": float(gn.max()), "norm_p95": float(gn.quantile(0.95)), "clipped_fraction": float((gn > hp["clip_norm"]).float().mean()), "clip_norm": hp["clip_norm"],
    }  # fmt: skip
    out["latency_ms_final"] = forward_latency_ms(model, probe_batch)
    out["_trainable"] = (names_final, opt)
    return out


# ---------------------------------------------------------------------------------------------------------------- seed driver
def run_seed(
    f3a_cfg: str, snapshot: str, tokenizer_dir: str, checkpoint: str, out: str, f3a_manifest: str | None = None, f4_01_result: str | None = None, f3a_summary: str | None = None, run_kwargs: dict | None = None,
) -> dict:  # fmt: skip
    """One seed: every arm on a fresh copy of the F3-A checkpoint. Reads the F3-A validation split and the TRAIN split (adaptation domain and replay domains)."""
    import hashlib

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
    adapt_docs = [d for d in train if domains[d["source_id"]] == C.ADAPT_DOMAIN]
    replay_docs = [d for d in train if domains[d["source_id"]] != C.ADAPT_DOMAIN]
    replay_domain_names = sorted({domains[d["source_id"]] for d in replay_docs})
    es = EvalSet("validation", list(pack(val, tok, seq)), tok, val, domains, device)
    probe_docs = []  # fixed TRAIN documents per domain (16 each, hash order): memorisation probe, read-only
    for dom in sorted({*domains.values()}):
        mine = sorted(
            (d for d in train if domains[d["source_id"]] == dom),
            key=lambda r: hashlib.sha256(f"{cfg['data_seed']}:probe:{r['document_id']}".encode()).digest(),
        )
        probe_docs.extend(mine[:16])
    probe_es = EvalSet("train_probe", list(pack(probe_docs, tok, seq)), tok, probe_docs, domains, device)

    def evaluate(m):
        r, tp = evaluate_f3(m, es, bs), evaluate_f3(m, probe_es, bs)
        return {
            "ce": r["ce"], "by_domain": {d: {"ce": v["ce"]} for d, v in r["by_domain"].items()}, "router_load": r["router_load"],
            "train_probe": {d: {"ce": v["ce"]} for d, v in tp["by_domain"].items()},
        }  # fmt: skip

    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)  # hash-verified by the caller
    if blob["training"]["architecture"] != model_cfg.architecture_dict():
        raise ValueError("checkpoint architecture differs from the config")

    def fresh():
        m, _ = build(model_cfg, device=device, seed=cfg["init_seed"])
        m.load_state_dict(blob["training"]["model"])
        return m

    def stream_of(docs, seed):
        return RowStream(lambda e: pack(docs, tok, seq, seed, e), bs, lambda rows: tensors(rows, device))

    adapt = stream_of(adapt_docs, cfg["data_seed"])  # identical to F4-01 / H1c
    replay = stream_of(replay_docs, cfg["data_seed"] + 7919)  # identical to F4-01 a4
    domain_streams = {
        d: stream_of([x for x in replay_docs if domains[x["source_id"]] == d], cfg["data_seed"] + PROBE_SEED_OFFSET + i)
        for i, d in enumerate(replay_domain_names)
    }  # gradient-interference probes: separate TRAIN streams per replay domain

    def domain_probe_at(j):
        return {d: s.batch(j) for d, s in domain_streams.items()}

    hp = {k: cfg[k] for k in ("betas", "eps", "weight_decay", "clip_norm", "loss_impl", "balance_coef", "lr")}
    calib = [adapt.batch(i) for i in range(C.CALIBRATION_BATCHES)]
    diag_batches = [
        tensors(es.batches[i : i + bs], device) for i in range(0, min(len(es.batches), DIAG_BATCH_FACTOR * bs), bs)
    ]
    probe_batch = diag_batches[0]
    binding = json.loads(Path(f3a_manifest).read_text())["binding"] if f3a_manifest else None
    identity = verify_identity(binding, snapshot, Path(tokenizer_dir)) if binding else None
    meta = {
        "experiment": "f4-02-elastic-continual-learning", "snapshot": snapshot.name, "tokenizer": Path(tokenizer_dir).name, "f3a_binding": binding, "f3a_checkpoint": str(checkpoint),
        "f3a_config": cfg, "data_seed": cfg["data_seed"], "init_seed": cfg["init_seed"], "thresholds_digest": C.thresholds_digest(),
    }  # fmt: skip
    result: dict = {
        "adapt_domain": C.ADAPT_DOMAIN, "adapt_documents": len(adapt_docs), "replay_documents": len(replay_docs), "probe_documents": len(probe_docs), "baseline": evaluate(fresh()),
        "thresholds_digest": C.thresholds_digest(), "arms": [a["name"] for a in ARMS], "identity": identity,
        "f3a_prior_exposure": C.f3a_prior_exposure(json.loads(Path(f3a_summary).read_text())["exposure"]) if f3a_summary else None,
    }  # fmt: skip
    if f4_01_result:
        ref = json.loads(Path(f4_01_result).read_text())["runs"][C.F4_01_A4]
        result["f4_01_a4"] = {"eval": ref["eval"]}
    out_dir.mkdir(parents=True, exist_ok=False)
    runs: dict = {}
    for arm in ARMS:
        m = fresh()
        until = (
            None if arm["name"] in (C.A1, C.A3) else runs[C.A3]["cost"]["train_flops_analytic"]
        )  # A4 and A2 run to the compute arm 3 actually spent
        r = run_arm(
            m, arm, adapt=adapt, replay=replay, calib_batches=calib, hp=hp, evaluate=evaluate, diag_batches=diag_batches, probe_batch=probe_batch,
            util_fn=lambda mm: utilization_by_domain(mm, es, bs, device, tensors), domain_probe_at=domain_probe_at, until_flops=until, **(run_kwargs or {}),
        )  # fmt: skip
        persist_arm(m, r, model_cfg, fresh, hp, r["updates_total"], out_dir / arm["name"], meta, probe_batch)
        runs[arm["name"]] = r
        del m
        torch.cuda.empty_cache()
    result["runs"] = {n: runs[n] for n in C.ARM_NAMES}
    result["epochs_used"] = {"adapt": adapt.epoch, "replay": replay.epoch}
    write(
        out_dir / "f4-02-result.json", result
    )  # hypotheses are judged across seeds by the analysis script, never inside one job
    return result
