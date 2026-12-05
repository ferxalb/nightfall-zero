"""F2-RS01 runner: router stability experiment and fair controls (bounded, owner-authorized).

Separate from ``rina.training.dynamics`` (which stays byte-identical as the evidence of the preserved ESA-100
failure). ``engine`` / ``step`` / ``generation`` / ``dynamics`` helpers are imported UNCHANGED. Differences from the
dynamics runner, all registered in research/f2/rs01-20261203/protocol.md:

* separate init and data-order seeds (paired across arms); fixed 16-document evaluation subset (seed 20261202);
* AdamW parameter groups: global lr and a router lr (the router is the only parameter with a different peak lr);
* diagnostics live in separate no-grad / autograd.grad passes BEFORE the timed optimizer step and never touch the
  optimizer, the parameters, or the RNG; throughput is the timed step minus the in-step gradient-statistics time;
* gradient statistics are taken BEFORE clipping (the dynamics runner measured per-expert norms after clipping);
* plastic_a / plastic_b are separate groups; absolute and relative gradient / update / displacement are recorded;
* init report + registered initial-scale gate for the controls; explicit statuses, write-once arm directories.

Data enters only through ``rina.data.learning.packing`` (verified frozen snapshot). Test-only tensors in unit tests
never enter a corpus.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import torch

from rina.architecture.config import FoundationConfig
from rina.architecture.foundation import foundation_loss
from rina.data.learning.packing import pack, rows
from rina.data.learning.tokenizer import Tokenizer, digest
from rina.training.dynamics import routing_stats, state_sha256
from rina.training.engine import evaluate, identity, sync, tensors
from rina.training.rs01_controls import FairControl, check_control_gate, init_statistics
from rina.training.step import build, checkpoint_state, train_step

SUBSET_DOCUMENTS = 16
GROUPS = ("shared", "router", "stable", "plastic_a", "plastic_b")
ORIGINAL_EVAL_STEPS = (0, 10, 20, 50, 100)
EXPERTS = 8


class InitGateFailed(RuntimeError):
    pass


def group_of_name(name):
    if name.startswith("router."):
        return "router"
    if re.search(r"experts\.\d+\.(gate|up|down)\.", name):
        return "stable"
    if re.search(r"experts\.\d+\.plastic_a\.", name):
        return "plastic_a"
    if re.search(r"experts\.\d+\.plastic_b\.", name):
        return "plastic_b"
    return "shared"


def expert_index(name):
    match = re.search(r"experts\.(\d+)\.", name)
    return int(match.group(1)) if match else None


def flat_groups(model):
    groups = {}
    for name, p in model.named_parameters():
        groups.setdefault(group_of_name(name), []).append(p.detach().reshape(-1).clone())
    return {k: torch.cat(v) for k, v in groups.items()}


def ratio(num, den):
    """num / den, or None when the denominator is (numerically) zero (plastic_b starts at exactly zero)."""
    return None if den < 1e-12 else num / den


# ----------------------------------------------------------------------------------------------------------------
# Router diagnostics (separate passes; never part of the optimizer step)
# ----------------------------------------------------------------------------------------------------------------
class RouterTap:
    """Records (input, output) of every call of ``model.router`` (once per loop) in forward order."""

    def __init__(self, router):
        self.calls = []
        self.handle = router.register_forward_hook(
            lambda module, inputs, output: self.calls.append((inputs[0], output))
        )

    def close(self):
        self.handle.remove()


def loop_router_stats(logits, flat_valid):
    """Router statistics of one loop over VALID tokens. logits [N,E] (FP32), flat_valid [N] bool."""
    lg = logits.detach().float()[flat_valid]
    experts = lg.shape[-1]
    p = lg.softmax(-1)
    top_p, top_i = p.topk(2, -1)
    top_l = lg.topk(2, -1).values
    margin_p = top_p[:, 0] - top_p[:, 1]
    entropy = -(p * p.clamp_min(1e-30).log()).sum(-1)
    hard = (top_i[:, :1] == torch.arange(experts, device=top_i.device)).float().mean(0)  # comparison one-hot
    hard_entropy = -(hard * hard.clamp_min(1e-30).log()).sum()
    mean_p = p.mean(0)
    scalars = {
        "logit_rms": lg.square().mean().sqrt(),
        "logit_max_abs": lg.abs().max(),
        "logit_expert_std_mean": lg.std(-1).mean(),
        "top1_prob_mean": top_p[:, 0].mean(),
        "prob_margin_mean": margin_p.mean(),
        "prob_margin_below_0.05": (margin_p < 0.05).float().mean(),
        "prob_margin_below_0.01": (margin_p < 0.01).float().mean(),
        "logit_margin_mean": (top_l[:, 0] - top_l[:, 1]).mean(),
        "softmax_entropy_nats": entropy.mean(),
        "softmax_entropy_normalized": entropy.mean() / math.log(experts),
        "hard_entropy_nats": hard_entropy,
        "hard_entropy_normalized": hard_entropy / math.log(experts),
        "hard_max_load": hard.max(),
        "hard_min_load": hard.min(),
        "balance_statistic": experts * (hard * mean_p).sum(),
    }
    names = list(scalars)
    values = torch.stack([scalars[k] for k in names]).tolist()
    out = dict(zip(names, values, strict=True))
    out["hard_load"] = hard.tolist()
    out["mean_prob"] = mean_p.tolist()
    return out


@torch.no_grad()
def router_forward_diagnostics(model, mb):
    """Per-loop router statistics of the CURRENT parameters on this batch (a separate no-grad forward)."""
    ids, valid, reset = mb
    tap = RouterTap(model.router)
    try:
        model(ids, reset=reset, valid=valid)
    finally:
        tap.close()
    flat_valid = valid.reshape(-1)
    return [loop_router_stats(out, flat_valid) for _, out in tap.calls]


def _cos(a, b):
    den = a.norm() * b.norm()
    return float((a * b).sum() / den) if float(den) > 0 else None


def router_gradient_decomposition(model, mb, balance_coef, loss_impl):
    """Per-loop contributions of the language-model CE and of balance_coef * balance to the router-weight gradient.

    dL/dW_router = sum_loops (dL/dlogits_loop)^T z_loop, with logits_loop the router output of each loop (the router
    is shared by both loops). Computed with autograd.grad on the router outputs; ``.grad`` of every parameter is
    untouched. The LM and auxiliary parts add up exactly to the router gradient of the training loss.
    """
    ids, valid, reset = mb
    tap = RouterTap(model.router)
    try:
        logits, _, balance, _ = model(ids, reset=reset, valid=valid)
    finally:
        tap.close()
    _, ce = foundation_loss(logits, balance, ids, valid, reset, balance_coef=0.0, impl=loss_impl)
    outs = [o for _, o in tap.calls]
    zs = [z.detach().float() for z, _ in tap.calls]
    g_ce = torch.autograd.grad(ce, outs, retain_graph=True)
    g_bal = torch.autograd.grad(balance_coef * balance, outs)
    per_loop, total_ce, total_bal = [], None, None
    for r, (z, gc, gb) in enumerate(zip(zs, g_ce, g_bal, strict=True)):
        w_ce, w_bal = gc.float().t() @ z, gb.float().t() @ z  # [E, d]
        total_ce = w_ce if total_ce is None else total_ce + w_ce
        total_bal = w_bal if total_bal is None else total_bal + w_bal
        per_loop.append(
            {
                "loop": r,
                "lm_grad_norm": float(w_ce.norm()),
                "aux_grad_norm": float(w_bal.norm()),
                "aux_over_lm": ratio(float(w_bal.norm()), float(w_ce.norm())),
                "cosine_lm_aux": _cos(w_ce, w_bal),
                "lm_grad_row_norms": w_ce.norm(dim=1).tolist(),
                "aux_grad_row_norms": w_bal.norm(dim=1).tolist(),
            }
        )
    total = total_ce + total_bal
    return {
        "per_loop": per_loop,
        "total": {
            "lm_grad_norm": float(total_ce.norm()),
            "aux_grad_norm": float(total_bal.norm()),
            "combined_grad_norm": float(total.norm()),
            "aux_over_lm": ratio(float(total_bal.norm()), float(total_ce.norm())),
            "cosine_lm_aux": _cos(total_ce, total_bal),
        },
        "ce": float(ce),
        "balance": float(balance),
    }


# ----------------------------------------------------------------------------------------------------------------
# One instrumented optimizer step
# ----------------------------------------------------------------------------------------------------------------
class StepRunner:
    """Runs one optimizer update with the same numerics as ``train_step`` + gradient clipping, recording diagnostics."""

    def __init__(self, model, optimizer, cfg, device, decomposition_steps=(), is_f1=True):
        self.model, self.optimizer, self.cfg, self.device = model, optimizer, cfg, device
        self.decomposition_steps, self.is_f1 = frozenset(decomposition_steps), is_f1
        self.named = [(n, p, group_of_name(n), expert_index(n)) for n, p in model.named_parameters()]
        self.init_groups = flat_groups(model)
        self.router_load = None
        self.guard_seconds = 0.0
        self.pre_clip = {}
        self.hook = model.register_forward_hook(self._observe)

    def close(self):
        self.hook.remove()

    def _observe(self, module, inputs, result):
        if module.training:
            if not torch.isfinite(result[0]).all() or not torch.isfinite(result[2]):
                raise FloatingPointError("nonfinite logits/balance before optimizer")
            self.router_load = result[3].detach().tolist()

    def _guard(self, model):
        sync(self.device)
        t0 = time.monotonic()
        zero = torch.zeros((), device=self.device)
        norms = torch.stack([p.grad.float().norm() if p.grad is not None else zero for _, p, _, _ in self.named])
        values = norms.tolist()
        by_group = dict.fromkeys(GROUPS, 0.0)
        by_expert = [0.0] * EXPERTS
        none_flags = [True] * EXPERTS
        for (_, p, group, expert), value in zip(self.named, values, strict=True):
            by_group[group] += value * value
            if expert is not None:
                by_expert[expert] += value * value
                none_flags[expert] &= p.grad is None
        total = torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg["clip_norm"], error_if_nonfinite=True)
        router = getattr(model, "router", None)
        self.pre_clip = {
            "gradient_norm": float(total),
            "group_grad_norm": {g: math.sqrt(v) for g, v in by_group.items()},
            "expert_grad_norm": [math.sqrt(v) for v in by_expert] if self.is_f1 else [],
            "expert_grad_none": none_flags if self.is_f1 else [],
            "router_row_grad_norm": router.weight.grad.float().norm(dim=1).tolist() if router is not None else [],
        }
        sync(self.device)
        self.guard_seconds = time.monotonic() - t0

    def run_step(self, step_number, mb):
        cfg, model = self.cfg, self.model
        before = flat_groups(model)
        diag_seconds, router_diag, decomposition = 0.0, None, None
        if self.is_f1:
            sync(self.device)
            t0 = time.monotonic()
            router_diag = router_forward_diagnostics(model, mb)
            if step_number in self.decomposition_steps:
                decomposition = router_gradient_decomposition(model, mb, cfg["balance_coef"], cfg["loss_impl"])
            sync(self.device)
            diag_seconds = time.monotonic() - t0
        lrs = [g["lr"] for g in self.optimizer.param_groups]
        sync(self.device)
        tick = time.monotonic()
        result = train_step(
            model,
            self.optimizer,
            [mb],
            loss_impl=cfg["loss_impl"],
            balance_coef=cfg["balance_coef"],
            before_optimizer=self._guard,
        )
        sync(self.device)
        duration = time.monotonic() - tick
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("nonfinite parameters after optimizer")
        after = flat_groups(model)
        plasticity = {}
        for g in after:
            update = float((after[g] - before[g]).norm())
            base = float(before[g].norm())
            disp = float((after[g] - self.init_groups[g]).norm())
            init_norm = float(self.init_groups[g].norm())
            grad = self.pre_clip["group_grad_norm"][g]
            plasticity[g] = {
                "param_norm": float(after[g].norm()),
                "grad_norm": grad,
                "grad_norm_relative": ratio(grad, base),
                "update_l2": update,
                "update_relative": ratio(update, base),
                "displacement_l2": disp,
                "displacement_relative": ratio(disp, init_norm),
            }
        clip_scale = min(1.0, cfg["clip_norm"] / (self.pre_clip["gradient_norm"] + 1e-6))
        core = duration - self.guard_seconds
        tokens = int(result["supervised_tokens"])
        record = {
            "train_ce": float(result["ce"]),
            "balance_loss": float(result["balance"]),
            "combined_loss": float(result["loss"]),
            "learning_rate_global": lrs[0],
            "learning_rate_router": lrs[-1] if len(lrs) > 1 else None,
            "gradient_norm_before_clip": self.pre_clip["gradient_norm"],
            "clip_scale": clip_scale,
            "clipped": clip_scale < 1.0,
            "expert_grad_norm_pre_clip": self.pre_clip["expert_grad_norm"],
            "expert_grad_none": self.pre_clip["expert_grad_none"],
            "router_row_grad_norm_pre_clip": self.pre_clip["router_row_grad_norm"],
            "plasticity": plasticity,
            "supervised_tokens_step": tokens,
            "step_seconds_total": duration,
            "step_seconds_gradient_stats": self.guard_seconds,
            "step_seconds_core": core,
            "core_tokens_per_second": tokens / core if core > 0 else None,
            "diagnostic_seconds_outside_step": diag_seconds,
        }
        if self.is_f1:
            record["router_load_train_by_loop"] = self.router_load
            record["routing_train"] = routing_stats(self.router_load)
            record["router_by_loop"] = router_diag
            if decomposition is not None:
                record["router_gradient_decomposition"] = decomposition
        return record


# ----------------------------------------------------------------------------------------------------------------
# ESA-100 (registered thresholds, unchanged) on the ORIGINAL evaluation schedule only
# ----------------------------------------------------------------------------------------------------------------
def esa100(curve, routing, finite_all, expert_grad_none_by_step, steps=ORIGINAL_EVAL_STEPS):
    """curve: {step: {set: ce}} on the original schedule; routing: {step: {set: [per-loop stats]}}. ``steps``: the
    registered original schedule (0 then the evaluation updates; production: 0, 10, 20, 50, 100)."""
    flags = [
        {
            "step": s,
            "set": name,
            "loop": i,
            "normalized_entropy": st["normalized_entropy"],
            "min_load": st["min_load"],
            "max_load": st["max_load"],
        }
        for s, sets in sorted(routing.items())
        for name, loops in sets.items()
        for i, st in enumerate(loops)
        if st["collapse_flag"]
    ]
    all_experts_got_gradient = not any(any(flag) for flag in expert_grad_none_by_step)
    val = {s: curve[s]["validation"] for s in steps}
    first, last = steps[0], steps[-1]
    sub0, sub100 = curve[first]["train_subset16"], curve[last]["train_subset16"]
    a = bool(finite_all and all_experts_got_gradient)
    b = not flags
    c = (1 - sub100 / sub0) >= 0.20
    later = [val[x] for x in steps[1:]]
    d = (1 - val[last] / val[first]) >= 0.10 and all(x >= y for x, y in zip(later, later[1:], strict=False))
    return {
        "a_finite_and_every_expert_received_gradient_every_update": a,
        "b_no_collapse_indicator_at_any_original_evaluation_point": b,
        "c_fixed_subset_ce_reduction_at_least_20pct": c,
        "d_validation_reduction_at_least_10pct_and_nonincreasing": d,
        "fixed_subset_ce_reduction": 1 - sub100 / sub0,
        "validation_ce_reduction": 1 - val[last] / val[first],
        "collapse_indicators": flags,
        "ESA100_PASS": bool(a and b and c and d),
    }


# ----------------------------------------------------------------------------------------------------------------
# Arm runner
# ----------------------------------------------------------------------------------------------------------------
def make_optimizer(model, cfg):
    """AdamW with a global lr group and (Foundation only) a router group with its own peak lr. With equal lrs the
    update of every parameter is identical to a single-group AdamW (per-parameter, foreach=False by default)."""
    router = [p for n, p in model.named_parameters() if n.startswith("router.")]
    other = [p for n, p in model.named_parameters() if not n.startswith("router.")]
    groups = [{"params": other, "lr": cfg["lr"], "name": "global"}]
    if router:
        groups.append({"params": router, "lr": cfg["router_lr"], "name": "router"})
    kwargs = {
        "lr": cfg["lr"],
        "betas": tuple(cfg["betas"]),
        "eps": cfg["eps"],
        "weight_decay": cfg["weight_decay"],
    }
    if cfg.get("optimizer_fused"):
        kwargs["fused"] = True
        if cfg.get("optimizer_capturable"):
            kwargs["capturable"] = True
    else:
        kwargs["foreach"] = False
    return torch.optim.AdamW(groups, **kwargs)


def make_schedule(cfg):
    """Linear warmup to the peak, cosine to min_lr_ratio * peak at max_steps; the SAME multiplier for every group."""

    def schedule(step):
        if step < cfg["warmup_steps"]:
            return (step + 1) / max(1, cfg["warmup_steps"])
        progress = min(1, (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"]))
        return cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * (1 + math.cos(math.pi * progress)) / 2

    return schedule


_CACHE = {}


def _cached(key, make):
    if key not in _CACHE:
        _CACHE[key] = make()
    return _CACHE[key]


def run_arm(config_path, snapshot, tokenizer_dir, output, authorization, comparator=None, init_only=False):
    cfg = json.loads(Path(config_path).read_text())
    auth = json.loads(Path(authorization).read_text())
    snapshot, tokenizer_dir, output = Path(snapshot), Path(tokenizer_dir), Path(output)
    binding = {
        "config_sha256": digest(config_path),
        "snapshot": snapshot.name,
        "snapshot_manifest_sha256": digest(snapshot / "manifest.json"),
        "tokenizer_manifest_sha256": digest(tokenizer_dir / "manifest.json"),
    }
    if not auth.get("owner") or not auth.get("signed_on") or auth.get("action") != "f2-rs01":
        raise PermissionError("owner-signed f2-rs01 authorization required")
    if auth["configs"].get(cfg["name"]) != binding["config_sha256"]:
        raise PermissionError("authorization does not bind this config")
    for key in ("snapshot", "snapshot_manifest_sha256", "tokenizer_manifest_sha256"):
        if auth.get(key) != binding[key]:
            raise PermissionError(f"authorization does not bind {key}")
    # "cpu" exists only for the CPU end-to-end unit test with a fake tokenizer; every bound production config is cuda
    if cfg["accumulation"] != 1 or cfg["precision"] != "fp32" or cfg["tf32"] or cfg["device"] not in ("cuda", "cpu"):
        raise ValueError("RS01 protocol is accumulation=1, FP32, TF32 disabled, cuda")
    if cfg["warmup_steps"] >= cfg["max_steps"] or cfg["max_steps"] != max(cfg["eval_steps"]):
        raise ValueError("inconsistent schedule/eval steps")
    is_control = cfg["kind"] == "control"
    is_f1 = not is_control

    train_all = _cached(("rows", str(snapshot), "train"), lambda: rows(snapshot, "train"))
    validation_docs = _cached(("rows", str(snapshot), "validation"), lambda: rows(snapshot, "validation"))
    if {r["document_id"] for r in train_all} & {r["document_id"] for r in validation_docs} or not train_all:
        raise ValueError("train/validation isolation violated or empty split")
    subset = sorted(train_all, key=lambda r: identity([cfg["subset_seed"], r["document_id"]]))[:SUBSET_DOCUMENTS]
    train_docs = train_all
    tok = _cached(("tok", str(tokenizer_dir)), lambda: Tokenizer(tokenizer_dir, snapshot))
    if tok.manifest["snapshot_manifest_sha256"] != binding["snapshot_manifest_sha256"]:
        raise ValueError("snapshot manifest changed after tokenizer fit")
    token_counts, target_counts, unique_per_epoch = Counter(), Counter(), 0
    for document in train_docs:
        ids = tok.encode(document["text"])
        token_counts.update(ids)
        target_counts.update(ids[1:])
        unique_per_epoch += max(0, len(ids) - 1)

    model_cfg = FoundationConfig(**cfg["model"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8 for deterministic CUDA matmul")
    torch.use_deterministic_algorithms(True)
    determinism = {
        "use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
    }
    if not determinism["use_deterministic_algorithms"] or determinism["cuda_matmul_tf32"] or determinism["cudnn_tf32"]:
        raise RuntimeError(f"deterministic FP32 requirements not met: {determinism}")
    random.seed(cfg["init_seed"])
    model, _ = build(model_cfg, device=cfg["device"], seed=cfg["init_seed"])
    if is_control:
        torch.manual_seed(cfg["init_seed"])
        model = FairControl(model_cfg, **cfg["control"]).to(cfg["device"])
    n_params = sum(p.numel() for p in model.parameters())
    if abs(n_params - cfg["target_parameters"]) / cfg["target_parameters"] > cfg["parameter_tolerance"]:
        raise ValueError(f"parameter count {n_params} outside tolerance of {cfg['target_parameters']}")
    if is_f1 and n_params != cfg["target_parameters"]:
        raise ValueError(f"F1 parameter count must be exactly {cfg['target_parameters']}, got {n_params}")

    optimizer = make_optimizer(model, cfg)
    schedule = make_schedule(cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    here = Path(__file__).parent
    run_id = identity(
        {
            "binding": binding,
            "config": cfg,
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "source": {
                n: digest(here / n)
                for n in ("engine.py", "step.py", "controls.py", "dynamics.py", "rs01.py", "rs01_controls.py")
            },
            "data_source": {n: digest(here.parent / "data/learning" / n) for n in ("packing.py", "tokenizer.py")},
        }
    )
    output.mkdir(parents=True, exist_ok=False)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_sha = state_sha256(init_state)

    seq = model_cfg.train_seq_len
    first_epoch = list(pack(train_docs, tok, seq, cfg["data_seed"], 0))
    data_order_sha = identity(
        [[(x["document_id"], x["start"], x["token_offset"]) for x in p.provenance] for p in first_epoch]
    )
    validation = _cached(("val", str(snapshot), seq), lambda: list(pack(validation_docs, tok, seq)))
    eval_sets = {"validation": validation, "train_subset16": list(pack(subset, tok, seq, cfg["subset_seed"], 0))}
    train_full = first_epoch  # the full-train evaluation set is the epoch-0 packing (same as the dynamics runner)
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "binding": binding,
                "config": cfg,
                "authorization_plans": auth.get("plans"),
                "torch": str(torch.__version__),
                "cuda": str(torch.version.cuda),
                "parameters": n_params,
                "determinism": determinism,
                "init_state_sha256": init_sha,
                "data_order_sha256": data_order_sha,
                "isolation": {
                    "train_documents": len(train_all),
                    "validation_documents": len(validation_docs),
                    "id_overlap": 0,
                    "test_split_read": False,
                },
                "exposure_basis": {
                    "unique_supervised_target_positions_per_epoch": unique_per_epoch,
                    "distinct_supervised_token_ids": len(target_counts),
                    "distinct_token_ids": len(token_counts),
                },
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )

    def log(name, data):
        with (output / name).open("a") as stream:
            stream.write(json.dumps(data, allow_nan=False) + "\n")

    # ---- initial-scale report (and registered gate for controls) on the first training batch ---------------------
    first_mb = tensors(first_epoch[: cfg["batch_size"]], cfg["device"])
    stats = init_statistics(model, first_mb, cfg["balance_coef"], cfg["loss_impl"])
    validation_ce0 = evaluate(model, validation, cfg["device"], cfg["batch_size"])["ce"]
    init_report = {"name": cfg["name"], "init_state_sha256": init_sha, "validation_ce": validation_ce0, **stats}
    if is_control:
        init_report["embed_std"] = float(model.embed_std)
    (output / "init_report.json").write_text(json.dumps(init_report, indent=2, allow_nan=False) + "\n")
    if is_control:
        if comparator is None:
            raise InitGateFailed("control arm requires the same-seed Foundation comparator (fail closed)")
        passed, checks = check_control_gate(init_report, comparator)
        (output / "init_gate.json").write_text(
            json.dumps({"passed": passed, "checks": checks, "comparator": comparator}, indent=2, allow_nan=False) + "\n"
        )
        if not passed:
            raise InitGateFailed(
                "registered initial-scale bounds violated: " + json.dumps([c for c in checks if not c["pass"]])
            )
    if init_only:
        return {"name": cfg["name"], "init_report": init_report}

    # ---- evaluation helpers -----------------------------------------------------------------------------------
    eval_orig = {}
    eval_diag = {}

    def displacement():
        runner_now = flat_groups(model)
        return {
            g: {
                "l2_from_init": float((runner_now[g] - runner.init_groups[g]).norm()),
                "relative_to_init_norm": ratio(
                    float((runner_now[g] - runner.init_groups[g]).norm()), float(runner.init_groups[g].norm())
                ),
            }
            for g in runner_now
        }

    def evaluate_step(step, schedule_name):
        if schedule_name == "original":
            names = ["validation", "train_subset16"]
            if is_f1 or step in (0, cfg["max_steps"]):
                names.append("train_full")
        else:
            names = ["validation"]
        record = {}
        for name in names:
            batches = train_full if name == "train_full" else eval_sets[name]
            m = evaluate(model, batches, cfg["device"], cfg["batch_size"])
            if is_f1:
                m["routing"] = routing_stats(m["router_load"])
            record[name] = m
        record["displacement_from_init"] = displacement()
        (eval_orig if schedule_name == "original" else eval_diag)[step] = record
        log("metrics.jsonl", {"step": step, "schedule": schedule_name, "evaluation": record})

    runner = StepRunner(
        model, optimizer, cfg, cfg["device"], decomposition_steps=cfg.get("decomposition_steps", ()), is_f1=is_f1
    )
    evaluate_step(0, "original")
    epoch = cursor = step = supervised = 0
    started = time.monotonic()
    stop, core_speeds, records = "step_limit", [], []
    eval_seconds = diag_seconds_total = 0.0
    try:
        while step < cfg["max_steps"]:
            if epoch >= cfg["max_epochs"]:
                stop = "epoch_limit"
                break
            packed = first_epoch if epoch == 0 else list(pack(train_docs, tok, seq, cfg["data_seed"], epoch))
            cursor = 0
            while cursor < len(packed) and step < cfg["max_steps"]:
                batch = packed[cursor : cursor + cfg["batch_size"]]
                n = sum(p.supervised_tokens for p in batch)
                wall = time.monotonic() - started
                if supervised + n > cfg["max_supervised_tokens"]:
                    stop = "token_limit"
                    raise StopIteration
                if wall >= cfg["max_seconds"] or wall * cfg["hourly_rate_usd"] / 3600 >= cfg["max_cost_usd"]:
                    stop = "time_or_estimated_cost_limit"
                    raise StopIteration
                if n == 0:
                    cursor += len(batch)
                    continue
                rec = runner.run_step(step + 1, tensors(batch, cfg["device"]))
                step += 1
                cursor += len(batch)
                supervised += n
                scheduler.step()
                unique_seen = supervised if epoch == 0 else unique_per_epoch
                if rec["core_tokens_per_second"]:
                    core_speeds.append(rec["core_tokens_per_second"])
                diag_seconds_total += rec["diagnostic_seconds_outside_step"]
                rec.update(
                    {
                        "step": step,
                        "supervised_tokens_cumulative": supervised,
                        "unique_target_positions_seen": unique_seen,
                        "repeated_target_exposures": supervised - unique_seen,
                        "epoch": epoch,
                        "cursor": cursor,
                        "wall_seconds": time.monotonic() - started,
                    }
                )
                records.append(rec)
                log("metrics.jsonl", rec)
                if step in cfg["eval_steps"]:
                    t0 = time.monotonic()
                    evaluate_step(step, "original")
                    eval_seconds += time.monotonic() - t0
                elif is_f1 and step in cfg.get("diagnostic_eval_steps", ()):
                    t0 = time.monotonic()
                    evaluate_step(step, "diagnostic")
                    eval_seconds += time.monotonic() - t0
            if cursor >= len(packed):
                epoch += 1
    except StopIteration:
        pass
    finally:
        runner.close()
    if step != cfg["max_steps"]:
        raise RuntimeError(f"stopped early: {stop} at step {step}")
    wall_total = time.monotonic() - started

    torch.save(
        {
            "run_id": run_id,
            "training": checkpoint_state(model, optimizer, step),
            "scheduler": scheduler.state_dict(),
            "python_rng": random.getstate(),
            "epoch": epoch,
            "cursor": cursor,
            "supervised": supervised,
        },
        output / "checkpoint.pt",
    )
    live = state_sha256({k: v.detach().cpu() for k, v in model.state_dict().items()})
    integrity = {"run_id": run_id, "files": {}, "all_loadable_finite": True}
    for path in sorted(output.glob("*.pt")):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        weights = blob["training"]["model"]
        finite = all(bool(torch.isfinite(t).all()) for t in weights.values())
        integrity["all_loadable_finite"] &= finite
        integrity["files"][path.name] = {
            "sha256": digest(path),
            "bytes": path.stat().st_size,
            "finite": finite,
            "step": blob["training"]["step"],
        }
        integrity["final_model_matches_live_state"] = state_sha256(weights) == live
    integrity["parameters"] = n_params
    (output / "integrity.json").write_text(json.dumps(integrity, indent=2, sort_keys=True, allow_nan=False) + "\n")

    curve = {s: {k: r[k]["ce"] for k in r if k != "displacement_from_init"} for s, r in sorted(eval_orig.items())}
    summary = {
        "name": cfg["name"],
        "kind": cfg["kind"],
        "run_id": run_id,
        "parameters": n_params,
        "init_seeds": {"init": cfg["init_seed"], "data": cfg["data_seed"]},
        "init_state_sha256": init_sha,
        "data_order_sha256": data_order_sha,
        "init_report": init_report,
        "steps": step,
        "stop": stop,
        "original_schedule": {
            str(s): {
                k: {m: r[k][m] for m in ("ce", "perplexity", "bits_per_byte")}
                for k in r
                if k != "displacement_from_init"
            }
            for s, r in sorted(eval_orig.items())
        },
        "diagnostic_points": {
            str(s): {k: {m: r[k][m] for m in ("ce", "bits_per_byte")} for k in r if k != "displacement_from_init"}
            for s, r in sorted(eval_diag.items())
        },
        "exposure": {
            "supervised_target_exposures": supervised,
            "unique_supervised_target_positions_per_epoch": unique_per_epoch,
            "passes_over_training_data": supervised / unique_per_epoch,
            "repeated_exposures": supervised - (supervised if epoch == 0 else unique_per_epoch),
        },
        "throughput": {
            "core_train_step_tokens_per_s_mean": statistics.fmean(core_speeds),
            "core_train_step_tokens_per_s_median": statistics.median(core_speeds),
            "loop_wall_seconds": wall_total,
            "evaluation_seconds": eval_seconds,
            "diagnostic_seconds_outside_step": diag_seconds_total,
            "estimated_compute_usd_at_config_rate": wall_total * cfg["hourly_rate_usd"] / 3600,
            "note": "core = timed step minus in-step gradient statistics; diagnostics run outside the timed step",
        },
        "integrity": integrity,
    }
    if is_f1:
        flags = [(r["step"], i) for r in records for i, st in enumerate(r["routing_train"]) if st["collapse_flag"]]
        summary["routing_train_collapse_loop_steps"] = len(flags)
        summary["routing_train_collapse_loop_steps_10_35"] = sum(1 for s, _ in flags if 10 <= s <= 35)
        summary["esa100"] = esa100(
            curve,
            {s: {k: v["routing"] for k, v in r.items() if k != "displacement_from_init"} for s, r in eval_orig.items()},
            integrity["all_loadable_finite"],
            [r["expert_grad_none"] for r in records],
            steps=(0, *cfg["eval_steps"]),
        )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return summary
