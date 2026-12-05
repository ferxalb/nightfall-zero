# ruff: noqa: E501
"""First Intelligence (FI) campaign trainer: the validated Foundation architecture at any size, trained on a frozen snapshot
with validation-based stopping and an append-only checkpoint history. Design: research/first-intelligence/CAMPAIGN.md.

Data: ONLY ``fast.verified_rows`` (``load_snapshot`` + content-address + provenance checks) of the bound snapshot's TRAIN
split; VALIDATION for evaluation and stopping; the TEST split is never read. Packing is the F3-A packing (``pack``).
Optimizer/schedule: the F3-A ones (AdamW, warmup + cosine, router group at the global lr). Loss: ``foundation_loss``
(``ignore_index`` implementation). Grouped expert backend releases unrouted expert gradients every step (oracle parity).

Stopping (first reached wins, all recorded): step / token / epoch limit; wall-clock or estimated-cost limit; non-finite
loss; divergence (validation bits/byte above the best by ``diverge_margin_bpb``); early stop (no validation improvement
larger than ``min_delta_bpb`` for ``patience`` consecutive evaluations).

Outputs (a NEW directory; it must not exist): ``step-NNNNNN.pt`` (weights at every evaluation, append-only),
``checkpoint.pt`` (full resumable state at the stop), ``manifest.json`` (snapshot / tokenizer / config / seed binding),
``metrics.jsonl``, ``summary.json``, ``integrity.json`` (sha256 of every .pt), ``status.json``.

Authorization: a GPU run needs an owner-signed authorization binding this config's sha256 and the snapshot / tokenizer
manifests (checked here and, for the paid job, again by ``infra/modal/fi_plan.require_approval``). A CPU smoke run
(``smoke=True``) needs none, is refused on CUDA and is capped at ``SMOKE_MAX_STEPS`` updates.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch

from rina.architecture.config import FoundationConfig
from rina.architecture.foundation import Foundation, foundation_loss
from rina.data.learning import fast
from rina.data.learning.packing import pack
from rina.data.learning.tokenizer import Tokenizer, digest
from rina.training.f3a import EvalSet, evaluate_f3
from rina.training.fused_ce import DEFAULT_CHUNK_ROWS, LOSS_BACKENDS, foundation_loss_fused
from rina.training.rs01 import make_optimizer, make_schedule
from rina.training.step import checkpoint_state

ACTION = "first-intelligence-campaign"
SMOKE_MAX_STEPS = 50
REQUIRED = (
    "name", "model", "seed", "data_seed", "batch_size", "seq_len", "lr", "router_lr", "min_lr_ratio", "warmup_steps",
    "weight_decay", "betas", "eps", "clip_norm", "balance_coef", "precision", "max_steps", "max_epochs",
    "max_supervised_tokens", "max_seconds", "max_cost_usd", "hourly_rate_usd", "eval_every", "patience",
    "min_delta_bpb", "diverge_margin_bpb", "device",
)  # fmt: skip
PRECISIONS = ("fp32", "tf32", "bf16_sel", "bf16_sel_fp32head")


def config_sha256(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_config(cfg: dict) -> FoundationConfig:
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"missing config keys: {missing}")
    if cfg["precision"] not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    loss_backend = cfg.get("loss_backend", "ignore_index")
    if loss_backend not in LOSS_BACKENDS:
        raise ValueError(f"loss_backend must be one of {LOSS_BACKENDS}")
    if int(cfg.get("log_every", 1)) < 1 or int(cfg.get("chunk_rows", DEFAULT_CHUNK_ROWS)) < 1:
        raise ValueError("log_every and chunk_rows must be >= 1")
    if not 0 <= cfg["warmup_steps"] < cfg["max_steps"] or cfg["eval_every"] < 1 or cfg["patience"] < 1:
        raise ValueError("inconsistent schedule / evaluation settings")
    if cfg["seq_len"] != cfg["model"].get("train_seq_len", 512):
        raise ValueError("seq_len must equal model.train_seq_len")
    model_cfg = FoundationConfig(**cfg["model"])
    if model_cfg.vocab != 8192:
        raise ValueError("the frozen tokenizer lineage has 8192 pieces")
    return model_cfg


def _pack_epoch_tensors(packed, device: str):
    """Convert packed rows into contiguous (pinned on CUDA) CPU tensors once per epoch."""
    ids = torch.tensor([p.ids for p in packed], dtype=torch.long)
    valid = torch.tensor([p.valid for p in packed], dtype=torch.bool)
    reset = torch.tensor([p.reset for p in packed], dtype=torch.bool)
    if torch.device(device).type == "cuda":
        ids = ids.pin_memory()
        valid = valid.pin_memory()
        reset = reset.pin_memory()
    return ids, valid, reset, [int(p.supervised_tokens) for p in packed]


def check_authorization(auth: dict | None, cfg: dict, binding: dict, smoke: bool, action: str = ACTION) -> None:
    if smoke:
        if torch.device(cfg["device"]).type != "cpu" or cfg["max_steps"] > SMOKE_MAX_STEPS:
            raise PermissionError(f"a smoke run is CPU-only and at most {SMOKE_MAX_STEPS} updates")
        return
    if not auth or not auth.get("owner") or not str(auth.get("approver", "")).strip() or not auth.get("signed_on"):
        raise PermissionError("owner-signed first-intelligence authorization required")
    if auth.get("action") != action:
        raise PermissionError("authorization is for another action")
    if binding["config_sha256"] not in (auth.get("configs") or {}).values():
        raise PermissionError("authorization does not bind this config")
    for key in ("snapshot", "snapshot_manifest_sha256", "tokenizer_manifest_sha256"):
        if auth.get(key) != binding[key]:
            raise PermissionError(f"authorization does not bind {key}")


class Stopper:
    """Validation-based stopping. ``update`` returns a stop reason or None."""

    def __init__(self, patience: int, min_delta: float, diverge_margin: float):
        self.patience, self.min_delta, self.diverge_margin = patience, min_delta, diverge_margin
        self.best, self.best_step, self.stale = math.inf, None, 0

    def update(self, step: int, bpb: float) -> str | None:
        if not math.isfinite(bpb):
            return "nonfinite_validation"
        if bpb < self.best - self.min_delta:
            self.best, self.best_step, self.stale = bpb, step, 0
            return None
        if bpb < self.best:  # improvement below the threshold still moves the best, but counts as stale
            self.best, self.best_step = bpb, step
        self.stale += 1
        if bpb > self.best + self.diverge_margin:
            return "divergence"
        if self.stale >= self.patience:
            return "early_stop"
        return None


def run(
    config: dict,
    snapshot,
    tokenizer_dir,
    output,
    authorization: dict | None = None,
    smoke: bool = False,
    *,
    continuation=None,
    fixed_stream=None,
    stream_binding=None,
    persist=None,
    action=ACTION,
) -> dict:
    cfg = dict(config)
    model_cfg = validate_config(cfg)
    snapshot, tokenizer_dir, output = Path(snapshot), Path(tokenizer_dir), Path(output)
    binding = {
        "config_sha256": config_sha256(cfg),
        "snapshot": snapshot.name,
        "snapshot_manifest_sha256": digest(snapshot / "manifest.json"),
        "tokenizer_manifest_sha256": digest(tokenizer_dir / "manifest.json"),
    }
    check_authorization(authorization, cfg, binding, smoke, action)
    if stream_binding is not None:
        binding["training_stream"] = stream_binding
    device = cfg["device"]
    if fixed_stream is not None and (
        cfg["max_epochs"] != 1 or len(fixed_stream) != cfg["max_steps"] * cfg["batch_size"]
    ):
        raise ValueError("fixed stream must contain exactly one registered epoch of complete updates")

    train_docs = fast.verified_rows(snapshot, "train")
    val_docs = fast.verified_rows(snapshot, "validation")
    if not train_docs or {d["document_id"] for d in train_docs} & {d["document_id"] for d in val_docs}:
        raise ValueError("empty train split or train/validation overlap")
    tok = fast.CachedTokenizer(Tokenizer(tokenizer_dir, snapshot.name))
    if tok.manifest["snapshot_manifest_sha256"] != binding["snapshot_manifest_sha256"]:
        raise ValueError("snapshot manifest changed after tokenizer fit")
    domains = fast.domain_map([*train_docs, *val_docs])
    seq = cfg["seq_len"]
    eval_set = EvalSet("validation", list(pack(val_docs, tok, seq)), tok, val_docs, domains, device)
    probe_set = None
    if continuation and fixed_stream is None:
        probe_docs = [
            doc
            for domain in eval_set.domain_names
            for doc in sorted(
                (d for d in train_docs if domains[d["source_id"]] == domain),
                key=lambda d: d["document_id"],
            )[:4]
        ]
        probe_set = EvalSet("train-probe", list(pack(probe_docs, tok, seq)), tok, probe_docs, domains, device)
    unique_per_epoch = (
        sum(row.supervised_tokens for row in fixed_stream)
        if fixed_stream is not None
        else sum(max(0, len(tok.encode(d["text"])) - 1) for d in train_docs)
    )
    if fixed_stream is not None and unique_per_epoch != cfg["max_supervised_tokens"]:
        raise ValueError("fixed stream differs from the registered exposure")

    if torch.device(device).type == "cuda":
        tf32 = cfg["precision"] == "tf32"
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model = Foundation(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer, parent = continuation(model, cfg) if continuation else (make_optimizer(model, cfg), None)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, make_schedule(cfg))
    grouped = model_cfg.expert_backend in ("grouped", "grouped_mm")
    amp = cfg["precision"] in ("bf16_sel", "bf16_sel_fp32head")
    head_mm = torch.bfloat16 if cfg["precision"] == "bf16_sel" else None
    loss_backend = cfg.get("loss_backend", "ignore_index")
    chunk_rows = int(cfg.get("chunk_rows", DEFAULT_CHUNK_ROWS))
    log_every = int(cfg.get("log_every", 1))
    compile_mode = cfg.get("compile_mode")
    use_hidden_path = amp or loss_backend != "ignore_index" or bool(compile_mode)
    forward_hidden_fn = (
        torch.compile(model.forward_hidden, mode=compile_mode)
        if compile_mode
        else model.forward_hidden
    )
    dev_type = torch.device(device).type
    non_blocking = dev_type == "cuda"

    output.mkdir(parents=True, exist_ok=False)  # append-only: never reuse a directory
    manifest = {
        "action": action,
        "campaign_tag": authorization.get("tag") if authorization else None,
        "binding": binding,
        "config": cfg,
        "smoke": smoke,
        "authorization": {k: authorization.get(k) for k in ("approver", "signed_on", "plan_sha256")}
        if authorization
        else None,
        "parent": parent,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "parameters": n_params,
        "isolation": {
            "train_documents": len(train_docs),
            "validation_documents": len(val_docs),
            "test_split_read": False,
        },
        "unique_supervised_positions_per_epoch": unique_per_epoch,
        "evaluation_set": eval_set.summary(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=1, allow_nan=False) + "\n")

    def log(row):
        with (output / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")

    stopper = Stopper(cfg["patience"], cfg["min_delta_bpb"], cfg["diverge_margin_bpb"])
    evals: dict[int, dict] = {}
    memorization_warnings = 0

    def evaluate(step: int) -> str | None:
        nonlocal memorization_warnings
        res = evaluate_f3(model, eval_set, cfg["batch_size"])
        if (
            parent
            and step == 0
            and parent.get("validation_ce") is not None
            and abs(res["ce"] - parent["validation_ce"]) > 1e-5
        ):
            raise ValueError("parent validation loss failed reproduction before training")
        if not math.isfinite(res["bits_per_byte"]):
            log({"step": step, "failure": "nonfinite_validation"})
            if persist:
                persist()
            return "nonfinite_validation"
        evals[step] = {k: res[k] for k in ("ce", "bits_per_byte", "by_domain", "router_load")}
        if probe_set is not None:
            probe_ce = evaluate_f3(model, probe_set, cfg["batch_size"])["ce"]
            evals[step]["train_probe_ce"] = probe_ce
            if step:
                previous = evals[max(i for i in evals if i < step)]
                widening = res["ce"] - previous["ce"] >= 0.005 and previous["train_probe_ce"] - probe_ce >= 0.01
                memorization_warnings = memorization_warnings + 1 if widening else 0
        path = output / f"step-{step:06d}.pt"
        torch.save(
            {
                "step": step,
                "architecture": model_cfg.architecture_dict(),
                "model": model.state_dict(),
                **(
                    {
                        "binding": binding,
                        "training": checkpoint_state(model, optimizer, step),
                        "scheduler": scheduler.state_dict(),
                        "supervised": supervised,
                        "epoch": epoch,
                        "next_batch_offset": next_offset,
                        "python_rng": random.getstate(),
                    }
                    if continuation
                    else {}
                ),
            },
            path,
        )
        log(
            {
                "step": step,
                "evaluation": evals[step],
                "checkpoint": path.name,
                "checkpoint_sha256": file_sha256(path),
                "supervised_tokens": supervised,
            }
        )
        if persist:
            persist()
        signal = stopper.update(step, res["bits_per_byte"]) if fixed_stream is None else None
        return "validation_train_gap_widening" if memorization_warnings >= 2 else signal

    started = time.monotonic()
    step = supervised = epoch = next_offset = 0
    if persist:
        persist()
    stop = evaluate(0)
    if not evals:
        raise FloatingPointError("invalid initial validation")
    train_seconds, losses = 0.0, []
    pending_logs: list[tuple[int, int, int, int, float, float, torch.Tensor, torch.Tensor]] = []

    def flush_pending_logs() -> str | None:
        if not pending_logs:
            return None
        for p_step, p_epoch, p_sup, p_n, p_dt, p_lr, ce_t, gn_t in pending_logs:
            loss_val = float(ce_t)
            gn_val = float(gn_t)
            if not math.isfinite(loss_val) or not math.isfinite(gn_val):
                pending_logs.clear()
                return "nonfinite_loss"
            losses.append(loss_val)
            log(
                {
                    "step": p_step,
                    "ce": loss_val,
                    "grad_norm": gn_val,
                    "lr": p_lr,
                    "epoch": p_epoch,
                    "supervised_tokens": p_sup,
                    "tokens_per_second": p_n / max(p_dt, 1e-9),
                }
            )
        pending_logs.clear()
        return None

    while stop is None:
        if epoch >= cfg["max_epochs"]:
            stop = "epoch_limit"
            break
        packed = fixed_stream if fixed_stream is not None else list(pack(train_docs, tok, seq, cfg["data_seed"], epoch))
        ids_all, valid_all, reset_all, sup_counts = _pack_epoch_tensors(packed, device)
        for offset in range(0, len(packed), cfg["batch_size"]):
            if step >= cfg["max_steps"]:
                stop = "step_limit"
                break
            end = min(offset + cfg["batch_size"], len(packed))
            n = sum(sup_counts[offset:end])
            wall = time.monotonic() - started
            if supervised + n > cfg["max_supervised_tokens"]:
                stop = "token_limit"
                break
            if wall >= cfg["max_seconds"] or wall * cfg["hourly_rate_usd"] / 3600 >= cfg["max_cost_usd"]:
                stop = "time_or_estimated_cost_limit"
                break
            if n == 0:
                continue
            t0 = time.monotonic()
            ids = ids_all[offset:end].to(device, non_blocking=non_blocking)
            valid = valid_all[offset:end].to(device, non_blocking=non_blocking)
            reset = reset_all[offset:end].to(device, non_blocking=non_blocking)
            if compile_mode and ids.shape[0] < cfg["batch_size"]:
                pad_b = cfg["batch_size"] - ids.shape[0]
                ids = torch.cat((ids, torch.zeros((pad_b, seq), dtype=ids.dtype, device=ids.device)), 0)
                valid = torch.cat((valid, torch.zeros((pad_b, seq), dtype=valid.dtype, device=valid.device)), 0)
                reset = torch.cat((reset, torch.zeros((pad_b, seq), dtype=reset.dtype, device=reset.device)), 0)
            optimizer.zero_grad(set_to_none=True)
            activity = model.expert_activity() if grouped else None
            if use_hidden_path:
                with torch.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=amp):
                    hidden, _, balance, load = forward_hidden_fn(ids, valid=valid, reset=reset)
                total, ce = foundation_loss_fused(
                    hidden,
                    model.embedding.weight,
                    balance,
                    ids,
                    valid,
                    reset,
                    balance_coef=cfg["balance_coef"],
                    backend=loss_backend,
                    chunk_rows=chunk_rows,
                    matmul_dtype=head_mm,
                )
            else:
                logits, _, balance, load = model(ids, valid=valid, reset=reset)
                total, ce = foundation_loss(logits, balance, ids, valid, reset, cfg["balance_coef"], impl="ignore_index")
            total.backward()
            if grouped:
                model.release_unrouted_expert_grads(activity.add(load))
            gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_norm"])
            ce_t = ce.detach()
            if log_every == 1:
                grad_norm = float(gn_t)
                loss = float(ce_t)
                if not math.isfinite(loss) or not math.isfinite(grad_norm):
                    stop = "nonfinite_loss"
                    log({"step": step, "failure": stop, "discarded_supervised_tokens": n})
                    break
            optimizer.step()
            scheduler.step()
            if continuation and dev_type == "cuda":
                torch.cuda.synchronize()
            step += 1
            supervised += n
            next_offset = end
            dt_step = time.monotonic() - t0
            train_seconds += dt_step
            if log_every == 1:
                losses.append(loss)
                log({"step": step, "ce": loss, "grad_norm": grad_norm, "lr": scheduler.get_last_lr()[0], "epoch": epoch,
                     "supervised_tokens": supervised, "tokens_per_second": n / max(dt_step, 1e-9)})  # fmt: skip
            else:
                pending_logs.append((step, epoch, supervised, n, dt_step, scheduler.get_last_lr()[0], ce_t, gn_t))
                if step % log_every == 0:
                    if dev_type == "cuda":
                        torch.cuda.synchronize()
                    bad = flush_pending_logs()
                    if bad:
                        stop = bad
                        log({"step": step, "failure": stop, "discarded_supervised_tokens": n})
                        break
            if step % cfg["eval_every"] == 0:
                bad = flush_pending_logs()
                if bad:
                    stop = bad
                    log({"step": step, "failure": stop})
                    break
                stop = evaluate(step)
                if stop:
                    break
        else:
            epoch += 1
            next_offset = 0
            continue
        break
    bad = flush_pending_logs()
    if bad and stop != "nonfinite_loss":
        stop = bad
    if step not in evals and stop not in ("nonfinite_loss", "nonfinite_validation"):
        final_stop = evaluate(step)
        if final_stop == "nonfinite_validation":
            stop = final_stop
    wall = time.monotonic() - started

    torch.save({"action": action, "binding": binding, "training": checkpoint_state(model, optimizer, step),
                "scheduler": scheduler.state_dict(), "epoch": epoch, "supervised": supervised,
                "next_batch_offset": next_offset, "python_rng": random.getstate()}, output / "checkpoint.pt")  # fmt: skip
    integrity = {p.name: {"sha256": file_sha256(p), "bytes": p.stat().st_size} for p in sorted(output.glob("*.pt"))}
    (output / "integrity.json").write_text(json.dumps({"files": integrity, "binding": binding}, indent=1) + "\n")
    best = min(evals, key=lambda s: evals[s]["bits_per_byte"])
    summary = {
        "name": cfg["name"],
        "parameters": n_params,
        "stop": stop,
        "steps": step,
        "epochs_completed": epoch,
        "supervised_tokens": supervised,
        "unique_supervised_positions_per_epoch": unique_per_epoch,
        "parent": parent,
        "cumulative_supervised_exposures": parent["historical_supervised_exposures"] + supervised
        if parent
        else supervised,
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated())
        if torch.device(device).type == "cuda"
        else None,
        "end_to_end_tokens_per_second": supervised / max(wall, 1e-9),
        "passes_over_train": supervised / max(unique_per_epoch, 1),
        "best_step": best,
        "best_validation_bits_per_byte": evals[best]["bits_per_byte"],
        "best_checkpoint": f"step-{best:06d}.pt",
        "best_checkpoint_sha256": integrity[f"step-{best:06d}.pt"]["sha256"],
        "final_train_ce_last50_mean": sum(losses[-50:]) / max(len(losses[-50:]), 1),
        "evaluations": {str(k): v["bits_per_byte"] for k, v in sorted(evals.items())},
        "train_seconds": train_seconds,
        "wall_seconds": wall,
        "train_tokens_per_second": supervised / max(train_seconds, 1e-9),
        "estimated_usd_at_config_rate": wall * cfg["hourly_rate_usd"] / 3600,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    (output / "status.json").write_text(
        json.dumps({"ok": stop not in ("nonfinite_loss", "nonfinite_validation"), "stop": stop}) + "\n"
    )
    if persist:
        persist()
    return summary
