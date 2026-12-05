"""Stage B dialogue and Stage C human-instruction training helpers.

The base model remains a causal Foundation model. Dialogue examples preserve
turns in the conversation sidecar; Stage C changes only the loss mask so user
and context tokens condition the response without becoming assistant targets.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from rina.architecture.foundation import target_mask
from rina.training.artifacts import communication_integrity, file_sha256, write_json_atomic
from rina.training.step import checkpoint_state


def communication_target_mask(ids, valid, reset, target_allowed, assistant_targets, *, assistant_only: bool):
    """Return [B,T-1] target mask, aligned to each next-token label at ``ids[:, 1:]``."""
    if ids.ndim != 2 or any(
        x is None or x.shape != ids.shape for x in (valid, reset, target_allowed, assistant_targets)
    ):
        raise ValueError("ids, valid, reset, target_allowed, and assistant_targets must share [B,T] shape")
    mask = target_mask(ids, valid, reset)
    mask = mask & target_allowed[:, 1:]
    if assistant_only:
        mask = mask & assistant_targets[:, 1:]
    return mask


def communication_loss(
    logits,
    balance,
    ids,
    valid,
    reset,
    target_allowed,
    assistant_targets,
    *,
    assistant_only: bool,
    balance_coef: float = 0.01,
):
    """Cross-entropy on all dialogue text (Stage B) or assistant text only (Stage C)."""
    if logits.ndim != 3 or logits.shape[:2] != ids.shape:
        raise ValueError("logits must have shape [B,T,V] matching ids")
    mask = communication_target_mask(
        ids, valid, reset, target_allowed, assistant_targets, assistant_only=assistant_only
    )
    count = mask.sum()
    if int(count.detach()) == 0:
        raise ValueError("communication batch has no supervised target tokens")
    targets = torch.full_like(ids, -100)
    targets[:, :-1] = torch.where(mask, ids[:, 1:], -100)
    ce_sum = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100, reduction="sum"
    )
    ce = ce_sum / count
    return ce + balance_coef * balance, ce, count


def batch_tensors(rows, device):
    """Collate ``PackedConversationBatch`` rows into [B,T] tensors."""
    if not rows:
        raise ValueError("cannot collate an empty batch")
    fields = ("ids", "valid", "reset", "target_allowed", "assistant_targets")
    values = {}
    for field in fields:
        values[field] = torch.tensor([getattr(row, field)[0] for row in rows], device=device)
    values["ids"] = values["ids"].long()
    for field in fields[1:]:
        values[field] = values[field].bool()
    return values


def packed_target_count(rows, *, assistant_only: bool) -> int:
    """Count targets in packed conversation rows using the same loss mask as training."""
    count = 0
    for row in rows:
        ids, valid, reset, allowed, assistant = (
            row.ids[0],
            row.valid[0],
            row.reset[0],
            row.target_allowed[0],
            row.assistant_targets[0],
        )
        for t in range(len(ids) - 1):
            count += int(
                valid[t]
                and valid[t + 1]
                and not reset[t + 1]
                and allowed[t + 1]
                and (assistant[t + 1] or not assistant_only)
            )
    return count


def communication_train_step(
    model,
    optimizer,
    batch: dict[str, Any],
    *,
    assistant_only: bool,
    balance_coef: float = 0.01,
    clip_norm: float = 1.0,
) -> dict[str, Any]:
    """One optimizer step with the Foundation's sparse-expert gradient contract."""
    if clip_norm <= 0 or balance_coef < 0:
        raise ValueError("clip_norm must be positive and balance_coef non-negative")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    ids, valid, reset = batch["ids"], batch["valid"], batch["reset"]
    logits, _, balance, load = model(ids, valid=valid, reset=reset)
    loss, ce, count = communication_loss(
        logits,
        balance,
        ids,
        valid,
        reset,
        batch["target_allowed"],
        batch["assistant_targets"],
        assistant_only=assistant_only,
        balance_coef=balance_coef,
    )
    loss.backward()
    if model.cfg.expert_backend == "grouped":
        activity = model.expert_activity()
        activity.add(load)
        model.release_unrouted_expert_grads(activity)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
    optimizer.step()
    if not torch.isfinite(loss) or not torch.isfinite(grad_norm):
        raise FloatingPointError("nonfinite communication loss or gradient norm")
    return {
        "loss": float(loss.detach()),
        "cross_entropy": float(ce.detach()),
        "supervised_tokens": int(count.detach()),
        "gradient_norm": float(grad_norm.detach()),
        "router_load": load.detach().cpu().tolist(),
    }


def save_communication_checkpoint(
    directory: str | Path,
    model,
    optimizer,
    *,
    step: int,
    stage: str,
    binding: dict[str, Any],
    scheduler=None,
    epoch: int = 0,
    cursor: int = 0,
) -> dict[str, Any]:
    """Persist an append-only stage checkpoint, optimizer state, cursor, and integrity record."""
    if stage not in {"B-dialogue", "C-instruction"} or step < 0:
        raise ValueError("stage must be B-dialogue or C-instruction and step non-negative")
    required = {
        "parent_checkpoint_sha256",
        "snapshot_id",
        "snapshot_manifest_sha256",
        "tokenizer_sha256",
        "source_manifest_sha256",
    }
    if required - set(binding):
        raise ValueError(f"checkpoint binding missing {sorted(required - set(binding))}")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{stage}-step-{step:08d}.pt"
    manifest_path = out / f"{dest.name}.manifest.json"
    if dest.exists() or manifest_path.exists():
        raise FileExistsError(f"checkpoint and manifest are append-only: {dest}")
    state = {
        "format": "rina-communication-stage-v1",
        "stage": stage,
        "step": step,
        "binding": binding,
        "training": checkpoint_state(model, optimizer, step),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "python_rng": random.getstate(),
        "epoch": epoch,
        "cursor": cursor,
    }
    temp = dest.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, dest)
    digest = file_sha256(dest)
    manifest = {
        "format": state["format"],
        "stage": stage,
        "step": step,
        "checkpoint": dest.name,
        "checkpoint_sha256": digest,
        "binding": binding,
    }
    manifest_tmp = manifest_path.with_suffix(".tmp")
    manifest_tmp.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(manifest_tmp, manifest_path)
    return manifest


def load_communication_parent(checkpoint: str | Path, model, expected_sha256: str) -> dict[str, Any]:
    """Load a verified Stage A/B checkpoint into a fresh Foundation model."""
    path = Path(checkpoint)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError("parent checkpoint SHA256 differs from its signed binding")
    adjacent = path.with_name(f"{path.name}.manifest.json")
    if adjacent.is_file():
        manifest = json.loads(adjacent.read_text(encoding="utf-8"))
        if manifest.get("checkpoint") != path.name or manifest.get("checkpoint_sha256") != actual:
            raise ValueError("parent conversation checkpoint manifest does not match its file")
    else:
        integrity_path = path.parent / "integrity.json"
        integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
        record = integrity.get("files", {}).get(path.name, {})
        if record.get("sha256") != actual:
            raise ValueError("parent checkpoint is absent from its integrity manifest")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob.get("training")
    if state is None and isinstance(blob.get("architecture"), dict) and isinstance(blob.get("model"), dict):
        state = blob
    if not isinstance(state, dict) or (
        state.get("format") != 1 and not (isinstance(state.get("architecture"), dict) and "model" in state)
    ):
        raise ValueError("unrecognized parent training checkpoint")
    if state.get("architecture") != model.cfg.architecture_dict():
        raise ValueError("parent checkpoint architecture differs from the Genesis model")
    model.load_state_dict(state["model"], strict=True)
    model.train()
    return {
        "checkpoint_sha256": actual,
        "step": int(state["step"]),
        "parent_stage": blob.get("stage", blob.get("action", "unknown")),
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def run_communication_stage(
    model,
    tokenizer,
    snapshot,
    config: dict[str, Any],
    output: str | Path,
    authorization: dict[str, Any],
    binding: dict[str, Any],
    *,
    stage: str,
    parent_checkpoint: str | Path,
    persist=None,
) -> dict[str, Any]:
    """Run bounded Stage B/C training from an admitted conversation snapshot.

    Stage A is ``rina.training.fi.run``. Stage B/C require an owner-signed
    authorization bound to this exact config and parent checkpoint/source
    manifests. The function verifies the parent and starts a fresh optimizer
    for the new stage; its append-only checkpoints record optimizer and cursor
    state for later inspection or explicit continuation planning.
    """
    from rina.data.learning.conversations import load_snapshot_conversations, pack_conversations

    if stage not in {"B-dialogue", "C-instruction"}:
        raise ValueError("stage must be B-dialogue or C-instruction")
    required = {
        "name",
        "seed",
        "seq_len",
        "batch_size",
        "lr",
        "min_lr_ratio",
        "warmup_steps",
        "weight_decay",
        "betas",
        "eps",
        "clip_norm",
        "balance_coef",
        "max_steps",
        "max_supervised_tokens",
        "max_seconds",
        "max_cost_usd",
        "hourly_rate_usd",
        "max_epochs",
        "eval_every",
        "patience",
        "min_delta_ce",
        "diverge_margin_ce",
        "snapshot_id",
        "tokenizer_sha256",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"communication config missing {sorted(missing)}")
    if config["seq_len"] < 2 or config["seq_len"] != model.cfg.train_seq_len:
        raise ValueError("seq_len must match the model's configured training length")
    if config["batch_size"] <= 0 or config["max_steps"] <= 0 or config["max_supervised_tokens"] <= 0:
        raise ValueError("positive batch, step, and target-token limits are required")
    if (
        config["max_epochs"] <= 0
        or config["eval_every"] <= 0
        or config["max_seconds"] <= 0
        or config["patience"] <= 0
        or config["min_delta_ce"] < 0
        or config["diverge_margin_ce"] <= 0
    ):
        raise ValueError("positive epoch, evaluation, and wall-clock limits are required")
    if not 0 <= config["warmup_steps"] < config["max_steps"] or config["lr"] <= 0 or config["min_lr_ratio"] < 0:
        raise ValueError("learning-rate schedule is inconsistent")
    if config["max_cost_usd"] <= 0 or config["hourly_rate_usd"] <= 0:
        raise ValueError("paid stages require explicit positive cost cap and hourly rate")
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    snapshot = Path(snapshot)
    if snapshot.name != config["snapshot_id"]:
        raise ValueError("snapshot directory differs from config")
    parent_checkpoint = Path(parent_checkpoint)
    parent_sha256 = hashlib.sha256(parent_checkpoint.read_bytes()).hexdigest()
    if binding.get("parent_checkpoint_sha256") != parent_sha256:
        raise ValueError("parent checkpoint digest differs from the signed binding")
    binding = {
        **binding,
        "snapshot_manifest_sha256": hashlib.sha256((snapshot / "manifest.json").read_bytes()).hexdigest(),
        "conversation_manifest_sha256": hashlib.sha256(
            (snapshot / "conversation-manifest.json").read_bytes()
        ).hexdigest(),
    }
    snapshot_manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    if binding.get("source_manifest_sha256") != snapshot_manifest.get("source_manifest_sha256"):
        raise ValueError("communication authorization source manifest differs from the frozen snapshot")
    if (
        not authorization
        or not authorization.get("approver")
        or not authorization.get("signed_on")
        or authorization.get("action") != f"genesis27m-{stage}"
        or authorization.get("config_sha256") != config_hash
        or authorization.get("binding") != binding
        or authorization.get("max_cost_usd") != config["max_cost_usd"]
    ):
        raise PermissionError("owner authorization does not bind this stage config, corpus, and parent checkpoint")
    if binding.get("snapshot_id") != config["snapshot_id"]:
        raise ValueError("binding snapshot differs from config")
    if tokenizer.manifest.get("snapshot") != config["snapshot_id"]:
        raise ValueError("tokenizer must be explicitly bound to the frozen conversation snapshot")
    if tokenizer.manifest.get("model_sha256") != config["tokenizer_sha256"]:
        raise ValueError("tokenizer model digest differs from config")

    parent_info = load_communication_parent(parent_checkpoint, model, parent_sha256)

    train_examples = load_snapshot_conversations(snapshot, "train")
    validation_examples = load_snapshot_conversations(snapshot, "validation")
    validation_rows = pack_conversations(validation_examples, tokenizer, seq_len=config["seq_len"], seed=0)
    assistant_only = stage == "C-instruction"
    if assistant_only and config["balance_coef"] != 0:
        raise ValueError("Stage C disables the all-token router balance objective to preserve assistant-only loss")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        betas=tuple(config["betas"]),
        eps=config["eps"],
        weight_decay=config["weight_decay"],
        foreach=False,
    )

    def schedule(step):
        if step < config["warmup_steps"]:
            return (step + 1) / max(1, config["warmup_steps"])
        progress = min(1.0, (step - config["warmup_steps"]) / max(1, config["max_steps"] - config["warmup_steps"]))
        return config["min_lr_ratio"] + (1 - config["min_lr_ratio"]) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    manifest = {
        "action": authorization["action"],
        "campaign_tag": authorization["tag"],
        "stage": stage,
        "config": config,
        "config_sha256": config_hash,
        "binding": binding,
        "authorization": {k: authorization[k] for k in ("approver", "signed_on", "max_cost_usd")},
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "parent_checkpoint": parent_info,
        "train_conversations": len(train_examples),
        "validation_conversations": len(validation_examples),
        "test_split_read": False,
        "assistant_only_loss": assistant_only,
    }
    write_json_atomic(output / "manifest.json", manifest)

    @torch.no_grad()
    def evaluate(rows):
        model.eval()
        sum_ce = sum_targets = 0
        for offset in range(0, len(rows), config["batch_size"]):
            tensors = batch_tensors(rows[offset : offset + config["batch_size"]], next(model.parameters()).device)
            logits, _, balance, _ = model(tensors["ids"], valid=tensors["valid"], reset=tensors["reset"])
            _, ce, n = communication_loss(
                logits,
                balance,
                tensors["ids"],
                tensors["valid"],
                tensors["reset"],
                tensors["target_allowed"],
                tensors["assistant_targets"],
                assistant_only=assistant_only,
                balance_coef=0,
            )
            sum_ce += float(ce) * int(n)
            sum_targets += int(n)
        if not sum_targets:
            raise ValueError("validation set has no supervised targets for this stage")
        model.train()
        return {"cross_entropy": sum_ce / sum_targets, "supervised_tokens": sum_targets}

    last_checkpoint_step: int | None = None
    no_improvement_evaluations = 0

    def save_checkpoint(current_step, current_epoch=0, current_cursor=0):
        nonlocal last_checkpoint_step
        if last_checkpoint_step == current_step:
            return None
        record = save_communication_checkpoint(
            output,
            model,
            optimizer,
            step=current_step,
            stage=stage,
            binding=binding,
            scheduler=scheduler,
            epoch=current_epoch,
            cursor=current_cursor,
        )
        last_checkpoint_step = current_step
        if persist is not None:
            persist()
        return record

    with (output / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        initial = evaluate(validation_rows)
        metrics.write(json.dumps({"step": 0, "validation": initial}, allow_nan=False) + "\n")
        save_checkpoint(0)
        step = epoch = seen_targets = 0
        started = time.monotonic()
        cursor = 0
        stop = "epoch_limit"
        best_validation = initial["cross_entropy"]
        best_step = 0
        failure = None
        try:
            while epoch < config["max_epochs"]:
                # Reorder examples by seed and epoch; text content and within-tree order stay fixed.
                epoch_rows = pack_conversations(
                    train_examples,
                    tokenizer,
                    seq_len=config["seq_len"],
                    seed=config["seed"] + epoch,
                )
                cursor = 0
                while cursor < len(epoch_rows):
                    batch_rows = epoch_rows[cursor : cursor + config["batch_size"]]
                    n_targets = packed_target_count(batch_rows, assistant_only=assistant_only)
                    if n_targets == 0:
                        cursor += len(batch_rows)
                        continue
                    elapsed = time.monotonic() - started
                    if step >= config["max_steps"]:
                        stop = "step_limit"
                        break
                    if seen_targets + n_targets > config["max_supervised_tokens"]:
                        stop = "supervised_token_limit"
                        break
                    if elapsed >= config["max_seconds"]:
                        stop = "wall_clock_limit"
                        break
                    if elapsed * config["hourly_rate_usd"] / 3600 >= config["max_cost_usd"]:
                        stop = "cost_limit"
                        break
                    if (output / "STOP").exists():
                        stop = "stop_file"
                        break
                    lr = optimizer.param_groups[0]["lr"]
                    result = communication_train_step(
                        model,
                        optimizer,
                        batch_tensors(batch_rows, next(model.parameters()).device),
                        assistant_only=assistant_only,
                        balance_coef=config["balance_coef"],
                        clip_norm=config["clip_norm"],
                    )
                    scheduler.step()
                    step += 1
                    seen_targets += result["supervised_tokens"]
                    cursor += len(batch_rows)
                    metrics.write(
                        json.dumps(
                            {
                                "step": step,
                                "train": result,
                                "lr": lr,
                                "seen_supervised_tokens": seen_targets,
                                "elapsed_seconds": round(time.monotonic() - started, 3),
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    metrics.flush()
                    if step % config["eval_every"] == 0:
                        val = evaluate(validation_rows)
                        metrics.write(json.dumps({"step": step, "validation": val}, allow_nan=False) + "\n")
                        if not math.isfinite(val["cross_entropy"]):
                            raise FloatingPointError("nonfinite communication validation loss")
                        if val["cross_entropy"] > best_validation + config["diverge_margin_ce"]:
                            stop = "validation_divergence"
                        elif val["cross_entropy"] < best_validation - config["min_delta_ce"]:
                            best_validation = val["cross_entropy"]
                            best_step = step
                            no_improvement_evaluations = 0
                        else:
                            no_improvement_evaluations += 1
                        save_checkpoint(step, epoch, cursor)
                        if stop == "epoch_limit" and no_improvement_evaluations >= config["patience"]:
                            stop = "validation_patience"
                        if stop != "epoch_limit":
                            break
                if (
                    stop != "epoch_limit"
                    or step >= config["max_steps"]
                    or seen_targets >= config["max_supervised_tokens"]
                ):
                    break
                epoch += 1
            final_validation = evaluate(validation_rows)
            metrics.write(json.dumps({"step": step, "validation_final": final_validation}, allow_nan=False) + "\n")
            metrics.flush()
            if final_validation["cross_entropy"] < best_validation:
                best_validation = final_validation["cross_entropy"]
                best_step = step
        except Exception as exc:
            stop = "exception"
            failure = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            final = {
                "stage": stage,
                "stop": stop,
                "step": step,
                "epoch": epoch,
                "supervised_tokens": seen_targets,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "estimated_cost_usd": round((time.monotonic() - started) * config["hourly_rate_usd"] / 3600, 6),
                "best_validation_cross_entropy": best_validation,
                "best_step": best_step,
                "best_checkpoint": f"{stage}-step-{best_step:08d}.pt",
            }
            save_checkpoint(step, epoch, cursor)
            write_json_atomic(output / "summary.json", final)
            integrity = communication_integrity(output, stage=stage, binding=binding)
            write_json_atomic(output / "integrity.json", integrity)
            write_json_atomic(
                output / "status.json",
                {"ok": failure is None, "stop": stop, "stage": stage, "failure": failure},
            )
            if persist is not None:
                persist()
    return final
