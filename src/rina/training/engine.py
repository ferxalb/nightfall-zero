"""F2 bounded trainer. Callable only with a concrete owner authorization artifact.

No CLI defaults to training. Checkpoints are trusted local torch artifacts;
never load a checkpoint from an untrusted party.
"""
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import Counter
from pathlib import Path

import torch

from rina.architecture.config import FoundationConfig
from rina.architecture.foundation import foundation_loss, target_mask
from rina.data.learning.packing import pack, rows
from rina.data.learning.tokenizer import Tokenizer, digest
from rina.training.step import build, checkpoint_state, restore_checkpoint, train_step


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def tensors(batch, device):
    return (torch.tensor([p.ids for p in batch], dtype=torch.long, device=device),
            torch.tensor([p.valid for p in batch], dtype=torch.bool, device=device),
            torch.tensor([p.reset for p in batch], dtype=torch.bool, device=device))


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate(model, batches, device, batch_size):
    model.eval()
    ce_sum = count = byte_count = 0
    loads = None
    valid_count = 0
    for offset in range(0, len(batches), batch_size):
        batch = batches[offset:offset + batch_size]
        ids, valid, reset = tensors(batch, device)
        logits, _, balance, load = model(ids, valid=valid, reset=reset)
        _, ce = foundation_loss(logits, balance, ids, valid, reset, balance_coef=0, impl="ignore_index")
        n = int(target_mask(ids, valid, reset).sum())
        ce_sum += float(ce) * n
        count += n
        nv = int(valid.sum())
        loads = load * nv if loads is None else loads + load * nv
        valid_count += nv
        byte_count += sum(p.target_bytes for p in batch)
    if not count or not byte_count:
        raise ValueError("evaluation has no supervised targets/bytes")
    ce = ce_sum / count
    if not math.isfinite(ce):
        raise FloatingPointError("nonfinite validation CE")
    model.train()
    return {"ce": ce, "perplexity": math.exp(min(ce, 700)), "supervised_tokens": count,
            "target_bytes": byte_count, "bits_per_byte": ce_sum / (math.log(2) * byte_count),
            "router_load": (loads / valid_count).tolist()}


def run(config_path, snapshot, tokenizer_dir, output, authorization, resume=None):
    cfg = json.loads(Path(config_path).read_text())
    auth = json.loads(Path(authorization).read_text())
    binding = {"config_sha256": digest(config_path), "snapshot": Path(snapshot).name,
               "snapshot_manifest_sha256": digest(Path(snapshot) / "manifest.json"),
               "tokenizer_manifest_sha256": digest(Path(tokenizer_dir) / "manifest.json")}
    if not auth.get("owner") or not auth.get("signed_on") or auth.get("action") != "f2-training":
        raise PermissionError("owner-signed F2 training authorization required")
    if any(auth.get(k) != v for k, v in binding.items()):
        raise PermissionError("authorization does not bind exact run inputs")
    if cfg["accumulation"] != 1 or cfg["precision"] != "fp32" or cfg["tf32"]:
        raise ValueError("F2 initial baseline is accumulation=1 FP32 without TF32")
    for key in ("max_steps", "max_seconds", "max_supervised_tokens", "max_epochs", "batch_size",
                "eval_every", "checkpoint_every", "clip_norm"):
        if cfg[key] <= 0:
            raise ValueError(f"positive {key} required")
    if cfg["hourly_rate_usd"] < 0 or cfg["max_cost_usd"] < 0:
        raise ValueError("cost controls must be nonnegative")
    if cfg["device"] != "cpu" and (cfg["hourly_rate_usd"] <= 0 or cfg["max_cost_usd"] <= 0):
        raise PermissionError("paid accelerator requires explicit positive rate and cost cap")
    train_docs, validation_docs = rows(snapshot, "train"), rows(snapshot, "validation")
    if not train_docs or not validation_docs:
        raise ValueError("nonempty training and validation required")
    if cfg.get("train_document_limit"):
        train_docs = sorted(train_docs, key=lambda r: identity([cfg["seed"], r["document_id"]]))[:cfg["train_document_limit"]]
    tok = Tokenizer(tokenizer_dir, snapshot)
    if tok.manifest["snapshot_manifest_sha256"] != binding["snapshot_manifest_sha256"]:
        raise ValueError("snapshot manifest changed after tokenizer fit")
    token_counts, target_token_counts = Counter(), Counter()
    token_occurrences = target_occurrences = 0
    for document in train_docs:
        ids = tok.encode(document["text"])
        token_counts.update(ids)
        target_token_counts.update(ids[1:])
        token_occurrences += len(ids)
        target_occurrences += max(0, len(ids) - 1)
    token_frequency = {
        "training_documents": len(train_docs),
        "token_occurrences_including_initial_context": token_occurrences,
        "distinct_token_ids": len(token_counts),
        "repeated_occurrences_after_first_per_id": token_occurrences - len(token_counts),
        "supervised_target_occurrences": target_occurrences,
        "distinct_supervised_token_ids": len(target_token_counts),
        "repeated_supervised_target_occurrences_after_first_per_id": target_occurrences - len(target_token_counts),
    }
    model_cfg = FoundationConfig(**cfg["model"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    random.seed(cfg["seed"])
    model, _ = build(model_cfg, device=cfg["device"], seed=cfg["seed"])
    if cfg.get("control"):
        from rina.training.controls import Control
        torch.manual_seed(cfg["seed"])
        model = Control(model_cfg, **cfg["control"]).to(cfg["device"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]),
                                 eps=cfg["eps"], weight_decay=cfg["weight_decay"], foreach=False)

    def schedule(step):
        if step < cfg["warmup_steps"]:
            return (step + 1) / max(1, cfg["warmup_steps"])
        progress = min(1, (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"]))
        return cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume is not None)
    run_id = identity({"binding": binding, "config": cfg, "torch": torch.__version__,
                       "device": str(next(model.parameters()).device),
                       "cuda": torch.version.cuda,
                       "source": {name: digest(Path(__file__).parent / name)
                                  for name in ("engine.py", "step.py", "controls.py", "generation.py")},
                       "data_source": {name: digest(Path(__file__).parents[1] / "data/learning" / name)
                                       for name in ("packing.py", "tokenizer.py")}})
    epoch = cursor = step = supervised = processed = padding = 0
    best_ce = math.inf
    elapsed_before = 0.0
    start_supervised = 0
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["run_id"] != run_id:
            raise ValueError("resume run identity differs")
        step = restore_checkpoint(model, optimizer, state["training"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        epoch, cursor = state["epoch"], state["cursor"]
        supervised, processed, padding = state["supervised"], state["processed"], state["padding"]
        elapsed_before = state["elapsed"]
        start_supervised = supervised
        best_ce = state.get("best_ce", math.inf)
    (output / "manifest.json").write_text(json.dumps({"run_id": run_id, "binding": binding,
        "config": cfg, "authorization": auth, "torch": torch.__version__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "token_frequency": token_frequency}, indent=2) + "\n")
    started = time.monotonic()

    def elapsed():
        return elapsed_before + time.monotonic() - started

    def save():
        state = {"run_id": run_id, "training": checkpoint_state(model, optimizer, step),
                 "scheduler": scheduler.state_dict(), "python_rng": random.getstate(),
                 "epoch": epoch, "cursor": cursor, "supervised": supervised,
                 "processed": processed, "padding": padding, "elapsed": elapsed(), "best_ce": best_ce}
        tmp = output / "checkpoint.tmp"
        torch.save(state, tmp)
        os.replace(tmp, output / "checkpoint.pt")

    def log(data):
        with (output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps({"step": step, **data}, allow_nan=False) + "\n")

    diagnostics = {}

    def guard(model):
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_norm"], error_if_nonfinite=True)
        diagnostics["gradient_norm"] = float(norm)
        diagnostics["expert_gradient_norms"] = [math.sqrt(sum(float(p.grad.float().square().sum())
            for p in expert.parameters() if p.grad is not None)) for expert in model.experts]
        diagnostics["expert_grad_none"] = [all(p.grad is None for p in e.parameters()) for e in model.experts]

    # A hook observes the actual training forward; no extra forward or graph retention.
    def observe(module, inputs, result):
        if module.training:
            if not torch.isfinite(result[0]).all() or not torch.isfinite(result[2]):
                raise FloatingPointError("nonfinite logits/balance before optimizer")
            diagnostics["router_load"] = result[3].detach().tolist()

    handle = model.register_forward_hook(observe)
    validation = list(pack(validation_docs, tok, model_cfg.train_seq_len))
    train_evaluation = list(pack(train_docs, tok, model_cfg.train_seq_len, cfg["seed"], 0))
    initial_validation = evaluate(model, validation, cfg["device"], cfg["batch_size"])
    log({"validation": initial_validation,
         "fixed_train_evaluation": evaluate(model, train_evaluation, cfg["device"], cfg["batch_size"])})
    if not resume:
        best_ce = initial_validation["ce"]
        save()
        shutil.copyfile(output / "checkpoint.pt", output / "best-validation.pt")
    stop = "epoch_limit"
    try:
        while epoch < cfg["max_epochs"]:
            packed = list(pack(train_docs, tok, model_cfg.train_seq_len, cfg["seed"], epoch))
            while cursor < len(packed):
                batch = packed[cursor:cursor + cfg["batch_size"]]
                n = sum(p.supervised_tokens for p in batch)
                if step >= cfg["max_steps"] or supervised + n > cfg["max_supervised_tokens"]:
                    stop = "step_or_token_limit"
                    return
                if elapsed() >= cfg["max_seconds"] or (output / "STOP").exists():
                    stop = "time_or_owner_stop"
                    return
                if cfg["hourly_rate_usd"] and elapsed() * cfg["hourly_rate_usd"] / 3600 >= cfg["max_cost_usd"]:
                    stop = "estimated_cost_limit"
                    return
                if n == 0:
                    cursor += len(batch)
                    continue
                sync(cfg["device"])
                tick = time.monotonic()
                result = train_step(model, optimizer, [tensors(batch, cfg["device"])],
                    loss_impl=cfg["loss_impl"], balance_coef=cfg["balance_coef"], before_optimizer=guard)
                sync(cfg["device"])
                duration = time.monotonic() - tick
                if any(not torch.isfinite(p).all() for p in model.parameters()):
                    raise FloatingPointError("nonfinite parameters after optimizer")
                step += 1
                cursor += len(batch)
                supervised += n
                processed += sum(sum(p.valid) for p in batch)
                padding += sum(len(p.ids) - sum(p.valid) for p in batch)
                lr_used = optimizer.param_groups[0]["lr"]
                scheduler.step()
                log({"train": {k: float(result[k]) for k in ("ce", "balance", "loss")},
                     **diagnostics, "lr": lr_used, "supervised": supervised, "processed": processed,
                     "padding": padding, "padding_waste": padding / max(1, processed + padding),
                     "step_supervised_tokens_s": n / duration,
                     "end_to_end_supervised_tokens_s": (supervised - start_supervised) / max(time.monotonic() - started, 1e-9),
                     "elapsed_seconds": elapsed(), "estimated_cost_usd": elapsed() * cfg["hourly_rate_usd"] / 3600,
                     "epoch": epoch, "cursor": cursor,
                     "documents": [p.provenance for p in batch]})
                if step % cfg["eval_every"] == 0:
                    metrics = evaluate(model, validation, cfg["device"], cfg["batch_size"])
                    log({"validation": metrics,
                         "fixed_train_evaluation": evaluate(model, train_evaluation, cfg["device"], cfg["batch_size"])})
                    if metrics["ce"] < best_ce:
                        best_ce = metrics["ce"]
                        save()
                        shutil.copyfile(output / "checkpoint.pt", output / "best-validation.pt")
                if step % cfg["checkpoint_every"] == 0:
                    save()
            epoch += 1
            cursor = 0
    except BaseException:
        # Never overwrite the last healthy checkpoint with a possibly mutated failed step.
        stop = "failure_last_healthy_checkpoint_preserved"
        raise
    finally:
        handle.remove()
        if stop != "failure_last_healthy_checkpoint_preserved":
            save()
            log({"final_evaluation": {
                "validation": evaluate(model, validation, cfg["device"], cfg["batch_size"]),
                "fixed_train_evaluation": evaluate(model, train_evaluation, cfg["device"], cfg["batch_size"]),
            }})
            log({"token_frequency": {
                **token_frequency,
                "actual_supervised_target_exposures": supervised,
                "actual_repeated_target_exposures_after_first_per_type": max(
                    0, supervised - token_frequency["distinct_supervised_token_ids"]
                ),
            }})
            log({"stopped": stop, "elapsed_seconds": elapsed()})
            save()
