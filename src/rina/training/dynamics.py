"""F2 learning-dynamics runner (bounded, owner-authorized; separate from the verified engine).

``rina.training.engine`` is imported UNCHANGED (evaluate, tensors, sync, identity) so its source digest stays the
verified one. This module adds: step-scheduled evaluation/checkpoints, stable/plastic update magnitudes, routing
diagnostics, exposure accounting, fixed-prompt greedy generations and an integrity record. Data enters only through
``rina.data.learning.packing.rows`` (verified frozen snapshot). Generated text is a diagnostic and is never data.
"""

import hashlib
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
from rina.data.learning.packing import pack, rows
from rina.data.learning.tokenizer import Tokenizer, digest
from rina.training.engine import evaluate, identity, sync, tensors
from rina.training.generation import generate
from rina.training.step import build, checkpoint_state, train_step

SUBSET_DOCUMENTS = 16


def group_of(name):
    if re.search(r"experts\.\d+\.(gate|up|down)\.", name):
        return "stable"
    if re.search(r"experts\.\d+\.plastic_[ab]\.", name):
        return "plastic"
    return "shared"


def flat_groups(model):
    groups = {}
    for name, p in model.named_parameters():
        groups.setdefault(group_of(name), []).append(p.detach().reshape(-1).clone())
    return {k: torch.cat(v) for k, v in groups.items()}


def routing_stats(load):
    """Per-loop statistics of the (mean) expert load distribution. Collapse thresholds are registered in protocol.md."""
    out = []
    for row in load:
        total = sum(row) or 1.0
        p = [x / total for x in row]
        e = len(p)
        h = -sum(x * math.log(x) for x in p if x > 0)
        nh = h / math.log(e)
        out.append(
            {
                "entropy_nats": h,
                "normalized_entropy": nh,
                "max_load": max(p),
                "min_load": min(p),
                "experts_below_half_uniform": sum(x < 0.5 / e for x in p),
                "experts_below_2pct": sum(x < 0.02 for x in p),
                "collapse_flag": bool(nh < 0.85 or min(p) < 0.02 or max(p) > 0.40),
            }
        )
    return out


def state_sha256(state):
    """Deterministic hash of raw tensor bytes (no NumPy): name, dtype, shape, then little-endian element bytes."""
    h = hashlib.sha256()
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous().reshape(-1)
        h.update(f"{k}|{state[k].dtype}|{tuple(state[k].shape)}|".encode())
        h.update(bytes(t.view(torch.uint8).tolist()) if t.numel() else b"")
    return h.hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_dynamics(config_path, snapshot, tokenizer_dir, output, authorization):
    cfg = json.loads(Path(config_path).read_text())
    auth = json.loads(Path(authorization).read_text())
    snapshot, tokenizer_dir, output = Path(snapshot), Path(tokenizer_dir), Path(output)
    binding = {
        "config_sha256": digest(config_path),
        "snapshot": snapshot.name,
        "snapshot_manifest_sha256": digest(snapshot / "manifest.json"),
        "tokenizer_manifest_sha256": digest(tokenizer_dir / "manifest.json"),
    }
    if not auth.get("owner") or not auth.get("signed_on") or auth.get("action") != "f2-dynamics":
        raise PermissionError("owner-signed f2-dynamics authorization required")
    if auth["configs"].get(cfg["name"]) != binding["config_sha256"]:
        raise PermissionError("authorization does not bind this config")
    for key in ("snapshot", "snapshot_manifest_sha256", "tokenizer_manifest_sha256"):
        if auth.get(key) != binding[key]:
            raise PermissionError(f"authorization does not bind {key}")
    if cfg["accumulation"] != 1 or cfg["precision"] != "fp32" or cfg["tf32"] or cfg["device"] != "cuda":
        raise ValueError("dynamics protocol is accumulation=1, FP32, TF32 disabled, cuda")
    if cfg["warmup_steps"] >= cfg["max_steps"] or cfg["max_steps"] != max(cfg["eval_steps"]):
        raise ValueError("inconsistent schedule/eval steps")

    train_all, validation_docs = rows(snapshot, "train"), rows(snapshot, "validation")
    overlap = {r["document_id"] for r in train_all} & {r["document_id"] for r in validation_docs}
    if overlap or not train_all or not validation_docs:
        raise ValueError("train/validation isolation violated or empty split")
    subset = sorted(train_all, key=lambda r: identity([cfg["seed"], r["document_id"]]))[:SUBSET_DOCUMENTS]
    train_docs = subset if cfg.get("train_document_limit") else train_all
    tok = Tokenizer(tokenizer_dir, snapshot)
    if tok.manifest["snapshot_manifest_sha256"] != binding["snapshot_manifest_sha256"]:
        raise ValueError("snapshot manifest changed after tokenizer fit")

    token_counts, target_counts, target_occurrences = Counter(), Counter(), 0
    for document in train_docs:
        ids = tok.encode(document["text"])
        token_counts.update(ids)
        target_counts.update(ids[1:])
        target_occurrences += max(0, len(ids) - 1)
    unique_per_epoch = target_occurrences  # packing supervises every within-document target exactly once per epoch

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
    random.seed(cfg["seed"])
    model, _ = build(model_cfg, device=cfg["device"], seed=cfg["seed"])
    if cfg.get("control"):
        from rina.training.controls import Control

        torch.manual_seed(cfg["seed"])
        model = Control(model_cfg, **cfg["control"]).to(cfg["device"])
    n_params = sum(p.numel() for p in model.parameters())
    if abs(n_params - cfg["target_parameters"]) / cfg["target_parameters"] > cfg["parameter_tolerance"]:
        raise ValueError(f"parameter count {n_params} outside tolerance of {cfg['target_parameters']}")
    if not cfg.get("control") and n_params != cfg["target_parameters"]:
        raise ValueError(f"F1 parameter count must be exactly {cfg['target_parameters']}, got {n_params}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        betas=tuple(cfg["betas"]),
        eps=cfg["eps"],
        weight_decay=cfg["weight_decay"],
        foreach=False,
    )

    def schedule(step):
        if step < cfg["warmup_steps"]:
            return (step + 1) / max(1, cfg["warmup_steps"])
        progress = min(1, (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"]))
        return cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    here = Path(__file__).parent
    run_id = identity(
        {
            "binding": binding,
            "config": cfg,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "source": {
                n: digest(here / n) for n in ("engine.py", "step.py", "controls.py", "generation.py", "dynamics.py")
            },
            "data_source": {n: digest(here.parent / "data/learning" / n) for n in ("packing.py", "tokenizer.py")},
        }
    )
    output.mkdir(parents=True, exist_ok=False)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_sha = state_sha256(init_state)
    init_groups = flat_groups(model)
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "binding": binding,
                "config": cfg,
                "authorization": auth,
                "torch": torch.__version__,
                "parameters": n_params,
                "determinism": determinism,
                "init_state_sha256": init_sha,
                "isolation": {
                    "train_documents_total": len(train_all),
                    "train_documents_used": len(train_docs),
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
        )
        + "\n"
    )

    seq = model_cfg.train_seq_len
    validation = list(pack(validation_docs, tok, seq))
    eval_sets = {"validation": validation, "train_subset16": list(pack(subset, tok, seq, cfg["seed"], 0))}
    if cfg.get("train_document_limit") is None:
        eval_sets["train_full"] = list(pack(train_all, tok, seq, cfg["seed"], 0))

    def log(path, data):
        with (output / path).open("a") as stream:
            stream.write(json.dumps(data, allow_nan=False) + "\n")

    started = time.monotonic()
    diagnostics = {}

    def guard(m):
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), cfg["clip_norm"], error_if_nonfinite=True)
        diagnostics["gradient_norm"] = float(norm)
        diagnostics["expert_gradient_norms"] = [
            math.sqrt(sum(float(p.grad.float().square().sum()) for p in e.parameters() if p.grad is not None))
            for e in m.experts
        ]
        diagnostics["expert_grad_none"] = [all(p.grad is None for p in e.parameters()) for e in m.experts]

    def observe(module, inputs, result):
        if module.training:
            if not torch.isfinite(result[0]).all() or not torch.isfinite(result[2]):
                raise FloatingPointError("nonfinite logits/balance before optimizer")
            diagnostics["router_load"] = result[3].detach().tolist()

    handle = model.register_forward_hook(observe)
    is_control = bool(cfg.get("control"))
    eval_records, files = {}, {}

    def evaluate_all(step):
        record = {}
        for name, batches in eval_sets.items():
            m = evaluate(model, batches, cfg["device"], cfg["batch_size"])
            if not is_control:
                m["routing"] = routing_stats(m["router_load"])
            record[name] = m
        displacement = {}
        current = flat_groups(model)
        for group, vec in current.items():
            displacement[group] = {
                "l2_from_init": float((vec - init_groups[group]).norm()),
                "relative_to_init_norm": float(
                    (vec - init_groups[group]).norm() / init_groups[group].norm().clamp(min=1e-30)
                ),
            }
        record["displacement_from_init"] = displacement
        eval_records[step] = record
        log("metrics.jsonl", {"step": step, "evaluation": record})
        generations = {
            p: generate(model, tok, p, cfg["generation"]["max_new_tokens"]) for p in cfg["generation"]["prompts"]
        }
        log("generations.jsonl", {"step": step, "decoding": cfg["generation"]["decoding"], "outputs": generations})

    def save_model_only(step):
        path = output / f"model-step-{step:04d}.pt"
        torch.save({"run_id": run_id, "name": cfg["name"], "step": step, "model": model.state_dict()}, path)
        files[path.name] = step

    evaluate_all(0)
    epoch = cursor = step = supervised = 0
    step_speeds, stop = [], "step_limit"
    elapsed_eval_gen = 0.0
    try:
        while step < cfg["max_steps"]:
            if epoch >= cfg["max_epochs"]:
                stop = "epoch_limit"
                break
            packed = list(pack(train_docs, tok, seq, cfg["seed"], epoch))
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
                before = flat_groups(model)
                sync(cfg["device"])
                tick = time.monotonic()
                result = train_step(
                    model,
                    optimizer,
                    [tensors(batch, cfg["device"])],
                    loss_impl=cfg["loss_impl"],
                    balance_coef=cfg["balance_coef"],
                    before_optimizer=guard,
                )
                sync(cfg["device"])
                duration = time.monotonic() - tick
                if any(not torch.isfinite(p).all() for p in model.parameters()):
                    raise FloatingPointError("nonfinite parameters after optimizer")
                after = flat_groups(model)
                update = {
                    g: {
                        "l2": float((after[g] - before[g]).norm()),
                        "relative": float((after[g] - before[g]).norm() / before[g].norm().clamp(min=1e-30)),
                    }
                    for g in after
                }
                step += 1
                cursor += len(batch)
                supervised += n
                lr_used = optimizer.param_groups[0]["lr"]
                scheduler.step()
                unique_seen = supervised if epoch == 0 else unique_per_epoch
                step_speeds.append(n / duration)
                rec = {
                    "step": step,
                    "train_ce": float(result["ce"]),
                    "balance_loss": float(result["balance"]),
                    "combined_loss": float(result["loss"]),
                    "learning_rate": lr_used,
                    "gradient_norm_before_clip": diagnostics["gradient_norm"],
                    "expert_gradient_norms": diagnostics["expert_gradient_norms"],
                    "expert_grad_none": diagnostics["expert_grad_none"],
                    "update_magnitude_by_group": update,
                    "supervised_tokens_step": n,
                    "rows_step": len(batch),
                    "supervised_tokens_cumulative": supervised,
                    "unique_target_positions_seen": unique_seen,
                    "repeated_target_exposures": supervised - unique_seen,
                    "step_supervised_tokens_per_second": n / duration,
                    "epoch": epoch,
                    "cursor": cursor,
                    "wall_seconds": time.monotonic() - started,
                }
                if not is_control:
                    rec["router_load_by_loop"] = diagnostics["router_load"]
                    rec["routing_train"] = routing_stats(diagnostics["router_load"])
                log("metrics.jsonl", rec)
                if step in cfg["eval_steps"]:
                    t0 = time.monotonic()
                    evaluate_all(step)
                    elapsed_eval_gen += time.monotonic() - t0
                if step in cfg["checkpoint_steps"] and step != cfg["max_steps"]:
                    save_model_only(step)
            if cursor >= len(packed):
                epoch += 1
    except StopIteration:
        pass
    finally:
        handle.remove()

    if step != cfg["max_steps"]:
        raise RuntimeError(f"stopped early: {stop} at step {step}")
    save_model_only(step)
    final_state = {
        "run_id": run_id,
        "training": checkpoint_state(model, optimizer, step),
        "scheduler": scheduler.state_dict(),
        "python_rng": random.getstate(),
        "epoch": epoch,
        "cursor": cursor,
        "supervised": supervised,
    }
    torch.save(final_state, output / "checkpoint.pt")
    wall_total = time.monotonic() - started

    integrity = {"run_id": run_id, "files": {}, "all_loadable_finite": True}
    for path in sorted(output.glob("*.pt")):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        tensors_ = blob["model"] if "model" in blob else blob["training"]["model"]
        finite = all(bool(torch.isfinite(t).all()) for t in tensors_.values())
        integrity["all_loadable_finite"] &= finite
        integrity["files"][path.name] = {
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
            "finite": finite,
            "step": blob.get("step", blob.get("training", {}).get("step")),
        }
    live = state_sha256({k: v.detach().cpu() for k, v in model.state_dict().items()})
    reloaded = torch.load(output / f"model-step-{step:04d}.pt", map_location="cpu", weights_only=False)["model"]
    integrity["final_model_matches_live_state"] = state_sha256(reloaded) == live
    integrity["parameters"] = n_params
    (output / "integrity.json").write_text(json.dumps(integrity, indent=2, sort_keys=True) + "\n")

    first = eval_records[0]
    curve = {
        str(s): {
            k: {
                "ce": r[k]["ce"],
                "perplexity": r[k]["perplexity"],
                "bits_per_byte": r[k]["bits_per_byte"],
                "ce_reduction_vs_step0": 1 - r[k]["ce"] / first[k]["ce"],
            }
            for k in eval_sets
        }
        for s, r in sorted(eval_records.items())
    }
    summary = {
        "name": cfg["name"],
        "run_id": run_id,
        "parameters": n_params,
        "control": cfg.get("control"),
        "init_state_sha256": init_sha,
        "steps": step,
        "stop": stop,
        "evaluation_curve": curve,
        "routing_by_step": None
        if is_control
        else {str(s): {k: r[k]["routing"] for k in eval_sets} for s, r in sorted(eval_records.items())},
        "displacement_from_init": {str(s): r["displacement_from_init"] for s, r in sorted(eval_records.items())},
        "exposure": {
            "supervised_target_exposures": supervised,
            "unique_supervised_target_positions_per_epoch": unique_per_epoch,
            "passes_over_training_data": supervised / unique_per_epoch,
            "unique_positions_seen": supervised if epoch == 0 else unique_per_epoch,
            "repeated_exposures": supervised - (supervised if epoch == 0 else unique_per_epoch),
            "distinct_supervised_token_ids": len(target_counts),
        },
        "throughput": {
            "mean_train_step_tokens_per_s": statistics.fmean(step_speeds),
            "median_train_step_tokens_per_s": statistics.median(step_speeds),
            "end_to_end_tokens_per_s_incl_diagnostics_eval_generation": supervised / wall_total,
            "loop_wall_seconds": wall_total,
            "eval_and_generation_seconds": elapsed_eval_gen,
            "estimated_compute_usd_at_config_rate": wall_total * cfg["hourly_rate_usd"] / 3600,
        },
        "integrity": integrity,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary
