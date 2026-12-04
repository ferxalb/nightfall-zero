# ruff: noqa: E501
"""F3-B1 mixed-pool runner: continued pretraining of Foundation F1 variant E on a new pool plus replay of the F3-A pool (protocol: research/f3b1/protocol.md).

The F3-A engine is reused UNCHANGED: ``rs01`` optimizer/schedule/step runner, ``f3a.EvalSet``/``evaluate_f3``/``F3StepRunner``, ``fast`` verified loader,
``pack``. What is new: two pools sampled by the pre-registered ``f3b_mix`` plan (hash-bound), a fresh AdamW + scheduler at the start of every phase
(optimizer RESET; model weights only are restored from the F3-A checkpoint), exposure accounting in actual supervised positions, two validation sets
(the original F3-A validation set and the held-out validation families of the new snapshot) and no test split. Nothing here approves or admits data:
both snapshots must already be frozen and verified by ``fast.verified_rows`` (``load_snapshot``).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import torch

from rina.architecture.config import FoundationConfig
from rina.data.learning import fast
from rina.data.learning.packing import pack
from rina.data.learning.tokenizer import Tokenizer, digest
from rina.training import f3b_mix as mx
from rina.training.dynamics import routing_stats, state_sha256
from rina.training.engine import identity, tensors
from rina.training.f3a import AccountingMismatch, EvalSet, F3StepRunner, check_protocol, evaluate_f3
from rina.training.rs01 import flat_groups, make_optimizer, make_schedule
from rina.training.step import build, checkpoint_state

ACTION = "f3b1-continuation"
START_CE_TOLERANCE = 2e-3
LOSS_ABORT_MARGIN = 1.0
EVAL_EVERY = 100


class GateFailure(RuntimeError):
    pass


def check_arm_config(cfg: dict) -> None:
    """F3-A protocol fields (FP32, TF32 off, batch 64, AdamW betas, router lr = lr) plus the registered F3-B1 arm structure."""
    shim = {
        **cfg,
        "max_steps": 1000,
        "warmup_steps": 50,
        "router_lr": cfg["lr"],
        "eval_steps_original": [10, 20, 50, 100],
        "eval_steps_extended": [200, 1000],
    }
    check_protocol(shim)  # F3-A checks on the shared fields only (schedule fields are per phase here)
    if cfg["init"] not in ("f3a-checkpoint", "random"):
        raise ValueError("init must be f3a-checkpoint or random")
    if (cfg["init"] == "f3a-checkpoint") != bool(cfg.get("init_checkpoint_sha256")):
        raise ValueError("a checkpoint-initialised arm must bind the checkpoint SHA-256 (and only those)")
    for ph in cfg["phases"]:
        if ph["warmup"] >= ph["updates"] or not 0 < ph["peak_lr"] <= 1e-3:
            raise ValueError("invalid phase")
    if cfg["batch_size"] <= 0 or not 0 <= cfg["new_per_batch"] <= cfg["batch_size"]:
        raise ValueError("invalid batch composition")


def _pool(docs, tok, seq, seed):
    rows = [p for p in pack(docs, tok, seq, seed, 0) if p.supervised_tokens > 0]
    return rows, [p.supervised_tokens for p in rows]


def pools_supervised(snapshot_old, snapshot_new, tokenizer_dir, seq, seed) -> dict:
    """CPU preflight: actual per-row supervised counts of both pools with the unchanged tokenizer (feeds ``f3b1_design.design``)."""
    old_docs = fast.verified_rows(snapshot_old, "train")
    new_docs = fast.verified_rows(snapshot_new, "train")
    tok = fast.CachedTokenizer(Tokenizer(tokenizer_dir, snapshot_old))
    return {
        "old": _pool(old_docs, tok, seq, seed)[1], "new": _pool(new_docs, tok, seq, seed)[1],
        "old_docs": old_docs, "new_docs": new_docs,
    }  # fmt: skip


def run_arm(cfg_path, snapshot_old, snapshot_new, tokenizer_dir, output, authorization, init_checkpoint=None):
    cfg = json.loads(Path(cfg_path).read_text())
    auth = json.loads(Path(authorization).read_text())
    snapshot_old, snapshot_new, tokenizer_dir, output = (
        Path(snapshot_old),
        Path(snapshot_new),
        Path(tokenizer_dir),
        Path(output),
    )
    binding = {
        "config_sha256": digest(cfg_path), "snapshot_old": snapshot_old.name, "snapshot_new": snapshot_new.name,
        "snapshot_old_manifest_sha256": digest(snapshot_old / "manifest.json"), "snapshot_new_manifest_sha256": digest(snapshot_new / "manifest.json"),
        "tokenizer_manifest_sha256": digest(tokenizer_dir / "manifest.json"),
    }  # fmt: skip
    if not auth.get("owner") or not auth.get("signed_on") or auth.get("action") != ACTION:
        raise PermissionError("owner-signed f3b1-continuation authorization required")
    if auth["configs"].get(cfg["name"]) != binding["config_sha256"]:
        raise PermissionError("authorization does not bind this config")
    for key in (
        "snapshot_old",
        "snapshot_new",
        "snapshot_old_manifest_sha256",
        "snapshot_new_manifest_sha256",
        "tokenizer_manifest_sha256",
    ):
        if auth.get(key) != binding[key]:
            raise PermissionError(f"authorization does not bind {key}")
    check_arm_config(cfg)
    total_updates = sum(p["updates"] for p in cfg["phases"])
    if total_updates != cfg["updates"]:
        raise ValueError("phase updates do not add up to the arm updates")

    old_docs = fast.verified_rows(snapshot_old, "train")
    old_val_docs = fast.verified_rows(snapshot_old, "validation")
    new_docs = fast.verified_rows(snapshot_new, "train")
    new_val_docs = fast.verified_rows(snapshot_new, "validation")
    ids = [{d["document_id"] for d in x} for x in (old_docs, old_val_docs, new_docs, new_val_docs)]
    if any(ids[i] & ids[j] for i in range(4) for j in range(i + 1, 4)) or not old_docs or not new_docs:
        raise ValueError("document identity overlap between the F3-A and F3-B splits, or an empty pool")
    tok = fast.CachedTokenizer(Tokenizer(tokenizer_dir, snapshot_old))
    fast.domain_map([*old_docs, *old_val_docs, *new_docs, *new_val_docs])  # raises if a source maps to two domains
    seq = FoundationConfig(**cfg["model"]).train_seq_len
    new_rows, new_sup = _pool(new_docs, tok, seq, cfg["data_seed"])
    old_rows, old_sup = _pool(old_docs, tok, seq, cfg["data_seed"])
    plan_args = (
        len(new_rows),
        len(old_rows),
        total_updates,
        cfg["data_seed"],
        cfg["batch_size"],
        cfg["new_per_batch"],
        cfg.get("new_counts"),
    )
    if mx.plan_sha256(*plan_args) != cfg["plan_sha256"]:
        raise GateFailure("G4: sampling plan hash differs from the registered one (pools changed?)")
    expected = mx.account(mx.plan(*plan_args), new_sup, old_sup, prior_lineage_exposures=cfg["prior_lineage_exposures"])
    for key in ("supervised_exposures_new", "supervised_exposures_old"):
        if cfg["expected_exposure"][key] != expected[key]:
            raise AccountingMismatch(f"G5: registered {key} differs from the plan on these pools")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8 for deterministic CUDA matmul")
    torch.use_deterministic_algorithms(True)
    random.seed(cfg["init_seed"])
    model_cfg = FoundationConfig(**cfg["model"])
    model, _ = build(model_cfg, device=cfg["device"], seed=cfg["init_seed"])
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != cfg["target_parameters"]:
        raise ValueError(f"F1 parameter count must be exactly {cfg['target_parameters']}, got {n_params}")
    ckpt_before = None
    if cfg["init"] == "f3a-checkpoint":
        ckpt_before = digest(init_checkpoint)
        if ckpt_before != cfg["init_checkpoint_sha256"]:
            raise PermissionError("G0: checkpoint SHA-256 differs from the F3-A record")
        blob = torch.load(init_checkpoint, map_location="cpu", weights_only=False)  # hash-verified own file
        if blob["training"]["architecture"] != model_cfg.architecture_dict():
            raise ValueError("checkpoint architecture differs from the config")
        model.load_state_dict(
            blob["training"]["model"]
        )  # weights only: optimizer, scheduler, RNG and cursor are NOT restored
        del blob
    init_sha = state_sha256({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    run_id = identity(
        {"binding": binding, "config": cfg, "init_state_sha256": init_sha, "torch": str(torch.__version__)}
    )
    output.mkdir(parents=True, exist_ok=False)

    eval_sets = {
        "f3a_validation": EvalSet("f3a_validation", list(pack(old_val_docs, tok, seq)), tok, old_val_docs, fast.domain_map(old_val_docs), cfg["device"]),
        "f3b_validation": EvalSet("f3b_validation", list(pack(new_val_docs, tok, seq)), tok, new_val_docs, fast.domain_map(new_val_docs), cfg["device"]),
    }  # fmt: skip
    (output / "manifest.json").write_text(
        json.dumps({
            "run_id": run_id, "binding": binding, "config": cfg, "authorization_plans": auth.get("plans"), "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda), "modal_region": os.environ.get("MODAL_REGION"), "parameters": n_params, "init_state_sha256": init_sha,
            "init_checkpoint_sha256": ckpt_before, "plan_sha256": cfg["plan_sha256"], "expected_exposure": expected,
            "pools": {"old_rows": len(old_rows), "new_rows": len(new_rows), "old_supervised": sum(old_sup), "new_supervised": sum(new_sup)},
            "isolation": {"test_split_read": False, "document_id_overlap": 0, "pool_disjointness_sha256": cfg.get("pool_disjointness_sha256")},
            "evaluation_sets": {k: v.summary() for k, v in eval_sets.items()},
        }, indent=2, allow_nan=False) + "\n"
    )  # fmt: skip

    def log(name, data):
        with (output / name).open("a") as stream:
            stream.write(json.dumps(data, allow_nan=False) + "\n")

    eval_points: dict = {}

    def evaluate_step(step):
        record = {}
        for name, es in eval_sets.items():
            m = evaluate_f3(model, es, cfg["batch_size"])
            m["routing"] = routing_stats(m["router_load"])
            record[name] = m
        eval_points[step] = record
        log("metrics.jsonl", {"step": step, "evaluation": record})
        return record

    start = evaluate_step(0)
    start_ce = start["f3a_validation"]["ce"]
    if cfg["init"] == "f3a-checkpoint" and abs(start_ce - cfg["recorded_f3a_final_ce"]) > START_CE_TOLERANCE:
        raise GateFailure(
            f"G1: start CE {start_ce:.6f} does not reproduce the F3-A final CE {cfg['recorded_f3a_final_ce']:.6f}"
        )
    init_groups = flat_groups(model)
    plan_iter = mx.plan(*plan_args)
    step = supervised = exp_new = exp_old = 0
    seen_new: set[int] = set()
    seen_old: set[int] = set()
    started, records, stop = time.monotonic(), [], "step_limit"
    scheduler = None
    for phase_index, ph in enumerate(cfg["phases"]):
        pcfg = {
            **cfg,
            "lr": ph["peak_lr"],
            "router_lr": ph["peak_lr"],
            "warmup_steps": ph["warmup"],
            "max_steps": ph["updates"],
            "min_lr_ratio": ph["min_lr_ratio"],
        }
        optimizer = make_optimizer(model, pcfg)  # fresh AdamW state at every phase start (reset policy)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, make_schedule(pcfg))
        runner = F3StepRunner(model, optimizer, pcfg, cfg["device"], decomposition_steps=(), is_f1=True, diag_until=cfg["router_diag_until"], diag_every=cfg["router_diag_every"])  # fmt: skip
        try:
            for local in range(1, ph["updates"] + 1):
                wall = time.monotonic() - started
                if wall >= cfg["max_seconds"] or wall * cfg["hourly_rate_usd"] / 3600 >= cfg["max_cost_usd"]:
                    stop = "time_or_estimated_cost_limit"
                    raise StopIteration
                a, b = next(plan_iter)
                batch = [new_rows[i] for i in a] + [old_rows[j] for j in b]
                n = sum(p.supervised_tokens for p in batch)
                rec = runner.run_step(local, tensors(batch, cfg["device"]))
                step += 1
                scheduler.step()
                supervised += n
                exp_new += sum(new_sup[i] for i in a)
                exp_old += sum(old_sup[j] for j in b)
                seen_new.update(a)
                seen_old.update(b)
                rec.update({
                    "step": step, "phase": phase_index, "phase_step": local, "supervised_tokens_cumulative": supervised,
                    "supervised_exposures_new": exp_new, "supervised_exposures_old": exp_old, "new_rows_in_batch": len(a), "old_rows_in_batch": len(b),
                    "wall_seconds": time.monotonic() - started,
                })  # fmt: skip
                records.append(rec)
                log("metrics.jsonl", rec)
                if not math.isfinite(rec["train_ce"]) or (
                    local > ph["warmup"]
                    and rec["train_ce"] > start_ce + LOSS_ABORT_MARGIN
                    and cfg["init"] == "f3a-checkpoint"
                ):
                    stop = "abort_G6"
                    raise StopIteration
                if step % EVAL_EVERY == 0 or step == total_updates:
                    evaluate_step(step)
        except StopIteration:
            pass
        finally:
            runner.close()
        if stop != "step_limit":
            break
    if step != total_updates:
        raise GateFailure(f"stopped early: {stop} at step {step}")
    wall_total = time.monotonic() - started
    uniq_new = sum(new_sup[i] for i in seen_new)
    uniq_old = sum(old_sup[j] for j in seen_old)
    accounting_ok = (exp_new, exp_old, uniq_new, uniq_old) == (expected["supervised_exposures_new"], expected["supervised_exposures_old"], expected["unique_new_positions_seen"], expected["unique_old_positions_seen"])  # fmt: skip

    torch.save(
        {
            "run_id": run_id,
            "training": checkpoint_state(model, optimizer, step),
            "scheduler": scheduler.state_dict(),
            "python_rng": random.getstate(),
            "epoch": 0,
            "cursor": step,
            "supervised": supervised,
        },
        output / "checkpoint.pt",
    )
    live = state_sha256({k: v.detach().cpu() for k, v in model.state_dict().items()})
    blob = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=False)
    finite = all(bool(torch.isfinite(t).all()) for t in blob["training"]["model"].values())
    integrity = {
        "run_id": run_id, "arm": cfg["arm"], "seed": cfg["init_seed"], "snapshot_old": binding["snapshot_old"], "snapshot_new": binding["snapshot_new"],
        "tokenizer_manifest_sha256": binding["tokenizer_manifest_sha256"], "config_sha256": binding["config_sha256"],
        "init_checkpoint_sha256": ckpt_before, "plan_sha256": cfg["plan_sha256"],
        "files": {"checkpoint.pt": {"sha256": digest(output / "checkpoint.pt"), "bytes": (output / "checkpoint.pt").stat().st_size, "finite": finite, "step": step}},
        "all_loadable_finite": finite, "final_model_matches_live_state": state_sha256(blob["training"]["model"]) == live, "parameters": n_params,
    }  # fmt: skip
    del blob
    (output / "integrity.json").write_text(json.dumps(integrity, indent=2, sort_keys=True, allow_nan=False) + "\n")
    ckpt_after = digest(init_checkpoint) if init_checkpoint else None
    if ckpt_after != ckpt_before:
        raise PermissionError("G9: the F3-A checkpoint changed during the run")
    final = eval_points[step]
    displacement = {g: float((flat_groups(model)[g] - init_groups[g]).norm()) for g in init_groups}
    summary = {
        "name": cfg["name"], "arm": cfg["arm"], "run_id": run_id, "seed": cfg["init_seed"], "steps": step, "stop": stop, "init": cfg["init"],
        "phases": cfg["phases"], "start": {k: start[k]["ce"] for k in eval_sets}, "final": {k: final[k]["ce"] for k in eval_sets},
        "final_by_domain": {k: {d: v["ce"] for d, v in final[k]["by_domain"].items()} for k in eval_sets},
        "curve": {str(s): {k: r[k]["ce"] for k in eval_sets} for s, r in sorted(eval_points.items())},
        "displacement_from_run_start_l2": displacement,
        "exposure": {
            "supervised_exposures_new": exp_new, "supervised_exposures_old": exp_old, "supervised_exposures_total": exp_new + exp_old,
            "unique_new_positions_seen": uniq_new, "unique_old_positions_seen": uniq_old, "passes_over_new_pool": exp_new / sum(new_sup),
            "lineage_cumulative_exposures": cfg["prior_lineage_exposures"] + supervised, "matches_plan_accounting": accounting_ok,
            "unique_admitted_corpus_positions": sum(old_sup) + sum(new_sup),
        },  # fmt: skip
        "loop_wall_seconds": wall_total, "estimated_compute_usd_at_config_rate": wall_total * cfg["hourly_rate_usd"] / 3600,
        "integrity": integrity, "corpus_eligible": False,
    }  # fmt: skip
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (output / "status.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "arm": cfg["arm"],
                "checkpoint_sha256": integrity["files"]["checkpoint.pt"]["sha256"],
                "steps": step,
                "accounting_ok": accounting_ok,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return summary
