# ruff: noqa: E501
"""F3-A runner: Foundation F1 (variant E) pretraining on the frozen multidomain snapshot (owner-authorized, bounded).

``rs01`` (optimizer groups, schedule, instrumented step, ESA-100 definitions), ``engine``, ``step`` and ``dynamics`` are
imported UNCHANGED. Differences from the RS01 arm runner, all recorded in research/f3a/protocol-amendment.md:

* authorization action ``f3a-f1``; F1 only (controls are deferred); router lr = global lr (the F1 reference, not RS01);
* the verified loader without the quadratic duplicate audit and a memoising tokenizer (``rina.data.learning.fast``);
* a per-domain evaluator (CE, perplexity, bits/byte, supervised targets, target bytes) on the fixed validation pack and on
  a fixed stratified 16-document TRAIN probe (4 documents per domain); the full-train evaluation of RS01 is not used;
* per-loop router diagnostics (an extra no-grad forward) at updates 1..100 and every 10th update after, as registered;
* original ESA-100 schedule (0, 10, 20, 50, 100) reported unchanged; later points (200..1000) are additional;
* the TEST split is never loaded; no model selection happens (the final update is the only checkpoint).
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from rina.architecture.config import FoundationConfig
from rina.architecture.foundation import target_mask
from rina.data.learning import fast
from rina.data.learning.packing import pack
from rina.data.learning.tokenizer import Tokenizer, digest
from rina.training import rs01
from rina.training.dynamics import routing_stats, state_sha256
from rina.training.engine import identity, tensors
from rina.training.rs01 import StepRunner, esa100, flat_groups, make_optimizer, make_schedule, ratio
from rina.training.rs01_controls import init_statistics
from rina.training.step import build, checkpoint_state

ACTION = "f3a-f1"
ORIGINAL_STEPS = (0, 10, 20, 50, 100)
_CACHE: dict = {}


class AccountingMismatch(RuntimeError):
    pass


def _cached(key, make):
    if key not in _CACHE:
        _CACHE[key] = make()
    return _CACHE[key]


# ----------------------------------------------------------------------------------------------------------------
# Per-domain evaluator
# ----------------------------------------------------------------------------------------------------------------
class EvalSet:
    """A fixed pack plus its exact per-domain target attribution (targets and UTF-8 bytes), computed once."""

    def __init__(self, name, batches, tokenizer, documents, domains, device):
        self.name, self.batches, self.device = name, batches, device
        self.domain_names = sorted(set(domains.values()))
        index = {d: i for i, d in enumerate(self.domain_names)}
        by_id = {d["document_id"]: d for d in documents}
        self.targets = Counter()
        self.bytes = Counter()
        self.rows_domain = []  # per row: LongTensor [T] (domain index of the target at position t, -1 if unsupervised)
        for p in batches:
            positions, nbytes = fast.row_targets(p, tokenizer, by_id, domains)
            row = [index[x] if x is not None else -1 for x in positions] + [-1]
            self.rows_domain.append(torch.tensor(row, dtype=torch.long))
            self.targets.update(x for x in positions if x is not None)
            self.bytes.update(nbytes)
        if sum(self.bytes.values()) != sum(p.target_bytes for p in batches):
            raise AccountingMismatch(f"{name}: per-domain target bytes do not add up to the packed target bytes")
        if sum(self.targets.values()) != sum(p.supervised_tokens for p in batches):
            raise AccountingMismatch(f"{name}: per-domain targets do not add up to the supervised positions")

    def summary(self):
        return {
            "rows": len(self.batches),
            "supervised_targets": sum(self.targets.values()),
            "target_bytes": sum(self.bytes.values()),
            "by_domain": {d: {"targets": self.targets[d], "target_bytes": self.bytes[d]} for d in self.domain_names},
        }


@torch.no_grad()
def evaluate_f3(model, eval_set, batch_size):
    """Validation-style evaluation with exact per-domain attribution. ``ce`` = summed NLL / supervised targets (same
    objective as ``foundation_loss``); bits/byte uses the packed target bytes. Leaves the model in train mode."""
    model.eval()
    device = eval_set.device
    domains = len(eval_set.domain_names)
    nll = torch.zeros(domains, dtype=torch.float64, device=device)
    loads, valid_count = None, 0
    for offset in range(0, len(eval_set.batches), batch_size):
        batch = eval_set.batches[offset : offset + batch_size]
        ids, valid, reset = tensors(batch, device)
        logits, _, balance, load = model(ids, valid=valid, reset=reset)
        mask = target_mask(ids, valid, reset)
        targets = torch.full_like(ids, -100)
        targets[:, :-1] = torch.where(mask, ids[:, 1:], -100)
        losses = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100, reduction="none"
        ).double()
        dom = torch.stack(eval_set.rows_domain[offset : offset + batch_size]).to(device).reshape(-1)
        if not torch.equal(dom >= 0, targets.reshape(-1) != -100):
            raise AccountingMismatch("domain attribution differs from the supervised positions of target_mask")
        for d in range(domains):
            nll[d] += (losses * (dom == d)).sum()
        nv = int(valid.sum())
        loads = load * nv if loads is None else loads + load * nv
        valid_count += nv
    model.train()
    nll_by = nll.tolist()
    total_nll, total_targets = sum(nll_by), sum(eval_set.targets.values())
    total_bytes = sum(eval_set.bytes.values())
    ce = total_nll / total_targets
    if not math.isfinite(ce):
        raise FloatingPointError("nonfinite evaluation CE")
    by_domain = {}
    for i, name in enumerate(eval_set.domain_names):
        n, b = eval_set.targets[name], eval_set.bytes[name]
        by_domain[name] = {
            "ce": nll_by[i] / n,
            "perplexity": math.exp(min(nll_by[i] / n, 700)),
            "bits_per_byte": nll_by[i] / (math.log(2) * b),
            "supervised_tokens": n,
            "target_bytes": b,
        }
    return {
        "ce": ce,
        "perplexity": math.exp(min(ce, 700)),
        "bits_per_byte": total_nll / (math.log(2) * total_bytes),
        "supervised_tokens": total_targets,
        "target_bytes": total_bytes,
        "by_domain": by_domain,
        "router_load": (loads / valid_count).tolist(),
    }


# ----------------------------------------------------------------------------------------------------------------
# Step runner with the registered diagnostic cadence
# ----------------------------------------------------------------------------------------------------------------
class F3StepRunner(StepRunner):
    """``StepRunner`` with the per-loop router diagnostics only at updates 1..``diag_until`` and every ``diag_every``-th
    update after (protocol section 5). Gradient statistics, plasticity and the optimizer step are unchanged every update."""

    def __init__(self, *args, diag_until=100, diag_every=10, **kwargs):
        super().__init__(*args, **kwargs)
        self.diag_until, self.diag_every = diag_until, diag_every

    def run_step(self, step_number, mb):
        run = step_number <= self.diag_until or step_number % self.diag_every == 0
        original = rs01.router_forward_diagnostics
        if not run:
            rs01.router_forward_diagnostics = lambda model, batch: None
        try:
            return super().run_step(step_number, mb)
        finally:
            rs01.router_forward_diagnostics = original


# ----------------------------------------------------------------------------------------------------------------
# Arm runner
# ----------------------------------------------------------------------------------------------------------------
def check_protocol(cfg):
    if cfg["accumulation"] != 1 or cfg["precision"] != "fp32" or cfg["tf32"] or cfg["device"] not in ("cuda", "cpu"):
        raise ValueError("F3-A protocol is accumulation=1, FP32, TF32 disabled, cuda")
    if cfg["kind"] != "f1" or cfg["variant"] != "E" or cfg["router_lr"] != cfg["lr"]:
        raise ValueError("F3-A runs Foundation F1 variant E with router lr equal to the global lr")
    all_steps = [*cfg["eval_steps_original"], *cfg["eval_steps_extended"]]
    if cfg["warmup_steps"] >= cfg["max_steps"] or cfg["max_steps"] != max(all_steps):
        raise ValueError("inconsistent schedule/eval steps")
    if tuple(cfg["eval_steps_original"]) != ORIGINAL_STEPS[1:] or len(set(all_steps)) != len(all_steps):
        raise ValueError("the original ESA-100 schedule (0, 10, 20, 50, 100) must be kept unchanged")


def run_f3a_arm(config_path, snapshot, tokenizer_dir, output, authorization, expected_accounting=None):
    cfg = json.loads(Path(config_path).read_text())
    auth = json.loads(Path(authorization).read_text())
    snapshot, tokenizer_dir, output = Path(snapshot), Path(tokenizer_dir), Path(output)
    binding = {
        "config_sha256": digest(config_path),
        "snapshot": snapshot.name,
        "snapshot_manifest_sha256": digest(snapshot / "manifest.json"),
        "tokenizer_manifest_sha256": digest(tokenizer_dir / "manifest.json"),
    }
    if not auth.get("owner") or not auth.get("signed_on") or auth.get("action") != ACTION:
        raise PermissionError("owner-signed f3a-f1 authorization required")
    if auth["configs"].get(cfg["name"]) != binding["config_sha256"]:
        raise PermissionError("authorization does not bind this config")
    for key in ("snapshot", "snapshot_manifest_sha256", "tokenizer_manifest_sha256"):
        if auth.get(key) != binding[key]:
            raise PermissionError(f"authorization does not bind {key}")
    check_protocol(cfg)

    train_docs = _cached(("rows", str(snapshot), "train"), lambda: fast.verified_rows(snapshot, "train"))
    validation_docs = _cached(("rows", str(snapshot), "validation"), lambda: fast.verified_rows(snapshot, "validation"))
    if {r["document_id"] for r in train_docs} & {r["document_id"] for r in validation_docs} or not train_docs:
        raise ValueError("train/validation isolation violated or empty split")
    tok = _cached(("tok", str(tokenizer_dir)), lambda: fast.CachedTokenizer(Tokenizer(tokenizer_dir, snapshot)))
    if tok.manifest["snapshot_manifest_sha256"] != binding["snapshot_manifest_sha256"]:
        raise ValueError("snapshot manifest changed after tokenizer fit")
    domains = fast.domain_map([*train_docs, *validation_docs])
    token_counts, target_counts, unique_per_epoch = Counter(), Counter(), 0
    for document in train_docs:
        ids = tok.encode(document["text"])
        token_counts.update(ids)
        target_counts.update(ids[1:])
        unique_per_epoch += max(0, len(ids) - 1)
    if expected_accounting and expected_accounting["unique_supervised_positions_per_epoch"] != unique_per_epoch:
        raise AccountingMismatch("unique supervised positions differ from the preflight accounting")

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
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != cfg["target_parameters"]:
        raise ValueError(f"F1 parameter count must be exactly {cfg['target_parameters']}, got {n_params}")

    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, make_schedule(cfg))
    here = Path(__file__).parent
    run_id = identity(
        {
            "binding": binding,
            "config": cfg,
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "source": {
                n: digest(here / n)
                for n in ("engine.py", "step.py", "dynamics.py", "rs01.py", "rs01_controls.py", "f3a.py")
            },
            "data_source": {
                n: digest(here.parent / "data/learning" / n) for n in ("packing.py", "tokenizer.py", "fast.py")
            },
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
    validation_pack = list(pack(validation_docs, tok, seq))
    probe_docs = fast.probe_documents(train_docs, cfg["subset_seed"])
    probe_pack = list(pack(probe_docs, tok, seq, cfg["subset_seed"], 0))
    eval_sets = {
        "validation": EvalSet("validation", validation_pack, tok, validation_docs, domains, cfg["device"]),
        "train_subset16": EvalSet("train_subset16", probe_pack, tok, probe_docs, domains, cfg["device"]),
    }
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "binding": binding,
                "config": cfg,
                "authorization_plans": auth.get("plans"),
                "torch": str(torch.__version__),
                "cuda": str(torch.version.cuda),
                "modal_region": os.environ.get("MODAL_REGION"),
                "parameters": n_params,
                "determinism": determinism,
                "init_state_sha256": init_sha,
                "data_order_sha256": data_order_sha,
                "isolation": {
                    "train_documents": len(train_docs),
                    "validation_documents": len(validation_docs),
                    "id_overlap": 0,
                    "test_split_read": False,
                    "near_duplicate_audit": fast.NEAR_DUPLICATE_AUDIT,
                },
                "exposure_basis": {
                    "unique_supervised_target_positions_per_epoch": unique_per_epoch,
                    "distinct_supervised_token_ids": len(target_counts),
                    "distinct_token_ids": len(token_counts),
                    "train_rows_epoch0": len(first_epoch),
                },
                "evaluation_sets": {k: v.summary() for k, v in eval_sets.items()},
                "probe_documents": [d["document_id"] for d in probe_docs],
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )

    def log(name, data):
        with (output / name).open("a") as stream:
            stream.write(json.dumps(data, allow_nan=False) + "\n")

    first_mb = tensors(first_epoch[: cfg["batch_size"]], cfg["device"])
    stats = init_statistics(model, first_mb, cfg["balance_coef"], cfg["loss_impl"])
    validation_ce0 = evaluate_f3(model, eval_sets["validation"], cfg["batch_size"])["ce"]
    init_report = {"name": cfg["name"], "init_state_sha256": init_sha, "validation_ce": validation_ce0, **stats}
    (output / "init_report.json").write_text(json.dumps(init_report, indent=2, allow_nan=False) + "\n")

    eval_points: dict = {}
    original_steps, extended_steps = tuple(cfg["eval_steps_original"]), tuple(cfg["eval_steps_extended"])

    def displacement():
        now = flat_groups(model)
        return {
            g: {
                "l2_from_init": float((now[g] - runner.init_groups[g]).norm()),
                "relative_to_init_norm": ratio(
                    float((now[g] - runner.init_groups[g]).norm()), float(runner.init_groups[g].norm())
                ),
            }
            for g in now
        }

    def evaluate_step(step, schedule_name):
        record = {"schedule": schedule_name}
        for name, eval_set in eval_sets.items():
            m = evaluate_f3(model, eval_set, cfg["batch_size"])
            m["routing"] = routing_stats(m["router_load"])
            record[name] = m
        record["displacement_from_init"] = displacement()
        eval_points[step] = record
        log("metrics.jsonl", {"step": step, "evaluation": record})

    runner = F3StepRunner(
        model, optimizer, cfg, cfg["device"], decomposition_steps=(), is_f1=True,
        diag_until=cfg["router_diag_until"], diag_every=cfg["router_diag_every"],
    )  # fmt: skip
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
                        "rows_in_batch": len(batch),
                        "wall_seconds": time.monotonic() - started,
                    }
                )
                records.append(rec)
                log("metrics.jsonl", rec)
                if step in original_steps or step in extended_steps:
                    t0 = time.monotonic()
                    evaluate_step(step, "original" if step in original_steps else "extended")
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

    if expected_accounting and expected_accounting["supervised_target_exposures"] != supervised:
        accounting_ok = False
    else:
        accounting_ok = True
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

    def point(record):
        return {
            k: {m: v[m] for m in ("ce", "perplexity", "bits_per_byte", "by_domain", "routing")}
            for k, v in record.items()
            if k in eval_sets
        }

    curve = {s: {k: r[k]["ce"] for k in eval_sets} for s, r in sorted(eval_points.items())}
    flags = [(r["step"], i) for r in records for i, st in enumerate(r["routing_train"]) if st["collapse_flag"]]
    later = {s: r for s, r in eval_points.items() if s in extended_steps}
    last50 = [r["train_ce"] for r in records[-50:]]
    summary = {
        "name": cfg["name"],
        "run_id": run_id,
        "parameters": n_params,
        "seed": cfg["init_seed"],
        "init_state_sha256": init_sha,
        "data_order_sha256": data_order_sha,
        "init_report": init_report,
        "steps": step,
        "stop": stop,
        "evaluation_points": {str(s): point(r) | {"schedule": r["schedule"]} for s, r in sorted(eval_points.items())},
        "final_displacement_from_init": eval_points[step]["displacement_from_init"],
        "train_ce_last50_updates_mean": statistics.fmean(last50),
        "exposure": {
            "supervised_target_exposures": supervised,
            "unique_supervised_target_positions_per_epoch": unique_per_epoch,
            "unique_supervised_exposures": min(supervised, unique_per_epoch),
            "repeated_supervised_exposures": max(0, supervised - unique_per_epoch),
            "passes_over_training_data": supervised / unique_per_epoch,
            "epoch_index_at_end": epoch,
            "cursor_rows_at_end": cursor,
            "matches_preflight_accounting": accounting_ok,
        },
        "throughput": {
            "core_train_step_tokens_per_s_mean": statistics.fmean(core_speeds),
            "core_train_step_tokens_per_s_median": statistics.median(core_speeds),
            "end_to_end_supervised_tokens_per_s": supervised / wall_total,
            "loop_wall_seconds": wall_total,
            "evaluation_seconds": eval_seconds,
            "diagnostic_seconds_outside_step": diag_seconds_total,
            "estimated_compute_usd_at_config_rate": wall_total * cfg["hourly_rate_usd"] / 3600,
            "note": "core = timed step minus in-step gradient statistics; end-to-end = supervised targets / loop wall "
            "(includes diagnostics and evaluation, excludes setup)",
        },
        "routing_train_collapse_loop_steps": len(flags),
        "routing_eval_collapse_indicators_later_points": sum(
            1 for r in later.values() for k in eval_sets for st in r[k]["routing"] if st["collapse_flag"]
        ),
        "esa100_original_schedule": esa100(
            curve,
            {s: {k: r[k]["routing"] for k in eval_sets} for s, r in eval_points.items() if s in ORIGINAL_STEPS},
            integrity["all_loadable_finite"],
            [r["expert_grad_none"] for r in records],
            steps=ORIGINAL_STEPS,
        ),
        "integrity": integrity,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return summary
