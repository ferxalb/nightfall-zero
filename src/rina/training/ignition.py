"""Restore the no-growth F4-02 parent, retaining its AdamW moments."""

import math

import torch

from rina.architecture.topology import topology_digest
from rina.training.fi import file_sha256
from rina.training.h1 import make_opt
from rina.training.step import restore_checkpoint


def restore_parent(path, model, cfg, *, sha256, topology_sha256, validation_ce):
    if file_sha256(path) != sha256:
        raise ValueError("parent checkpoint sha256 mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    topology = state["topology"]
    if state["topology_digest"] != topology_sha256 or topology_digest(topology) != topology_sha256:
        raise ValueError("parent topology mismatch")
    params = list(model.named_parameters())
    if state["trainable_names"] != [name for name, _ in params]:
        raise ValueError("parent optimizer parameter order does not match the Foundation")
    if len(state["optimizer"]["param_groups"]) != 1:
        raise ValueError("unexpected parent optimizer groups")
    group = state["optimizer"]["param_groups"][0]
    for name in ("betas", "eps", "weight_decay"):
        expected = tuple(cfg[name]) if name == "betas" else cfg[name]
        if group[name] != expected:
            raise ValueError(f"parent AdamW {name} mismatch")
    if group.get("amsgrad") or group.get("maximize") or group.get("fused") or group.get("foreach"):
        raise ValueError("parent AdamW options mismatch")
    for key, (_, param) in zip(group["params"], params, strict=True):
        moments = state["optimizer"]["state"].get(key)
        if moments is None:
            raise ValueError("parent AdamW moments are missing")
        for name in ("exp_avg", "exp_avg_sq"):
            value = moments[name]
            if value.shape != param.shape or value.dtype != param.dtype or not torch.isfinite(value).all():
                raise ValueError("parent AdamW moments are invalid")
        count = float(moments["step"])
        if not math.isfinite(count) or not 0 < count <= state["step"] or count != int(count):
            raise ValueError("parent AdamW step count is invalid")
    optimizer = make_opt([param for _, param in params], cfg, cfg["lr"])
    step = restore_checkpoint(model, optimizer, state)
    for g in optimizer.param_groups:
        g["lr"] = cfg["lr"]
        g["initial_lr"] = cfg["lr"]
    return optimizer, {
        "sha256": sha256,
        "topology_sha256": topology_sha256,
        "step": step,
        "validation_ce": validation_ce,
        "historical_supervised_exposures": 53_645_471,
        "optimizer": "restored_adamw_moments_and_step_counts",
        "schedule": "new warmup and cosine for the new full-corpus stream; F4-02 did not store its scheduler",
    }


def paired_diagnostics(parent, candidate, snapshot, tokenizer_dir, output, cfg, persist, *, new_tokens=64):
    checkpoints = (("before", parent), ("after", candidate))
    return checkpoint_diagnostics(checkpoints, snapshot, tokenizer_dir, output, cfg, persist, new_tokens=new_tokens)


@torch.no_grad()
def checkpoint_diagnostics(checkpoints, snapshot, tokenizer_dir, output, cfg, persist, *, new_tokens):
    """Keep raw validation continuations and their references on the private volume."""
    import json

    from rina.architecture.foundation import Foundation
    from rina.data.learning import fast
    from rina.data.learning.packing import pack
    from rina.data.learning.tokenizer import Tokenizer
    from rina.training.f3_eval import RowDomains, context_ce, generation_prompts, generation_study
    from rina.training.f3a import EvalSet
    from rina.training.fi import validate_config

    device = cfg["device"]
    tok = Tokenizer(tokenizer_dir, snapshot)
    docs = fast.verified_rows(snapshot, "validation")
    domains = fast.domain_map(docs)
    prompts = generation_prompts(docs, tok, domains, new_tokens=new_tokens)
    batches = list(pack(docs, tok, cfg["seq_len"]))[:128]
    # EvalSet requires a matching complete document set for its byte accounting.
    full_set = EvalSet("validation", list(pack(docs, tok, cfg["seq_len"])), tok, docs, domains, device)
    rows = RowDomains(full_set)
    rows.rows = rows.rows[: len(batches)]
    for role, path in checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = Foundation(validate_config(cfg)).to(device).eval()
        model.load_state_dict(state["model"], strict=True)
        short = context_ce(model, batches, rows, device, 32).summary(rows.names)
        long = context_ce(model, batches, rows, device, 512).summary(rows.names)
        raw = {
            "checkpoint_sha256": file_sha256(path),
            "generation_tokens": new_tokens,
            "context_32": short,
            "context_512": long,
            "items": [],
        }
        private = output / f"diagnostics-{role}.private.json"
        for prompt in prompts:
            row = generation_study(model, [prompt], tok, device, new_tokens=new_tokens)["items"][0]
            row["reference_continuation"] = tok.decode(prompt["reference_ids"])
            raw["items"].append(row)
            private.write_text(json.dumps(raw, indent=1) + "\n")
            persist()
        samples = raw["items"]
        public = {k: v for k, v in raw.items() if k != "items"}
        public["generations"] = {
            "count": len(samples),
            "mean_distinct_bigrams": sum(r["distinct_bigram_fraction"] for r in samples) / max(len(samples), 1),
            "max_identical_token_run": max((r["max_identical_token_run"] for r in samples), default=0),
        }
        (output / f"diagnostics-{role}.json").write_text(json.dumps(public, indent=1) + "\n")
        persist()
