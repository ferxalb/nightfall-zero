"""Restore the selected parent and assemble the pinned full-window streams."""

import hashlib
import json
import random
from collections import Counter

import torch

from rina.data.learning.fast import verified_rows
from rina.data.learning.packing import Packed
from rina.training.fi import file_sha256
from rina.training.h1 import make_opt
from rina.training.step import restore_checkpoint


def restore_ignition_parent(path, model, cfg, *, digest, validation_ce):
    if file_sha256(path) != digest:
        raise ValueError("IGNITION-01 checkpoint hash mismatch")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    state = blob["training"]
    if blob["step"] != 1632 or state["step"] != 1632 or blob["supervised"] != 53_276_800:
        raise ValueError("unexpected parent counters")
    optimizer = make_opt(list(model.parameters()), cfg, cfg["lr"])
    restore_checkpoint(model, optimizer, state)
    random.setstate(blob["python_rng"])
    for group in optimizer.param_groups:
        group["lr"] = cfg["lr"]
        group["initial_lr"] = cfg["lr"]
    return optimizer, {
        "sha256": digest,
        "step": 1632,
        "validation_ce": validation_ce,
        "historical_supervised_exposures": 106_922_271,
        "optimizer": "restored_adamw_and_rng",
        "schedule": "shared new warmup and cosine",
    }


def matched_streams(v1, a1, tokenizer, schedule, spec):
    raw = json.dumps(schedule, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    if hashlib.sha256(raw).hexdigest() != spec["paired_window_schedule_sha256"]:
        raise ValueError("window schedule hash differs from authorization")
    old = {r["document_id"]: r for r in verified_rows(v1, "train")}
    union = {r["document_id"]: r for r in verified_rows(a1, "train")}
    if any(union.get(key) != row for key, row in old.items()):
        raise ValueError("A1 changed v1 train rows")
    sequence = spec["sequence_length"]
    stride = sequence - 1
    groups = ([], [])
    seen = (set(), set())
    domains, sources = Counter(), (Counter(), Counter())
    fresh = Counter()

    def window(ref, arm):
        document, offset = ref
        row = (old if arm == 0 else union)[document]
        if not isinstance(offset, int) or offset < 0 or offset % stride or tuple(ref) in seen[arm]:
            raise ValueError("invalid or repeated window")
        seen[arm].add(tuple(ref))
        encoded = tokenizer.encode(row["text"])
        ids = encoded[offset : offset + sequence]
        if len(ids) != sequence or tokenizer.pad_id in ids or tokenizer.sp.unk_id() in ids:
            raise ValueError("invalid tokens in window")
        sources[arm][row["source_id"]] += 1
        return Packed(ids, [True] * sequence, [True] + [False] * stride, [], 0), row["domain"]

    for left, right in schedule:
        control, domain = window(left, 0)
        candidate, candidate_domain = window(right, 1)
        if domain != candidate_domain or (left != right and right[0] in old):
            raise ValueError("candidate slot must reuse the control or replace it with same-domain A1")
        domains[domain] += stride
        if left != right:
            fresh[domain] += 1
        groups[0].append(control)
        groups[1].append(candidate)

    if (
        len(schedule) * stride != spec["supervised_positions_per_arm"]
        or dict(domains) != spec["per_arm_supervised_positions_by_domain"]
        or dict(fresh) != spec["candidate_fresh_rows_by_domain"]
        or sum(fresh.values()) * 2 != len(schedule)
        or dict(zip(("control", "candidate"), map(dict, sources), strict=True)) != spec["windows_by_arm_and_source"]
    ):
        raise ValueError("matched stream violates the registered exposure or composition")
    return groups
