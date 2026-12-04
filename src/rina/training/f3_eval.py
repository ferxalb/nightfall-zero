# ruff: noqa: E501
"""F3 Genesis capability evaluation (pre-registered in research/f3b/eval-protocol.md). INFERENCE ONLY.

Loads a finished F3-A checkpoint, never builds an optimizer, never calls backward, and hashes the weights before and after
(`weights_unchanged`). Reads the validation split only (through ``fast.verified_rows``, the F3-A loader; the test split's rows are
filtered out and never packed, tokenized or evaluated). Prompts, perturbed windows, reset copies and ablated model copies exist
only in memory and in result files; nothing here writes to a corpus, snapshot or ``data/`` directory.

Six measurements, each returning JSON-native values:
  generation    greedy, reproducible, incremental (recurrent state) decoding on validation-derived prompts
  contexts      CE at identical target positions with only the last L in {8, 32, 128, 512} tokens visible
  resets        state reset at a fixed row position vs intact, CE by distance since the reset (+ equivalence to truncation)
  ablation      plastic residual zeroed / shuffled across experts at inference, on copies of the model
  routing       per loop x domain x token category expert statistics (permutation-invariant summaries only)
  latency       prefill and decode latency, tokens/s, recurrent-state bytes
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from rina.architecture.config import FoundationConfig
from rina.architecture.foundation import Foundation
from rina.training.dynamics import state_sha256

EVAL_ID = "f3-genesis-eval-v1"
CONTEXTS = (8, 32, 128, 512)
TARGET_POSITIONS = tuple(range(255, 511, 17))  # 16 positions: 255, 272, ..., 510 (index t predicts ids[t + 1])
RESET_AT = 256
RESET_BUCKETS = ((1, 8), (9, 32), (33, 128), (129, 255))  # tokens seen since the reset when the prediction is made
GEN_PROMPTS_PER_DOMAIN = 3
GEN_PROMPT_TOKENS = 32
GEN_NEW_TOKENS = 64
CATEGORIES = ("word_start", "word_continuation", "digit", "punctuation_symbol", "whitespace_newline", "byte_or_special")
ESA_ENTROPY_MIN, ESA_LOAD_MIN, ESA_LOAD_MAX = 0.85, 0.02, 0.40  # ESA-100 collapse definitions, unchanged
EQUIVALENCE_TOLERANCE = 1e-3  # max |logit difference|, FP32, between two exact formulations of the same function
REPRODUCTION_TOLERANCE_NATS = (
    2e-3  # validation CE vs the value F3-A recorded at update 1000 (different job, same weights)
)


def identity(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------------
# Loading (read-only)
# ----------------------------------------------------------------------------------------------------------------
def load_model(checkpoint_path, model_cfg: dict, device, expected_sha256: str | None = None):
    """Rebuild the architecture, load the final weights, freeze them. Returns (model, step, weights_sha256)."""
    if expected_sha256 is not None and file_sha256(checkpoint_path) != expected_sha256:
        raise PermissionError("checkpoint hash differs from the recorded F3-A hash; refusing to evaluate")
    blob = torch.load(checkpoint_path, map_location="cpu", weights_only=False)  # hash-verified own file
    cfg = FoundationConfig(**model_cfg)
    if blob["training"]["architecture"] != cfg.architecture_dict():
        raise ValueError("checkpoint architecture differs from the config")
    model = Foundation(cfg)
    model.load_state_dict(blob["training"]["model"])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, int(blob["training"]["step"]), state_sha256(blob["training"]["model"])


def weights_sha256(model) -> str:
    return state_sha256({k: v.detach().cpu() for k, v in model.state_dict().items()})


# ----------------------------------------------------------------------------------------------------------------
# Token categories and per-token domains
# ----------------------------------------------------------------------------------------------------------------
def piece_category(piece: str) -> str:
    """Category of a SentencePiece piece (the INPUT token being routed). Deterministic, vocabulary-only."""
    if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
        return "whitespace_newline" if int(piece[3:5], 16) in (0x09, 0x0A, 0x0D, 0x20) else "byte_or_special"
    if piece.startswith("<") and piece.endswith(">"):
        return "byte_or_special"
    body = piece.replace("▁", "")
    if not body:
        return "whitespace_newline"
    if "\n" in body or body.isspace():
        return "whitespace_newline"
    if any(c.isdigit() for c in body):
        return "digit"
    if not any(c.isalpha() for c in body):
        return "punctuation_symbol"
    return "word_start" if piece.startswith("▁") else "word_continuation"


def category_table(tokenizer, vocab: int) -> torch.Tensor:
    index = {c: i for i, c in enumerate(CATEGORIES)}
    return torch.tensor([index[piece_category(tokenizer.sp.id_to_piece(i))] for i in range(vocab)], dtype=torch.long)


def token_domains(packed, domains: dict, domain_names: list) -> list[int]:
    """Domain index of every token position of a packed row (-1 for padding)."""
    index = {d: i for i, d in enumerate(domain_names)}
    out = [-1] * len(packed.ids)
    for span in packed.provenance:
        d = index[domains[span["source_id"]]]
        for t in range(span["start"], span["end"]):
            out[t] = d
    return out


# ----------------------------------------------------------------------------------------------------------------
# Loss helpers
# ----------------------------------------------------------------------------------------------------------------
def _batch_tensors(batch, device):
    return (
        torch.tensor([p.ids for p in batch], dtype=torch.long, device=device),
        torch.tensor([p.valid for p in batch], dtype=torch.bool, device=device),
        torch.tensor([p.reset for p in batch], dtype=torch.bool, device=device),
    )


def _supervised(valid, reset):
    """[B, T-1] mask: target ids[t+1] is supervised (same rule as ``target_mask``)."""
    return valid[:, :-1] & valid[:, 1:] & ~reset[:, 1:]


def _nll_at(logits_at, targets):
    return F.cross_entropy(logits_at.float(), targets, reduction="none").double()


class Accumulator:
    """Per-row and per-domain NLL sums over a fixed set of target positions."""

    def __init__(self, rows: int, domains: int):
        self.row_nll = torch.zeros(rows, dtype=torch.float64)
        self.row_n = torch.zeros(rows, dtype=torch.long)
        self.dom_nll = torch.zeros(domains, dtype=torch.float64)
        self.dom_n = torch.zeros(domains, dtype=torch.long)

    def add(self, row_index, domain_index, nll, keep):
        nll, keep = nll.cpu(), keep.cpu()
        row_index, domain_index = row_index.cpu(), domain_index.cpu()
        nll = nll * keep
        self.row_nll.index_add_(0, row_index, nll)
        self.row_n.index_add_(0, row_index, keep.long())
        self.dom_nll.index_add_(0, domain_index.clamp(min=0), nll * (domain_index >= 0))
        self.dom_n.index_add_(0, domain_index.clamp(min=0), (keep & (domain_index >= 0)).long())

    def summary(self, domain_names, rows_out=True):
        n = int(self.dom_n.sum())
        out = {
            "ce": float(self.dom_nll.sum() / max(n, 1)),
            "targets": n,
            "by_domain": {d: {"ce": float(self.dom_nll[i] / max(int(self.dom_n[i]), 1)), "targets": int(self.dom_n[i])} for i, d in enumerate(domain_names)},
        }  # fmt: skip
        if rows_out:
            out["row_nll"] = [round(float(x), 5) for x in self.row_nll]
            out["row_n"] = [int(x) for x in self.row_n]
        return out


class RowDomains:
    """Domain index of the TARGET (ids[t+1]) at every position of every row: tensor [rows, T]."""

    def __init__(self, eval_set):
        self.rows = torch.stack(eval_set.rows_domain)  # [R, T], -1 = unsupervised
        self.names = eval_set.domain_names


# ----------------------------------------------------------------------------------------------------------------
# 1. Full-row validation CE (reproduction of the F3-A value) and 2. context-length sensitivity
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def full_row_logits_ce(model, batches, domains: RowDomains, device, batch_size=32):
    """CE over ALL supervised targets of every validation row (the F3-A evaluator's objective) and over the fixed
    target positions only (``fixed``), from the same forward pass: this is the intact, full-context (512) condition."""
    n_rows = len(batches)
    full, fixed = Accumulator(n_rows, len(domains.names)), Accumulator(n_rows, len(domains.names))
    for off in range(0, n_rows, batch_size):
        batch = batches[off : off + batch_size]
        ids, valid, reset = _batch_tensors(batch, device)
        logits, _, _, _ = model(ids, valid=valid, reset=reset)
        sup = _supervised(valid, reset)
        nll = (
            F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none"
            )
            .double()
            .reshape(sup.shape)
        )
        rows = torch.arange(off, off + len(batch)).unsqueeze(1).expand_as(sup)
        dom = domains.rows[off : off + len(batch), :-1]
        full.add(rows.reshape(-1), dom.reshape(-1), nll.reshape(-1), sup.reshape(-1))
        pick = torch.zeros_like(sup)
        pick[:, list(TARGET_POSITIONS)] = True
        fixed.add(rows.reshape(-1), dom.reshape(-1), nll.reshape(-1), (sup & pick).reshape(-1))
    return full, fixed


@torch.no_grad()
def context_ce(model, batches, domains: RowDomains, device, context: int, batch_size=32):
    """CE at TARGET_POSITIONS with only the last ``context`` tokens visible (``context`` >= 512: the whole row prefix).
    Window = ids[max(0, t-context+1) .. t]; the recurrent state starts at zero at the window start (no attention exists,
    so this equals a state reset at that position, see ``reset_equivalence``)."""
    acc = Accumulator(len(batches), len(domains.names))
    for t in TARGET_POSITIONS:
        start = max(0, t - context + 1)
        for off in range(0, len(batches), batch_size):
            batch = batches[off : off + batch_size]
            ids, valid, reset = _batch_tensors(batch, device)
            sup = _supervised(valid, reset)[:, t]
            if not bool(sup.any()):
                continue
            logits, _, _, _ = model(ids[:, start : t + 1], valid=valid[:, start : t + 1], reset=reset[:, start : t + 1])
            nll = _nll_at(logits[:, -1], ids[:, t + 1])
            rows = torch.arange(off, off + len(batch))
            acc.add(rows, domains.rows[off : off + len(batch), t], nll, sup)
    return acc


# ----------------------------------------------------------------------------------------------------------------
# 3. Controlled recurrent-state resets
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def reset_study(model, batches, domains: RowDomains, device, batch_size=32):
    """Intact vs state reset at RESET_AT in the same forward, at IDENTICAL target positions (t >= RESET_AT), by distance
    since the reset. Also checks that the reset logits equal the logits of a forward that starts at RESET_AT."""
    names = [f"{lo}-{hi}" for lo, hi in RESET_BUCKETS]
    out = {
        n: {
            "intact": Accumulator(len(batches), len(domains.names)),
            "reset": Accumulator(len(batches), len(domains.names)),
        }
        for n in names
    }
    max_diff = 0.0
    for off in range(0, len(batches), batch_size):
        batch = batches[off : off + batch_size]
        ids, valid, reset = _batch_tensors(batch, device)
        sup = _supervised(valid, reset)
        injected = reset.clone()
        injected[:, RESET_AT] = True
        intact, _, _, _ = model(ids, valid=valid, reset=reset)
        cut, _, _, _ = model(ids, valid=valid, reset=injected)
        window, _, _, _ = model(ids[:, RESET_AT:], valid=valid[:, RESET_AT:], reset=reset[:, RESET_AT:])
        max_diff = max(max_diff, float((cut[:, RESET_AT:] - window).abs().max()))
        rows = torch.arange(off, off + len(batch))
        for (lo, hi), name in zip(RESET_BUCKETS, names, strict=True):
            for t in range(RESET_AT + lo - 1, min(RESET_AT + hi - 1, ids.shape[1] - 2) + 1):  # seen = t - RESET_AT + 1
                if not bool(sup[:, t].any()):
                    continue
                dom = domains.rows[off : off + len(batch), t]
                for key, lg in (("intact", intact), ("reset", cut)):
                    out[name][key].add(rows, dom, _nll_at(lg[:, t], ids[:, t + 1]), sup[:, t])
    return {
        "reset_at": RESET_AT,
        "buckets": {n: {k: v.summary(domains.names, rows_out=False) for k, v in d.items()} for n, d in out.items()},
        "reset_vs_truncated_forward_max_abs_logit_diff": max_diff,
        "equivalence_ok": max_diff <= EQUIVALENCE_TOLERANCE,
    }  # fmt: skip


# ----------------------------------------------------------------------------------------------------------------
# 4. Plastic-residual ablation (on copies; the evaluated weights are never modified)
# ----------------------------------------------------------------------------------------------------------------
def ablate_plastic(model, mode: str):
    clone = copy.deepcopy(model)
    experts = list(clone.experts)
    with torch.no_grad():
        if mode == "zero":
            for e in experts:
                e.plastic_b.weight.zero_()
        elif (
            mode == "shuffle_experts"
        ):  # plastic_b of expert i <- plastic_b of expert i+1: same magnitudes, wrong expert
            weights = [e.plastic_b.weight.clone() for e in experts]
            for i, e in enumerate(experts):
                e.plastic_b.weight.copy_(weights[(i + 1) % len(experts)])
        else:
            raise ValueError(mode)
    return clone.eval()


def plastic_magnitudes(model) -> dict:
    rows = []
    for i, e in enumerate(model.experts):
        stable = math.sqrt(sum(float(p.double().pow(2).sum()) for p in (e.gate.weight, e.up.weight, e.down.weight)))
        rows.append({"expert": i, "plastic_a_fro": float(e.plastic_a.weight.double().norm()), "plastic_b_fro": float(e.plastic_b.weight.double().norm()), "stable_fro": stable})  # fmt: skip
    return {
        "experts": rows,
        "mean_plastic_b_over_stable": statistics.fmean(r["plastic_b_fro"] / r["stable_fro"] for r in rows),
    }


@torch.no_grad()
def ablation_study(model, batches, domains: RowDomains, device, batch_size=32):
    out = {}
    for mode in ("intact", "zero", "shuffle_experts"):
        m = model if mode == "intact" else ablate_plastic(model, mode)
        full, _ = full_row_logits_ce(m, batches, domains, device, batch_size)
        out[mode] = full.summary(domains.names)
        if m is not model:
            del m
    return out


# ----------------------------------------------------------------------------------------------------------------
# 5. Router behaviour by domain, token category and loop
# ----------------------------------------------------------------------------------------------------------------
def _entropy(counts) -> float:
    total = float(sum(counts))
    return -sum(c / total * math.log(c / total) for c in counts if c > 0) if total else 0.0


def _mutual_information(joint) -> float:
    """MI (nats) of a joint count table [rows][cols]."""
    total = float(sum(sum(r) for r in joint))
    if not total:
        return 0.0
    rs, cs = [sum(r) for r in joint], [sum(c) for c in zip(*joint, strict=True)]
    return sum(
        x / total * math.log(x * total / (rs[i] * cs[j])) for i, r in enumerate(joint) for j, x in enumerate(r) if x > 0
    )


@torch.no_grad()
def routing_study(
    model, batches, domains_tok: list, categories: torch.Tensor, device, n_domains, batch_size=32, plastic_rows=64
):
    """Hard routing counts [loop, domain, category, expert] + top-1 probability sums + loop-to-loop transitions, plus the
    plastic/stable output ratio on the first ``plastic_rows`` rows (per loop, FP32, from the router's own input)."""
    cfg = model.cfg
    counts = torch.zeros(cfg.loops, n_domains, len(CATEGORIES), cfg.experts, dtype=torch.long)
    top1 = torch.zeros(cfg.loops, n_domains, dtype=torch.float64)
    ntok = torch.zeros(cfg.loops, n_domains, dtype=torch.long)
    trans = torch.zeros(cfg.experts, cfg.experts, dtype=torch.long)
    ratio_sum, ratio_n = torch.zeros(cfg.loops, dtype=torch.float64), torch.zeros(cfg.loops, dtype=torch.long)
    calls: list = []

    def hook(_module, args, output):
        calls.append((args[0].detach(), output.detach()))

    handle = model.router.register_forward_hook(hook)
    cats = categories.to(device)
    try:
        for off in range(0, len(batches), batch_size):
            batch = batches[off : off + batch_size]
            ids, valid, reset = _batch_tensors(batch, device)
            dom = torch.tensor(domains_tok[off : off + len(batch)], dtype=torch.long, device=device).reshape(-1)
            cat = cats[ids].reshape(-1)
            keep = valid.reshape(-1) & (dom >= 0)
            calls.clear()
            model(ids, valid=valid, reset=reset)
            if len(calls) != cfg.loops:
                raise RuntimeError("router called an unexpected number of times")
            chosen = []
            for loop, (z, logits) in enumerate(calls):
                p = logits.float().softmax(-1)
                top, index = p.max(-1)
                chosen.append(index)
                flat = ((dom * len(CATEGORIES) + cat) * cfg.experts + index)[keep]
                counts[loop] += torch.bincount(flat, minlength=n_domains * len(CATEGORIES) * cfg.experts).reshape(n_domains, len(CATEGORIES), cfg.experts).cpu()  # fmt: skip
                top1[loop] += torch.zeros(n_domains, dtype=torch.float64, device=device).index_add_(0, dom[keep], top[keep].double()).cpu()  # fmt: skip
                ntok[loop] += torch.bincount(dom[keep], minlength=n_domains).cpu()
                if off == 0:  # plastic vs stable output magnitude on routed tokens of the first rows
                    sel = keep.clone()
                    sel[plastic_rows * ids.shape[1] :] = False
                    zs, ix = z[sel].float(), index[sel]
                    for e_i, e in enumerate(model.experts):
                        m = ix == e_i
                        if bool(m.any()):
                            x = zs[m]
                            stable = e.down(F.silu(e.gate(x)) * e.up(x))
                            plastic = e.plastic_b(e.plastic_a(x))
                            ratio_sum[loop] += (
                                (plastic.norm(dim=-1) / stable.norm(dim=-1).clamp(min=1e-9)).double().sum().cpu()
                            )
                            ratio_n[loop] += int(m.sum())
            pair = (chosen[0] * cfg.experts + chosen[-1])[keep]
            trans += torch.bincount(pair, minlength=cfg.experts**2).reshape(cfg.experts, cfg.experts).cpu()
    finally:
        handle.remove()
    by_loop = []
    for loop in range(cfg.loops):
        c = counts[loop]
        per_expert = c.sum((0, 1)).tolist()
        total = sum(per_expert)
        load = [x / total for x in per_expert]
        h = _entropy(per_expert) / math.log(cfg.experts)
        dom_joint = c.sum(1).tolist()  # [domain][expert]
        cat_joint = c.sum(0).tolist()  # [category][expert]
        by_loop.append({
            "loop": loop,
            "load": load,
            "normalized_entropy": h,
            "max_load": max(load),
            "min_load": min(load),
            "esa100_flags": {"entropy_below_0.85": h < ESA_ENTROPY_MIN, "min_load_below_2pct": min(load) < ESA_LOAD_MIN, "max_load_above_40pct": max(load) > ESA_LOAD_MAX},  # fmt: skip
            "mutual_information_expert_domain_nats": _mutual_information(dom_joint),
            "mutual_information_expert_category_nats": _mutual_information(cat_joint),
            "mean_top1_probability": float(top1[loop].sum() / max(int(ntok[loop].sum()), 1)),
            "by_domain": {str(d): {"tokens": int(sum(dom_joint[d])), "normalized_entropy": _entropy(dom_joint[d]) / math.log(cfg.experts), "max_load": max(dom_joint[d]) / max(sum(dom_joint[d]), 1), "min_load": min(dom_joint[d]) / max(sum(dom_joint[d]), 1), "mean_top1_probability": float(top1[loop, d] / max(int(ntok[loop, d]), 1))} for d in range(n_domains)},  # fmt: skip
            "by_category": {CATEGORIES[k]: {"tokens": int(sum(cat_joint[k])), "normalized_entropy": _entropy(cat_joint[k]) / math.log(cfg.experts), "max_load": max(cat_joint[k]) / max(sum(cat_joint[k]), 1)} for k in range(len(CATEGORIES))},  # fmt: skip
            "plastic_over_stable_output_norm_mean": float(ratio_sum[loop] / max(int(ratio_n[loop]), 1)),
        })  # fmt: skip
    t = trans.tolist()
    tot = sum(map(sum, t))
    return {
        "tokens": int(counts[0].sum()),
        "by_loop": by_loop,
        "loop0_to_loop1_same_expert_fraction": sum(t[i][i] for i in range(cfg.experts)) / max(tot, 1),
        "loop0_to_loop1_mutual_information_nats": _mutual_information(t),
        "counts_loop_domain_category_expert": counts.tolist(),
        "note": "expert indices are not comparable across checkpoints (permutation symmetry); only permutation-invariant summaries are compared",
    }  # fmt: skip


# ----------------------------------------------------------------------------------------------------------------
# 1b. Generation (incremental, recurrent state) and 6. latency
# ----------------------------------------------------------------------------------------------------------------
def generation_prompts(validation_docs, tokenizer, domains: dict, *, new_tokens=GEN_NEW_TOKENS):
    """Fixed stratified prompts from VALIDATION documents: the 3 per domain with the smallest hash; first 32 tokens."""
    chosen = []
    for domain in sorted(set(domains.values())):
        pool = [d for d in validation_docs if domains[d["source_id"]] == domain]
        for doc in sorted(pool, key=lambda r: identity([EVAL_ID, r["document_id"]]))[:GEN_PROMPTS_PER_DOMAIN]:
            ids = tokenizer.encode(doc["text"])
            if len(ids) >= GEN_PROMPT_TOKENS + new_tokens:
                chosen.append({"domain": domain, "document_id": doc["document_id"], "prompt_ids": ids[:GEN_PROMPT_TOKENS], "reference_ids": ids[GEN_PROMPT_TOKENS : GEN_PROMPT_TOKENS + new_tokens]})  # fmt: skip
    return chosen


@torch.no_grad()
def generate_incremental(model, prompt_ids, new_tokens, device, banned=()):
    """Greedy decoding carrying the recurrent state (one token per step). Returns (new_ids, last_logits_per_step)."""
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, state, _, _ = model(ids)
    out, step_logits = [], []
    for _ in range(new_tokens):
        scores = logits[0, -1].float().clone()
        for b in banned:
            scores[b] = -torch.inf
        nxt = int(scores.argmax())
        out.append(nxt)
        step_logits.append(scores)
        logits, state, _, _ = model(torch.tensor([[nxt]], dtype=torch.long, device=device), state=state)
    return out, torch.stack(step_logits)


def _repetition(ids) -> dict:
    grams = [tuple(ids[i : i + 2]) for i in range(len(ids) - 1)]
    run = best = 1
    for a, b in zip(ids, ids[1:], strict=False):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return {"distinct_bigram_fraction": len(set(grams)) / max(len(grams), 1), "max_identical_token_run": best}


def generation_study(model, prompts, tokenizer, device, *, new_tokens=GEN_NEW_TOKENS):
    banned = (tokenizer.pad_id, tokenizer.sp.unk_id())
    rows, reproducible = [], True
    for p in prompts:
        first, _ = generate_incremental(model, p["prompt_ids"], new_tokens, device, banned)
        second, _ = generate_incremental(model, p["prompt_ids"], new_tokens, device, banned)
        reproducible &= first == second
        ref = p["reference_ids"]
        rows.append({
            "domain": p["domain"],
            "document_id": p["document_id"],
            "prompt_ids": p["prompt_ids"],
            "generated_ids": first,
            "generated_sha256": identity(first),
            "prompt_text": tokenizer.decode(p["prompt_ids"]),
            "generated_text": tokenizer.decode(first),
            "token_agreement_with_validation_continuation": sum(a == b for a, b in zip(first, ref, strict=True)) / len(ref),
            "exact_prefix_agreement_tokens": next((i for i, (a, b) in enumerate(zip(first, ref, strict=True)) if a != b), len(ref)),
            **_repetition(first),
        })  # fmt: skip
    return {
        "decoding": "greedy argmax, pad and unk banned, incremental with recurrent state",
        "prompts": len(rows),
        "reproducible_two_runs": reproducible,
        "items": rows,
        "corpus_eligible": False,
        "note": "diagnostic only; generated text is never training data and must never be written to a corpus directory",
    }  # fmt: skip


@torch.no_grad()
def incremental_matches_full(model, batches, device, tokens=96):
    """Gate: step-by-step logits with the carried state equal the logits of one full forward (same weights)."""
    row = batches[0]
    n = min(tokens, sum(row.valid))
    ids = torch.tensor([row.ids[:n]], dtype=torch.long, device=device)
    full, _, _, _ = model(ids)
    logits, state, _, _ = model(ids[:, :1])
    steps = [logits[:, -1]]
    for t in range(1, n):
        logits, state, _, _ = model(ids[:, t : t + 1], state=state)
        steps.append(logits[:, -1])
    diff = float((torch.stack(steps, 1) - full).abs().max())
    return {"max_abs_logit_diff": diff, "ok": diff <= EQUIVALENCE_TOLERANCE, "tokens": n}


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def latency_study(model, device, decode_steps=128, warmup=16, prefill_batches=(1, 16), prefill_lengths=(8, 128, 512)):
    """Wall-clock latency of autoregressive inference. Timings are hardware-specific measurements, not claims."""
    cfg = model.cfg
    g = torch.Generator().manual_seed(20261210)
    out: dict = {"device": str(device), "parameters": sum(p.numel() for p in model.parameters()), "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters())}  # fmt: skip
    state0 = model.initial_state(1, device)
    out["recurrent_state_bytes_per_sequence"] = state0.numel() * state0.element_size()
    out["recurrent_state_shape"] = list(state0.shape)
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    prefill = {}
    for b in prefill_batches:
        for n in prefill_lengths:
            x = torch.randint(3, cfg.vocab, (b, n), generator=g).to(device)  # test-only tensor, never a corpus
            for _ in range(2):
                model(x)
            _sync(device)
            t0 = time.perf_counter()
            reps = 3
            for _ in range(reps):
                _, st, _, _ = model(x)
            _sync(device)
            dt = (time.perf_counter() - t0) / reps
            prefill[f"b{b}_t{n}"] = {"seconds": dt, "tokens_per_second": b * n / dt, "state_bytes": st.numel() * st.element_size(), "state_bytes_per_sequence": st.numel() * st.element_size() // b}  # fmt: skip
    out["prefill"] = prefill
    decode = {}
    for b in (1, 16):
        x = torch.randint(3, cfg.vocab, (b, 32), generator=g).to(device)
        _, state, _, _ = model(x)
        times = []
        for _step in range(warmup + decode_steps):
            tok = torch.randint(3, cfg.vocab, (b, 1), generator=g).to(device)
            _sync(device)
            t0 = time.perf_counter()
            logits, state, _, _ = model(tok, state=state)
            nxt = logits[:, -1].argmax(-1)  # the dependent next-token choice is part of a real decode step
            _sync(device)
            times.append(time.perf_counter() - t0)
            del nxt
        times = sorted(times[warmup:])
        decode[f"b{b}"] = {"median_ms": 1000 * statistics.median(times), "p95_ms": 1000 * times[int(0.95 * (len(times) - 1))], "tokens_per_second_median": b / statistics.median(times), "steps": len(times)}  # fmt: skip
    out["decode"] = decode
    if torch.device(device).type == "cuda":
        out["peak_cuda_memory_bytes"] = int(torch.cuda.max_memory_allocated())
    return out


# ----------------------------------------------------------------------------------------------------------------
# Orchestration for ONE checkpoint
# ----------------------------------------------------------------------------------------------------------------
def evaluate_checkpoint(
    model, eval_set, tokenizer, validation_docs, domains, device, recorded_final_ce=None, budget_s=None
):
    """Run the whole protocol on one model. ``eval_set`` is the F3-A validation ``EvalSet`` (fixed pack)."""
    started = time.monotonic()
    before = weights_sha256(model)
    batches, rd = eval_set.batches, RowDomains(eval_set)
    domain_names = rd.names
    result: dict = {"eval_id": EVAL_ID, "weights_sha256": before, "domains": domain_names, "rows": len(batches), "target_positions": list(TARGET_POSITIONS)}  # fmt: skip
    timings: dict = {}
    errors: dict = {}

    def stage(name, fn, required=False):
        """Run one measurement. A failure is recorded and the other stages still run (``required`` stages re-raise)."""
        t0 = time.monotonic()
        try:
            value = fn()
        except TimeoutError:
            raise
        except Exception as exc:  # noqa: BLE001 - recorded, never masked: gates_ok turns false
            if required:
                raise
            errors[name] = f"{type(exc).__name__}: {exc}"
            value = None
        timings[name] = time.monotonic() - t0
        if budget_s is not None and time.monotonic() - started > budget_s:
            raise TimeoutError(f"checkpoint budget {budget_s} s exceeded after {name}")
        return value

    full, fixed = stage("full_row", lambda: full_row_logits_ce(model, batches, rd, device), required=True)
    result["validation_full"] = full.summary(domain_names, rows_out=False)
    result["reproduction"] = {"recorded_f3a_ce": recorded_final_ce, "evaluated_ce": result["validation_full"]["ce"], "abs_diff": None if recorded_final_ce is None else abs(result["validation_full"]["ce"] - recorded_final_ce), "tolerance": REPRODUCTION_TOLERANCE_NATS}  # fmt: skip
    result["reproduction"]["ok"] = (
        recorded_final_ce is None or result["reproduction"]["abs_diff"] <= REPRODUCTION_TOLERANCE_NATS
    )
    contexts = {"512": fixed.summary(domain_names)}
    for L in CONTEXTS[:-1]:
        value = stage(
            f"context_{L}", lambda L=L: context_ce(model, batches, rd, device, L, batch_size=128).summary(domain_names)
        )
        if value is not None:
            contexts[str(L)] = value
    result["contexts"] = contexts
    result["resets"] = stage("resets", lambda: reset_study(model, batches, rd, device))
    result["ablation"] = stage("ablation", lambda: ablation_study(model, batches, rd, device))
    result["plastic_magnitudes"] = plastic_magnitudes(model)
    domains_tok = [token_domains(p, domains, domain_names) for p in batches]
    result["routing"] = stage("routing", lambda: routing_study(model, batches, domains_tok, category_table(tokenizer, model.cfg.vocab), device, len(domain_names)))  # fmt: skip
    prompts = generation_prompts(validation_docs, tokenizer, domains)
    result["generation"] = stage("generation", lambda: generation_study(model, prompts, tokenizer, device))
    result["incremental_equals_full"] = stage(
        "incremental_equals_full", lambda: incremental_matches_full(model, batches, device)
    )
    result["latency"] = stage("latency", lambda: latency_study(model, device))
    after = weights_sha256(model)
    result["weights_unchanged"] = before == after
    result["stage_seconds"] = timings
    result["stage_errors"] = errors
    result["wall_seconds"] = time.monotonic() - started
    result["gates"] = {
        "weights_unchanged": result["weights_unchanged"],
        "reproduction_ok": result["reproduction"]["ok"],
        "reset_equivalence_ok": bool(result["resets"] and result["resets"]["equivalence_ok"]),
        "incremental_equals_full": bool(result["incremental_equals_full"] and result["incremental_equals_full"]["ok"]),
        "generation_reproducible": bool(result["generation"] and result["generation"]["reproducible_two_runs"]),
        "all_finite": all(math.isfinite(v["ce"]) for v in contexts.values()),
        "all_stages_completed": not errors and len(contexts) == len(CONTEXTS),
        "test_split_read": False,
    }
    result["gates_ok"] = (
        all(v for k, v in result["gates"].items() if k != "test_split_read") and not result["gates"]["test_split_read"]
    )
    return result
