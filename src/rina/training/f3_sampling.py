# ruff: noqa: E501
"""Reproducible nucleus-sampling diagnostic for the F3-A Genesis checkpoints (evaluation only; protocol: research/f3b/sampling-protocol.md).

Same checkpoints and the same fixed validation-derived prompts as the greedy study (``f3_eval.generation_prompts``), same pad/unk
ban and incremental decoding with the recurrent state. Added: temperature 0.8, top-p 0.95, NO repetition penalty, fixed sampling
seeds. The model is never trained or modified here. Every sampled sequence is kept (no selection). Generated text is
``corpus_eligible: false`` and is never written to a corpus path.
"""

from __future__ import annotations

import hashlib
import json
import math
import random

import torch

from rina.training.f3_eval import GEN_NEW_TOKENS, _repetition, identity

SAMPLING_ID = "f3-genesis-sampling-v1"
TEMPERATURE = 0.8
TOP_P = 0.95
SEEDS = (20261301, 20261302, 20261303, 20261304, 20261305)
NEW_TOKENS = 128  # the first GEN_NEW_TOKENS (64) are comparable with the greedy study; all 128 are reported
RATING_SEED = 20261310


def top_p_probs(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Temperature-scaled softmax truncated to the smallest set of most probable tokens whose mass reaches ``top_p`` (renormalised).
    Computed in float64 on the CPU so the result does not depend on the device. The most probable token is always kept."""
    probs = torch.softmax(logits.detach().double().cpu() / temperature, dim=-1)
    order = torch.argsort(probs, descending=True, stable=True)
    sorted_p = probs[order]
    before = torch.cumsum(sorted_p, dim=-1) - sorted_p  # mass strictly before each token
    keep = before < top_p  # first token has before == 0 < top_p, so it is always kept
    out = torch.zeros_like(probs)
    out[order[keep]] = sorted_p[keep]
    return out / out.sum()


def sampling_seed(seed: int, document_id: str) -> int:
    return int(hashlib.sha256(f"{SAMPLING_ID}:{seed}:{document_id}".encode()).hexdigest()[:15], 16)


@torch.no_grad()
def sample_incremental(model, prompt_ids, new_tokens, device, banned, seed, temperature=TEMPERATURE, top_p=TOP_P):
    """Nucleus sampling carrying the recurrent state. Returns (ids, per-token log-probability under the UNtruncated T=1 model)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, state, _, _ = model(ids)
    out, logps = [], []
    for _ in range(new_tokens):
        scores = logits[0, -1].float().clone()
        for b in banned:
            scores[b] = -torch.inf
        nxt = int(torch.multinomial(top_p_probs(scores, temperature, top_p), 1, generator=gen))
        out.append(nxt)
        logps.append(float(torch.log_softmax(scores.double(), dim=-1)[nxt]))
        logits, state, _, _ = model(torch.tensor([[nxt]], dtype=torch.long, device=device), state=state)
    return out, logps


def _distinct(ids, n) -> float:
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


def _repeated_4gram_fraction(ids) -> float:
    grams = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
    return 1 - len(set(grams)) / max(len(grams), 1)


def sequence_metrics(ids, logps, reference_ids) -> dict:
    head = ids[:GEN_NEW_TOKENS]  # same length as the greedy study
    return {
        "distinct_1": _distinct(ids, 1),
        "distinct_2": _distinct(ids, 2),
        "distinct_3": _distinct(ids, 3),
        "repeated_4gram_fraction": _repeated_4gram_fraction(ids),
        "mean_token_logprob_T1": sum(logps) / len(logps),
        "first64": {
            **_repetition(head),
            "token_agreement_with_validation_continuation": sum(
                a == b for a, b in zip(head, reference_ids, strict=False)
            )
            / max(len(reference_ids), 1),
        },  # fmt: skip
        "full": _repetition(ids),
    }


def cross_seed_diversity(runs: list[list[int]]) -> dict:
    """For one prompt: fraction of 4-grams (over all seeds) that occur in exactly one seed's output, and pairwise exact-prefix lengths."""
    sets = [{tuple(r[i : i + 4]) for i in range(len(r) - 3)} for r in runs]
    total = sum(len(s) for s in sets)
    unique = sum(1 for s in sets for g in s if sum(g in t for t in sets) == 1)
    prefix = [next((i for i, (a, b) in enumerate(zip(x, y, strict=False)) if a != b), min(len(x), len(y))) for k, x in enumerate(runs) for y in runs[k + 1 :]]  # fmt: skip
    return {
        "seed_unique_4gram_fraction": unique / max(total, 1),
        "mean_pairwise_common_prefix": sum(prefix) / max(len(prefix), 1),
    }


def sampling_study(
    model, prompts, tokenizer, device, seeds=SEEDS, new_tokens=NEW_TOKENS, temperature=TEMPERATURE, top_p=TOP_P
) -> dict:
    """Every (prompt, seed) is generated twice; both must be identical (reproducibility gate). All outputs are stored."""
    banned = (tokenizer.pad_id, tokenizer.sp.unk_id())
    items, reproducible = [], True
    by_prompt: dict[str, list[list[int]]] = {}
    for p in prompts:
        for seed in seeds:
            s = sampling_seed(seed, p["document_id"])
            first, logps = sample_incremental(model, p["prompt_ids"], new_tokens, device, banned, s, temperature, top_p)
            second, _ = sample_incremental(model, p["prompt_ids"], new_tokens, device, banned, s, temperature, top_p)
            reproducible &= first == second
            by_prompt.setdefault(p["document_id"], []).append(first)
            items.append({
                "domain": p["domain"], "document_id": p["document_id"], "seed": seed, "prompt_ids": p["prompt_ids"], "generated_ids": first,
                "generated_sha256": identity(first), "prompt_text": tokenizer.decode(p["prompt_ids"]), "generated_text": tokenizer.decode(first),
                **sequence_metrics(first, logps, p["reference_ids"]),
            })  # fmt: skip
    diversity = {doc: cross_seed_diversity(runs) for doc, runs in by_prompt.items()}
    return {
        "sampling_id": SAMPLING_ID, "decoding": f"nucleus sampling, temperature {temperature}, top_p {top_p}, no repetition penalty, pad and unk banned, incremental with recurrent state",
        "seeds": list(seeds), "new_tokens": new_tokens, "prompts": len(prompts), "samples": len(items), "reproducible_two_runs": reproducible,
        "items": items, "cross_seed_diversity": diversity, "corpus_eligible": False,
        "note": "diagnostic only; generated text is never training data and must never be written to a corpus directory",
    }  # fmt: skip


def aggregate(study: dict) -> dict:
    """Per-domain means of the automatic metrics (the rows themselves are the primary result)."""
    out: dict[str, dict] = {}
    for domain in sorted({i["domain"] for i in study["items"]}):
        rows = [i for i in study["items"] if i["domain"] == domain]
        keys = ("distinct_1", "distinct_2", "distinct_3", "repeated_4gram_fraction", "mean_token_logprob_T1")
        out[domain] = {"samples": len(rows), **{k: sum(r[k] for r in rows) / len(rows) for k in keys}, "max_identical_token_run_max": max(r["full"]["max_identical_token_run"] for r in rows)}  # fmt: skip
        if not all(math.isfinite(v) for v in out[domain].values()):
            raise FloatingPointError("non-finite sampling metric")
    return out


def rating_sheet(units: list[dict], seed: int = RATING_SEED) -> tuple[list[dict], dict]:
    """Blinded human-rating sheet. ``units``: dicts with arm, mode ('greedy' | 'nucleus'), seed, document_id, prompt_text, generated_text.
    Returns (sheet rows in a seeded shuffle with opaque ids and EMPTY score fields, key mapping opaque id -> arm/mode/seed). The key is stored
    separately and never shown to raters. Rubric (integer 1-5, rated on the generated continuation only): fluency, local_coherence,
    topical_consistency_with_prompt, repetition (5 = none), and a free-text note."""
    rng = random.Random(seed)  # noqa: S311 - seeded shuffle for blinding, not security
    order = list(range(len(units)))
    rng.shuffle(order)
    sheet, key = [], {}
    for n, idx in enumerate(order):
        u = units[idx]
        oid = hashlib.sha256(
            f"{SAMPLING_ID}:{seed}:{n}:{u['arm']}:{u['mode']}:{u['seed']}:{u['document_id']}".encode()
        ).hexdigest()[:12]
        sheet.append({"item": oid, "domain": u.get("domain", ""), "prompt_text": u["prompt_text"], "continuation": u["generated_text"], "fluency": None, "local_coherence": None, "topical_consistency": None, "repetition_5_is_none": None, "note": ""})  # fmt: skip
        key[oid] = {k: u[k] for k in ("arm", "mode", "seed", "document_id")}
    return sheet, key


def dumps(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False)
