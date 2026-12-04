# ruff: noqa: E501
"""Independent capability suite for RiNA checkpoints (evaluation only; nothing here is training data).

Three probes beyond bits/byte, each with a known chance level:

* ``coherence``: paired continuation test on VALIDATION documents. For two documents A, B of the same domain (contexts a, b;
  true continuations A, B), the item is correct when log p(A|a) + log p(B|b) > log p(B|a) + log p(A|b). The unconditional
  likelihood of each continuation cancels exactly, so only the use of context to choose the right continuation counts.
  Chance 0.5.
* ``knowledge``: hand-written 4-option cloze items (``research/first-intelligence/capability/knowledge.json``), scored by the
  per-byte log-likelihood of each option after the prefix (the usual length-normalized accuracy). Chance 0.25.
* ``code``: hand-written Python functions (signature + docstring) that the model completes. The completion runs with its
  tests in a fresh isolated interpreter (``python -I``, temp dir, time limit). Greedy pass@1 and sampled pass@k.

The test split is never read (``fast.verified_rows`` refuses it).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess  # noqa: S404 - runs model-written code in an isolated child interpreter with a time limit
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from rina.inference.runtime import GenerationConfig, Rina

SUITE_ID = "nz-fi-capability-v1"
COHERENCE_CONTEXT = 192
COHERENCE_CONT = 48
COHERENCE_PAIRS_PER_DOMAIN = 40
CODE_NEW_TOKENS = 96
CODE_SAMPLES = 10
CODE_TIMEOUT_S = 5.0
CAPABILITY_DIR = Path(__file__).resolve().parents[3] / "research/first-intelligence/capability"


def _h(*parts: str) -> str:
    return hashlib.sha256("\x1f".join((SUITE_ID, *parts)).encode()).hexdigest()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - w), min(1.0, c + w))


def binom_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p): the one-sided p-value against chance."""
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


@torch.no_grad()
def cont_logprob(rina: Rina, ctx: Sequence[int], cont: Sequence[int]) -> float:
    """Sum of log p(cont | ctx) under the model (full forward, float64 log-softmax)."""
    ids = torch.tensor([list(ctx) + list(cont)], dtype=torch.long, device=rina.device)
    logits, _, _, _ = rina.model(ids)
    lp = torch.log_softmax(logits[0, len(ctx) - 1 : -1].double(), -1)
    return float(lp.gather(1, torch.tensor(list(cont), device=lp.device)[:, None]).sum())


def coherence_pairs(validation_docs: Sequence[Mapping], tokenizer, domains: Mapping[str, str]) -> list[dict]:
    """Fixed pairs: per domain, documents long enough, ordered by a hash of their id; consecutive documents form a pair."""
    need = COHERENCE_CONTEXT + COHERENCE_CONT
    pairs = []
    for domain in sorted(set(domains.values())):
        pool = sorted(
            (d for d in validation_docs if domains[d["source_id"]] == domain), key=lambda d: _h(d["document_id"])
        )
        docs = []
        for d in pool:
            ids = tokenizer.encode(d["text"])
            if len(ids) >= need:
                docs.append((d["document_id"], ids[:COHERENCE_CONTEXT], ids[COHERENCE_CONTEXT:need]))
            if len(docs) == 2 * COHERENCE_PAIRS_PER_DOMAIN:
                break
        for (ia, ca, ta), (ib, cb, tb) in zip(docs[0::2], docs[1::2], strict=False):
            pairs.append({"domain": domain, "a": ia, "b": ib, "ctx_a": ca, "cont_a": ta, "ctx_b": cb, "cont_b": tb})
    return pairs


LOCAL_MIN_TOKENS = 1024  # the far span starts at least 512 tokens after the near one


def local_pairs(
    validation_docs: Sequence[Mapping], tokenizer, domains: Mapping[str, str], per_domain: int = 40
) -> list[dict]:
    """Within-document pairs (harder than ``coherence_pairs``: topic and style are shared). Context a = tokens [0,192),
    near continuation A = [192,240); context b = [m-192,m), far continuation B = [m,m+48) with m = len//2 (>= 512)."""
    out = []
    for domain in sorted(set(domains.values())):
        pool = sorted(
            (d for d in validation_docs if domains[d["source_id"]] == domain),
            key=lambda d: _h("local", d["document_id"]),
        )
        n = 0
        for d in pool:
            ids = tokenizer.encode(d["text"])
            if len(ids) < LOCAL_MIN_TOKENS:
                continue
            m = len(ids) // 2
            out.append({"domain": domain, "a": d["document_id"], "b": d["document_id"], "ctx_a": ids[:COHERENCE_CONTEXT],
                        "cont_a": ids[COHERENCE_CONTEXT : COHERENCE_CONTEXT + COHERENCE_CONT], "ctx_b": ids[m - COHERENCE_CONTEXT : m],
                        "cont_b": ids[m : m + COHERENCE_CONT]})  # fmt: skip
            n += 1
            if n == per_domain:
                break
    return out


def coherence(rina: Rina, pairs: Sequence[Mapping]) -> dict:
    by_domain: dict[str, list[int]] = {}
    for p in pairs:
        right = cont_logprob(rina, p["ctx_a"], p["cont_a"]) + cont_logprob(rina, p["ctx_b"], p["cont_b"])
        swapped = cont_logprob(rina, p["ctx_a"], p["cont_b"]) + cont_logprob(rina, p["ctx_b"], p["cont_a"])
        by_domain.setdefault(p["domain"], []).append(int(right > swapped))
    allv = [v for vs in by_domain.values() for v in vs]
    k, n = sum(allv), len(allv)
    return {
        "accuracy": k / max(n, 1), "n": n, "ci95": wilson(k, n), "p_vs_chance": binom_tail(k, n, 0.5), "chance": 0.5,
        "by_domain": {d: {"accuracy": sum(v) / len(v), "n": len(v)} for d, v in sorted(by_domain.items())},
    }  # fmt: skip


def knowledge(rina: Rina, items: Sequence[Mapping]) -> dict:
    by_domain: dict[str, list[int]] = {}
    rows = []
    for it in items:
        ctx = rina.tok.encode(it["prefix"])
        scores = []
        for opt in it["options"]:
            full = rina.tok.encode(it["prefix"] + opt)
            cut = 0  # longest common token prefix: tokens may merge across the prefix/option boundary
            while cut < min(len(ctx), len(full)) and ctx[cut] == full[cut]:
                cut += 1
            cut = max(1, min(cut, len(full) - 1))
            scores.append(cont_logprob(rina, full[:cut], full[cut:]) / max(len(opt.encode()), 1))
        correct = int(max(range(len(scores)), key=scores.__getitem__) == 0)
        by_domain.setdefault(it["domain"], []).append(correct)
        rows.append(
            {"prefix": it["prefix"], "correct": bool(correct), "chosen": it["options"][scores.index(max(scores))]}
        )
    allv = [v for vs in by_domain.values() for v in vs]
    k, n = sum(allv), len(allv)
    return {
        "accuracy": k / max(n, 1), "n": n, "ci95": wilson(k, n), "p_vs_chance": binom_tail(k, n, 0.25), "chance": 0.25,
        "by_domain": {d: {"accuracy": sum(v) / len(v), "n": len(v)} for d, v in sorted(by_domain.items())}, "items": rows,
    }  # fmt: skip


def cut_completion(text: str) -> str:
    """Keep the function body: stop at the first non-empty line that is not indented (a new top-level statement)."""
    out = []
    for line in text.split("\n"):
        if line.strip() and not line.startswith((" ", "\t")):
            break
        out.append(line)
    return "\n".join(out).rstrip() + "\n"


def _isolation() -> list[str]:
    """Command prefix that removes network access (a new, empty network namespace). Refuses to run without it."""
    unshare = shutil.which("unshare")
    if unshare and subprocess.run([unshare, "-rn", "true"], capture_output=True).returncode == 0:  # noqa: S603
        return [unshare, "-rn"]
    raise RuntimeError("no network isolation available (unshare -rn); model-written code is never run without it")


def run_python(source: str, timeout: float = CODE_TIMEOUT_S) -> bool:
    """Run ``source`` in a fresh isolated interpreter (``python -I``), with no network, in an empty temp dir.

    True when it exits 0 within ``timeout``."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "task.py"
        path.write_text(source)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}
        cmd = [*_isolation(), sys.executable, "-I", str(path)]
        try:
            r = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, timeout=timeout)  # noqa: S603
        except subprocess.TimeoutExpired:
            return False
        return r.returncode == 0


def code(rina: Rina, tasks: Sequence[Mapping], samples: int = CODE_SAMPLES) -> dict:
    rows = []
    for t in tasks:
        greedy = rina.generate(t["prompt"], GenerationConfig(max_new_tokens=CODE_NEW_TOKENS, temperature=0))
        g_body = cut_completion(greedy["text"])
        g_pass = run_python(t["prompt"] + g_body + "\n" + t["tests"] + "\n")
        s_pass = []
        for seed in range(1, samples + 1):
            cfg = GenerationConfig(max_new_tokens=CODE_NEW_TOKENS, temperature=0.8, top_p=0.95, seed=seed)
            body = cut_completion(rina.generate(t["prompt"], cfg)["text"])
            s_pass.append(run_python(t["prompt"] + body + "\n" + t["tests"] + "\n"))
        rows.append(
            {"name": t["name"], "greedy_pass": g_pass, "greedy_completion": g_body, "sampled_passes": sum(s_pass)}
        )
    n = len(rows)
    return {
        "pass_at_1_greedy": sum(r["greedy_pass"] for r in rows) / max(n, 1),
        "pass_at_k_sampled": sum(r["sampled_passes"] > 0 for r in rows) / max(n, 1),
        "k": samples, "n": n, "tasks": rows,
    }  # fmt: skip


def load_items() -> tuple[list[dict], list[dict], dict]:
    kj = (CAPABILITY_DIR / "knowledge.json").read_bytes()
    cj = (CAPABILITY_DIR / "code_tasks.json").read_bytes()
    digests = {"knowledge_sha256": hashlib.sha256(kj).hexdigest(), "code_tasks_sha256": hashlib.sha256(cj).hexdigest()}
    return json.loads(kj)["items"], json.loads(cj)["tasks"], digests


def evaluate(rina: Rina, pairs: Sequence[Mapping], samples: int = CODE_SAMPLES, local: Sequence[Mapping] = ()) -> dict:
    kitems, tasks, digests = load_items()
    return {
        "suite": SUITE_ID,
        **digests,
        "coherence": coherence(rina, pairs),
        "local_coherence": coherence(rina, local) if local else None,
        "knowledge": knowledge(rina, kitems),
        "code": code(rina, tasks, samples),
    }
