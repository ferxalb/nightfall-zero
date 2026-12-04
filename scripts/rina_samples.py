# ruff: noqa: E501
"""Apply research/first-intelligence/SAMPLES-RULE.md to generations.json (mechanical, no choice).

Writes two files:
- data/f3/first-intelligence/SAMPLES-full.md (gitignored): verbatim validation prompts, references and outputs (corpus text);
- research/first-intelligence/SAMPLES.md (Git): the same selection with every corpus-derived string replaced by its sha256 and
  metrics (the `git_safe` precedent of infra/modal/f3eval.py); open prompts are hand-written, so they are shown in full.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

LOCAL = Path("data/f3/first-intelligence")
HERE = Path("research/first-intelligence")


def fence(text: str) -> str:
    return "```text\n" + text.replace("```", "ʼʼʼ") + "\n```"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def render(g: dict, full: bool) -> str:
    val = [i for i in g["items"] if i["kind"] == "validation"]
    ranked = sorted(val, key=lambda i: (-i["selected"]["greedy"]["token_agreement_with_reference"], i["document_id"]))
    out = ["# RiNA generations: best and worst by the pre-declared rule (`SAMPLES-RULE.md`)", ""]
    if not full:
        out += ["Git copy: validation prompts, true continuations and outputs conditioned on them are corpus-derived, so they appear here",
                "only as sha256 prefixes and metrics. The verbatim copy is `data/f3/first-intelligence/SAMPLES-full.md` (gitignored;",
                "regenerate with `scripts/rina_demo.py` then `scripts/rina_samples.py`).", ""]  # fmt: skip
    out.append(f"Selected: `{g['models']['selected']['checkpoint']}` · comparison: `{g['models']['best_f3a']['checkpoint']}` · weights unchanged: "
               f"{all(m['weights_unchanged'] for m in g['models'].values())} · corpus_eligible: {g['corpus_eligible']}")  # fmt: skip
    out += ["", "## Aggregates (every item)", "",
            "| checkpoint | mean greedy agreement (validation) | mean distinct-bigram greedy | items with greedy run > 8 | max identical run greedy | mean distinct-bigram sampled | deterministic |",
            "|---|---:|---:|---:|---:|---:|---|"]  # fmt: skip
    for role in ("selected", "best_f3a"):
        runs = [i[role]["greedy"] for i in g["items"]] + [s for i in g["items"] for s in i[role]["sampled"]]
        out.append(
            f"| {role} | {statistics.mean(i[role]['greedy']['token_agreement_with_reference'] for i in val):.3f} | "
            f"{statistics.mean(i[role]['greedy']['distinct_bigram_fraction'] for i in g['items']):.3f} | "
            f"{sum(i[role]['greedy']['max_identical_token_run'] > 8 for i in g['items'])}/{len(g['items'])} | "
            f"{max(i[role]['greedy']['max_identical_token_run'] for i in g['items'])} | "
            f"{statistics.mean(s['distinct_bigram_fraction'] for i in g['items'] for s in i[role]['sampled']):.3f} | "
            f"{all(r['deterministic'] for r in runs)} |"
        )
    groups = (
        ("Best 2 (highest agreement with the true continuation)", ranked[:2]),
        ("Worst 2 (lowest agreement)", ranked[-2:]),
    )
    for title, items in groups:
        out += ["", f"## {title}"]
        for i in items:
            sel, f3a = i["selected"]["greedy"], i["best_f3a"]["greedy"]
            out += ["", f"**{i['domain']}** · `{i['document_id']}` · agreement {sel['token_agreement_with_reference']:.3f} · "
                    f"distinct-bigram {sel['distinct_bigram_fraction']:.2f} · max identical run {sel['max_identical_token_run']}"]  # fmt: skip
            if full:
                out += ["", "Prompt:", fence(i["prompt"]), "True continuation:", fence(i["reference_continuation"]),
                        "RiNA selected (greedy):", fence(sel["text"]), "Best F3-A (greedy):", fence(f3a["text"])]  # fmt: skip
            else:
                out += ["", f"prompt sha256 `{sha(i['prompt'])}…` · reference `{sha(i['reference_continuation'])}…` · "
                        f"selected output `{sha(sel['text'])}…` · best F3-A output `{sha(f3a['text'])}…` "
                        f"(agreement {f3a['token_agreement_with_reference']:.3f})"]  # fmt: skip
    out += ["", "## All open prompts (hand-written; selected, sampled seed 1, T 0.8, top-p 0.95; and greedy)"]
    for i in (x for x in g["items"] if x["kind"] == "open"):
        s, gr = i["selected"]["sampled"][0], i["selected"]["greedy"]
        out += ["", f"Sampled (distinct-bigram {s['distinct_bigram_fraction']:.2f}):", fence(i["prompt"] + s["text"]),
                f"Greedy (max identical run {gr['max_identical_token_run']}):", fence(i["prompt"] + gr["text"])]  # fmt: skip
    return "\n".join(out) + "\n"


def main() -> None:
    g = json.loads((LOCAL / "generations.json").read_text())
    (LOCAL / "SAMPLES-full.md").write_text(render(g, full=True))
    (HERE / "SAMPLES.md").write_text(render(g, full=False))
    print(f"wrote {LOCAL / 'SAMPLES-full.md'} and {HERE / 'SAMPLES.md'}")


if __name__ == "__main__":
    main()
