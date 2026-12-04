# ruff: noqa: E501
"""Record real generations of RiNA checkpoints (inference only; output is NOT corpus-eligible, never training data).

Prompts: (a) 3 VALIDATION documents per domain, first 32 tokens, chosen by the fixed hash rule of ``f3_eval``;
(b) a fixed list of hand-written open prompts (evaluation inputs only, never written to a corpus path).
Decoding: greedy, and nucleus sampling (T 0.8, top-p 0.95) with seeds 1..3; each run is repeated once to prove determinism.

    python scripts/rina_demo.py --out data/f3/first-intelligence/generations.json   # gitignored: holds corpus text
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402

from rina.data.learning import fast  # noqa: E402
from rina.inference.runtime import GenerationConfig, Rina, config_to_dict, weights_sha256  # noqa: E402
from rina.training.f3_eval import _repetition, generation_prompts  # noqa: E402

SNAPSHOT_ID = "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"
SNAPSHOT = Path("data/f3/snapshots") / SNAPSHOT_ID
TOKENIZER = Path("data/f3/tokenizer-bpe8192")
HUB = Path("data/f3/checkpoints-hub/49f2485926f5")
OPEN_PROMPTS = (
    "The history of the city begins",
    "def read_config(path):\n",
    "SELECT name, count(*) FROM",
    "In this study we measured the concentration of",
    "The court held that",
    "She opened the door and saw",
    "fn main() {\n",
    "Water boils at",
)
NEW_TOKENS = 96
SEEDS = (1, 2, 3)


def run_one(rina: Rina, prompt_ids: list[int] | None, prompt: str, cfg: GenerationConfig) -> dict:
    res = list(rina.stream(prompt, cfg, prompt_ids=prompt_ids))[-1]
    again = list(rina.stream(prompt, cfg, prompt_ids=prompt_ids))[-1]
    return {
        "text": res["text"],
        "ids": res["ids"],
        "mean_logp": res["mean_logp"],
        "deterministic": res["ids"] == again["ids"],
        **_repetition(res["ids"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/f3/first-intelligence/generations.json")
    args = ap.parse_args()
    sel = json.loads(Path("research/first-intelligence/selection.json").read_text())
    f3a = min((c for c in sel["candidates"] if c["family"] == "f3a"), key=lambda c: c["validation"]["bits_per_byte"])
    models = {
        "selected": (sel["selection"]["chosen"], sel["selection"]["chosen_sha256"]),
        "best_f3a": (f3a["checkpoint"], f3a["sha256"]),
    }
    tok_probe = Rina.from_paths(
        HUB / models["selected"][0] / "checkpoint.pt", TOKENIZER, SNAPSHOT_ID, expected_sha256=models["selected"][1]
    )
    train = fast.verified_rows(SNAPSHOT, "train")
    val = fast.verified_rows(SNAPSHOT, "validation")
    domains = fast.domain_map([*train, *val])
    by_source = {d["source_id"]: domains[d["source_id"]] for d in val}
    vprompts = generation_prompts(val, tok_probe.tok, by_source)
    greedy = GenerationConfig(max_new_tokens=NEW_TOKENS, temperature=0)
    sampled = [GenerationConfig(max_new_tokens=NEW_TOKENS, temperature=0.8, top_p=0.95, seed=s) for s in SEEDS]
    out = {"corpus_eligible": False, "snapshot": SNAPSHOT_ID, "split_for_prompts": "validation (test never read)", "torch": torch.__version__,
           "decoding": {"greedy": config_to_dict(greedy), "sampled": [config_to_dict(c) for c in sampled]}, "models": {}, "items": []}  # fmt: skip
    rinas = {}
    for role, (ck, sha) in models.items():
        r = (
            tok_probe
            if role == "selected"
            else Rina.from_paths(HUB / ck / "checkpoint.pt", TOKENIZER, SNAPSHOT_ID, expected_sha256=sha)
        )
        rinas[role] = r
        out["models"][role] = {"checkpoint": ck, "sha256": sha, "weights_sha256_before": r.info["weights_sha256"]}
    items = [{"kind": "validation", "domain": p["domain"], "document_id": p["document_id"], "prompt_ids": p["prompt_ids"],
              "reference_ids": p["reference_ids"], "prompt": tok_probe.tok.decode(p["prompt_ids"])} for p in vprompts]  # fmt: skip
    items += [
        {"kind": "open", "domain": None, "prompt": p, "prompt_ids": None, "reference_ids": None} for p in OPEN_PROMPTS
    ]
    for it in items:
        row = {k: it[k] for k in ("kind", "domain", "prompt")} | (
            {"document_id": it["document_id"]} if "document_id" in it else {}
        )
        if it["reference_ids"]:
            row["reference_continuation"] = tok_probe.tok.decode(it["reference_ids"])
        for role, r in rinas.items():
            g = run_one(r, it["prompt_ids"], it["prompt"], greedy)
            if it["reference_ids"]:
                ref = it["reference_ids"][:NEW_TOKENS]
                g["token_agreement_with_reference"] = sum(a == b for a, b in zip(g["ids"], ref, strict=False)) / len(
                    ref
                )
            row[role] = {"greedy": g, "sampled": [run_one(r, it["prompt_ids"], it["prompt"], c) for c in sampled]}
            for v in (row[role]["greedy"], *row[role]["sampled"]):
                v.pop("ids")
        out["items"].append(row)
        print(
            json.dumps({"prompt": row["prompt"][:60], "selected_greedy": row["selected"]["greedy"]["text"][:120]}),
            flush=True,
        )
    for role, r in rinas.items():
        out["models"][role]["weights_unchanged"] = (
            weights_sha256(r.model) == out["models"][role]["weights_sha256_before"]
        )
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
