# ruff: noqa: E501
"""Reproducible checkpoint selection on the frozen v1 VALIDATION split (rule: research/first-intelligence/SELECTION.md).

Inference only. Every candidate is the hub-verified checkpoint from `scripts/rina_checkpoints.py pull`; its file is re-hashed
here against the verification record. Validation is packed exactly as F3-A packs it and scored with ``evaluate_f3``.
The TEST split is never read (``fast.verified_rows`` refuses it).

    python scripts/rina_select.py [--limit N] [--out research/first-intelligence/selection.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402

from rina.data.learning import fast  # noqa: E402
from rina.data.learning.packing import pack  # noqa: E402
from rina.data.learning.tokenizer import Tokenizer, digest  # noqa: E402
from rina.inference.runtime import load_model, weights_sha256  # noqa: E402
from rina.training.f3a import EvalSet, evaluate_f3  # noqa: E402

SNAPSHOT_ID = "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"
SNAPSHOT = Path("data/f3/snapshots") / SNAPSHOT_ID
TOKENIZER = Path("data/f3/tokenizer-bpe8192")
HUB = Path("data/f3/checkpoints-hub/49f2485926f5")
RULE = Path("research/first-intelligence/SELECTION.md")
REPRO_TOL_BPB = 1e-3


def recorded_f3a_bpb(name: str) -> float | None:
    p = Path(f"research/f3a/results/{name}/summary.json")
    if not p.exists():
        return None
    return json.loads(p.read_text())["evaluation_points"]["1000"]["validation"]["bits_per_byte"]


def choose(rows: list[dict]) -> dict:
    base = [r for r in rows if r["family"] == "f3a"]
    best_base = min(base, key=lambda r: r["validation"]["bits_per_byte"])
    spread = max(r["validation"]["bits_per_byte"] for r in base) - min(r["validation"]["bits_per_byte"] for r in base)
    best = min(rows, key=lambda r: r["validation"]["bits_per_byte"])
    margin = best_base["validation"]["bits_per_byte"] - best["validation"]["bits_per_byte"]
    chosen = best if best["family"] != "f3a" and margin > spread else best_base
    return {
        "chosen": chosen["checkpoint"],
        "chosen_sha256": chosen["sha256"],
        "chosen_bits_per_byte": chosen["validation"]["bits_per_byte"],
        "best_overall": best["checkpoint"],
        "best_overall_margin_vs_best_f3a": margin,
        "f3a_seed_spread": spread,
        "rule": "lowest validation bpb; non-F3-A only if better than best F3-A seed by more than the F3-A seed spread",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default="research/first-intelligence/selection.json")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    verification = json.loads((HUB / "verification.json").read_text())
    if not verification["ok"]:
        raise SystemExit("hub verification failed; refusing to select")

    t0 = time.time()
    tok = fast.CachedTokenizer(Tokenizer(TOKENIZER, SNAPSHOT_ID))
    train = fast.verified_rows(SNAPSHOT, "train")  # only for the domain map (same as F3-A); never scored
    val = fast.verified_rows(SNAPSHOT, "validation")
    domains = fast.domain_map([*train, *val])
    es = EvalSet("validation", list(pack(val, tok, 512)), tok, val, domains, "cpu")
    prep = time.time() - t0
    print(json.dumps({"eval_set": es.summary(), "prep_seconds": round(prep, 1)}), flush=True)

    rows = []
    items = verification["rows"][: args.limit or None]
    for item in items:
        path = HUB / item["checkpoint"] / "checkpoint.pt"
        t = time.time()
        model, info = load_model(path, expected_sha256=item["sha256"])
        res = evaluate_f3(model, es, args.batch_size)
        model.eval()
        if weights_sha256(model) != info["weights_sha256"]:
            raise RuntimeError("weights changed during evaluation")
        family = item["checkpoint"].split("-", 1)[0]
        row = {
            "checkpoint": item["checkpoint"],
            "family": "f3a" if family == "f3a" else "f4-01",
            "sha256": item["sha256"],
            "step": info["step"],
            "parameters": info["parameters"],
            "topology": info["topology"],
            "validation": {k: res[k] for k in ("ce", "perplexity", "bits_per_byte", "by_domain", "router_load")},
            "seconds": round(time.time() - t, 1),
        }
        rec = recorded_f3a_bpb(item["checkpoint"].rsplit("/", 1)[-1]) if row["family"] == "f3a" else None
        if rec is not None:
            row["recorded_a100_bits_per_byte"] = rec
            row["repro_abs_diff"] = abs(rec - res["bits_per_byte"])
            row["repro_ok"] = row["repro_abs_diff"] <= REPRO_TOL_BPB
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("checkpoint", "seconds")} | {"bpb": res["bits_per_byte"]}), flush=True)

    out = {
        "rule_file": str(RULE),
        "rule_sha256": digest(RULE),
        "snapshot": SNAPSHOT_ID,
        "tokenizer_manifest_sha256": digest(TOKENIZER / "manifest.json"),
        "hub": {"repo": verification["repo"], "commit": verification["commit"]},
        "split": "validation (test never read)",
        "device": "cpu",
        "torch": torch.__version__,
        "eval_set": es.summary(),
        "candidates": rows,
    }
    repro = [r["repro_ok"] for r in rows if "repro_ok" in r]
    out["reproducibility_ok"] = bool(repro) and all(repro)
    if not args.limit:
        out["selection"] = (
            choose(rows) if out["reproducibility_ok"] else {"void": "CPU/A100 reproducibility check failed"}
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out.get("selection")), flush=True)
    return 0 if out["reproducibility_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
