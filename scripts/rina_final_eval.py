"""Evaluate two hash-bound checkpoints on a previously sealed private final holdout."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rina.inference import capability as cap  # noqa: E402
from rina.inference.runtime import GenerationConfig, Rina, weights_sha256  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "nz-ignition-final-v1"
PREFIX_TOKENS = 192
CONTINUATION_TOKENS = 48


def private_path(arg: str) -> Path:
    path = Path(arg).resolve()
    if path == ROOT or path.is_relative_to(ROOT):
        raise ValueError("final holdout files and results must live outside the Git checkout")
    return path


def load_holdout(path: Path, sha256: str) -> dict:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError("holdout hash differs from the pre-registered hash")
    holdout = json.loads(data)
    if holdout["schema"] != SCHEMA:
        raise ValueError("unsupported holdout schema")
    if not all(holdout[key] for key in ("knowledge", "code", "documents")):
        raise ValueError("holdout requires knowledge, code and independent documents")
    for item in holdout["knowledge"]:
        if len(set(item["options"])) != 4 or len(item["options"]) != 4:
            raise ValueError("knowledge items require four different options")
        if type(item["answer"]) is not int or not 0 <= item["answer"] < 4:
            raise ValueError("knowledge items require a zero-based answer index")
    documents = holdout["documents"]
    if len({doc["id"] for doc in documents}) != len(documents):
        raise ValueError("independent document ids must be unique")
    if len({doc["domain"] for doc in documents}) < 2:
        raise ValueError("independent documents must span at least two domains")
    return holdout


def generations_and_context(rina: Rina, documents: list[dict]) -> dict:
    rows = []
    by_domain = defaultdict(list)
    for doc in documents:
        ids = rina.tok.encode(doc["text"])
        if len(ids) < PREFIX_TOKENS + CONTINUATION_TOKENS:
            raise ValueError(f"independent document {doc['id']} has too few tokens")
        prefix = ids[:PREFIX_TOKENS]
        stop = PREFIX_TOKENS + CONTINUATION_TOKENS
        continuation = ids[PREFIX_TOKENS:stop]
        target_bytes = sum(rina.tok.token_bytes(doc["text"])[PREFIX_TOKENS:stop])
        if target_bytes <= 0:
            raise ValueError(f"independent document {doc['id']} has no target bytes")
        full = -cap.cont_logprob(rina, prefix, continuation)
        short = -cap.cont_logprob(rina, prefix[-32:], continuation)
        row = {
            "id": doc["id"],
            "domain": doc["domain"],
            "target_bytes": target_bytes,
            "full_nll": full,
            "short_nll": short,
        }
        events = rina.stream("", GenerationConfig(max_new_tokens=96, temperature=0), prompt_ids=prefix)
        generation = next(event for event in events if event.get("done"))
        generated = generation["ids"]
        bigrams = list(itertools.pairwise(generated))
        row |= {
            "prefix": rina.tok.decode(prefix),
            "reference": rina.tok.decode(continuation),
            "generation": generation["text"],
            "distinct_bigram_fraction": len(set(bigrams)) / max(len(bigrams), 1),
            "max_repeat": max(len(list(run)) for _, run in itertools.groupby(generated)),
        }
        rows.append(row)
        by_domain[doc["domain"]].append(row)
    return {
        "documents": rows,
        "domains": {
            domain: {
                "documents": len(group),
                "bits_per_byte": sum(row["full_nll"] for row in group)
                / (sum(row["target_bytes"] for row in group) * math.log(2)),
                "context_ce32_minus_ce192": sum(row["short_nll"] - row["full_nll"] for row in group)
                / (len(group) * CONTINUATION_TOKENS),
            }
            for domain, group in sorted(by_domain.items())
        },
        "mean_distinct_bigram_fraction": sum(row["distinct_bigram_fraction"] for row in rows) / len(rows),
        "max_identical_token_repetition": max(row["max_repeat"] for row in rows),
    }


def evaluate(rina: Rina, holdout: dict) -> dict:
    before = weights_sha256(rina.model)
    knowledge = cap.knowledge(rina, holdout["knowledge"])
    code = cap.code(rina, holdout["code"], retain_samples=True)
    documents = generations_and_context(rina, holdout["documents"])
    if weights_sha256(rina.model) != before:
        raise RuntimeError("checkpoint weights changed during evaluation")
    return {"weights_sha256": before, "knowledge": knowledge, "code": code, "unseen": documents}


def save_report(path: Path, report: dict) -> None:
    """Preserve the previous private report if writing is interrupted."""
    fd, temporary_path = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        Path(temporary_path).unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=private_path, required=True)
    parser.add_argument("--holdout-sha256", required=True)
    parser.add_argument("--before", nargs=2, metavar=("CHECKPOINT", "SHA256"), required=True)
    parser.add_argument("--after", nargs=2, metavar=("CHECKPOINT", "SHA256"), required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--tokenizer-snapshot", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=private_path, required=True)
    args = parser.parse_args()
    holdout = load_holdout(args.holdout, args.holdout_sha256)
    cap._isolation()
    report = {
        "suite": SCHEMA,
        "holdout_sha256": args.holdout_sha256,
        "corpus_eligible": False,
        "complete": False,
        "results": {},
    }
    os.close(os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    save_report(args.out, report)
    for label, (checkpoint, sha256) in (("before", args.before), ("after", args.after)):
        rina = Rina.from_paths(checkpoint, args.tokenizer, args.tokenizer_snapshot, args.device, sha256)
        report["results"][label] = {
            "checkpoint_sha256": sha256,
            "tokenizer_manifest_sha256": rina.info["tokenizer_manifest_sha256"],
            **evaluate(rina, holdout),
        }
        del rina
        report["complete"] = label == "after"
        save_report(args.out, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
