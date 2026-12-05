"""Evaluate the locked matched endpoints on the fixed development suite."""

import argparse
import json
from pathlib import Path

from infra.modal.fi_plan import SNAPSHOT, TOKENIZER_MANIFEST_SHA256
from infra.modal.ignition_02_plan import PARENT_SHA

from rina.inference import capability
from rina.inference.runtime import Rina


def main(workdir):
    lock = json.loads((workdir / "endpoint-lock.json").read_text())
    items, tasks, hashes = capability.load_items()
    evidence = {"suite": "public-development", **hashes, "checkpoints": {}}
    path = workdir / "capability.json"
    for role in ("parent", "control", "candidate"):
        digest = PARENT_SHA if role == "parent" else lock[role]["sha256"]
        model = Rina.from_paths(
            workdir / role / "checkpoint.pt", workdir / "tokenizer", SNAPSHOT, expected_sha256=digest
        )
        if model.info["tokenizer_manifest_sha256"] != TOKENIZER_MANIFEST_SHA256:
            raise ValueError("unexpected tokenizer")
        knowledge = capability.knowledge(model, items)
        code = capability.code(model, tasks)
        evidence["checkpoints"][role] = {
            "sha256": digest,
            "knowledge": {
                **knowledge,
                "items": [{key: row[key] for key in ("id", "correct") if key in row} for row in knowledge["items"]],
            },
            "code": {
                **code,
                "tasks": [
                    {key: row[key] for key in ("name", "greedy_pass", "sampled_passes")} for row in code["tasks"]
                ],
            },
        }
        path.write_text(json.dumps(evidence, indent=2) + "\n")
    candidate = evidence["checkpoints"]["candidate"]
    comparisons = {}
    for baseline in ("parent", "control"):
        reference = evidence["checkpoints"][baseline]
        comparisons[baseline] = {}
        for section, collection, key in (("knowledge", "items", "correct"), ("code", "tasks", "greedy_pass")):
            pairs = list(zip(reference[section][collection], candidate[section][collection], strict=True))
            wins = sum(not before[key] and after[key] for before, after in pairs)
            losses = sum(before[key] and not after[key] for before, after in pairs)
            comparisons[baseline][section] = {"wins": wins, "losses": losses}
    evidence["candidate_comparisons"] = comparisons
    path.write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path)
    main(parser.parse_args().workdir)
