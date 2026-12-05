"""Blind, private evaluation of the Genesis base, dialogue, and instruction checkpoints.

The sealed task file and result directory must live outside the Git checkout.
This command never treats eval text as training input and never modifies a
checkpoint. It writes pseudonymous outputs plus a separately stored key; human
raters score semantic usefulness from the pseudonymous output file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SCHEMA = "rina-genesis27m-independent-v1"
KEY_SCHEMA = "rina-genesis27m-blind-key-v1"
CAPABILITIES = {
    "grammar",
    "sentence_continuation",
    "direct_qa",
    "basic_conversation",
    "instruction_following",
    "context_grounded",
    "factual_consistency",
    "simple_logic",
    "executable_programming",
    "multi_turn_retention",
}
DIFFICULTIES = {1, 2, 3}


def private_path(arg: str) -> Path:
    path = Path(arg).resolve()
    if path == ROOT or path.is_relative_to(ROOT):
        raise ValueError("sealed evaluation files and results must live outside the Git checkout")
    return path


def load_suite(path: Path, expected_sha256: str) -> dict:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("sealed evaluation hash differs from the pre-registered digest")
    suite = json.loads(data)
    if suite.get("schema") != SCHEMA or suite.get("corpus_eligible") is not False:
        raise ValueError("evaluation schema must be private test-only data")
    items = suite.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("evaluation suite needs a nonempty item list")
    ids = set()
    counts = Counter()
    difficulty_by_capability = {name: set() for name in CAPABILITIES}
    difficulty_counts = {name: Counter() for name in CAPABILITIES}
    code_tasks = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("every evaluation item must be an object")
        item_id = item.get("id")
        capability = item.get("capability")
        difficulty = item.get("difficulty")
        if not item_id or item_id in ids or capability not in CAPABILITIES:
            raise ValueError("evaluation item ids must be unique and capabilities registered")
        if type(difficulty) is not int or difficulty not in DIFFICULTIES:
            raise ValueError("every item must declare difficulty 1, 2, or 3")
        if not str(item.get("rubric", "")).strip():
            raise ValueError(f"item {item_id} needs a human-scoring rubric")
        ids.add(item_id)
        counts[capability] += 1
        difficulty_by_capability[capability].add(difficulty)
        difficulty_counts[capability][difficulty] += 1
        if capability == "grammar":
            if not all(str(item.get(key, "")).strip() for key in ("prefix", "preferred", "alternative")):
                raise ValueError(f"grammar item {item_id} needs prefix, preferred, and alternative continuations")
        elif capability == "sentence_continuation":
            if not str(item.get("prompt", "")).strip():
                raise ValueError(f"continuation item {item_id} needs a prompt")
        elif capability == "executable_programming":
            if not all(str(item.get(key, "")).strip() for key in ("prompt", "tests")):
                raise ValueError(f"programming item {item_id} needs a prompt and executable tests")
            code_tasks.append(item)
        else:
            turns = item.get("turns")
            if (
                not isinstance(turns, list)
                or not turns
                or any(
                    not isinstance(turn, dict) or turn.get("role") != "user" or not str(turn.get("text", "")).strip()
                    for turn in turns
                )
            ):
                raise ValueError(f"dialogue item {item_id} needs one or more user turns")
            if capability == "multi_turn_retention" and len(turns) < 2:
                raise ValueError(f"multi-turn retention item {item_id} needs at least two user turns")
            if "context" in item and not isinstance(item["context"], str):
                raise ValueError(f"dialogue item {item_id} context must be text")
            if "system_prompt" in item and not isinstance(item["system_prompt"], str):
                raise ValueError(f"dialogue item {item_id} system_prompt must be text")
    absent = sorted(CAPABILITIES - set(counts))
    if absent:
        raise ValueError(f"suite lacks capability groups: {absent}")
    undersized = sorted(
        f"{name}:difficulty-{difficulty}={difficulty_counts[name][difficulty]}"
        for name in CAPABILITIES
        for difficulty in DIFFICULTIES
        if difficulty_counts[name][difficulty] < 10
    )
    if undersized:
        raise ValueError(f"each capability needs at least 10 items at each difficulty: {undersized}")
    incomplete = sorted(name for name, levels in difficulty_by_capability.items() if levels != DIFFICULTIES)
    if incomplete:
        raise ValueError(f"each capability needs easy, medium, and hard items: {incomplete}")
    if not suite.get("authorship") or not suite.get("sealed_on"):
        raise ValueError("suite needs human authorship and sealing metadata")
    suite["_code_tasks"] = code_tasks
    return suite


def save_report(path: Path, report: dict) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _grammar_score(rina, item) -> dict:
    import torch

    def continuation_logprob(text: str) -> float:
        prefix = rina.tok.encode(item["prefix"])
        full = rina.tok.encode(item["prefix"] + text)
        cut = 0
        while cut < min(len(prefix), len(full)) and prefix[cut] == full[cut]:
            cut += 1
        cut = max(1, min(cut, len(full) - 1))
        ids = torch.tensor([full[: cut + len(full[cut:])]], dtype=torch.long, device=rina.device)
        logits, _, _, _ = rina.model(ids)
        target = torch.tensor(full[cut:], dtype=torch.long, device=rina.device)
        logp = torch.log_softmax(logits[0, cut - 1 : -1].double(), -1)
        score = float(logp.gather(1, target[:, None]).sum())
        return score / max(len(text.encode("utf-8")), 1)

    preferred = continuation_logprob(item["preferred"])
    alternative = continuation_logprob(item["alternative"])
    return {
        "preferred_logprob_per_byte": preferred,
        "alternative_logprob_per_byte": alternative,
        "preferred_ranked_higher": preferred > alternative,
    }


def _run_model(rina, suite: dict) -> dict:
    from rina.inference.chat import ConversationSession
    from rina.inference.runtime import GenerationConfig, weights_sha256

    before = weights_sha256(rina.model)
    rows = []
    code_items = []
    code_by_id = {}
    for item in suite["items"]:
        capability = item["capability"]
        row = {
            "id": item["id"],
            "capability": capability,
            "difficulty": item["difficulty"],
            "rubric": item["rubric"],
        }
        if capability == "grammar":
            row.update(_grammar_score(rina, item))
            row.update({key: item[key] for key in ("prefix", "preferred", "alternative")})
        elif capability == "sentence_continuation":
            generated = rina.generate(item["prompt"], GenerationConfig(max_new_tokens=128, temperature=0))
            row.update({"prompt": item["prompt"], "response": generated["text"], "new_tokens": generated["new_tokens"]})
        elif capability == "executable_programming":
            code_items.append(item)
            code_by_id[item["id"]] = row
            row.update({"prompt": item["prompt"], "tests": item["tests"]})
        else:
            system_prompt = item.get("system_prompt", "")
            if item.get("context"):
                context_text = f"Context:\n{item['context']}"
                system_prompt = f"{system_prompt}\n\n{context_text}" if system_prompt else context_text
            session = ConversationSession(rina, system_prompt or None)
            transcript = []
            for turn in item["turns"]:
                response = session.respond(
                    turn["text"],
                    GenerationConfig(max_new_tokens=128, temperature=0, seed=item["difficulty"]),
                )
                transcript.append({"user": turn["text"], "assistant": response["response"], **response})
            row["turns"] = transcript
            if "context" in item:
                row["context"] = item["context"]
            if "expected_answer" in item:
                row["expected_answer"] = item["expected_answer"]
        rows.append(row)

    code_results = None
    if code_items:
        from rina.inference import capability as capability_suite

        task_rows = [{"name": item["id"], "prompt": item["prompt"], "tests": item["tests"]} for item in code_items]
        code_results = capability_suite.code(rina, task_rows, samples=10, retain_samples=True)
        for code_row in code_results["tasks"]:
            code_by_id[code_row["name"]]["automated_code_result"] = code_row
    after = weights_sha256(rina.model)
    if before != after:
        raise RuntimeError("checkpoint weights changed during independent evaluation")
    return {"weights_sha256": before, "items": rows, "executable_programming": code_results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=private_path, required=True)
    parser.add_argument("--suite-sha256", required=True)
    for role in ("base", "dialogue", "instruction"):
        parser.add_argument(
            f"--{role}",
            nargs=4,
            metavar=("CHECKPOINT", "SHA256", "TOKENIZER_DIR", "SNAPSHOT_ID"),
            required=True,
        )
    parser.add_argument("--out", type=private_path, required=True)
    args = parser.parse_args()

    suite = load_suite(args.suite, args.suite_sha256)
    from rina.data.learning.tokenizer import digest
    from rina.inference.capability import _isolation
    from rina.inference.runtime import Rina

    if suite["_code_tasks"]:
        _isolation()
    assignments = [(role, getattr(args, role)) for role in ("base", "dialogue", "instruction")]
    tokenizer_hashes = {}
    for role, (_, _, tokenizer_dir, snapshot_id) in assignments:
        manifest_path = Path(tokenizer_dir) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_path = Path(tokenizer_dir) / "tokenizer.model"
        if manifest.get("snapshot") != snapshot_id or manifest.get("model_sha256") != digest(model_path):
            raise ValueError(f"{role} tokenizer path is not hash-bound to its declared snapshot")
        tokenizer_hashes[role] = manifest["model_sha256"]
    if len(set(tokenizer_hashes.values())) != 1:
        raise ValueError("base, dialogue, and instruction checkpoints must use the same preserved tokenizer model")
    secrets.SystemRandom().shuffle(assignments)
    labels = {role: f"model-{index + 1}" for index, (role, _) in enumerate(assignments)}
    private_out = args.out
    private_out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(private_out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    blinded = {
        "schema": SCHEMA,
        "suite_sha256": args.suite_sha256,
        "corpus_eligible": False,
        "complete": False,
        "raters_should_not_receive_key": True,
        "models": {},
    }
    save_report(private_out, blinded)
    key = {
        "schema": KEY_SCHEMA,
        "suite_sha256": args.suite_sha256,
        "blind_to_role": {label: role for role, label in labels.items()},
        "checkpoint_integrity_by_blinded_label": {},
    }
    for role, (checkpoint, checkpoint_sha256, tokenizer_dir, snapshot_id) in assignments:
        label = labels[role]
        rina = Rina.from_paths(checkpoint, tokenizer_dir, snapshot_id, expected_sha256=checkpoint_sha256)
        model_result = _run_model(rina, suite)
        key["checkpoint_integrity_by_blinded_label"][label] = {
            "checkpoint_sha256": checkpoint_sha256,
            "model_weights_sha256": model_result.pop("weights_sha256"),
            "tokenizer_manifest_sha256": rina.info["tokenizer_manifest_sha256"],
            "tokenizer_sha256": tokenizer_hashes[role],
            "snapshot_id": snapshot_id,
        }
        blinded["models"][label] = model_result
        del rina
        save_report(private_out, blinded)
    blinded["complete"] = True
    save_report(private_out, blinded)
    key["results_sha256"] = hashlib.sha256(private_out.read_bytes()).hexdigest()
    save_report(private_out.with_name(private_out.name + ".key.json"), key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
