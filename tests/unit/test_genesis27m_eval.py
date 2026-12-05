from __future__ import annotations

import hashlib
import json

import pytest
from scripts.rina_genesis27m_eval import CAPABILITIES, load_suite


def _item(capability, difficulty, suffix):
    item = {
        "id": f"{capability}-{difficulty}-{suffix}",
        "capability": capability,
        "difficulty": difficulty,
        "rubric": "score usefulness",
    }
    if capability == "grammar":
        item.update(prefix="The answer is", preferred=" correct.", alternative=" correct are.")
    elif capability == "sentence_continuation":
        item["prompt"] = "A human-authored continuation prompt."
    elif capability == "executable_programming":
        item.update(prompt="def add(a, b):\n", tests="assert add(1, 2) == 3")
    else:
        item["turns"] = [{"role": "user", "text": "A human-authored evaluation question?"}]
        if capability == "multi_turn_retention":
            item["turns"].append({"role": "user", "text": "What fact did I give you?"})
    return item


def _suite():
    return {
        "schema": "rina-genesis27m-independent-v1",
        "corpus_eligible": False,
        "authorship": "schema-validation fixture; not a real evaluation suite",
        "sealed_on": "2026-12-05",
        "items": [
            _item(capability, difficulty, suffix)
            for capability in CAPABILITIES
            for difficulty in (1, 2, 3)
            for suffix in range(10)
        ],
    }


def _write_suite(tmp_path, suite):
    path = tmp_path / "suite.json"
    data = json.dumps(suite).encode()
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


def test_independent_suite_accepts_ten_items_at_each_difficulty(tmp_path):
    path, digest = _write_suite(tmp_path, _suite())
    suite = load_suite(path, digest)
    assert len(suite["items"]) == len(CAPABILITIES) * 30
    assert len(suite["_code_tasks"]) == 30


def test_independent_suite_rejects_fewer_than_ten_items_at_one_difficulty(tmp_path):
    suite = _suite()
    suite["items"].pop(
        next(i for i, item in enumerate(suite["items"]) if item["capability"] == "grammar" and item["difficulty"] == 2)
    )
    path, digest = _write_suite(tmp_path, suite)

    with pytest.raises(ValueError, match="at least 10 items at each difficulty"):
        load_suite(path, digest)
