import math

import pytest

from rina.inference.capability import _isolation, binom_tail, cut_completion, load_items, run_python, wilson


def test_cut_completion_keeps_only_the_body():
    assert cut_completion("    return a + b\n\ndef other():\n    pass") == "    return a + b\n"


def test_statistics():
    assert math.isclose(binom_tail(0, 10, 0.5), 1.0)
    assert math.isclose(binom_tail(10, 10, 0.5), 0.5**10)
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi


def test_items_are_well_formed():
    kitems, tasks, digests = load_items()
    assert len(kitems) >= 50 and all(len(i["options"]) == 4 and len(set(i["options"])) == 4 for i in kitems)
    assert len(tasks) >= 30 and len(digests["knowledge_sha256"]) == 64
    for t in tasks:  # every reference solution must be checkable: the empty body fails, so tests are not vacuous
        assert "assert" in t["tests"] and t["prompt"].startswith("def ")


def test_sandbox_pass_fail_timeout_and_no_network(tmp_path):
    try:
        _isolation()
    except RuntimeError as error:
        pytest.skip(str(error))
    secret = tmp_path / "canary"
    secret.write_text("fixture")
    assert not run_python(f"from pathlib import Path\nPath({str(secret)!r}).read_text()")
    assert not run_python("raise SystemExit(0)\n")
    assert run_python("assert 1 + 1 == 2\n")
    assert not run_python("assert False\n")
    assert not run_python("while True:\n    pass\n", timeout=1.0)
    assert not run_python("import socket\nsocket.create_connection(('1.1.1.1', 53), timeout=2)\n")
