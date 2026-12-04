"""F4-02 checkpoint publication plan (no cloud, no torch): 12 checkpoints, historical hub checkpoints protected, unsigned draft refused."""

import json
from pathlib import Path

import pytest
from infra.modal import f4_01_publish_plan as f401
from infra.modal import f4_02_publish_plan as pub

ROOT = Path(__file__).resolve().parents[2]


def test_twelve_checkpoints_from_committed_integrity_records():
    exp = pub.expected_checkpoints(ROOT)
    assert len(exp) == 12 and set(exp) == {f"s{s}/{a}" for s in pub.SEEDS for a in pub.ARMS}
    assert all(len(v["sha256"]) == 64 and v["bytes"] > 0 for v in exp.values())


def test_new_tag_and_protects_f3a_and_f4_01():
    assert pub.TAG == "f4-02-20261204" != f401.TAG and pub.PLAN.kind == "cpu" and pub.PLAN.gpu is None
    prot = pub.protected_f3a(ROOT)
    assert len(prot) == 3 + 21
    assert sum(k.startswith(f401.TAG + "/") for k in prot) == 21
    assert not any(k.startswith(pub.TAG) for k in prot)


def test_unsigned_draft_is_refused_and_binds_the_manifest():
    draft = ROOT / "research/f4/f4-02-publish-authorization.draft.json"
    d = json.loads(draft.read_text())
    assert d["manifest_sha256"] == pub.manifest_digest(ROOT) and d["plan_sha256"] == pub.PLAN.digest()
    assert d["execution_sources"] == pub.execution_sources(ROOT)
    with pytest.raises(PermissionError):
        pub.require_approval(draft, ROOT)
