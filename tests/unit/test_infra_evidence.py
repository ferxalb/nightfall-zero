"""F4-00-R: the image ships exactly the research/f4 evidence the suite and the F4 plans read, and no file that binds the tree digest (no cloud, no torch)."""

import json
from pathlib import Path

import pytest
from infra.modal import checks
from infra.modal import f4_01_publish_plan as pub
from infra.modal import f4_02_plan as plan

ROOT = Path(__file__).resolve().parents[2]


def test_f4_evidence_is_exactly_what_the_plans_read():
    needed = {"research/f4/results/billing.json", *plan.F4_01_REFERENCES}
    needed |= {f"research/f4/results/s{s}/{a}/integrity.json" for s in pub.SEEDS for a in pub.ARMS}
    needed |= {"research/f4/f4-02-authorization.draft.json", "research/f4/f4-01-publish-authorization.draft.json"}
    assert set(checks.F4_EVIDENCE_FILES) == needed and len(checks.F4_EVIDENCE_FILES) == len(needed) == 1 + 3 + 21 + 2
    assert tuple(pub.SEEDS) == checks.F4_SEEDS == tuple(plan.SEEDS) and tuple(pub.ARMS) == checks.F4_01_ARMS
    assert set(checks.F4_EVIDENCE_FILES) <= set(checks.SOURCE_FILES)
    assert all((ROOT / f).is_file() for f in checks.F4_EVIDENCE_FILES)
    assert not any(
        d == "research/f4" or d.startswith("research/f4/") for d in checks.EVIDENCE_DIRS
    )  # never the whole directory


def test_no_shipped_file_binds_the_tree_digest():
    manifest = checks.source_manifest(ROOT)  # refuses circular bindings itself
    shipped = [k for k in manifest if k.startswith("research/f4/")]
    assert set(shipped) == set(checks.F4_EVIDENCE_FILES)
    for rel in ROOT.glob(
        "research/f4/*authorization*.json"
    ):  # every authorization file that binds the tree digest stays outside it
        data = json.loads(rel.read_text(encoding="utf-8"))
        if "source_tree_sha256" in data:
            assert rel.relative_to(ROOT).as_posix() not in manifest, rel


def test_draft_bindings_are_acyclic():
    """The F4-02 draft binds execution_sources and the publication draft binds its manifest; neither binds a draft or the tree."""
    srcs = set(plan.execution_sources(ROOT)) | set(pub.execution_sources(ROOT))
    assert not any("authorization" in s for s in srcs)
    for name in ("research/f4/f4-02-authorization.draft.json", "research/f4/f4-01-publish-authorization.draft.json"):
        assert "source_tree_sha256" not in json.loads((ROOT / name).read_text(encoding="utf-8"))


def test_source_manifest_refuses_a_circular_evidence_file(tmp_path):
    for rel in checks.SOURCE_FILES:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(rel)
    for d in (*checks.SOURCE_DIRS, *checks.EVIDENCE_DIRS):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    checks.source_manifest(tmp_path)
    (tmp_path / checks.F4_EVIDENCE_FILES[-1]).write_text(json.dumps({"source_tree_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="circular"):
        checks.source_manifest(tmp_path)


def test_image_mounts_the_same_files_the_digest_covers():
    src = (ROOT / "infra/modal/app.py").read_text()
    assert "for resource in checks.SOURCE_FILES:" in src  # F4_EVIDENCE_FILES are part of SOURCE_FILES
