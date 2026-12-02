from __future__ import annotations

import pytest
import yaml

from rina.data.acquisition.fetcher import Response
from rina.data.pilot import run_pilot
from tests.unit.test_acquisition import PUBLIC, FakeTransport

ENTRY = dict(
    source_id="s1", description="t", allowed_hosts=["docs.example.org"], allowed_content_types=["text/plain"],
    rights_policy_url="https://docs.example.org/terms", robots_reviewed=True, max_bytes=100000,
    min_interval_seconds=1.0,
    registered_by="tester", registered_on="2026-01-01",
)  # fmt: skip


def reg(tmp_path, **over):
    p = tmp_path / "sources.yaml"
    p.write_text(yaml.safe_dump({"sources": [{**ENTRY, **over}]}))
    return p


def test_refuses_unregistered_or_unreviewed_source(tmp_path):
    with pytest.raises(KeyError):
        run_pilot(reg(tmp_path), "other", ["https://docs.example.org/a"], tmp_path / "w")
    with pytest.raises(PermissionError):
        run_pilot(reg(tmp_path, robots_reviewed=False), "s1", ["https://docs.example.org/a"], tmp_path / "w")
    empty = tmp_path / "e.yaml"
    empty.write_text("sources: []\n")
    with pytest.raises(KeyError):
        run_pilot(empty, "s1", ["https://docs.example.org/a"], tmp_path / "w")


def test_bounds_enforced(tmp_path):
    with pytest.raises(ValueError):
        run_pilot(reg(tmp_path), "s1", [], tmp_path / "w")
    with pytest.raises(ValueError):
        run_pilot(reg(tmp_path), "s1", [f"https://docs.example.org/{i}" for i in range(201)], tmp_path / "w")


def test_stage_counts_with_fake_transport_and_no_approval(tmp_path):
    body = ("The quick brown fox jumps over the lazy dog and then the dog is not amused by it. " * 12).encode()
    routes = {
        "https://docs.example.org/robots.txt": Response(404, {}, b""),
        "https://docs.example.org/a": Response(200, {"content-type": "text/plain"}, body),
        "https://docs.example.org/b": Response(200, {"content-type": "text/plain"}, body),  # exact duplicate
        "https://docs.example.org/c": Response(200, {"content-type": "application/x-sh"}, b"echo hi"),  # quarantined
    }
    urls = [f"https://docs.example.org/{x}" for x in "abc"] + ["https://docs.example.org/d"]  # d: not routed -> failure
    r = run_pilot(reg(tmp_path), "s1", urls, tmp_path / "w", FakeTransport(routes), PUBLIC, sleep=lambda s: None)
    st = r["stages"]
    assert (st["fetched"], st["archived_urls"], st["distinct_raw_documents"], st["quarantined"]) == (3, 2, 1, 1)
    assert st["extracted_ok"] == 1 and st["in_review_queue"] == 1  # one distinct document awaits a human
    assert "content-type" in next(iter(r["quarantine_reasons"]))
    assert r["approved_documents"] == 0 and r["contamination"].startswith("not_run")
    assert any(f["stage"] == "acquisition" for f in r["failures"])  # missing route recorded, not swallowed
