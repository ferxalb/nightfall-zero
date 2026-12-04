from pathlib import Path

import pytest
from scripts.f3_firecrawl import Evidence, ingest

from rina.data.acquisition.sources import SourceRegistration, SourceRegistry
from rina.data.acquisition.store import RawStore
from rina.data.scale.common import sha256_bytes
from rina.data.scale.process import load_candidates, text_path


def test_firecrawl_import_requires_matching_raw_and_is_idempotent(tmp_path: Path) -> None:
    url = "https://example.org/article"
    source = SourceRegistration(
        source_id="test-html",
        description="Fixture",
        allowed_hosts=("example.org",),
        allowed_content_types=("text/html",),
        rights_policy_url="https://example.org/rights",
        robots_reviewed=True,
        max_bytes=4096,
        min_interval_seconds=1,
        registered_by="Fixture",
        registered_on="2020-01-01",
    )
    registry = SourceRegistry([source])
    raw = b"<article>Contact writer@example.org</article>"
    text = "Contact writer@example.org"
    row = {
        "source_id": source.source_id,
        "canonical_url": url,
        "final_url": url,
        "text": text,
        "text_sha256": sha256_bytes(text.encode()),
        "response_sha256": "0" * 64,
        "stage": "quarantine",
        "engine": "local-fetch",
    }
    evidence = Evidence(
        raw_sha256=sha256_bytes(raw),
        text_sha256=row["text_sha256"],
        domain="programming",
        title="Fixture",
        family_key="fixture",
        publication_date="2020-01-01",
        author="Fixture",
        revision="v1",
        license_id="CC0-1.0",
        language="en",
        attribution="Fixture",
        rights_evidence=("Fixture license",),
        authorship_evidence=("Fixture revision",),
        extraction_evidence="Fixture Markdown compared against HTML",
    )
    with pytest.raises(ValueError, match="independently archived HTML"):
        ingest(row, evidence, registry, tmp_path)

    store = RawStore(tmp_path / source.source_id)
    store.archive(
        source_id=source.source_id,
        url=url,
        final_url=url,
        data=raw,
        content_type="text/html",
        retrieved_at="2026-12-04T00:00:00Z",
    )
    with pytest.raises(ValueError, match="Markdown"):
        ingest({**row, "text": "Changed"}, evidence, registry, tmp_path)

    candidate = ingest(row, evidence, registry, tmp_path)
    assert ingest(row, evidence, registry, tmp_path) == candidate
    assert load_candidates(tmp_path) == [candidate.to_json()]
    assert candidate.problems == ("pii_email(1)",)
    assert text_path(tmp_path, candidate.to_json()).read_text() == text
