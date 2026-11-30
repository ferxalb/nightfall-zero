from __future__ import annotations

import hashlib

import pytest

from rina.data.provenance import (
    ApprovalStatus,
    DocumentRecord,
    QualityStatus,
    Split,
    SyntheticStatus,
)

LICENSES = frozenset({"CC-BY-4.0"})


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def make_record():
    """Build an admissible record from TEST-ONLY text (never part of any corpus)."""

    def _make(doc_id: str = "d1", text: str = "test only text\n", **over):
        base = dict(
            document_id=doc_id,
            source_id="test-src",
            canonical_url=f"https://example.org/{doc_id}",
            retrieval_date="2026-01-01T00:00:00+00:00",
            author="Test Author",
            revision="1",
            license_id="CC-BY-4.0",
            rights_evidence=["test rights note"],
            authorship_evidence=["test note"],
            review_evidence=["test review"],
            reviewer="tester",
            raw_sha256=sha("raw" + doc_id),
            extracted_sha256=sha(text),
            curated_sha256=sha(text),
            extraction_version="t/1",
            language="en",
            domain="programming",
            quality_status=QualityStatus.PASSED,
            approval_status=ApprovalStatus.APPROVED,
            family_id=doc_id,
            split=Split.TRAIN,
            synthetic_status=SyntheticStatus.NOT_SYNTHETIC,
        )
        base.update(over)
        return DocumentRecord(**base), text

    return _make
