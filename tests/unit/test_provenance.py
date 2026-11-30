import pytest

from rina.data.provenance import (
    ApprovalStatus,
    SyntheticStatus,
    admission_violations,
    migrate_record,
)
from tests.conftest import LICENSES


def viol(rec):
    return admission_violations(rec, allowed_licenses=LICENSES)


def test_complete_record_is_admissible(make_record):
    rec, _ = make_record()
    assert viol(rec) == []


@pytest.mark.parametrize(
    "override,expected",
    [
        ({"approval_status": ApprovalStatus.ACQUIRED}, "approval_status"),
        ({"synthetic_status": SyntheticStatus.UNKNOWN}, "synthetic_status"),
        ({"synthetic_status": SyntheticStatus.SYNTHETIC}, "synthetic_status"),
        ({"license_id": "unknown"}, "license_not_allowed"),
        ({"license_id": "GPL-3.0-only"}, "license_not_allowed"),
        ({"authorship_evidence": []}, "missing_authorship_evidence"),
        ({"rights_evidence": [" "]}, "missing_rights_evidence"),
        ({"reviewer": "unknown"}, "missing_reviewer"),
        ({"author": "unknown"}, "unknown_author"),
        ({"curated_sha256": None}, "missing_curated_sha256"),
        ({"language": "fr"}, "language_not_allowed"),
        ({"domain": "unknown"}, "domain_not_allowed"),
        ({"family_id": None}, "missing_family_id"),
    ],
)
def test_fail_closed(make_record, override, expected):
    rec, _ = make_record(**override)
    assert any(expected in v for v in viol(rec))


def test_bad_digest_rejected(make_record):
    with pytest.raises(ValueError):
        make_record(raw_sha256="XYZ")


def test_extra_fields_forbidden(make_record):
    with pytest.raises(ValueError):
        make_record(unexpected="x")


def test_legacy_v1_migration_never_admissible():
    legacy = {
        "source_url": "https://e.org/a",
        "revision": "1",
        "license": "CC-BY-4.0",
        "reviewer": "r",
        "sha256": "a" * 64,
        "path": "data/curated/a.txt",
        "split": "train",
        "domain": "programming",
        "synthetic": False,
        "approved": True,
    }
    rec = migrate_record(legacy)
    assert rec.approval_status is ApprovalStatus.PENDING_REVIEW
    assert viol(rec)  # lacks evidence, extraction trace, family, etc.


def test_legacy_missing_field_is_error():
    with pytest.raises(ValueError):
        migrate_record({"sha256": "a" * 64})
