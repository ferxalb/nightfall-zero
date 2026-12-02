"""GovInfo BILLS frame/sampler/provenance checks and the pilot's per-document outputs. Test-only strings."""

from __future__ import annotations

import hashlib
import json

import pytest

from rina.data.acquisition.fetcher import Response
from rina.data.acquisition.govinfo import (
    allocate,
    check_bill_document,
    content_url,
    introduced_frame,
    parse_package_id,
    parse_sitemap,
    stratified_sample,
)
from rina.data.pilot import run_pilot
from rina.data.provenance import DocumentRecord
from tests.unit.test_acquisition import PUBLIC, FakeTransport
from tests.unit.test_pilot import reg

URL = "https://www.govinfo.gov/content/pkg/BILLS-118hr7ih/html/BILLS-118hr7ih.htm"
FILLER = "The Secretary shall submit to the Congress a report on the program and the results of it. " * 10


def bill(cite="H.R. 7 Introduced in House (IH)", body=FILLER, congress="118th"):
    return (
        f"[Congressional Bills {congress} Congress]\n[From the U.S. Government Publishing Office]\n[{cite}]\n\n"
        f" Mr. Example (for himself and Ms. Other) introduced the following bill\n\n{body}"
    )


def test_package_ids_and_urls():
    p = parse_package_id("BILLS-118hconres12ih")
    assert (p.congress, p.measure_type, p.number, p.version) == (118, "hconres", 12, "ih")
    assert p.family_id == "BILLS-118hconres12"
    assert parse_package_id("BILLS-118hr7643rh2") is None
    assert content_url("BILLS-118s5is").endswith("/content/pkg/BILLS-118s5is/html/BILLS-118s5is.htm")
    with pytest.raises(ValueError):
        content_url("../../etc/passwd")


def test_sitemap_parse_and_frame():
    sm = (
        b'<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        b"<url><loc>https://www.govinfo.gov/app/details/BILLS-118hr1ih</loc></url>"
        b"<url><loc>https://www.govinfo.gov/app/details/BILLS-118hr1rh</loc></url>"
        b"<url><loc>https://www.govinfo.gov/app/details/BILLS-117s2is</loc></url>"
        b"<url><loc>https://www.govinfo.gov/app/details/BILLS-118sres3ats</loc></url>"
        b"<url><loc>https://www.govinfo.gov/app/details/BILLS-118s4is</loc></url></urlset>"
    )
    f = introduced_frame(parse_sitemap(sm), 118)
    assert f["hr"] == ["BILLS-118hr1ih"] and f["s"] == ["BILLS-118s4is"] and f["sres"] == []
    with pytest.raises(ValueError):
        parse_sitemap(b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><urlset/>')


def test_allocation_floor_proportional_and_capped():
    a = allocate({"big": 1000, "mid": 100, "tiny": 2}, 50, 5)
    assert sum(a.values()) == 50 and a["tiny"] == 2 and a["big"] > a["mid"] >= 5
    assert allocate({"x": 3}, 10, 5) == {"x": 3}


def test_sample_deterministic_and_seed_sensitive():
    frame = {"hr": [f"BILLS-118hr{i}ih" for i in range(500)], "s": [f"BILLS-118s{i}is" for i in range(100)]}
    s1, s2 = stratified_sample(frame, 30, 5, 7), stratified_sample(frame, 30, 5, 7)
    assert s1 == s2 and sum(map(len, s1.values())) == 30
    assert stratified_sample(frame, 30, 5, 8) != s1


def test_clean_bill_passes_checks():
    c = check_bill_document(URL, URL, bill())
    assert c.problems == () and c.revision == "BILLS-118hr7ih" and c.family_id == "BILLS-118hr7"
    assert c.notes["sponsor_line_candidate"] == "Mr. Example"


@pytest.mark.parametrize(
    "kwargs,url,final,problem",
    [
        ({"body": FILLER + "Copyright 2020 Some Publisher."}, URL, URL, "third_party_rights_marker"),
        ({"body": FILLER + "All Rights Reserved."}, URL, URL, "third_party_rights_marker"),
        ({"body": "A BILL For the relief of Jane Roe. " + FILLER}, URL, URL, "possible_private_bill"),
        ({"cite": "S. 7 Introduced in Senate (IS)"}, URL, URL, "header_citation_mismatch"),
        ({"cite": "H.R. 7 Reported in House (RH)"}, URL, URL, "header_version_mismatch"),
        ({"congress": "117th"}, URL, URL, "missing_collection_header"),
        ({}, URL, URL + "?x", "redirected"),
        ({}, "https://www.govinfo.gov/content/pkg/BILLS-118hr7ih/html/OTHER.htm", URL, "url_not_a_bills"),
    ],
)
def test_problems_fail_closed(kwargs, url, final, problem):
    assert any(p.startswith(problem) for p in check_bill_document(url, final, bill(**kwargs)).problems)


def test_pilot_writes_records_and_quarantines_on_provenance_problem(tmp_path):
    other = "https://www.govinfo.gov/content/pkg/BILLS-118hr8ih/html/BILLS-118hr8ih.htm"
    html = lambda t: Response(200, {"content-type": "text/html"}, f"<html><body><pre>{t}</pre></body></html>".encode())  # noqa: E731
    routes = {
        "https://www.govinfo.gov/robots.txt": Response(404, {}, b""),
        URL: html(bill()),
        other: html(bill(cite="H.R. 8 Introduced in House (IH)", body=FILLER + "(c) 2019 Publisher")),
    }
    r = run_pilot(
        reg(tmp_path, allowed_hosts=["www.govinfo.gov"], allowed_content_types=["text/html"]),
        "s1", [URL, other], tmp_path / "w", FakeTransport(routes), PUBLIC, sleep=lambda s: None,
        doc_check=check_bill_document,
    )  # fmt: skip
    st = r["stages"]
    assert (st["extracted_ok"], st["provenance_quarantined"], st["in_review_queue"]) == (2, 1, 1)
    assert r["approved_documents"] == 0 and "approved" not in r["approval_status_counts"]
    recs = [DocumentRecord.model_validate_json(x) for x in (tmp_path / "w/records.jsonl").read_text().splitlines()]
    assert {x.approval_status.value for x in recs} == {"pending_review", "quarantined"}
    for x in recs:  # extracted text persisted and hash-linked
        text = (tmp_path / "w/extracted" / f"{x.raw_sha256}.txt").read_text(encoding="utf-8")
        assert hashlib.sha256(text.encode()).hexdigest() == x.extracted_sha256
        assert x.reviewer == "unknown" and x.license_id == "unknown"  # nothing asserted on a human's behalf
    checks = [json.loads(x) for x in (tmp_path / "w/provenance-checks.jsonl").read_text().splitlines()]
    assert sum(bool(c["problems"]) for c in checks) == 1
