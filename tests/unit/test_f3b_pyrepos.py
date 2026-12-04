# ruff: noqa: E501
"""PEP/devguide adapter: pure functions on test-only strings (no network, no corpus text)."""

from rina.data.scale import pyrepos as pr

PEP = """PEP: 9999
Title: Test Only Proposal
Author: Ada Example <ada@example.invalid>,
        Grace Example <grace@example.invalid>
Status: Final
Created: 05-Mar-2019

Abstract
========

Body text.

Copyright
=========

This document is placed in the public domain or under the
CC0-1.0-Universal license, whichever is more permissive.

..
   Local Variables:
"""


def test_git_blob_sha1_matches_git_definition():
    assert pr.git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"  # git hash-object of "hello\n"


def test_header_split_authors_and_created_date():
    fields, body = pr.split_pep(PEP)
    assert fields["title"] == "Test Only Proposal" and body.startswith("Abstract")
    assert pr.authors_from_header(fields["author"]) == "Ada Example; Grace Example"
    assert pr.pep_created(fields) == "2019-03-05" and pr.pep_created({"created": "bad"}) == "unknown"


def test_license_decided_per_document_never_guessed():
    assert pr.pep_license(PEP)[:2] == ("CC0-1.0", [])
    pd_only = PEP.replace(
        "or under the\nCC0-1.0-Universal license, whichever is more permissive.", "(dedicated by the author)."
    )
    lic, problems, _ = pr.pep_license(pd_only)
    assert lic == "unknown" and problems == [pr._PD_ONLY]
    lic, problems, _ = pr.pep_license("Abstract\n========\n\nNo statement.\n")
    assert lic == "unknown" and problems == ["no_copyright_statement_or_unrecognised"]


def test_committed_frames_are_pinned_and_complete():
    for sid, n in ((pr.PEPS_ID, 599), (pr.DEVGUIDE_ID, 53)):
        fr = pr.load_frame(sid)
        assert len(fr["files"]) == n and len(fr["commit"]) == 40 and len(fr["tree_sha1"]) == 40
        assert all(len(f["blob_sha1"]) == 40 for f in fr["files"]) and fr["commit_date"] < "2022-11-30T24"
