# ruff: noqa: E501
"""Pinned-repository adapter and F3-B1 license support: pure functions on test-only strings and the committed frames (no network, no corpus text)."""

import hashlib

from rina.data.provenance import hetero_rule as hr
from rina.data.scale import admission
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


def test_pep_license_cc0_only_when_the_pep_names_cc0_and_statement_is_preserved():
    lic, problems, ev = pr.pep_license(PEP)
    assert (
        (lic, problems) == ("CC0-1.0", [])
        and "CC0-1.0-Universal" in ev[0]
        and ev[1].startswith("copyright_section_sha256:")
    )
    pd_only = PEP.replace(
        "or under the\nCC0-1.0-Universal license, whichever is more permissive.", "(dedicated by the author)."
    )
    lic, problems, ev = pr.pep_license(pd_only)
    assert lic == hr.PEP_PD_DEDICATION != "CC0-1.0" and problems == [] and "placed in the public domain" in ev[0]
    assert pr.pep_license("Abstract\n========\n\nNo statement.\n")[:2] == (
        "unknown",
        ["no_copyright_statement_or_unrecognised"],
    )


def test_license_policy_extension_is_exactly_the_authorized_set():
    new = {"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "PostgreSQL", hr.PEP_PD_DEDICATION}
    assert new <= hr.SUPPORTED_LICENSES and hr.NOTICE_REQUIRED == {
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "Apache-2.0",
        "PostgreSQL",
    }
    assert hr.PEP_PD_DEDICATION not in {"CC0-1.0", "CC0"} and "GPL-2.0-only" not in hr.SUPPORTED_LICENSES


def test_every_registered_pinned_source_has_a_draft_rule_spec_inside_the_supported_licenses():
    assert set(pr.SPECS) <= set(admission.SOURCES)
    for sid in pr.SPECS:
        assert set(admission.SOURCES[sid]["allowed"]) <= hr.SUPPORTED_LICENSES


def test_committed_frames_are_pinned_complete_and_license_evidence_hashes_match():
    for sid, spec in pr.SPECS.items():
        fr = pr.load_frame(sid)
        assert (fr["repo"], fr["commit"]) == (spec.repo, spec.commit) and len(fr["tree_sha1"]) == 40 and fr["files"]
        assert all(len(f["blob_sha1"]) == 40 for f in fr["files"]) and fr["commit_date"] < "2022-12-01"
        for lic in fr.get("license_files", []):
            text = (pr.LICENSE_TEXTS / f"{lic['sha256']}.txt").read_bytes()
            assert hashlib.sha256(text).hexdigest() == lic["sha256"] and len(text) == lic["bytes"]
        if spec.license_id in hr.NOTICE_REQUIRED:
            assert fr["copyright_notice"] and {x["path"] for x in fr["license_files"]} == set(spec.license_files)
    assert len(pr.load_frame(pr.PEPS_ID)["files"]) == 599 and len(pr.load_frame(pr.DEVGUIDE_ID)["files"]) == 53


def test_markdown_and_sgml_extractors_are_deterministic_cleanup_only():
    md = "# T\n\n<!-- hidden -->\n{{#include listings/x.rs}}\n\nProse `code`.\n\n\n\nEnd\n"
    assert pr.md_to_text(md) == "# T\n\nProse `code`.\n\nEnd\n"
    sg = '<sect1 id="a"><title>Use &version; x &lt; y</title><!-- c --><para>Text &amp; more</para></sect1>\n'
    assert pr.sgml_to_text(sg) == "Use  x < yText & more\n"
