"""CPython documentation adapter, pinned to an immutable commit (v3.10.0, 2021-10-04).

Frame: pages reachable from ``Doc/contents.rst`` through ``toctree`` directives of index pages (leaf-page toctrees are not
followed; documented frame limitation), excluding legal/changelog pages. Sample: global SHA-256 rank until a raw-byte budget.
Text is the reStructuredText source with deterministic markup stripping (no rewriting of prose).
"""

from __future__ import annotations

import posixpath
import re

from rina.data.scale.common import (
    EXTRACTOR_PREFIX,
    SEED,
    CachedFetcher,
    Candidate,
    CandidateLog,
    Quarantined,
    log,
    pii_problems,
    rank,
    rights_problems,
    write_text,
)

SOURCE_ID = "cpython-docs-v3-10-0"
COMMIT = "b494f5935c92951e75597bfe1c8b1f3112fec270"  # git ls-remote refs/tags/v3.10.0^{} on 2026-12-03
RAW = f"https://raw.githubusercontent.com/python/cpython/{COMMIT}"
EXTRACTOR = f"{EXTRACTOR_PREFIX}:rst"
EXCLUDE = re.compile(
    r"(^|/)(license|copyright|about|bugs|contents|glossary)\.rst$|^Doc/whatsnew/|^Doc/(distutils|install)/"
)
LICENSE_FILES = ("LICENSE", "Doc/license.rst", "Doc/copyright.rst")
_TOC = re.compile(r"^\.\. toctree::\s*$")
_DROP_DIRECTIVES = re.compile(
    r"^\.\. (?:index|module|currentmodule|sectionauthor|moduleauthor|highlight|include|literalinclude|only|"
    r"toctree|tabularcolumns|default-role|rst-class|c:namespace[\w-]*|cpp:namespace[\w-]*|testsetup|testcleanup|"
    r"audit-event-table|impl-detail|_[\w.-]+):.*$|^\.\. _[^:]+:\s*$|^\.\.\s*$|^\.\. (?:\[[^\]]+\]|\|[^|]+\|).*$"
)
_ROLE = re.compile(r":(?:[a-z]+:)?[a-z]+:`([^`]*)`")


def doc_url(path: str) -> str:
    return f"{RAW}/{path}"


def toctree_children(path: str, text: str) -> list[str]:
    base = posixpath.dirname(path)
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        if _TOC.match(lines[i]):
            i += 1
            while i < len(lines) and (not lines[i].strip() or lines[i].startswith((" ", "\t"))):
                s = lines[i].strip()
                i += 1
                if not s or s.startswith(":") or "*" in s:
                    continue
                m = re.match(r"^.*<([^>]+)>$", s)
                entry = m[1] if m else s
                out.append(
                    posixpath.normpath(posixpath.join(base, entry if entry.endswith(".rst") else entry + ".rst"))
                )
        else:
            i += 1
    return out


def rst_to_text(src: str) -> tuple[str, list[str]]:
    """Strip reST markup deterministically. Returns (text, author_lines)."""
    authors, out, skip_block = [], [], False
    for line in src.splitlines():
        m = re.match(r"^\.\. (?:section|module)author:: (.+)$", line)
        if m:
            authors.append(m[1].strip())
        if skip_block:
            if line.strip() and not line.startswith((" ", "\t")):
                skip_block = False
            else:
                continue
        if _TOC.match(line):
            skip_block = True
            continue
        if _DROP_DIRECTIVES.match(line):
            if line.startswith((".. include::", ".. literalinclude::")):
                skip_block = False
            continue
        m = re.match(r"^(\s*)\.\. (?:[\w:+-]+)::\s*(.*)$", line)  # directive line: keep its argument (signature/title)
        if m:
            if m[2].strip():
                out.append(m[1] + m[2])
            continue
        if re.match(r"^\s*:[\w-]+:(\s.*)?$", line) and not re.match(r"^\s*:[\w-]+:`", line):
            continue  # directive option line (":noindex:")
        out.append(line)
    text = "\n".join(out)
    text = _ROLE.sub(lambda m: re.sub(r"^[~!]", "", re.sub(r"\s*<[^>]*>$", "", m[1])), text)
    text = re.sub(r"``([^`]+)``", r"\1", text)
    text = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"\1", text)
    text = re.sub(r"`([^`<]+?)(?:\s*<[^>]*>)?`_{1,2}", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n", authors


def run(fetcher: CachedFetcher, cands: CandidateLog, extracted, *, raw_byte_budget: int) -> dict:
    # frame: contents.rst -> section index pages -> children
    root_bytes, _ = fetcher.get(doc_url("Doc/contents.rst"))
    # frame: contents.rst -> section pages (depth 1) -> category/module pages (depth 2) -> leaf modules (depth 3, not fetched
    # for discovery). Pages fetched while discovering stay archived as frame evidence.
    frame: set[str] = set()
    level = toctree_children("Doc/contents.rst", root_bytes.decode())
    for _depth in (1, 2):
        nxt: list[str] = []
        for page in sorted(set(level)):
            if page in frame or not page.startswith("Doc/"):
                continue
            try:
                pbytes, _ = fetcher.get(doc_url(page))
            except Quarantined:
                continue
            frame.add(page)
            nxt += toctree_children(page, pbytes.decode("utf-8", "replace"))
        level = nxt
    frame.update(p for p in level if p.startswith("Doc/"))
    frame_pages = sorted(p for p in frame if not EXCLUDE.search(p))
    evid = {}
    for f in LICENSE_FILES:
        b, r = fetcher.get(doc_url(f))
        evid[f] = r.sha256
    got = sum(c["raw_bytes"] for c in cands.read() if c["stage"] == "acquired")
    stats = {
        "frame_pages": len(frame_pages),
        "excluded_by_rule": len(frame) - len(frame_pages),
        "acquired": 0,
        "failed": 0,
    }
    for path in sorted(frame_pages, key=lambda p: rank(SEED, p)):
        if got >= raw_byte_budget:
            break
        if path in cands.done:
            continue
        url = doc_url(path)
        stratum = path.split("/")[1]
        common = dict(
            source_id=SOURCE_ID,
            domain="programming",
            canonical_url=f"https://github.com/python/cpython/blob/{COMMIT}/{path}",
            family_key=f"pydocs:{path}",
            unit_id=path,
            title=path,
            acquisition_method="raw.githubusercontent.com at pinned commit (git ls-remote refs/tags/v3.10.0^{})",
            revision=f"cpython@{COMMIT}",
        )
        try:
            data, rec = fetcher.get(url)
            text, authors = rst_to_text(data.decode("utf-8"))
        except (Quarantined, UnicodeDecodeError, RuntimeError) as exc:
            stats["failed"] += 1
            cands.append(
                Candidate(
                    **common, problems=(f"fetch_or_decode_failed({type(exc).__name__})",), stage="prefetch_rejected"
                ).to_json()
            )
            continue
        problems = rights_problems(text) + pii_problems(text)
        sha = write_text(extracted, text)
        cands.append(
            Candidate(
                **common,
                publication_date="2021-10-04",
                author="Python Software Foundation and contributors",
                license_id="PSF-2.0",
                language="en",
                attribution="Copyright (c) Python Software Foundation and contributors; Python documentation, PSF License (Doc/license.rst)",
                rights_evidence=(
                    "Doc/license.rst + Doc/copyright.rst + LICENSE at pinned commit: "
                    + ", ".join(f"{k}={v}" for k, v in evid.items()),
                    f"raw_sha256:{rec.sha256}",
                ),
                authorship_evidence=(
                    f"cpython_commit:{COMMIT}",
                    "sectionauthor/moduleauthor lines: " + ("; ".join(authors) if authors else "none in file"),
                    "pre_genai_basis:commit tag v3.10.0 dated 2021-10-04",
                ),
                problems=tuple(problems),
                raw={url: rec.sha256},
                raw_bytes=rec.size,
                text_sha256=sha,
                text_chars=len(text),
                extraction_version=EXTRACTOR,
                retrieval_date=rec.retrieved_at,
                notes={"stratum": stratum},
            ).to_json()
        )
        stats["acquired"] += 1
        got += rec.size
        if stats["acquired"] % 25 == 0:
            log(f"pydocs: {stats} raw_bytes={got}")
    stats["raw_bytes"] = got
    return stats
