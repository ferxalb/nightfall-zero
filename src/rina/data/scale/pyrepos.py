"""Pinned-commit programming-documentation repositories for the F3-B programming domain (PEPs, Developer's Guide, and the five
sources prepared under the F3-B1 license authorization: Rust book/reference, Django docs, NumPy docs, PostgreSQL docs).

Frame: a committed ``git ls-tree`` listing of the pinned commit (``research/f3b/frames/<source>.json``: commit, tree SHA-1, one blob
SHA-1 per file). Every fetched file must hash (git blob SHA-1) to its tree entry, which proves the revision actually served.
PEP rights are decided per document from its own Copyright section: only an explicit CC0-1.0 statement gets ``CC0-1.0``; a bare
"public domain" dedication is recorded with an explicit blocking problem (no supported license id; owner decision), never guessed.
Text is the reStructuredText source with deterministic markup stripping (``pydocs.rst_to_text``); the RFC-822 PEP header is removed
from the text and kept as metadata (authors, created date).
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from dataclasses import dataclass
from pathlib import Path

from rina.data.provenance.hetero_rule import (
    COPYRIGHT_NOTICE_PREFIX,
    LICENSE_TEXT_PREFIX,
    NOTICE_REQUIRED,
    PEP_PD_DEDICATION,
)
from rina.data.scale.common import (
    EXTRACTOR_PREFIX,
    GENAI_CUTOFF,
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
from rina.data.scale.pydocs import rst_to_text

FRAMES = Path("research/f3b/frames")
LICENSE_TEXTS = Path("research/f3b/license-evidence/texts")
PEPS_ID = "python-peps-02d07ca"
DEVGUIDE_ID = "python-devguide-7dcba58"
RUST_BOOK_ID = "rust-book-72b2348"
RUST_REF_ID = "rust-reference-b17be54"
DJANGO_ID = "django-docs-0db8bf3"
NUMPY_ID = "numpy-docs-557a752"
POSTGRES_ID = "postgresql-docs-d74a366"


@dataclass(frozen=True)
class RepoSource:
    source_id: str
    repo: str
    commit: str
    pattern: str  # paths of the frame (regex on the repository path)
    exclude: str  # paths dropped from the frame before acquisition (release notes, tables of contents, ...)
    extractor: str  # rst | md | sgml (PEPs use rst after header removal)
    license_id: str  # SPDX id, or the internal PEP id decided per document
    author: str
    license_files: tuple[
        str, ...
    ] = ()  # paths whose bytes are the license evidence (listed with blob SHA-1 in the frame)
    note: str = ""  # third-party exclusions read in the repository, kept in the evidence


SPECS: dict[str, RepoSource] = {
    s.source_id: s
    for s in (
        RepoSource(PEPS_ID, "python/peps", "02d07ca846c48e8fe87ac640a2795410ec672d9e", r"^pep-\d{4}\.(rst|txt)$", "^$", "rst", "per-document", ""),
        RepoSource(DEVGUIDE_ID, "python/devguide", "7dcba58da8005e87929f8d3397a1f46ed5ade317", r"\.rst$", "^$", "rst", "CC0-1.0", "Python Developer's Guide contributors"),  # fmt: skip
        RepoSource(
            RUST_BOOK_ID, "rust-lang/book", "72b2348d78082d6a09a666a64578655efbdc17c3", r"^src/.*\.md$", r"^src/(SUMMARY|title-page)\.md$",
            "md", "MIT", "The Rust Project Developers", ("LICENSE-MIT", "LICENSE-APACHE", "COPYRIGHT"),
            "Dual MIT OR Apache-2.0 at the recipient's option (COPYRIGHT); MIT elected, both texts retained. COPYRIGHT lists third-party packages (miniz, LLVM, ...) that are code paths outside src/*.md.",
        ),
        RepoSource(
            RUST_REF_ID, "rust-lang/reference", "b17be545ef74614a408b1fe3ebc6aa8fa4c1e9bf", r"^src/.*\.md$", r"^src/SUMMARY\.md$",
            "md", "MIT", "The Rust Project Developers", ("LICENSE-MIT", "LICENSE-APACHE"),
            "Dual MIT OR Apache-2.0 at the recipient's option; MIT elected, both texts retained. The repository has no COPYRIGHT file at this commit.",
        ),
        RepoSource(
            DJANGO_ID, "django/django", "0db8bf3d60f7a027391ce89555bdb4a95ad0a227", r"^docs/.*\.txt$", r"^docs/(releases|_ext|man)/",
            "rst", "BSD-3-Clause", "Django Software Foundation and individual contributors", ("LICENSE", "LICENSE.python"),
            "LICENSE is BSD-3-Clause. LICENSE.python carries Python standard-library notices for code included in Django, kept as evidence; release notes (docs/releases) are excluded from the frame.",
        ),
        RepoSource(
            NUMPY_ID, "numpy/numpy", "557a752db3aa7cd4f34746a53ee011a33b6a86bc", r"^doc/source/.*\.rst$", r"^doc/source/(release/|license\.rst)",
            "rst", "BSD-3-Clause", "NumPy Developers", ("LICENSE.txt", "LICENSES_bundled.txt"),
            "LICENSE.txt is BSD-3-Clause. LICENSES_bundled.txt lists compatibly licensed bundled libraries that live in code paths, not in doc/source; release notes are excluded from the frame.",
        ),
        RepoSource(
            POSTGRES_ID, "postgres/postgres", "d74a366aa2fa3f11fc4fbd1b2817ac252f6f9ba4", r"^doc/src/sgml/(ref/)?[^/]+\.sgml$",
            r"^doc/src/sgml/(release.*|filelist|postgres|ref/allfiles)\.sgml$", "sgml", "PostgreSQL", "PostgreSQL Global Development Group", ("COPYRIGHT",),
            "COPYRIGHT is the PostgreSQL License (Portions Copyright PostgreSQL Global Development Group and Regents of the University of California); release-note files are excluded from the frame.",
        ),
    )
}  # fmt: skip
EXTRACTOR = f"{EXTRACTOR_PREFIX}:rst"
_MD_COMMENT = re.compile(r"<!--.*?-->", re.S)
_MD_INCLUDE = re.compile(r"^\s*\{\{#[^}]*\}\}\s*$", re.M)
_SGML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_SGML_TAG = re.compile(r"</?[A-Za-z][^>]*>")


def md_to_text(src: str) -> str:
    """Deterministic Markdown cleanup: HTML comments and mdBook include directives are removed; prose and code stay unchanged."""
    text = _MD_INCLUDE.sub("", _MD_COMMENT.sub("", src))
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def sgml_to_text(src: str) -> str:
    """Deterministic DocBook/SGML text: comments and tags are dropped, the five XML entities decoded, custom entities (&version;) removed."""
    text = _SGML_TAG.sub("", _SGML_COMMENT.sub("", src))
    text = html.unescape(re.sub(r"&(?!(?:lt|gt|amp|quot|apos);)[A-Za-z][\w.-]*;", "", text))
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", text)).strip() + "\n"


EXTRACTORS = {"rst": f"{EXTRACTOR_PREFIX}:rst", "md": f"{EXTRACTOR_PREFIX}:md", "sgml": f"{EXTRACTOR_PREFIX}:sgml"}


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()  # noqa: S324 - git object id, not security


def load_frame(source_id: str) -> dict:
    return json.loads((FRAMES / f"{source_id}.json").read_text(encoding="utf-8"))


def split_pep(text: str) -> tuple[dict[str, str], str]:
    """RFC-822 style header (until the first blank line) -> (fields, body)."""
    head, _, body = text.partition("\n\n")
    fields: dict[str, str] = {}
    key = ""
    for line in head.splitlines():
        m = re.match(r"^([A-Za-z-]+):\s*(.*)$", line)
        if m:
            key = m[1].lower()
            fields[key] = m[2].strip()
        elif key and line.startswith((" ", "\t")):
            fields[key] += " " + line.strip()
    return fields, body


def authors_from_header(value: str) -> str:
    names = [re.sub(r"\s*<[^>]*>", "", a).strip() for a in value.split(",")]
    return "; ".join(n for n in names if n)


def copyright_section(text: str) -> str:
    m = re.search(r"\nCopyright\n[=-]{3,}\n(.*?)(?=\n\.\. |\Z)", text, re.S)
    return m[1].strip() if m else ""


def pep_license(text: str) -> tuple[str, list[str], list[str]]:
    """(license_id, blocking problems, rights evidence) from the document's OWN Copyright section, preserved verbatim (<= 1000 chars).

    CC0-1.0 only when the section names CC0 explicitly; a section that only says "public domain" gets the distinct internal id and is
    never relabelled CC0; anything else stays unknown and blocked."""
    sec = copyright_section(text)
    low = sec.lower()
    ev = [
        f"copyright_section:{' '.join(sec.split())[:1000] or 'absent'}",
        f"copyright_section_sha256:{hashlib.sha256(sec.encode()).hexdigest()}",
    ]
    if "cc0-1.0-universal" in low or "cc0 1.0 universal" in low:
        return "CC0-1.0", [], ev
    if "public domain" in low:
        return PEP_PD_DEDICATION, [], ev
    return "unknown", ["no_copyright_statement_or_unrecognised"], ev


def pep_created(fields: dict[str, str]) -> str:
    m = re.match(r"(\d{1,2})-([A-Za-z]{3})-(\d{4})", fields.get("created", ""))
    if not m:
        return "unknown"
    mon = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"].index(m[2].lower()) + 1
    return f"{m[3]}-{mon:02d}-{int(m[1]):02d}"


def license_evidence(fetcher: CachedFetcher, raw: str, spec: RepoSource, frame: dict) -> tuple[list[str], str]:
    """Fetch the pinned license files, require blob SHA-1 equality with the frame, return (rights evidence strings, copyright notice)."""
    listed = {e["path"]: e for e in frame.get("license_files", [])}
    out: list[str] = []
    for path in spec.license_files:
        data, rec = fetcher.get(f"{raw}/{path}")
        want = listed.get(path)
        if want is not None and (git_blob_sha1(data) != want["blob_sha1"] or rec.sha256 != want["sha256"]):
            raise RuntimeError(f"license file {path} differs from the committed evidence")
        out.append(f"license_file:{path}@{git_blob_sha1(data)}")
        out.append(f"{LICENSE_TEXT_PREFIX}{rec.sha256}")
        if path.startswith("LICENSE") or path == "COPYRIGHT":
            if spec.source_id == DEVGUIDE_ID and b"CC0 1.0 Universal" not in data[:200]:
                raise RuntimeError("devguide LICENSE is not CC0 1.0 at the pinned commit")
    notice = frame.get("copyright_notice", "")
    if spec.license_id in NOTICE_REQUIRED:
        if not notice:
            raise RuntimeError("frame lacks the copyright notice required by the license")
        out.append(f"{COPYRIGHT_NOTICE_PREFIX}{notice}")
    if spec.note:
        out.append(f"third_party_and_election_note:{spec.note}")
    return out, notice


def extract(spec: RepoSource, src: str) -> tuple[str, list[str]]:
    if spec.extractor == "md":
        return md_to_text(src), []
    if spec.extractor == "sgml":
        return sgml_to_text(src), []
    return rst_to_text(src)


def run(fetcher: CachedFetcher, cands: CandidateLog, extracted, *, source_id: str, raw_byte_budget: int) -> dict:
    spec, frame = SPECS[source_id], load_frame(source_id)
    repo, commit = frame["repo"], frame["commit"]
    if (spec.repo, spec.commit) != (repo, commit):
        raise RuntimeError("frame does not match the registered pinned revision")
    raw = f"https://raw.githubusercontent.com/{repo}/{commit}"
    is_pep = source_id == PEPS_ID
    lic_ev: list[str] = []
    if not is_pep:
        lic_ev, _ = license_evidence(fetcher, raw, spec, frame)
    ext = EXTRACTORS[spec.extractor]
    got = sum(c["raw_bytes"] for c in cands.read() if c["stage"] == "acquired")
    stats = {"frame_files": len(frame["files"]), "acquired": 0, "failed": 0, "blob_sha_mismatch": 0}
    for ent in sorted(frame["files"], key=lambda e: rank(SEED, e["path"])):
        path = ent["path"]
        if got >= raw_byte_budget:
            break
        if path in cands.done:
            continue
        url = f"{raw}/{path}"
        common = dict(
            source_id=source_id, domain="programming", unit_id=path, title=path,
            canonical_url=f"https://github.com/{repo}/blob/{commit}/{path}", family_key=f"{source_id}:{path}",
            acquisition_method=f"raw.githubusercontent.com at pinned commit {commit}; frame = git ls-tree (research/f3b/frames)",
            revision=f"{repo}@{commit}:{ent['blob_sha1']}",
        )  # fmt: skip
        try:
            data, rec = fetcher.get(url)
            src = data.decode("utf-8")
        except (Quarantined, UnicodeDecodeError, RuntimeError) as exc:
            stats["failed"] += 1
            cands.append(
                Candidate(
                    **common, problems=(f"fetch_or_decode_failed({type(exc).__name__})",), stage="prefetch_rejected"
                ).to_json()
            )
            continue  # fmt: skip
        if git_blob_sha1(data) != ent["blob_sha1"]:
            stats["blob_sha_mismatch"] += 1
            cands.append(Candidate(**common, problems=("git_blob_sha1_differs_from_pinned_tree",), raw={url: rec.sha256}, raw_bytes=rec.size, stage="prefetch_rejected").to_json())  # fmt: skip
            continue
        problems: list[str] = []
        base_ev = (f"raw_sha256:{rec.sha256}", f"git_blob_sha1:{ent['blob_sha1']}")
        if is_pep:
            fields, body = split_pep(src)
            lic, lprobs, lev = pep_license(src)
            problems += lprobs
            authors = authors_from_header(fields.get("author", ""))
            created = pep_created(fields)
            if not authors:
                problems.append("no_named_authors")
            if created == "unknown" or created > GENAI_CUTOFF:
                problems.append(f"created_after_cutoff_or_missing({created})")
            title = fields.get("title") or path
            text, _ = rst_to_text(f"{title}\n{'=' * len(title)}\n\n{body}")
            rights = (*lev, *base_ev)
            attribution = f"{authors or 'unknown'}. {title}. Python Enhancement Proposals ({path.split('.')[0]}), created {created}. License: {lic}"
            auth_ev = (f"peps_commit:{commit}", f"header_authors:{authors}", f"created:{created}", f"pre_genai_basis:commit dated {frame['commit_date']}")  # fmt: skip
            author, pub = authors or "unknown", created
            notes = {"pep_status": fields.get("status", ""), "pep_type": fields.get("type", "")}
        else:
            lic, title = spec.license_id, path
            text, sect_authors = extract(spec, src)
            rights = (*lic_ev, *base_ev)
            author = spec.author
            attribution = f"{author}. {path}. {repo} at {commit[:12]}. License: {lic}; notice and license text retained in the evidence"
            auth_ev = (f"repo_commit:{repo}@{commit}", "sectionauthor lines: " + ("; ".join(sect_authors) if sect_authors else "none in file"), f"pre_genai_basis:commit dated {frame['commit_date']}")  # fmt: skip
            pub = frame["commit_date"][:10]
            notes = {}
        problems += rights_problems(text) + pii_problems(text)
        if len(text.strip()) == 0:
            problems.append("empty_after_extraction")
        sha = write_text(extracted, text)
        cands.append(
            Candidate(
                **common, publication_date=pub, author=author, license_id=lic, language="en", attribution=attribution,
                rights_evidence=rights, authorship_evidence=auth_ev, problems=tuple(problems), raw={url: rec.sha256},
                raw_bytes=rec.size, text_sha256=sha, text_chars=len(text), extraction_version=ext,
                retrieval_date=rec.retrieved_at, notes=notes,
            ).to_json()
        )  # fmt: skip
        stats["acquired"] += 1
        got += rec.size
        if stats["acquired"] % 50 == 0:
            log(f"{source_id}: {stats} raw_bytes={got}")
    stats["raw_bytes"] = got
    return stats
