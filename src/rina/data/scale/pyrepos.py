"""Pinned-commit Python documentation repositories (PEPs, Developer's Guide) for the F3-B programming domain.

Frame: a committed ``git ls-tree`` listing of the pinned commit (``research/f3b/frames/<source>.json``: commit, tree SHA-1, one blob
SHA-1 per file). Every fetched file must hash (git blob SHA-1) to its tree entry, which proves the revision actually served.
PEP rights are decided per document from its own Copyright section: only an explicit CC0-1.0 statement gets ``CC0-1.0``; a bare
"public domain" dedication is recorded with an explicit blocking problem (no supported license id; owner decision), never guessed.
Text is the reStructuredText source with deterministic markup stripping (``pydocs.rst_to_text``); the RFC-822 PEP header is removed
from the text and kept as metadata (authors, created date).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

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
PEPS_ID = "python-peps-02d07ca"
DEVGUIDE_ID = "python-devguide-7dcba58"
EXTRACTOR = f"{EXTRACTOR_PREFIX}:rst"
_PD_ONLY = "unsupported_license:public_domain_dedication_only(owner decision required)"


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


def pep_license(text: str) -> tuple[str, list[str], str]:
    """Returns (license_id, blocking problems, evidence string) from the document's own Copyright section."""
    sec = copyright_section(text)
    low = sec.lower()
    if "cc0-1.0-universal" in low or "cc0 1.0 universal" in low:
        return "CC0-1.0", [], f"copyright_section:{' '.join(sec.split())[:300]}"
    if "public domain" in low:
        return "unknown", [_PD_ONLY], f"copyright_section:{' '.join(sec.split())[:300]}"
    return (
        "unknown",
        ["no_copyright_statement_or_unrecognised"],
        f"copyright_section:{' '.join(sec.split())[:300] or 'absent'}",
    )


def pep_created(fields: dict[str, str]) -> str:
    m = re.match(r"(\d{1,2})-([A-Za-z]{3})-(\d{4})", fields.get("created", ""))
    if not m:
        return "unknown"
    mon = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"].index(m[2].lower()) + 1
    return f"{m[3]}-{mon:02d}-{int(m[1]):02d}"


def run(fetcher: CachedFetcher, cands: CandidateLog, extracted, *, source_id: str, raw_byte_budget: int) -> dict:
    frame = load_frame(source_id)
    repo, commit = frame["repo"], frame["commit"]
    raw = f"https://raw.githubusercontent.com/{repo}/{commit}"
    is_pep = source_id == PEPS_ID
    evid: dict[str, str] = {}
    if not is_pep:
        lb, lrec = fetcher.get(f"{raw}/LICENSE")
        evid["LICENSE"] = lrec.sha256
        if b"CC0 1.0 Universal" not in lb[:200]:
            raise RuntimeError("devguide LICENSE is not CC0 1.0 at the pinned commit")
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
            rights = (lev, f"raw_sha256:{rec.sha256}", f"git_blob_sha1:{ent['blob_sha1']}")
            attribution = f"{authors or 'unknown'}. {title}. Python Enhancement Proposals ({path.split('.')[0]}), created {created}. License: {lic}"
            auth_ev = (f"peps_commit:{commit}", f"header_authors:{authors}", f"created:{created}", f"pre_genai_basis:commit dated {frame['commit_date']}")  # fmt: skip
            author = authors or "unknown"
            pub = created
            notes = {"pep_status": fields.get("status", ""), "pep_type": fields.get("type", "")}
        else:
            lic, title = "CC0-1.0", path
            text, sect_authors = rst_to_text(src)
            rights = (f"devguide LICENSE (CC0 1.0 Universal) at pinned commit: sha256={evid['LICENSE']}", f"raw_sha256:{rec.sha256}", f"git_blob_sha1:{ent['blob_sha1']}")  # fmt: skip
            author = "Python Developer's Guide contributors"
            attribution = f"{author}. {path}. python/devguide at {commit[:12]}. CC0 1.0 Universal"
            auth_ev = (f"devguide_commit:{commit}", "sectionauthor lines: " + ("; ".join(sect_authors) if sect_authors else "none in file"), f"pre_genai_basis:commit dated {frame['commit_date']}")  # fmt: skip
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
                raw_bytes=rec.size, text_sha256=sha, text_chars=len(text), extraction_version=EXTRACTOR,
                retrieval_date=rec.retrieved_at, notes=notes,
            ).to_json()
        )  # fmt: skip
        stats["acquired"] += 1
        got += rec.size
        if stats["acquired"] % 50 == 0:
            log(f"{source_id}: {stats} raw_bytes={got}")
    stats["raw_bytes"] = got
    return stats
