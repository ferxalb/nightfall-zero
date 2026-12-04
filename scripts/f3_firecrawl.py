"""Archive registered HTML and import Firecrawl intake records into the F3 candidate log."""

from __future__ import annotations

import argparse
import fcntl
import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from rina.data.acquisition.sources import SourceRegistry
from rina.data.acquisition.store import RawStore
from rina.data.scale.common import (
    CachedFetcher,
    Candidate,
    CandidateLog,
    pii_problems,
    rights_problems,
    sha256_bytes,
    write_text,
)

MAX_RECORD_BYTES = 64 * 1024 * 1024


class Evidence(BaseModel):
    """Human evidence about this exact pair of HTML and extracted Markdown."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    raw_sha256: str
    text_sha256: str
    domain: str = Field(min_length=1)
    title: str = Field(min_length=1)
    family_key: str = Field(min_length=1)
    publication_date: str = Field(min_length=1)
    author: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    license_id: str = Field(min_length=1)
    language: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    rights_evidence: tuple[str, ...] = Field(min_length=1)
    authorship_evidence: tuple[str, ...] = Field(min_length=1)
    extraction_evidence: str = Field(min_length=1)


def ingest(row: dict, evidence: Evidence, registry: SourceRegistry, work: Path) -> Candidate:
    source = registry.get(row["source_id"])
    url = row["canonical_url"]
    final_url = row["final_url"] or url
    text = row["text"]
    digest = sha256_bytes(text.encode())
    if (
        row["stage"] != "quarantine"
        or not text.strip()
        or digest != row["text_sha256"]
        or digest != evidence.text_sha256
        or not re.fullmatch(r"[0-9a-f]{64}", row["response_sha256"])
    ):
        raise ValueError("invalid Firecrawl record or evidence does not match its Markdown")

    root = work / source.source_id
    store = RawStore(root)
    capture = next(
        (
            r
            for r in store.records()
            if r.status == "archived"
            and r.source_id == source.source_id
            and r.url == url
            and r.final_url == final_url
            and r.sha256 == evidence.raw_sha256
        ),
        None,
    )
    if (
        capture is None
        or capture.content_type not in {"text/html", "application/xhtml+xml"}
        or capture.content_type not in source.allowed_content_types
        or not 0 < capture.size <= source.max_bytes
    ):
        raise ValueError("independently archived HTML matching the capture and evidence is required")
    raw = store.raw_path(capture.sha256)
    if raw.stat().st_size != capture.size or sha256_bytes(raw.read_bytes()) != capture.sha256:
        raise ValueError("archived HTML integrity check failed")

    metadata = evidence.model_dump(exclude={"raw_sha256", "text_sha256", "extraction_evidence"})
    candidate = Candidate(
        **metadata,
        source_id=source.source_id,
        unit_id="firecrawl-" + sha256_bytes(json.dumps([url, capture.sha256, digest]).encode()),
        canonical_url=url,
        acquisition_method="registered HTTPS acquisition + independently reviewed Firecrawl Markdown",
        problems=tuple(rights_problems(text) + pii_problems(text)),
        raw={url: capture.sha256},
        raw_bytes=capture.size,
        text_sha256=digest,
        text_chars=len(text),
        retrieval_date=capture.retrieved_at,
        extraction_version="rina-firecrawl-intake/1",
        notes={
            "response_sha256": row["response_sha256"],
            "final_url": final_url,
            "engine": row["engine"],
            "extraction_evidence": evidence.extraction_evidence,
        },
    )
    with (root / ".firecrawl.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        log = CandidateLog(root / "candidates.jsonl")
        if candidate.unit_id not in log.done:
            write_text(root / "extracted", text)
            log.append(candidate.to_json())
        elif not any(previous == candidate.to_json() for previous in log.read()):
            raise ValueError("existing candidate has different evidence")
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path("data/registry/sources.yaml"))
    parser.add_argument("--work", type=Path, default=Path("data/f3"))
    commands = parser.add_subparsers(dest="command", required=True)
    archive = commands.add_parser("archive")
    archive.add_argument("source")
    archive.add_argument("url")
    load = commands.add_parser("import")
    load.add_argument("record", type=Path)
    load.add_argument("evidence", type=Path)
    args = parser.parse_args()
    registry = SourceRegistry.load(args.registry)
    if args.command == "archive":
        source = registry.get(args.source)
        _, record = CachedFetcher(RawStore(args.work / source.source_id), source).get(args.url)
        print(json.dumps({"raw_sha256": record.sha256, "final_url": record.final_url}))
    else:
        with args.record.open("rb") as stream:
            payload = stream.read(MAX_RECORD_BYTES + 1)
        if len(payload) > MAX_RECORD_BYTES:
            parser.error("intake record exceeds 64 MiB")
        candidate = ingest(
            json.loads(payload), Evidence.model_validate_json(args.evidence.read_bytes()), registry, args.work
        )
        print(json.dumps({"source_id": candidate.source_id, "unit_id": candidate.unit_id}))


if __name__ == "__main__":
    main()
