"""Recover visible code listings from the pinned Rust Book with its original mdBook.

Only write a versioned quarantine work root. The generated candidate files can
be processed by the normal corpus pipeline before a fresh human review.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from rina.data.acquisition.sources import SourceRegistry
from rina.data.quality.checks import assess
from rina.data.scale.common import Candidate, CandidateLog, pii_problems, rights_problems, write_text
from rina.data.scale.pyrepos import RUST_BOOK_ID, SPECS, git_blob_sha1, load_frame, md_to_text

VERSION = "mdbook-0.4.21-markdown-visible/1"
MDBOOK_SHA256 = "04d1d2d420e286f2d1ed37443fe3412be698df55b89cd369115a3f234bcf07bc"
INCLUDE = re.compile(r"(?<!\\)\{\{#(?:rustdoc_)?include\s+([^\s}]+)\s*\}\}")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def visible_markdown(text: str) -> str:
    """Mirror mdBook's hidden-line handling in explicitly marked Rust fences."""
    output, delimiter, rust = [], "", False
    for line in text.splitlines(keepends=True):
        fence = FENCE.fullmatch(line.rstrip("\r\n"))
        if fence:
            marker, suffix = fence.groups()
            if not delimiter:
                delimiter = marker
                rust = suffix.strip().split(",", 1)[0] == "rust"
            elif marker.startswith(delimiter) and not suffix.strip():
                delimiter, rust = "", False
            output.append(line)
        elif rust and (body := line.lstrip()).startswith("#"):
            if body.startswith("##"):
                output.append(line[: len(line) - len(body)] + body[1:])
            elif body.startswith(("#!", "#[")):
                output.append(line)
        else:
            output.append(line)
    return "".join(output)


def git(checkout: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(checkout), *args], timeout=60)  # noqa: S603, S607 - fixed Git commands and the registered revision


def quarantine(checkout: Path, mdbook: Path, destination: Path) -> dict:
    SourceRegistry.load(Path("data/registry/sources.yaml")).get(RUST_BOOK_ID)
    spec, frame = SPECS[RUST_BOOK_ID], load_frame(RUST_BOOK_ID)
    if frame["commit"] != spec.commit or frame["repo"] != spec.repo:
        raise ValueError("source frame disagrees with the registered Rust Book revision")
    if git(checkout, "rev-parse", f"{spec.commit}^{{tree}}").decode().strip() != frame["tree_sha1"]:
        raise ValueError("checkout commit tree disagrees with the committed frame")
    if sha(mdbook.read_bytes()) != MDBOOK_SHA256:
        raise ValueError("expected the official Linux x86-64 mdBook 0.4.21 release binary")

    source = destination / RUST_BOOK_ID
    source.mkdir(parents=True, exist_ok=False)
    candidate_log = CandidateLog(source / "candidates.jsonl")
    stats = Counter()
    with tempfile.TemporaryDirectory(prefix="rina-rustbook-") as temp:
        book = Path(temp) / "upstream"
        book.mkdir()
        with tarfile.open(fileobj=io.BytesIO(git(checkout, "archive", spec.commit))) as archive:
            archive.extractall(book, filter="data")  # noqa: S202 - use Python's path and type filter
        licensed = []
        for file in frame["license_files"]:
            data = (book / file["path"]).read_bytes()
            if git_blob_sha1(data) != file["blob_sha1"] or sha(data) != file["sha256"]:
                raise ValueError("license bytes disagree with the committed frame")
            licensed.append(f"license_text_sha256:{file['sha256']}")
        rights = (*licensed, f"copyright_notice:{frame['copyright_notice']}", spec.note)
        rendered = Path(temp) / "rendered"
        env = {"PATH": os.defpath, "MDBOOK_OUTPUT__MARKDOWN": "{}", "RUST_LOG": "warn"}
        build = subprocess.run(  # noqa: S603 - checksum-verified official binary and pinned source
            [str(mdbook.resolve()), "build", "--dest-dir", str(rendered), str(book)],
            env=env,
            check=True,
            capture_output=True,
            timeout=60,
        )
        if build.stderr:
            raise ValueError("mdBook emitted warnings while resolving chapter inputs")
        raw_base = f"https://raw.githubusercontent.com/{spec.repo}/{spec.commit}"
        github_base = f"https://github.com/{spec.repo}/blob/{spec.commit}"
        retrieved = datetime.now(UTC).isoformat(timespec="seconds")
        for entry in frame["files"]:
            path = Path(entry["path"])
            chapter = (book / path).read_bytes()
            if git_blob_sha1(chapter) != entry["blob_sha1"]:
                raise ValueError(f"pinned chapter blob mismatch: {path}")
            src = chapter.decode()
            selectors = INCLUDE.findall(src)
            dependencies = {
                ((book / path.parent / selector.partition(":")[0]).resolve()).relative_to(book)
                for selector in selectors
            }
            dependency_files = {p: (book / p).read_bytes() for p in sorted(dependencies)}
            text = visible_markdown((rendered / "markdown" / path.relative_to("src")).read_text())
            if INCLUDE.search(text):
                raise ValueError(f"unresolved mdBook directive in {path}")
            raw_files = {path: chapter, **dependency_files}
            raw_bytes = sum(len(data) for data in raw_files.values())
            quality = assess(text, raw_bytes)
            problems = rights_problems(text) + pii_problems(text)
            candidate_log.append(Candidate(
                unit_id=path.as_posix(), source_id=spec.source_id, domain="programming", title=path.name,
                canonical_url=f"{github_base}/{path}", family_key=f"{spec.source_id}:{path}",
                publication_date=frame["commit_date"][:10], author=spec.author,
                revision=f"{spec.repo}@{spec.commit}:{entry['blob_sha1']}", license_id=spec.license_id,
                language="en", acquisition_method="Git archive of the pinned commit, processed with official mdBook",
                attribution=f"{spec.author}. The Rust Programming Language, {path}. MIT license; notice retained.",
                rights_evidence=(*rights, f"git_blob_sha1:{entry['blob_sha1']}", f"raw_sha256:{sha(chapter)}"),
                authorship_evidence=(f"repo_commit:{spec.repo}@{spec.commit}",
                                     f"pre_genai_basis:commit dated {frame['commit_date']}"),
                problems=tuple(problems), raw={f"{raw_base}/{p}": sha(data) for p, data in raw_files.items()},
                raw_bytes=raw_bytes, text_sha256=write_text(source / "extracted", text), text_chars=len(text),
                retrieval_date=retrieved, extraction_version=VERSION,
                notes={"commit_tree_sha1": frame["tree_sha1"], "mdbook_sha256": MDBOOK_SHA256,
                       "dependency_blob_sha1": {str(p): git_blob_sha1(data) for p, data in dependency_files.items()}},
            ).to_json())  # fmt: skip
            stats["chapters"] += 1
            stats["chapters_with_directives"] += bool(selectors)
            stats["resolved_include_directives"] += len(selectors)
            stats["visible_chars"] += len(text)
            stats["legacy_chars"] += len(md_to_text(src))
            stats["no_initial_automated_problem"] += not problems and not quality.failures
            stats["quality_flagged"] += bool(quality.flags)

    result = {"status": "quarantine", "commit": spec.commit, "tree_sha1": frame["tree_sha1"],
              "extraction_version": VERSION, **stats}  # fmt: skip
    (source / "quarantine-report.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("mdbook", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(quarantine(args.checkout, args.mdbook, args.destination), indent=2))


if __name__ == "__main__":
    main()
