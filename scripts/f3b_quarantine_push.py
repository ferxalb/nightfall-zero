# ruff: noqa: E501
"""Copy the QUARANTINED F3-B acquisition (raw store, extracted text, candidate logs) to a PRIVATE Hugging Face dataset repository.

This is a recoverable private backup of third-party licensed text, not an approval: nothing here is reviewed, signed, admitted or frozen, and
training never reads it (training reads only `rina.data.snapshots.load_snapshot`). Never public, never Git. Auth: HF_TOKEN or the proxy credential.
"""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
from pathlib import Path

from huggingface_hub import HfApi

REPO = "ferxalb/nightfall-zero-f3b-quarantine"
SOURCES = (
    "pmc-oa-cloud",
    "govinfo-bills-118-scale",
    "standard-ebooks-github",
    "python-peps-02d07ca",
    "python-devguide-7dcba58",
)
WORK = Path("data/f3")
OUT = Path("data/f3/f3b-upload")

CARD = """---
license: other
pretty_name: Nightfall Zero F3-B quarantine (private)
---
# QUARANTINE: unreviewed, unadmitted, not for training

Raw store (SHA-256 addressed), extracted text and candidate logs acquired for F3-B through the registered, robots-reviewed, rate-limited adapters.
Every document keeps its own license (CC BY / CC0 for PMC, US federal works for GovInfo, US public domain for Standard Ebooks, CC0 / public-domain dedication for the pinned Python PEPs and Developer's Guide) and attribution in
`candidates.jsonl`. United States rights scope only. Nothing here has a human review decision or a signed rule; documents become training data only
through a human `ReviewDecision`, a newly signed rule and a frozen snapshot. Duplicates of F3-A admitted documents are present and flagged in
`research/f3b/novelty.json` of the code repository.
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=os.environ.get("HF_TOKEN", "proxy-injected"))
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    manifest = {}
    for sid in SOURCES:
        src = WORK / sid
        if not src.is_dir():
            continue
        archive = OUT / f"{sid}.tar.xz"
        with tarfile.open(archive, "w:xz") as tar:
            tar.add(src, arcname=f"data/f3/{sid}")
        manifest[sid] = {"archive": archive.name, "sha256": sha256(archive), "bytes": archive.stat().st_size}
        api.upload_file(
            path_or_fileobj=str(archive),
            path_in_repo=archive.name,
            repo_id=REPO,
            repo_type="dataset",
            commit_message=f"quarantine {sid}",
        )
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    api.upload_file(
        path_or_fileobj=str(OUT / "MANIFEST.json"),
        path_in_repo="MANIFEST.json",
        repo_id=REPO,
        repo_type="dataset",
        commit_message="manifest",
    )
    api.upload_file(
        path_or_fileobj=CARD.encode(),
        path_in_repo="README.md",
        repo_id=REPO,
        repo_type="dataset",
        commit_message="dataset card",
    )
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
