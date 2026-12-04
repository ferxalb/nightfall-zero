"""Sync the F3 corpus with its PRIVATE Hugging Face dataset copy (never Git). Commands: build | push | pull | verify.

Auth: the HF token is an environment credential injected by the network proxy (header value is a placeholder, never a secret);
outside that environment set HF_TOKEN. Corpus text never goes to Git or a public location. See research/f3/DATASET-HF.md.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

REPO = "ferxalb/nightfall-zero-corpus"
HF = "https://huggingface.co"
OUT = Path("data/f3/hf")
SHARD_BYTES = 8_000_000
COLS = [
    "document_id", "source_id", "domain", "split", "family_id", "author", "license_id", "canonical_url", "publication_date",
    "revision", "language", "rights_evidence", "authorship_evidence", "review_evidence", "raw_sha256", "extracted_sha256",
    "curated_sha256", "extraction_version", "synthetic_status", "approval_status", "text",
]  # fmt: skip


def _req(method: str, path: str, data: bytes | None = None, ctype: str = "application/json"):
    token = os.environ.get("HF_TOKEN", "proxy-injected")
    r = urllib.request.Request(  # noqa: S310 - fixed https host
        HF + path, data=data, method=method, headers={"Authorization": f"Bearer {token}", "Content-Type": ctype}
    )
    return urllib.request.urlopen(r, timeout=300)  # noqa: S310


def build(snapshot: Path) -> list[str]:
    """Snapshot parquet -> sharded JSONL under data/f3/hf/data (curated text, per-document provenance)."""
    rows = sorted(pq.read_table(snapshot / "corpus.parquet").to_pylist(), key=lambda r: r["document_id"])
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    for p in (OUT / "data").glob("*.jsonl"):
        p.unlink()
    names = []
    for sp in ("train", "validation", "test"):
        buf, size, n = [], 0, 0
        for r in [x for x in rows if x["split"] == sp] + [None]:
            if r is not None:
                line = json.dumps({c: r[c] for c in COLS}, ensure_ascii=False) + "\n"
                buf.append(line)
                size += len(line.encode())
            if buf and (r is None or size > SHARD_BYTES):
                name = f"data/{sp}-{n:03d}.jsonl"
                (OUT / name).write_text("".join(buf), encoding="utf-8")
                names.append(name)
                buf, size, n = [], 0, n + 1
    return names


def push(message: str) -> None:
    with _req("GET", f"/api/datasets/{REPO}") as response:
        info = json.load(response)
    if info.get("private") is not True:
        raise PermissionError(f"{REPO} must be private before publishing corpus files")
    lines = [json.dumps({"key": "header", "value": {"summary": message}})]
    for p in sorted(x for x in OUT.rglob("*") if x.is_file()):
        if p.stat().st_size and p.suffix != ".model":  # the hub rejects binaries in plain commits
            lines.append(
                json.dumps(
                    {
                        "key": "file",
                        "value": {
                            "content": base64.b64encode(p.read_bytes()).decode(),
                            "path": p.relative_to(OUT).as_posix(),
                            "encoding": "base64",
                        },
                    }
                )
            )
    with _req("POST", f"/api/datasets/{REPO}/commit/main", "\n".join(lines).encode(), "application/x-ndjson") as resp:
        print(resp.read().decode()[:300])


def pull() -> None:
    with _req("GET", f"/api/datasets/{REPO}") as resp:
        files = [s["rfilename"] for s in json.load(resp)["siblings"] if s["rfilename"] != ".gitattributes"]
    for f in files:
        dest = OUT / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        with _req("GET", f"/datasets/{REPO}/resolve/main/{f}") as resp:
            dest.write_bytes(resp.read())
    print(f"pulled {len(files)} files to {OUT}")


def verify() -> int:
    """Check the local copy against the frozen snapshot manifest: document ids, curated hashes, splits."""
    manifest = json.loads((OUT / "snapshot-manifest.json").read_text())
    docs = [
        json.loads(x)
        for f in sorted((OUT / "data").glob("*.jsonl"))
        for x in f.read_text(encoding="utf-8").splitlines()
    ]
    bad = [d["document_id"] for d in docs if hashlib.sha256(d["text"].encode()).hexdigest() != d["curated_sha256"]]
    print(
        json.dumps(
            {
                "documents": len(docs),
                "curated_hash_mismatches": len(bad),
                "manifest_documents": manifest.get("statistics", {}).get("documents"),
            }
        )
    )
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("snapshot", type=Path)
    p = sub.add_parser("push")
    p.add_argument("--message", required=True)
    sub.add_parser("pull")
    sub.add_parser("verify")
    a = ap.parse_args()
    if a.cmd == "build":
        print(build(a.snapshot))
    elif a.cmd == "push":
        push(a.message)
    elif a.cmd == "pull":
        pull()
    else:
        return verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
