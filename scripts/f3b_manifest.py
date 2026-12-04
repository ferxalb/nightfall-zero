# ruff: noqa: E501
"""Immutable, content-addressed artifact manifests for the F3-B integration (shared with the Corpus Intelligence agent).

``build`` writes ``<dir>/<name>-<first 16 hex of the manifest sha256>.manifest.json`` (a NEW file whose name derives from its own content: identical
content gives the identical path, different content never overwrites anything) listing each artifact's path, size and SHA-256 plus free-form metadata.
``verify`` re-hashes every listed file. Nothing is ever edited in place; an updated state is a new manifest that names its predecessor (``supersedes``).
Never lists corpus text from gitignored directories in Git; hashes only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SCHEMA = "nz-artifact-manifest-v1"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def build(
    name: str,
    files: list[Path],
    out_dir: Path,
    meta: dict | None = None,
    supersedes: str | None = None,
    root: Path | None = None,
) -> Path:
    root = (root or Path.cwd()).resolve()
    entries = []
    for f in sorted(files, key=str):
        f = f.resolve()
        entries.append({"path": str(f.relative_to(root)), "bytes": f.stat().st_size, "sha256": file_sha256(f)})
    body = {"schema": SCHEMA, "name": name, "artifacts": entries, "meta": meta or {}, "supersedes": supersedes}
    digest = hashlib.sha256(canonical(body)).hexdigest()
    target = out_dir / f"{name}-{digest[:16]}.manifest.json"
    manifest = {**body, "manifest_sha256": digest}
    if target.exists():
        if json.loads(target.read_text(encoding="utf-8")) != manifest:
            raise FileExistsError(f"{target} exists with different content")
        return target
    out_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def verify(manifest_path: Path, root: Path | None = None) -> list[str]:
    root = (root or Path.cwd()).resolve()
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    body = {k: m[k] for k in ("schema", "name", "artifacts", "meta", "supersedes")}
    problems = []
    if m.get("schema") != SCHEMA or hashlib.sha256(canonical(body)).hexdigest() != m.get("manifest_sha256"):
        problems.append("manifest content hash mismatch")
    if m.get("manifest_sha256", "")[:16] not in manifest_path.name:
        problems.append("file name is not derived from the manifest hash")
    for a in m["artifacts"]:
        p = root / a["path"]
        if not p.is_file():
            problems.append(f"missing {a['path']}")
        elif file_sha256(p) != a["sha256"] or p.stat().st_size != a["bytes"]:
            problems.append(f"changed {a['path']}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--name", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--meta", default="{}")
    b.add_argument("--supersedes")
    b.add_argument("files", nargs="+")
    v = sub.add_parser("verify")
    v.add_argument("manifest")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(build(a.name, [Path(x) for x in a.files], Path(a.out), json.loads(a.meta), a.supersedes))
        return 0
    problems = verify(Path(a.manifest))
    print(json.dumps({"ok": not problems, "problems": problems}, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
