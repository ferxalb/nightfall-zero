"""Derivation record for the committed frames of the five F3-B1 programming-documentation sources (stdlib + git only, no network call of its own).

For each source in ``rina.data.scale.pyrepos.SPECS`` (except the two registered earlier) it reads a local blobless clone, lists the pinned commit's tree
(``git ls-tree -r``), keeps paths matching the spec pattern and not its exclusion, and records the blob SHA-1 of every file, the blob SHA-1 / SHA-256 /
size of every license file, the copyright notice lines of the primary license file and the tree SHA-1. License texts are stored content-addressed in
``research/f3b/license-evidence/texts/<sha256>.txt``. Usage: ``python research/f3b/make_frames.py <directory holding the clones named by repo basename>``.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from rina.data.scale.pyrepos import DEVGUIDE_ID, FRAMES, LICENSE_TEXTS, PEPS_ID, SPECS

NOTICE = re.compile(r"^\s*(Portions )?Copyright \(c\).*$", re.I | re.M)


def git(clone: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(clone), *args], capture_output=True, check=True, timeout=300).stdout  # noqa: S603, S607


def main(clones: Path) -> None:
    FRAMES.mkdir(parents=True, exist_ok=True)
    LICENSE_TEXTS.mkdir(parents=True, exist_ok=True)
    for sid, spec in SPECS.items():
        if sid in (PEPS_ID, DEVGUIDE_ID):
            continue
        clone = clones / spec.repo.split("/")[1]
        names = git(clone, "ls-tree", "-r", "-z", spec.commit).decode().split("\0")
        files = []
        for e in names:
            if not e:
                continue
            meta, path = e.split("\t", 1)
            if meta.split()[1] == "blob" and re.search(spec.pattern, path) and not re.search(spec.exclude, path):
                files.append({"path": path, "blob_sha1": meta.split()[2]})
        lic = []
        for path in spec.license_files:
            blob = git(clone, "show", f"{spec.commit}:{path}")
            sha = hashlib.sha256(blob).hexdigest()
            (LICENSE_TEXTS / f"{sha}.txt").write_bytes(blob)
            blob_sha1 = git(clone, "rev-parse", f"{spec.commit}:{path}").decode().strip()
            lic.append({"path": path, "blob_sha1": blob_sha1, "sha256": sha, "bytes": len(blob)})
        primary = (LICENSE_TEXTS / f"{lic[0]['sha256']}.txt").read_text(encoding="utf-8", errors="replace")
        notice = " | ".join(" ".join(m.group(0).split()) for m in NOTICE.finditer(primary))
        date = git(clone, "log", "-1", "--format=%cI", spec.commit).decode().strip()
        frame = {
            "repo": spec.repo, "commit": spec.commit, "commit_date": date,
            "tree_sha1": git(clone, "rev-parse", f"{spec.commit}^{{tree}}").decode().strip(),
            "derivation": f"git ls-tree -r <commit>; include {spec.pattern!r}; exclude {spec.exclude!r}",
            "license_files": lic, "copyright_notice": notice, "note": spec.note,
            "files": sorted(files, key=lambda f: f["path"]),
        }  # fmt: skip
        (FRAMES / f"{sid}.json").write_text(json.dumps(frame, indent=1) + "\n", encoding="utf-8")
        print(sid, len(files), "files;", notice[:100])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
