# ruff: noqa: E501
"""Read-only pull + verification of RiNA checkpoints from the private hub store (never public, never Git).

`list`   prints the checkpoints of the pinned hub commit with their recorded and LFS sha256.
`pull`   downloads every checkpoint (+ its JSON evidence) to data/f3/checkpoints-hub/<commit>/ (gitignored) and re-hashes it;
         exits 1 on any mismatch between the downloaded bytes, the hub's LFS sha256 and the sha256 recorded in integrity.json.
Nothing on the hub is modified. Auth: HF_TOKEN, or the proxy-injected credential of the cloud session (placeholder value).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

REPO = "ferxalb/nightfall-zero-checkpoints"
COMMIT = "49f2485926f51baca7f6f32731038c337f604512"  # main on 2026-12-04: tags f3a-20261210, f4-01-20261204
OUT = Path("data/f3/checkpoints-hub") / COMMIT[:12]
EVIDENCE = ("integrity.json", "manifest.json", "status.json", "summary.json", "init_report.json")


def _token() -> str:
    return os.environ.get("HF_TOKEN", "hf_proxy_injected")


def recorded_sha(integrity: dict) -> str:
    """The checkpoint sha256 an integrity.json records (two layouts exist: F3-A and F4-01)."""
    if "checkpoint_sha256" in integrity:
        return integrity["checkpoint_sha256"]
    return integrity["files"]["checkpoint.pt"]["sha256"]


def listing() -> list[dict]:
    from huggingface_hub import HfApi

    info = HfApi(token=_token()).model_info(REPO, revision=COMMIT, files_metadata=True)
    lfs = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs}
    return [
        {"path": p.rsplit("/", 1)[0], "lfs_sha256": h} for p, h in sorted(lfs.items()) if p.endswith("checkpoint.pt")
    ]


def pull() -> int:
    from huggingface_hub import hf_hub_download

    ok = True
    rows = []
    for item in listing():
        d = item["path"]
        for name in EVIDENCE:
            try:
                hf_hub_download(REPO, f"{d}/{name}", revision=COMMIT, local_dir=OUT, token=_token())
            except Exception:  # noqa: S112 - optional evidence files (not every layout has all of them)
                continue
        ck = Path(hf_hub_download(REPO, f"{d}/checkpoint.pt", revision=COMMIT, local_dir=OUT, token=_token()))
        actual = hashlib.sha256(ck.read_bytes()).hexdigest()
        rec = recorded_sha(json.loads((OUT / d / "integrity.json").read_text()))
        good = actual == rec == item["lfs_sha256"]
        ok &= good
        rows.append({"checkpoint": d, "sha256": actual, "recorded": rec == actual, "lfs": item["lfs_sha256"] == actual})
        print(json.dumps(rows[-1]), flush=True)
    (OUT / "verification.json").write_text(
        json.dumps({"repo": REPO, "commit": COMMIT, "ok": ok, "rows": rows}, indent=1)
    )
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "list":
        print(json.dumps(listing(), indent=1))
        raise SystemExit(0)
    raise SystemExit({"pull": pull}.get(cmd, lambda: print(__doc__) or 2)())
