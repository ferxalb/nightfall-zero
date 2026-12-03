"""Private Hugging Face model repository for the F3-A checkpoints (never public, never Git). Commands: verify | pull.

`verify` lists the repository and compares each stored checkpoint's SHA-256 (LFS metadata) with the hash recorded in the committed F3-A evidence
(research/f3a/results/<arm>/status.json); `pull` downloads the three checkpoints to data/f3/checkpoints/<arm>/ (gitignored) and re-hashes them.
The upload is done by the bounded Modal CPU job `infra/modal/f3eval.py::save_hf` (the checkpoints live in a Modal volume this session cannot read).
Auth: HF_TOKEN, or the proxy-injected credential of the cloud session (placeholder value). No checkpoint is ever modified or deleted here.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

REPO = "ferxalb/nightfall-zero-f3a-checkpoints"
ARMS = ("f1-s20261210", "f1-s20261211", "f1-s20261212")
OUT = Path("data/f3/checkpoints")


def recorded() -> dict[str, str]:
    return {a: json.loads(Path(f"research/f3a/results/{a}/status.json").read_text())["checkpoint_sha256"] for a in ARMS}


def api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ.get("HF_TOKEN", "proxy-injected"))


def verify() -> int:
    info = api().model_info(REPO, files_metadata=True)
    stored = {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in info.siblings}
    ok = True
    for arm, sha in recorded().items():
        got = stored.get(f"{arm}/checkpoint.pt")
        print(json.dumps({"arm": arm, "recorded": sha, "stored": got, "ok": got == sha}))
        ok &= got == sha
    return 0 if ok else 1


def pull() -> int:
    from huggingface_hub import hf_hub_download

    for arm, sha in recorded().items():
        path = Path(
            hf_hub_download(
                REPO, f"{arm}/checkpoint.pt", local_dir=OUT, token=os.environ.get("HF_TOKEN", "proxy-injected")
            )
        )
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        print(json.dumps({"arm": arm, "path": str(path), "sha256_ok": actual == sha}))
        if actual != sha:
            return 1
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    raise SystemExit({"verify": verify, "pull": pull}.get(cmd, lambda: print(__doc__) or 2)())
