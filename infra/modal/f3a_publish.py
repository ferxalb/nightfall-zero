# ruff: noqa: E501
"""Publish the verified F3-A checkpoints to the PRIVATE Hugging Face model repo (CPU job; never a GPU).

    modal run -m infra.modal.f3a_publish::publish --authorization research/f3a/publish-authorization.json

Append-only: every arm goes to its own path ``f3a-20261210/<arm>/`` in ONE new commit and a tag marks the version.
Nothing is overwritten or deleted, so the repo history is the evolution history. Checkpoints are re-hashed on the volume
against ``integrity.json`` before upload; the LFS sha256 reported by the hub is compared after upload."""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal
from infra.modal.f3a_plan import ARMS, OUTPUT_ROOT, sha256_file
from infra.modal.f3a_publish_plan import PLAN, REPO, TAG
from infra.modal.plan import require_authorization

HF_SECRET = "huggingface-secret"  # noqa: S105 - name of an existing Modal secret; no value is read or printed
app = modal.App("nightfall-zero-f3a-publish", include_source=False)
_REPO_ROOT = Path(__file__).resolve().parents[2]
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub==0.34.4")
    .add_local_dir(_REPO_ROOT / "infra", "/root/infra", ignore=["__pycache__", "*.pyc"])
)
checkpoints = modal.Volume.from_name("nz-checkpoints")


@app.function(
    image=image,
    cpu=(2.0, 2.0),
    memory=(4096, 4096),
    timeout=PLAN.timeout_s,
    retries=0,
    max_containers=1,
    volumes={"/vol/checkpoints": checkpoints},
    secrets=[modal.Secret.from_name(HF_SECRET)],
)
def publish_remote() -> str:
    from huggingface_hub import CommitOperationAdd, HfApi

    token = next((os.environ[n] for n in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if os.environ.get(n)), "")
    if not token:
        raise RuntimeError("secret has no HF token variable")
    api, root, ops, report = HfApi(token=token), Path("/vol/checkpoints") / OUTPUT_ROOT, [], {}
    if TAG in {t.name for t in api.list_repo_refs(REPO, repo_type="model").tags}:
        raise RuntimeError(f"tag {TAG} already exists; history is append-only, use a new version tag")
    for arm in ARMS:
        integrity = json.loads((root / arm / "integrity.json").read_text())["files"]["checkpoint.pt"]
        actual = sha256_file(root / arm / "checkpoint.pt")
        if actual != integrity["sha256"]:
            raise RuntimeError(f"{arm}: checkpoint hash differs from integrity.json")
        report[arm] = {"sha256": actual, "bytes": integrity["bytes"]}
        for name in (
            "checkpoint.pt",
            "summary.json",
            "manifest.json",
            "integrity.json",
            "status.json",
            "init_report.json",
            "metrics.jsonl",
        ):
            ops.append(CommitOperationAdd(path_in_repo=f"{TAG}/{arm}/{name}", path_or_fileobj=str(root / arm / name)))
    note = "Append-only history: one directory per experiment version (tag = directory). Never overwrite or delete; add a new tag directory for each new version. Private; US-only rights scope; see ferxalb/nightfall-zero research/f3a."
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=note.encode()))
    commit = api.create_commit(
        repo_id=REPO,
        repo_type="model",
        operations=ops,
        commit_message=f"{TAG}: F1 three seeds, 1000 updates; sha256 "
        + json.dumps({a: r["sha256"] for a, r in report.items()}),
    )
    api.create_tag(REPO, tag=TAG, repo_type="model", tag_message="F3-A F1 three-seed checkpoints")
    for arm in ARMS:
        info = api.get_paths_info(REPO, [f"{TAG}/{arm}/checkpoint.pt"], repo_type="model", revision=TAG)[0]
        report[arm]["hub_lfs_sha256"] = info.lfs.sha256 if info.lfs else None
        report[arm]["verified"] = report[arm]["hub_lfs_sha256"] == report[arm]["sha256"]
    return json.dumps(
        {"commit": str(commit.commit_url), "report": report, "all_ok": all(r["verified"] for r in report.values())}
    )


@app.local_entrypoint()
def publish(authorization: str) -> None:
    require_authorization(PLAN, Path(authorization))
    result = json.loads(publish_remote.remote())
    print(json.dumps(result, indent=1))
    if not result["all_ok"]:
        raise SystemExit("hub checksum mismatch")
