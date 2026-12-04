# ruff: noqa: E501
"""Publish the 12 verified F4-02 checkpoints to the PRIVATE Hugging Face model repo (CPU job; never a GPU).

    modal run -m infra.modal.f4_02_publish --authorization <owner-signed copy of research/f4/f4-02-publish-authorization.draft.json>

Append-only: ONE new commit adds ``f4-02-20261204/s<seed>/<arm>/...`` and a new tag marks the version. Nothing is overwritten or deleted, ``README.md`` and every earlier path
(F3-A and F4-01 checkpoints included) are not touched. Before uploading, each checkpoint on the volume is re-hashed against the sha256 committed with the run; after, the hub's LFS sha256 is
compared and the hub's F3-A and F4-01 checkpoints are verified unchanged."""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal
from infra.modal.f3b1_plan import sha256_file
from infra.modal.f4_02_publish_plan import (
    ARM_FILES,
    ARMS,
    PLAN,
    REPO,
    RUN_FILES,
    SEEDS,
    TAG,
    VOLUME,
    VOLUME_ROOT,
    expected_checkpoints,
    protected_f3a,
    repo_path,
    require_approval,
)

HF_SECRET = "huggingface-secret"  # noqa: S105 - name of an existing Modal secret; no value is read or printed
app = modal.App("nightfall-zero-f4-02-publish", include_source=False)
_REPO_ROOT = Path(__file__).resolve().parents[2]
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub==0.34.4")
    .add_local_dir(_REPO_ROOT / "infra", "/root/infra", ignore=["__pycache__", "*.pyc"])
)
volume = modal.Volume.from_name(VOLUME).read_only()
NOTE = (
    "F4-02 (elastic continual learning), run tag 20261204: 3 seeds x 4 arms from the F3-A checkpoints; verdict: reproduction exact, reduced replay not viable, growth not supported at matched compute. "
    "Append-only: never overwrite or delete. Private; US-only rights scope; see ferxalb/nightfall-zero research/f4."
)


def _hub_sha(api, path: str, revision: str | None = None):
    info = api.get_paths_info(REPO, [path], repo_type="model", revision=revision)
    return (info[0].lfs.sha256 if info and info[0].lfs else None) if info else None


@app.function(
    image=image,
    cpu=(2.0, 2.0),
    memory=(4096, 4096),
    timeout=PLAN.timeout_s,
    retries=0,
    max_containers=1,
    volumes={"/vol/h1": volume},
    secrets=[modal.Secret.from_name(HF_SECRET)],
)
def publish_remote(expected_json: str, protected_json: str) -> str:
    from huggingface_hub import CommitOperationAdd, HfApi

    expected, protected = json.loads(expected_json), json.loads(protected_json)
    token = next((os.environ[n] for n in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if os.environ.get(n)), "")
    if not token:
        raise RuntimeError("secret has no HF token variable")
    api, root, ops, report = HfApi(token=token), Path("/vol/h1") / VOLUME_ROOT, [], {}
    if TAG in {t.name for t in api.list_repo_refs(REPO, repo_type="model").tags}:
        raise RuntimeError(f"tag {TAG} already exists; history is append-only, use a new version tag")
    existing = set(api.list_repo_files(REPO, repo_type="model"))
    protected_before = {p: _hub_sha(api, p) for p in protected}
    if protected_before != protected:
        raise RuntimeError(
            f"protected hub checkpoints differ from their committed hashes before the commit: {protected_before}"
        )
    for seed in SEEDS:
        for arm in ARMS:
            key = f"s{seed}/{arm}"
            arm_dir = root / key
            actual = sha256_file(arm_dir / "checkpoint.pt")
            if (
                actual != expected[key]["sha256"]
                or (arm_dir / "checkpoint.pt").stat().st_size != expected[key]["bytes"]
            ):
                raise RuntimeError(f"{key}: checkpoint differs from the hash committed with the run")
            if json.loads((arm_dir / "integrity.json").read_text())["checkpoint_sha256"] != actual:
                raise RuntimeError(f"{key}: integrity.json disagrees with the checkpoint")
            report[key] = {"sha256": actual, "bytes": expected[key]["bytes"]}
            for name in ARM_FILES:
                dest = repo_path(seed, arm, name)
                if dest in existing:
                    raise RuntimeError(f"{dest} already exists on the hub; never overwrite")
                ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(arm_dir / name)))
        for name in RUN_FILES:
            dest = f"{TAG}/s{seed}/{name}"
            if dest in existing:
                raise RuntimeError(f"{dest} already exists on the hub; never overwrite")
            ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(root / f"s{seed}" / name)))
    ops.append(CommitOperationAdd(path_in_repo=f"{TAG}/README.md", path_or_fileobj=NOTE.encode()))
    commit = api.create_commit(
        repo_id=REPO,
        repo_type="model",
        operations=ops,
        commit_message=f"{TAG}: F4-02 three seeds x four arms; sha256 manifest {json.dumps({k: v['sha256'][:12] for k, v in report.items()})}",
    )
    api.create_tag(REPO, tag=TAG, repo_type="model", tag_message="F4-02 12 checkpoints")
    for seed in SEEDS:
        for arm in ARMS:
            key = f"s{seed}/{arm}"
            report[key]["hub_lfs_sha256"] = _hub_sha(api, repo_path(seed, arm, "checkpoint.pt"), TAG)
            report[key]["verified"] = report[key]["hub_lfs_sha256"] == report[key]["sha256"]
    protected_after = {p: _hub_sha(api, p) for p in protected}
    return json.dumps(
        {
            "commit": str(commit.commit_url), "report": report, "all_ok": all(r["verified"] for r in report.values()),
            "protected_f3a_unchanged": protected_after == protected, "protected_after": protected_after,
        }
    )  # fmt: skip


@app.local_entrypoint()
def publish(authorization: str) -> None:
    root = _REPO_ROOT
    require_approval(authorization, root)  # local preflight: no Modal call before this passes
    result = json.loads(publish_remote.remote(json.dumps(expected_checkpoints(root)), json.dumps(protected_f3a(root))))
    print(json.dumps(result, indent=1))
    if not result["all_ok"] or not result["protected_f3a_unchanged"]:
        raise SystemExit("hub checksum mismatch or a protected checkpoint changed")
