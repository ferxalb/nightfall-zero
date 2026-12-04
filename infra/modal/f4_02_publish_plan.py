# ruff: noqa: E501
"""Plan for publishing the 12 F4-02 checkpoints (3 seeds x 4 arms) to the PRIVATE Hugging Face model repo. CPU only; no cloud SDK, no torch.

Append-only: one new commit adds ``f4-02-20261204/s<seed>/<arm>/{checkpoint.pt, summary.json, manifest.json, integrity.json, status.json, init_report.json, metrics.jsonl}`` plus the per-seed
run files, and a new tag marks the version. Nothing is overwritten, deleted or force-pushed. The expected sha256 of every checkpoint is the one committed with the run
(``research/f4/results-f4-02/s<seed>/<arm>/integrity.json``, fetched from the volume by CI run 47358240395); the job refuses on any difference before uploading and compares the hub's LFS sha256 afterwards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from infra.modal.f3a_plan import OWNER, SEEDS
from infra.modal.f3b1_plan import F3A_CHECKPOINT_ROOT, recorded_f3a, sha256_file
from infra.modal.plan import JobPlan

ACTION = "f4-02-publish-checkpoints-hf"
REPO = "ferxalb/nightfall-zero-checkpoints"
TAG = "f4-02-20261204"  # one directory and one git tag per experiment version; a new version gets a NEW tag
RUN_TAG = "20261204"
VOLUME = "nz-h1"
VOLUME_ROOT = f"rina-f4-02-{RUN_TAG}"  # /vol/h1/<VOLUME_ROOT>/s<seed>/<arm>/
ARMS = (
    "g1_replay_full_lr1e-4",
    "g2_replay_quarter_lr1e-4",
    "g3_grow_then_global_replay_lr1e-4",
    "g4_global_no_growth_matched_lr1e-4",
)
ARM_FILES = (
    "checkpoint.pt",
    "summary.json",
    "manifest.json",
    "integrity.json",
    "status.json",
    "init_report.json",
    "metrics.jsonl",
)
RUN_FILES = ("protected.json", "f4-02-job.json", "f4-02-result.json")  # per seed, beside the arm directories
SOURCES = ("infra/modal/f4_02_publish.py", "infra/modal/f4_02_publish_plan.py")
PLAN = JobPlan(
    name="f4-02-cpu-publish-checkpoints-hf",
    kind="cpu",
    gpu=None,
    gpu_count=0,
    cpu_cores=2.0,
    memory_gib=4.0,
    est_duration_s=600,
    timeout_s=1800,
    max_retries=0,
    est_extra_infra_usd=0.0,
    est_storage_gib=0.0,
    termination="provider timeout 1800 s; CPU only; volume nz-h1 mounted read-only; ONE append-only commit to the private model repo; refuses if the tag exists; never overwrites, deletes or force-pushes",
)


def repo_path(seed: int, arm: str, name: str) -> str:
    return f"{TAG}/s{seed}/{arm}/{name}"


def expected_checkpoints(root: Path) -> dict[str, dict]:
    """``s<seed>/<arm>`` -> {sha256, bytes} from the COMMITTED integrity.json of every arm (12 entries)."""
    out = {}
    for seed in SEEDS:
        for arm in ARMS:
            d = json.loads(
                (root / f"research/f4/results-f4-02/s{seed}/{arm}/integrity.json").read_text(encoding="utf-8")
            )
            out[f"s{seed}/{arm}"] = {"sha256": d["checkpoint_sha256"], "bytes": d["checkpoint_bytes"]}
    if len(out) != 12:
        raise ValueError("expected 12 checkpoints")
    return out


def protected_f3a(root: Path) -> dict[str, str]:
    """Historical checkpoints already on the hub -> committed sha256, verified unchanged before and after the commit: the 3 F3-A checkpoints
    and the 21 F4-01 checkpoints published by CI run 47351586953 (hub commit 49f24859, tag f4-01-20261204)."""
    from infra.modal import f4_01_publish_plan as f401

    out = {f"f3a-20261210/{arm}/checkpoint.pt": rec["checkpoint_sha256"] for arm, rec in recorded_f3a(root).items()}
    for key, rec in f401.expected_checkpoints(root).items():
        out[f"{f401.TAG}/{key}/checkpoint.pt"] = rec["sha256"]
    return out


def manifest_digest(root: Path) -> str:
    body = {
        "repo": REPO,
        "tag": TAG,
        "checkpoints": expected_checkpoints(root),
        "protected": protected_f3a(root),
        "arm_files": ARM_FILES,
        "run_files": RUN_FILES,
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def execution_sources(root: Path) -> dict[str, str]:
    return {rel: sha256_file(root / rel) for rel in SOURCES}


def require_approval(approval_path, root: Path) -> dict:
    """Owner-signed approval binding the action, owner, repo, tag, this plan's digest, the checkpoint manifest digest (12 sha256 + the protected F3-A and F4-01 hashes) and the job sources."""
    a = json.loads(Path(approval_path).read_text(encoding="utf-8"))
    PLAN.validate()
    if (
        a.get("action") != ACTION
        or a.get("owner") != OWNER
        or not str(a.get("approver", "")).strip()
        or not a.get("signed_on")
    ):
        raise PermissionError("not an owner-signed f4-02 publication approval")
    if a.get("plan_sha256") != PLAN.digest() or a.get("repo") != REPO or a.get("tag") != TAG:
        raise PermissionError("authorization does not bind this plan, repo and tag")
    if a.get("manifest_sha256") != manifest_digest(root) or a.get("execution_sources") != execution_sources(root):
        raise PermissionError("authorization does not bind this checkpoint manifest and these sources")
    return a


__all__ = [
    "ACTION",
    "REPO",
    "TAG",
    "PLAN",
    "ARMS",
    "SEEDS",
    "F3A_CHECKPOINT_ROOT",
    "expected_checkpoints",
    "manifest_digest",
    "require_approval",
    "repo_path",
    "protected_f3a",
]
