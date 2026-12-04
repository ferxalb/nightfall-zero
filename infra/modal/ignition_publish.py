"""Save the selected IGNITION-01 checkpoint to the existing private model repository."""

import hashlib
import json
import os
from pathlib import Path

import modal

app = modal.App("nightfall-zero-ignition-publish", include_source=False)
REPO = "ferxalb/nightfall-zero-checkpoints"
TAG = "ignition-01-20261204"
STEP = "step-001632.pt"
SHA = "b7acae501ffd0ed863487ee1ca38ee9bbe148252c2a3201ec6f7e13f2efeab99"


@app.function(
    image=modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub==0.34.4"),
    cpu=(1.0, 1.0),
    memory=(1024, 1024),
    timeout=240,
    retries=0,
    region=["us"],
    volumes={"/checkpoint": modal.Volume.from_name("nz-fi").read_only()},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    include_source=True,
)
def publish():
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("Hugging Face token missing")
    api = HfApi(token=token)
    info = api.model_info(REPO)
    if info.private is not True:
        raise RuntimeError("The destination must be private")
    root = Path("/checkpoint") / TAG
    with (root / STEP).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA:
            raise ValueError("checkpoint hash mismatch")
    manifest = (root / "manifest.json").read_bytes()
    if json.loads(manifest)["binding"]["snapshot"] != (
        "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"
    ):
        raise ValueError("unexpected corpus binding")
    checkpoint = f"{TAG}/checkpoint.pt"
    manifest_path = f"{TAG}/manifest.json"
    existing = set(api.list_repo_files(REPO, revision=info.sha))
    if {checkpoint, manifest_path} & existing:
        if not {checkpoint, manifest_path} <= existing:
            raise FileExistsError("incomplete existing upload")
        revision = info.sha
    else:
        result = api.create_commit(
            REPO,
            [
                CommitOperationAdd(path_in_repo=checkpoint, path_or_fileobj=str(root / STEP)),
                CommitOperationAdd(path_in_repo=manifest_path, path_or_fileobj=manifest),
            ],
            commit_message="Save verified IGNITION-01 Foundation checkpoint and manifest",
            parent_commit=info.sha,
        )
        revision = result.oid
    files = api.get_paths_info(REPO, [checkpoint], revision=revision)
    if not files or not files[0].lfs or files[0].lfs.sha256 != SHA:
        raise RuntimeError("Hugging Face LFS checksum verification failed")
    if Path(hf_hub_download(REPO, manifest_path, revision=revision, token=token)).read_bytes() != manifest:
        raise RuntimeError("Hugging Face manifest verification failed")
    if api.model_info(REPO).private is not True:
        raise RuntimeError("Hugging Face repository privacy verification failed")
    return {
        "repo": REPO,
        "revision": revision,
        "path": checkpoint,
        "sha256": SHA,
        "manifest": manifest_path,
        "private": True,
    }


@app.local_entrypoint()
def main():
    request = json.loads(Path("research/ignition-01/HF-PUBLISH.json").read_text())
    if request["repo"] != REPO or request["checkpoint_sha256"] != SHA or not request["owner_request"]:
        raise PermissionError("publication request does not bind the selected checkpoint")
    receipt = publish.remote()
    Path("research/ignition-01/results/hugging-face.json").write_text(json.dumps(receipt, indent=2) + "\n")
