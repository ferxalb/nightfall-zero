"""Freeze the exact owner-approved A1 tranche and stage the measured schedule."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
from infra.modal.fi_plan import TOKENIZER
from infra.modal.ignition_02_plan import ROOT, STAGING_LIMIT, TAG

app = modal.App("nightfall-zero-ignition-02-stage", include_source=False)
snapshots = modal.Volume.from_name("nz-snapshots")
records = modal.Volume.from_name("nz-fi")
image = modal.Image.debian_slim(python_version="3.11")
if modal.is_local():
    image = image.uv_sync(str(ROOT), extras=["tokenizer", "scale"], frozen=True, extra_options="--no-install-project")
    image = image.env({"PYTHONPATH": "/repo/scripts:/repo/src:/repo"})
    for name in (
        "src",
        "infra",
        "scripts",
        "research/first-intelligence/corpus",
        "research/f3/corpus-20261203",
        "research/ignition-01/results",
    ):
        image = image.add_local_dir(ROOT / name, f"/repo/{name}")


def validate_staging_request(payload):
    if (
        payload.get("approver") != "Fernando Albornoz"
        or payload.get("spend_limit_usd") != str(STAGING_LIMIT)
        or not str(payload.get("owner_statement", "")).strip()
        or not str(payload.get("signed_on", "")).strip()
        or payload.get("documents_sha256") != "58dc9224d63d3233901e72dca1bd0366ff4df1d853a46f8679df01fee612f3b5"
    ):
        raise PermissionError("exact A1 CPU staging authorization required")
    return payload


@app.function(
    image=image,
    region=["us"],
    cpu=(1, 1),
    memory=(4096, 4096),
    timeout=300,
    startup_timeout=120,
    retries=0,
    scaledown_window=2,
    max_containers=1,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={
        "/vol/snapshots": snapshots,
        "/vol/tokenizers": modal.Volume.from_name("nz-tokenizers").read_only(),
        "/vol/fi": records,
    },
)
def stage(request):
    from fi_corpus_reconcile import COMMIT, HF, PARQUET_SHA, RELEASE, REPO, Paths, _get, freeze
    from ignition_02_preflight import draft

    from rina.data.snapshots import verify_snapshot

    validate_staging_request(request)
    if not os.environ.get("MODAL_REGION", "").lower().startswith("us"):
        raise RuntimeError("A1 staging requires US execution")
    os.chdir("/repo")
    if not os.environ.get("HF_TOKEN") and os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"]
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("private Hugging Face credential unavailable")
    tokenizer = Path("/vol/tokenizers") / TOKENIZER
    snapshot_root = Path("/vol/snapshots")
    output = Path("/vol/fi") / f"{TAG}-stage"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        evidence = root / "corpus"
        shutil.copytree("/repo/research/first-intelligence/corpus", evidence)
        paths = Paths(work=root / "work", snapshots=snapshot_root, tokenizer=tokenizer, out=evidence)
        signed = json.loads((evidence / "consolidated-approval.json").read_text())
        if signed["documents_sha256"] != request["documents_sha256"] or signed["signer"] != request["approver"]:
            raise PermissionError("stage request differs from signed A1 admission")
        existing = snapshot_root / signed["predicted_snapshot_id"]
        if not existing.exists():
            paths.release.mkdir(parents=True)
            data = _get(f"{HF}/datasets/{REPO}/resolve/{COMMIT}/{RELEASE}/documents.parquet")
            if hashlib.sha256(data).hexdigest() != PARQUET_SHA:
                raise ValueError("pinned promoted parquet hash mismatch")
            (paths.release / "documents.parquet").write_bytes(data)
            result = freeze(paths, dry_run=False)
            if result["verify_problems"] or not result["predicted_snapshot_id_matched"]:
                raise ValueError("A1 freeze did not verify or match the approval")
            snapshots.commit()
        if verify_snapshot(existing):
            raise ValueError("frozen A1 snapshot failed integrity verification")
        schedule = root / "schedule.json"
        measured = draft(paths, tokenizer, schedule=schedule)
        digest = hashlib.sha256(json.dumps(measured, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        measured["draft_sha256"] = digest
        if output.exists():
            if json.loads((output / "measured.json").read_text()) != measured:
                raise FileExistsError("staging evidence changed")
        else:
            output.mkdir()
            shutil.copy(schedule, output / "schedule.json")
            (output / "measured.json").write_text(json.dumps(measured, indent=2) + "\n")
            records.commit()
    return measured


@app.local_entrypoint()
def main(authorization: str = "research/ignition-02/stage-authorization.json"):
    request = validate_staging_request(json.loads(Path(authorization).read_text()))
    result = stage.remote(request)
    Path("ignition-02-measured.json").write_text(json.dumps(result, indent=2) + "\n")
