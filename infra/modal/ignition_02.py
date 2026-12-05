"""Run the approved fixed-exposure pair on the validated US A100 FP32 path."""

import json
import os
from functools import partial
from pathlib import Path

import modal
from infra.modal.fi_plan import TOKENIZER
from infra.modal.ignition_02_plan import (
    ACTION,
    AUTH,
    GPU_TIMEOUT,
    PARENT_FILE,
    PARENT_SHA,
    PARENT_TAG,
    ROOT,
    TAG,
    require_approval,
    training_config,
)

app = modal.App("nightfall-zero-ignition-02", include_source=False)
out = modal.Volume.from_name("nz-fi")
image = modal.Image.debian_slim(python_version="3.11")
if modal.is_local():
    image = image.uv_sync(str(ROOT), extras=["neural", "tokenizer"], frozen=True, extra_options="--no-install-project")
    image = image.env({"PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    for name in ("src", "infra", "configs", "scripts"):
        image = image.add_local_dir(ROOT / name, f"/repo/{name}")
    for name in (
        "uv.lock",
        "pyproject.toml",
        ".github/workflows/ignition-02.yml",
        "research/ignition-01/results/metrics.jsonl",
        "research/first-intelligence/capability/knowledge.json",
        "research/first-intelligence/capability/code_tasks.json",
    ):
        image = image.add_local_file(ROOT / name, f"/repo/{name}")


@app.function(
    image=image,
    gpu="A100-80GB",
    region=["us"],
    cpu=(2, 2),
    memory=(16384, 16384),
    timeout=GPU_TIMEOUT,
    startup_timeout=180,
    scaledown_window=2,
    max_containers=1,
    retries=0,
    block_network=True,
    volumes={
        "/vol/snapshots": modal.Volume.from_name("nz-snapshots").read_only(),
        "/vol/tokenizers": modal.Volume.from_name("nz-tokenizers").read_only(),
        "/vol/fi": out,
    },
)
def train(approval, preflight):
    import torch

    from rina.architecture.foundation import Foundation
    from rina.data.learning.fast import CachedTokenizer, domain_map, verified_rows
    from rina.data.learning.packing import pack
    from rina.data.learning.tokenizer import Tokenizer, digest
    from rina.training.f3a import EvalSet, evaluate_f3
    from rina.training.fi import file_sha256, run, validate_config
    from rina.training.ignition import checkpoint_diagnostics
    from rina.training.ignition_02 import matched_streams, restore_ignition_parent

    root = Path("/repo")
    auth = require_approval(approval, preflight, root)
    props = torch.cuda.get_device_properties(0)
    if "A100" not in props.name or props.total_memory < 75 * 1024**3:
        raise RuntimeError("IGNITION-02 requires an A100 80 GB")
    if not os.environ.get("MODAL_REGION", "").lower().startswith("us"):
        raise RuntimeError("IGNITION-02 requires US execution")

    snapshots = Path("/vol/snapshots")
    v1, a1 = (snapshots / preflight[key]["snapshot"] for key in ("v1", "a1"))
    for key, snapshot in (("v1", v1), ("a1", a1)):
        if digest(snapshot / "manifest.json") != preflight[key]["manifest_sha256"]:
            raise ValueError(f"{key} snapshot manifest mismatch")
    tokenizer_dir = Path("/vol/tokenizers") / TOKENIZER
    if digest(tokenizer_dir / "manifest.json") != preflight["tokenizer_manifest_sha256"]:
        raise ValueError("tokenizer manifest mismatch")
    tokenizer = CachedTokenizer(Tokenizer(tokenizer_dir, v1))
    volume = Path("/vol/fi")
    schedule = json.loads((volume / f"{TAG}-stage" / "schedule.json").read_text())
    pairs = matched_streams(v1, a1, tokenizer, schedule, preflight["comparison"])
    cfg = training_config(preflight, root)
    parent = volume / PARENT_TAG / PARENT_FILE
    archived = [
        json.loads(line) for line in (root / "research/ignition-01/results/metrics.jsonl").read_text().splitlines()
    ]
    parent_ce = next(row["evaluation"]["ce"] for row in archived if row.get("checkpoint_sha256") == PARENT_SHA)
    initializer = partial(restore_ignition_parent, parent, digest=PARENT_SHA, validation_ce=parent_ce)
    output = volume / TAG
    output.mkdir(exist_ok=False)
    (output / "authorization.json").write_text(json.dumps(auth, indent=2))
    (output / "measured.json").write_text(json.dumps(preflight, indent=2))
    out.commit()

    endpoints = {"parent": parent}
    result = {}
    for role, stream in zip(("control", "candidate"), pairs, strict=True):
        summary = run(
            cfg,
            v1,
            tokenizer_dir,
            output / role,
            authorization=auth,
            continuation=initializer,
            fixed_stream=stream,
            stream_binding={"role": role, "a1": preflight["a1"], "comparison": preflight["comparison"]},
            persist=out.commit,
            action=ACTION,
        )
        step = cfg["max_steps"]
        if (summary["steps"], summary["supervised_tokens"], summary["parameters"]) != (
            step,
            cfg["max_supervised_tokens"],
            5_575_944,
        ) or str(step) not in summary["evaluations"]:
            raise RuntimeError(f"{role} stopped before its registered endpoint")
        endpoints[role] = output / role / f"step-{step:06d}.pt"
        result[role] = {"file": endpoints[role].name, "sha256": file_sha256(endpoints[role]), "steps": step}
    if file_sha256(parent) != PARENT_SHA:
        raise RuntimeError("protected checkpoint changed")
    (output / "endpoint-lock.json").write_text(json.dumps(result, indent=2) + "\n")
    out.commit()

    v1_ids = {row["document_id"] for row in verified_rows(v1, "validation")}
    fresh_val = [row for row in verified_rows(a1, "validation") if row["document_id"] not in v1_ids]
    val = EvalSet(
        "a1-validation", list(pack(fresh_val, tokenizer, 512)), tokenizer, fresh_val, domain_map(fresh_val), "cuda"
    )
    for role, endpoint in endpoints.items():
        model = Foundation(validate_config(cfg)).cuda().eval()
        state = torch.load(endpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        fresh_result = evaluate_f3(model, val, cfg["batch_size"])
        (output / f"a1-validation-{role}.json").write_text(json.dumps(fresh_result, indent=2) + "\n")
        out.commit()
        del model
    checkpoint_diagnostics(endpoints.items(), v1, tokenizer_dir, output, cfg, out.commit, new_tokens=96)
    return result


@app.local_entrypoint()
def main(authorization: str = str(AUTH), measured: str = "research/ignition-02/measured.json"):
    auth = json.loads(Path(authorization).read_text())
    preflight = json.loads(Path(measured).read_text())
    require_approval(auth, preflight)
    print(json.dumps(train.remote(auth, preflight)))
