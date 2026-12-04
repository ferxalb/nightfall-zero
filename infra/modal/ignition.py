"""One network-isolated A100 continuation. No corpus or checkpoint publication."""

import json
import os
import time
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
from infra.modal.ignition_plan import (
    ACTION,
    AUTH,
    PARENT_CE,
    PARENT_PATH,
    PARENT_SHA,
    PARENT_TOPOLOGY,
    PLAN,
    ROOT,
    SNAPSHOT,
    TAG,
    TOKENIZER,
    config,
    require_approval,
)

app = modal.App("nightfall-zero-ignition-01", include_source=False)
out_volume = modal.Volume.from_name("nz-fi", create_if_missing=True)
if modal.is_local():
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_sync(str(ROOT), extras=["neural", "tokenizer"], frozen=True, extra_options="--no-install-project")
        .env({"PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    )
    for name in ("src", "infra", "configs"):
        image = image.add_local_dir(ROOT / name, f"/repo/{name}")
    for name in ("pyproject.toml", "uv.lock"):
        image = image.add_local_file(ROOT / name, f"/repo/{name}")
else:
    image = modal.Image.debian_slim(python_version="3.11")


@app.function(
    image=image,
    gpu=PLAN.gpu,
    region=["us"],
    cpu=(2.0, 2.0),
    memory=(16384, 16384),
    timeout=PLAN.timeout_s,
    startup_timeout=180,
    scaledown_window=2,
    max_containers=1,
    retries=0,
    block_network=True,
    volumes={
        "/vol/snapshots": modal.Volume.from_name("nz-snapshots").read_only(),
        "/vol/tokenizers": modal.Volume.from_name("nz-tokenizers").read_only(),
        "/vol/h1": modal.Volume.from_name("nz-h1").read_only(),
        "/vol/fi": out_volume,
    },
)
def train(approval_json: str):
    import torch

    from rina.training.fi import run
    from rina.training.ignition import paired_diagnostics, restore_parent

    root = Path("/repo")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "authorization.json"
        path.write_text(approval_json)
        approval = require_approval(path, root)
    properties = torch.cuda.get_device_properties(0)
    if "A100" not in properties.name or properties.total_memory < 75 * 1024**3:
        raise RuntimeError("IGNITION-01 requires an A100 80 GB")
    if not os.environ.get("MODAL_REGION", "").lower().startswith("us"):
        raise RuntimeError("IGNITION-01 requires US execution")
    output = Path("/vol/fi") / TAG
    parent = Path("/vol/h1") / PARENT_PATH / "checkpoint.pt"
    initializer = partial(
        restore_parent,
        parent,
        sha256=PARENT_SHA,
        topology_sha256=PARENT_TOPOLOGY,
        validation_ce=PARENT_CE,
    )
    started = time.monotonic()
    cfg = config(root)
    snapshot = Path("/vol/snapshots") / SNAPSHOT
    tokenizer = Path("/vol/tokenizers") / TOKENIZER
    summary = run(
        cfg,
        snapshot,
        tokenizer,
        output,
        authorization=approval,
        continuation=initializer,
        persist=out_volume.commit,
        action=ACTION,
    )
    if summary["best_step"] > 0 and time.monotonic() - started < PLAN.timeout_s - 220:
        paired_diagnostics(
            parent, output / summary["best_checkpoint"], snapshot, tokenizer, output, cfg, out_volume.commit
        )
    return summary


@app.local_entrypoint()
def main(authorization: str = AUTH):
    approval = require_approval(authorization)
    print(json.dumps(train.remote(json.dumps(approval)), allow_nan=False))
