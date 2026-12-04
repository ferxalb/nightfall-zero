# ruff: noqa: E501
"""First Intelligence campaign Modal job. Refuses without the owner-signed approval (`infra/modal/fi_plan.py::require_approval`);
nothing launches by import.

    modal run -m infra.modal.fi --authorization <signed.json> --phase ladder
    modal run -m infra.modal.fi --authorization <signed.json> --phase main     # runs only if choose_main() picks a width

Each arm is one A100-80GB container that trains with ``rina.training.fi.run`` into a NEW directory of volume ``nz-fi``
(``<tag>/<phase>/<arm>``): append-only step checkpoints, checkpoint.pt, manifest/metrics/summary/integrity/status. The
snapshot and tokenizer volumes are mounted read-only. Publication to the private checkpoint repo is a separate CPU job.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal
from infra.modal.fi_plan import (
    ACTION,
    CONFIG_DIR,
    LADDER,
    MAIN,
    PLANS,
    REGION,
    SEEDS_MAIN,
    SNAPSHOT,
    TOKENIZER,
    VOLUME,
    WIDTHS,
    choose_main,
    require_approval,
)
from infra.modal.plan import GPU_ID_A100_80GB

ENV = {
    "PYTHONHASHSEED": "0",
    "PYTHONPATH": "/repo/src:/repo",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
}
app = modal.App("nightfall-zero-fi", include_source=False)
_REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")

if modal.is_local():
    image = modal.Image.debian_slim(python_version="3.11").uv_sync(str(_REPO), extras=["neural", "tokenizer"], frozen=True, extra_options="--no-install-project").run_commands("rm -f /.uv/pyproject.toml /.uv/uv.lock").env(ENV).workdir("/repo")  # fmt: skip
    for _d in ("src", "infra", CONFIG_DIR):
        image = image.add_local_dir(_REPO / _d, f"/repo/{_d}")
else:
    image = modal.Image.debian_slim(python_version="3.11")

snap_ro = modal.Volume.from_name("nz-snapshots").read_only()
tok_ro = modal.Volume.from_name("nz-tokenizers").read_only()
out_vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
MAX_TIMEOUT = max(p.timeout_s for p in PLANS.values())


@app.function(
    image=image, gpu=GPU_ID_A100_80GB, region=REGION, cpu=(2.0, 2.0), memory=(16384, 16384), timeout=MAX_TIMEOUT, startup_timeout=180,
    scaledown_window=2, retries=0, max_containers=1, volumes={"/vol/snapshots": snap_ro, "/vol/tokenizers": tok_ro, "/vol/fi": out_vol}, block_network=True,
)  # fmt: skip
def train_arm(approval_json: str, key: str, cfg_json: str) -> str:
    import torch

    from rina.training import fi

    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_properties(0).name:
        raise RuntimeError("expected an A100-80GB; refusing any substitution")
    if not os.environ.get("MODAL_REGION", "").lower().startswith("us"):
        raise RuntimeError("not a United States region")
    Path("/tmp/fi-approval.json").write_text(approval_json, encoding="utf-8")  # noqa: S108
    approval = require_approval("/tmp/fi-approval.json", key, Path("/repo"))  # noqa: S108
    cfg = json.loads(cfg_json)
    if approval["configs"].get(cfg["name"]) != fi.config_sha256(cfg):
        raise PermissionError("config not bound by the approval")
    out = Path("/vol/fi") / approval["tag"] / key
    summary = fi.run(cfg, f"/vol/snapshots/{SNAPSHOT}", f"/vol/tokenizers/{TOKENIZER}", out, authorization=approval)
    out_vol.commit()
    return json.dumps({"key": key, "output": str(out), **summary}, sort_keys=True, allow_nan=False)


@app.function(image=image, cpu=1.0, memory=1024, timeout=120, volumes={"/vol/fi": out_vol}, block_network=True)
def ladder_results(tag: str) -> str:
    out_vol.reload()
    res = {}
    for name in WIDTHS:
        p = Path("/vol/fi") / tag / "ladder" / name / "summary.json"
        res[name] = json.loads(p.read_text())["best_validation_bits_per_byte"] if p.exists() else float("nan")
    return json.dumps(res)


@app.local_entrypoint()
def main(authorization: str, phase: str):
    if phase == "ladder":
        jobs = [(f"ladder/{n}", LADDER[n]) for n in WIDTHS]
    elif phase == "main":
        a = json.loads(Path(authorization).read_text())
        best = json.loads(ladder_results.remote(a["tag"]))
        chosen = choose_main(best)
        print(json.dumps({"ladder_best_bpb": best, "chosen": chosen}))
        if chosen is None:
            print(
                json.dumps(
                    {
                        "stop": "no width beats the existing checkpoint by more than the F3-A seed spread; phase M not run"
                    }
                )
            )
            return
        jobs = [(f"main/{chosen}/{s}", MAIN[chosen][s]) for s in SEEDS_MAIN]
    else:
        raise SystemExit("phase must be ladder or main")
    for key, cfg in jobs:
        approval = require_approval(authorization, key, _REPO)  # local preflight before any Modal call
        print(json.dumps({"action": ACTION, "key": key}))
        print(train_arm.remote(json.dumps(approval), key, json.dumps(cfg)))
