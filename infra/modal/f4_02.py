# ruff: noqa: E501
"""F4-02 Modal job (one GPU job per F3-A seed). Refuses without an owner-signed approval (`infra/modal/f4_02_plan.py::require_approval`); nothing launches by import.

modal run -m infra.modal.f4_02 --authorization <signed.json> --seed 20261210

Writes four append-only arm directories (checkpoint.pt, summary.json, manifest.json, integrity.json, status.json, init_report.json, metrics.jsonl) plus f4-02-result.json and
protected.json (F3-A checkpoint sha256 before/after) to a NEW path of volume nz-h1. Publishing to the private checkpoint repo is a separate CPU job with its own authorization."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import modal
from infra.modal.f3a_plan import CONFIG_DIR, REGION
from infra.modal.f3b1_plan import recorded_f3a
from infra.modal.f4_02_plan import (
    ACTION,
    F3A_CHECKPOINT_ROOT,
    F4_01_REFERENCES,
    OUTPUT_PREFIX,
    PLANS,
    VOLUME,
    execution_sources,
    require_approval,
)
from infra.modal.plan import GPU_ID_A100_80GB

SNAPSHOT = "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"  # F3-A frozen snapshot (read-only)
TOKENIZER = "tokenizer-bpe8192-f3"
ENV = {
    "PYTHONHASHSEED": "0",
    "PYTHONPATH": "/repo/src:/repo",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}
app = modal.App("nightfall-zero-f4-02", include_source=False)
_REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")

if modal.is_local():
    image = modal.Image.debian_slim(python_version="3.11").uv_sync(str(_REPO), extras=["neural", "tokenizer"], frozen=True, extra_options="--no-install-project").run_commands("rm -f /.uv/pyproject.toml /.uv/uv.lock").env(ENV).workdir("/repo")  # fmt: skip
    for _d in ("src", "infra", CONFIG_DIR, "research/f3a/results"):
        image = image.add_local_dir(_REPO / _d, f"/repo/{_d}")
    for _f in F4_01_REFERENCES:  # the F4-01 a4 evaluations that arm 1 must reproduce (one file per seed)
        image = image.add_local_file(_REPO / _f, f"/repo/{_f}")
else:
    image = modal.Image.debian_slim(python_version="3.11")

ckpt_ro = modal.Volume.from_name("nz-checkpoints").read_only()
snap_ro = modal.Volume.from_name("nz-snapshots").read_only()
tok_ro = modal.Volume.from_name("nz-tokenizers").read_only()
out_vol = modal.Volume.from_name(VOLUME, create_if_missing=True)


def _sha(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as s:
        for c in iter(lambda: s.read(1 << 23), b""):
            h.update(c)
    return h.hexdigest()


def _job(approval: dict, seed: int) -> str:
    import torch

    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_properties(0).name:
        raise RuntimeError("expected an A100-80GB; refusing any substitution")
    if not os.environ.get("MODAL_REGION", "").lower().startswith("us"):
        raise RuntimeError("not a United States region")
    Path("/tmp/f4-02-approval.json").write_text(json.dumps(approval), encoding="utf-8")  # noqa: S108
    require_approval("/tmp/f4-02-approval.json", seed, Path("/repo"))  # noqa: S108
    from rina.training import f4_02

    ckpt = Path("/vol/checkpoints") / F3A_CHECKPOINT_ROOT / f"f1-s{seed}" / "checkpoint.pt"
    before = _sha(ckpt)
    if before != recorded_f3a(Path("/repo"))[f"f1-s{seed}"]["checkpoint_sha256"]:
        raise PermissionError("F3-A checkpoint differs from its committed record")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    out = Path("/vol/h1") / f"{OUTPUT_PREFIX}-{approval['tag']}" / f"s{seed}"
    result = f4_02.run_seed(
        f"/repo/{CONFIG_DIR}/f1-s{seed}.json",
        f"/vol/snapshots/{SNAPSHOT}",
        f"/vol/tokenizers/{TOKENIZER}",
        str(ckpt),
        str(out),
        f"/repo/research/f3a/results/f1-s{seed}/manifest.json",
        f"/repo/research/f4/results/s{seed}/f4-01-result.json",
        f"/repo/research/f3a/results/f1-s{seed}/summary.json",
    )
    after = _sha(ckpt)
    protected = {
        "checkpoint": str(ckpt),
        "sha256_before": before,
        "sha256_after": after,
        "unchanged": after == before,
        "protected": ["f1-s20261210", "f1-s20261211", "f1-s20261212"],
    }
    (out / "protected.json").write_text(json.dumps(protected, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    result["job_wall_seconds"] = time.monotonic() - started
    result["f3a_checkpoint_unchanged"] = protected["unchanged"]
    (out / "f4-02-job.json").write_text(
        json.dumps(
            {k: v for k, v in result.items() if k in ("job_wall_seconds", "f3a_checkpoint_unchanged")},
            indent=1,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    out_vol.commit()
    return json.dumps(
        {
            "seed": seed,
            "job_wall_seconds": result["job_wall_seconds"],
            "f3a_checkpoint_unchanged": result["f3a_checkpoint_unchanged"],
            "output": str(out),
            "arms": result["arms"],
        },
        sort_keys=True,
        allow_nan=False,
    )


def _fn(seed: int):
    return app.function(
        image=image, gpu=GPU_ID_A100_80GB, region=REGION, cpu=(2.0, 2.0), memory=(8192, 8192), timeout=PLANS[seed].timeout_s, startup_timeout=180, scaledown_window=2, retries=0, max_containers=1,
        volumes={"/vol/checkpoints": ckpt_ro, "/vol/snapshots": snap_ro, "/vol/tokenizers": tok_ro, "/vol/h1": out_vol}, block_network=True,
    )  # fmt: skip


@_fn(20261210)
def seed_20261210(approval_json: str) -> str:
    return _job(json.loads(approval_json), 20261210)


@_fn(20261211)
def seed_20261211(approval_json: str) -> str:
    return _job(json.loads(approval_json), 20261211)


@_fn(20261212)
def seed_20261212(approval_json: str) -> str:
    return _job(json.loads(approval_json), 20261212)


@app.local_entrypoint()
def main(authorization: str, seed: int):
    approval = require_approval(authorization, seed, _REPO)  # local preflight, no Modal call before this passes
    print(json.dumps({"action": ACTION, "seed": seed, "sources": len(execution_sources(_REPO))}))
    print(
        {20261210: seed_20261210, 20261211: seed_20261211, 20261212: seed_20261212}[seed].remote(json.dumps(approval))
    )
