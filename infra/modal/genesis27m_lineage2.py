# ruff: noqa: E501
"""Genesis 27M lineage 2: continued pretraining (Stage A), Stage B dialogue, Stage C instruction, and an interactive chat.

Runs directly via ``modal run infra/modal/genesis27m_lineage2.py::<entrypoint>`` under the 2026-12-05 owner-authorized
$10.00 Genesis 27M budget and the owner-signed admission approval ``research/genesis-27m/admission-v2/approval-signed.json``
(sha256 287fe9e1...). Training reads only frozen, verified snapshots (A 4a36f0f7, B 0cf58f93, C d73e2174).
Every stage writes to a NEW append-only directory under ``/vol/genesis27m/<tag>/``; earlier lineage directories are never touched.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import modal
from infra.modal.genesis27m_opt_bench import (
    TOKENIZER_NAME,
    _check_a100,
    _pkg_info,
    image,
    output_volume,
    snapshots_volume,
    tokenizers_volume,
)
from infra.modal.plan import GPU_ID_A100_80GB

app = modal.App("nightfall-zero-genesis27m-lineage2")
ADMISSION_SHA256 = "287fe9e16c0176075dd49a00a29bc903c64623c3a09cc03c2a5dae7d9d537433"
OWNER_NOTE = (
    "owner (ferxalbs): session-scope instruction 2026-12-06 (CLAUDE.md $10 Genesis scope) executing the owner-signed admission "
    f"approval sha256 {ADMISSION_SHA256}"
)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@app.function(
    image=image,
    gpu=GPU_ID_A100_80GB,
    region=["us"],
    cpu=(4.0, 4.0),
    memory=(24576, 24576),
    timeout=2400,
    startup_timeout=300,
    retries=0,
    max_containers=1,
    volumes={"/vol/snapshots": snapshots_volume, "/vol/tokenizers": tokenizers_volume, "/vol/genesis27m": output_volume},
    block_network=True,
)
def run_stage(stage: str, tag: str, snapshot_id: str, tok_name: str, config_json: str, model_json: str, parent_rel: str, parent_sha256: str) -> str:
    """stage in {A, B-dialogue, C-instruction}; the parent checkpoint lives in nz-genesis27m and is digest-checked."""
    import torch

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation
    from rina.data.learning.tokenizer import Tokenizer

    gpu = _check_a100()
    cfg = json.loads(config_json)
    mcfg = json.loads(model_json)
    root = Path("/vol/genesis27m").resolve()
    parent = (root / parent_rel).resolve()
    if root not in parent.parents or not parent.is_file():
        raise ValueError("parent checkpoint must exist inside nz-genesis27m")
    if _sha(parent) != parent_sha256:
        raise PermissionError("parent checkpoint digest mismatch")
    snapshot = Path("/vol/snapshots") / snapshot_id
    tok_dir = Path("/vol/tokenizers") / tok_name
    letter = {"A": "A", "B-dialogue": "B", "C-instruction": "C"}[stage]
    out = root / tag / letter
    if out.exists():
        raise FileExistsError(f"{out} exists; a new experiment version needs a new tag")
    snap_sha = _sha(snapshot / "manifest.json")
    tok_sha = _sha(tok_dir / "manifest.json")
    t0 = time.perf_counter()
    if stage == "A":
        from rina.training.fi import ACTION, config_sha256, run
        from rina.training.rs01 import make_optimizer

        auth = {
            "owner": "Fernando Albornoz",
            "approver": OWNER_NOTE,
            "signed_on": "2026-12-06",
            "action": ACTION,
            "tag": tag,
            "configs": {cfg["name"]: config_sha256(cfg)},
            "snapshot": snapshot_id,
            "snapshot_manifest_sha256": snap_sha,
            "tokenizer_manifest_sha256": tok_sha,
        }

        def continuation(model, c):
            ck = torch.load(parent, map_location="cpu", weights_only=False)
            state = ck["training"]
            model.load_state_dict(state["model"])
            opt = make_optimizer(model, c)
            opt.load_state_dict(state["optimizer"])
            return opt, {
                "checkpoint": parent_rel,
                "checkpoint_sha256": parent_sha256,
                "historical_supervised_exposures": int(ck.get("supervised", 0)),
                "validation_ce": None,
            }

        summary = run(cfg, snapshot, tok_dir, out, authorization=auth, continuation=continuation, persist=output_volume.commit)
    else:
        from rina.training.communication import run_communication_stage

        import os

        os.chdir("/vol/snapshots")  # load_snapshot_conversations rejects absolute snapshot paths
        snapshot = Path(snapshot_id)
        tokenizer = Tokenizer(tok_dir, snapshot_id)
        conv_sha = _sha(snapshot / "conversation-manifest.json")
        src_sha = json.loads((snapshot / "manifest.json").read_text())["source_manifest_sha256"]
        binding = {
            "snapshot_id": snapshot_id,
            "snapshot_manifest_sha256": snap_sha,
            "conversation_manifest_sha256": conv_sha,
            "tokenizer_manifest_sha256": tok_sha,
            "tokenizer_sha256": tokenizer.manifest["model_sha256"],
            "source_manifest_sha256": src_sha,
            "parent_checkpoint_sha256": parent_sha256,
        }
        cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        auth = {
            "approver": OWNER_NOTE,
            "signed_on": "2026-12-06",
            "action": f"genesis27m-{stage}",
            "tag": tag,
            "config_sha256": cfg_hash,
            "binding": binding,
            "max_cost_usd": cfg["max_cost_usd"],
        }
        model = Foundation(FoundationConfig(**{**mcfg, "temporal_backend": "chunk_wy", "expert_backend": "grouped"})).to("cuda")
        summary = run_communication_stage(
            model, tokenizer, snapshot, cfg, out, auth, binding, stage=stage, parent_checkpoint=parent, persist=output_volume.commit
        )
    wall = time.perf_counter() - t0
    (out / "authorization.json").write_text(json.dumps(auth, indent=1, sort_keys=True) + "\n")
    manifest_extra = {
        "tag": tag, "stage": stage, "snapshot_id": snapshot_id, "tokenizer_dir": tok_name,
        "parent": parent_rel, "parent_sha256": parent_sha256, "gpu": gpu.name, "packages": _pkg_info(),
        "run_wall_seconds": wall, "admission_approval_sha256": ADMISSION_SHA256,
        "checkpoint_sha256": {p.name: _sha(p) for p in sorted(out.glob("*.pt"))},
    }
    (out / "lineage.json").write_text(json.dumps(manifest_extra, indent=1, sort_keys=True) + "\n")
    output_volume.commit()
    return json.dumps({"stage": stage, "tag": tag, "summary": summary})


@app.local_entrypoint()
def stage(stage_name: str, tag: str, snapshot_id: str, tok_name: str, config_path: str, model_path: str, parent_rel: str, parent_sha256: str) -> None:
    cfg = json.loads(Path(config_path).read_text())
    model = json.loads(Path(model_path).read_text())["model"]
    print(run_stage.remote(stage_name, tag, snapshot_id, tok_name, json.dumps(cfg), json.dumps(model), parent_rel, parent_sha256))
