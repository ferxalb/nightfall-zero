"""Time-bounded, stage-persistent A100 profiling for the Foundation training path."""

from __future__ import annotations

import io
import json
import os
import tempfile
from pathlib import Path

import modal
from infra.modal import a0_deep, a0_deep_plan, checks, ignition_profile_plan
from infra.modal.app import a0_image

PLAN = ignition_profile_plan.PLAN
app = modal.App("nightfall-zero-ignition-profile", include_source=False)
evidence = modal.Volume.from_name(ignition_profile_plan.VOLUME_NAME, create_if_missing=True)
MOUNT = Path("/profile")
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")


def _copy_bandwidth() -> dict:
    """Effective read + write bandwidth on a 256 MiB device-to-device workload."""
    import torch

    source = torch.randn(2**26, device="cuda", dtype=torch.float32)
    target = torch.empty_like(source)
    target.copy_(source)
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(8):
        target.copy_(source)
    stop.record()
    stop.synchronize()
    size = source.numel() * source.element_size()
    elapsed_s = start.elapsed_time(stop) / 1000.0
    return {
        "effective_copy_GBps": 8 * 2 * size / elapsed_s / 1e9,
        "elapsed_s": elapsed_s,
        "bytes_per_copy": size,
        "copies": 8,
        "method": "CUDA event device-to-device copy; read + write bytes, no kernel DRAM counter",
    }


@app.function(
    image=a0_image,
    gpu=PLAN.gpu,
    cpu=(PLAN.cpu_cores, PLAN.cpu_cores),
    memory=(int(PLAN.memory_gib * 1024), int(PLAN.memory_gib * 1024)),
    timeout=PLAN.timeout_s,
    startup_timeout=ignition_profile_plan.STARTUP_TIMEOUT_S,
    retries=PLAN.max_retries,
    scaledown_window=2,
    max_containers=1,
    block_network=True,
    volumes={str(MOUNT): evidence},
)
def profile_task(task: str, campaign: str, expected_source: str) -> dict:
    import torch

    arm_name = ignition_profile_plan.TASKS[task]
    arm = next(a for a in a0_deep.ARMS if a.name == arm_name)
    source = checks.verify_source(ROOT, expected_source)
    directory = MOUNT / campaign / task
    evidence.reload()
    directory.mkdir(parents=True, exist_ok=True)
    hardware = checks.gpu_hardware(allow_bf16=arm.precision.startswith("bf16"))
    torch.cuda.set_per_process_memory_fraction(min(1.0, a0_deep.MEMORY_BUDGET_BYTES / hardware["memory_bytes"]))

    def persist(stage: str, row: dict) -> None:
        record = {
            "schema": "ignition-profile/1",
            "task": task,
            "campaign": campaign,
            "stage": stage,
            "source_tree": source,
            "plan_sha256": PLAN.digest(),
            "hardware": hardware,
            **row,
        }
        path = directory / f"{stage}.json"
        if path.exists():
            raise FileExistsError(path)
        # A task has one writer. Rename atomically, then commit before starting another stage.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as out:
            staged = Path(out.name)
            json.dump(checks.plain(record), out, indent=2)
            out.flush()
            os.fsync(out.fileno())
        staged.replace(path)
        evidence.commit()
        print(f"PROFILE_COMMITTED {campaign}/{task}/{stage}.json", flush=True)

    persist("started", {"config": a0_deep.cfg_for(arm).to_dict(), "arm": arm.name})
    if task == "fp32":
        persist("bandwidth", _copy_bandwidth())
    try:
        rates = a0_deep_plan.train_usd_per_second()

        def persist_measurement(stage: str, row: dict) -> None:
            if stage == "timing":
                row["estimated_fixture_supervised_tokens_per_usd"] = {
                    k: row["supervised_tokens_per_s"] / v for k, v in rates.items()
                }
            persist(stage, row)

        result = a0_deep.measure(arm, "cuda", warmup=2, steps=6, rates=rates, persist=persist_measurement)
    except Exception as exc:
        persist("failure", {"status": "error", "type": type(exc).__name__, "error": str(exc)[:800]})
        raise
    persist("completed", result)
    return {"task": task, "status": result["status"], "parity_ok": (result["parity"] or {}).get("ok")}


@app.local_entrypoint()
def run(authorization: str, campaign: str) -> None:
    source = checks.source_digest(ROOT)["sha256"]
    tasks = ignition_profile_plan.require_plan_approval(Path(authorization), source, campaign)
    # Atomically reserve this campaign before dispatch. No overwrite even from another client.
    claim = {"campaign": campaign, "tasks": tasks, "source_tree_sha256": source, "modal_app_id": app.app_id}
    try:
        with evidence.batch_upload(force=False) as batch:
            batch.put_file(io.BytesIO(json.dumps(claim).encode()), f"/{campaign}/dispatch.json")
    except FileExistsError as exc:
        raise PermissionError("campaign has already dispatched; retrieve existing evidence") from exc
    print("PROFILE_DISPATCH " + json.dumps(claim), flush=True)
    failures = []
    for task in tasks:
        try:
            result = profile_task.remote(task, campaign, source)
            print(json.dumps(result), flush=True)
            if result["status"] != "ok":
                failures.append(task)
        except Exception as exc:  # noqa: BLE001  (each later task has its own timeout and signed allocation)
            print(json.dumps({"task": task, "error": str(exc)[:800]}), flush=True)
            failures.append(task)
    if failures:
        raise RuntimeError(f"profiling tasks incomplete: {failures}")
