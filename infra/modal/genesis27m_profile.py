"""One tightly bounded A100 profile of the exact Genesis 27M shape.

This job has no snapshot/tokenizer mount, network access, checkpoint output,
or training authorization. Disposable random token IDs are used only to
measure the candidate's actual forward/backward path; all in-memory weights
are discarded when the container exits.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path

import modal
from infra.modal import genesis27m_plan
from infra.modal.plan import GPU_ID_A100_80GB

ENV = {
    "PYTHONHASHSEED": "0",
    "PYTHONPATH": "/repo/src:/repo",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
}
app = modal.App("nightfall-zero-genesis27m-profile")
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")

if modal.is_local():
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_sync(str(ROOT), extras=["neural", "cloud"], frozen=True, extra_options="--no-install-project")
        .run_commands("rm -f /.uv/pyproject.toml /.uv/uv.lock")
        .env(ENV)
        .workdir("/repo")
    )
    for _directory in ("src", "infra", "scripts", "configs", ".github/workflows"):
        image = image.add_local_dir(ROOT / _directory, f"/repo/{_directory}")
    image = image.add_local_file(ROOT / "pyproject.toml", "/repo/pyproject.toml").add_local_file(
        ROOT / "uv.lock", "/repo/uv.lock"
    )
else:
    image = modal.Image.debian_slim(python_version="3.11")

evidence_volume = modal.Volume.from_name("nz-genesis27m", create_if_missing=True)


def _expert_summary(load) -> dict:
    rows = []
    for loop in load:
        values = [float(value) for value in loop.detach().cpu().tolist()]
        total = sum(values)
        probs = [value / total for value in values if value > 0] if total else []
        entropy = -sum(p * math.log(p) for p in probs)
        rows.append(
            {
                "fraction_by_expert": values,
                "experts_used": sum(value > 0 for value in values),
                "normalized_entropy": entropy / math.log(max(2, len(values))),
                "max_fraction": max(values, default=0.0),
            }
        )
    return {"per_recurrent_loop": rows}


def _profile(progress_callback=None) -> dict:
    import torch
    from scripts.genesis27m_accounting import account

    from rina.architecture.config import FoundationConfig
    from rina.architecture.foundation import Foundation, foundation_loss
    from rina.training.step import train_step

    script_started = time.perf_counter()
    cfg = FoundationConfig.from_yaml(ROOT / "configs/models/genesis-27m.yaml")
    profile = genesis27m_plan.PROFILE
    seed = profile["seed"]
    batch_size = profile["batch_size"]
    seq_len = profile["seq_len"]
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_properties(0).name:
        raise RuntimeError("profile requires one NVIDIA A100; refusing any substitution")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory < 75 * 1024**3:
        raise RuntimeError("profile requires the 80 GB A100")
    if not os.environ.get("MODAL_REGION", "").lower().startswith("us"):
        raise RuntimeError("profile must execute in a United States region")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = Foundation(cfg).to("cuda")
    model.train()
    actual_parameters = sum(parameter.numel() for parameter in model.parameters())
    accounting = account(cfg)
    if actual_parameters != accounting["parameters"]["total"]:
        raise RuntimeError("instantiated and analytical parameter counts differ")

    generator = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randint(2, cfg.vocab, (batch_size, seq_len), device="cuda", generator=generator)
    valid = torch.ones_like(ids, dtype=torch.bool)
    reset = torch.zeros_like(valid)
    with torch.no_grad():
        initial_logits, initial_state, initial_balance, initial_load = model(ids, valid=valid, reset=reset)
        _, initial_ce = foundation_loss(
            initial_logits, initial_balance, ids, valid, reset, balance_coef=0, impl="ignore_index"
        )
    if (
        not torch.isfinite(initial_logits).all()
        or not torch.isfinite(initial_state).all()
        or not torch.isfinite(initial_ce)
    ):
        raise FloatingPointError("nonfinite initial logits, recurrent state, or cross-entropy")

    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    update = {"supervised_tokens": batch_size * (seq_len - 1)}
    samples = []
    norms = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    n_total = profile["warmup_steps"] + profile["measured_steps"]
    for index in range(n_total):
        torch.cuda.synchronize()
        step_started = time.perf_counter()
        update = train_step(
            model,
            optimizer,
            [(ids, valid, reset)],
            loss_impl="ignore_index",
            balance_coef=0.01,
            before_optimizer=lambda current: norms.append(
                float(torch.nn.utils.clip_grad_norm_(current.parameters(), 1.0, error_if_nonfinite=True))
            ),
        )
        torch.cuda.synchronize()
        duration = time.perf_counter() - step_started
        if not math.isfinite(float(update["loss"])) or not math.isfinite(float(update["supervised_tokens"])):
            raise FloatingPointError("nonfinite disposable profile update")
        if index >= profile["warmup_steps"]:
            samples.append(duration)
        if progress_callback is not None and ((index + 1) % 10 == 0 or index + 1 == n_total):
            progress_callback(
                {
                    "update": index + 1,
                    "phase": "warmup" if index < profile["warmup_steps"] else "measured",
                    "step_seconds": duration,
                    "last_loss": float(update["loss"]),
                    "supervised_tokens_per_update": int(update["supervised_tokens"]),
                    "latest_gradient_norm": norms[-1] if norms else None,
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                }
            )
    optimizer_state_bytes = sum(
        value.numel() * value.element_size()
        for state in optimizer.state.values()
        for value in state.values()
        if torch.is_tensor(value)
    )
    with torch.no_grad():
        final_logits, final_state, final_balance, final_load = model(ids, valid=valid, reset=reset)
        _, final_ce = foundation_loss(
            final_logits, final_balance, ids, valid, reset, balance_coef=0, impl="ignore_index"
        )

    median_step = statistics.median(samples)
    p95_step = sorted(samples)[math.ceil(0.95 * len(samples)) - 1]
    tokens_per_step = int(update["supervised_tokens"])
    measured_tokens = tokens_per_step * len(samples)
    measured_wall = sum(samples)
    return {
        "schema": "rina-genesis27m-profile-v1",
        "action": genesis27m_plan.ACTION,
        "profile_only": True,
        "training_corpus_tokens": 0,
        "checkpoint_written": False,
        "temporary_optimizer_updates": n_total,
        "weights_discarded_on_exit": True,
        "model_config": cfg.to_dict(),
        "parameters": {
            "instantiated": actual_parameters,
            "analytical": accounting["parameters"]["total"],
            "matches": actual_parameters == accounting["parameters"]["total"],
            "active_parameter_uses_per_token": accounting["parameters"]["active_parameter_uses_per_token"],
        },
        "hardware": {
            "gpu_name": gpu.name,
            "gpu_memory_bytes": gpu.total_memory,
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "device_count": torch.cuda.device_count(),
        },
        "batch_size": batch_size,
        "seq_len": seq_len,
        "supervised_tokens_per_update": tokens_per_step,
        "warmup_steps": profile["warmup_steps"],
        "measured_steps": len(samples),
        "throughput": {
            "measured_supervised_tokens": measured_tokens,
            "measured_wall_seconds_including_sync": measured_wall,
            "measured_supervised_tokens_per_second": measured_tokens / max(measured_wall, 1e-12),
            "full_profile_seconds": time.perf_counter() - script_started,
            "median_step_seconds": median_step,
            "p95_step_seconds": p95_step,
            "tokens_per_second_at_median_step": tokens_per_step / median_step,
        },
        "memory": {
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            "actual_initialized_adam_state_bytes": optimizer_state_bytes,
            "initial_recurrent_state_shape": list(initial_state.shape),
            "initial_recurrent_state_bytes": initial_state.numel() * initial_state.element_size(),
            "recurrent_state_bytes_per_sequence": accounting["memory"]["fp32_recurrent_state_bytes_per_sequence"],
        },
        "stability": {
            "initial_loss": float(initial_ce),
            "final_loss_on_disposable_batch": float(final_ce),
            "initial_outputs_finite": True,
            "final_outputs_finite": bool(torch.isfinite(final_logits).all() and torch.isfinite(final_state).all()),
            "max_gradient_norm": max(norms, default=0.0),
            "all_gradient_norms_finite": all(math.isfinite(value) for value in norms),
        },
        "routing": {
            "initial": _expert_summary(initial_load),
            "after_disposable_updates": _expert_summary(final_load),
            "these are profile routes, not evidence of trained specialization": True,
        },
        "limits": accounting["limitations"],
    }


@app.function(
    image=image,
    gpu=GPU_ID_A100_80GB,
    region=genesis27m_plan.REGION,
    cpu=(2.0, 2.0),
    memory=(16384, 16384),
    timeout=genesis27m_plan.TIMEOUT_SECONDS,
    startup_timeout=genesis27m_plan.STARTUP_TIMEOUT_SECONDS,
    scaledown_window=2,
    retries=0,
    max_containers=1,
    volumes={"/vol/genesis27m": evidence_volume},
    block_network=True,
)
def profile_target(authorization_json: str) -> str:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json") as approval_file:
        approval_file.write(authorization_json)
        approval_file.flush()
        approval = genesis27m_plan.require_profile_approval(Path(approval_file.name))
    output = Path("/vol/genesis27m/profiles") / approval["tag"]
    output.mkdir(parents=True, exist_ok=False)
    progress_path = output / "profile-progress.jsonl"
    last_progress = {"update": 0}

    def persist_progress(row):
        last_progress.update(row)
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        evidence_volume.commit()

    try:
        result = _profile(progress_callback=persist_progress)
    except Exception as exc:
        failure = {
            "schema": "rina-genesis27m-profile-failure-v1",
            "tag": approval["tag"],
            "plan_sha256": approval["plan_sha256"],
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "last_committed_progress": last_progress,
        }
        (output / "profile-failure.json").write_text(
            json.dumps(failure, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        evidence_volume.commit()
        raise
    result["authorization"] = {
        "approver": approval["approver"],
        "signed_on": approval["signed_on"],
        "plan_sha256": approval["plan_sha256"],
    }
    destination = output / "profile.json"
    destination.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    evidence_volume.commit()
    return json.dumps(
        {"path": str(destination), "parameters": result["parameters"], "throughput": result["throughput"]}
    )


@app.local_entrypoint()
def main(authorization: str) -> None:
    approval = genesis27m_plan.require_profile_approval(authorization)
    print(json.dumps({"preflight": "passed", "action": approval["action"], "tag": approval["tag"]}))
    print(profile_target.remote(json.dumps(approval, sort_keys=True)))
