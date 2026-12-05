"""Bounded, snapshot-only Stage A/B/C training entrypoint for Genesis 27M.

Nothing launches on import. GitHub Actions invokes one stage only after a
separate owner-signed, source/data/config-bound authorization passes preflight.
All jobs use a single A100-80GB in the United States, private volumes, and no
network access from the training container.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import modal
from infra.modal import genesis27m_plan
from infra.modal.plan import GPU_ID_A100_80GB

OWNER = "Fernando Albornoz"
REGION = ["us"]
GITHUB_ACTIONS_LINUX_USD_PER_MINUTE = 0.006
GITHUB_ACTIONS_MAX_JOB_MINUTES = 390
GITHUB_ACTIONS_MAX_COST_USD = GITHUB_ACTIONS_LINUX_USD_PER_MINUTE * GITHUB_ACTIONS_MAX_JOB_MINUTES
STAGE_LIMITS = {
    "A": {"action": "genesis27m-stage-a", "timeout": 21_600, "startup_timeout": 180, "max_cost_usd": 20.31},
    "B-dialogue": {
        "action": "genesis27m-B-dialogue",
        "timeout": 3_600,
        "startup_timeout": 180,
        "max_cost_usd": 3.57,
    },
    "C-instruction": {
        "action": "genesis27m-C-instruction",
        "timeout": 3_600,
        "startup_timeout": 180,
        "max_cost_usd": 3.57,
    },
}
for _limits in STAGE_LIMITS.values():
    _limits["github_actions_max_job_minutes"] = GITHUB_ACTIONS_MAX_JOB_MINUTES
    _limits["github_actions_rate_usd_per_minute"] = GITHUB_ACTIONS_LINUX_USD_PER_MINUTE
    _limits["github_actions_max_cost_usd"] = GITHUB_ACTIONS_MAX_COST_USD
    _limits["combined_max_cost_usd"] = round(_limits["max_cost_usd"] + GITHUB_ACTIONS_MAX_COST_USD, 2)
STAGE_A_SOURCE_FILES = (
    "infra/modal/genesis27m_train.py",
    "infra/modal/genesis27m_plan.py",
    "configs/models/genesis-27m.yaml",
    "src/rina/architecture/config.py",
    "src/rina/architecture/dispatch.py",
    "src/rina/architecture/foundation.py",
    "src/rina/architecture/temporal.py",
    "src/rina/data/learning/fast.py",
    "src/rina/data/learning/packing.py",
    "src/rina/data/learning/tokenizer.py",
    "src/rina/data/deduplication/dedup.py",
    "src/rina/data/provenance/schema.py",
    "src/rina/data/snapshots/snapshot.py",
    "src/rina/training/engine.py",
    "src/rina/training/f3a.py",
    "src/rina/training/fi.py",
    "src/rina/training/rs01.py",
    "src/rina/training/step.py",
    "infra/modal/plan.py",
    ".github/workflows/genesis27m-train.yml",
    "pyproject.toml",
    "scripts/genesis27m_training_authorization.py",
    "uv.lock",
)
STAGE_BC_SOURCE_FILES = (
    *STAGE_A_SOURCE_FILES,
    "src/rina/data/learning/conversations.py",
    "src/rina/inference/chat.py",
    "src/rina/inference/runtime.py",
    "src/rina/training/communication.py",
)

ENV = {
    "PYTHONHASHSEED": "0",
    "PYTHONPATH": "/repo/src:/repo",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
}
app = modal.App("nightfall-zero-genesis27m-training")
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")

if modal.is_local():
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_sync(str(ROOT), extras=["neural", "tokenizer", "cloud"], frozen=True, extra_options="--no-install-project")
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

snapshots = modal.Volume.from_name("nz-snapshots").read_only()
tokenizers = modal.Volume.from_name("nz-tokenizers").read_only()
output_volume = modal.Volume.from_name("nz-genesis27m", create_if_missing=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha256(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def execution_digests(stage: str, root: Path = ROOT) -> dict[str, str]:
    files = STAGE_A_SOURCE_FILES if stage == "A" else STAGE_BC_SOURCE_FILES
    return {name: sha256(root / name) for name in files}


def worst_case_modal_cost_usd(timeout_seconds: int, startup_timeout_seconds: int) -> float:
    from decimal import Decimal

    total = (
        genesis27m_plan.per_second_usd() * (timeout_seconds + startup_timeout_seconds) + genesis27m_plan.EXTRA_INFRA_USD
    )
    return float(total.quantize(Decimal("0.01")))


def _validate_relative_checkpoint_path(parent_path: str, expected_stage: str, expected_tag: str | None = None) -> Path:
    parsed = Path(str(parent_path or ""))
    if (
        parsed.is_absolute()
        or ".." in parsed.parts
        or len(parsed.parts) != 3
        or parsed.parts[1] != expected_stage
        or not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,63}", parsed.parts[0])
        or not re.fullmatch(r"[A-Za-z0-9._-]+", parsed.name)
    ):
        raise ValueError("parent checkpoint path must be a safe <tag>/<stage>/<file> path inside nz-genesis27m")
    if expected_tag is not None and parsed.parts[0] != expected_tag:
        raise ValueError("conversation-stage execution scope must bind its same-campaign parent checkpoint")
    return parsed


def execution_environment(stage: str, authorization: dict) -> dict:
    """Describe the exact data, checkpoint, and network scope for a paid stage."""
    if stage not in STAGE_LIMITS:
        raise ValueError("stage must be A, B-dialogue, or C-instruction")
    snapshot_id = authorization.get("snapshot") or authorization.get("binding", {}).get("snapshot_id")
    if not re.fullmatch(r"[0-9a-f]{64}", str(snapshot_id or "")):
        raise ValueError("execution scope must bind one frozen snapshot digest")
    for field in ("snapshot_manifest_sha256", "tokenizer_manifest_sha256", "tokenizer_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(authorization.get(field, ""))):
            raise ValueError(f"execution scope must bind a valid {field}")
    if stage == "A":
        output_stage = "A"
    elif stage == "B-dialogue":
        output_stage = "B"
    else:
        output_stage = "C"
    parent = authorization.get("parent_checkpoint_path")
    parent_sha256 = authorization.get("parent_checkpoint_sha256")
    if stage == "A":
        if (parent is None) != (parent_sha256 is None):
            raise ValueError("Stage A continuation requires both parent_checkpoint_path and parent_checkpoint_sha256")
        if parent is not None:
            _validate_relative_checkpoint_path(parent, "A")
            if not re.fullmatch(r"[0-9a-f]{64}", str(parent_sha256 or "")):
                raise ValueError("Stage A continuation requires a valid 64-hex parent_checkpoint_sha256")
    else:
        expected_parent_stage = "A" if stage == "B-dialogue" else "B"
        _validate_relative_checkpoint_path(parent, expected_parent_stage, expected_tag=authorization.get("tag"))
        if not re.fullmatch(r"[0-9a-f]{64}", str(parent_sha256 or "")):
            raise ValueError("conversation-stage execution scope must bind a valid 64-hex parent_checkpoint_sha256")
    return {
        "provider": "modal",
        "region": REGION,
        "gpu": GPU_ID_A100_80GB,
        "gpu_count": 1,
        "network_access": "blocked",
        "inputs": {
            "snapshot": {
                "volume": "nz-snapshots",
                "mount": "/vol/snapshots",
                "access": "read_only",
                "path": f"/vol/snapshots/{snapshot_id}",
                "manifest_sha256": authorization.get("snapshot_manifest_sha256"),
                "splits_read": ["train", "validation"],
                "test_split_read": False,
            },
            "tokenizer": {
                "volume": "nz-tokenizers",
                "mount": "/vol/tokenizers",
                "access": "read_only",
                "manifest_sha256": authorization.get("tokenizer_manifest_sha256"),
                "model_sha256": authorization.get("tokenizer_sha256"),
            },
        },
        "output": {
            "volume": "nz-genesis27m",
            "mount": "/vol/genesis27m",
            "access": "private_read_write",
            "path": f"/vol/genesis27m/{authorization.get('tag')}/{output_stage}",
            "parent_checkpoint_path": parent,
            "parent_checkpoint_sha256": parent_sha256,
            "publication": "none",
        },
    }


def stopping_conditions(
    stage: str,
    config: dict,
    *,
    timeout_seconds: int | None = None,
    github_actions_max_job_minutes: int | None = None,
) -> dict:
    limits = STAGE_LIMITS[stage]
    eff_timeout = limits["timeout"] if timeout_seconds is None else int(timeout_seconds)
    eff_gh_minutes = (
        GITHUB_ACTIONS_MAX_JOB_MINUTES
        if github_actions_max_job_minutes is None
        else int(github_actions_max_job_minutes)
    )
    eff_gh_cost = round(eff_gh_minutes * GITHUB_ACTIONS_LINUX_USD_PER_MINUTE, 4)
    eff_combined = round(float(config["max_cost_usd"]) + eff_gh_cost, 2)
    if stage == "A":
        early_stop = {
            "metric": "validation_bits_per_byte",
            "patience_evaluations": config["patience"],
            "min_delta": config["min_delta_bpb"],
            "diverge_margin": config["diverge_margin_bpb"],
        }
    else:
        early_stop = {
            "metric": "validation_assistant_cross_entropy" if stage == "C-instruction" else "validation_cross_entropy",
            "patience_evaluations": config["patience"],
            "min_delta": config["min_delta_ce"],
            "diverge_margin": config["diverge_margin_ce"],
        }
    return {
        "max_steps": config["max_steps"],
        "max_epochs": config["max_epochs"],
        "max_supervised_tokens": config["max_supervised_tokens"],
        "max_seconds": config["max_seconds"],
        "max_cost_usd": config["max_cost_usd"],
        "max_combined_cost_usd": eff_combined,
        "github_actions_max_job_minutes": eff_gh_minutes,
        "evaluation_every_steps": config["eval_every"],
        "early_stopping": early_stop,
        "abort_on_nonfinite_loss_or_gradient": True,
        "honor_private_volume_STOP_file": True,
        "provider_timeout_seconds": eff_timeout,
        "provider_startup_timeout_seconds": limits["startup_timeout"],
        "provider_retries": 0,
    }


def config_sha256(stage: str, config: dict) -> str:
    return canonical_sha256(config)


def plan_payload(stage: str, authorization: dict) -> dict:
    return {
        "action": authorization.get("action"),
        "owner": authorization.get("owner"),
        "approver": authorization.get("approver"),
        "signed_on": authorization.get("signed_on"),
        "tag": authorization.get("tag"),
        "stage": stage,
        "config_sha256": authorization.get("config_sha256"),
        "snapshot": authorization.get("snapshot"),
        "snapshot_manifest_sha256": authorization.get("snapshot_manifest_sha256"),
        "tokenizer_manifest_sha256": authorization.get("tokenizer_manifest_sha256"),
        "tokenizer_sha256": authorization.get("tokenizer_sha256"),
        "binding": authorization.get("binding"),
        "parent_checkpoint_path": authorization.get("parent_checkpoint_path"),
        "profile_evidence_path": authorization.get("profile_evidence_path"),
        "profile_sha256": authorization.get("profile_sha256"),
        "measured_profile_tokens_per_second": authorization.get("measured_profile_tokens_per_second"),
        "data_budget": authorization.get("data_budget"),
        "throughput_plan": authorization.get("throughput_plan"),
        "stopping_conditions": authorization.get("stopping_conditions"),
        "execution_sources": authorization.get("execution_sources"),
        "execution_environment": authorization.get("execution_environment"),
        "timeout_seconds": authorization.get("timeout_seconds"),
        "startup_timeout_seconds": authorization.get("startup_timeout_seconds"),
        "max_cost_usd": authorization.get("max_cost_usd"),
        "github_actions_max_job_minutes": authorization.get("github_actions_max_job_minutes"),
        "github_actions_rate_usd_per_minute": authorization.get("github_actions_rate_usd_per_minute"),
        "github_actions_max_cost_usd": authorization.get("github_actions_max_cost_usd"),
        "combined_max_cost_usd": authorization.get("combined_max_cost_usd"),
        "max_supervised_tokens": authorization.get("max_supervised_tokens"),
    }


def verify_training_approval(stage: str, authorization: dict, config: dict) -> None:
    if stage not in STAGE_LIMITS:
        raise ValueError("stage must be A, B-dialogue, or C-instruction")
    limits = STAGE_LIMITS[stage]
    if (
        authorization.get("action") != limits["action"]
        or authorization.get("owner") != OWNER
        or authorization.get("approver") != OWNER
        or not authorization.get("signed_on")
    ):
        raise PermissionError("an owner-signed authorization for this exact Genesis stage is required")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,63}", str(authorization.get("tag", ""))):
        raise ValueError("authorization tag is invalid")
    if authorization.get("execution_sources") != execution_digests(stage):
        raise PermissionError("authorization does not bind the exact stage source files")
    if authorization.get("execution_environment") != execution_environment(stage, authorization):
        raise PermissionError("authorization does not bind the exact private data and checkpoint scope")
    actual_config_sha = config_sha256(stage, config)
    if authorization.get("config_sha256") != actual_config_sha:
        raise PermissionError("authorization does not bind the exact training configuration")
    timeout_seconds = authorization.get("timeout_seconds")
    if not isinstance(timeout_seconds, int) or not 0 < timeout_seconds <= limits["timeout"]:
        raise PermissionError("authorization timeout exceeds or violates the registered stage ceiling")
    if authorization.get("startup_timeout_seconds") != limits["startup_timeout"]:
        raise PermissionError("authorization startup timeout differs from the registered stage ceiling")
    max_cost_usd = float(authorization.get("max_cost_usd", 0))
    if not 0 < max_cost_usd <= limits["max_cost_usd"]:
        raise PermissionError("authorization cost exceeds or violates the registered stage ceiling")
    if max_cost_usd < worst_case_modal_cost_usd(timeout_seconds, limits["startup_timeout"]):
        raise PermissionError("authorization cost cap is below worst-case Modal timeout cost")
    gh_minutes = authorization.get("github_actions_max_job_minutes")
    if not isinstance(gh_minutes, int) or not 0 < gh_minutes <= GITHUB_ACTIONS_MAX_JOB_MINUTES:
        raise PermissionError("authorization github_actions_max_job_minutes exceeds ceiling")
    if authorization.get("github_actions_rate_usd_per_minute") != GITHUB_ACTIONS_LINUX_USD_PER_MINUTE:
        raise PermissionError("authorization does not bind the current github_actions_rate_usd_per_minute")
    expected_gh_cost = round(gh_minutes * GITHUB_ACTIONS_LINUX_USD_PER_MINUTE, 4)
    if round(float(authorization.get("github_actions_max_cost_usd", -1)), 4) != expected_gh_cost:
        raise PermissionError("authorization does not bind the current github_actions_max_cost_usd")
    expected_combined = round(max_cost_usd + expected_gh_cost, 2)
    if round(float(authorization.get("combined_max_cost_usd", -1)), 2) != expected_combined:
        raise PermissionError("authorization does not bind the current combined_max_cost_usd")
    if expected_combined > limits["combined_max_cost_usd"]:
        raise PermissionError("authorization combined cost exceeds the registered stage ceiling")
    if authorization.get("plan_sha256") != canonical_sha256(plan_payload(stage, authorization)):
        raise PermissionError("authorization plan digest is invalid")
    if not re.fullmatch(r"[0-9a-f]{64}", str(authorization.get("profile_sha256", ""))):
        raise PermissionError("training authorization must bind measured Genesis profile evidence")
    if not isinstance(authorization.get("profile_evidence_path"), str):
        raise PermissionError("training authorization must record the profile evidence path")
    measured_profile_tps = authorization.get("measured_profile_tokens_per_second")
    if (
        not isinstance(measured_profile_tps, (int, float))
        or not math.isfinite(measured_profile_tps)
        or measured_profile_tps <= 0
    ):
        raise PermissionError("training authorization must bind a positive measured profile throughput")
    expected_stopping = stopping_conditions(
        stage,
        config,
        timeout_seconds=timeout_seconds,
        github_actions_max_job_minutes=gh_minutes,
    )
    if authorization.get("stopping_conditions") != expected_stopping:
        raise PermissionError("training authorization stopping conditions differ from the exact configuration")
    if authorization.get("max_supervised_tokens") != config.get("max_supervised_tokens"):
        raise PermissionError("authorization token ceiling differs from the training configuration")
    data_budget = authorization.get("data_budget")
    throughput_plan = authorization.get("throughput_plan")
    if not isinstance(data_budget, dict) or not isinstance(throughput_plan, dict):
        raise PermissionError("training authorization must bind an exact packed-data and throughput budget")
    if (
        data_budget.get("max_supervised_tokens") != config.get("max_supervised_tokens")
        or data_budget.get("max_steps") != config.get("max_steps")
        or data_budget.get("max_epochs") != config.get("max_epochs")
        or throughput_plan.get("profile_sha256") != authorization.get("profile_sha256")
        or throughput_plan.get("measured_profile_tokens_per_second") != measured_profile_tps
        or throughput_plan.get("projected_wall_seconds", math.inf) > throughput_plan.get("hard_wall_seconds", 0)
        or throughput_plan.get("configured_max_seconds") != config.get("max_seconds")
        or throughput_plan.get("modeled_cost_at_projected_wall_usd", math.inf) > config.get("max_cost_usd", 0)
    ):
        raise PermissionError("training authorization's measured-throughput budget does not fit its config")

    if stage == "A":
        from rina.architecture.config import FoundationConfig

        expected_model = FoundationConfig.from_yaml(ROOT / "configs/models/genesis-27m.yaml")
        if FoundationConfig(**config["model"]).architecture_dict() != expected_model.architecture_dict():
            raise PermissionError("Stage A training configuration differs from the registered Genesis architecture")
        if (
            config.get("max_supervised_tokens", 0) > 100_000_000
            or config.get("max_epochs", 0) > 4
            or config.get("max_seconds", 0) > limits["timeout"]
        ):
            raise PermissionError("Stage A exceeds the proposed token/pass ceiling")
        if (
            data_budget.get("stream_kind") != "document_next_token"
            or data_budget.get("target_mask") != "Foundation target_mask"
        ):
            raise PermissionError("Stage A data budget does not describe the registered document objective")
        if authorization.get("configs", {}).get(config.get("name")) != actual_config_sha:
            raise PermissionError("Stage A authorization does not map the exact config name to its digest")
    else:
        expected_snapshot = authorization.get("binding", {}).get("snapshot_id")
        if (
            config.get("snapshot_id") != expected_snapshot
            or config.get("max_supervised_tokens", 0) > (10_000_000 if stage == "B-dialogue" else 2_000_000)
            or config.get("max_epochs", 0) > 4
            or config.get("max_seconds", 0) > limits["timeout"]
        ):
            raise PermissionError("conversation stage differs from its snapshot or token/pass ceiling")
        if config.get("max_cost_usd") != authorization.get("max_cost_usd"):
            raise PermissionError("conversation config and authorization cost caps differ")
        expected_mask = "assistant_only" if stage == "C-instruction" else "all_dialogue_text"
        if (
            data_budget.get("stream_kind") != "conversation_next_token"
            or data_budget.get("target_mask") != expected_mask
        ):
            raise PermissionError("conversation data budget does not match its registered loss mask")
        if authorization.get("binding", {}).get("parent_checkpoint_sha256") != authorization.get(
            "parent_checkpoint_sha256"
        ):
            raise PermissionError("conversation stage parent digest is not bound twice")


def _runtime_check() -> None:
    import os

    import torch

    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_properties(0).name:
        raise RuntimeError("training requires an A100-80GB; refusing any substitution")
    if torch.cuda.get_device_properties(0).total_memory < 75 * 1024**3:
        raise RuntimeError("training requires an 80 GB A100")
    if not os.environ.get("MODAL_REGION", "").lower().startswith("us"):
        raise RuntimeError("training must execute in a United States region")


def verify_profile_document(profile: dict, expected_model) -> None:
    """Require the owner-authorized, exact-shape A100 profile before any stage can train."""
    approval = profile.get("authorization", {})
    hardware = profile.get("hardware", {})
    stability = profile.get("stability", {})
    throughput = profile.get("throughput", {})
    if (
        profile.get("schema") != "rina-genesis27m-profile-v1"
        or profile.get("action") != genesis27m_plan.ACTION
        or profile.get("profile_only") is not True
        or profile.get("training_corpus_tokens") != 0
        or profile.get("checkpoint_written") is not False
        or profile.get("weights_discarded_on_exit") is not True
    ):
        raise PermissionError("profile evidence is not the registered corpus-free Genesis profile")
    if (
        approval.get("approver") != OWNER
        or not approval.get("signed_on")
        or approval.get("plan_sha256") != genesis27m_plan.plan_digest()
    ):
        raise PermissionError("profile evidence has no valid owner authorization record")
    if "A100" not in str(hardware.get("gpu_name", "")) or hardware.get("gpu_memory_bytes", 0) < 75 * 1024**3:
        raise PermissionError("profile evidence does not match the registered A100-80GB hardware")
    if profile.get("model_config") != expected_model.to_dict():
        raise PermissionError("measured profile architecture differs from the training architecture")
    if profile.get("parameters", {}).get("matches") is not True:
        raise PermissionError("measured profile parameter count did not match exact accounting")
    if not all(
        stability.get(key) is True
        for key in ("initial_outputs_finite", "final_outputs_finite", "all_gradient_norms_finite")
    ):
        raise PermissionError("measured profile did not pass finite initialization and gradient checks")
    measured = throughput.get("measured_supervised_tokens_per_second")
    if not isinstance(measured, (int, float)) or not math.isfinite(measured) or measured <= 0:
        raise PermissionError("profile evidence has no positive finite measured throughput")


def _run_stage(
    stage: str, authorization_json: str, config_json: str, tokenizer_name: str, parent_path: str = ""
) -> str:

    authorization = json.loads(authorization_json)
    config = json.loads(config_json)
    verify_training_approval(stage, authorization, config)
    if stage == "A":
        from rina.architecture.config import FoundationConfig

        model_cfg = FoundationConfig(**config["model"])
    else:
        from rina.architecture.config import FoundationConfig

        model_cfg = FoundationConfig.from_yaml(ROOT / "configs/models/genesis-27m.yaml")
    profile_path = Path("/vol/genesis27m/profiles") / genesis27m_plan.TAG / "profile.json"
    if sha256(profile_path) != authorization["profile_sha256"]:
        raise PermissionError("measured profile file differs from the signed training-plan digest")
    profile_doc = json.loads(profile_path.read_text(encoding="utf-8"))
    verify_profile_document(profile_doc, model_cfg)
    if (
        authorization.get("measured_profile_tokens_per_second")
        != profile_doc["throughput"]["measured_supervised_tokens_per_second"]
    ):
        raise PermissionError("measured profile throughput differs from the signed training plan")
    _runtime_check()
    tag = authorization["tag"]
    if not re.fullmatch(
        r"[0-9a-f]{64}", str(authorization.get("snapshot", authorization.get("binding", {}).get("snapshot_id", "")))
    ):
        raise ValueError("authorization snapshot id must be a frozen 64-character digest")
    snapshot_id = authorization.get("snapshot", authorization.get("binding", {}).get("snapshot_id"))
    snapshot = Path("/vol/snapshots") / snapshot_id
    tokenizer_dir = Path("/vol/tokenizers") / tokenizer_name
    snapshot_manifest_sha256 = sha256(snapshot / "manifest.json")
    tokenizer_manifest_sha256 = sha256(tokenizer_dir / "manifest.json")
    from scripts.genesis27m_training_authorization import compute_data_budget, compute_throughput_plan

    actual_budget = compute_data_budget(
        stage=stage,
        config=config,
        snapshot_path=snapshot,
        tokenizer_dir=tokenizer_dir,
    )
    if actual_budget != authorization.get("data_budget"):
        raise PermissionError("packed train/validation target counts differ from the signed authorization")
    actual_throughput_plan = compute_throughput_plan(
        stage=stage,
        config=config,
        budget=actual_budget,
        profile=profile_doc,
        profile_sha256=authorization["profile_sha256"],
    )
    if actual_throughput_plan != authorization.get("throughput_plan"):
        raise PermissionError("measured profile projection differs from the signed authorization")

    if stage == "A":
        if snapshot_manifest_sha256 != authorization.get(
            "snapshot_manifest_sha256"
        ) or tokenizer_manifest_sha256 != authorization.get("tokenizer_manifest_sha256"):
            raise PermissionError("Stage A snapshot or tokenizer manifest differs from its signed digest")
        from rina.training.fi import run

        continuation_fn = None
        if authorization.get("parent_checkpoint_path") is not None:
            if not parent_path or parent_path != authorization.get("parent_checkpoint_path"):
                raise PermissionError("Stage A continuation parent_path differs from signed authorization")
            output_root = Path("/vol/genesis27m").resolve()
            parent = (output_root / parent_path).resolve()
            if output_root not in parent.parents or not parent.is_file():
                raise ValueError("Stage A continuation parent checkpoint must exist inside nz-genesis27m")
            if sha256(parent) != authorization.get("parent_checkpoint_sha256"):
                raise PermissionError("Stage A continuation parent checkpoint digest mismatch")

            def continuation_fn(model, cfg):
                import torch

                from rina.training.rs01 import make_optimizer

                ckpt = torch.load(parent, map_location="cpu", weights_only=False)
                state = ckpt.get("training", ckpt)
                model.load_state_dict(state.get("model", ckpt.get("model")))
                opt = make_optimizer(model, cfg)
                if "optimizer" in state:
                    opt.load_state_dict(state["optimizer"])
                parent_meta = {
                    "checkpoint": parent_path,
                    "checkpoint_sha256": authorization["parent_checkpoint_sha256"],
                    "historical_supervised_exposures": int(ckpt.get("supervised", 0)),
                    "validation_ce": None,
                }
                return opt, parent_meta

        output = Path("/vol/genesis27m") / tag / "A"
        result = run(
            config,
            snapshot,
            tokenizer_dir,
            output,
            authorization=authorization,
            continuation=continuation_fn,
            persist=output_volume.commit,
            action=STAGE_LIMITS[stage]["action"],
        )
    else:
        from rina.architecture.config import FoundationConfig
        from rina.architecture.foundation import Foundation
        from rina.data.learning.tokenizer import Tokenizer
        from rina.training.communication import run_communication_stage

        binding = authorization["binding"]
        if (
            snapshot_manifest_sha256 != binding.get("snapshot_manifest_sha256")
            or tokenizer_manifest_sha256 != binding.get("tokenizer_manifest_sha256")
            or tokenizer_dir.joinpath("tokenizer.model").is_file() is False
        ):
            raise PermissionError("conversation snapshot or tokenizer differs from its signed digest")
        output_root = Path("/vol/genesis27m").resolve()
        parent_relative = Path(parent_path)
        if parent_relative.is_absolute() or ".." in parent_relative.parts:
            raise ValueError("parent checkpoint path must be relative to the private Genesis volume")
        parent = (output_root / parent_relative).resolve()
        if output_root not in parent.parents or not parent.is_file():
            raise ValueError("parent checkpoint must be an existing file inside the private Genesis volume")
        if authorization.get("parent_checkpoint_path") != parent_relative.as_posix():
            raise PermissionError("parent checkpoint path differs from its signed binding")
        if stage == "B-dialogue":
            parent_manifest = json.loads((parent.parent / "manifest.json").read_text(encoding="utf-8"))
            if parent_manifest.get("action") != STAGE_LIMITS["A"]["action"]:
                raise PermissionError("Stage B parent must be a Stage A Genesis checkpoint")
        else:
            parent_manifest_path = parent.with_name(f"{parent.name}.manifest.json")
            parent_manifest = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
            if parent_manifest.get("stage") != "B-dialogue":
                raise PermissionError("Stage C parent must be a Stage B dialogue checkpoint")
        tokenizer = Tokenizer(tokenizer_dir, snapshot_id)
        model = Foundation(model_cfg).to("cuda")
        output = output_root / tag / ("B" if stage == "B-dialogue" else "C")
        result = run_communication_stage(
            model,
            tokenizer,
            snapshot,
            config,
            output,
            authorization,
            binding,
            stage=stage,
            parent_checkpoint=parent,
            persist=output_volume.commit,
        )
    output_volume.commit()
    return json.dumps({"stage": stage, "tag": tag, "output": str(output), "summary": result}, allow_nan=False)


def _decorate(timeout: int, startup_timeout: int):
    return app.function(
        image=image,
        gpu=GPU_ID_A100_80GB,
        region=REGION,
        cpu=(2.0, 2.0),
        memory=(16384, 16384),
        timeout=timeout,
        startup_timeout=startup_timeout,
        scaledown_window=2,
        retries=0,
        max_containers=1,
        volumes={"/vol/snapshots": snapshots, "/vol/tokenizers": tokenizers, "/vol/genesis27m": output_volume},
        block_network=True,
    )


@_decorate(STAGE_LIMITS["A"]["timeout"], STAGE_LIMITS["A"]["startup_timeout"])
def train_stage_a(authorization_json: str, config_json: str, tokenizer_name: str, parent_path: str = "") -> str:
    return _run_stage("A", authorization_json, config_json, tokenizer_name, parent_path)


@_decorate(STAGE_LIMITS["B-dialogue"]["timeout"], STAGE_LIMITS["B-dialogue"]["startup_timeout"])
def train_stage_b(authorization_json: str, config_json: str, tokenizer_name: str, parent_path: str) -> str:
    return _run_stage("B-dialogue", authorization_json, config_json, tokenizer_name, parent_path)


@_decorate(STAGE_LIMITS["C-instruction"]["timeout"], STAGE_LIMITS["C-instruction"]["startup_timeout"])
def train_stage_c(authorization_json: str, config_json: str, tokenizer_name: str, parent_path: str) -> str:
    return _run_stage("C-instruction", authorization_json, config_json, tokenizer_name, parent_path)


@app.local_entrypoint()
def main(stage: str, authorization: str, config: str, tokenizer_name: str, parent_path: str = "") -> None:
    auth = json.loads(Path(authorization).read_text(encoding="utf-8"))
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    verify_training_approval(stage, auth, cfg)
    auth_json = json.dumps(auth, sort_keys=True)
    cfg_json = json.dumps(cfg, sort_keys=True)
    if stage == "A":
        if bool(parent_path) != bool(auth.get("parent_checkpoint_path")):
            raise ValueError("Stage A parent_path must match authorization parent_checkpoint_path")
        result = train_stage_a.remote(auth_json, cfg_json, tokenizer_name, parent_path)
    elif stage == "B-dialogue":
        if not parent_path:
            raise ValueError("Stage B requires a signed parent checkpoint")
        result = train_stage_b.remote(auth_json, cfg_json, tokenizer_name, parent_path)
    elif stage == "C-instruction":
        if not parent_path:
            raise ValueError("Stage C requires a signed parent checkpoint")
        result = train_stage_c.remote(auth_json, cfg_json, tokenizer_name, parent_path)
    else:
        raise ValueError("stage must be A, B-dialogue, or C-instruction")
    print(result)
