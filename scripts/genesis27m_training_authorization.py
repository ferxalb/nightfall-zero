"""Create an unsigned, source/data-bound Genesis Stage A/B/C authorization draft.

This tool only reads local, already-frozen artifacts and writes an unsigned
metadata plan. It never launches Modal or changes a corpus/checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from infra.modal.genesis27m_train import (
    GITHUB_ACTIONS_LINUX_USD_PER_MINUTE,
    GITHUB_ACTIONS_MAX_JOB_MINUTES,
    OWNER,
    STAGE_LIMITS,
    canonical_sha256,
    config_sha256,
    execution_digests,
    execution_environment,
    plan_payload,
    stopping_conditions,
    verify_profile_document,
    worst_case_modal_cost_usd,
)

PROFILE_SAFETY_FRACTION = 0.80


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def document_packed_target_counts(documents, tokenizer, *, seq_len: int, seed: int, epoch: int) -> list[int]:
    """Mirror document packing with lengths only; return exact targets in each emitted row."""
    ordered = sorted(
        documents,
        key=lambda row: hashlib.sha256(f"{seed}:{epoch}:{row['document_id']}".encode()).digest(),
    )
    row_length = row_targets = 0
    counts: list[int] = []

    def flush() -> None:
        nonlocal row_length, row_targets
        if row_length:
            counts.append(row_targets)
        row_length = row_targets = 0

    for document in ordered:
        token_count = len(tokenizer.encode(document["text"]))
        position = 0
        while position < token_count:
            remaining = seq_len - row_length
            if row_length == seq_len or (remaining == 1 and token_count - position > 1):
                flush()
            take = min(seq_len - row_length, token_count - position)
            row_length += take
            row_targets += max(0, take - 1)
            position += take
            if position < token_count:
                position -= 1
                flush()
    flush()
    return counts


def compute_data_budget(*, stage: str, config: dict, snapshot_path: Path, tokenizer_dir: Path) -> dict:
    """Simulate the registered packing and hard limits without constructing a model."""
    from rina.data.learning.fast import CachedTokenizer
    from rina.data.learning.tokenizer import Tokenizer

    snapshot_path, tokenizer_dir = Path(snapshot_path), Path(tokenizer_dir)
    tokenizer = CachedTokenizer(Tokenizer(tokenizer_dir, snapshot_path.name))
    seq_len = int(config["seq_len"])
    batch_size = int(config["batch_size"])
    max_steps = int(config["max_steps"])
    max_epochs = int(config["max_epochs"])
    max_targets = int(config["max_supervised_tokens"])
    assistant_only = stage == "C-instruction"

    if stage == "A":
        from rina.data.learning.fast import verified_rows

        train_rows = verified_rows(snapshot_path, "train")
        validation_rows = verified_rows(snapshot_path, "validation")
        if not train_rows or not validation_rows:
            raise ValueError("Stage A budget requires nonempty verified train and validation splits")

        def epoch_rows(epoch: int):
            return document_packed_target_counts(
                train_rows,
                tokenizer,
                seq_len=seq_len,
                seed=int(config["data_seed"]),
                epoch=epoch,
            )

        stream_kind = "document_next_token"
        target_mask = "Foundation target_mask"
        example_count = len(train_rows)
        validation_count = len(validation_rows)
    else:
        from rina.data.learning.conversations import load_snapshot_conversations, pack_conversations
        from rina.training.communication import packed_target_count

        train_examples = load_snapshot_conversations(snapshot_path, "train")
        validation_examples = load_snapshot_conversations(snapshot_path, "validation")
        if not train_examples or not validation_examples:
            raise ValueError("communication budget requires verified train and validation conversations")

        def epoch_rows(epoch: int):
            rows = pack_conversations(
                train_examples,
                tokenizer,
                seq_len=seq_len,
                seed=int(config["seed"]) + epoch,
            )
            return [packed_target_count([row], assistant_only=assistant_only) for row in rows]

        validation_rows = pack_conversations(validation_examples, tokenizer, seq_len=seq_len, seed=0)
        validation_targets = packed_target_count(validation_rows, assistant_only=assistant_only)
        if validation_targets <= 0:
            raise ValueError("communication validation split has no targets for its registered loss mask")
        stream_kind = "conversation_next_token"
        target_mask = "assistant_only" if assistant_only else "all_dialogue_text"
        example_count = len(train_examples)
        validation_count = len(validation_examples)

    planned_targets = steps = input_positions = 0
    first_epoch_targets = None
    epochs_entered = 0
    stop_reason = "epoch_limit"
    for epoch in range(max_epochs):
        row_target_counts = epoch_rows(epoch)
        epoch_targets = sum(row_target_counts)
        if first_epoch_targets is None:
            first_epoch_targets = epoch_targets
        epochs_entered += 1
        for start in range(0, len(row_target_counts), batch_size):
            if steps >= max_steps:
                stop_reason = "step_limit"
                break
            batch_target_counts = row_target_counts[start : start + batch_size]
            batch_targets = sum(batch_target_counts)
            if batch_targets <= 0:
                continue
            if planned_targets + batch_targets > max_targets:
                stop_reason = "supervised_token_limit"
                break
            planned_targets += batch_targets
            input_positions += len(batch_target_counts) * seq_len
            steps += 1
        if stop_reason != "epoch_limit" or steps >= max_steps or planned_targets >= max_targets:
            break

    if planned_targets <= 0 or input_positions <= 0:
        raise ValueError("registered hard limits produce no supervised optimizer updates")
    return {
        "stream_kind": stream_kind,
        "target_mask": target_mask,
        "snapshot_id": snapshot_path.name,
        "snapshot_manifest_sha256": digest(snapshot_path / "manifest.json"),
        "conversation_manifest_sha256": digest(snapshot_path / "conversation-manifest.json") if stage != "A" else None,
        "tokenizer_model_sha256": digest(tokenizer_dir / "tokenizer.model"),
        "train_examples": example_count,
        "validation_examples": validation_count,
        "unique_objective_targets_per_epoch": first_epoch_targets,
        "hard_ceiling_target_exposures": max_targets,
        "planned_target_exposures_before_validation_early_stop": planned_targets,
        "planned_optimizer_steps_before_validation_early_stop": steps,
        "planned_model_input_token_positions": input_positions,
        "planned_epoch_count": epochs_entered,
        "max_epochs": max_epochs,
        "max_steps": max_steps,
        "max_supervised_tokens": max_targets,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "objective_target_density": planned_targets / input_positions,
        "schedule_stop_reason": stop_reason,
        "early_stopping_can_reduce_exposure": True,
        "test_split_read": False,
    }


def compute_throughput_plan(*, stage: str, config: dict, budget: dict, profile: dict, profile_sha256: str) -> dict:
    measured_tps = float(profile["throughput"]["measured_supervised_tokens_per_second"])
    density = float(budget["objective_target_density"])
    conservative_target_tps = measured_tps * density * PROFILE_SAFETY_FRACTION
    projected_wall_seconds = budget["planned_target_exposures_before_validation_early_stop"] / max(
        conservative_target_tps, 1e-12
    )
    cost_wall_seconds = float(config["max_cost_usd"]) * 3600 / float(config["hourly_rate_usd"])
    hard_wall_seconds = min(float(config["max_seconds"]), cost_wall_seconds)
    modeled_cost = projected_wall_seconds * float(config["hourly_rate_usd"]) / 3600
    if projected_wall_seconds > hard_wall_seconds or modeled_cost > float(config["max_cost_usd"]):
        raise ValueError(
            f"{stage} planned exposure needs {projected_wall_seconds:.1f}s at measured profile throughput, "
            f"above its {hard_wall_seconds:.1f}s effective time/cost limit"
        )
    implied_min_profile_tps = budget["planned_target_exposures_before_validation_early_stop"] / max(
        density * PROFILE_SAFETY_FRACTION * hard_wall_seconds, 1e-12
    )
    return {
        "profile_sha256": profile_sha256,
        "measured_profile_tokens_per_second": measured_tps,
        "profile_tokens_per_update": profile["supervised_tokens_per_update"],
        "objective_target_density": density,
        "safety_fraction": PROFILE_SAFETY_FRACTION,
        "conservative_supervised_targets_per_second": conservative_target_tps,
        "projected_wall_seconds": projected_wall_seconds,
        "configured_max_seconds": int(config["max_seconds"]),
        "cost_limited_seconds": cost_wall_seconds,
        "hard_wall_seconds": hard_wall_seconds,
        "implied_minimum_profile_tokens_per_second": implied_min_profile_tps,
        "stage_cost_cap_usd": float(config["max_cost_usd"]),
        "modeled_cost_at_projected_wall_usd": modeled_cost,
        "fits_hard_wall_limit": True,
        "early_stopping_or_validation_overhead_can_reduce_training_exposure": True,
    }


def draft(
    *,
    stage: str,
    config_path: Path,
    snapshot_path: Path,
    tokenizer_dir: Path,
    profile_evidence: Path,
    tag: str,
    parent_checkpoint: Path | None = None,
    parent_volume_path: str | None = None,
) -> dict:
    if stage not in STAGE_LIMITS:
        raise ValueError("stage must be A, B-dialogue, or C-instruction")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,63}", tag):
        raise ValueError("tag must use lowercase letters, digits, and hyphens")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    from rina.architecture.config import FoundationConfig

    model_cfg = (
        FoundationConfig(**config["model"])
        if stage == "A"
        else FoundationConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs/models/genesis-27m.yaml")
    )
    profile_evidence = profile_evidence.resolve()
    repo_root = Path(__file__).resolve().parents[1]
    try:
        profile_evidence_path = profile_evidence.relative_to(repo_root).as_posix()
    except ValueError as exc:
        raise ValueError("profile evidence must be a metadata file inside the repository") from exc
    profile = json.loads(profile_evidence.read_text(encoding="utf-8"))
    verify_profile_document(profile, model_cfg)
    profile_sha256 = digest(profile_evidence)
    snapshot_path = snapshot_path.resolve()
    tokenizer_dir = tokenizer_dir.resolve()
    snapshot_id = snapshot_path.name
    if not re.fullmatch(r"[0-9a-f]{64}", snapshot_id):
        raise ValueError("snapshot directory must be named by its 64-character frozen digest")
    snapshot_manifest_path = snapshot_path / "manifest.json"
    tokenizer_manifest_path = tokenizer_dir / "manifest.json"
    tokenizer_model_path = tokenizer_dir / "tokenizer.model"
    snapshot_manifest_sha256 = digest(snapshot_manifest_path)
    tokenizer_manifest = json.loads(tokenizer_manifest_path.read_text(encoding="utf-8"))
    tokenizer_manifest_sha256 = digest(tokenizer_manifest_path)
    tokenizer_sha256 = digest(tokenizer_model_path)
    if tokenizer_manifest.get("model_sha256") != tokenizer_sha256 or tokenizer_manifest.get("snapshot") != snapshot_id:
        raise ValueError("tokenizer manifest is not bound to the frozen snapshot and model bytes")
    if stage == "A":
        if "parent_checkpoint" in config:
            raise ValueError("Stage A config must not embed parent_checkpoint")
        from rina.data.learning.fast import verified_rows

        train_rows = verified_rows(snapshot_path, "train")
        validation_rows = verified_rows(snapshot_path, "validation")
        if not train_rows or not validation_rows:
            raise ValueError("Stage A requires nonempty verified train and validation splits")
        if config.get("model") is None or config.get("model", {}).get("vocab") != 8192:
            raise ValueError("Stage A must bind the preserved 8,192-piece tokenizer shape")
        if (parent_checkpoint is None) != (parent_volume_path is None):
            raise ValueError("Stage A continuation requires both --parent-checkpoint and --parent-volume-path")
        if parent_checkpoint is not None:
            parent_checkpoint = parent_checkpoint.resolve()
            if not parent_checkpoint.is_file():
                raise FileNotFoundError(parent_checkpoint)
            parent_volume = Path(parent_volume_path)
            if (
                parent_volume.is_absolute()
                or ".." in parent_volume.parts
                or len(parent_volume.parts) != 3
                or parent_volume.parts[1] != "A"
                or parent_volume.name != parent_checkpoint.name
            ):
                raise ValueError("Stage A continuation parent_volume_path must be <prior_tag>/A/<file>")
            parent_sha256 = digest(parent_checkpoint)
            binding = {
                "snapshot_id": snapshot_id,
                "snapshot_manifest_sha256": snapshot_manifest_sha256,
                "tokenizer_manifest_sha256": tokenizer_manifest_sha256,
                "tokenizer_sha256": tokenizer_sha256,
                "parent_checkpoint_sha256": parent_sha256,
            }
        else:
            binding = None
    else:
        from rina.data.learning.conversations import load_snapshot_conversations

        if config.get("snapshot_id") != snapshot_id or config.get("tokenizer_sha256") != tokenizer_sha256:
            raise ValueError("conversation config snapshot/tokenizer differs from the frozen artifacts")
        train_examples = load_snapshot_conversations(snapshot_path, "train")
        validation_examples = load_snapshot_conversations(snapshot_path, "validation")
        if not train_examples or not validation_examples:
            raise ValueError("communication stages require train and validation conversations")
        if parent_checkpoint is None or parent_volume_path is None:
            raise ValueError("Stage B/C need both a local parent checkpoint and its private-volume path")
        parent_checkpoint = parent_checkpoint.resolve()
        if not parent_checkpoint.is_file():
            raise FileNotFoundError(parent_checkpoint)
        parent_volume = Path(parent_volume_path)
        if (
            parent_volume.is_absolute()
            or ".." in parent_volume.parts
            or parent_volume.name != parent_checkpoint.name
            or any(not re.fullmatch(r"[A-Za-z0-9._-]+", part) for part in parent_volume.parts)
        ):
            raise ValueError("parent volume path must be relative and cannot escape the Genesis volume")
        expected_parent_stage = "A" if stage == "B-dialogue" else "B"
        if len(parent_volume.parts) != 3 or parent_volume.parts[:2] != (tag, expected_parent_stage):
            raise ValueError(f"{stage} parent path must be under this campaign's {expected_parent_stage} directory")
        if stage == "B-dialogue":
            parent_manifest = json.loads((parent_checkpoint.parent / "manifest.json").read_text(encoding="utf-8"))
            parent_integrity = json.loads((parent_checkpoint.parent / "integrity.json").read_text(encoding="utf-8"))
            if parent_manifest.get("action") != STAGE_LIMITS["A"]["action"] or parent_integrity.get("files", {}).get(
                parent_checkpoint.name, {}
            ).get("sha256") != digest(parent_checkpoint):
                raise PermissionError("Stage B parent is not an integrity-verified Stage A checkpoint")
        else:
            parent_manifest = json.loads(
                parent_checkpoint.with_name(f"{parent_checkpoint.name}.manifest.json").read_text(encoding="utf-8")
            )
            if parent_manifest.get("stage") != "B-dialogue":
                raise PermissionError("Stage C parent is not a Stage B dialogue checkpoint")
        parent_sha256 = digest(parent_checkpoint)
        binding = {
            "snapshot_id": snapshot_id,
            "snapshot_manifest_sha256": snapshot_manifest_sha256,
            "conversation_manifest_sha256": digest(snapshot_path / "conversation-manifest.json"),
            "tokenizer_manifest_sha256": tokenizer_manifest_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "source_manifest_sha256": json.loads(snapshot_manifest_path.read_text(encoding="utf-8"))[
                "source_manifest_sha256"
            ],
            "parent_checkpoint_sha256": parent_sha256,
        }

    data_budget = compute_data_budget(
        stage=stage,
        config=config,
        snapshot_path=snapshot_path,
        tokenizer_dir=tokenizer_dir,
    )
    throughput_plan = compute_throughput_plan(
        stage=stage,
        config=config,
        budget=data_budget,
        profile=profile,
        profile_sha256=profile_sha256,
    )

    limits = STAGE_LIMITS[stage]
    action = limits["action"]
    eff_max_cost_usd = float(config.get("max_cost_usd", limits["max_cost_usd"]))
    if not 0 < eff_max_cost_usd <= limits["max_cost_usd"]:
        raise ValueError("config max_cost_usd exceeds the registered per-stage signed cap")
    eff_timeout = int(config.get("max_seconds", limits["timeout"]))
    if not 0 < eff_timeout <= limits["timeout"]:
        raise ValueError("config max_seconds exceeds the registered per-stage timeout ceiling")
    min_cost = worst_case_modal_cost_usd(eff_timeout, limits["startup_timeout"])
    if eff_max_cost_usd < min_cost:
        raise ValueError(f"config max_cost_usd ({eff_max_cost_usd}) is below worst-case Modal cost ({min_cost})")
    eff_gh_minutes = min(GITHUB_ACTIONS_MAX_JOB_MINUTES, max(30, (eff_timeout + limits["startup_timeout"]) // 60 + 20))
    eff_gh_cost = round(eff_gh_minutes * GITHUB_ACTIONS_LINUX_USD_PER_MINUTE, 4)
    eff_combined_cost = round(eff_max_cost_usd + eff_gh_cost, 2)
    if config.get("max_supervised_tokens", 0) > (
        100_000_000 if stage == "A" else 10_000_000 if stage == "B-dialogue" else 2_000_000
    ):
        raise ValueError("config exceeds the registered supervised-token ceiling")

    authorization = {
        "action": action,
        "owner": OWNER,
        "approver": "",
        "signed_on": "",
        "tag": tag,
        "stage": stage,
        "config_sha256": config_sha256(stage, config),
        "snapshot": snapshot_id,
        "snapshot_manifest_sha256": snapshot_manifest_sha256,
        "tokenizer_manifest_sha256": tokenizer_manifest_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "binding": binding,
        "parent_checkpoint_path": parent_volume_path,
        "parent_checkpoint_sha256": binding.get("parent_checkpoint_sha256") if binding else None,
        "profile_evidence_path": profile_evidence_path,
        "profile_sha256": profile_sha256,
        "measured_profile_tokens_per_second": profile["throughput"]["measured_supervised_tokens_per_second"],
        "data_budget": data_budget,
        "throughput_plan": throughput_plan,
        "stopping_conditions": stopping_conditions(
            stage,
            config,
            timeout_seconds=eff_timeout,
            github_actions_max_job_minutes=eff_gh_minutes,
        ),
        "execution_sources": execution_digests(stage),
        "execution_environment": execution_environment(
            stage,
            {
                "snapshot": snapshot_id,
                "snapshot_manifest_sha256": snapshot_manifest_sha256,
                "tokenizer_manifest_sha256": tokenizer_manifest_sha256,
                "tokenizer_sha256": tokenizer_sha256,
                "tag": tag,
                "parent_checkpoint_path": parent_volume_path,
                "parent_checkpoint_sha256": binding.get("parent_checkpoint_sha256") if binding else None,
            },
        ),
        "timeout_seconds": eff_timeout,
        "startup_timeout_seconds": limits["startup_timeout"],
        "max_cost_usd": eff_max_cost_usd,
        "github_actions_max_job_minutes": eff_gh_minutes,
        "github_actions_rate_usd_per_minute": GITHUB_ACTIONS_LINUX_USD_PER_MINUTE,
        "github_actions_max_cost_usd": eff_gh_cost,
        "combined_max_cost_usd": eff_combined_cost,
        "max_supervised_tokens": config["max_supervised_tokens"],
        "source_artifacts": {
            "config_file_sha256": digest(config_path),
            "snapshot_manifest_sha256": snapshot_manifest_sha256,
            "tokenizer_manifest_sha256": tokenizer_manifest_sha256,
            "tokenizer_model_sha256": tokenizer_sha256,
        },
    }
    if stage == "A":
        authorization["configs"] = {config["name"]: authorization["config_sha256"]}
    authorization["plan_sha256"] = canonical_sha256(plan_payload(stage, authorization))
    return authorization


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(STAGE_LIMITS), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--profile-evidence", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--parent-checkpoint", type=Path)
    parser.add_argument("--parent-volume-path")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"authorization drafts are append-only: {args.output}")
    result = draft(
        stage=args.stage,
        config_path=args.config,
        snapshot_path=args.snapshot,
        tokenizer_dir=args.tokenizer_dir,
        profile_evidence=args.profile_evidence,
        tag=args.tag,
        parent_checkpoint=args.parent_checkpoint,
        parent_volume_path=args.parent_volume_path,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"draft": str(args.output), "stage": args.stage, "signed": False, "plan_sha256": result["plan_sha256"]}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
