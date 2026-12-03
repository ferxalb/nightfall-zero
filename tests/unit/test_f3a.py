"""End-to-end CPU test of ``run_f3a_arm`` with a FAKE tokenizer and FAKE documents (test-only strings, never a corpus).

Exercises the production code path (authorization binding, protocol checks, per-domain evaluator, registered diagnostic
cadence, exposure accounting against the model-free simulation, checkpoint and integrity, strict JSON) so that the first
GPU use is not the first execution."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.torchgate import require_torch

torch = require_torch()
from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.data.learning import fast  # noqa: E402
from rina.data.learning.tokenizer import digest  # noqa: E402
from rina.training import f3a  # noqa: E402

ALPHABET = "abcdefghijklmnopqrstuvwxyz \n."
TO_ID = {c: i + 3 for i, c in enumerate(ALPHABET)}
FROM_ID = {i: c for c, i in TO_ID.items()}
MODEL = {
    "chunk_size": 8, "expert_backend": "loop", "grouped_layout": "v1", "grouped_select": "onehot",
    "temporal_backend": "chunk", "train_seq_len": 32, "vocab": 64, "width": 32, "heads": 4, "hidden": 16, "rank": 4,
}  # fmt: skip


class FakeTokenizer:
    pad_id = 0

    def __init__(self, directory, snapshot):
        self.manifest = json.loads((Path(directory) / "manifest.json").read_text())
        self.sp = SimpleNamespace(unk_id=lambda: 1)

    def encode(self, text):
        return [TO_ID[c] for c in text]

    def decode(self, ids):
        return "".join(FROM_ID[i] for i in ids)

    def token_bytes(self, text):
        return [1] * len(text)


def documents(split, n, source, domain, offset):
    out = []
    for i in range(n):
        text = "".join(ALPHABET[(i * 7 + j * 3 + offset) % len(ALPHABET)] for j in range(90 + 13 * i))
        out.append({
            "document_id": f"{split}-{source}-{i}", "source_id": source, "domain": domain, "canonical_url": f"u{i}",
            "curated_sha256": f"{i:064x}", "family_id": f"f-{source}", "split": split, "text": text,
        })  # fmt: skip
    return out


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    snapshot, tokenizer = tmp_path / "snap", tmp_path / "tok"
    snapshot.mkdir()
    tokenizer.mkdir()
    (snapshot / "manifest.json").write_text("{}")
    (tokenizer / "manifest.json").write_text(
        json.dumps({"snapshot_manifest_sha256": digest(snapshot / "manifest.json")})
    )
    data = {
        "train": documents("train", 5, "s1", "alpha", 0) + documents("train", 5, "s2", "beta", 5),
        "validation": documents("validation", 2, "s1", "alpha", 3) + documents("validation", 2, "s2", "beta", 9),
    }
    calls = []

    def loader(snap, split):
        calls.append(split)
        return data[split]

    monkeypatch.setattr(f3a.fast, "verified_rows", loader)
    monkeypatch.setattr(f3a, "Tokenizer", FakeTokenizer)
    f3a._CACHE.clear()
    yield SimpleNamespace(tmp=tmp_path, snapshot=snapshot, tokenizer=tokenizer, data=data, calls=calls)
    f3a._CACHE.clear()
    torch.use_deterministic_algorithms(False)


def make_config(world, name="f1-s11", seed=11, **override):
    from rina.architecture.foundation import Foundation

    cfg = {
        "name": name, "kind": "f1", "variant": "E", "foundation": "F1", "init_seed": seed, "data_seed": seed,
        "subset_seed": 20261202, "lr": 1e-3, "router_lr": 1e-3, "betas": [0.9, 0.95], "eps": 1e-8,
        "weight_decay": 0.1, "clip_norm": 1.0, "balance_coef": 0.01, "accumulation": 1, "batch_size": 4,
        "precision": "fp32", "tf32": False, "device": "cpu", "loss_impl": "ignore_index", "min_lr_ratio": 0.1,
        "warmup_steps": 5, "max_steps": 120, "eval_steps_original": [10, 20, 50, 100], "eval_steps_extended": [110, 120],
        "router_diag_until": 100, "router_diag_every": 10, "max_epochs": 1000, "max_supervised_tokens": 10**8,
        "max_seconds": 600, "max_cost_usd": 100.0, "hourly_rate_usd": 2.85, "model": MODEL,
        "target_parameters": sum(p.numel() for p in Foundation(FoundationConfig(**MODEL)).parameters()),
    }  # fmt: skip
    cfg.update(override)
    path = world.tmp / f"{name}.json"
    path.write_text(json.dumps(cfg))
    return path


def authorize(world, *paths, action=f3a.ACTION):
    auth = {
        "owner": "o", "signed_on": "2026-12-03", "action": action, "snapshot": world.snapshot.name,
        "snapshot_manifest_sha256": digest(world.snapshot / "manifest.json"),
        "tokenizer_manifest_sha256": digest(world.tokenizer / "manifest.json"),
        "configs": {json.loads(p.read_text())["name"]: digest(p) for p in paths},
    }  # fmt: skip
    target = world.tmp / "auth.json"
    target.write_text(json.dumps(auth))
    return target


def run(world, cfg_path, out="out", **kwargs):
    return f3a.run_f3a_arm(
        cfg_path, world.snapshot, world.tokenizer, world.tmp / out, authorize(world, cfg_path), **kwargs
    )


def test_arm_end_to_end_accounting_domains_cadence_and_integrity(world):
    cfg_path = make_config(world)
    domains = fast.domain_map([*world.data["train"], *world.data["validation"]])
    expected = fast.simulate_updates(
        world.data["train"],
        fast.CachedTokenizer(FakeTokenizer(world.tokenizer, world.snapshot)),
        32,
        11,
        4,
        120,
        domains,
    )
    summary = run(world, cfg_path, expected_accounting=expected)
    out = world.tmp / "out"
    assert summary["steps"] == 120 and summary["stop"] == "step_limit"
    assert world.calls and set(world.calls) <= {"train", "validation"}  # the test split is never requested
    exposure = summary["exposure"]
    assert exposure["matches_preflight_accounting"] is True
    assert exposure["supervised_target_exposures"] == expected["supervised_target_exposures"]
    assert (
        exposure["unique_supervised_exposures"] + exposure["repeated_supervised_exposures"]
        == expected["supervised_target_exposures"]
    )
    assert exposure["repeated_supervised_exposures"] > 0
    points = summary["evaluation_points"]
    assert sorted(map(int, points)) == [0, 10, 20, 50, 100, 110, 120]
    assert points["10"]["schedule"] == "original" and points["110"]["schedule"] == "extended"
    for record in points.values():
        for name in ("validation", "train_subset16"):
            block = record[name]
            assert set(block["by_domain"]) == {"alpha", "beta"}
            targets = sum(v["supervised_tokens"] for v in block["by_domain"].values())
            weighted = sum(v["ce"] * v["supervised_tokens"] for v in block["by_domain"].values()) / targets
            assert abs(weighted - block["ce"]) < 1e-9
            assert all(loop["normalized_entropy"] <= 1.0 + 1e-9 for loop in block["routing"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert (
        manifest["isolation"]["test_split_read"] is False
        and manifest["parameters"] == json.loads(cfg_path.read_text())["target_parameters"]
    )
    assert len(manifest["probe_documents"]) == 8 and manifest["evaluation_sets"]["validation"]["supervised_targets"] > 0
    steps = {}
    for line in (out / "metrics.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if "evaluation" not in rec:
            steps[rec["step"]] = rec
    assert len(steps) == 120
    assert steps[100]["router_by_loop"] is not None and steps[110]["router_by_loop"] is not None
    assert steps[101]["router_by_loop"] is None and steps[109]["router_by_loop"] is None
    assert all(r["router_load_train_by_loop"] and r["expert_grad_none"] is not None for r in steps.values())
    assert (
        "plastic_a" in steps[1]["plasticity"]
        and "plastic_b" in steps[1]["plasticity"]
        and "stable" in steps[1]["plasticity"]
    )
    assert set(summary["esa100_original_schedule"]) >= {"ESA100_PASS", "collapse_indicators"}
    integrity = json.loads((out / "integrity.json").read_text())
    assert integrity["all_loadable_finite"] and integrity["final_model_matches_live_state"]
    assert integrity["files"]["checkpoint.pt"]["step"] == 120
    json.dumps(summary, allow_nan=False)


def test_original_esa100_schedule_cannot_be_changed(world):
    for override in (
        {"eval_steps_original": [10, 20, 40, 100]},
        {"router_lr": 5e-4},
        {"precision": "bf16"},
        {"tf32": True},
    ):
        with pytest.raises(ValueError):
            run(world, make_config(world, **override), out="x")


def test_authorization_must_bind_action_config_and_snapshot(world):
    cfg_path = make_config(world)
    with pytest.raises(PermissionError):
        f3a.run_f3a_arm(
            cfg_path, world.snapshot, world.tokenizer, world.tmp / "a", authorize(world, cfg_path, action="f2-rs01")
        )
    other = make_config(world, name="other", seed=12)
    with pytest.raises(PermissionError):
        f3a.run_f3a_arm(other, world.snapshot, world.tokenizer, world.tmp / "b", authorize(world, cfg_path))
    assert not (world.tmp / "a").exists() and not (world.tmp / "b").exists()


def test_arm_directory_is_write_once(world):
    (world.tmp / "taken").mkdir()
    with pytest.raises(FileExistsError):
        run(world, make_config(world), out="taken")
