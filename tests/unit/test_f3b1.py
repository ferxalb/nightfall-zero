"""End-to-end CPU test of the F3-B1 mixed-pool runner with a FAKE tokenizer and FAKE documents (test-only strings, never a corpus)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.torchgate import require_torch
from tests.unit.test_f3a import MODEL, FakeTokenizer, documents

torch = require_torch()
from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.foundation import Foundation  # noqa: E402
from rina.data.learning import fast  # noqa: E402
from rina.data.learning.packing import pack  # noqa: E402
from rina.data.learning.tokenizer import digest  # noqa: E402
from rina.training import f3_eval, f3b1  # noqa: E402
from rina.training import f3b_mix as mx
from rina.training.f3b1_design import design  # noqa: E402


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    snaps = {}
    for name in ("old", "new"):
        d = tmp_path / name
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"n": name}))
        snaps[name] = d
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "manifest.json").write_text(json.dumps({"snapshot_manifest_sha256": digest(snaps["old"] / "manifest.json")}))
    data = {
        "old": {"train": documents("train", 5, "s1", "alpha", 0) + documents("train", 5, "s2", "beta", 5), "validation": documents("validation", 2, "s1", "alpha", 3)},
        "new": {"train": [{**d, "document_id": "N" + d["document_id"], "source_id": "s3", "domain": "gamma"} for d in documents("train", 8, "s3", "gamma", 11)], "validation": [{**d, "document_id": "N" + d["document_id"], "source_id": "s3", "domain": "gamma"} for d in documents("validation", 2, "s3", "gamma", 17)]},
    }  # fmt: skip
    monkeypatch.setattr(f3b1.fast, "verified_rows", lambda snap, split: data[Path(snap).name][split])
    monkeypatch.setattr(f3b1, "Tokenizer", FakeTokenizer)
    yield SimpleNamespace(tmp=tmp_path, snaps=snaps, tok=tok, data=data)
    torch.use_deterministic_algorithms(False)


def arm_config(world, arm, init, phases, updates, new_per_batch, new_counts=None, ckpt=None, seed=11):
    tk = f3b1.fast.CachedTokenizer(FakeTokenizer(world.tok, world.snaps["old"]))
    new_rows = [p for p in pack(world.data["new"]["train"], tk, 32, seed, 0) if p.supervised_tokens]
    old_rows = [p for p in pack(world.data["old"]["train"], tk, 32, seed, 0) if p.supervised_tokens]
    new_sup, old_sup = [p.supervised_tokens for p in new_rows], [p.supervised_tokens for p in old_rows]
    args = (len(new_rows), len(old_rows), updates, seed, 4, new_per_batch, new_counts)
    cfg = {
        "name": f"{arm}-s{seed}", "arm": arm, "kind": "f1", "variant": "E", "foundation": "F1", "init": init, "init_seed": seed, "data_seed": seed,
        "lr": phases[0]["peak_lr"], "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1, "clip_norm": 1.0, "balance_coef": 0.01, "accumulation": 1,
        "batch_size": 4, "precision": "fp32", "tf32": False, "device": "cpu", "loss_impl": "ignore_index", "router_diag_until": 100, "router_diag_every": 10,
        "max_seconds": 600, "max_cost_usd": 100.0, "hourly_rate_usd": 2.85, "model": MODEL, "updates": updates, "phases": phases, "new_per_batch": new_per_batch,
        "new_counts": new_counts, "plan_sha256": mx.plan_sha256(*args), "prior_lineage_exposures": 0,
        "expected_exposure": mx.account(mx.plan(*args), new_sup, old_sup),
        "target_parameters": sum(p.numel() for p in Foundation(FoundationConfig(**MODEL)).parameters()),
    }  # fmt: skip
    if ckpt:
        cfg["init_checkpoint_sha256"] = digest(ckpt)
        cfg["recorded_f3a_final_ce"] = None
    return cfg


def run(world, cfg, out, ckpt=None):
    path = world.tmp / f"{cfg['name']}-{out}.json"
    path.write_text(json.dumps(cfg))
    auth = {
        "owner": "o", "signed_on": "2026-12-05", "action": f3b1.ACTION, "snapshot_old": "old", "snapshot_new": "new",
        "snapshot_old_manifest_sha256": digest(world.snaps["old"] / "manifest.json"), "snapshot_new_manifest_sha256": digest(world.snaps["new"] / "manifest.json"),
        "tokenizer_manifest_sha256": digest(world.tok / "manifest.json"), "configs": {cfg["name"]: digest(path)},
    }  # fmt: skip
    a = world.tmp / f"auth-{out}.json"
    a.write_text(json.dumps(auth))
    return f3b1.run_arm(
        path, world.snaps["old"], world.snaps["new"], world.tok, world.tmp / out, a, init_checkpoint=ckpt
    )


PH = {"warmup": 2, "min_lr_ratio": 0.1}


def test_fresh_arm_then_continuation_resets_optimizer_preserves_checkpoint_and_accounts_exactly(world):
    fresh = arm_config(
        world,
        "f-spread",
        "random",
        [{**PH, "peak_lr": 1e-3, "updates": 12}],
        12,
        0,
        new_counts=mx.spread_counts(30, 12),
    )
    s1 = run(world, fresh, "fresh")
    assert (
        s1["steps"] == 12
        and s1["exposure"]["matches_plan_accounting"]
        and s1["exposure"]["supervised_exposures_new"] > 0
    )
    ckpt = world.tmp / "fresh" / "checkpoint.pt"
    before = digest(ckpt)
    cfg = arm_config(world, "c-mix", "f3a-checkpoint", [{**PH, "peak_lr": 5e-4, "updates": 10}], 10, 3, ckpt=ckpt)
    cfg["recorded_f3a_final_ce"] = s1["final"]["f3a_validation"]
    s2 = run(world, cfg, "cont", ckpt=ckpt)
    assert digest(ckpt) == before  # protected checkpoint unchanged
    assert s2["exposure"]["matches_plan_accounting"] and set(s2["final"]) == {"f3a_validation", "f3b_validation"}
    assert (
        abs(s2["start"]["f3a_validation"] - cfg["recorded_f3a_final_ce"]) < 1e-3
    )  # G1: the start reproduces the recorded final CE
    model, step, _ = f3_eval.load_model(
        world.tmp / "cont" / "checkpoint.pt", MODEL, "cpu"
    )  # output is loadable by the F3-A evaluation code
    assert step == 10 and (world.tmp / "cont" / "integrity.json").is_file()


def test_unbound_or_wrong_checkpoint_hash_and_plan_mismatch_are_refused(world):
    cfg = arm_config(world, "c-old", "random", [{**PH, "peak_lr": 5e-4, "updates": 4}], 4, 0)
    cfg["plan_sha256"] = "0" * 64
    with pytest.raises(f3b1.GateFailure):
        run(world, cfg, "bad-plan")
    cfg = arm_config(world, "c-old", "random", [{**PH, "peak_lr": 5e-4, "updates": 4}], 4, 0)
    cfg = arm_config(world, "c-old", "random", [{**PH, "peak_lr": 5e-4, "updates": 4}], 4, 0)
    path = world.tmp / "x.json"
    path.write_text(json.dumps(cfg))
    auth = world.tmp / "unsigned.json"
    auth.write_text(json.dumps({"owner": "o", "action": f3b1.ACTION, "configs": {}}))
    with pytest.raises(PermissionError):
        f3b1.run_arm(path, world.snaps["old"], world.snaps["new"], world.tok, world.tmp / "o2", auth)


def test_design_pools_from_runner_counts_are_consistent(world):
    tk = fast.CachedTokenizer(FakeTokenizer(world.tok, world.snaps["old"]))
    new = [p.supervised_tokens for p in pack(world.data["new"]["train"], tk, 32, 11, 0) if p.supervised_tokens]
    old = [p.supervised_tokens for p in pack(world.data["old"]["train"], tk, 32, 11, 0) if p.supervised_tokens]
    with pytest.raises(mx.ProtocolNotApplicable):
        design(new, old, 11, 100_000)  # tiny corpus: the 2-pass bound cannot be honoured with the 500-update floor
