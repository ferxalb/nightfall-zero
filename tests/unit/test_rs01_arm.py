"""End-to-end CPU test of ``run_arm`` with a FAKE tokenizer and FAKE documents (test-only strings, never a corpus).

Exercises the exact production code path (authorization binding, determinism, optimizer groups, paired seeds, init
report and gate, instrumented training, original vs diagnostic evaluation points, ESA-100, checkpoint and integrity,
strict JSON) so that the first GPU use is not the first execution."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.torchgate import require_torch

torch = require_torch()
from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.data.learning.tokenizer import digest  # noqa: E402
from rina.training import rs01  # noqa: E402
from rina.training.rs01_controls import FairControl  # noqa: E402

ALPHABET = "abcdefghijklmnopqrstuvwxyz \n."
TO_ID = {c: i + 3 for i, c in enumerate(ALPHABET)}
FROM_ID = {i: c for c, i in TO_ID.items()}
MODEL = {
    "chunk_size": 8, "expert_backend": "loop", "grouped_layout": "v1", "grouped_select": "onehot",
    "temporal_backend": "chunk", "train_seq_len": 32, "vocab": 64,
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


def documents(split, n, offset):
    out = []
    for i in range(n):
        text = "".join(ALPHABET[(i * 7 + j * 3 + offset) % len(ALPHABET)] for j in range(90 + 13 * i))
        out.append({
            "document_id": f"{split}-{i}", "source_id": "s", "canonical_url": f"u{i}", "curated_sha256": f"{i:064x}",
            "family_id": "f", "split": split, "text": text,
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
    data = {"train": documents("train", 9, 0), "validation": documents("validation", 3, 5)}
    monkeypatch.setattr(rs01, "rows", lambda snap, split: data[split])
    monkeypatch.setattr(rs01, "Tokenizer", FakeTokenizer)
    rs01._CACHE.clear()
    yield SimpleNamespace(tmp=tmp_path, snapshot=snapshot, tokenizer=tokenizer)
    rs01._CACHE.clear()
    torch.use_deterministic_algorithms(False)


def make(world, name, *, kind="f1", seed=11, router_lr=1e-3, control=None):
    torch.manual_seed(0)
    if kind == "f1":
        from rina.architecture.foundation import Foundation

        target = sum(
            p.numel() for p in Foundation(FoundationConfig(**MODEL, width=32, heads=4, hidden=16, rank=4)).parameters()
        )
    cfg = {
        "name": name, "kind": kind, "init_seed": seed, "data_seed": seed, "subset_seed": 20261202,
        "lr": 1e-3, "router_lr": router_lr, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1, "clip_norm": 1.0,
        "balance_coef": 0.01, "accumulation": 1, "batch_size": 4, "precision": "fp32", "tf32": False, "device": "cpu",
        "loss_impl": "ignore_index", "min_lr_ratio": 0.1, "warmup_steps": 2, "max_steps": 6, "eval_steps": [2, 4, 6],
        "diagnostic_eval_steps": [1, 3, 5], "decomposition_steps": [1, 3], "max_epochs": 1000,
        "max_supervised_tokens": 10**7, "max_seconds": 600, "max_cost_usd": 100.0, "hourly_rate_usd": 2.85,
        "model": MODEL, "parameter_tolerance": 0.01,
    }  # fmt: skip
    cfg["model"] = {**MODEL}
    if kind == "f1":
        # Foundation width/heads/hidden/rank come from FoundationConfig defaults unless given; keep the tiny model here
        cfg["model"].update(width=32, heads=4, hidden=16, rank=4)
        cfg["target_parameters"] = target
    else:
        cfg["control"] = control
        cfg["router_lr"] = None
        cfg["target_parameters"] = sum(
            p.numel() for p in FairControl(FoundationConfig(**MODEL), **control).parameters()
        )
    path = world.tmp / f"{name}.json"
    path.write_text(json.dumps(cfg))
    return path


def authorize(world, *paths):
    auth = {
        "owner": "o", "signed_on": "2026-12-03", "action": "f2-rs01",
        "snapshot": world.snapshot.name, "snapshot_manifest_sha256": digest(world.snapshot / "manifest.json"),
        "tokenizer_manifest_sha256": digest(world.tokenizer / "manifest.json"),
        "configs": {json.loads(p.read_text())["name"]: digest(p) for p in paths},
    }  # fmt: skip
    target = world.tmp / "auth.json"
    target.write_text(json.dumps(auth))
    return target


def read_metrics(out):
    return [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]


def test_paired_f1_arms_end_to_end(world):
    ref, half = make(world, "f1ref-s11"), make(world, "f1rs01-s11", router_lr=5e-4)
    auth = authorize(world, ref, half)
    a = rs01.run_arm(ref, world.snapshot, world.tokenizer, world.tmp / "out-ref", auth)
    b = rs01.run_arm(half, world.snapshot, world.tokenizer, world.tmp / "out-half", auth)
    # paired: identical initialization and data order; different router lr only
    assert a["init_state_sha256"] == b["init_state_sha256"] and a["data_order_sha256"] == b["data_order_sha256"]
    ra, rb = read_metrics(world.tmp / "out-ref"), read_metrics(world.tmp / "out-half")
    steps_a = [r for r in ra if "train_ce" in r]
    steps_b = [r for r in rb if "train_ce" in r]
    assert len(steps_a) == len(steps_b) == 6
    assert steps_a[0]["train_ce"] == steps_b[0]["train_ce"]  # same init + same first batch
    assert steps_b[0]["learning_rate_router"] == pytest.approx(steps_b[0]["learning_rate_global"] / 2)
    assert steps_a[0]["learning_rate_router"] == steps_a[0]["learning_rate_global"]
    assert steps_a[-1]["train_ce"] != steps_b[-1]["train_ce"]  # the lr change has an effect
    # original vs additional diagnostic evaluation points are recorded separately
    orig = [r["step"] for r in ra if r.get("schedule") == "original"]
    diag = [r["step"] for r in ra if r.get("schedule") == "diagnostic"]
    assert orig == [0, 2, 4, 6] and diag == [1, 3, 5]
    assert set(a["original_schedule"]) == {"0", "2", "4", "6"} and set(a["diagnostic_points"]) == {"1", "3", "5"}
    assert "router_gradient_decomposition" in steps_a[0] and "router_gradient_decomposition" not in steps_a[1]
    assert len(steps_a[2]["router_by_loop"]) == 2 and set(steps_a[2]["plasticity"]) >= {
        "plastic_a",
        "plastic_b",
        "router",
    }
    assert "esa100" in a and set(a["esa100"]) >= {"ESA100_PASS", "collapse_indicators"}
    assert a["integrity"]["all_loadable_finite"] and a["integrity"]["final_model_matches_live_state"]
    assert (world.tmp / "out-ref" / "checkpoint.pt").is_file() and not list((world.tmp / "out-ref").glob("model-step*"))
    with pytest.raises(FileExistsError):  # arm directories are write-once
        rs01.run_arm(ref, world.snapshot, world.tokenizer, world.tmp / "out-ref", auth)


def test_control_requires_comparator_and_the_gate_stops_untrained_controls(world, monkeypatch):
    ctl = make(world, "gru-s11", kind="control", control={"kind": "recurrent", "width": 16, "hidden": 24, "layers": 1})
    auth = authorize(world, ctl)
    with pytest.raises(rs01.InitGateFailed):  # fail closed without a same-seed Foundation comparator
        rs01.run_arm(ctl, world.snapshot, world.tokenizer, world.tmp / "o1", auth)
    ref = {"validation_ce": 4.2, "logit_rms": 0.3, "logit_max_abs": 1.5, "grad_norm": 1.0}
    with pytest.raises(rs01.InitGateFailed):  # tiny-vocab CE is not near ln(8192): the registered bounds refuse it
        rs01.run_arm(ctl, world.snapshot, world.tokenizer, world.tmp / "o2", auth, comparator=ref)
    assert not list((world.tmp / "o2").glob("checkpoint.pt")) and (world.tmp / "o2" / "init_gate.json").is_file()
    monkeypatch.setattr(rs01, "check_control_gate", lambda control, reference: (True, []))
    summary = rs01.run_arm(ctl, world.snapshot, world.tokenizer, world.tmp / "o3", auth, comparator=ref)
    assert summary["kind"] == "control" and "esa100" not in summary
    metrics = read_metrics(world.tmp / "o3")
    assert sum("train_ce" in r for r in metrics) == 6 and "router_by_loop" not in metrics[1]
    assert metrics[1]["plasticity"].keys() == {"shared"}


def test_init_only_writes_the_comparator_report_and_nothing_else(world):
    ref = make(world, "f1ref-s11")
    auth = authorize(world, ref)
    out = rs01.run_arm(ref, world.snapshot, world.tokenizer, world.tmp / "cmp", auth, init_only=True)
    assert {"validation_ce", "logit_rms", "logit_max_abs", "grad_norm"} <= set(out["init_report"])
    assert not (world.tmp / "cmp" / "checkpoint.pt").exists()


def test_unbound_config_is_refused(world):
    ref = make(world, "f1ref-s11")
    auth = authorize(world, ref)
    ref.write_text(ref.read_text().replace('"max_steps": 6', '"max_steps": 6, "tampered": 1'))
    with pytest.raises(PermissionError):
        rs01.run_arm(ref, world.snapshot, world.tokenizer, world.tmp / "x", auth)
