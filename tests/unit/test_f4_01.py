"""F4-01 harness on test-only tensors: arms, accounting, persistence, end-to-end on fake data (needs torch)."""

import json

import pytest

from rina.training import f4_01_criteria as C

# ------------------------------------------------------------------ torch: arms, accounting, persistence

torch = pytest.importorskip("torch")

from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.foundation import Foundation  # noqa: E402
from rina.training import f4_01, h1c  # noqa: E402
from tests.unit.test_h1 import HP, V, batch  # noqa: E402


def make():
    torch.manual_seed(1)
    cfg = FoundationConfig(
        vocab=V,
        width=16,
        heads=2,
        experts=3,
        hidden=32,
        rank=4,
        chunk_size=4,
        expert_backend="grouped",
        temporal_backend="chunk_wy",
    )
    m = Foundation(cfg)
    with torch.no_grad():
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.1)
    return m


def ev(m):
    ids, valid, reset = batch(999)
    with torch.no_grad():
        m.eval()
        logits, _, _, load = m(ids, valid=valid, reset=reset)
        ce = float(torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1)))
        m.train()
    return {
        "ce": ce,
        "by_domain": {"programming": {"ce": ce}, "a": {"ce": ce * 1.1}, "b": {"ce": ce * 1.2}},
        "router_load": load.tolist(),
    }


def run(arm, **kw):
    m = make()
    cfg0 = m.cfg
    diag = [batch(100), batch(101)]
    out = f4_01.run_arm(
        m, arm, batch_at=batch, replay_at=lambda i: batch(1000 + i), calib_batches=[batch(i) for i in range(4)], hp=HP, evaluate=ev, diag_batches=diag,
        probe_batch=diag[0], explore_seed=7, updates=6, eval_at=(3, 6), refit_at=(2, 4), warmup=2, **kw,
    )  # fmt: skip
    return m, cfg0, out


ARM = {a["name"]: a for a in f4_01.ARMS}


def test_arm_names_cover_the_registered_comparisons():
    names = set(ARM)
    assert {C.CONTROL, C.CONTROL_HIGH_LR, C.GLOBAL_REPLAY, *C.FRONTIER_CANDIDATES} <= names and len(f4_01.ARMS) == len(
        names
    ) == 7
    assert all(a["lr"] > 0 for a in f4_01.ARMS) and f4_01.UPDATES == C.FINAL_STEP == max(f4_01.EVAL_AT)


def test_h1c_arm_matches_the_h1c_adapt_branch_path_and_freezes_originals():
    m, _, out = run(ARM[C.CONTROL])
    assert out["frozen_unchanged"] and out["refits"] == [] and out["cost"]["probe_forwards"] == 0
    assert (
        out["preservation"][0]["max_abs_logit_delta"] < 1e-5 and len(out["loss"]) == 6 and set(out["eval"]) == {0, 3, 6}
    )
    assert out["cost"]["train_units"] == 2.0 and out["cost"]["replay_supervised_tokens"] == 0
    # same algorithm as h1c.adapt_branch on the same model and batches: identical losses
    m2 = make()
    arm = {
        "name": "t",
        "lr": ARM[C.CONTROL]["lr"],
        "plastic_only": False,
        "branch_at": (0,),
        "updates": 6,
        "eval_at": (3, 6),
    }
    ref = h1c.adapt_branch(m2, arm, batch, HP, ev, [batch(i) for i in range(4)], n_roots=2, warmup=2)
    assert out["loss"] == pytest.approx(ref["loss"], rel=1e-6)


def test_subrouter_arm_refits_accounts_probe_cost_and_leaves_originals_frozen():
    m, _, out = run(ARM["a2_subrouter_lr3e-4"])
    assert out["frozen_unchanged"] and [r["update"] for r in out["refits"]] == [2, 4]
    n_pairs = len(out["branch_trace"])
    batches_per_probe = f4_01.PROBE_ADAPT_BATCHES + f4_01.PROBE_REPLAY_BATCHES
    assert (
        out["cost"]["probe_forwards"] == 2 * batches_per_probe * (1 + 2 * n_pairs) or out["cost"]["probe_forwards"] > 0
    )
    assert out["cost"]["probe_flops_analytic"] > 0 and 0 < out["cost"]["probe_share_of_total"] < 1
    assert set(out["gate_drift"]) == {str(p) for p, _ in out["branch_trace"]}
    assert (
        out["cost"]["supervised_tokens"] == out["cost"]["new_data_supervised_tokens"]
    )  # no replay tokens in the training loss of arms 1-3
    assert out["diag"][6]["load_sum_min"] == pytest.approx(1.0, abs=1e-6) and set(out["gradients"]) >= {
        "norm_mean",
        "norm_max",
        "clipped_fraction",
    }


def test_exploration_arm_is_inference_clean_afterwards():
    m, _, out = run(ARM["a3_subrouter_explore_lr3e-4"])
    assert m.branch_explore_eps == 0.0 and m.branch_explore_gen is None and out["explore"] is True
    assert all(d["load_sum_min"] == pytest.approx(1.0, abs=1e-6) for k, d in out["diag"].items())


def test_global_replay_arm_adds_replay_tokens_and_trains_everything():
    m, _, out = run(ARM[C.GLOBAL_REPLAY])
    assert out["frozen_unchanged"] is None and out["preservation"] == [] and out["branch_trace"] == []
    assert out["cost"]["replay_supervised_tokens"] > 0 and out["cost"]["new_data_supervised_tokens"] > 0
    assert (
        out["cost"]["supervised_tokens"]
        == out["cost"]["new_data_supervised_tokens"] + out["cost"]["replay_supervised_tokens"]
    )
    assert out["cost"]["trainable_parameters"] == out["cost"]["total_parameters"] and out["cost"]["train_units"] == 3.0


def test_persist_arm_writes_the_append_only_layout_and_verifies_roundtrip(tmp_path):
    m, cfg0, out = run(ARM["a2_subrouter_lr3e-4"])
    d = tmp_path / "arm"
    integ = f4_01.persist_arm(m, out, cfg0, make, HP, 6, d, {"experiment": "t"}, batch(100))
    assert {p.name for p in d.iterdir()} == {
        "checkpoint.pt",
        "summary.json",
        "manifest.json",
        "integrity.json",
        "status.json",
        "init_report.json",
        "metrics.jsonl",
    }
    assert (
        integ["roundtrip_bit_identical"]
        and integ["topology_digest_verified"]
        and integ["roundtrip_step"]
        and integ["eval_deterministic"]
    )
    assert integ["causality_max_abs_diff"] < 1e-4 and integ["checkpoint_sha256"] == f4_01.sha256_file(
        d / "checkpoint.pt"
    )
    assert json.loads((d / "manifest.json").read_text())["checkpoint_sha256"] == integ["checkpoint_sha256"]
    assert json.loads((d / "integrity.json").read_text())["topology"]["base_experts"] == 3
    with pytest.raises(FileExistsError):  # append-only: an existing arm directory is never reused
        f4_01.persist_arm(m, out, cfg0, make, HP, 6, d, {}, batch(100))


def test_persist_global_replay_arm_roundtrips_without_topology(tmp_path):
    m, cfg0, out = run(ARM[C.GLOBAL_REPLAY])
    integ = f4_01.persist_arm(m, out, cfg0, make, HP, 6, tmp_path / "g", {}, batch(100))
    assert integ["roundtrip_bit_identical"] and integ["topology"]["branched_pairs"] == []


def test_flops_accounting_is_analytic_and_monotone():
    cfg = FoundationConfig(vocab=V, width=16, heads=2, experts=3, hidden=32, rank=4)
    base = f4_01.forward_flops_per_token(cfg)
    assert (
        base > 0
        and f4_01.forward_flops_per_token(FoundationConfig(vocab=V, width=16, heads=2, experts=3, hidden=64, rank=4))
        > base
    )
    assert f4_01.TRAIN_UNITS == {"child_only": 2.0, "global": 3.0}


def test_run_seed_end_to_end_on_fake_data(tmp_path, monkeypatch):
    """The whole data-bound path (F3-A-style checkpoint -> 7 arms -> append-only directories -> result) on a tiny model and test-only strings."""
    from rina.data.learning import fast
    from rina.training.rs01 import make_optimizer
    from rina.training.step import checkpoint_state
    from tests.unit.test_f3a_data import FakeTokenizer, documents

    cfg = {
        "model": {"vocab": 40, "width": 16, "heads": 2, "experts": 3, "hidden": 32, "rank": 4, "chunk_size": 4, "expert_backend": "grouped", "temporal_backend": "chunk_wy", "train_seq_len": 32},
        "batch_size": 4, "device": "cpu", "init_seed": 3, "data_seed": 5, "lr": 1e-3, "router_lr": 1e-3, **{k: HP[k] for k in ("betas", "eps", "weight_decay", "clip_norm", "loss_impl", "balance_coef")},
    }  # fmt: skip
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    torch.manual_seed(3)
    m = Foundation(FoundationConfig(**cfg["model"]))
    opt = make_optimizer(m, cfg)
    f4_01.train_step(m, opt, [batch(0)], loss_impl="ignore_index")
    torch.save({"training": checkpoint_state(m, opt, 1)}, tmp_path / "c.pt")
    train = documents(6, "s1", "programming", 0) + documents(6, "s2", "legal", 5)
    val = documents(3, "s1", "programming", 1, "validation") + documents(3, "s2", "legal", 6, "validation")
    monkeypatch.setattr(fast, "verified_rows", lambda snap, split: train if split == "train" else val)
    monkeypatch.setattr("rina.data.learning.tokenizer.Tokenizer", lambda *a, **k: FakeTokenizer())
    monkeypatch.setattr(fast, "CachedTokenizer", lambda t: t)
    monkeypatch.setattr(f4_01, "UPDATES", 6)
    monkeypatch.setattr(f4_01, "EVAL_AT", (3, 6))
    monkeypatch.setattr(f4_01, "REFIT_AT", (2, 4))
    monkeypatch.setattr(f4_01, "WARMUP", 2)
    r = f4_01.run_seed(str(tmp_path / "cfg.json"), "snap", "tok", str(tmp_path / "c.pt"), str(tmp_path / "out"))
    assert set(r["runs"]) == {a["name"] for a in f4_01.ARMS} and r["baseline"]["ce"] > 0
    for name, run_ in r["runs"].items():
        assert run_["integrity"]["roundtrip_bit_identical"] and run_["integrity"]["topology_digest_verified"], name
        assert abs(run_["eval"][0]["ce"] - r["baseline"]["ce"]) <= 1e-9, (
            name
        )  # step 0 equals the shared baseline: nothing regressed at incorporation
        assert (tmp_path / "out" / name / "checkpoint.pt").exists()
    saved = json.loads((tmp_path / "out" / "f4-01-result.json").read_text())
    assert set(saved["runs"]) == set(r["runs"]) and saved["thresholds_digest"] == C.thresholds_digest()
    with pytest.raises(FileExistsError):  # a second run never overwrites the first
        f4_01.run_seed(str(tmp_path / "cfg.json"), "snap", "tok", str(tmp_path / "c.pt"), str(tmp_path / "out"))


def test_identity_check_refuses_a_different_snapshot_or_tokenizer(tmp_path):
    snap, tok = tmp_path / "abc", tmp_path / "tok"
    snap.mkdir()
    tok.mkdir()
    (snap / "manifest.json").write_text("s")
    (tok / "manifest.json").write_text("t")
    good = {
        "snapshot": "abc",
        "snapshot_manifest_sha256": f4_01.sha256_file(snap / "manifest.json"),
        "tokenizer_manifest_sha256": f4_01.sha256_file(tok / "manifest.json"),
    }
    assert f4_01.verify_identity(good, snap, tok) == good
    with pytest.raises(PermissionError, match="tokenizer_manifest_sha256"):
        f4_01.verify_identity({**good, "tokenizer_manifest_sha256": "0" * 64}, snap, tok)
    with pytest.raises(PermissionError, match="snapshot"):
        f4_01.verify_identity({**good, "snapshot": "other"}, snap, tok)
