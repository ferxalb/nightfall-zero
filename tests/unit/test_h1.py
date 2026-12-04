"""H1 harness mechanics on test-only tensors (grouped backend, the trained model's execution path)."""

import copy

import pytest

torch = pytest.importorskip("torch")

from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.foundation import Foundation  # noqa: E402
from rina.architecture.growth import plastic_parameters  # noqa: E402
from rina.training import h1  # noqa: E402

HP = {
    "betas": [0.9, 0.95],
    "eps": 1e-8,
    "weight_decay": 0.1,
    "clip_norm": 1.0,
    "loss_impl": "ignore_index",
    "balance_coef": 0.01,
    "lr": 1e-3,
}
V = 40


def model():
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
    return Foundation(cfg)


def batch(i):
    g = torch.Generator().manual_seed(i)
    ids = torch.randint(0, V, (4, 16), generator=g)
    return ids, torch.ones_like(ids, dtype=torch.bool), torch.zeros_like(ids, dtype=torch.bool)


def ev(m):
    ids, valid, reset = batch(999)
    with torch.no_grad():
        m.eval()
        loss = torch.nn.functional.cross_entropy(
            m(ids, valid=valid, reset=reset)[0][:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1)
        )
        m.train()
    return {"by_domain": {"a": {"ce": float(loss)}, "b": {"ce": float(loss)}}}


def test_plastic_arm_freezes_stable_weights_and_full_arm_does_not():
    m = model()
    with torch.no_grad():
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.1)
    before = copy.deepcopy(m.state_dict())
    r = h1.adapt(m, "plastic", batch, 6, 1e-2, HP, ev, (6,))
    after = m.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before if "plastic" not in k)
    assert any(not torch.equal(before[k], after[k]) for k in before if "plastic" in k)
    assert r["trainable_parameters"] == sum(p.numel() for p in plastic_parameters(m)) and r[
        "compute_units"
    ] == pytest.approx(4.0)
    full = h1.adapt(m, "full", batch, 3, 1e-2, HP, ev, (3,))
    assert full["trainable_parameters"] == sum(p.numel() for p in m.parameters()) and full["compute_units"] == 3
    s = h1.summarise([r], "a", 6)["rows"][0]
    assert set(s) >= {"learning", "forgetting"}


def test_growth_gate_on_grouped_model_with_optimizer_state():
    m = model()
    opt = h1.make_opt(m.parameters(), HP, 1e-3)
    ids, valid, reset = batch(0)
    for i in range(3):
        h1.train_step(m, opt, [batch(i)], loss_impl="ignore_index")
    g = h1.growth_gate(m, opt, ids, valid, reset, 8, HP, steps=5)
    assert g["bit_identical"] and g["checkpoint_moments_carried"] and g["finite"] and g["new_rank_columns_used"]


def test_run_seed_end_to_end_on_fake_data(tmp_path, monkeypatch):
    """The whole data-bound path (checkpoint with optimizer state -> gates -> arms -> summaries) on a tiny model and test-only strings."""
    import json

    from rina.data.learning import fast
    from rina.training.rs01 import make_optimizer
    from rina.training.step import checkpoint_state
    from tests.unit.test_f3a_data import FakeTokenizer, documents

    cfg = {
        "model": {"vocab": 40, "width": 16, "heads": 2, "experts": 3, "hidden": 32, "rank": 4, "chunk_size": 4, "expert_backend": "grouped", "temporal_backend": "chunk_wy", "train_seq_len": 32},
        "batch_size": 4, "device": "cpu", "init_seed": 3, "data_seed": 5, "lr": 1e-3, "router_lr": 1e-3, **{k: HP[k] for k in ("betas", "eps", "weight_decay", "clip_norm", "loss_impl", "balance_coef")},
    }  # fmt: skip
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    from rina.architecture.config import FoundationConfig

    torch.manual_seed(3)
    m = Foundation(FoundationConfig(**cfg["model"]))
    opt = make_optimizer(m, cfg)
    h1.train_step(m, opt, [batch(0)], loss_impl="ignore_index")
    torch.save({"training": checkpoint_state(m, opt, 1)}, tmp_path / "c.pt")
    train = documents(6, "s1", "programming", 0) + documents(6, "s2", "legal", 5)
    val = documents(3, "s1", "programming", 1, "validation") + documents(3, "s2", "legal", 6, "validation")
    monkeypatch.setattr(fast, "verified_rows", lambda snap, split: train if split == "train" else val)
    monkeypatch.setattr("rina.data.learning.tokenizer.Tokenizer", lambda *a, **k: FakeTokenizer())
    monkeypatch.setattr(fast, "CachedTokenizer", lambda t: t)
    monkeypatch.setattr(h1, "LRS", (1e-3,))
    monkeypatch.setattr(h1, "UPDATES", 4)
    monkeypatch.setattr(h1, "PLASTIC_UPDATES", 6)
    r = h1.run_seed(str(tmp_path / "cfg.json"), "snap", "tok", str(tmp_path / "c.pt"), str(tmp_path / "out"))
    assert r["rank_growth_gate"]["bit_identical"] and r["expert_growth"]["inert_ce_equal"]
    assert len(r["runs"]) == 2 and r["summary_equal_exposure"]["step"] == 4
    assert (tmp_path / "out" / "h1-result.json").exists()


def test_h1_plan_is_bounded_and_refuses_without_owner_approval(tmp_path):
    import json

    from infra.modal import h1_plan as hp

    r = hp.budget_report()
    assert r["worst_case_total_usd"] <= float(hp.LIMIT_USD) and r["expected_total_usd"] < r["worst_case_total_usd"]
    assert all(p.gpu == "A100-80GB" and p.max_retries == 0 for p in hp.PLANS.values())
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"action": hp.ACTION, "owner": hp.OWNER}))
    with pytest.raises(PermissionError):
        hp.require_approval(f, 20261210, tmp_path)
