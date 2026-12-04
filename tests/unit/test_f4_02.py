"""F4-02 harness on test-only tensors: the four arms, exposure/compute ledger, gradient interference, utilisation by domain, persistence (needs torch)."""

import pytest

from rina.training import f4_02_criteria as C

torch = pytest.importorskip("torch")

from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.foundation import Foundation  # noqa: E402
from rina.training import f4_02  # noqa: E402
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
    by = {"programming": {"ce": ce}, "legal": {"ce": ce * 1.1}, "narrative_essays": {"ce": ce * 1.2}}
    return {
        "ce": ce,
        "by_domain": by,
        "router_load": load.tolist(),
        "train_probe": {d: {"ce": v["ce"] - 0.1} for d, v in by.items()},
    }


class FakeStream:
    """Same interface as RowStream: 4 rows per batch, an epoch every 3 batches."""

    def __init__(self, offset=0):
        self.bs, self.offset, self.epoch = 4, offset, 0

    def batch(self, i):
        return batch(self.offset + i)

    def epochs(self, i):
        return [i // 3] * 4


def domain_probe_at(j):
    return {"legal": batch(5000 + j), "narrative_essays": batch(6000 + j)}


ARMS = {a["name"]: a for a in f4_02.ARMS}


def run(name, **kw):
    m = make()
    diag = [batch(100), batch(101)]
    kw = {
        "global_updates": 6,
        "growth_updates": 3,
        "eval_every": 3,
        "probe_every": 3,
        "growth_offset": 50,
        "warmup": 2,
        **kw,
    }
    out = f4_02.run_arm(
        m, ARMS[name], adapt=FakeStream(), replay=FakeStream(1000), calib_batches=[batch(i) for i in range(4)], hp=HP, evaluate=ev, diag_batches=diag, probe_batch=diag[0],
        domain_probe_at=domain_probe_at, **kw,
    )  # fmt: skip
    return m, out


def test_registered_arms_and_execution_order():
    assert [a["name"] for a in f4_02.ARMS] == [C.A1, C.A3, C.A4, C.A2] and set(C.ARM_NAMES) == set(ARMS)
    assert (
        ARMS[C.A2]["replay_fraction"] == C.REPLAY_FRACTION_REDUCED
        and ARMS[C.A3]["kind"] == "grow_global"
        and ARMS[C.A1]["lr"] == C.GLOBAL_LR
    )


def test_arm1_global_replay_ledger_counts_first_pass_and_repeats_and_flops():
    m, out = run(C.A1)
    c = out["cost"]
    assert out["updates_total"] == 6 and set(out["eval"]) == {0, 3, 6} and out["stop"]["reason"] == "global_updates"
    # 6 adaptation batches (epochs 0,0,0,1,1,1) and 6 replay batches, same epochs: half the tokens are first pass
    assert c["new_first_pass_tokens"] + c["new_repeated_tokens"] == c["supervised_tokens"] - c["replay_tokens"]
    assert c["new_first_pass_tokens"] == pytest.approx(c["new_repeated_tokens"], rel=0.3) and c["replay_tokens"] > 0
    assert c["replay_first_pass_tokens"] + c["replay_repeated_tokens"] == c["replay_tokens"]
    assert c["train_flops_analytic"] == pytest.approx(c["supervised_tokens"] * c["forward_flops_per_token_start"] * 3.0)
    assert out["ledger"][6]["train_flops"] == c["train_flops_analytic"] and out["ledger"][0]["train_flops"] == 0
    assert (
        out["phase_boundaries"]["global_start"] == 0
        and out["cost"]["trainable_parameters_global_phase"] == c["total_parameters_end"]
    )


def test_interference_probes_do_not_change_weights_and_are_not_training_compute():
    m, out = run(C.A1)
    assert [p["global_update"] for p in out["interference"]] == [0, 3]
    p = out["interference"][0]
    assert (
        set(p["cosine"]) == {"legal", "narrative_essays"}
        and all(-1.0 <= v <= 1.0 for v in p["cosine"].values())
        and p["norm_adapt"] > 0
    )
    assert out["cost"]["diagnostic_flops_analytic"] > 0 and out["cost"]["train_flops_analytic"] > 0
    # identical training with and without the probes: the probes touch no weight and no optimizer state
    m2 = make()
    no_probe = f4_02.run_arm(
        m2, ARMS[C.A1], adapt=FakeStream(), replay=FakeStream(1000), calib_batches=[batch(i) for i in range(4)], hp=HP, evaluate=ev, diag_batches=[batch(100)], probe_batch=batch(100),
        domain_probe_at=None, global_updates=6, eval_every=3, warmup=2,
    )  # fmt: skip
    assert out["loss"] == no_probe["loss"]
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values(), strict=True))


def test_reduced_replay_uses_a_quarter_of_the_replay_rows():
    _, full = run(C.A1)
    _, quarter = run(C.A2)
    assert quarter["cost"]["replay_tokens"] == pytest.approx(full["cost"]["replay_tokens"] * 0.25, rel=0.01)
    assert (
        quarter["cost"]["new_first_pass_tokens"] == full["cost"]["new_first_pass_tokens"]
    )  # identical adaptation data
    assert quarter["cost"]["train_flops_analytic"] < full["cost"]["train_flops_analytic"]


def test_growth_arm_preserves_function_freezes_originals_then_trains_everything():
    m, out = run(C.A3)
    assert out["preservation"][0]["max_abs_logit_delta"] < 1e-5 and out["growth_phase_originals_unchanged"]
    assert (
        out["phase_boundaries"] == {"growth_end": 3, "global_start": 3}
        and out["updates_total"] == 9
        and set(out["eval"]) == {0, 3, 6, 9}
    )
    assert (
        out["cost"]["total_parameters_end"] > out["cost"]["total_parameters_start"]
        and out["growth"]["child_trainable_parameters"] < out["cost"]["trainable_parameters_global_phase"]
    )
    assert (
        out["cost"]["growth_flops_analytic"] > 0
        and out["ledger"][0]["train_flops"] == pytest.approx(out["cost"]["growth_flops_analytic"], rel=1e-9)
        or out["ledger"][0]["train_flops"] == 0
    )
    # the global phase trained the ORIGINAL experts too (unlike F4-01's child-only arms)
    base = make().state_dict()
    after = m.state_dict()
    assert any(
        not torch.equal(v, after[k][: v.shape[0]] if k == "router.weight" else after[k]) for k, v in base.items()
    )
    assert out["diag"][9]["child_load"] and out["diag"][9]["load_sum_min"] == pytest.approx(1.0, abs=1e-6)
    assert out["interference"][0]["parameters"] == out["cost"]["trainable_parameters_global_phase"]


def test_growth_phase_uses_disjoint_adaptation_batches():
    seen = []

    class Spy(FakeStream):
        def batch(self, i):
            seen.append(i)
            return super().batch(i)

    m = make()
    f4_02.run_arm(
        m, ARMS[C.A3], adapt=Spy(), replay=FakeStream(1000), calib_batches=[batch(i) for i in range(4)], hp=HP, evaluate=ev, diag_batches=[batch(100)], probe_batch=batch(100),
        global_updates=4, growth_updates=3, eval_every=3, warmup=2, growth_offset=50,
    )  # fmt: skip
    assert {50, 51, 52} <= set(seen) and {0, 1, 2, 3} <= set(seen) and not ({50, 51, 52} & {0, 1, 2, 3})


def test_until_flops_stops_at_the_first_update_that_reaches_the_target():
    _, ref = run(C.A1, global_updates=6)
    target = ref["ledger"][3]["train_flops"] * 1.01
    m = make()
    out = f4_02.run_arm(
        m, ARMS[C.A4], adapt=FakeStream(), replay=FakeStream(1000), calib_batches=[batch(i) for i in range(4)], hp=HP, evaluate=ev, diag_batches=[batch(100)], probe_batch=batch(100),
        until_flops=target, eval_every=3, warmup=2,
    )  # fmt: skip
    assert (
        out["stop"]["reason"] == "until_flops"
        and out["updates_total"] == 4
        and out["cost"]["train_flops_analytic"] >= target
    )
    assert out["ledger"][3]["train_flops"] < target and set(out["eval"]) == {0, 3, 4}
    capped = f4_02.run_arm(
        make(), ARMS[C.A4], adapt=FakeStream(), replay=FakeStream(1000), calib_batches=[batch(0)], hp=HP, evaluate=ev, diag_batches=[batch(100)], probe_batch=batch(100),
        until_flops=1e30, max_updates=2, eval_every=3, warmup=2,
    )  # fmt: skip
    assert capped["stop"]["reason"] == "max_updates" and capped["updates_total"] == 2


def test_utilization_by_domain_is_a_distribution_per_domain_and_detects_divergence():
    m = make()

    class Fake:
        domain_names = ["a", "b"]
        batches = [0, 1, 2, 3]
        rows_domain = [torch.tensor([0] * 8 + [1] * 7 + [-1]) for _ in range(4)]

    out = f4_02.utilization_by_domain(m, Fake(), 4, "cpu", lambda rows, dev: batch(0), n_chunks=1)
    assert out["domains"] == ["a", "b"] and all(sum(r) == pytest.approx(1.0, abs=1e-9) for r in out["expert_share"])
    assert all(t > 0 for t in out["tokens"]) and out["mean_pairwise_js"] >= 0.0 and out["child_share"] == [0.0, 0.0]
    assert (
        f4_02.js_divergence([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.6931471805599453)
        and f4_02.js_divergence([0.5, 0.5], [0.5, 0.5]) == 0.0
    )


def test_arm_directories_persist_and_roundtrip_for_grown_and_plain_models(tmp_path):
    from rina.training import f4_01

    for name in (C.A1, C.A3):
        m, out = run(name)
        base_cfg = make().cfg
        integrity = f4_01.persist_arm(
            m, out, base_cfg, make, HP, out["updates_total"], tmp_path / name, {"experiment": "t"}, batch(100)
        )
        assert integrity["roundtrip_bit_identical"] and integrity["topology_digest_verified"]
        assert {p.name for p in (tmp_path / name).iterdir()} >= {
            "checkpoint.pt",
            "summary.json",
            "manifest.json",
            "integrity.json",
            "status.json",
            "init_report.json",
            "metrics.jsonl",
        }
    with pytest.raises(FileExistsError):
        f4_01.persist_arm(
            m, out, base_cfg, make, HP, 9, tmp_path / C.A3, {}, batch(100)
        )  # append-only: never overwrite


def test_run_seed_end_to_end_on_fake_data(tmp_path, monkeypatch):
    """The whole data-bound path (F3-A-style checkpoint -> 4 arms -> append-only directories -> result) on a tiny model and test-only strings."""
    import json

    from rina.data.learning import fast
    from rina.training import f4_01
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
    train = documents(6, "s1", "programming", 0) + documents(6, "s2", "legal", 5) + documents(6, "s3", "narrative", 9)
    val = (
        documents(3, "s1", "programming", 1, "validation")
        + documents(3, "s2", "legal", 6, "validation")
        + documents(3, "s3", "narrative", 2, "validation")
    )
    monkeypatch.setattr(fast, "verified_rows", lambda snap, split: train if split == "train" else val)
    monkeypatch.setattr("rina.data.learning.tokenizer.Tokenizer", lambda *a, **k: FakeTokenizer())
    monkeypatch.setattr(fast, "CachedTokenizer", lambda t: t)
    summary = {
        "exposure": {
            "passes_over_training_data": 4.9,
            "unique_supervised_exposures": 10,
            "repeated_supervised_exposures": 40,
            "supervised_target_exposures": 50,
        }
    }
    (tmp_path / "f3a-summary.json").write_text(json.dumps(summary))
    kw = {"global_updates": 6, "growth_updates": 3, "eval_every": 3, "probe_every": 3, "growth_offset": 20, "warmup": 2}
    r = f4_02.run_seed(
        str(tmp_path / "cfg.json"),
        "snap",
        "tok",
        str(tmp_path / "c.pt"),
        str(tmp_path / "out"),
        f3a_summary=str(tmp_path / "f3a-summary.json"),
        run_kwargs=kw,
    )
    assert (
        list(r["runs"]) == list(C.ARM_NAMES)
        and r["baseline"]["ce"] > 0
        and r["f3a_prior_exposure"]["repeated_share"] == 0.8
    )
    flops = {n: run_["cost"]["train_flops_analytic"] for n, run_ in r["runs"].items()}
    assert flops[C.A4] >= flops[C.A3] and flops[C.A2] >= flops[C.A3]  # A4 and A2 ran to the compute arm 3 spent
    for name, run_ in r["runs"].items():
        assert run_["integrity"]["roundtrip_bit_identical"] and run_["integrity"]["topology_digest_verified"], name
        assert abs(run_["eval"][0]["ce"] - r["baseline"]["ce"]) <= 1e-9, name  # step 0 equals the shared baseline
        assert (
            set(run_["eval"][0]["train_probe"]) == {"programming", "legal", "narrative"} and run_["util"][0]["domains"]
        )
        assert (tmp_path / "out" / name / "checkpoint.pt").exists()
    saved = json.loads((tmp_path / "out" / "f4-02-result.json").read_text())
    assert set(saved["runs"]) == set(r["runs"]) and saved["thresholds_digest"] == C.thresholds_digest()
    with pytest.raises(FileExistsError):  # a second run never overwrites the first
        f4_02.run_seed(
            str(tmp_path / "cfg.json"), "snap", "tok", str(tmp_path / "c.pt"), str(tmp_path / "out"), run_kwargs=kw
        )
