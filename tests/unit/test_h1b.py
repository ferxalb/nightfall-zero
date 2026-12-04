"""H1b mechanics on test-only tensors: rank-growth schedule, router-row splitting, calibration and the plan bounds."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from rina.training import h1b  # noqa: E402
from tests.unit.test_h1 import HP, batch, ev, model  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def test_rank_growth_schedule_keeps_stable_weights_and_grows_on_time():
    m = model()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    arm = {"name": "g", "lr": 1e-2, "start_rank": 4, "grow_at": {3: 8, 6: 16}}
    r = h1b.adapt_rank(m, arm, batch, HP, ev, updates=8, eval_at=(3, 6, 8))
    assert r["rank_trace"] == [[0, 4], [3, 8], [6, 16]] and m.cfg.rank == 16
    assert all(e.plastic_a.weight.shape == (16, 16) and e.plastic_b.weight.shape == (16, 16) for e in m.experts)
    after = m.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before if "plastic" not in k)
    assert all(map(lambda x: x == x, r["loss"])) and len(r["loss"]) == 8 and set(r["eval"]) == {0, 3, 6, 8}
    assert r["trainable_parameters_end"] > r["trainable_parameters_start"]
    rows = h1b.summarise_rank([r], "a")
    assert [x["step"] for x in rows] == [3, 6, 8] and set(rows[0]) >= {"learning", "forgetting", "wall_seconds"}


def test_fixed_rank_arm_starts_grown():
    m = model()
    r = h1b.adapt_rank(
        m, {"name": "f", "lr": 1e-2, "start_rank": 8, "grow_at": {}}, batch, HP, ev, updates=2, eval_at=(2,)
    )
    assert r["start_rank"] == 8 and r["trainable_parameters_start"] == 3 * 2 * 8 * 16


def test_split_row_is_deterministic_and_scaled():
    row = torch.randn(32)
    a, b = h1b.split_row(row, 7), h1b.split_row(row, 7)
    assert torch.equal(a, b) and float((a - row).norm()) == pytest.approx(h1b.SPLIT_SCALE * float(row.norm()), rel=1e-5)
    assert not torch.equal(a, h1b.split_row(row, 8))


def test_calibrate_offset_hits_target_share():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4000, 8, generator=g)
    rl = z @ torch.randn(8, 5, generator=g)
    row = torch.randn(8, generator=g)
    for target in (0.05, 0.10):
        d, got = h1b.calibrate_offset(z, rl.max(-1).values, row, target)
        assert abs(got - target) < 0.005 and abs(d) < 100


def test_activation_study_clones_donors_and_gives_them_load():
    m = model()
    m.eval()

    def evaluate(mm):
        ids, valid, reset = batch(999)
        mm.eval()
        with torch.no_grad():
            logits, _, _, load = mm(ids, valid=valid, reset=reset)
            ce = float(torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 40), ids[:, 1:].reshape(-1)))
        mm.train()
        return {"ce": ce, "by_domain": {"a": {"ce": ce}, "b": {"ce": ce}}, "router_load": load.tolist()}

    base = evaluate(m)
    out = h1b.activation_study(m, evaluate, base, [batch(i) for i in range(4)], targets=(0.1,), n_clones=2)
    assert m.cfg.experts == 5 and len(out["donors"]) == 2 and out["calibration_tokens"] > 0
    for g, d in zip((3, 4), out["donors"], strict=True):
        assert all(torch.equal(a, b) for a, b in zip(m.experts[g].parameters(), m.experts[d].parameters(), strict=True))
        assert not torch.equal(m.router.weight[g], m.router.weight[d])
    lv = out["levels"]["0.1"]
    assert all(abs(x - 0.1) < 0.02 for x in lv["calibration_load"]) and all(
        map(torch.isfinite, [torch.tensor(lv["ce_delta"])])
    )
    assert sum(lv["validation_load_new"]) > 0 and set(lv["by_domain_delta"]) == {"a", "b"}


def test_plan_bounds_and_committed_authorization():
    from infra.modal import h1b_plan as p

    rep = p.budget_report()
    assert Decimal(str(rep["worst_case_total_usd"])) <= p.LIMIT_USD
    auth = ROOT / "research/h1b/authorization.json"
    if auth.exists():
        # H1b already ran. Historical integrity: every signed digest must equal the file as committed with the authorization (git history), and the
        # approval must be refused for the CURRENT tree whenever a bound source changed afterwards (H1c edited foundation.py and growth.py).
        import hashlib
        import subprocess

        commit = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", str(auth)], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
        if commit:
            for rel, digest in json.loads(auth.read_text())["execution_sources"].items():
                blob = subprocess.run(
                    ["git", "show", f"{commit}:{rel}"], cwd=ROOT, capture_output=True, check=True
                ).stdout
                assert hashlib.sha256(blob).hexdigest() == digest, rel
        if p.execution_sources(ROOT) != json.loads(auth.read_text())["execution_sources"]:
            with pytest.raises(PermissionError):
                p.require_approval(auth, p.SEEDS[0], ROOT)
        else:
            for s in p.SEEDS:
                p.require_approval(auth, s, ROOT)
        bad = json.loads(auth.read_text())
        bad["spend_limit_usd"] = "3.00"
        tmp = ROOT / "research/h1b/.bad.json"
        tmp.write_text(json.dumps(bad))
        try:
            with pytest.raises(PermissionError):
                p.require_approval(tmp, p.SEEDS[0], ROOT)
        finally:
            tmp.unlink()
