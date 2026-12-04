"""F4-00-R: functional growth integrity. Inert growth must not change the computational plan (research/f4/growth-integrity/).

Bitwise equality (``torch.equal``) of logits, recurrent state, balance, load and EVERY gradient, before vs after growth, for all expert backends,
several seeds and growth configurations. Test-only tensors.
"""

import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.dispatch import build_expert_plan  # noqa: E402
from rina.architecture.foundation import Foundation, foundation_loss  # noqa: E402
from rina.architecture.growth import branch_expert, grow_experts, grow_rank, set_expert_offset  # noqa: E402

V = 40
REPO = Path(__file__).resolve().parents[2]
BACKENDS = [
    {"expert_backend": "loop"},
    {"expert_backend": "loop_fused"},
    {"expert_backend": "grouped"},
    {"expert_backend": "grouped", "grouped_select": "index", "grouped_layout": "v2"},
]


def make(seed, **kw):
    torch.manual_seed(seed)
    cfg = FoundationConfig(
        vocab=V, width=16, heads=2, experts=3, hidden=32, rank=4, chunk_size=4, temporal_backend="chunk_wy", **kw
    )
    m = Foundation(cfg)
    with torch.no_grad():  # nonzero plastic paths, so rank growth is tested on a used plastic path
        for e in m.experts:
            e.plastic_b.weight.normal_(0, 0.1)
    return m


def outputs_and_grads(m, ids, valid):
    m.zero_grad(set_to_none=True)
    logits, state, bal, load = m(ids, valid=valid)
    loss, ce = foundation_loss(logits, bal, ids, valid)
    loss.backward()
    grads = {n: None if p.grad is None else p.grad.clone() for n, p in m.named_parameters()}
    return (logits.detach(), state.detach(), bal.detach(), load, ce.detach()), grads


def assert_same(before, after, n_before):
    (lo, st, bal, load, ce), g0 = before
    (lo2, st2, bal2, load2, ce2), g1 = after
    assert torch.equal(lo, lo2) and torch.equal(st, st2) and torch.equal(bal, bal2) and torch.equal(ce, ce2)
    assert torch.equal(load2[:, :n_before], load) and (load2[:, n_before:] == 0).all()
    for name, g in g0.items():
        h = g1[name]
        if name == "router.weight" and h is not None and h.shape[0] != g.shape[0]:
            assert (h[g.shape[0] :] == 0).all()
            h = h[: g.shape[0]]
        if g is None or h is None:
            assert g is None and h is None, name
        elif h.shape != g.shape:  # rank-grown plastic tensors: old block identical, new block exactly zero or unused
            assert "plastic" in name
            sl = tuple(slice(0, s) for s in g.shape)
            assert torch.equal(h[sl], g), name
        else:
            assert torch.equal(h, g), name
    for name in set(g1) - set(g0):  # grown experts: never in the graph
        assert g1[name] is None, name


def batch(seed):
    g = torch.Generator().manual_seed(100 + seed)
    ids = torch.randint(0, V, (3, 13), generator=g)
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[1, 9:] = False
    return ids, valid


GROWTHS = {
    "experts+2": lambda m: grow_experts(m, 2),
    "experts+1+1": lambda m: (grow_experts(m, 1), grow_experts(m, 1)),
    "rank 4->8": lambda m: grow_rank(m, 8, seed=1),
    "rank 4->6->8": lambda m: (grow_rank(m, 6, seed=1), grow_rank(m, 8, seed=2)),
    "rank+experts": lambda m: (grow_rank(m, 8, seed=1), grow_experts(m, 2)),
}


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: "-".join(b.values()))
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("growth", list(GROWTHS))
def test_inert_growth_is_bitwise_identical_in_forward_and_every_gradient(backend, seed, growth):
    m = make(seed, **backend)
    ids, valid = batch(seed)
    m.train()
    ref = copy.deepcopy(m)  # 'before' on a copy: growth swaps p.data
    before = outputs_and_grads(ref, ids, valid)
    GROWTHS[growth](m)
    after = outputs_and_grads(m, ids, valid)
    assert_same(before, after, 3)


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: "-".join(b.values()))
def test_inert_experts_are_outside_every_computed_shape(backend):
    m = make(0, **backend)
    grow_experts(m, 2)
    plan = m.expert_plan()
    assert plan.registered == 5 and plan.routable == (0, 1, 2) and plan.executable == (0, 1, 2)
    assert plan.routable_prefix and plan.executable_prefix and plan.routable_offset is None
    seen = []
    h = m.router.register_forward_hook(lambda mod, i, o: seen.append(o.shape))
    m(batch(0)[0])
    h.remove()
    assert seen == [torch.Size([39, 5])] * 2  # hooks still observe full-width raw logits


def test_plan_follows_offsets_and_branching_and_is_cached():
    m = make(0, expert_backend="grouped")
    p0 = m.expert_plan()
    assert m.expert_plan() is p0 and p0.all_routable
    grow_experts(m, 2)  # 3, 4 inert
    p1 = m.expert_plan()
    assert p1 is not p0 and p1.routable == (0, 1, 2) and m.expert_plan() is p1
    set_expert_offset(m, 4, 0.0)  # non-prefix routable set {0,1,2,4}
    p2 = m.expert_plan()
    assert p2.routable == (0, 1, 2, 4) and not p2.routable_prefix and p2.executable == (0, 1, 2, 4)
    set_expert_offset(m, 3, -2.0)  # probation: routable with a finite offset
    p3 = m.expert_plan()
    assert p3.routable == (0, 1, 2, 3, 4) and p3.routable_prefix and p3.routable_offset is not None
    z = torch.randn(64, 16)
    child = branch_expert(m, 0, z)  # child 5: not routable, executable through its parent's gate
    p4 = m.expert_plan()
    assert child == 5 and 5 not in p4.routable and 5 in p4.executable
    with pytest.raises(ValueError):
        build_expert_plan(2, torch.tensor([float("-inf")] * 2), None, 0, "cpu")
    with pytest.raises(ValueError):
        build_expert_plan(2, torch.tensor([0.0, float("nan")]), None, 0, "cpu")


@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: "-".join(b.values()))
def test_non_prefix_routable_set_matches_full_width_semantics(backend):
    """Routing over a non-prefix routable set equals the old full-width softmax with -inf offsets (up to rounding)."""
    m = make(0, **backend)
    grow_experts(m, 2)
    with torch.no_grad():
        m.router.weight[4].normal_(0, 0.5)
    set_expert_offset(m, 4, 0.0)
    ids, valid = batch(0)
    logits, _, bal, load = m(ids, valid=valid)
    calls = []
    h = m.router.register_forward_hook(lambda mod, i, o: calls.append(o))
    m(ids, valid=valid)
    h.remove()
    for rl in calls:
        full = (rl + m.router_offset).softmax(-1)
        assert torch.allclose(full[:, 3], torch.zeros(()))  # the inert expert has probability exactly zero
    assert load[:, 3].sum() == 0 and load[:, 4].sum() > 0 and torch.isfinite(logits).all() and torch.isfinite(bal)


def test_rank_segments_round_trip_through_topology():
    from rina.architecture.topology import apply_topology, capture_topology

    base = FoundationConfig(
        vocab=V, width=16, heads=2, experts=3, hidden=32, rank=4, chunk_size=4, expert_backend="grouped"
    )
    torch.manual_seed(0)
    m = Foundation(base)
    grow_rank(m, 6, seed=1)
    grow_rank(m, 8, seed=2)
    grow_experts(m, 1)
    topo = capture_topology(m, base)
    assert topo["rank_segments"] == [4, 6, 8]
    fresh = Foundation(base)
    apply_topology(fresh, topo)
    fresh.load_state_dict(m.state_dict())
    ids = batch(0)[0]
    assert all(e.rank_segments == (4, 6, 8) for e in fresh.experts)
    assert torch.equal(fresh(ids)[0], m(ids)[0])
    single = Foundation(base)
    grow_rank(single, 8)
    assert "rank_segments" not in capture_topology(single, base)  # one growth: default, topology digest unchanged


def test_inert_growth_is_bitwise_identical_on_mkl_non_avx_path():
    """The pinned-image failure was BLAS-path dependent. Re-run the integrity tests with MKL forced off its AVX2/AVX-512
    kernels (MKL_CBWR=COMPATIBLE), the configuration that reproduces it locally (research/f4/growth-integrity/)."""
    if os.environ.get("NZ_GROWTH_INTEGRITY_CHILD"):
        pytest.skip("already inside the MKL child run")
    env = {**os.environ, "MKL_CBWR": "COMPATIBLE", "NZ_GROWTH_INTEGRITY_CHILD": "1"}
    tests = [
        f"{__file__}::test_inert_growth_is_bitwise_identical_in_forward_and_every_gradient",
        str(REPO / "tests/unit/test_growth.py"),
    ]
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]


def test_plan_is_rebuilt_for_inference_tensors_and_follows_their_edits():
    """Growth under torch.inference_mode makes router_offset an inference tensor (no version counter): never cached."""
    m = make(0, expert_backend="grouped")
    ids = batch(0)[0]
    with torch.inference_mode():
        before = m(ids)[0].clone()
        grow_experts(m, 2)
        assert torch.equal(m(ids)[0], before)
        set_expert_offset(m, 3, 50.0)  # in-place edit of an inference tensor: must take effect
        assert m.expert_plan().routable == (0, 1, 2, 3) and m(ids)[3][:, 3].sum() > 0


HISTORICAL = (
    REPO / "tests/fixtures/f4_00_r/historical-3c9a44d.pt"
)  # written by the pre-F4-00-R code (3c9a44d); test-only tensors


def _historical():
    return torch.load(HISTORICAL, map_location="cpu", weights_only=True)


def test_historical_ungrown_checkpoint_loads_strictly_and_reproduces_routing_and_logits():
    """Same shapes as before F4-00-R for an ungrown model, so the computational plan is unchanged; the fixture was written on
    another CPU/BLAS path than this run may use, hence routing equality plus an FP32 tolerance across machines."""
    h = _historical()
    m = Foundation(FoundationConfig(**h["config"]))
    m.load_state_dict(h["ungrown"]["state"], strict=True)
    m.eval()
    with torch.no_grad():
        logits, state, _, load = m(h["ids"])
    assert torch.equal(load, h["ungrown"]["load"])
    assert torch.allclose(logits, h["ungrown"]["logits"], rtol=1e-5, atol=1e-5)
    assert torch.allclose(state, h["ungrown"]["state_out"], rtol=1e-5, atol=1e-5)


def test_historical_grown_topology_rebuilds_with_the_same_digest_and_function():
    """A topology captured by the old code (single rank growth, inert experts, one branched child) rebuilds on the new code with
    the SAME digest (no rank_segments key for a single growth), loads strictly and routes every token identically."""
    from rina.architecture.topology import apply_topology, capture_topology, topology_digest

    h = _historical()
    g = h["grown"]
    base = FoundationConfig(**h["config"])
    m = Foundation(base)
    apply_topology(m, g["topology"])
    m.load_state_dict(g["state"], strict=True)
    assert all(e.rank_segments == (4, 8) for e in m.experts)
    assert topology_digest(capture_topology(m, base)) == g["topology_digest"] == topology_digest(g["topology"])
    plan = m.expert_plan()
    assert plan.routable == (0, 1, 2) and g["child"] in plan.executable and 3 not in plan.executable
    m.eval()
    with torch.no_grad():
        logits, state, _, load = m(h["ids"])
    assert torch.equal(load, g["load"])
    assert torch.allclose(logits, g["logits"], rtol=1e-5, atol=1e-5)
    assert torch.allclose(state, g["state_out"], rtol=1e-5, atol=1e-5)


def test_a100_gate_logic_passes_on_cpu_and_detects_a_regression():
    """infra.modal.growth_gate is what the gpu_growth_integrity job runs on the A100; exercise the same code here."""
    from infra.modal import growth_gate

    out = growth_gate.run("cpu", sizes=("tiny",))
    assert out["ok"] and out["cases"] == 4 * 3 * len(growth_gate.GROWTHS) and all(out["plan_checks"].values())
    canonical = growth_gate.run("cpu", sizes=("canonical",), seeds=(0,), growths=("experts+2", "rank+experts"))
    assert canonical["ok"] and canonical["cases"] == 8
    m = make(0, expert_backend="grouped")  # the comparator must flag a real (non-inert) change
    ids, valid = batch(0)
    before = growth_gate._outputs_and_grads(copy.deepcopy(m), ids, valid)
    with torch.no_grad():
        m.router.weight[0, 0] += 1e-3
    assert "logits" in growth_gate.compare(before, growth_gate._outputs_and_grads(m, ids, valid), 3)


def test_gpu_gate_job_is_registered_bounded_and_records_evidence():
    from infra.modal.jobs import JOBS
    from infra.modal.plan import GPU_ID_A100_80GB

    plan = JOBS["gpu_growth_integrity"]
    plan.validate()
    assert plan.gpu == GPU_ID_A100_80GB and plan.gpu_count == 1 and plan.max_retries == 0 and plan.timeout_s <= 600
    assert (
        plan.termination.startswith("SEPARATE authorization, BEFORE any F4-02 training") and plan.worst_case_usd() < 0.6
    )
    src = (REPO / "infra/modal/app.py").read_text()
    block = src[src.index("def gpu_growth_integrity_remote") :].split("\n\n\n")[0]
    assert (
        "checks.verify_source(" in block
        and "use_deterministic_algorithms(True)" in block
        and "allow_tf32 = False" in block
    )
    assert 'growth_gate.run("cuda")' in block and "checks.env_report()" in block
    assert "_run_recorded(job, cpu_test_suite_remote" in src and "_run_recorded(job, gpu_growth_integrity_remote" in src
    assert 'out.open("x"' in src  # evidence is never overwritten
