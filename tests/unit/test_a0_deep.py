"""A0-deep (infra/modal/a0_deep.py, a0_deep_plan.py): registry, classifier, decision rules, a tiny CPU run, plan and
authorization refusal. CPU only; random-token test tensors only; nothing launched."""

import json
from decimal import Decimal
from pathlib import Path

import pytest
from infra.modal import a0_deep_plan
from infra.modal.jobs import JOBS

ROOT = Path(__file__).resolve().parents[2]
DRAFT = ROOT / "research/first-intelligence/a0/authorization-a0-deep.draft.json"
DRYRUN = ROOT / "research/first-intelligence/a0/cpu-dryrun.json"


def test_plan_is_registered_bounded_and_within_the_a0_limit():
    plan = JOBS["gpu_a0_deep"]
    assert plan is a0_deep_plan.PLAN and plan.gpu == "A100-80GB" and plan.gpu_count == 1
    assert plan.max_retries == 0 and plan.timeout_s <= 900
    env = a0_deep_plan.envelope()
    assert env["within_limit"] and Decimal(str(env["worst_case_usd"])) <= a0_deep_plan.A0_LIMIT_USD
    assert a0_deep_plan.INTERNAL_BUDGET_S < a0_deep_plan.HARD_DEADLINE_S < plan.timeout_s
    assert sum(p.digest() == plan.digest() for p in JOBS.values()) == 1


def _signed(tmp_path, **over):
    d = json.loads(DRAFT.read_text())
    d.update({"approver": "owner", "signed_on": "2026-12-04", **over})
    f = tmp_path / "signed.json"
    f.write_text(json.dumps(d))
    return f, d["source_tree_sha256"]


def test_committed_draft_is_unsigned_current_for_the_plan_and_refused():
    from infra.modal.plan import require_authorization

    d = json.loads(DRAFT.read_text())
    assert d["approver"] == "" and d["signed_on"] == "" and d["implies_no_training_authorization"] is True
    assert d["plan_sha256"] == a0_deep_plan.PLAN.digest() and d["a0_limit_usd"] == "1.00"
    with pytest.raises(PermissionError):
        require_authorization(a0_deep_plan.PLAN, DRAFT)
    with pytest.raises(PermissionError):
        a0_deep_plan.require_plan_approval(DRAFT, d["source_tree_sha256"])


def test_signed_copy_is_accepted_only_with_exact_bindings(tmp_path):
    f, tree = _signed(tmp_path)
    assert a0_deep_plan.require_plan_approval(f, tree)["approver"] == "owner"
    with pytest.raises(PermissionError):
        a0_deep_plan.require_plan_approval(f, "0" * 64)  # another source tree
    for over in ({"action": "f5"}, {"a0_limit_usd": "2.00"}, {"implies_no_training_authorization": False},
                 {"signed_on": ""}, {"plan_sha256": JOBS["gpu_f5_profile"].digest()}):  # fmt: skip
        g, _ = _signed(tmp_path, **over)
        with pytest.raises(PermissionError):
            a0_deep_plan.require_plan_approval(g, tree)


def test_classifier_categories_and_tensor_core_heuristic():
    from infra.modal import a0_deep as A

    V = 8192
    assert (
        A.classify("ampere_sgemm_128x64_tn", ["aten::mm", "aten::linear"], [[32768, 256], [256, V]], V) == "gemm_head"
    )
    assert A.classify("ampere_sgemm_64x64_nn", ["aten::bmm", "aten::matmul"], [[8, 4, 8, 64, 64]], V) == (
        "gemm_recurrence"
    )
    assert A.classify("sm80_xmma_gemm_bf16bf16", ["aten::bmm"], [[72, 512, 256]], V) == "gemm_other"
    assert A.classify("trsm_left_kernel", ["aten::linalg_solve_triangular"], [], V) == "gated_delta_solve_scan"
    assert A.classify("void at::native::index_kernel", ["aten::index_copy"], [], V) == "moe_dispatch_gather_scatter"
    assert A.classify("softmax_warp_forward", ["aten::_log_softmax", "aten::cross_entropy_loss"], [], V) == (
        "softmax_ce_logits"
    )
    assert A.classify("multi_tensor_apply_kernel", ["aten::_foreach_norm", "a0::clip"], [], V) == "grad_clip"
    assert A.classify("fused_adamw_kernel", ["aten::_fused_adamw_", "Optimizer.step#AdamW.step"], [], V) == "optimizer"
    assert A.classify("Memcpy DtoD", ["aten::copy_"], [], V) == "copy_memset"
    assert A.classify("triton_poi_fused_add_mul_0", ["CompiledFunction"], [], V) == "compiled_triton_fused"
    assert A.is_tensor_core("sm80_xmma_gemm_f32f32_tf32f32_f32_tn_n") and A.is_tensor_core("cutlass_80_tensorop_bf16")
    assert not A.is_tensor_core("ampere_sgemm_128x64_tn") and not A.is_tensor_core("sm80_xmma_gemm_f32f32_f32f32_f32")


def test_parity_judgement_and_eligibility_rules():
    from infra.modal import a0_deep as A

    bf = {k: 1.0 for k in A.PARITY_KEYS}
    m = dict.fromkeys(A.PARITY_KEYS, 0.0)
    assert (
        A.judge_parity(m, "fp32", bf)["ok"]
        and A.judge_parity({**m, "grad_rel_l2_global": 2e-3}, "fp32", bf)["ok"] is False
    )
    assert A.judge_parity({**m, "grad_rel_l2_global": 0.5}, "bf16", bf)["ok"]
    assert A.judge_parity({**m, "route_flip_frac": None}, "fp32", bf)["ok"]  # routes not observable under compile
    base = {"status": "ok", "precision": "fp32", "loss": "ignore_index", "compile": None, "exec": {}, "parity": None}
    assert A.eligible(base) and not A.eligible({**base, "precision": "bf16"})
    assert not A.eligible({**base, "status": "oom"}) and A.eligible({**base, "loss": "chunked", "parity": {"ok": True}})


def test_registry_is_consistent_and_every_config_is_valid():
    from infra.modal import a0_deep as A

    names = [a.name for a in A.ARMS]
    assert len(names) == len(set(names)) and A.ARMS[0].name == A.BASELINE and A.ARMS[0].parity
    for a in A.ARMS:
        assert a.precision in A.PRECISIONS and a.optimizer in ("single", "foreach", "fused")
        assert a.loss in ("ignore_index", "chunked") and a.kind in A.RESERVE_S and a.kind in A.ARM_CAP_S
        A.cfg_for(a)  # FoundationConfig validates
    scaling = {(a.size, a.precision, a.optimizer, a.loss) for a in A.ARMS if a.group == "scaling"}
    assert scaling == {(s, *r) for s in A.SIZES if s != "d256" for r in A.SCALING_RECIPES}
    assert {a.compile for a in A.ARMS} == {None, "default", "max-autotune-no-cudagraphs"}
    assert {a.precision for a in A.ARMS} == set(A.PRECISIONS)


def test_f1_size_is_the_canonical_5575944_parameters():
    pytest.importorskip("torch")
    from infra.modal import a0_deep as A

    _, obj = A.build(A.ARMS[0], "cpu")
    assert sum(p.numel() for p in obj.parameters()) == 5_575_944


def test_tiny_cpu_run_emits_the_schema_and_decides():
    pytest.importorskip("torch")
    from infra.modal import a0_deep as A

    arms = (A.BASELINE, "F1/fp32/fused-adamw+chunked-ce", "d256-L4/bf16/fast")
    rec = A.run("cpu", arms, time_budget_s=1e9, hard_deadline_s=1e9, **A.DRYRUN)
    assert rec["ok"] and rec["schema"] == A.SCHEMA and not rec["skipped"]
    rows = {r["arm"]: r for r in rec["arms"]}
    assert all(r["status"] == "ok" for r in rows.values()), rows
    base = rows[A.BASELINE]
    assert base["parity"]["ok"] and all(v == 0.0 for v in base["parity"]["metrics"].values())
    assert rows["F1/fp32/fused-adamw+chunked-ce"]["parity"]["ok"]  # exact chunked CE: FP32-class parity
    for r in rows.values():
        assert r["tokens_per_s"] > 0 and r["flops_per_token"] > 0 and r["usd_per_1b_tokens"]["container"] > 0
    assert base["profile"]["categories"] and base["profile"]["top_kernels"]
    s = rec["summary"]
    assert s["baseline"]["arm"] == A.BASELINE and s["best_f1_eligible"] is not None
    assert "d256-L4" in s["scaling"]["bf16/fused/chunked"]


def test_cpu_dryrun_file_is_labelled_not_a100_evidence():
    if not DRYRUN.exists():
        pytest.skip("dry run not generated")
    d = json.loads(DRYRUN.read_text())
    assert "NOT A100 evidence" in d["label"] and d["record"]["device"] == "cpu"
    assert d["record"]["schema"] == "a0-deep/1" and d["record"]["ok"]
