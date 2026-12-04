"""F4-02 GPU plan and F4-01 checkpoint-publication plan: cost bounds, authorization binding, append-only and no-GPU guarantees (no cloud, no torch)."""

import copy
import json
import re
from decimal import Decimal
from pathlib import Path

import pytest
from infra.modal import f4_01_publish_plan as pub
from infra.modal import f4_02_plan as plan
from infra.modal.f3b1_plan import recorded_f3a

ROOT = Path(__file__).resolve().parents[2]
SRC = lambda rel: (ROOT / rel).read_text(encoding="utf-8")  # noqa: E731


def signed(tmp_path, seed=20261210, **over):
    f3a = recorded_f3a(ROOT)
    a = {
        "action": plan.ACTION, "owner": plan.OWNER, "approver": "test-only", "signed_on": "2000-01-01", "tag": "t", "spend_limit_usd": str(plan.LIMIT_USD),
        "cumulative_limit_usd": str(plan.CUMULATIVE_LIMIT_USD), "prior_spend_usd_with_margin": "2.50", "plans": {str(s): p.digest() for s, p in plan.PLANS.items()},
        "thresholds_digest": plan.thresholds_digest(), "f3a_checkpoint_sha256": {str(s): f3a[f"f1-s{s}"]["checkpoint_sha256"] for s in plan.SEEDS},
        "execution_sources": plan.execution_sources(ROOT),
    }  # fmt: skip
    a.update(over)
    f = tmp_path / "a.json"
    f.write_text(json.dumps(a))
    return f


# ------------------------------------------------------------------ F4-02 GPU plan
def test_budget_fits_the_limits_and_gpu_plans_are_exact():
    r = plan.budget_report()
    assert (
        Decimal(str(r["worst_case_total_usd"])) <= plan.LIMIT_USD
        and r["expected_total_usd"] < r["worst_case_total_usd"]
    )
    assert (
        plan.PRIOR_SPEND_BASIS_USD + Decimal("0.20") + Decimal(str(r["worst_case_total_usd"]))
        <= plan.CUMULATIVE_LIMIT_USD
    )  # margin for delayed billing
    assert set(plan.PLANS) == set(plan.SEEDS) == {20261210, 20261211, 20261212}
    for p in plan.PLANS.values():
        p.validate()
        assert (
            p.kind == "gpu"
            and p.gpu == "A100-80GB"
            and p.gpu_count == 1
            and p.max_retries == 0
            and p.est_duration_s < p.timeout_s
        )


def test_prior_spend_basis_matches_the_billing_record():
    billing = json.loads(SRC("research/f4/results/billing.json"))
    total = sum(Decimal(str(r["cost"])) for r in billing)
    assert plan.PRIOR_SPEND_BASIS_USD >= total.quantize(Decimal("0.01"), rounding="ROUND_DOWN") - Decimal("0.01")


def test_authorization_is_refused_unless_every_binding_matches(tmp_path):
    assert plan.require_approval(signed(tmp_path), 20261210, ROOT)["approver"] == "test-only"
    bad = {
        "approver": "", "signed_on": "", "action": "other", "owner": "someone", "thresholds_digest": "0" * 64, "spend_limit_usd": "9.00", "cumulative_limit_usd": "9.00",
        "prior_spend_usd_with_margin": "5.90", "execution_sources": {"src/rina/training/f4_02.py": "0" * 64},
    }  # fmt: skip
    for key, value in bad.items():
        with pytest.raises(PermissionError):
            plan.require_approval(signed(tmp_path, **{key: value}), 20261210, ROOT)
    with pytest.raises(PermissionError):  # the plan digest of ANOTHER seed
        plan.require_approval(signed(tmp_path, plans={"20261210": plan.PLANS[20261211].digest()}), 20261210, ROOT)
    with pytest.raises(PermissionError):  # F3-A checkpoint record differs
        plan.require_approval(signed(tmp_path, f3a_checkpoint_sha256={"20261210": "0" * 64}), 20261210, ROOT)
    with pytest.raises(PermissionError):  # prior spend below what was billed
        plan.require_approval(signed(tmp_path, prior_spend_usd_with_margin="1.00"), 20261210, ROOT)


def test_every_bound_source_exists_and_the_reference_results_are_bound():
    srcs = plan.execution_sources(ROOT)
    assert all(len(v) == 64 for v in srcs.values()) and set(plan.F4_01_REFERENCES) <= set(srcs)
    assert "src/rina/training/f4_02_criteria.py" in srcs and "infra/modal/f4_02.py" in srcs


def test_committed_drafts_are_unsigned_and_current():
    for name in ("research/f4/f4-02-authorization.draft.json", "research/f4/f4-01-publish-authorization.draft.json"):
        d = json.loads(SRC(name))
        assert d["approver"] == "" and d["signed_on"] == ""  # only the owner signs
    d2 = json.loads(SRC("research/f4/f4-02-authorization.draft.json"))
    assert (
        d2["execution_sources"] == plan.execution_sources(ROOT) and d2["thresholds_digest"] == plan.thresholds_digest()
    )
    assert d2["plans"] == {str(s): p.digest() for s, p in plan.PLANS.items()}
    with pytest.raises(PermissionError):
        plan.require_approval(ROOT / "research/f4/f4-02-authorization.draft.json", 20261210, ROOT)
    d1 = json.loads(SRC("research/f4/f4-01-publish-authorization.draft.json"))
    assert (
        d1["manifest_sha256"] == pub.manifest_digest(ROOT)
        and d1["plan_sha256"] == pub.PLAN.digest()
        and d1["execution_sources"] == pub.execution_sources(ROOT)
    )
    with pytest.raises(PermissionError):
        pub.require_approval(ROOT / "research/f4/f4-01-publish-authorization.draft.json", ROOT)


def test_gpu_job_never_launches_by_import_and_is_locked_down():
    src = SRC("infra/modal/f4_02.py")
    assert (
        "block_network=True" in src
        and "retries=0" in src
        and "GPU_ID_A100_80GB" in src
        and "include_source=False" in src
    )
    assert (
        ".read_only()" in src
        and src.count("read_only()") == 3
        and "Volume.from_name(VOLUME, create_if_missing=True)" in src
    )
    assert src.index("require_approval(authorization, seed, _REPO)") < src.index(".remote(json.dumps(approval))")
    assert "unlink" not in src and "rmtree" not in src and "os.remove" not in src
    assert (
        "OUTPUT_PREFIX}-{approval['tag']}" in src.replace('"', "'").replace("f'", "'")
        or "OUTPUT_PREFIX}-{approval['tag']}" in src
    )
    assert "torch.backends.cuda.matmul.allow_tf32 = False" in src and "use_deterministic_algorithms(True)" in src
    assert "f4_02.run_seed" in src and "f4_01" not in src.replace("F4_01_REFERENCES", "").replace("f4-01-result", "")


def test_cpu_work_never_gets_a_gpu_in_the_f4_02_job_file():
    assert not re.search(r"gpu\s*=\s*(?!GPU_ID_A100_80GB)", SRC("infra/modal/f4_02.py"))


# ------------------------------------------------------------------ F4-01 checkpoint publication
def test_publication_is_cpu_only_bounded_and_covers_21_checkpoints():
    pub.PLAN.validate()
    assert pub.PLAN.kind == "cpu" and pub.PLAN.gpu is None and pub.PLAN.gpu_count == 0 and pub.PLAN.max_retries == 0
    assert pub.PLAN.worst_case_usd() < 0.10
    exp = pub.expected_checkpoints(ROOT)
    assert len(exp) == 21 and all(len(v["sha256"]) == 64 and v["bytes"] > 1_000_000 for v in exp.values())
    assert set(pub.protected_f3a(ROOT)) == {f"f3a-20261210/f1-s{s}/checkpoint.pt" for s in plan.SEEDS}


def test_publication_paths_are_new_unique_and_never_touch_f3a_or_the_readme():
    paths = [pub.repo_path(s, a, f) for s in pub.SEEDS for a in pub.ARMS for f in pub.ARM_FILES]
    paths += [f"{pub.TAG}/s{s}/{f}" for s in pub.SEEDS for f in pub.RUN_FILES] + [f"{pub.TAG}/README.md"]
    assert len(paths) == len(set(paths)) == 21 * 7 + 3 * 3 + 1 and all(p.startswith(pub.TAG + "/") for p in paths)
    assert not any(p.startswith("f3a-") or p == "README.md" for p in paths) and pub.TAG != "f3a-20261210"


def test_publication_job_is_append_only_and_verifies_hashes_before_and_after():
    src = SRC("infra/modal/f4_01_publish.py")
    assert (
        "CommitOperationAdd" in src
        and "CommitOperationDelete" not in src
        and "delete_" not in src
        and "force" not in src.lower().replace("never force", "")
    )
    assert (
        src.count("create_commit(") == 1
        and "create_tag(" in src
        and "list_repo_refs" in src
        and "already exists" in src
    )
    assert src.index("protected_before") < src.index("create_commit(") < src.index("protected_after")
    assert (
        'path_in_repo="README.md"' not in src
        and "read_only()" in src
        and "gpu" not in src.lower().replace("never a gpu", "")
    )
    assert src.index("require_approval(authorization, root)") < src.index("publish_remote.remote(")
    assert (
        "hub_lfs_sha256" in src
        and "all_ok" in src
        and "retries=0" in src
        and "huggingface-secret" in src
        and "print(" in src
        and "token" not in src.split("print(")[1]
    )


def test_publication_authorization_binds_manifest_plan_and_sources(tmp_path):
    a = {
        "action": pub.ACTION, "owner": plan.OWNER, "approver": "test-only", "signed_on": "2000-01-01", "repo": pub.REPO, "tag": pub.TAG, "plan_sha256": pub.PLAN.digest(),
        "manifest_sha256": pub.manifest_digest(ROOT), "execution_sources": pub.execution_sources(ROOT),
    }  # fmt: skip

    def write(**over):
        f = tmp_path / "p.json"
        f.write_text(json.dumps({**copy.deepcopy(a), **over}))
        return f

    assert pub.require_approval(write(), ROOT)["tag"] == pub.TAG
    for over in (
        {"approver": ""},
        {"tag": "f3a-20261210"},
        {"repo": "someone/else"},
        {"plan_sha256": "0" * 64},
        {"manifest_sha256": "0" * 64},
        {"execution_sources": {}},
    ):
        with pytest.raises(PermissionError):
            pub.require_approval(write(**over), ROOT)
