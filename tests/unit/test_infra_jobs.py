from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest
from infra.modal import checks
from infra.modal.jobs import JOBS
from infra.modal.plan import GPU_ID_A100_80GB, require_authorization


def test_registered_jobs_each_valid_bounded_and_gpu_only_where_needed():
    assert set(JOBS) == {
        "cpu_env_verify",
        "cpu_test_suite",
        "volume_integrity",
        "gpu_hardware",
        "gpu_bf16",
        "gpu_cell_fwd_bwd",
        "gpu_foundation_parity",
        "gpu_bf16_calibration",
        "gpu_bf16_acceptance",
        "gpu_fp32_profile",
        "gpu_fp32_optimizer_step",
        "gpu_opt_parity",
        "gpu_fp32_sweep",
        "gpu_opt05_parity",
        "gpu_exec_matrix",
        "gpu_train_step",
        "gpu_f2_acceptance",
        "gpu_growth_integrity",
        "gpu_f5_profile",
        "gpu_a0_deep",
    }
    for key, plan in JOBS.items():
        plan.validate()
        assert plan.max_retries == 0 and plan.timeout_s <= 900, key
        assert plan.kind == ("gpu" if key.startswith("gpu_") else "cpu"), key
        assert (plan.gpu == GPU_ID_A100_80GB) == (plan.kind == "gpu")
        assert plan.worst_case_usd() < 2.0, key


def test_plan_digests_are_unique_and_authorization_is_per_plan(tmp_path):
    assert len({p.digest() for p in JOBS.values()}) == len(JOBS)
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"plan_sha256": JOBS["gpu_bf16"].digest(), "approver": "owner"}))
    require_authorization(JOBS["gpu_bf16"], f)
    with pytest.raises(PermissionError):
        require_authorization(JOBS["gpu_hardware"], f)  # approval of one job does not cover another


def test_volume_roundtrip_detects_corruption(tmp_path):
    w = checks.volume_roundtrip(tmp_path, "r1")
    assert checks.volume_verify(tmp_path, "r1", w["sha256"])["match"]
    Path(w["path"]).write_bytes(b"x")
    assert not checks.volume_verify(tmp_path, "r1", w["sha256"])["match"]
    assert not checks.volume_verify(tmp_path, "missing", w["sha256"])["exists"]


def test_modal_image_is_lock_governed_and_app_imports():
    pytest.importorskip("modal")
    import infra.modal.app as app_mod  # defining the app launches nothing

    assert app_mod.app.name == "nightfall-zero"
    src = Path(app_mod.__file__).read_text()
    assert "uv_sync" in src and "frozen=True" in src and "pip_install(" not in src


def test_lock_declares_torch_for_linux_x86_64_wheels():
    lock = tomllib.loads(Path("uv.lock").read_text())
    torch = next(p for p in lock["package"] if p["name"] == "torch")
    assert any("manylinux_2_28_x86_64" in w["url"] and "cp311" in w["url"] for w in torch["wheels"])
    assert not any(
        "macosx" in w["url"] and "x86_64" in w["url"] for w in torch["wheels"]
    )  # documents the dev-Mac limit
    assert all(w["hash"].startswith("sha256:") for w in torch["wheels"])


def test_image_ships_every_file_the_neural_suite_reads():
    src = (Path(__file__).resolve().parents[2] / "infra" / "modal" / "app.py").read_text()
    for needed in ("uv.lock", "configs/models/foundation.yaml", "research/foundation/accounting.py",
                   "research/foundation/init_report.py"):
        assert needed in checks.SOURCE_FILES, needed
    assert "for resource in checks.SOURCE_FILES:" in src


def test_app_module_imports_inside_the_container_layout(monkeypatch):
    """Regression (first Modal run, 2026-12-01): the container imports this file as /root/app.py, where
    Path(__file__).parents[2] raised IndexError. It must import without any repo-relative path."""
    modal = pytest.importorskip("modal")
    monkeypatch.setattr(modal, "is_local", lambda: False)
    src = (Path(__file__).resolve().parents[2] / "infra" / "modal" / "app.py").read_text()
    ns = {"__file__": "/root/app.py", "__name__": "app_in_container"}
    exec(compile(src, "/root/app.py", "exec"), ns)  # noqa: S102
    assert ns["app"].name == "nightfall-zero"


def test_remote_results_are_plain_builtin_types():
    """Regression (2026-12-02): a str subclass from torch made a completed job's result unreadable locally."""

    class Version(str):  # stands in for torch.torch_version.TorchVersion
        pass

    out = checks.plain({"torch": Version("2.15.0+cu132"), "n": [1, 2.5, True, None], "d": {"v": Version("x")}})
    assert type(out["torch"]) is str and type(out["d"]["v"]) is str
    assert out == {"torch": "2.15.0+cu132", "n": [1, 2.5, True, None], "d": {"v": "x"}}


def test_every_remote_job_returns_through_plain():
    import re

    src = (Path(__file__).resolve().parents[2] / "infra" / "modal" / "app.py").read_text()
    bodies = re.findall(r"@_fn\(.*?\)\ndef (\w+_remote)\(.*?\n(?=\n\n|\Z)", src, flags=re.S)
    assert len(bodies) >= 9
    for name in (
        "cpu_env_verify_remote",
        "cpu_test_suite_remote",
        "gpu_hardware_remote",
        "gpu_foundation_parity_remote",
    ):
        block = src[src.index(f"def {name}") :].split("\n\n\n")[0]
        assert "checks.plain(" in block, name


def test_source_digest_is_deterministic_and_sensitive(tmp_path):
    for rel, text in (("src/a.py", "x"), ("tests/t.py", "y"), ("infra/i.py", "z")):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    for rel in checks.SOURCE_FILES:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(rel)
    d1 = checks.source_digest(tmp_path)
    (tmp_path / "src" / "__pycache__").mkdir()
    (tmp_path / "src" / "__pycache__" / "a.pyc").write_bytes(b"junk")  # ignored
    assert checks.source_digest(tmp_path) == d1
    (tmp_path / "src" / "a.py").write_text("changed")
    assert checks.source_digest(tmp_path)["sha256"] != d1["sha256"]
    assert d1["files"] == 3 + len(checks.SOURCE_FILES)


def test_image_file_set_matches_source_digest_scope():
    src = (Path(__file__).resolve().parents[2] / "infra" / "modal" / "app.py").read_text()
    assert "for resource in checks.SOURCE_FILES:" in src
    assert 'image.add_local_file(_REPO / resource, f"/repo/{resource}")' in src
    assert "for directory in (*checks.SOURCE_DIRS, *checks.EVIDENCE_DIRS):" in src
    assert 'image.add_local_dir(_REPO / directory, f"/repo/{directory}", ignore=checks.source_ignored)' in src
    assert "include_source=False" in src
    assert '.add_local_python_source(' not in src



def test_gpu_jobs_verify_the_source_tree_remotely_and_return_json():
    src = (Path(__file__).resolve().parents[2] / "infra" / "modal" / "app.py").read_text()
    for name in ("gpu_hardware", "gpu_foundation_parity", "gpu_bf16_calibration", "gpu_bf16_acceptance"):
        block = src[src.index(f"def {name}_remote") :].split("\n\n\n")[0]
        assert "checks.verify_source(" in block and "checks.plain(" in block, name
    assert "RESULT_JSON_BEGIN" in src


def test_verify_source_rejects_a_different_tree(tmp_path):
    for rel in checks.SOURCE_FILES:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(rel)
    for d in checks.SOURCE_DIRS:
        (tmp_path / d).mkdir(exist_ok=True)
        (tmp_path / d / "m.py").write_text(d)
    ok = checks.verify_source(tmp_path, None)
    assert checks.verify_source(tmp_path, ok["sha256"]) == ok
    with pytest.raises(RuntimeError):
        checks.verify_source(tmp_path, "0" * 64)


def test_profile_job_constructs_no_optimizer_and_optimizer_job_is_separate():
    src = Path(checks.__file__).read_text()
    prof = src[src.index("def fp32_profile") : src.index("def fp32_optimizer_step_profile")]
    helpers = src[src.index("class _Timer") : src.index("def fp32_profile")]
    assert "optim" not in (prof + helpers).replace("optimizer", "")  # no torch.optim anywhere in the profile path
    assert 'optimizer": None' in prof
    assert "AdamW" in src[src.index("def fp32_optimizer_step_profile") :]
    assert JOBS["gpu_fp32_profile"].digest() != JOBS["gpu_fp32_optimizer_step"].digest()


def test_optimization_jobs_bind_source_and_construct_no_optimizer():
    app_src = (Path(__file__).resolve().parents[2] / "infra" / "modal" / "app.py").read_text()
    for name in ("gpu_opt_parity", "gpu_fp32_sweep"):
        block = app_src[app_src.index(f"def {name}_remote") :].split("\n\n\n")[0]
        assert "checks.verify_source(" in block and "checks.plain(" in block, name
        assert f'"{name}": {name}_remote' in app_src
        plan = JOBS[name]
        assert plan.gpu == GPU_ID_A100_80GB and plan.max_retries == 0 and "no optimizer" in plan.termination.lower()
    src = Path(checks.__file__).read_text()
    milestone = src[src.index("# Optimization milestone (OPT-01..04)") :]
    assert "optim" not in milestone.replace("optimizer", "").replace("optimized", "")  # no torch.optim at all
    assert '"optimizer": None' in milestone


def test_opt05_jobs_bind_source_and_only_the_train_step_job_builds_an_optimizer():
    app_src = (Path(__file__).resolve().parents[2] / "infra" / "modal" / "app.py").read_text()
    for name in ("gpu_opt05_parity", "gpu_exec_matrix", "gpu_train_step"):
        block = app_src[app_src.index(f"def {name}_remote") :].split("\n\n\n")[0]
        assert "checks.verify_source(" in block and "checks.plain(" in block, name
        assert f'"{name}": {name}_remote' in app_src
        plan = JOBS[name]
        assert plan.gpu == GPU_ID_A100_80GB and plan.max_retries == 0 and plan.timeout_s <= 900
    assert "no optimizer" in JOBS["gpu_opt05_parity"].termination.lower()
    assert "no optimizer" in JOBS["gpu_exec_matrix"].termination.lower()
    assert JOBS["gpu_train_step"].termination.startswith("SEPARATE authorization")
    from infra.modal import opt05

    src = Path(opt05.__file__).read_text()
    no_opt = src[: src.index("# ---- full optimizer step (SEPARATE job")]
    assert "optim" not in no_opt.replace("optimizer", "").replace("optimized", "")  # parity + matrix: none
    assert '"optimizer": None' in no_opt
    assert "AdamW" in src[src.index("# ---- full optimizer step (SEPARATE job") :] or "build(" in src


def test_neural_suite_requires_the_opt05_modules():
    for mod in ("test_opt05_dispatch", "test_train_step", "test_opt05_jobs"):
        assert mod in checks.NEURAL_MODULES and checks.MIN_EXECUTED[mod] > 0


def test_recovery_packages_review_sources_template_and_recorded_sweep():
    assert "scripts" in checks.SOURCE_DIRS
    assert "research/foundation/gpu/gpu_fp32_sweep.json" in checks.SOURCE_FILES
    assert "research/foundation/bf16_thresholds.json" in checks.SOURCE_FILES
    root = Path(__file__).resolve().parents[2]
    assert (root / "scripts/f2_review_packet.html").is_file()
    src = (root / "infra/modal/app.py").read_text()
    assert "for directory in (*checks.SOURCE_DIRS, *checks.EVIDENCE_DIRS):" in src
    assert '.add_local_python_source("rina"' not in src


def test_remote_preflight_collects_full_suite_before_execution():
    import inspect

    src = inspect.getsource(checks.remote_preflight)
    assert '"--collect-only"' in src and '"tests"' in src
    assert "scripts.f2_review" in src and "scripts/f2_review_packet.html" in src
    suite = inspect.getsource(checks.neural_suite)
    assert suite.index("verify_source(") < suite.index("remote_preflight(") < suite.index("proc =")


# ---- F4-02 CPU-suite fix (2026-12-04): evidence in the image, numpy declared, history-only tests declared -------------
ROOT = Path(__file__).resolve().parents[2]


def test_image_ships_the_committed_evidence_the_suite_reads():
    for rel in (
        "research/f3b/frames/python-peps-02d07ca.json",
        "research/f3b/license-evidence/texts",
        "research/f3a/results/f1-s20261210/status.json",
        "research/f3/corpus-20261203/admission/signed",
    ):
        assert (ROOT / rel).exists() and any(rel == d or rel.startswith(d + "/") for d in checks.EVIDENCE_DIRS), rel
    assert all((ROOT / d).is_dir() and any((ROOT / d).rglob("*.*")) for d in checks.EVIDENCE_DIRS)
    assert not set(checks.EVIDENCE_DIRS) & set(checks.SOURCE_DIRS)
    manifest = checks.source_manifest(ROOT)
    assert any(k.startswith("research/f3a/results/") for k in manifest) and "research/f3b/frames/python-peps-02d07ca.json" in manifest


def test_source_digest_covers_the_evidence_dirs(tmp_path):
    for d in (*checks.SOURCE_DIRS, *checks.EVIDENCE_DIRS):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
        (tmp_path / d / "m.json").write_text(d)
    for rel in checks.SOURCE_FILES:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(rel)
    d1 = checks.source_digest(tmp_path)
    (tmp_path / checks.EVIDENCE_DIRS[0] / "m.json").write_text("changed")
    assert checks.source_digest(tmp_path)["sha256"] != d1["sha256"]
    assert d1["files"] == len(checks.SOURCE_FILES) + len(checks.SOURCE_DIRS) + len(checks.EVIDENCE_DIRS)


def test_numpy_is_declared_locked_and_installed_in_the_image():
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert 'scale = ["numpy' in pyproject
    assert 'name = "numpy"' in (ROOT / "uv.lock").read_text()
    assert '"scale"' in (ROOT / "infra/modal/app.py").read_text()


def test_only_declared_environment_skips_are_tolerated_and_they_are_reported():
    import inspect

    assert set(checks.ENVIRONMENT_SKIPS) == {"test_h1_history"} and (ROOT / "tests/unit/test_h1_history.py").exists()
    suite = inspect.getsource(checks.neural_suite)
    assert "ENVIRONMENT_SKIPS" in suite and '"environment_skips"' in suite and "unexpected" in suite
    xml = '<testsuite><testcase classname="tests.unit.test_h1_history" name="t[h1b]"><skipped message="git"/></testcase><testcase classname="tests.unit.test_other" name="o"><skipped message="x"/></testcase></testsuite>'
    sm = checks.summarize_junit(xml)
    unexpected = [x for x in sm["skipped"] if x.split("::")[0] not in checks.ENVIRONMENT_SKIPS]
    assert unexpected == ["test_other::o"]
