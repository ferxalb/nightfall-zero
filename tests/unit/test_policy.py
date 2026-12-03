"""OPT-05 execution policy (torch-free). Synthetic calibration dicts are test fixtures, not measurements."""

import json
from pathlib import Path

import pytest

from rina.architecture.config import EXECUTION_FIELDS, FoundationConfig
from rina.architecture.policy import (
    CALIBRATION_SCHEMA,
    CANONICAL_EXECUTION,
    calibration_from_sweep,
    normalize,
    select_execution,
)

FAST = {"expert_backend": "grouped", "temporal_backend": "chunk_wy", "loss_impl": "ignore_index"}
MID = {"temporal_backend": "chunk_wy", "loss_impl": "ignore_index"}
SWEEP = Path(__file__).resolve().parents[2] / "research" / "foundation" / "gpu" / "gpu_fp32_sweep.json"


def cal(rows, validated=(FAST, MID), device="dev", precision="fp32 (TF32 off)"):
    return {
        "schema": CALIBRATION_SCHEMA,
        "device": device,
        "precision": precision,
        "validated": [{"execution": v, "parity_evidence": "x.json"} for v in validated],
        "rows": [
            {"execution": e, "batch": b, "seq": 512, "step_ms_repeats": list(r), "peak_bytes": 1 << 30}
            for e, b, r in rows
        ],
    }


C = {}  # canonical


def test_canonical_execution_equals_the_config_defaults():
    d = FoundationConfig().to_dict()
    assert {k: d[k] for k in EXECUTION_FIELDS} == {k: v for k, v in CANONICAL_EXECUTION.items() if k != "loss_impl"}
    assert CANONICAL_EXECUTION["loss_impl"] == "reference"


def test_explicit_override_wins_and_no_calibration_is_canonical():
    d = select_execution(16, 512, cal([(C, 16, (10, 11)), (FAST, 16, (5, 5.1))]), explicit={"chunk_size": 128})
    assert d.source == "explicit" and d.execution == normalize({"chunk_size": 128})
    assert select_execution(16, 512).execution == CANONICAL_EXECUTION
    with pytest.raises(ValueError):
        normalize({"width": 512})  # architecture is never an execution choice


def test_choice_requires_winning_every_repeat_pairing_beyond_min_gain():
    rows = [(C, 16, (10.0, 10.2, 10.1)), (FAST, 16, (6.0, 6.1, 6.2)), (MID, 16, (9.5, 9.9, 9.7))]
    d = select_execution(16, 512, cal(rows))
    assert d.source == "calibration" and d.execution == normalize(FAST)
    overlap = [(C, 16, (10.0, 10.4)), (FAST, 16, (9.7, 10.1))]  # median faster, but within uncertainty
    assert select_execution(16, 512, cal(overlap)).source == "canonical"


def test_unvalidated_execution_is_never_chosen_and_device_or_precision_mismatch_falls_back():
    rows = [(C, 16, (10.0, 10.1)), (FAST, 16, (5.0, 5.1))]
    assert select_execution(16, 512, cal(rows, validated=())).source == "canonical"
    assert select_execution(16, 512, cal(rows), device_name="other").source == "canonical"
    assert select_execution(16, 512, cal(rows, precision="bf16")).source == "canonical"


def test_between_neighbours_one_execution_must_pass_both_and_no_extrapolation():
    rows = [
        (C, 16, (10.0, 10.1)),
        (FAST, 16, (5.0, 5.1)),
        (MID, 16, (8.0, 8.1)),
        (C, 64, (30.0, 30.1)),
        (FAST, 64, (31.0, 31.5)),  # grouped loses at 64
        (MID, 64, (25.0, 25.2)),
    ]
    c = cal(rows)
    assert select_execution(16, 512, c).execution == normalize(FAST)
    assert select_execution(64, 512, c).execution == normalize(MID)
    assert select_execution(32, 512, c).execution == normalize(MID)  # the only one passing at both neighbours
    assert select_execution(8, 512, c).source == "canonical" and select_execution(128, 512, c).source == "canonical"
    assert select_execution(16, 1024, c).source == "canonical"  # unmeasured sequence length


def test_memory_budget_scales_the_measured_peak():
    rows = [(C, 16, (10.0, 10.1)), (FAST, 16, (5.0, 5.1))]
    assert select_execution(16, 512, cal(rows), memory_budget_bytes=2 << 30).source == "calibration"
    assert select_execution(16, 512, cal(rows), memory_budget_bytes=1 << 29).source == "canonical"


def test_calibration_validation():
    bad = cal([(C, 16, (10.0,))])
    with pytest.raises(ValueError):
        select_execution(16, 512, bad)
    bad = cal([(C, 16, (10.0, 11.0))])
    bad["validated"][0]["parity_evidence"] = ""
    with pytest.raises(ValueError):
        select_execution(16, 512, bad)


@pytest.mark.skipif(not SWEEP.exists(), reason="recorded A100 sweep not present")
def test_rule_on_the_recorded_a100_sweep_finds_the_crossover_without_a_threshold():
    """Derived from the measured OPT-01..04 sweep (min/max of 10 iterations as the uncertainty proxy)."""
    c = calibration_from_sweep(json.loads(SWEEP.read_text()), {"optimized": "gpu/gpu_opt_parity.json"})
    pick = {b: select_execution(b, 512, c, device_name="NVIDIA A100-SXM4-80GB") for b in (8, 16, 32, 64, 128, 256)}
    assert all(pick[b].execution["expert_backend"] == "grouped" for b in (8, 16, 32))
    assert all(pick[b].source == "canonical" for b in (64, 128, 256))
