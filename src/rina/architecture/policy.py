"""Reversible execution-backend selection (OPT-05). Torch-free; NOT a default and not wired into anything.

A run may ask, once, before its first step, which parity-validated way of computing the SAME function is fastest
for its static workload (batch, sequence length) on its device. The answer comes from a measured calibration
file (the A100 execution matrix), never from profiling during training, never from routing, and it only chooses
among :data:`rina.architecture.config.EXECUTION_FIELDS` values (plus the loss implementation). Explicit overrides
always win. With no usable calibration the canonical execution is returned.

Decision rule (no hard-coded batch threshold):
  * only executions listed in the calibration's ``validated`` set (A100 parity evidence) are eligible;
  * at a measured batch, a candidate replaces the canonical execution only if it is faster in EVERY pairing of
    repeated measurements by more than ``min_gain``: min(canonical repeats) / max(candidate repeats) > 1 + min_gain;
    among such candidates the largest median speedup wins;
  * between two measured batches, both neighbours must pick the same execution, else canonical (no interpolation
    of a crossover); outside the measured range, canonical (no extrapolation);
  * a memory budget, if given, must cover the candidate's measured peak scaled linearly to the requested batch.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

CALIBRATION_SCHEMA = "rina.exec_calibration/1"
CANONICAL_EXECUTION = {
    "expert_backend": "loop",
    "temporal_backend": "chunk",
    "chunk_size": 64,
    "grouped_select": "onehot",
    "grouped_layout": "v1",
    "grouped_blocks_per_expert": 8,
    "loss_impl": "reference",
}
DEFAULT_MIN_GAIN = 0.03


def normalize(execution: dict) -> dict:
    """Fill unspecified execution fields with the canonical values (so equal executions compare equal)."""
    unknown = set(execution) - set(CANONICAL_EXECUTION)
    if unknown:
        raise ValueError(f"not execution fields: {sorted(unknown)}")
    return {**CANONICAL_EXECUTION, **execution}


def _key(execution: dict) -> tuple:
    return tuple(sorted(normalize(execution).items()))


@dataclass(frozen=True)
class Decision:
    execution: dict
    source: str  # "explicit" | "calibration" | "canonical"
    reason: str
    evidence: dict = field(default_factory=dict)

    def config_overrides(self) -> dict:
        """FoundationConfig fields (everything but the loss implementation)."""
        return {k: v for k, v in self.execution.items() if k != "loss_impl"}


def load_calibration(path: str | Path) -> dict:
    cal = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_calibration(cal)
    return cal


def validate_calibration(cal: dict) -> None:
    if cal.get("schema") != CALIBRATION_SCHEMA:
        raise ValueError(f"calibration schema must be {CALIBRATION_SCHEMA}")
    for k in ("device", "precision", "validated", "rows"):
        if k not in cal:
            raise ValueError(f"calibration lacks {k!r}")
    for v in cal["validated"]:
        normalize(v["execution"])
        if not str(v.get("parity_evidence", "")).strip():
            raise ValueError("every validated execution needs parity evidence")
    for r in cal["rows"]:
        normalize(r["execution"])
        if len(r["step_ms_repeats"]) < 2 or min(r["step_ms_repeats"]) <= 0:
            raise ValueError("each calibration row needs >= 2 positive repeated measurements")


def _median(xs: list) -> float:
    return float(statistics.median(xs))


def _passing_at(rows: list, batch: int, eligible: set, min_gain: float, memory_budget_bytes, want_batch: int):
    """{execution key: median speedup} of eligible executions that beat canonical beyond uncertainty at ``batch``,
    plus the evidence table. None instead of the dict if canonical was not measured there."""
    at = [r for r in rows if r["batch"] == batch]
    canon = [r for r in at if _key(r["execution"]) == _key(CANONICAL_EXECUTION)]
    if not canon:
        return None, {"error": f"no canonical measurement at batch {batch}"}
    base = canon[0]["step_ms_repeats"]
    passing, table = {}, {}
    for r in at:
        k = _key(r["execution"])
        if k == _key(CANONICAL_EXECUTION) or k not in eligible:
            continue
        rep = r["step_ms_repeats"]
        lo = min(base) / max(rep)
        med = _median(base) / _median(rep)
        fits = memory_budget_bytes is None or (
            r.get("peak_bytes") is not None and r["peak_bytes"] * want_batch / batch <= memory_budget_bytes
        )
        table[json.dumps(dict(k), sort_keys=True)] = {
            "speedup_conservative": lo,
            "speedup_median": med,
            "fits_memory": fits,
        }
        if lo > 1.0 + min_gain and fits:
            passing[k] = med
    return passing, table


def select_execution(
    batch: int,
    seq: int,
    calibration: dict | None = None,
    device_name: str | None = None,
    explicit: dict | None = None,
    min_gain: float = DEFAULT_MIN_GAIN,
    memory_budget_bytes: int | None = None,
) -> Decision:
    """Static, once-per-run choice. See the module docstring for the rule."""
    if explicit is not None:
        return Decision(normalize(explicit), "explicit", "explicit override")
    canonical = dict(CANONICAL_EXECUTION)
    if calibration is None:
        return Decision(canonical, "canonical", "no calibration")
    validate_calibration(calibration)
    if device_name is not None and device_name != calibration["device"]:
        return Decision(canonical, "canonical", f"device {device_name!r} != calibrated {calibration['device']!r}")
    if calibration["precision"] != "fp32 (TF32 off)":
        return Decision(canonical, "canonical", "calibration precision is not FP32 with TF32 off")
    rows = [r for r in calibration["rows"] if r["seq"] == seq]
    batches = sorted({r["batch"] for r in rows})
    if not batches or batch < batches[0] or batch > batches[-1]:
        return Decision(canonical, "canonical", f"batch {batch} x seq {seq} outside the measured range")
    eligible = {_key(v["execution"]) for v in calibration["validated"]}
    lo_b = max(b for b in batches if b <= batch)
    hi_b = min(b for b in batches if b >= batch)
    sets, evidence = [], {}
    for b in sorted({lo_b, hi_b}):
        passing, table = _passing_at(rows, b, eligible, min_gain, memory_budget_bytes, batch)
        evidence[f"batch_{b}"] = table
        if passing is None:
            return Decision(canonical, "canonical", table["error"], evidence)
        sets.append(passing)
    common = set(sets[0]).intersection(*sets[1:])
    if not common:
        why = "canonical execution not beaten beyond uncertainty"
        if len(sets) == 2 and sets[0] and sets[1]:
            why = f"no single execution beats canonical at both measured neighbours {lo_b} and {hi_b}"
        return Decision(canonical, "canonical", why, evidence)
    best = max(sorted(common), key=lambda k: min(s[k] for s in sets))  # worst-neighbour median speedup
    return Decision(normalize(dict(best)), "calibration", f"measured at batch {sorted({lo_b, hi_b})}", evidence)


def calibration_from_sweep(sweep: dict, validated: dict) -> dict:
    """Adapter for the OPT-01..04 sweep record (gpu_fp32_sweep.json), which has no repeated measurements: the
    per-iteration min and max of fwd+bwd stand in for two 'repeats' (a weaker uncertainty proxy). ``validated``:
    {variant name: parity evidence path}. For illustration of the rule only."""
    res = sweep["result"] if "result" in sweep else sweep
    rows = []
    for r in res["rows"]:
        ex = {"expert_backend": r["expert_backend"], "temporal_backend": r["temporal_backend"]}
        ex.update(chunk_size=r["chunk_size"], loss_impl=r["loss_impl"])
        fb = r["forward_backward_ms"]
        rows.append(
            {
                "variant": r["variant"],
                "execution": ex,
                "batch": r["batch"],
                "seq": r["seq"],
                "step_ms_repeats": [fb["min"], fb["max"]],
                "peak_bytes": r.get("peak_alloc_bytes_all_phases"),
            }
        )
    by_variant = {r["variant"]: r["execution"] for r in rows}
    return {
        "schema": CALIBRATION_SCHEMA,
        "device": res["device"],
        "precision": res["precision"],
        "validated": [
            {"execution": dict(by_variant[v], chunk_size=c), "parity_evidence": ev}
            for v, ev in validated.items()
            if v in by_variant
            for c in sorted({r["execution"]["chunk_size"] for r in rows})
        ],
        "rows": rows,
    }
