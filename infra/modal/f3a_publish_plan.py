"""Plan for publishing the verified F3-A checkpoints to the private HF model repo. No cloud SDK imported."""

from __future__ import annotations

from infra.modal.plan import JobPlan

REPO = "ferxalb/nightfall-zero-checkpoints"
TAG = "f3a-20261210"
PLAN = JobPlan(
    name="f3a-cpu-publish-checkpoints-hf",
    kind="cpu",
    gpu=None,
    gpu_count=0,
    cpu_cores=2.0,
    memory_gib=4.0,
    est_duration_s=240,
    timeout_s=900,
    max_retries=0,
    est_extra_infra_usd=0.0,
    est_storage_gib=0.0,
    termination="provider timeout 900 s; CPU only; append-only commit to the private model repo; never overwrites",
)
