"""One effective optimizer step and checkpoint state for the Foundation (OPT-05 training readiness).

Nothing here reads data or decides to train. A future trainer passes microbatches that a packer built from a
snapshot loaded with ``rina.data.snapshots.load_snapshot`` (the only sanctioned read path); tests and the validation
jobs pass random-token test tensors.

Objective of one effective step over microbatches k = 1..K (fixed effective batch):

    CE  = Σ_k ce_sum_k / Σ_k count_k                (token mean over the WHOLE effective batch: exact under any
                                                     split, because each microbatch's mean is re-weighted by
                                                     count_k / Σ count)
    BAL = Σ_k (n_valid_k / Σ n_valid) · balance_k   (each forward call's own balance statistic, valid-token
                                                     weighted)
    loss = CE + balance_coef · BAL

With K = 1 this is exactly ``foundation_loss``. The balance term is a product of batch means (load · mean router
probability), so for K > 1 it is the microbatch-weighted mean of per-call balances, NOT the balance of the
concatenated batch: gradient accumulation is exact for CE and a (documented) different estimator for the balance
term. Compare accumulation strategies with that in mind (tests/unit/test_train_step.py quantifies it).

Unrouted experts: ``grouped`` needs ``ExpertActivity`` + one release per step (one host read); ``loop`` and
``loop_fused`` never put an unrouted expert in the graph, so the step skips the activity and its host read.
"""

from __future__ import annotations

import torch

from rina.architecture.config import FoundationConfig
from rina.architecture.foundation import foundation_loss, target_mask

CHECKPOINT_FORMAT = 1


def train_step(
    model, optimizer, microbatches, *, loss_impl="reference", balance_coef=0.01, clock=None, before_optimizer=None
) -> dict:
    """zero_grad -> (forward, loss, backward, activity) per microbatch -> release -> optimizer.step().

    ``before_optimizer`` optionally checks/clips gradients after ExpertActivity release.
    The default path is unchanged.

    ``microbatches``: sequence of (ids [B,T], valid [B,T] bool or None, reset [B,T] bool or None) on the model's
    device. ``clock`` (optional) has ``mark()``; boundaries are returned as (label, mark) for the caller to time.
    Returns device tensors only (no host synchronisation inside the step apart from the grouped release).
    """
    marks: list = []

    def mark(label):
        if clock is not None:
            marks.append((label, clock.mark()))

    if not microbatches:
        raise ValueError("an optimizer step needs at least one microbatch")
    mark("start")
    optimizer.zero_grad(set_to_none=True)
    mark("zero_grad")
    activity = model.expert_activity() if model.cfg.expert_backend in ("grouped", "grouped_mm") else None
    counts, n_valid = [], []
    for ids, valid, reset in microbatches:
        counts.append(target_mask(ids, valid, reset).sum())
        n_valid.append(valid.sum() if valid is not None else torch.tensor(ids.numel(), device=ids.device))
    total_count = torch.stack(counts).sum().clamp(min=1)
    total_valid = torch.stack(n_valid).sum().clamp(min=1)
    ce_acc = bal_acc = None
    for (ids, valid, reset), count, nv in zip(microbatches, counts, n_valid, strict=True):
        logits, _, balance, load = model(ids, reset=reset, valid=valid)
        mark("forward")
        _, ce = foundation_loss(logits, balance, ids, valid, reset, balance_coef=0.0, impl=loss_impl)
        w_ce, w_bal = count / total_count, nv / total_valid
        loss = ce * w_ce + balance_coef * (balance * w_bal)
        mark("loss")
        loss.backward()
        mark("backward")
        if activity is not None:
            activity.add(load)
            mark("activity")
        ce_acc = (ce.detach() * w_ce) if ce_acc is None else ce_acc + ce.detach() * w_ce
        bal_acc = (balance.detach() * w_bal) if bal_acc is None else bal_acc + balance.detach() * w_bal
    if activity is not None:
        model.release_unrouted_expert_grads(activity)
        mark("release")
    if before_optimizer is not None:
        before_optimizer(model)
    optimizer.step()
    mark("optimizer")
    return {
        "ce": ce_acc,
        "balance": bal_acc,
        "loss": ce_acc + balance_coef * bal_acc,
        "supervised_tokens": total_count,
        "marks": marks,
    }


def optimizer_state_bytes(optimizer) -> int:
    return sum(v.numel() * v.element_size() for s in optimizer.state.values() for v in s.values() if torch.is_tensor(v))


def checkpoint_state(model, optimizer, step: int) -> dict:
    """Everything needed to resume bit-for-bit on the same execution path: parameters, optimizer state (moments and
    per-parameter step counts), step, the model-defining config and the RNG states."""
    out = {
        "format": CHECKPOINT_FORMAT,
        "step": int(step),
        "architecture": model.cfg.architecture_dict(),
        "execution": {k: v for k, v in model.cfg.to_dict().items() if k not in model.cfg.architecture_dict()},
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cpu_rng": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        out["cuda_rng"] = torch.cuda.get_rng_state_all()
    return out


def restore_checkpoint(model, optimizer, state: dict) -> int:
    """Load ``state`` into a freshly built model/optimizer. The architecture must match exactly; execution fields
    (backends, chunk size, grouped details) may differ. Returns the step to continue from."""
    if state.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format {state.get('format')}")
    if state["architecture"] != model.cfg.architecture_dict():
        diff = sorted(k for k in state["architecture"] if state["architecture"][k] != model.cfg.architecture_dict()[k])
        raise ValueError(f"checkpoint architecture differs from the model: {diff}")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if "cuda_rng" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return int(state["step"])


def build(cfg: FoundationConfig, device="cpu", lr=1e-3, weight_decay=0.1, seed=0):
    """Model + AdamW exactly as the validation uses them (test/benchmark helper; no schedule is implied)."""
    from rina.architecture.foundation import Foundation

    torch.manual_seed(seed)
    model = Foundation(cfg).to(device)
    return model, torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
