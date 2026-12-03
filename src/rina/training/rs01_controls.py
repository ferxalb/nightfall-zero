"""F2-RS01 corrected control initialization and the pre-registered initial-scale gate.

``rina.training.controls.Control`` (used in the dynamics experiment) tied an N(0,1)-initialized embedding to the output
and, for the dense control, used an N(0,1) positional table; its initial validation CE was 60.51 / 199.94 instead of
~ln(8192)=9.01. This module corrects the ISOLATED controls only; the Foundation (embed_std=0.02) is untouched.

Initialization rule (registered in research/f2/rs01-20261203/protocol.md):
  * logits = RMSNorm(h) @ E^T with unit-RMS RMSNorm output x, so for an embedding E_vi ~ N(0, s^2) independent of x
    the initial logit RMS is s*sqrt(width). The Foundation has s=0.02, width 256 -> target logit RMS 0.32.
  * every control embeds with s = 0.32 / sqrt(width) (GRU width 252: 0.020158; dense width 292: 0.018726), which
    removes the width difference as a source of logit-scale difference;
  * the (untied) dense positional table uses the same s, so positions do not dominate token identity by ~50x;
  * all other weights keep their library defaults (the Foundation also uses library-default Linear initialization).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from rina.architecture.foundation import foundation_loss
from rina.training.controls import Control

F1_EMBED_STD = 0.02
F1_WIDTH = 256
TARGET_LOGIT_RMS = F1_EMBED_STD * math.sqrt(F1_WIDTH)  # 0.32
LN_VOCAB = math.log(8192)

# Pre-registered numerical acceptance bounds (never changed after seeing results; see protocol.md section 2).
BOUNDS = {
    "ce_abs_low": LN_VOCAB - 0.05,  # validation CE at update 0
    "ce_abs_high": LN_VOCAB + 0.15,
    "ce_vs_f1_abs": 0.10,  # |CE_control - CE_F1| at update 0, same seed, same validation set
    "logit_rms_abs": (0.25, 0.40),
    "logit_rms_ratio_vs_f1": (0.8, 1.25),
    "max_abs_logit_floor": 2.0,  # control max|logit| <= max(floor, factor * F1 max|logit|)
    "max_abs_logit_factor": 1.5,
    "grad_norm_ratio_vs_f1": (0.2, 5.0),  # update-1 (pre-clip) global gradient norm on the first batch
}


def control_embed_std(width):
    return TARGET_LOGIT_RMS / math.sqrt(width)


class FairControl(Control):
    """``Control`` with the registered embedding / positional initialization (same architecture and parameters)."""

    def __init__(self, cfg, kind, width, hidden, layers=1):
        super().__init__(cfg, kind, width, hidden, layers)
        self.embed_std = control_embed_std(width)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=self.embed_std)
        if kind == "dense":
            nn.init.normal_(self.position.weight, mean=0.0, std=self.embed_std)


def init_statistics(model, tensors, balance_coef=0.01, loss_impl="ignore_index"):
    """Initial-scale statistics on one batch (ids, valid, reset): logit RMS / max|logit| over valid positions, the
    batch cross-entropy and the pre-clip global gradient norm of the training loss. No optimizer is involved; the
    gradients are discarded (set to None) afterwards, so the model state is unchanged."""
    ids, valid, reset = tensors
    with torch.no_grad():
        logits, _, balance, _ = model(ids, reset=reset, valid=valid)
        flat = logits[valid]
        rms = float(flat.float().square().mean().sqrt())
        max_abs = float(flat.float().abs().max())
        _, ce = foundation_loss(logits, balance, ids, valid, reset, balance_coef=0.0, impl=loss_impl)
    model.zero_grad(set_to_none=True)
    logits, _, balance, _ = model(ids, reset=reset, valid=valid)
    loss, _ = foundation_loss(logits, balance, ids, valid, reset, balance_coef=balance_coef, impl=loss_impl)
    loss.backward()
    grads = [p.grad.float().norm() for p in model.parameters() if p.grad is not None]
    grad_norm = float(torch.stack(grads).norm())
    model.zero_grad(set_to_none=True)
    return {"logit_rms": rms, "logit_max_abs": max_abs, "batch_ce": float(ce), "grad_norm": grad_norm}


def check_control_gate(control, reference):
    """Apply the registered bounds. ``control`` / ``reference`` (same seed Foundation): dicts with
    ``validation_ce`` plus the :func:`init_statistics` fields. Returns (passed, checks)."""
    b = BOUNDS
    checks = []

    def add(name, value, low, high):
        checks.append({"check": name, "value": value, "low": low, "high": high, "pass": low <= value <= high})

    add("validation_ce_vs_uniform", control["validation_ce"], b["ce_abs_low"], b["ce_abs_high"])
    add(
        "validation_ce_vs_f1",
        control["validation_ce"] - reference["validation_ce"],
        -b["ce_vs_f1_abs"],
        b["ce_vs_f1_abs"],
    )
    add("logit_rms_absolute", control["logit_rms"], *b["logit_rms_abs"])
    add("logit_rms_ratio_vs_f1", control["logit_rms"] / reference["logit_rms"], *b["logit_rms_ratio_vs_f1"])
    add(
        "max_abs_logit",
        control["logit_max_abs"],
        0.0,
        max(b["max_abs_logit_floor"], b["max_abs_logit_factor"] * reference["logit_max_abs"]),
    )
    add("grad_norm_ratio_vs_f1", control["grad_norm"] / reference["grad_norm"], *b["grad_norm_ratio_vs_f1"])
    return all(c["pass"] for c in checks), checks
