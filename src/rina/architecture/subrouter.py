# ruff: noqa: E501
"""Utility-guided subrouter (F4-01): a trained gate between a branched parent and its child, replacing the fixed random hyperplane of H1c.

* The gate keeps the H1c form, ``child iff z . w + b > 0`` (hard, top-1, causal: it reads only the token's own router input ``z``). The router probabilities, rows
  and offsets are NOT touched, so incorporating a child is exactly function preserving (``growth.branch_expert``) and so is any later gate update while the child
  is still a clone of its parent (both branches compute the same value).
* Training signal: the counterfactual advantage ``delta(x) = CE_parent(x) - CE_child(x)`` of sending the token to the child, measured on TRAIN tokens only by two
  extra no-grad forwards of the whole model with the parent's gate forced to 0 / 1 (``Foundation.branch_force``), every other gate natural. Positive: the child is
  better. It is a per-position, model-level counterfactual: the token's own output changes, and so does what later loops and later positions read from it, so it is
  an estimate of the token's utility, not an isolated causal effect. Its cost (forward passes, tokens) is returned so callers can account for it.
* ``fit_gate`` fits ``(w, b)`` by a |delta|-weighted logistic loss on ``sign(delta)`` with an L2 anchor on the previous gate. No gradient reaches any model weight.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from rina.architecture.foundation import target_mask


@torch.no_grad()
def set_gate(model, parent: int, w: torch.Tensor, b: float | torch.Tensor) -> None:
    model.branch_dir[parent] = w.to(model.branch_dir)
    model.branch_bias[parent] = torch.as_tensor(b).to(model.branch_bias)


def _position_ce(logits, ids, valid, reset) -> torch.Tensor:
    """[B,T] CE of the token each position predicts (0 where the position has no supervised target)."""
    mask = target_mask(ids, valid, reset)
    ce = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none"
    ).view(mask.shape)
    return F.pad(ce * mask, (0, 1)), F.pad(mask, (0, 1))


@torch.no_grad()
def counterfactual_probe(model, batches, parents) -> dict:
    """Per parent: gate inputs ``z`` [n,d] of the tokens that reach it (natural gates, per loop), the counterfactual ``delta`` [n] of their position, and the loop index.
    Per batch: 1 natural forward + 2 forced forwards per parent (all no-grad, eval mode; the model's mode and hooks are restored). ``cost`` counts them."""
    was_training, hooks = model.training, (model.branch_force, model.branch_trace)
    model.eval()
    out = {p: {"z": [], "delta": [], "loop": []} for p in parents}
    forwards = tokens = 0
    try:
        for ids, valid, reset in batches:
            model.branch_force, model.branch_trace = None, []
            model(ids, valid=valid, reset=reset)
            trace, model.branch_trace = model.branch_trace, None
            flat_valid = valid.reshape(-1)
            forwards += 1
            tokens += int(valid.sum())
            for p in parents:
                ce = []
                for side in (0, 1):
                    model.branch_force = {p: side}
                    ce.append(_position_ce(model(ids, valid=valid, reset=reset)[0], ids, valid, reset))
                    forwards += 1
                    tokens += int(valid.sum())
                (ce0, m0), (ce1, _) = ce
                delta, supervised = (ce0 - ce1).reshape(-1), m0.reshape(-1)
                for r, (z, route) in enumerate(trace):
                    keep = (route == p) & flat_valid & supervised
                    out[p]["z"].append(z[keep])
                    out[p]["delta"].append(delta[keep])
                    out[p]["loop"].append(torch.full((int(keep.sum()),), r, device=z.device))
    finally:
        model.branch_force, model.branch_trace = hooks
        model.train(was_training)
    for p in parents:
        out[p] = {k: torch.cat(v) for k, v in out[p].items()}
    return {"by_parent": out, "cost": {"forwards": forwards, "forward_tokens": tokens}}


def fit_gate(
    w0: torch.Tensor,
    b0: float,
    z: torch.Tensor,
    delta: torch.Tensor,
    *,
    steps: int = 100,
    lr: float = 3e-3,
    anchor: float = 1.0,
    min_abs_delta: float = 1e-6,
) -> dict:
    """Utility-weighted logistic fit of a linear gate. Loss = sum |d| softplus(-sign(d) s(z)) / sum |d| + anchor * |theta - theta0|^2 (mean over coordinates),
    s(z) = z.w + b. Tokens with |delta| <= ``min_abs_delta`` carry no signal and are dropped; if none remain the gate is returned unchanged (``no_signal``).
    Returns the new (w, b) and before/after diagnostics: the share sent to the child and the utility the gate captures, mean(delta * [s > 0])."""
    z, delta = z.float(), delta.float()
    keep = delta.abs() > min_abs_delta
    w0, b0 = w0.detach().float().cpu(), float(b0)
    if int(keep.sum()) == 0:
        return {"w": w0, "b": b0, "no_signal": True, "tokens": 0}
    z, delta = z[keep].cpu(), delta[keep].cpu()
    weight, sign = delta.abs(), torch.sign(delta)
    weight = weight / weight.sum()

    def stats(w, b):
        s = z @ w + b
        send = (s > 0).float()
        return {
            "child_share": float(send.mean()),
            "utility": float((delta * send).mean()),
            "agreement": float(((s > 0) == (delta > 0)).float().mean()),
        }

    theta0 = torch.cat([w0, torch.tensor([b0])])
    theta = theta0.clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        s = z @ theta[:-1] + theta[-1]
        loss = (weight * F.softplus(-sign * s)).sum() + anchor * ((theta - theta0) ** 2).mean()
        loss.backward()
        opt.step()
    w, b = theta.detach()[:-1].clone(), float(theta.detach()[-1])
    return {
        "w": w,
        "b": b,
        "no_signal": False,
        "tokens": int(keep.sum()),
        "before": stats(w0, b0),
        "after": stats(w, b),
        "oracle_utility": float(delta.clamp(min=0).mean()),
    }
