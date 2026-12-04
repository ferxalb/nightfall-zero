"""F5 Elastic Core prototype: Hierarchical Residuals (HiRes, Wang et al. 2026, arXiv:2610.41711) adapted to RiNA.

ISOLATED PROTOTYPE (research/f5/DESIGN.md). It does not change :class:`Foundation` and nothing trains with it until the
F5 pre-registration is signed. Gated DeltaNet temporal core, top-1 MoE with plastic rank, weight-shared recurrence over
``cfg.loops`` and function-preserving growth (ExpertPlan, rank segments, topology) are inherited unchanged.

Mapping onto RiNA. One HiRes block = one recurrent loop (B = ``cfg.loops``). The inner state has the compute width
``d = cfg.width``; the wide outer state has the residual width D. The loops share their weights, so the per-loop
read/write interfaces are the only per-loop parameters besides ``depth[r]``: each loop reads its own d-subspace.

    h_0   = E Embed(t)                                        E = (1-s_E) Pi^T + s_E E~        (D x d)
    x_r   = R_r h_{r-1}                                       R_r = (1-s) Pi + s R~_r          (d x D)
    x_r'  = Phi_r(x_r)   (RiNA loop r: temporal + top-1 MoE, PreNorm, inner residual, unchanged)
    h_r   = RMSNorm_r(h_{r-1} + W_r x_r')                     W_r = (1-s) Pi^T + s W~_r        (D x d)
    logit = Embed^T FinalNorm(H h_B)                          H = (1-s_H) Pi + s_H H~          (d x D)

where Pi = [I_d, 0] truncates and s = sigmoid(alpha) is a learned scalar per interface, initialised to
``interface_gate`` (0.1 as in the paper, eq. 7). Modes:
  ``vanilla``  identical to :class:`Foundation` (bitwise; the test oracle for this file's loop body)
  ``hinorm``   D = d, no interfaces, one RMSNorm after every loop (the paper's eq. 6 regulation-only control)
  ``hires``    the full hierarchy above (D >= d)

``entry_norm`` (RiNA adaptation A1, not in the paper): one RMSNorm on the state the FIRST loop reads (h_0 above, or
the embedding in ``hinorm``). The loops share their weights; without it the first loop reads the raw embedding
(RMS ~0.02) and the second a post-normalised state (RMS ~1), so the same weights would make a ~6x relative update in
loop 0 and ~0.1x in loop 1.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from rina.architecture.dispatch import (
    grouped_expert_update,
    loop_expert_update,
    loop_fused_expert_update,
    route_onehot,
    stacked_expert_weights,
    stacked_plastic_extras,
)
from rina.architecture.foundation import Foundation, fp32_apply

MODES = ("vanilla", "hinorm", "hires")


class ElasticFoundation(Foundation):
    def __init__(self, cfg=None, residual_width: int | None = None, mode: str = "hires", interface_gate: float = 0.1,
                 interface_std: float = 0.02, entry_norm: bool = False):  # fmt: skip
        super().__init__(cfg)
        cfg = self.cfg
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        d = cfg.width
        D = d if residual_width is None else int(residual_width)
        if mode != "hires" and D != d:
            raise ValueError("only mode 'hires' has a residual width different from the compute width")
        if mode == "hires" and D < d:
            raise ValueError("residual width must be >= compute width (the paper's n = 0.75 point did not help)")
        if not 0.0 < interface_gate < 1.0:
            raise ValueError("interface_gate must be in (0, 1)")
        self.mode, self.residual_width = mode, D
        self.interface_gate, self.interface_std = float(interface_gate), float(interface_std)
        if entry_norm and mode == "vanilla":
            raise ValueError("entry_norm needs a boundary-normalised mode (hinorm or hires)")
        self.entry_norm = nn.RMSNorm(D) if entry_norm else None  # RiNA adaptation A1, research/f5/DESIGN.md §3.3
        b = cfg.loops
        if mode == "hires":
            self.read = nn.Parameter(torch.randn(b, d, D) * interface_std)  # R~_r
            self.write = nn.Parameter(torch.randn(b, D, d) * interface_std)  # W~_r
            self.embed_proj = nn.Parameter(torch.randn(D, d) * interface_std)  # E~
            self.head_proj = nn.Parameter(torch.randn(d, D) * interface_std)  # H~
            logit = math.log(interface_gate / (1.0 - interface_gate))
            self.interface_logits = nn.Parameter(torch.full((2 * b + 2,), logit))  # [read_0..b-1, write_0..b-1, E, H]
            self.outer_norms = nn.ModuleList(nn.RMSNorm(D) for _ in range(b))
        elif mode == "hinorm":
            self.outer_norms = nn.ModuleList(nn.RMSNorm(d) for _ in range(b))

    def elastic_dict(self) -> dict:
        """Architecture identity beyond ``cfg.architecture_dict()`` (record it with every checkpoint)."""
        return {"mode": self.mode, "residual_width": self.residual_width, "interface_gate_init": self.interface_gate,
                "interface_std": self.interface_std, "entry_norm": self.entry_norm is not None}  # fmt: skip

    def _interfaces(self):
        """Effective (identity-biased) matrices; built once per forward, O(B d D), amortised over all tokens."""
        d, D, b = self.cfg.width, self.residual_width, self.cfg.loops
        s = torch.sigmoid(self.interface_logits)
        eye = torch.eye(d, D, device=self.read.device, dtype=self.read.dtype)  # Pi (d x D)
        read = (1 - s[:b, None, None]) * eye + s[:b, None, None] * self.read
        write = (1 - s[b : 2 * b, None, None]) * eye.T + s[b : 2 * b, None, None] * self.write
        embed = (1 - s[2 * b]) * eye.T + s[2 * b] * self.embed_proj
        head = (1 - s[2 * b + 1]) * eye + s[2 * b + 1] * self.head_proj
        return read, write, embed, head

    def _loop(self, h, r, state, reset, valid, flat_valid, n_valid, ctx):
        """RiNA loop r on the d-wide inner state: identical to Foundation.forward's loop body."""
        cfg = self.cfg
        plan, executable, grouped, stacked, extras, fused_cache = ctx
        n_routable = len(plan.routable)
        ns = None
        if cfg.temporal_schedule == "interleaved" or r == 0:
            s = r if cfg.temporal_schedule == "interleaved" else 0
            memory, ns = self.temporal(self.temporal_norm(h), state[:, s], reset, valid)
            h = h + memory
        z = self.loop_norm(h + self.depth[r]).reshape(-1, cfg.width)
        rl = fp32_apply(self.router, z) if plan.all_routable else fp32_apply(self.router, z, plan=plan)
        p = self.routable_logits(rl, plan).softmax(-1)
        weight, local = p.max(-1)
        route_index = local if plan.routable_prefix else plan.routable_index[local]
        index = route_index
        if self.branch_child is not None:
            index = self.branch_route(z, index)
        exec_index = index if plan.executable_prefix else plan.executable_position[index]
        if grouped:
            update = grouped_expert_update(z, exec_index, weight, flat_valid, *stacked, hidden=cfg.hidden,
                                           select=cfg.grouped_select, layout=cfg.grouped_layout,
                                           blocks_per_expert=cfg.grouped_blocks_per_expert, extra=extras)  # fmt: skip
            onehot = route_onehot(index, cfg.experts) * flat_valid[:, None]
        else:
            if cfg.expert_backend == "loop_fused":
                update = loop_fused_expert_update(
                    z, exec_index, weight, flat_valid, executable, cfg.hidden, fused_cache
                )
            else:
                update = loop_expert_update(z, exec_index, weight, flat_valid, executable)
            onehot = F.one_hot(index, cfg.experts).float() * flat_valid[:, None]
        load = onehot.sum(0) / n_valid
        if self.branch_child is None and plan.all_routable:
            route_load = load
        else:
            route_load = (route_onehot(local, n_routable) * flat_valid[:, None]).sum(0) / n_valid
        mean_p = (p * flat_valid[:, None]).sum(0) / n_valid
        balance = n_routable * (route_load * mean_p).sum()
        return h + update.reshape_as(h) / cfg.loops, ns, balance, load.detach()

    def forward(self, ids, state=None, reset=None, valid=None):
        """Same contract as Foundation.forward: (logits [B,T,V], state [B,S,H,Dh,Dh], balance [], load [L,E])."""
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("ids must be nonempty [batch, time]")
        b, t = ids.shape
        cfg = self.cfg
        for name, m in (("reset", reset), ("valid", valid)):
            if m is not None and (m.dtype != torch.bool or m.shape != (b, t) or m.device != ids.device):
                raise ValueError(f"{name} must be boolean [batch, time] on the ids device")
        state = self.initial_state(b, ids.device) if state is None else state.float()
        if state.shape != self.initial_state(b, ids.device).shape:
            raise ValueError("invalid recurrent state")
        flat_valid = torch.ones(b * t, dtype=torch.bool, device=ids.device) if valid is None else valid.reshape(-1)
        n_valid = flat_valid.sum().clamp(min=1)
        plan = self.expert_plan()
        executable = [self.experts[i] for i in plan.executable]
        grouped = cfg.expert_backend == "grouped"
        ctx = (plan, executable, grouped, stacked_expert_weights(executable) if grouped else None,
               stacked_plastic_extras(executable) if grouped else (), {})  # fmt: skip
        h = self.embedding(ids)
        if self.mode == "hires":
            read, write, embed, head = self._interfaces()
            outer = F.linear(h, embed)  # [B,T,D]
            if self.entry_norm is not None:
                outer = self.entry_norm(outer)
        elif self.entry_norm is not None:
            h = self.entry_norm(h)
        new_states, balances, loads = [], [], []
        for r in range(cfg.loops):
            x = F.linear(outer, read[r]) if self.mode == "hires" else h
            x, ns, bal, load = self._loop(x, r, state, reset, valid, flat_valid, n_valid, ctx)
            if ns is not None:
                new_states.append(ns)
            balances.append(bal)
            loads.append(load)
            if self.mode == "hires":
                outer = self.outer_norms[r](outer + F.linear(x, write[r]))
            elif self.mode == "hinorm":
                h = self.outer_norms[r](x)
            else:
                h = x
        if self.mode == "hires":
            h = F.linear(outer, head)
        logits = F.linear(self.final_norm(h), self.embedding.weight)
        return logits, torch.stack(new_states, 1), torch.stack(balances).mean(), torch.stack(loads)


def interface_parameter_count(d: int, D: int, loops: int) -> int:
    """HiRes eq. (8) with B = loops: 2BdD (read/write) + 2dD (E, H) + BD (outer norms) + (2B+2) gate scalars."""
    return 2 * loops * d * D + 2 * d * D + loops * D + (2 * loops + 2)


def interface_forward_flops_per_token(d: int, D: int, loops: int) -> int:
    """Forward matmul FLOPs of the 2(B+1) interfaces per token (paper eq. 9 / 3 for forward only: 2 FLOPs per MAC)."""
    return 2 * (2 * (loops + 1) * d * D)
