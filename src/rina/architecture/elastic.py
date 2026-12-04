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

  ``sei``      RiNA Structured Elastic Interfaces (research/f5/SEI.md): every interface is
               (1-s) Pi_j + s C_j with Pi_j a parameter-free structural projection (a slice or zero-padding,
               0 FLOPs) and C_j a learned low-rank (U V, rank ``interface_rank``) or Monarch (``monarch_blocks``)
               correction applied in factored form, so the interfaces cost O(k (d + D)) instead of O(d D) per token.

``projection`` chooses Pi for ``hires`` and ``sei``: ``trunc`` is the paper's Pi = [I_d, 0] for every interface;
``block`` gives each written vector its own d-block of the outer state (embedding -> block 0, loop r writes block r+1,
loop r reads block r, the head reads block B; offsets wrap modulo D). With D = (B+1) d and zero corrections the outer
state then holds e, x_0', ..., x_{B-1}' in disjoint blocks: it reaches the (B+1) d rank bound by construction, and each
loop reads exactly the vector the vanilla residual stream would hand it, up to the boundary RMSNorm's per-token scale.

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

MODES = ("vanilla", "hinorm", "hires", "sei")
PROJECTIONS = ("trunc", "block")
CORRECTIONS = ("lowrank", "monarch")


class ElasticFoundation(Foundation):
    def __init__(self, cfg=None, residual_width: int | None = None, mode: str = "hires", interface_gate: float = 0.1,
                 interface_std: float = 0.02, entry_norm: bool = False, projection: str = "trunc",
                 correction: str = "lowrank", interface_rank: int = 32, monarch_blocks: int = 4):  # fmt: skip
        super().__init__(cfg)
        cfg = self.cfg
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        d = cfg.width
        D = d if residual_width is None else int(residual_width)
        elastic = mode in ("hires", "sei")
        if not elastic and D != d:
            raise ValueError("only modes 'hires' and 'sei' have a residual width different from the compute width")
        if elastic and D < d:
            raise ValueError("residual width must be >= compute width (the paper's n = 0.75 point did not help)")
        if not 0.0 < interface_gate < 1.0:
            raise ValueError("interface_gate must be in (0, 1)")
        self.mode, self.residual_width = mode, D
        self.interface_gate, self.interface_std = float(interface_gate), float(interface_std)
        if entry_norm and mode == "vanilla":
            raise ValueError("entry_norm needs a boundary-normalised mode (hinorm or hires)")
        self.entry_norm = nn.RMSNorm(D) if entry_norm else None  # RiNA adaptation A1, research/f5/DESIGN.md §3.3
        if projection not in PROJECTIONS or correction not in CORRECTIONS:
            raise ValueError(f"projection must be one of {PROJECTIONS} and correction one of {CORRECTIONS}")
        if projection == "block" and D % d:
            raise ValueError("projection 'block' needs the residual width to be a multiple of the compute width")
        self.projection = projection if elastic else None
        self.correction = correction if mode == "sei" else None
        self.interface_rank = int(interface_rank) if mode == "sei" and correction == "lowrank" else None
        self.monarch_blocks = int(monarch_blocks) if mode == "sei" and correction == "monarch" else None
        b = cfg.loops
        if mode == "sei":
            maps = [(f"read{r}", D, d) for r in range(b)] + [(f"write{r}", d, D) for r in range(b)]
            maps += [("embed", d, D), ("head", D, d)]  # (name, in, out); same order as the gate logits
            self.corrections = nn.ModuleDict({n: _correction(correction, i, o, interface_rank, monarch_blocks)
                                              for n, i, o in maps})  # fmt: skip
            logit = math.log(interface_gate / (1.0 - interface_gate))
            self.interface_logits = nn.Parameter(torch.full((2 * b + 2,), logit))
            self.outer_norms = nn.ModuleList(nn.RMSNorm(D) for _ in range(b))
        elif mode == "hires":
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
                "interface_std": self.interface_std, "entry_norm": self.entry_norm is not None,
                "projection": self.projection, "correction": self.correction, "interface_rank": self.interface_rank,
                "monarch_blocks": self.monarch_blocks}  # fmt: skip

    def _offset(self, block: int) -> int:
        """Start of structural block ``block`` in the outer state (0 for ``trunc``)."""
        return 0 if self.projection == "trunc" else (block * self.cfg.width) % self.residual_width

    def _projection_matrix(self, block: int, device=None, dtype=None) -> torch.Tensor:
        """Pi_block as a dense d x D matrix (selects ``block``; its transpose places a d-vector into it)."""
        d, D, o = self.cfg.width, self.residual_width, self._offset(block)
        eye = torch.zeros(d, D, device=device, dtype=dtype)
        eye[:, o : o + d] = torch.eye(d, device=device, dtype=dtype)
        return eye

    def _blocks(self):
        """Structural block of every interface: (read_r, write_r, embed, head)."""
        b = self.cfg.loops
        return list(range(b)), list(range(1, b + 1)), 0, b

    def _select(self, outer, block):
        o = self._offset(block)
        return outer[..., o : o + self.cfg.width]

    def _place(self, x, block):
        o = self._offset(block)
        return F.pad(x, (o, self.residual_width - o - self.cfg.width))

    def _interfaces(self):
        """Effective (identity-biased) matrices; built once per forward, O(B d D), amortised over all tokens."""
        b = self.cfg.loops
        s = torch.sigmoid(self.interface_logits)
        dev, dt = self.interface_logits.device, self.interface_logits.dtype
        rb, wb, eb, hb = self._blocks()
        pr = torch.stack([self._projection_matrix(i, dev, dt) for i in rb])  # [b, d, D]
        pw = torch.stack([self._projection_matrix(i, dev, dt).T for i in wb])  # [b, D, d]
        pe, ph = self._projection_matrix(eb, dev, dt).T, self._projection_matrix(hb, dev, dt)
        if self.mode == "sei":
            m = self.correction_matrices()
            cr, cw, ce, ch = torch.stack(m[:b]), torch.stack(m[b : 2 * b]), m[2 * b], m[2 * b + 1]
        else:
            cr, cw, ce, ch = self.read, self.write, self.embed_proj, self.head_proj
        read = (1 - s[:b, None, None]) * pr + s[:b, None, None] * cr
        write = (1 - s[b : 2 * b, None, None]) * pw + s[b : 2 * b, None, None] * cw
        embed = (1 - s[2 * b]) * pe + s[2 * b] * ce
        head = (1 - s[2 * b + 1]) * ph + s[2 * b + 1] * ch
        return read, write, embed, head

    def correction_matrices(self) -> list[torch.Tensor]:
        """SEI corrections materialised as dense [out, in] matrices, in gate order (read_r, write_r, E, H)."""
        return [c.matrix() for c in self.corrections.values()]

    def to_dense_hires(self) -> ElasticFoundation:
        """Checkpoint compatibility: the dense HiRes model (same projection, gates, norms and core) computing the same
        function. The SEI corrections become the dense R~, W~, E~, H~ exactly (equal up to matmul rounding)."""
        if self.mode != "sei":
            raise ValueError("only an SEI model converts to dense HiRes")
        dense = ElasticFoundation(self.cfg, residual_width=self.residual_width, mode="hires",
                                  interface_gate=self.interface_gate, interface_std=self.interface_std,
                                  entry_norm=self.entry_norm is not None, projection=self.projection)  # fmt: skip
        dense.to(device=self.interface_logits.device)
        own = {k: v for k, v in self.state_dict().items() if not k.startswith("corrections.")}
        b = self.cfg.loops
        with torch.no_grad():
            m = [x.detach() for x in self.correction_matrices()]
            own.update(
                read=torch.stack(m[:b]), write=torch.stack(m[b : 2 * b]), embed_proj=m[2 * b], head_proj=m[2 * b + 1]
            )
        dense.load_state_dict(own)
        if self.router_offset is not None:
            dense.router_offset = self.router_offset.clone()
        return dense

    def grow_interface_rank(self, new_rank: int, seed: int = 0) -> None:
        """Function-preserving growth of every low-rank correction: new U columns are zero, new V rows ~ N(0, 1/in)."""
        if self.correction != "lowrank" or new_rank <= self.interface_rank:
            raise ValueError("interface rank growth needs an SEI low-rank model and a larger rank")
        g = torch.Generator().manual_seed(seed)
        for c in self.corrections.values():
            c.grow(new_rank, g)
        self.interface_rank = int(new_rank)

    def structure_aware_lr_multipliers(self) -> dict[str, float]:
        """Adam learning-rate multipliers for the SEI factors (Qiu et al. 2024, arXiv:2406.06248 sec. 3.2):
        kappa_i = (d_in / d_in^i) / k for a correction of k learnable dense factors, relative to the LR of a dense
        d_out x d_in matrix. Parameters not listed take multiplier 1."""
        out = {}
        for name, c in self.corrections.items() if self.mode == "sei" else ():
            for pname, d_in_i in c.factor_inputs().items():
                out[f"corrections.{name}.{pname}"] = (c.d_in / d_in_i) / len(c.factor_inputs())
        return out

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
        b_ = cfg.loops
        if self.mode == "hires":
            read, write, embed, head = self._interfaces()
            outer = F.linear(h, embed)  # [B,T,D]
        elif self.mode == "sei":
            s = torch.sigmoid(self.interface_logits)
            c = list(self.corrections.values())
            rb, wb, eb, hb = self._blocks()
            outer = (1 - s[2 * b_]) * self._place(h, eb) + s[2 * b_] * c[2 * b_](h)  # 0-FLOP Pi + factored C
        if self.mode in ("hires", "sei"):
            if self.entry_norm is not None:
                outer = self.entry_norm(outer)
        elif self.entry_norm is not None:
            h = self.entry_norm(h)
        new_states, balances, loads = [], [], []
        for r in range(cfg.loops):
            if self.mode == "hires":
                x = F.linear(outer, read[r])
            elif self.mode == "sei":
                x = (1 - s[r]) * self._select(outer, rb[r]) + s[r] * c[r](outer)
            else:
                x = h
            x, ns, bal, load = self._loop(x, r, state, reset, valid, flat_valid, n_valid, ctx)
            if ns is not None:
                new_states.append(ns)
            balances.append(bal)
            loads.append(load)
            if self.mode == "hires":
                outer = self.outer_norms[r](outer + F.linear(x, write[r]))
            elif self.mode == "sei":
                w = (1 - s[b_ + r]) * self._place(x, wb[r]) + s[b_ + r] * c[b_ + r](x)
                outer = self.outer_norms[r](outer + w)
            elif self.mode == "hinorm":
                h = self.outer_norms[r](x)
            else:
                h = x
        if self.mode == "hires":
            h = F.linear(outer, head)
        elif self.mode == "sei":
            h = (1 - s[2 * b_ + 1]) * self._select(outer, hb) + s[2 * b_ + 1] * c[2 * b_ + 1](outer)
        logits = F.linear(self.final_norm(h), self.embedding.weight)
        return logits, torch.stack(new_states, 1), torch.stack(balances).mean(), torch.stack(loads)


def interface_parameter_count(d: int, D: int, loops: int) -> int:
    """HiRes eq. (8) with B = loops: 2BdD (read/write) + 2dD (E, H) + BD (outer norms) + (2B+2) gate scalars."""
    return 2 * loops * d * D + 2 * d * D + loops * D + (2 * loops + 2)


def interface_forward_flops_per_token(d: int, D: int, loops: int) -> int:
    """Forward matmul FLOPs of the 2(B+1) interfaces per token (paper eq. 9 / 3 for forward only: 2 FLOPs per MAC)."""
    return 2 * (2 * (loops + 1) * d * D)


class LowRankCorrection(nn.Module):
    """C = U V (out x in), applied as (x V^T) U^T: 2 k (in + out) FLOPs per token. V ~ N(0, 1/in) and U = 0, so C starts
    at zero (the last factor of a residual map is zero-initialised, arXiv:2406.06248 sec. 3.2; V's 1/in scale follows
    its appendix, which found 1/(k in) gives vanishing gradients). The interface starts at (1-s) Pi exactly."""

    def __init__(self, d_in: int, d_out: int, rank: int):
        super().__init__()
        if not 0 < rank <= min(d_in, d_out):
            raise ValueError("interface rank must be in [1, min(in, out)]")
        self.d_in, self.d_out = d_in, d_out
        self.v = nn.Parameter(torch.randn(rank, d_in) / math.sqrt(d_in))
        self.u = nn.Parameter(torch.zeros(d_out, rank))

    def forward(self, x):
        return F.linear(F.linear(x, self.v), self.u)

    def matrix(self):
        return self.u @ self.v

    def factor_inputs(self) -> dict[str, int]:
        return {"v": self.d_in, "u": self.v.shape[0]}

    def grow(self, new_rank: int, g: torch.Generator) -> None:
        k = self.v.shape[0]
        if new_rank > min(self.d_in, self.d_out):
            raise ValueError("interface rank must be <= min(in, out)")
        v = torch.randn(new_rank - k, self.d_in, generator=g).to(self.v) / math.sqrt(self.d_in)
        self.v = nn.Parameter(torch.cat([self.v.detach(), v]))
        self.u = nn.Parameter(torch.cat([self.u.detach(), torch.zeros(self.d_out, new_rank - k).to(self.u)], 1))


class MonarchCorrection(nn.Module):
    """Rectangular Monarch map (Dao et al. 2022, arXiv:2204.00595 def. 3.1 and app. C): C = P^T L P R with R block-
    diagonal (m blocks, in/m -> out/m), P the reshape-transpose permutation and L block-diagonal (out/m blocks of
    m x m).
    Parameters in*out/m + out*m, FLOPs twice that per token. R ~ N(0, m/in) per block, L = 0 (C starts at zero)."""

    def __init__(self, d_in: int, d_out: int, blocks: int):
        super().__init__()
        m = int(blocks)
        if m < 1 or d_in % m or d_out % m:
            raise ValueError("Monarch blocks must divide both interface dimensions")
        self.d_in, self.d_out, self.m = d_in, d_out, m
        self.r = nn.Parameter(torch.randn(m, d_out // m, d_in // m) * math.sqrt(m / d_in))
        self.l = nn.Parameter(torch.zeros(d_out // m, m, m))

    def forward(self, x):
        m, q = self.m, self.d_out // self.m
        y = torch.matmul(x.reshape(-1, m, self.d_in // m).transpose(0, 1), self.r.transpose(1, 2))  # [m, N, q]
        y = torch.matmul(y.permute(2, 1, 0), self.l.transpose(1, 2))  # [q, N, m]: mixes across blocks
        return y.permute(1, 2, 0).reshape(*x.shape[:-1], m * q)  # out index = block * q + within

    def matrix(self):
        return self(torch.eye(self.d_in, device=self.r.device, dtype=self.r.dtype)).T

    def factor_inputs(self) -> dict[str, int]:
        return {"r": self.d_in // self.m, "l": self.m}


def _correction(kind: str, d_in: int, d_out: int, rank: int, blocks: int) -> nn.Module:
    return LowRankCorrection(d_in, d_out, rank) if kind == "lowrank" else MonarchCorrection(d_in, d_out, blocks)


def sei_correction_parameters(d: int, D: int, loops: int, correction: str = "lowrank", rank: int = 32,
                              blocks: int = 4) -> int:  # fmt: skip
    """Learned correction parameters of the 2(B+1) SEI interfaces (each maps D->d or d->D)."""
    if correction == "lowrank":
        return 2 * (loops + 1) * rank * (d + D)
    return (loops + 1) * (2 * d * D // blocks + (d + D) * blocks)


def sei_parameter_count(
    d: int, D: int, loops: int, correction: str = "lowrank", rank: int = 32, blocks: int = 4
) -> int:
    """SEI overhead over the same core: corrections + B outer RMSNorms (D each) + (2B+2) gate scalars; Pi is free."""
    return sei_correction_parameters(d, D, loops, correction, rank, blocks) + loops * D + (2 * loops + 2)


def sei_forward_flops_per_token(d: int, D: int, loops: int, correction: str = "lowrank", rank: int = 32,
                                blocks: int = 4) -> int:  # fmt: skip
    """Forward matmul FLOPs of the SEI interfaces per token: 2 per learned multiply-accumulate; Pi is a slice/pad."""
    return 2 * sei_correction_parameters(d, D, loops, correction, rank, blocks)
