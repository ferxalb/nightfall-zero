"""Foundation F0: transparent CPU reference, not a throughput kernel."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FoundationConfig:
    vocab: int = 8192
    width: int = 256
    heads: int = 4
    experts: int = 8
    hidden: int = 512
    rank: int = 16
    loops: int = 2

    def __post_init__(self):
        if min(self.vocab, self.width, self.heads, self.experts,
               self.hidden, self.rank, self.loops) <= 0:
            raise ValueError("dimensions must be positive")
        if self.width % self.heads or self.experts < 2 or self.rank > self.width:
            raise ValueError("invalid heads, experts or rank")


class TemporalCore(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.dim = cfg.width // cfg.heads
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.gates = nn.Linear(cfg.width, 2 * cfg.heads)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)

    def forward(self, x, state=None, reset=None):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, self.dim).unbind(2)
        q = F.normalize(q.float(), dim=-1, eps=1e-6)
        k = F.normalize(k.float(), dim=-1, eps=1e-6)
        v = v.float()
        a, beta = self.gates(x).float().sigmoid().reshape(
            b, t, 2, self.heads
        ).unbind(2)
        shape = (b, self.heads, self.dim, self.dim)
        s = x.new_zeros(shape, dtype=torch.float32) if state is None else state.float()
        if s.shape != shape or s.device != x.device:
            raise ValueError("invalid recurrent state")
        if reset is not None and (reset.shape != (b, t) or reset.dtype != torch.bool):
            raise ValueError("reset must be boolean [batch, time]")
        ys = []
        for j in range(t):
            if reset is not None:
                s = s.masked_fill(reset[:, j, None, None, None], 0)
            key = k[:, j]
            old = s * a[:, j].reshape(b, self.heads, 1, 1)
            pred = (old * key.unsqueeze(-2)).sum(-1)
            err = beta[:, j].reshape(b, self.heads, 1) * (v[:, j] - pred)
            s = old + err.unsqueeze(-1) * key.unsqueeze(-2)
            ys.append((s * q[:, j].unsqueeze(-2)).sum(-1))
        return self.out(torch.stack(ys, 1).reshape(b, t, d).to(x.dtype)), s


class RinaExpert(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg.width, cfg.hidden, bias=False)
        self.up = nn.Linear(cfg.width, cfg.hidden, bias=False)
        self.down = nn.Linear(cfg.hidden, cfg.width, bias=False)
        self.plastic_a = nn.Linear(cfg.width, cfg.rank, bias=False)
        self.plastic_b = nn.Linear(cfg.rank, cfg.width, bias=False)
        nn.init.zeros_(self.plastic_b.weight)

    def forward(self, x):
        stable = self.down(F.silu(self.gate(x)) * self.up(x))
        return stable + self.plastic_b(self.plastic_a(x))


class Foundation(nn.Module):
    def __init__(self, cfg=FoundationConfig()):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab, cfg.width)
        self.temporal_norm = nn.RMSNorm(cfg.width)
        self.temporal = TemporalCore(cfg)
        self.experts = nn.ModuleList(RinaExpert(cfg) for _ in range(cfg.experts))
        self.router = nn.Linear(cfg.width, cfg.experts, bias=False)
        self.loop_norm = nn.RMSNorm(cfg.width)
        self.depth = nn.Parameter(torch.zeros(cfg.loops, cfg.width))
        self.final_norm = nn.RMSNorm(cfg.width)

    def forward(self, ids, state=None, reset=None):
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("ids must be nonempty [batch, time]")
        h = self.embedding(ids)
        memory, state = self.temporal(self.temporal_norm(h), state, reset)
        h = h + memory
        balances = []
        loads = []
        for r in range(self.cfg.loops):
            z = self.loop_norm(h + self.depth[r]).reshape(-1, self.cfg.width)
            p = self.router(z).float().softmax(-1)
            weight, index = p.max(-1)
            update = torch.zeros_like(z)
            for i, expert in enumerate(self.experts):
                rows = (index == i).nonzero(as_tuple=True)[0]
                if rows.numel():
                    values = expert(z[rows]) * weight[rows, None].to(z.dtype)
                    update = update.index_copy(0, rows, values.to(z.dtype))
            load = F.one_hot(index, self.cfg.experts).float().mean(0)
            balances.append(self.cfg.experts * (load * p.mean(0)).sum())
            loads.append(load.detach())
            h = h + update.reshape_as(h) / self.cfg.loops
        logits = F.linear(self.final_norm(h), self.embedding.weight)
        return logits, state, torch.stack(balances).mean(), torch.stack(loads)
