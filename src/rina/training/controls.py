"""Isolated F2 controls, never substituted for the canonical Foundation.

Dense control: causal self-attention + dense feedforward.
Recurrent control: GRU + dense feedforward. Both tie input/output embeddings,
reset per document and use the exact F1 target mask/loss in the engine.
Widths/hidden sizes must be chosen by measured parameter counts before a run.
"""
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F


class Control(nn.Module):
    def __init__(self, cfg, kind, width, hidden, layers=1):
        super().__init__()
        if kind not in {"dense", "recurrent"} or width % 4 or layers < 1:
            raise ValueError("invalid control dimensions")
        self.cfg = replace(cfg, expert_backend="loop")
        self.kind = kind
        self.embedding = nn.Embedding(cfg.vocab, width)
        self.final_norm = nn.RMSNorm(width)
        if kind == "dense":
            self.core = nn.TransformerEncoder(nn.TransformerEncoderLayer(
                width, 4, hidden, dropout=0.0, batch_first=True, norm_first=True),
                layers, enable_nested_tensor=False)
            self.position = nn.Embedding(cfg.train_seq_len, width)
        else:
            self.core = nn.GRU(width, hidden, layers, batch_first=True)
            self.project = nn.Linear(hidden, width, bias=False)
        self.experts = nn.ModuleList()  # diagnostic schema: no routed experts

    def forward(self, ids, valid=None, reset=None):
        valid = torch.ones_like(ids, dtype=torch.bool) if valid is None else valid
        reset = torch.zeros_like(valid) if reset is None else reset
        h = self.embedding(ids)
        out = torch.zeros_like(h)
        # Intentionally simple reference implementation: isolate every document fragment.
        for b in range(ids.shape[0]):
            n = int(valid[b].sum())
            starts = [0] + [i for i in range(1, n) if bool(reset[b, i])] + [n]
            for start, end in zip(starts[:-1], starts[1:], strict=True):
                if start == end:
                    continue
                x = h[b:b + 1, start:end]
                if self.kind == "dense":
                    x = x + self.position(torch.arange(end - start, device=ids.device))[None]
                    mask = torch.ones(end - start, end - start, device=ids.device, dtype=torch.bool).triu(1)
                    y = self.core(x, mask=mask)
                else:
                    y, _ = self.core(x)
                    y = self.project(y)
                out[b:b + 1, start:end] = y
        logits = F.linear(self.final_norm(out), self.embedding.weight)
        return logits, None, logits.new_zeros(()), logits.new_zeros((1, self.cfg.experts))


def parameter_report(models, target=5575944):
    return {name: {"parameters": sum(p.numel() for p in model.parameters()),
                   "relative_difference": (sum(p.numel() for p in model.parameters()) - target) / target}
            for name, model in models.items()}


def matched_dimensions(target=5575944, tolerance=0.01):
    """Parameter accounting for one-layer controls at vocab8192/T512; no model execution.

    Verify actual instantiated counts with parameter_report before authorization.
    Return closest dimensions; compute matching uses measured training time separately.
    """
    result = {}
    for kind in ("dense", "recurrent"):
        candidates = []
        for width in range(64, 385, 4):
            for hidden in range(64, 8193):
                count = (8705 * width + 4 * width**2 + 2 * width * hidden + hidden + 9 * width
                         if kind == "dense" else
                         8193 * width + 4 * width * hidden + 3 * hidden**2 + 6 * hidden)
                candidates.append((abs(count - target), width, hidden, count))
        _, width, hidden, count = min(candidates)
        if abs(count - target) / target > tolerance:
            raise ValueError("no control within parameter tolerance")
        result[kind] = {"kind": kind, "width": width, "hidden": hidden, "layers": 1,
                        "expected_parameters": count}
    return result
