import torch
from torch import nn


class RecursiveCell(nn.Module):
    """Minimal recurrent cell; state is explicit and never shared across samples."""

    def __init__(self, width: int, rank: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.stable = nn.Linear(width, width)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)
        self.recurrent = nn.GRUCell(width, width)
        self.output = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, state: torch.Tensor):
        z = self.norm(x)
        h = self.recurrent(self.stable(z) + self.up(self.down(z)), state)
        return x + self.output(h), h
