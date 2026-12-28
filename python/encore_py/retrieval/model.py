"""SASRec-style sequence encoder.

forward() maps a left-padded window of track indices to one taste vector. A
track's score for that listener is the dot product of the taste vector with the
track's embedding, so the embedding table doubles as the track vectors."""

import math

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        head = d // self.heads
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, head).permute(2, 0, 3, 1, 4)
        weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(head) + mask, dim=-1)
        attended = (self.drop(weights) @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.drop(self.proj(attended))
        return x + self.drop(self.mlp(self.norm2(x)))


class SequenceEncoder(nn.Module):
    def __init__(self, num_items: int, dim: int = 64, length: int = 200, layers: int = 2,
                 heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.length = length
        self.items = nn.Embedding(num_items + 1, dim, padding_idx=0)
        self.positions = nn.Parameter(torch.zeros(length, dim))
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        # A play may attend only to itself and earlier plays.
        causal = torch.triu(torch.full((length, length), -1e9), diagonal=1)
        self.register_buffer("causal", causal, persistent=False)
        nn.init.normal_(self.items.weight, std=0.05)
        nn.init.normal_(self.positions, std=0.05)
        with torch.no_grad():
            self.items.weight[0].zero_()

    def hidden(self, history: torch.Tensor) -> torch.Tensor:
        """One vector per position: [batch, length, dim]."""
        mask = self.causal + (history == 0)[:, None, None, :] * -1e9
        # Padding positions are zeroed after every layer, so they carry no information.
        real = (history != 0)[:, :, None]
        x = self.drop(self.items(history) + self.positions) * real
        for block in self.blocks:
            x = block(x, mask) * real
        return self.norm(x)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """The taste vector after the latest play: [batch, dim]."""
        return self.hidden(history)[:, -1]
