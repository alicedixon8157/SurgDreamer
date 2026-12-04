import math

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dimension: int, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension))
        self.epsilon = epsilon

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        scale = values.square().mean(dim=-1, keepdim=True).add(self.epsilon).rsqrt()
        return values * scale * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dimension: int, maximum_length: int = 4096) -> None:
        super().__init__()
        frequency = 1.0 / (10000 ** (torch.arange(0, dimension, 2).float() / dimension))
        positions = torch.arange(maximum_length).float()
        angles = torch.outer(positions, frequency)
        self.register_buffer("cosine", angles.cos(), persistent=False)
        self.register_buffer("sine", angles.sin(), persistent=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        length = values.shape[-2]
        first, second = values[..., ::2], values[..., 1::2]
        cosine = self.cosine[:length]
        sine = self.sine[:length]
        output = torch.stack(
            (first * cosine - second * sine, first * sine + second * cosine),
            dim=-1,
        )
        return output.flatten(-2)


class GatedFeedForward(nn.Module):
    def __init__(self, dimension: int, expansion: float = 4.0) -> None:
        super().__init__()
        hidden = int(dimension * expansion)
        hidden = math.ceil(hidden / 128) * 128
        self.gate = nn.Linear(dimension, hidden, bias=False)
        self.value = nn.Linear(dimension, hidden, bias=False)
        self.output = nn.Linear(hidden, dimension, bias=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.output(torch.nn.functional.silu(self.gate(values)) * self.value(values))


class TransformerBlock(nn.Module):
    def __init__(self, dimension: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.pre_attention = RMSNorm(dimension)
        self.attention = nn.MultiheadAttention(
            dimension,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.pre_mlp = RMSNorm(dimension)
        self.mlp = GatedFeedForward(dimension)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        normalized = self.pre_attention(values)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=mask,
            need_weights=False,
        )
        values = values + self.dropout(attended)
        return values + self.dropout(self.mlp(self.pre_mlp(values)))
