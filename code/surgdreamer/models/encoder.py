from dataclasses import dataclass

import torch
from torch import nn

from surgdreamer.models.layers import RMSNorm, TransformerBlock


@dataclass(frozen=True)
class EncoderShape:
    image_size: int = 224
    patch_size: int = 16
    tubelet_size: int = 2
    frames: int = 16
    dimension: int = 1024
    depth: int = 24
    heads: int = 16

    @property
    def spatial_tokens(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @property
    def temporal_tokens(self) -> int:
        return self.frames // self.tubelet_size

    @property
    def tokens(self) -> int:
        return self.spatial_tokens * self.temporal_tokens


class TubeletEmbedding(nn.Module):
    def __init__(self, shape: EncoderShape) -> None:
        super().__init__()
        self.shape = shape
        self.projection = nn.Conv3d(
            3,
            shape.dimension,
            kernel_size=(shape.tubelet_size, shape.patch_size, shape.patch_size),
            stride=(shape.tubelet_size, shape.patch_size, shape.patch_size),
            bias=False,
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim == 4:
            frames = frames.unsqueeze(2).expand(-1, -1, self.shape.frames, -1, -1)
        values = self.projection(frames)
        return values.flatten(2).transpose(1, 2)


class DenseVideoEncoder(nn.Module):
    def __init__(self, shape: EncoderShape | None = None) -> None:
        super().__init__()
        self.shape = shape or EncoderShape()
        self.embedding = TubeletEmbedding(self.shape)
        self.position = nn.Parameter(torch.zeros(1, self.shape.tokens, self.shape.dimension))
        self.blocks = nn.ModuleList(
            TransformerBlock(self.shape.dimension, self.shape.heads)
            for _ in range(self.shape.depth)
        )
        self.norm = RMSNorm(self.shape.dimension)
        self._initialize()

    def _initialize(self) -> None:
        torch.nn.init.trunc_normal_(self.position, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            if isinstance(module, nn.Conv3d):
                torch.nn.init.trunc_normal_(module.weight, std=0.02)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        values = self.embedding(frames)
        values = values + self.position[:, : values.shape[1]]
        for block in self.blocks:
            values = block(values)
        return self.norm(values)

    def load_frozen_state(self, state: dict[str, torch.Tensor]) -> None:
        self.load_state_dict(state, strict=True)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "DenseVideoEncoder":
        super().train(False)
        return self


def count_parameters(module: nn.Module) -> tuple[int, int]:
    trainable = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
    frozen = sum(parameter.numel() for parameter in module.parameters() if not parameter.requires_grad)
    return trainable, frozen
