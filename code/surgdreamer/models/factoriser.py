import torch
from torch import nn
from torch.nn import functional as functional

from surgdreamer.models.layers import TransformerBlock
from surgdreamer.types import LatentFactors


class GlobalMotionHead(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.parameter_head = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, dimension // 2),
            nn.GELU(),
            nn.Linear(dimension // 2, 8),
        )
        self.projection = nn.Linear(8, dimension)

    def forward(self, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = delta.mean(dim=1)
        parameters = self.parameter_head(pooled)
        return self.projection(parameters).unsqueeze(1).expand_as(delta), parameters


class DeformationHead(nn.Module):
    def __init__(self, dimension: int, depth: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            TransformerBlock(dimension, max(1, dimension // 64)) for _ in range(depth)
        )
        self.output = nn.Linear(dimension, dimension)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        values = delta
        for block in self.blocks:
            values = block(values)
        values = self.output(values)
        if values.shape[1] > 2:
            kernel = values.transpose(1, 2)
            kernel = functional.avg_pool1d(kernel, kernel_size=3, stride=1, padding=1)
            values = kernel.transpose(1, 2)
        return values


class RCMProjector(nn.Module):
    def __init__(self, dimension: int, action_dimension: int) -> None:
        super().__init__()
        self.coordinates = nn.Linear(dimension, action_dimension)
        self.reconstruction = nn.Linear(action_dimension, dimension)
        self.fulcrum = nn.Parameter(torch.zeros(3))

    def forward(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coordinates = self.coordinates(residual)
        constrained = torch.cat(
            (
                torch.tanh(coordinates[..., :2]),
                coordinates[..., 2:3],
                torch.tanh(coordinates[..., 3:4]),
                coordinates[..., 4:],
            ),
            dim=-1,
        )
        return self.reconstruction(constrained), constrained


class RCMFactoriser(nn.Module):
    def __init__(self, dimension: int, depth: int = 4, action_dimension: int = 16) -> None:
        super().__init__()
        self.global_motion = GlobalMotionHead(dimension)
        self.deformation = DeformationHead(dimension, depth)
        self.rcm = RCMProjector(dimension, action_dimension)

    def forward(self, delta: torch.Tensor) -> tuple[LatentFactors, dict[str, torch.Tensor]]:
        global_motion, flow_parameters = self.global_motion(delta)
        remainder = delta - global_motion
        deformation = self.deformation(remainder)
        residual = remainder - deformation
        _, rcm_coordinates = self.rcm(residual)
        # Preserve delta = global + deformation + controllable exactly.
        controllable = residual
        factors = LatentFactors(global_motion, deformation, controllable)
        auxiliaries = {
            "flow_parameters": flow_parameters,
            "rcm_coordinates": rcm_coordinates,
            "residual": residual,
        }
        return factors, auxiliaries
