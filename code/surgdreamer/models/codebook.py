import torch
from torch import nn
from torch.nn import functional as functional

from surgdreamer.types import QuantizedAction


class EntropyCodebook(nn.Module):
    def __init__(
        self,
        size: int,
        dimension: int,
        commitment_weight: float = 0.25,
        entropy_weight: float = 0.02,
    ) -> None:
        super().__init__()
        self.size = size
        self.dimension = dimension
        self.commitment_weight = commitment_weight
        self.entropy_weight = entropy_weight
        self.embedding = nn.Parameter(torch.empty(size, dimension))
        nn.init.uniform_(self.embedding, -1.0 / size, 1.0 / size)

    def distances(self, values: torch.Tensor) -> torch.Tensor:
        flat = values.reshape(-1, self.dimension)
        return (
            flat.square().sum(dim=1, keepdim=True)
            + self.embedding.square().sum(dim=1).unsqueeze(0)
            - 2.0 * flat @ self.embedding.t()
        )

    def forward(self, values: torch.Tensor) -> QuantizedAction:
        distances = self.distances(values)
        indices = distances.argmin(dim=-1)
        quantized = functional.embedding(indices, self.embedding).view_as(values)
        codebook_loss = functional.mse_loss(quantized, values.detach())
        commitment_loss = functional.mse_loss(values, quantized.detach())
        commitment = codebook_loss + self.commitment_weight * commitment_loss
        # Soft assignments provide a gradient for the usage entropy; hard
        # nearest-neighbour codes are retained in the forward pass.
        soft = functional.softmax(-distances, dim=-1)
        one_hot = functional.one_hot(indices, self.size).to(soft.dtype)
        probabilities = soft.mean(dim=0)
        entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum()
        straight_through = values + (quantized - values).detach()
        return QuantizedAction(
            straight_through,
            indices.view(values.shape[:-1]),
            commitment,
            -self.entropy_weight * entropy,
            (one_hot + soft - soft.detach()).view(*values.shape[:-1], self.size),
        )

    def perplexity(self, indices: torch.Tensor) -> torch.Tensor:
        probabilities = functional.one_hot(indices.reshape(-1), self.size).float().mean(dim=0)
        entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum()
        return entropy.exp()
