import torch
from torch import nn
from torch.distributions import Categorical

from surgdreamer.models.layers import TransformerBlock
from surgdreamer.types import PolicyOutput


class AlignmentHead(nn.Module):
    def __init__(self, codebook_size: int, action_dimension: int, hidden: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(codebook_size, hidden)
        self.network = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, action_dimension),
        )

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return self.network(self.embedding(indices))


class ImaginedPolicy(nn.Module):
    def __init__(
        self,
        latent_dimension: int,
        codebook_size: int,
        depth: int = 6,
        heads: int = 8,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            TransformerBlock(latent_dimension, heads) for _ in range(depth)
        )
        self.logits = nn.Linear(latent_dimension, codebook_size)
        self.value = nn.Linear(latent_dimension, 1)

    def distribution(self, latent: torch.Tensor) -> Categorical:
        values = latent
        for block in self.blocks:
            values = block(values)
        return Categorical(logits=self.logits(values.mean(dim=1)))

    def forward(self, latent: torch.Tensor, deterministic: bool = False) -> PolicyOutput:
        distribution = self.distribution(latent)
        action = distribution.logits.argmax(dim=-1) if deterministic else distribution.sample()
        return PolicyOutput(action, distribution.log_prob(action), distribution.entropy())

    def estimate_value(self, latent: torch.Tensor) -> torch.Tensor:
        values = latent
        for block in self.blocks:
            values = block(values)
        return self.value(values.mean(dim=1)).squeeze(-1)
