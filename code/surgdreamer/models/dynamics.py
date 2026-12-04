import torch
from torch import nn

from surgdreamer.models.layers import RMSNorm, TransformerBlock
from surgdreamer.types import WorldPrediction


class LatentDynamics(nn.Module):
    def __init__(
        self,
        latent_dimension: int,
        codebook_size: int,
        depth: int,
        heads: int,
        maximum_length: int = 512,
    ) -> None:
        super().__init__()
        self.action_embedding = nn.Embedding(codebook_size, latent_dimension)
        self.position = nn.Parameter(torch.zeros(1, maximum_length, latent_dimension))
        self.blocks = nn.ModuleList(
            TransformerBlock(latent_dimension, heads) for _ in range(depth)
        )
        self.norm = RMSNorm(latent_dimension)
        self.latent_head = nn.Linear(latent_dimension, latent_dimension)
        self.reward_head = nn.Sequential(
            nn.Linear(latent_dimension, latent_dimension // 2),
            nn.SiLU(),
            nn.Linear(latent_dimension // 2, 1),
        )
        self.continuation_head = nn.Linear(latent_dimension, 1)

    def forward(self, latent: torch.Tensor, actions: torch.Tensor) -> WorldPrediction:
        length = latent.shape[1]
        if actions.is_floating_point():
            if actions.shape != (*latent.shape[:-1], self.action_embedding.num_embeddings):
                raise ValueError("soft action assignments must have shape [batch, tokens, codebook_size]")
            action_features = actions @ self.action_embedding.weight
        else:
            action_features = self.action_embedding(actions)
        values = latent + action_features + self.position[:, :length]
        mask = torch.full((length, length), float("-inf"), device=latent.device)
        mask = torch.triu(mask, diagonal=1)
        for block in self.blocks:
            values = block(values, mask)
        values = self.norm(values)
        next_latent = self.latent_head(values)
        reward = self.reward_head(values).squeeze(-1)
        continuation = self.continuation_head(values).squeeze(-1)
        return WorldPrediction(next_latent, reward, continuation)
