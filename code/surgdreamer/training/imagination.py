from dataclasses import dataclass

import torch
from torch import nn

from surgdreamer.losses.objectives import lambda_return
from surgdreamer.models.dynamics import LatentDynamics
from surgdreamer.models.policy import ImaginedPolicy


@dataclass(frozen=True)
class ImaginedBatch:
    latents: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    continuation: torch.Tensor
    log_probabilities: torch.Tensor
    entropy: torch.Tensor
    values: torch.Tensor


def imagine(
    dynamics: LatentDynamics,
    policy: ImaginedPolicy,
    initial: torch.Tensor,
    horizon: int,
) -> ImaginedBatch:
    latent = initial
    latents = []
    actions = []
    rewards = []
    continuation = []
    log_probabilities = []
    entropies = []
    values = []
    for _ in range(horizon):
        policy_output = policy(latent)
        codes = policy_output.action[:, None].expand(-1, latent.shape[1])
        prediction = dynamics(latent, codes)
        latent = prediction.next_latent
        latents.append(latent.mean(dim=1))
        actions.append(policy_output.action)
        rewards.append(prediction.reward.mean(dim=1))
        continuation.append(torch.sigmoid(prediction.continuation).mean(dim=1))
        log_probabilities.append(policy_output.log_probability)
        entropies.append(policy_output.entropy)
        values.append(policy.estimate_value(latent))
    return ImaginedBatch(
        torch.stack(latents, dim=1),
        torch.stack(actions, dim=1),
        torch.stack(rewards, dim=1),
        torch.stack(continuation, dim=1),
        torch.stack(log_probabilities, dim=1),
        torch.stack(entropies, dim=1),
        torch.stack(values, dim=1),
    )


def imagination_losses(batch: ImaginedBatch) -> dict[str, torch.Tensor]:
    returns = lambda_return(
        batch.rewards,
        batch.values,
        batch.continuation,
        discount=0.99,
        mixing=0.95,
    )
    advantage = returns.detach() - batch.values
    actor = -(batch.log_probabilities * advantage.detach()).mean()
    critic = 0.5 * advantage.square().mean()
    entropy = -0.001 * batch.entropy.mean()
    return {
        "actor": actor,
        "critic": critic,
        "entropy": entropy,
        "total": actor + critic + entropy,
    }
