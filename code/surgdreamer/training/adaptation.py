"""Building blocks for adaptation from labelled transitions and imagined rollouts."""

import torch
from torch import nn
from torch.nn import functional as F

from surgdreamer.models.policy import AlignmentHead, ImaginedPolicy
from surgdreamer.training.imagination import imagine, imagination_losses
from surgdreamer.training.pretrain import PretrainingSystem


@torch.no_grad()
def demonstration_codes(
    system: PretrainingSystem, current: torch.Tensor, following: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign demonstration transitions to the pretrained controllable-motion codes."""
    current_latent = system.encode(current)
    following_latent = system.encode(following)
    factors, _ = system.factoriser(following_latent - current_latent)
    indices = system.codebook(factors.controllable.mean(dim=1)).indices
    return current_latent, indices


def demonstration_losses(
    system: PretrainingSystem,
    policy: ImaginedPolicy,
    alignment: AlignmentHead,
    current: torch.Tensor,
    following: torch.Tensor,
    robot_actions: torch.Tensor,
) -> dict[str, torch.Tensor]:
    latent, indices = demonstration_codes(system, current, following)
    distribution = policy.distribution(latent)
    bc = -distribution.log_prob(indices).mean()
    action_fit = F.mse_loss(alignment(indices), robot_actions)
    return {"behavior_cloning": bc, "alignment": action_fit}


def interaction_losses(
    system: PretrainingSystem,
    policy: ImaginedPolicy,
    current_latent: torch.Tensor,
    next_latent: torch.Tensor,
    codes: torch.Tensor,
    rewards: torch.Tensor,
    continuation: torch.Tensor,
    discount: float = 0.99,
) -> dict[str, torch.Tensor]:
    """Fit reward/continuation and value heads from collected transitions."""
    # Detach the shared dynamics representation so only the downstream heads update.
    prediction = system.dynamics(current_latent.detach(), codes[:, None].expand(-1, current_latent.shape[1]))
    reward_loss = F.mse_loss(prediction.reward.mean(dim=1), rewards)
    continuation_loss = F.binary_cross_entropy_with_logits(
        prediction.continuation.mean(dim=1), continuation.float(),
    )
    with torch.no_grad():
        target = rewards + discount * continuation * policy.estimate_value(next_latent)
    value_loss = F.mse_loss(policy.estimate_value(current_latent.detach()), target)
    return {"reward": reward_loss, "continuation": continuation_loss, "value": value_loss}


def policy_imagination_losses(
    system: PretrainingSystem, policy: ImaginedPolicy, initial_latent: torch.Tensor,
    horizon: int = 15,
) -> dict[str, torch.Tensor]:
    return imagination_losses(imagine(system.dynamics, policy, initial_latent.detach(), horizon))


def downstream_parameters(system: PretrainingSystem, policy: ImaginedPolicy, alignment: AlignmentHead):
    """Freeze the pretrained path and expose only the Stage B heads."""
    system.requires_grad_(False)
    system.eval()
    system.dynamics.reward_head.requires_grad_(True)
    system.dynamics.continuation_head.requires_grad_(True)
    policy.requires_grad_(True)
    alignment.requires_grad_(True)
    return [p for module in (system, policy, alignment) for p in module.parameters() if p.requires_grad]
