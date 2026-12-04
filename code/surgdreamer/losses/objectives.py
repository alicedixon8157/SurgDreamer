from dataclasses import dataclass

import torch
from torch.nn import functional as functional

from surgdreamer.types import LatentFactors, WorldPrediction


@dataclass(frozen=True)
class LossWeights:
    prediction: float = 1.0
    flow: float = 0.2
    smoothness: float = 0.05
    rcm: float = 0.5
    mutual_information: float = 0.1
    behavior_cloning: float = 0.1
    imagined_return: float = 0.5
    value: float = 0.5


def latent_prediction_loss(prediction: WorldPrediction, target: torch.Tensor) -> torch.Tensor:
    return functional.mse_loss(prediction.next_latent, target.detach())


def flow_homography(parameters: torch.Tensor) -> torch.Tensor:
    """Map eight fitted parameters to an image homography around the identity."""
    if parameters.shape[-1] != 8:
        raise ValueError("a projective flow model requires eight parameters")
    one = torch.ones_like(parameters[..., 0])
    return torch.stack((
        one + parameters[..., 0], parameters[..., 1], parameters[..., 2],
        parameters[..., 3], one + parameters[..., 4], parameters[..., 5],
        parameters[..., 6], parameters[..., 7], one,
    ), dim=-1).reshape(*parameters.shape[:-1], 3, 3)


def global_flow_loss(
    parameters: torch.Tensor, points: torch.Tensor, observed_flow: torch.Tensor,
) -> torch.Tensor:
    """Fit image-space displacement at measured points using the global homography."""
    if points.shape != observed_flow.shape or points.shape[-1] != 2:
        raise ValueError("points and observed_flow must both have shape [batch, points, 2]")
    homography = flow_homography(parameters)
    homogeneous = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
    warped = homogeneous @ homography.transpose(-1, -2)
    denominator = warped[..., 2:]
    if torch.any(denominator.abs() < 1e-8):
        raise ValueError("camera homography maps a measured point to infinity")
    predicted_flow = warped[..., :2] / denominator - points
    return functional.mse_loss(predicted_flow, observed_flow)


def deformation_smoothness(values: torch.Tensor) -> torch.Tensor:
    if values.shape[1] < 2:
        return values.new_zeros(())
    first = values[:, 1:] - values[:, :-1]
    if first.shape[1] < 2:
        return first.square().mean()
    second = first[:, 1:] - first[:, :-1]
    return first.abs().mean() + second.square().mean()


def rcm_consistency(
    shaft_lines: torch.Tensor, fulcrums: torch.Tensor, camera_homography: torch.Tensor,
) -> torch.Tensor:
    """Squared image-plane distance from transported fulcrums to shaft lines.

    Lines and points are homogeneous (..., 3); homographies are (..., 3, 3).
    Broadcast leading axes, e.g. separate arm axes for bimanual examples.
    """
    if shaft_lines.shape[-1] != 3 or fulcrums.shape[-1] != 3 or camera_homography.shape[-2:] != (3, 3):
        raise ValueError("expected homogeneous lines, points and 3x3 homographies")
    transported = (camera_homography @ fulcrums.unsqueeze(-1)).squeeze(-1)
    scale = transported[..., 2]
    if torch.any(scale.abs() < 1e-8):
        raise ValueError("fulcrum transported to infinity")
    xy = transported[..., :2] / scale.unsqueeze(-1)
    line_normal = shaft_lines[..., :2].norm(dim=-1)
    if torch.any(line_normal < 1e-8):
        raise ValueError("shaft line has zero normal")
    distance = ((shaft_lines[..., :2] * xy).sum(dim=-1) + shaft_lines[..., 2]) / line_normal
    return distance.square().mean()


def cross_covariance(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left_flat = left.flatten(0, -2)
    right_flat = right.flatten(0, -2)
    left_flat = left_flat - left_flat.mean(dim=0)
    right_flat = right_flat - right_flat.mean(dim=0)
    denominator = max(1, left_flat.shape[0] - 1)
    return left_flat.t() @ right_flat / denominator


def mutual_information_surrogate(factors: LatentFactors) -> torch.Tensor:
    global_covariance = cross_covariance(factors.controllable, factors.global_motion)
    deformation_covariance = cross_covariance(factors.controllable, factors.deformation)
    return global_covariance.square().mean() + deformation_covariance.square().mean()


def behavior_cloning_loss(logits: torch.Tensor, expert_codes: torch.Tensor) -> torch.Tensor:
    return functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), expert_codes.reshape(-1))


def lambda_return(
    rewards: torch.Tensor,
    values: torch.Tensor,
    continuation: torch.Tensor,
    discount: float,
    mixing: float,
) -> torch.Tensor:
    bootstrap = values[:, -1]
    returns = []
    for index in reversed(range(rewards.shape[1])):
        next_value = values[:, index + 1] if index + 1 < values.shape[1] else bootstrap
        bootstrap = rewards[:, index] + discount * continuation[:, index] * (
            (1.0 - mixing) * next_value + mixing * bootstrap
        )
        returns.append(bootstrap)
    return torch.stack(list(reversed(returns)), dim=1)
