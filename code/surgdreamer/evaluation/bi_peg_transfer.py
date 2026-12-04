from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class BiPegTransferSpecification:
    name: str = "BiPegTransfer"
    action_dimension: int = 14
    horizon: int = 250
    reward_scale: float = 1.0
    success_threshold: float = 0.95


class BiPegTransferProtocol:
    def __init__(self, specification: BiPegTransferSpecification | None = None) -> None:
        self.specification = specification or BiPegTransferSpecification()

    def clip_action(self, action: torch.Tensor) -> torch.Tensor:
        if action.shape[-1] != self.specification.action_dimension:
            raise ValueError("action dimension does not match task")
        return action.clamp(-1.0, 1.0)

    def normalize_observation(
        self,
        observation: torch.Tensor,
        mean: torch.Tensor,
        standard_deviation: torch.Tensor,
    ) -> torch.Tensor:
        return (observation - mean) / standard_deviation.clamp_min(1e-6)

    def success(self, trajectory: dict[str, torch.Tensor]) -> torch.Tensor:
        progress = trajectory["progress"]
        safety = trajectory.get("safety", torch.ones_like(progress))
        terminal = progress[..., -1] >= self.specification.success_threshold
        admissible = safety.amin(dim=-1) > 0.0
        return terminal & admissible

    def discounted_return(
        self,
        rewards: torch.Tensor,
        continuation: torch.Tensor,
        discount: float = 0.99,
    ) -> torch.Tensor:
        accumulator = rewards.new_zeros(rewards.shape[0])
        multiplier = rewards.new_ones(rewards.shape[0])
        for index in range(rewards.shape[1]):
            accumulator = accumulator + multiplier * rewards[:, index]
            multiplier = multiplier * discount * continuation[:, index]
        return accumulator

    def episode_statistics(
        self,
        successes: np.ndarray,
        returns: np.ndarray,
        lengths: np.ndarray,
    ) -> dict[str, float]:
        return {
            "success": float(np.mean(successes)),
            "return_mean": float(np.mean(returns)),
            "return_median": float(np.median(returns)),
            "length_mean": float(np.mean(lengths)),
            "length_median": float(np.median(lengths)),
        }

    def validate_trajectory(self, trajectory: dict[str, torch.Tensor]) -> None:
        required = {"observations", "actions", "rewards", "continuation", "progress"}
        missing = required.difference(trajectory)
        if missing:
            raise ValueError(f"trajectory missing fields: {sorted(missing)}")
        length = trajectory["actions"].shape[-2]
        if length > self.specification.horizon:
            raise ValueError("trajectory exceeds task horizon")
        if trajectory["actions"].shape[-1] != self.specification.action_dimension:
            raise ValueError("trajectory action dimension does not match task")
