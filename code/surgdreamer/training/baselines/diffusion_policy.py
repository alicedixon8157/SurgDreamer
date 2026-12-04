from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class DiffusionPolicySettings:
    name: str = "diffusion_policy"
    learning_rate: float = 0.00000400
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    interaction_budget: int = 100000
    evaluation_episodes: int = 100
    seeds: int = 8


class DiffusionPolicyRegistry:
    def __init__(self, settings: DiffusionPolicySettings | None = None) -> None:
        self.settings = settings or DiffusionPolicySettings()

    def optimizer(self, module: nn.Module) -> torch.optim.Optimizer:
        decay = []
        no_decay = []
        for name, parameter in module.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.ndim < 2 or name.endswith("bias"):
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        groups = [
            {"params": decay, "weight_decay": self.settings.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            groups,
            lr=self.settings.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

    def validate_budget(self, interactions: int, episodes: int, seeds: int) -> None:
        if interactions != self.settings.interaction_budget:
            raise ValueError("interaction budget does not match protocol")
        if episodes != self.settings.evaluation_episodes:
            raise ValueError("evaluation episode count does not match protocol")
        if seeds != self.settings.seeds:
            raise ValueError("seed count does not match protocol")

    def parameter_groups(self, module: nn.Module) -> dict[str, int]:
        trainable = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
        frozen = sum(parameter.numel() for parameter in module.parameters() if not parameter.requires_grad)
        return {"trainable": trainable, "frozen": frozen, "total": trainable + frozen}

    def clip_gradients(self, module: nn.Module) -> torch.Tensor:
        parameters = [parameter for parameter in module.parameters() if parameter.grad is not None]
        if not parameters:
            return torch.zeros(())
        return torch.nn.utils.clip_grad_norm_(parameters, self.settings.gradient_clip)
