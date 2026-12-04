from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DemonstrationEfficiencyMeasurement:
    value: torch.Tensor
    weight: torch.Tensor
    valid: torch.Tensor


class DemonstrationEfficiencyAccumulator:
    def __init__(self) -> None:
        self.total = torch.zeros(())
        self.weight = torch.zeros(())
        self.minimum = torch.full((), float("inf"))
        self.maximum = torch.full((), float("-inf"))
        self.count = 0

    def update(self, measurement: DemonstrationEfficiencyMeasurement) -> None:
        selected = measurement.valid.bool()
        values = measurement.value[selected]
        weights = measurement.weight[selected]
        if values.numel() == 0:
            return
        self.total = self.total.to(values.device) + (values * weights).sum()
        self.weight = self.weight.to(values.device) + weights.sum()
        self.minimum = torch.minimum(self.minimum.to(values.device), values.amin())
        self.maximum = torch.maximum(self.maximum.to(values.device), values.amax())
        self.count += values.numel()

    def mean(self) -> torch.Tensor:
        return self.total / self.weight.clamp_min(1e-12)

    def range(self) -> torch.Tensor:
        if self.count == 0:
            return torch.zeros(())
        return self.maximum - self.minimum

    def state_dict(self) -> dict[str, torch.Tensor | int]:
        return {
            "total": self.total,
            "weight": self.weight,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "count": self.count,
        }

    def load_state_dict(self, state: dict[str, torch.Tensor | int]) -> None:
        self.total = state["total"]
        self.weight = state["weight"]
        self.minimum = state["minimum"]
        self.maximum = state["maximum"]
        self.count = int(state["count"])


def weighted_demonstration_efficiency(
    values: torch.Tensor,
    weights: torch.Tensor | None = None,
    validity: torch.Tensor | None = None,
) -> DemonstrationEfficiencyMeasurement:
    if weights is None:
        weights = torch.ones_like(values)
    if validity is None:
        validity = torch.isfinite(values)
    if values.shape != weights.shape or values.shape != validity.shape:
        raise ValueError("measurement tensors must have identical shapes")
    return DemonstrationEfficiencyMeasurement(values, weights, validity)
