from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch


@dataclass(frozen=True)
class VideoRecord:
    path: Path
    start: int
    stop: int
    fps: float
    source: str


@dataclass(frozen=True)
class DemonstrationRecord:
    path: Path
    task: str
    seed: int
    length: int


class FramePair(NamedTuple):
    current: torch.Tensor
    following: torch.Tensor
    validity: torch.Tensor


class LatentFactors(NamedTuple):
    global_motion: torch.Tensor
    deformation: torch.Tensor
    controllable: torch.Tensor


class QuantizedAction(NamedTuple):
    values: torch.Tensor
    indices: torch.Tensor
    commitment: torch.Tensor
    entropy: torch.Tensor
    assignments: torch.Tensor


class WorldPrediction(NamedTuple):
    next_latent: torch.Tensor
    reward: torch.Tensor
    continuation: torch.Tensor


class PolicyOutput(NamedTuple):
    action: torch.Tensor
    log_probability: torch.Tensor
    entropy: torch.Tensor


class EvaluationSummary(NamedTuple):
    iqm: float
    lower: float
    upper: float
    profiles: torch.Tensor
