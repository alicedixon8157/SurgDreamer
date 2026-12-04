from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as functional
from torch.utils.data import DataLoader

from surgdreamer.losses.objectives import (
    deformation_smoothness,
    flow_homography,
    global_flow_loss,
    latent_prediction_loss,
    mutual_information_surrogate,
    rcm_consistency,
)
from surgdreamer.models.codebook import EntropyCodebook
from surgdreamer.models.dynamics import LatentDynamics
from surgdreamer.models.factoriser import RCMFactoriser
from surgdreamer.training.precision import autocast_context


@dataclass
class PretrainingState:
    step: int
    samples: int
    loss_sum: float


class PretrainingSystem(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        factoriser: RCMFactoriser,
        codebook: EntropyCodebook,
        dynamics: LatentDynamics,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.factoriser = factoriser
        self.codebook = codebook
        self.dynamics = dynamics
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True) -> "PretrainingSystem":
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            encoded = self.encoder(frames)
        if isinstance(encoded, tuple):
            encoded = encoded[0]
        return encoded

    def forward(
        self,
        current: torch.Tensor,
        following: torch.Tensor,
        shaft_lines: torch.Tensor,
        fulcrums: torch.Tensor,
        flow_points: torch.Tensor,
        observed_flow: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        current_latent = self.encode(current)
        following_latent = self.encode(following)
        delta = following_latent - current_latent
        factors, auxiliaries = self.factoriser(delta)
        # One latent action per transition, shared across spatial tokens.
        quantized = self.codebook(factors.controllable.mean(dim=1))
        assignments = quantized.assignments[:, None, :].expand(-1, current_latent.shape[1], -1)
        prediction = self.dynamics(current_latent, assignments)
        losses = {
            "prediction": latent_prediction_loss(prediction, following_latent),
            "flow": global_flow_loss(auxiliaries["flow_parameters"], flow_points, observed_flow),
            "smoothness": deformation_smoothness(factors.deformation),
            "rcm": rcm_consistency(
                shaft_lines, fulcrums,
                flow_homography(auxiliaries["flow_parameters"]).unsqueeze(1)
                if shaft_lines.ndim == 3 else flow_homography(auxiliaries["flow_parameters"]),
            ),
            "mutual_information": mutual_information_surrogate(factors),
            "commitment": quantized.commitment,
            "entropy": quantized.entropy,
        }
        losses["total"] = (
            losses["prediction"]
            + 0.2 * losses["flow"]
            + 0.05 * losses["smoothness"]
            + 0.5 * losses["rcm"]
            + 0.1 * losses["mutual_information"]
            + losses["commitment"]
            + losses["entropy"]
        )
        return losses


def pretraining_step(
    system: PretrainingSystem,
    batch: object,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    precision: str,
    accumulation: int,
    step: int,
) -> dict[str, float]:
    current = batch.current.to(device, non_blocking=True)
    following = batch.following.to(device, non_blocking=True)
    with autocast_context(device, precision):
        losses = system(
            current, following, batch.shaft_lines.to(device),
            batch.fulcrums.to(device), batch.flow_points.to(device), batch.observed_flow.to(device),
        )
        scaled_loss = losses["total"] / accumulation
    scaler.scale(scaled_loss).backward()
    if (step + 1) % accumulation == 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(system.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    return {name: float(value.detach()) for name, value in losses.items()}
