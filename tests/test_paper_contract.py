import numpy as np
import pytest
import torch
from torch import nn

from surgdreamer.evaluation.aggregate import RunResult, task_seed_matrix
from surgdreamer.losses.objectives import rcm_consistency
from surgdreamer.metrics.statistics import interquartile_mean
from surgdreamer.models.codebook import EntropyCodebook
from surgdreamer.models.dynamics import LatentDynamics
from surgdreamer.models.factoriser import RCMFactoriser
from surgdreamer.models.policy import AlignmentHead, ImaginedPolicy
from surgdreamer.training.adaptation import (
    demonstration_losses, downstream_parameters, interaction_losses, policy_imagination_losses,
)
from surgdreamer.training.pretrain import PretrainingSystem


def system():
    return PretrainingSystem(
        nn.Linear(8, 8), RCMFactoriser(8, depth=1, action_dimension=6),
        EntropyCodebook(4, 8), LatentDynamics(8, 4, depth=1, heads=2),
    )


def test_pretraining_preserves_factorisation_and_gradient_paths():
    torch.manual_seed(1)
    model = system()
    model.train()
    assert not model.encoder.training
    current, following = torch.randn(3, 4, 8), torch.randn(3, 4, 8)
    delta = model.encode(following) - model.encode(current)
    factors, _ = model.factoriser(delta)
    torch.testing.assert_close(factors.global_motion + factors.deformation + factors.controllable, delta)
    lines = torch.tensor([[0., 1., 0.]]).expand(3, -1)
    fulcrums = torch.tensor([[0., 0., 1.]]).expand(3, -1)
    flow_points, observed_flow = torch.zeros(3, 4, 2), torch.zeros(3, 4, 2)
    losses = model(current, following, lines, fulcrums, flow_points, observed_flow)
    model.zero_grad()
    losses["prediction"].backward(retain_graph=True)
    assert model.factoriser.global_motion.parameter_head[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.encoder.parameters())
    model.zero_grad()
    losses["flow"].backward(retain_graph=True)
    assert model.factoriser.global_motion.parameter_head[-1].weight.grad.abs().sum() > 0
    model.zero_grad()
    losses["entropy"].backward()
    assert model.codebook.embedding.grad.abs().sum() > 0


def test_projective_geometry_transports_each_fulcrum():
    lines = torch.tensor([[[1., 0., -2.], [0., 1., -3.]]])
    points = torch.tensor([[[0., 0., 1.], [0., 0., 1.]]])
    transform = torch.tensor([[[[1., 0., 2.], [0., 1., 3.], [0., 0., 1.]]]])
    torch.testing.assert_close(rcm_consistency(lines, points, transform), torch.tensor(0.))
    assert rcm_consistency(lines, points, torch.eye(3)).item() > 0


def test_adaptation_uses_code_actions_and_trains_heads():
    torch.manual_seed(2)
    model = system()
    policy, alignment = ImaginedPolicy(8, 4, depth=1, heads=2), AlignmentHead(4, 3, 8)
    downstream_parameters(model, policy, alignment)
    current, following = torch.randn(3, 4, 8), torch.randn(3, 4, 8)
    losses = demonstration_losses(model, policy, alignment, current, following, torch.randn(3, 3))
    (0.1 * losses["behavior_cloning"] + losses["alignment"]).backward()
    assert policy.logits.weight.grad.abs().sum() > 0
    assert alignment.embedding.weight.grad.abs().sum() > 0
    assert not any(p.grad is not None for p in model.encoder.parameters())
    current_latent = model.encode(current)
    codes = policy(current_latent).action
    assert codes.dtype == torch.long and codes.shape == (3,)
    losses = interaction_losses(model, policy, current_latent, model.encode(following), codes,
                                torch.randn(3), torch.ones(3))
    sum(losses.values()).backward()
    assert model.dynamics.reward_head[-1].weight.grad.abs().sum() > 0
    imagined = policy_imagination_losses(model, policy, current_latent, horizon=15)
    assert torch.isfinite(imagined["total"])
    imagined["total"].backward()


def test_iqm_fractional_boundaries_and_invalid_result_grids():
    assert interquartile_mean(np.array([0., 1., 2.])) == pytest.approx(1.)
    assert interquartile_mean(np.array([0., 0., 0., 10., 10.])) == pytest.approx(3.)
    with pytest.raises(ValueError, match="no results"):
        task_seed_matrix([], "surgdreamer", 25)
    row = RunResult("surgdreamer", "task", 1, 25, 0.5)
    with pytest.raises(ValueError, match="duplicate"):
        task_seed_matrix([row, row], "surgdreamer", 25)
