
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import GaussianDistribution
from rsl_rl.storage import RolloutStorage
from scipy.integrate import quad
from scipy.stats import ncx2
from tensordict import TensorDict
from torch.distributions import Normal

from manipulation.tasks.kestrel.core.rl.model.action_distribution import (
    SqrtGaussianDistribution,
)
from manipulation.tasks.kestrel.core.rl.model.action_mapping import (
    ACTION_GROUP_SIZES,
    log_abs_det_jacobian,
    transform_actions,
)

# 6 palm (two 3-d balls) + 22 joint-target increments + 22 feed-forward increments (scalar groups 2..45).
DIM = 50


def _distribution(mean=None, std=0.35, **kwargs):
    if mean is None:
        mean = torch.zeros(1, DIM, dtype=torch.float64)
    mean = torch.as_tensor(mean, dtype=torch.float64)
    distribution = SqrtGaussianDistribution(DIM, **kwargs).double()
    with torch.no_grad():
        distribution.log_std_param.copy_(torch.as_tensor(std, dtype=torch.float64).expand(DIM).log())
    distribution.update(mean)
    return distribution


def test_map_preserves_directions_small_actions_and_independent_group_bounds():
    latent = torch.zeros(3, DIM, dtype=torch.float64)
    latent[0, :6] = torch.tensor([2, 2, 0, 0, 3, 4])
    latent[0, 6:] = 2
    latent[1] = 1e-8
    action = transform_actions(latent)
    torch.testing.assert_close(action[0, :3], torch.tensor([2 / 3, 2 / 3, 0], dtype=torch.float64))
    torch.testing.assert_close(action[0, 3:6], torch.tensor([0, 3, 4], dtype=torch.float64) / math.sqrt(26))
    # Joint-target and feed-forward increments: 44 independent scalars clipped to one full increment (f0fd7c256).
    torch.testing.assert_close(action[0, 6:], torch.ones(44, dtype=torch.float64))
    assert (action[:, :3].norm(dim=-1) < 1).all()
    assert (action[:, 3:6].norm(dim=-1) < 1).all()
    assert (action[:, 6:].abs() <= 1).all()
    torch.testing.assert_close(action[1], latent[1], atol=1e-22, rtol=1e-14)
    torch.testing.assert_close(action[2], latent[2], atol=0, rtol=0)
    jacobian = torch.autograd.functional.jacobian(transform_actions, latent[2])
    torch.testing.assert_close(jacobian, torch.eye(DIM, dtype=torch.float64), rtol=0, atol=0)


@pytest.mark.parametrize("dtype,magnitude", [(torch.float32, 1e30), (torch.float64, 1e200)])
def test_mapping_and_jacobian_avoid_overflow_for_finite_large_latents(dtype, magnitude):
    latent = torch.full((2, DIM), magnitude, dtype=dtype, requires_grad=True)
    action, log_jacobian = transform_actions(latent), log_abs_det_jacobian(latent)
    assert torch.isfinite(action).all()
    assert torch.isfinite(log_jacobian).all()
    assert (action[:, :6].abs() <= 1).all()
    gradient, = torch.autograd.grad(action.sum() + log_jacobian.sum(), latent)
    assert torch.isfinite(gradient).all()


def test_mapping_exports_with_torchscript():
    latent = torch.randn(4, DIM)
    scripted = torch.jit.script(transform_actions)
    torch.testing.assert_close(scripted(latent), transform_actions(latent), rtol=0, atol=0)


def test_analytic_log_density_matches_full_independent_autograd_jacobian():
    # The clipped scalars inside their unit range (the map's Jacobian is singular beyond it; PPO scores the latent).
    latent = torch.cat((torch.linspace(-2.0, 3.0, 6, dtype=torch.float64),
                        torch.linspace(-0.9, 0.9, DIM - 6, dtype=torch.float64)))
    distribution = _distribution(std=torch.linspace(0.1, 2.8, DIM))
    jacobian = torch.autograd.functional.jacobian(transform_actions, latent)
    sign, logdet = torch.linalg.slogdet(jacobian)
    assert sign == 1
    torch.testing.assert_close(log_abs_det_jacobian(latent).sum(), logdet, atol=1e-12, rtol=1e-12)
    expected = Normal(distribution.mean, distribution.std).log_prob(latent).sum(-1) - logdet
    torch.testing.assert_close(distribution.log_prob(latent), expected, atol=1e-12, rtol=1e-12)
    # The determinant must use a joint 3-D correction, not three scalar ones.
    assert not torch.isclose(log_abs_det_jacobian(latent)[0], -1.5 * latent[:3].square().log1p().sum())


def test_ppo_density_ratios_and_kl_equal_latent_gaussian_values():
    old = _distribution(std=2.8)
    new = _distribution(mean=torch.full((1, DIM), 0.03), std=2.7)
    latent = torch.linspace(-20, 20, 2 * DIM, dtype=torch.float64).reshape(2, DIM)
    expected_ratio = Normal(new.mean, new.std).log_prob(latent).sum(-1) - Normal(old.mean, old.std).log_prob(latent).sum(-1)
    torch.testing.assert_close(new.log_prob(latent) - old.log_prob(latent), expected_ratio, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close((old.log_prob(latent) - old.log_prob(latent)).exp(), torch.ones(2, dtype=torch.float64), atol=0, rtol=0)
    expected_kl = torch.distributions.kl_divergence(Normal(old.mean, old.std), Normal(new.mean, new.std)).sum(-1)
    torch.testing.assert_close(old.kl_divergence(old.params, new.params), expected_kl)


def test_latent_storage_export_required_checkpoint_contract_and_entropy_rng():
    distribution = _distribution(std=2.8)
    mean = torch.linspace(-2, 2, DIM, dtype=torch.float64).unsqueeze(0)
    distribution.update(mean)
    torch.manual_seed(31)
    expected = Normal(mean, distribution.std).sample()
    torch.manual_seed(31)
    assert torch.equal(distribution.sample(), expected)
    assert torch.equal(distribution.deterministic_output(mean), mean)
    assert torch.equal(distribution.as_deterministic_output_module()(mean), mean)
    assert torch.equal(distribution.deterministic_action(mean), transform_actions(mean))
    state = copy.deepcopy(distribution.state_dict())
    assert set(state) == {"log_std_param", "action_group_sizes"}
    assert state["action_group_sizes"].tolist() == list(ACTION_GROUP_SIZES)
    with pytest.raises(RuntimeError, match="action_group_sizes"):
        distribution.load_state_dict(GaussianDistribution(DIM, std_type="log").state_dict(), strict=True)
    distribution.load_state_dict(state, strict=True)
    rng = torch.get_rng_state().clone()
    assert torch.equal(distribution.entropy, distribution.entropy)
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("mu,std", [(0.0, 0.01), (0.0, 2.8), (1.2, 0.35), (-3.0, 3.0), (10.0, 100.0)])
def test_scalar_entropy_is_the_latent_gaussians_at_any_mean(mu, std):
    """The clipped scalar groups carry the plain latent Gaussian entropy, no map term (f0fd7c256), each at its own std:
    the joint-target groups at ``std``, the feed-forward groups at twice it."""
    mean = torch.full((1, DIM), mu, dtype=torch.float64)
    stds = torch.full((DIM,), std, dtype=torch.float64)
    stds[28:] = 2 * std
    distribution = _distribution(mean, stds)
    # First and last joint-target group, first and last feed-forward group.
    for group, sigma in ((2, std), (23, std), (24, 2 * std), (45, 2 * std)):
        reference = math.log(sigma) + 0.5 * math.log(2 * math.pi * math.e)
        torch.testing.assert_close(distribution.entropy_per_group[0, group], torch.tensor(reference, dtype=torch.float64),
                                   rtol=0, atol=1e-12)


def test_entropy_equals_the_expected_negative_log_density_with_feedforward():
    generator = torch.Generator().manual_seed(7)
    mean = torch.randn(1, 50, generator=generator, dtype=torch.float64) * 2.0
    distribution = SqrtGaussianDistribution(50).double()
    with torch.no_grad():
        distribution.log_std_param.copy_((torch.rand(50, generator=generator, dtype=torch.float64) + 0.2).log())
    distribution.update(mean.expand(200_000, 50))
    latent = mean + distribution.std * torch.randn(200_000, 50, generator=generator, dtype=torch.float64)
    log_density = distribution.log_prob(latent)
    estimate, error = -log_density.mean(), log_density.std() / math.sqrt(latent.shape[0])
    assert abs(float(distribution.entropy[0] - estimate)) < 4.0 * float(error)


@pytest.mark.parametrize("std", [0.05, 0.35, 2.8, 20.0])
def test_vector_entropy_matches_noncentral_chi_squared_density_integral(std):
    mean = torch.zeros(1, DIM, dtype=torch.float64)
    mean[0, :3] = torch.tensor([0.2, -0.4, 0.6]) * std
    distribution = _distribution(mean, std)
    noncentrality = (mean[0, :3].square().sum() / std ** 2).item()
    correction = quad(lambda value: math.log1p(std ** 2 * value) * ncx2.pdf(value, 3, noncentrality), 0, np.inf, epsabs=1e-10)[0]
    reference = 3 * (math.log(std) + 0.5 * math.log(2 * math.pi * math.e)) - 2.5 * correction
    torch.testing.assert_close(distribution.entropy_per_group[0, 0], torch.tensor(reference, dtype=torch.float64), rtol=0, atol=1e-8)


def test_anisotropic_vector_entropy_and_gradients_match_independent_qmc():
    mean = torch.zeros(1, DIM, dtype=torch.float64)
    mean[0, 3:6] = torch.tensor([0.7, -1.2, 0.3])
    mean.requires_grad_()
    std = torch.full((DIM,), 0.35, dtype=torch.float64)
    std[3:6] = torch.tensor([2.8, 0.15, 1.2])
    distribution = _distribution(mean, std)
    entropy = distribution.entropy_per_group[0, 1]
    actual_gradients = torch.autograd.grad(entropy, (mean, distribution.log_std_param))
    # Independent reparameterized action-space expectation; no Laplace formula.
    uniform = torch.quasirandom.SobolEngine(3, scramble=True, seed=73).draw_base2(19).double()
    z = Normal(0.0, 1.0).icdf(uniform)
    u = mean.detach()[0, 3:6] + std[3:6] * z
    squared_length = u.square().sum(-1)
    reference = Normal(mean.detach()[0, 3:6], std[3:6]).entropy().sum() - 2.5 * squared_length.log1p().mean()
    mean_gradient = -5 * (u / (1 + squared_length[:, None])).mean(0)
    logstd_gradient = 1 - 5 * (u * std[3:6] * z / (1 + squared_length[:, None])).mean(0)
    torch.testing.assert_close(entropy, reference, atol=5e-5, rtol=0)
    torch.testing.assert_close(actual_gradients[0][0, 3:6], mean_gradient, atol=5e-5, rtol=0)
    torch.testing.assert_close(actual_gradients[1][3:6], logstd_gradient, atol=5e-5, rtol=0)
    torch.testing.assert_close(actual_gradients[0][0, :3], torch.zeros(3, dtype=torch.float64), atol=0, rtol=0)


def test_entropy_gradients_match_finite_difference_with_weighted_rows_and_groups():
    mean = torch.linspace(-1.0, 2.0, 2 * DIM, dtype=torch.float64).reshape(2, DIM).requires_grad_()
    std = torch.linspace(0.15, 2.8, DIM, dtype=torch.float64)
    weights = torch.linspace(-0.4, 1.3, 2 * 46, dtype=torch.float64).reshape(2, 46)
    distribution = _distribution(mean, std)
    gradients = torch.autograd.grad((distribution.entropy_per_group * weights).sum(), (mean, distribution.log_std_param))
    step = 1e-5
    # Palm balls, a joint-target and two feed-forward scalars.
    for index in (0, 4, 7, 27, 28, 49):
        plus, minus = mean.detach().clone(), mean.detach().clone()
        plus[1, index] += step
        minus[1, index] -= step
        reference = ((_distribution(plus, std).entropy_per_group - _distribution(minus, std).entropy_per_group) * weights).sum() / (2 * step)
        torch.testing.assert_close(gradients[0][1, index], reference, atol=2e-8, rtol=1e-7)
        plus_std, minus_std = std.clone(), std.clone()
        plus_std[index] *= math.exp(step)
        minus_std[index] *= math.exp(-step)
        reference = ((_distribution(mean.detach(), plus_std).entropy_per_group - _distribution(mean.detach(), minus_std).entropy_per_group) * weights).sum() / (2 * step)
        torch.testing.assert_close(gradients[1][index], reference, atol=2e-8, rtol=1e-7)


@pytest.mark.parametrize("std", [1e-5, 100.0, 1e6])
def test_entropy_and_gradients_remain_finite_and_large_palm_std_is_not_rewarded(std):
    mean = torch.zeros(1, DIM, dtype=torch.float64, requires_grad=True)
    distribution = _distribution(mean, std)
    entropy = distribution.entropy.sum()
    gradients = torch.autograd.grad(entropy, (mean, distribution.log_std_param))
    assert torch.isfinite(entropy)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    # The palm's sqrt balls penalize a large std; the clipped scalars' plain Gaussian entropy has slope 1 in the log std
    # (f0fd7c256).
    if std >= 100:
        assert (gradients[1][:6] < 0).all()
    torch.testing.assert_close(gradients[1][6:], torch.ones(DIM - 6, dtype=torch.float64), rtol=0, atol=1e-12)


def test_quadrature_chunks_agree_without_retaining_quadrature_axis():
    outputs = []
    for chunk_size in (1, 8, 128):
        mean = torch.linspace(-1, 1, 2 * DIM, dtype=torch.float64).reshape(2, DIM).requires_grad_()
        distribution = _distribution(mean, 2.8, entropy_quadrature_chunk_size=chunk_size)
        saved_shapes = []
        def pack(tensor):
            saved_shapes.append(tensor.shape)
            return tensor
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            entropy = distribution.entropy
            gradients = torch.autograd.grad(entropy.sum(), (mean, distribution.log_std_param))
        outputs.append((entropy, *gradients))
        assert all(math.prod(shape) <= mean.numel() for shape in saved_shapes)
    for output in outputs[1:]:
        for actual, expected in zip(output, outputs[0], strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


def test_real_rsl_ppo_rollout_and_update_use_latents_with_corrected_density():
    torch.manual_seed(11)
    obs = TensorDict({"policy": torch.randn(7, 4)}, [7])
    groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = MLPModel(obs, groups, "actor", DIM, hidden_dims=[8], distribution_cfg={
        "class_name": "manipulation.tasks.kestrel.core.rl.model.action_distribution:SqrtGaussianDistribution",
        "init_std": 2.8,
    })
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[8])
    storage = RolloutStorage("rl", 7, 4, obs, [DIM], "cpu")
    algorithm = PPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=2,
                    learning_rate=3e-4, desired_kl=0.02, entropy_coef=0.005)
    with torch.inference_mode():
        for _ in range(4):
            latent = algorithm.act(obs)
            bounded = transform_actions(latent)
            algorithm.process_env_step(obs, -(bounded - 0.2).square().sum(-1), torch.zeros(7, dtype=torch.bool), {})
        algorithm.compute_returns(obs)
    assert (storage.actions.abs() > 1).any()
    before = actor.distribution.log_std_param.detach().clone()
    losses = algorithm.update()
    assert all(math.isfinite(value) for value in losses.values())
    assert all(torch.isfinite(parameter).all() for parameter in actor.parameters())
    assert not torch.equal(before, actor.distribution.log_std_param)


@pytest.mark.parametrize("kwargs", [
    {"init_std": 0}, {"init_std": float("nan")}, {"entropy_quadrature_points": 16},
    {"entropy_quadrature_points": 32.5}, {"entropy_quadrature_chunk_size": 0},
])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        SqrtGaussianDistribution(DIM, **kwargs)


def test_wrong_action_dimensions_and_legacy_modes_are_rejected():
    # Only the 50-dim (floating) and 51-dim (FR3 arm) maps exist: the former 28-dim (no feed-forward) action is refused
    # like any other width.
    for width in (3, 28, 49, 52):
        with pytest.raises(ValueError, match="50"):
            SqrtGaussianDistribution(width)
        with pytest.raises(ValueError, match="50"):
            transform_actions(torch.zeros(width))
        with pytest.raises(ValueError, match="50"):
            log_abs_det_jacobian(torch.zeros(2, width))
    with pytest.raises(TypeError):
        SqrtGaussianDistribution(DIM, std_type="scalar")
    with pytest.raises(TypeError):
        SqrtGaussianDistribution(DIM, correct_entropy=False)
    with pytest.raises(TypeError):
        SqrtGaussianDistribution(DIM, feedforward_gain=2.0 / 7.0)


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("invalid", ["missing", "values", "shape", "dtype"])
def test_checkpoint_contract_validation_cannot_be_bypassed(strict, invalid):
    distribution = _distribution()
    state = copy.deepcopy(distribution.state_dict())
    if invalid == "missing":
        del state["action_group_sizes"]
    elif invalid == "values":
        state["action_group_sizes"][0] = 1
    elif invalid == "shape":
        state["action_group_sizes"] = state["action_group_sizes"][:-1]
    else:
        state["action_group_sizes"] = state["action_group_sizes"].float()
    before = copy.deepcopy(distribution.state_dict())
    with pytest.raises(RuntimeError, match="exact action group contract"):
        distribution.load_state_dict(state, strict=strict)
    for key, value in before.items():
        torch.testing.assert_close(distribution.state_dict()[key], value, atol=0, rtol=0)
