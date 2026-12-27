from __future__ import annotations

import copy
import math

import pytest
import torch

from manipulation.tasks.kestrel.core.targets.target_sampling import (
    TARGET_SAMPLING_UNIFORM_MIX,
    TARGET_SUCCESS_EMA_EPISODES,
    FailureWeightedTargetSampler,
)


def _set_rates(sampler, rates):
    state = sampler.state_dict()
    state['success_ema'] = rates
    state['outcomes'] = [4096] * len(rates)
    sampler.load_state_dict(state)

@pytest.mark.parametrize('rates', ([0.0] * 3, [1.0] * 3, [0.5] * 3))
def test_equal_success_rates_are_uniform_and_finite(rates):
    sampler = FailureWeightedTargetSampler((1, 2, 3), 'cpu')
    _set_rates(sampler, rates)
    torch.testing.assert_close(sampler.probabilities(), torch.full((3,), 1.0 / 3, dtype=torch.float64))

def test_lower_success_gets_more_trials_with_minimum_coverage():
    sampler = FailureWeightedTargetSampler((1, 2, 3), 'cpu')
    _set_rates(sampler, [0.9, 0.5, 0.1])
    torch.testing.assert_close(sampler.probabilities(), torch.tensor([0.12, 1.0 / 3, 41.0 / 75], dtype=torch.float64))
    _set_rates(sampler, [1.0, 1.0, 0.0])
    assert torch.all(sampler.probabilities() >= TARGET_SAMPLING_UNIFORM_MIX / 3)
    assert sampler.probabilities().sum().item() == pytest.approx(1.0)

def test_ema_uses_target_episode_counts_not_reset_batch_size():
    sampler = FailureWeightedTargetSampler((3, 1), 'cpu')
    slots = torch.zeros(TARGET_SUCCESS_EMA_EPISODES, dtype=torch.long)
    sampler.update(slots, torch.ones_like(slots, dtype=torch.bool))
    assert sampler.success_ema.tolist() == pytest.approx([0.65, 0.5])
    assert sampler.outcomes.tolist() == [1024, 0]
    sampler.update(slots, torch.zeros_like(slots, dtype=torch.bool))
    assert sampler.success_ema.tolist() == pytest.approx([0.455, 0.5])
    assert sampler.probabilities()[0] > sampler.probabilities()[1]

def test_large_vectorized_update_matches_split_updates():
    generator = torch.Generator().manual_seed(42)
    slots = torch.randint(3, (13057,), generator=generator)
    outcomes = torch.rand(13057, generator=generator) < 0.7
    whole = FailureWeightedTargetSampler((3, 1, 2), 'cpu')
    split = FailureWeightedTargetSampler((3, 1, 2), 'cpu')
    whole.update(slots, outcomes)
    for start, end in ((0, 13), (13, 1024), (1024, 8192), (8192, 13057)):
        split.update(slots[start:end], outcomes[start:end])
    torch.testing.assert_close(whole.success_ema, split.success_ema, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(whole.outcomes, split.outcomes)


def test_many_interleaved_targets_preserve_per_target_outcome_order():
    generator = torch.Generator().manual_seed(17)
    count = 3078
    slots = torch.randint(count, (8192,), generator=generator)
    outcomes = torch.rand(len(slots), generator=generator) < 0.4
    sampler = FailureWeightedTargetSampler(tuple(range(1, count + 1)), 'cpu')
    expected = [0.5] * count
    expected_counts = [0] * count
    decay = math.exp(math.log1p(-0.3) / TARGET_SUCCESS_EMA_EPISODES)
    for slot, outcome in zip(slots.tolist(), outcomes.tolist(), strict=True):
        expected[slot] = decay * expected[slot] + (1.0 - decay) * int(outcome)
        expected_counts[slot] += 1
    sampler.update(slots, outcomes)
    torch.testing.assert_close(sampler.success_ema, torch.tensor(expected, dtype=torch.float64), atol=1e-12, rtol=0)
    assert sampler.outcomes.tolist() == expected_counts

def test_single_selected_target_and_empty_update():
    sampler = FailureWeightedTargetSampler((2,), 'cpu')
    before = sampler.state_dict()
    sampler.update(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.bool))
    assert sampler.state_dict() == before
    assert sampler.probabilities().tolist() == [1.0]

@pytest.mark.parametrize('field,value', [('success_ema', [float('nan'), 0.5, 0.5]), ('success_ema', [1.1, 0.5, 0.5]), ('outcomes', [-1, 0, 0]), ('target_ids', [3, 2, 1]), ('configuration', {})])
def test_invalid_snapshot_is_rejected_without_mutating_state(field, value):
    sampler = FailureWeightedTargetSampler((1, 2, 3), 'cpu')
    before = sampler.state_dict()
    invalid = copy.deepcopy(before)
    invalid[field] = value
    with pytest.raises(ValueError):
        sampler.load_state_dict(invalid)
    assert sampler.state_dict() == before

@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_curriculum_progress_controls_target_priority(dtype):
    sampler = FailureWeightedTargetSampler((3, 1, 4), 'cpu')
    probabilities = sampler.probabilities(curriculum_levels=torch.tensor([0.0, 0.5, 1.0], dtype=dtype))
    torch.testing.assert_close(probabilities, torch.tensor([7.0 / 15, 1.0 / 3, 0.2], dtype=torch.float64))
    assert probabilities.device == sampler.success_ema.device

def test_progress_priority_dominates_opposing_success_rates():
    sampler = FailureWeightedTargetSampler((1, 4), 'cpu')
    probabilities = sampler.probabilities(curriculum_levels=torch.tensor([0.0, 1.0]), curriculum_success_rates=torch.tensor([1.0, 0.0]))
    assert probabilities[0] > probabilities[1]
    assert probabilities[0].item() == pytest.approx(0.1 + 0.8 * 3.0 / 4.25)

def test_curriculum_success_has_a_bounded_effect_at_equal_progress():
    sampler = FailureWeightedTargetSampler((1, 4), 'cpu')
    levels = torch.full((2,), 0.6)
    probabilities = sampler.probabilities(levels, torch.tensor([0.0, 1.0]))
    assert probabilities[0] > probabilities[1]
    assert probabilities[0].item() == pytest.approx(49.0 / 90)
    residual = probabilities - TARGET_SAMPLING_UNIFORM_MIX / 2
    assert (residual[0] / residual[1]).item() == pytest.approx(1.25)

def test_curriculum_probability_bounds_and_coverage_at_extreme_inputs():
    sampler = FailureWeightedTargetSampler((1, 2, 3, 4), 'cpu')
    upper = sampler.probabilities(torch.tensor([0.0, 1.0, 1.0, 1.0]), torch.tensor([0.0, 1.0, 1.0, 1.0]))[0]
    lower = sampler.probabilities(torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([1.0, 0.0, 0.0, 0.0]))[0]
    assert lower.item() == pytest.approx(0.05 + 0.8 / 12.25)
    assert upper.item() == pytest.approx(0.05 + 0.8 * 3.75 / 6.75)
    assert lower > TARGET_SAMPLING_UNIFORM_MIX / 4
    assert upper < 0.5
    generator = torch.Generator().manual_seed(42)
    for _ in range(64):
        probabilities = sampler.probabilities(torch.rand(4, generator=generator), torch.rand(4, generator=generator))
        assert torch.all(torch.isfinite(probabilities))
        assert torch.all((probabilities >= lower) & (probabilities <= upper))
        assert probabilities.sum().item() == pytest.approx(1.0)

def test_unknown_curriculum_success_is_uniform_at_equal_progress_and_ignores_ema():
    sampler = FailureWeightedTargetSampler((1, 2, 4), 'cpu')
    _set_rates(sampler, [1.0, 0.0, 0.25])
    before = sampler.state_dict()
    levels = torch.full((3,), 0.37)
    torch.testing.assert_close(sampler.probabilities(levels), torch.full((3,), 1.0 / 3, dtype=torch.float64))
    torch.testing.assert_close(sampler.probabilities(levels), sampler.probabilities(levels, torch.full((3,), 0.5)))
    assert sampler.state_dict() == before
    assert not torch.allclose(sampler.probabilities(), sampler.probabilities(levels))

def test_curriculum_mode_is_independent_of_old_success_ema_and_outcome_updates():
    sampler = FailureWeightedTargetSampler((1, 4), 'cpu')
    levels = torch.tensor([0.4, 0.9])
    rates = torch.tensor([0.3, 0.7])
    before = sampler.probabilities(levels, rates)
    sampler.update(torch.zeros(2048, dtype=torch.long), torch.ones(2048, dtype=torch.bool))
    torch.testing.assert_close(sampler.probabilities(levels, rates), before)
    restored = FailureWeightedTargetSampler((1, 4), 'cpu')
    restored.load_state_dict(sampler.state_dict())
    assert restored.state_dict() == sampler.state_dict()
    assert restored.state_dict()['version'] == 1
    torch.testing.assert_close(restored.probabilities(), sampler.probabilities())
    torch.testing.assert_close(restored.probabilities(levels, rates), before)

def test_curriculum_metrics_report_actual_probabilities_and_current_epoch_rates():
    sampler = FailureWeightedTargetSampler((4, 1), 'cpu')
    _set_rates(sampler, [0.99, 0.01])
    levels, rates = (torch.tensor([0.25, 0.75]), torch.tensor([0.2, 0.8]))
    before = sampler.state_dict()
    metrics = sampler.metrics(levels, rates)
    probabilities = sampler.probabilities(levels, rates)
    for slot, target in enumerate(sampler.target_ids):
        prefix = f'Curriculum/target_sampling/{target}/'
        assert metrics[prefix + 'probability'] == probabilities[slot].item()
        assert metrics[prefix + 'curriculum_level'] == levels[slot].item()
        assert metrics[prefix + 'curriculum_success_rate'] == rates[slot].item()
        assert metrics[prefix + 'success_ema'] == before['success_ema'][slot]
        assert metrics[prefix + 'outcomes'] == 4096
    unknown_metrics = sampler.metrics(levels)
    assert unknown_metrics['Curriculum/target_sampling/4/curriculum_success_rate'] == 0.5
    assert sampler.state_dict() == before
    assert not any('curriculum_success_rate' in key for key in sampler.metrics())

def test_single_target_curriculum_sampling_is_one():
    sampler = FailureWeightedTargetSampler((4,), 'cpu')
    assert sampler.probabilities(torch.tensor([0.0]), torch.tensor([1.0])).tolist() == pytest.approx([1.0])

@pytest.mark.parametrize('method', ['probabilities', 'metrics'])
def test_curriculum_rates_without_levels_are_rejected(method):
    sampler = FailureWeightedTargetSampler((1, 2, 3), 'cpu')
    with pytest.raises(ValueError, match='require curriculum levels'):
        getattr(sampler, method)(curriculum_success_rates=torch.full((3,), 0.5))

@pytest.mark.parametrize('field', ['curriculum_levels', 'curriculum_success_rates'])
@pytest.mark.parametrize('invalid', [[0.5, 0.5, 0.5], torch.tensor(0.5), torch.full((1, 3), 0.5), torch.full((2,), 0.5), torch.ones(3, dtype=torch.long), torch.ones(3, dtype=torch.bool), torch.ones(3, dtype=torch.complex64), torch.tensor([0.5, float('nan'), 0.5]), torch.tensor([0.5, float('inf'), 0.5]), torch.tensor([0.5, -0.01, 0.5]), torch.tensor([0.5, 1.01, 0.5]), torch.empty(3, device='meta')], ids=['list', 'scalar', 'matrix', 'wrong_length', 'integer', 'boolean', 'complex', 'nan', 'inf', 'negative', 'above_one', 'wrong_device'])
def test_invalid_curriculum_vector_is_rejected_without_mutating_sampler(field, invalid):
    sampler = FailureWeightedTargetSampler((1, 2, 3), 'cpu')
    before = sampler.state_dict()
    arguments = dict(curriculum_levels=torch.full((3,), 0.5), curriculum_success_rates=torch.full((3,), 0.5))
    arguments[field] = invalid
    with pytest.raises(ValueError):
        sampler.probabilities(**arguments)
    with pytest.raises(ValueError):
        sampler.metrics(**arguments)
    assert sampler.state_dict() == before

@pytest.mark.parametrize('mastered_count', [100, 1000])
@pytest.mark.parametrize('unfinished_level,unfinished_rate', [(0.0, 0.0), (0.8, 0.5)])
def test_many_mastered_targets_cannot_dilute_unfinished_group_budget(mastered_count, unfinished_level, unfinished_rate):
    unfinished_count = 10
    sampler = FailureWeightedTargetSampler(tuple(range(1, mastered_count + unfinished_count + 1)), 'cpu')
    levels = torch.tensor([1.0] * mastered_count + [unfinished_level] * unfinished_count)
    rates = torch.tensor([1.0] * mastered_count + [unfinished_rate] * unfinished_count)
    mastered = torch.tensor([True] * mastered_count + [False] * unfinished_count)
    probabilities = sampler.probabilities(levels, rates, mastered)
    assert probabilities[mastered].sum().item() == pytest.approx(0.2)
    assert probabilities[~mastered].sum().item() == pytest.approx(0.8)
    torch.testing.assert_close(probabilities[mastered], torch.full((mastered_count,), 0.2 / mastered_count, dtype=torch.float64))
    torch.testing.assert_close(probabilities[~mastered], torch.full((unfinished_count,), 0.08, dtype=torch.float64))
    assert probabilities.sum().item() == pytest.approx(1.0)

@pytest.mark.parametrize('mastered_count,expected_budget', [(1, 0.01), (10, 0.1), (99, 0.2)])
def test_mastered_review_budget_tracks_target_fraction_up_to_cap(mastered_count, expected_budget):
    sampler = FailureWeightedTargetSampler(tuple(range(1, 101)), 'cpu')
    mastered = torch.arange(100) < mastered_count
    levels = mastered.double()
    rates = torch.where(mastered, 1.0, 0.5)
    probabilities = sampler.probabilities(levels, rates, mastered)
    assert probabilities[mastered].sum().item() == pytest.approx(expected_budget)
    assert probabilities[~mastered].sum().item() == pytest.approx(1.0 - expected_budget)
    torch.testing.assert_close(probabilities[mastered], torch.full((mastered_count,), expected_budget / mastered_count, dtype=torch.float64))
    logs = sampler.metrics(levels, rates, mastered)
    assert logs['Curriculum/target_sampling/1/target_group_budget'] == pytest.approx(expected_budget)
    assert logs['Curriculum/target_sampling/100/target_group_budget'] == pytest.approx(1.0 - expected_budget)
    assert probabilities.sum().item() == pytest.approx(1.0)

def test_mastered_review_cap_has_no_jump_at_twenty_percent():
    sampler = FailureWeightedTargetSampler(tuple(range(1, 1001)), 'cpu')
    budgets, individual_probabilities = ([], [])
    for mastered_count in (199, 200, 201):
        mastered = torch.arange(1000) < mastered_count
        probabilities = sampler.probabilities(mastered.double(), torch.ones(1000), mastered)
        budgets.append(probabilities[mastered].sum().item())
        individual_probabilities.append(probabilities[0].item())
        assert probabilities[~mastered].sum().item() == pytest.approx(1.0 - budgets[-1])
    assert budgets == pytest.approx([0.199, 0.2, 0.2])
    assert individual_probabilities == pytest.approx([0.001, 0.001, 0.2 / 201])
    assert max(budgets) - min(budgets) == pytest.approx(0.001)

def test_unfinished_group_retains_progress_priority_and_uniform_coverage():
    sampler = FailureWeightedTargetSampler((1, 2, 3, 4, 5), 'cpu')
    mastered = torch.tensor([False, True, False, True, False])
    levels = torch.tensor([0.0, 1.0, 0.5, 1.0, 1.0])
    rates = torch.tensor([1.0, 0.95, 0.5, 1.0, 0.0])
    probabilities = sampler.probabilities(levels, rates, mastered)
    conditional = FailureWeightedTargetSampler((1, 3, 5), 'cpu').probabilities(levels[~mastered], rates[~mastered])
    torch.testing.assert_close(probabilities[~mastered] / 0.8, conditional)
    assert probabilities[0] > probabilities[2] > probabilities[4]
    assert torch.all(probabilities[~mastered] >= 0.8 * TARGET_SAMPLING_UNIFORM_MIX / 3)
    assert probabilities[mastered].tolist() == pytest.approx([0.1, 0.1])

@pytest.mark.parametrize('mastered', [False, True])
def test_single_nonempty_group_gets_the_entire_budget(mastered):
    sampler = FailureWeightedTargetSampler((4, 1, 2), 'cpu')
    levels = torch.tensor([1.0, 1.0, 1.0] if mastered else [0.0, 0.5, 1.0])
    rates = torch.tensor([0.9, 0.95, 1.0])
    mask = torch.full((3,), mastered)
    probabilities = sampler.probabilities(levels, rates, mask)
    expected = torch.full((3,), 1 / 3, dtype=torch.float64) if mastered else sampler.probabilities(levels, rates)
    torch.testing.assert_close(probabilities, expected, atol=0, rtol=0)
    logs = sampler.metrics(levels, rates, mask)
    for target in sampler.target_ids:
        assert logs[f'Curriculum/target_sampling/{target}/target_group_budget'] == pytest.approx(1.0)
        assert logs[f'Curriculum/target_sampling/{target}/mastered'] == float(mastered)

@pytest.mark.parametrize('mastered', [False, True])
def test_one_target_grouped_probability_is_one(mastered):
    sampler = FailureWeightedTargetSampler((4,), 'cpu')
    assert sampler.probabilities(torch.ones(1), torch.ones(1), torch.tensor([mastered])).item() == pytest.approx(1.0)

def test_grouped_metrics_preserve_selected_order_and_do_not_mix_legacy_ema():
    sampler = FailureWeightedTargetSampler((9, 1, 4, 2), 'cpu')
    _set_rates(sampler, [0.1, 1.0, 0.5, 0.0])
    levels, rates = (torch.tensor([1.0, 0.5, 1.0, 0.5]), torch.tensor([1.0, 0.3, 0.9, 0.3]))
    mastered = torch.tensor([True, False, True, False])
    before = sampler.state_dict()
    probabilities = sampler.probabilities(levels, rates, mastered)
    assert probabilities.tolist() == pytest.approx([0.1, 0.4, 0.1, 0.4])
    logs = sampler.metrics(levels, rates, mastered)
    for slot, target in enumerate(sampler.target_ids):
        prefix = f'Curriculum/target_sampling/{target}/'
        assert logs[prefix + 'probability'] == probabilities[slot].item()
        assert logs[prefix + 'mastered'] == float(mastered[slot])
        assert logs[prefix + 'target_group_budget'] == pytest.approx(0.2 if mastered[slot] else 0.8)
        assert logs[prefix + 'success_ema'] == before['success_ema'][slot]
    assert sampler.state_dict() == before
    sampler.update(torch.zeros(2048, dtype=torch.long), torch.ones(2048, dtype=torch.bool))
    torch.testing.assert_close(sampler.probabilities(levels, rates, mastered), probabilities)
    restored = FailureWeightedTargetSampler(sampler.target_ids, 'cpu')
    restored.load_state_dict(sampler.state_dict())
    assert restored.state_dict()['version'] == 1
    torch.testing.assert_close(restored.probabilities(levels, rates, mastered), probabilities)
    torch.testing.assert_close(restored.probabilities(), sampler.probabilities())
    assert not any(key.endswith(('/mastered', '/target_group_budget')) for key in sampler.metrics(levels, rates))

@pytest.mark.parametrize('levels,rates', [(None, None), (torch.ones(3), None), (None, torch.ones(3))])
@pytest.mark.parametrize('method', ['probabilities', 'metrics'])
def test_mastery_requires_explicit_curriculum_levels_and_rates(levels, rates, method):
    sampler = FailureWeightedTargetSampler((1, 2, 3), 'cpu')
    with pytest.raises(ValueError, match='requires both curriculum levels and success rates'):
        getattr(sampler, method)(levels, rates, torch.ones(3, dtype=torch.bool))

@pytest.mark.parametrize('invalid', [[True, False, True], torch.tensor(True), torch.ones((1, 3), dtype=torch.bool), torch.ones(2, dtype=torch.bool), torch.ones(3), torch.ones(3, dtype=torch.long), torch.ones(3, dtype=torch.complex64), torch.ones(3, dtype=torch.bool, device='meta')], ids=['list', 'scalar', 'matrix', 'wrong_length', 'float', 'integer', 'complex', 'wrong_device'])
def test_invalid_mastery_mask_rejected_without_mutating_sampler(invalid):
    sampler = FailureWeightedTargetSampler((1, 2, 3), 'cpu')
    before = sampler.state_dict()
    for method in ('probabilities', 'metrics'):
        with pytest.raises(ValueError, match='on-device boolean tensor'):
            getattr(sampler, method)(torch.ones(3), torch.ones(3), invalid)
    assert sampler.state_dict() == before


from types import SimpleNamespace
from pathlib import Path
from manipulation.tasks.kestrel.core.scene.object_catalog import CATALOG_ATTRIBUTE, ObjectCatalog
from manipulation.tasks.kestrel.core.mdp.settled_wrap import SettledWrapReset
from tests.kestrel.fakes import FakeEnv, FakeActionManager, _reset_tracker, wrap_reset_env_cfg
from tests.kestrel.core.test_dataset_objects import _dataset_env

def _make_term(num_envs=8, *, targets=(401, 402, 403, 404), adaptive=True):
    env = FakeEnv(num_envs)
    env.extras = {'log': {}}
    cfg = wrap_reset_env_cfg("h22_s011_contact", targets)
    setattr(env, CATALOG_ATTRIBUTE, ObjectCatalog(cfg.actions.task_state.object_catalog,
                                                  torch.zeros(num_envs, dtype=torch.long), device='cpu'))
    env.cfg = cfg
    env.action_manager = FakeActionManager(_reset_tracker(env))
    params = dict(cfg.events.reset_scene.params)
    params["failure_weighted_target_sampling"] = adaptive
    return env, SettledWrapReset(SimpleNamespace(params=params), env), params


def test_adaptive_sampling_weighs_failures_within_each_object(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    object_index = [0, 1] * 4096
    env, cfg, _, tracker = _dataset_env(monkeypatch, tmp_path, object_index)
    env.extras = {'log': {}}
    params = {**cfg.events.reset_scene.params, 'failure_weighted_target_sampling': True}
    term = SettledWrapReset(SimpleNamespace(params=params), env)
    _set_rates(term._target_sampler, [0.9, 0.1, 0.5, 0.5])
    probabilities = term._target_sampler.probabilities()
    torch.testing.assert_close(term._target_sampling_probabilities(), probabilities)
    torch.manual_seed(5)
    term(env, None, **params)
    objects = torch.tensor(object_index)
    sampled = tracker.episode_goal_index
    share_112 = (sampled[objects == 0] == 112).double().mean().item()
    expected = (probabilities[1] / probabilities[:2].sum()).item()
    assert expected == pytest.approx(0.41 / 0.5) and share_112 == pytest.approx(expected, abs=0.03)
    assert (sampled[objects == 1] == 211).double().mean().item() == pytest.approx(0.5, abs=0.03)
    term.reset()
    assert any((key.endswith('/probability') for key in env.extras['log']))
    with pytest.raises(ValueError, match='cannot change after construction'):
        term(env, None, **{**params, 'failure_weighted_target_sampling': False})


def test_actual_target_selection_is_adaptive():
    env, term, params = _make_term(8192)
    _set_rates(term._target_sampler, [0.9, 0.5, 0.1, 0.5])
    torch.manual_seed(123)
    term(env, None, **params)
    slots = term._episode_target_slot
    torch.testing.assert_close(term._target_ids[slots], torch.tensor([401, 402, 403, 404])[slots])
    observed = torch.bincount(slots, minlength=4).double() / env.num_envs
    torch.testing.assert_close(observed, term._target_sampler.probabilities(), atol=0.02, rtol=0)
    assert term._sample_target_slots(0, torch.empty(0, dtype=torch.long)).numel() == 0


def test_without_failure_weighting_the_targets_are_drawn_uniformly():
    env, term, params = _make_term(8192, adaptive=False)
    _set_rates(term._target_sampler, [0.9, 0.5, 0.1, 0.5])
    torch.manual_seed(123)
    term(env, None, **params)
    observed = torch.bincount(term._episode_target_slot, minlength=4).double() / env.num_envs
    torch.testing.assert_close(observed, torch.full((4,), 0.25, dtype=torch.float64), atol=0.02, rtol=0)
    term.reset()
    assert env.extras['log'] and (not any((key.endswith('/probability') for key in env.extras['log'])))


def test_cold_start_target_probabilities_are_uniform():
    _, term, _ = _make_term()
    torch.testing.assert_close(term._target_sampling_probabilities(), torch.full((4,), 0.25, dtype=torch.float64))


@pytest.mark.parametrize('target_ids', ['403,401', '402', '404,401'])
def test_actual_sampler_respects_requested_subset_and_order(monkeypatch, target_ids):
    env, term, params = _make_term(128, targets=tuple(map(int,target_ids.split(","))))
    term(env, None, **params)
    selected = torch.tensor([int(value) for value in target_ids.split(',')])
    sampled = term._target_ids[term._episode_target_slot]
    torch.testing.assert_close(sampled, selected[term._episode_target_slot])
    assert set(sampled.tolist()) == set(selected.tolist())


def test_real_reset_records_old_target_not_new_target_and_skips_unfinished(monkeypatch):
    env, term, params = _make_term(6)
    env.reset_buf = torch.tensor([True, True, True, False, True, True])
    env.episode_length_buf = torch.tensor([12, 12, 12, 12, 0, 12])
    success = torch.tensor([True, False, True, True, True, True])
    env.termination_manager = SimpleNamespace(get_term=lambda name: success)
    term._episode_target_slot[:] = torch.tensor([0, 1, 2, 3, 1, 3])
    term._target_outcome_ready[:] = torch.tensor([True, True, True, True, True, False])
    monkeypatch.setattr(term, '_sample_target_slots', lambda count, env_ids: torch.full((count,), 3))
    term(env, None, **params)
    assert term._target_sampler.outcomes.tolist() == [1, 1, 1, 0]
    assert term._target_sampler.success_ema[0] > 0.5
    assert term._target_sampler.success_ema[1] < 0.5
    assert term._target_sampler.success_ema[2] > 0.5
    assert term._target_sampler.success_ema[3] == 0.5
    assert term._episode_target_slot.tolist() == [3] * 6
    assert term._target_outcome_ready[5]


def test_initial_and_first_shortened_episode_do_not_change_success_estimates():
    env, term, params = _make_term(1)
    env.reset_buf = torch.ones(1, dtype=torch.bool)
    env.episode_length_buf = torch.zeros(1, dtype=torch.long)
    env.termination_manager = SimpleNamespace(get_term=lambda name: torch.tensor([False]))
    term(env, None, **params)
    env.episode_length_buf[:] = 10
    term(env, None, **params)
    assert term._target_sampler.outcomes.sum() == 0
    term(env, None, **params)
    assert term._target_sampler.outcomes.sum() == 1


def test_partial_reset_updates_only_finished_selected_environments():
    env, term, _ = _make_term(6)
    env.reset_buf = torch.ones(6, dtype=torch.bool)
    env.episode_length_buf = torch.full((6,), 12, dtype=torch.long)
    env.termination_manager = SimpleNamespace(get_term=lambda name: torch.tensor([True, False, True, False, True, True]))
    term._episode_target_slot[:] = torch.tensor([0, 1, 2, 0, 1, 3])
    term._target_outcome_ready[:] = True
    term._record_target_outcomes(env, torch.tensor([5, 1]))
    assert term._target_sampler.outcomes.tolist() == [0, 1, 0, 1]
    assert term._target_sampler.success_ema[0] == 0.5
    assert term._target_sampler.success_ema[1] < 0.5
    assert term._target_sampler.success_ema[2] == 0.5
    assert term._target_sampler.success_ema[3] > 0.5


def test_read_only_playback_never_updates_and_remains_uniform():
    env, term, _ = _make_term()
    _set_rates(term._target_sampler, [0.9, 0.5, 0.1, 0.5])
    term._update_statistics = False
    before = term.state_dict()
    term._record_target_outcomes(env, torch.arange(env.num_envs))
    term.reset()
    assert term.state_dict() == before
    assert env.extras['log'] == {}
    torch.testing.assert_close(term._target_sampling_probabilities(), torch.full((4,), 0.25, dtype=torch.float64))


def test_reset_logs_success_estimates_and_sampling_probabilities_without_clearing():
    env, term, _ = _make_term()
    _set_rates(term._target_sampler, [0.9, 0.5, 0.1, 0.5])
    before = term.state_dict()
    term.reset()
    assert term.state_dict() == before
    assert env.extras['log']['Curriculum/target_sampling/401/success_ema'] == 0.9
    assert env.extras['log']['Curriculum/target_sampling/401/probability'] == pytest.approx(0.09)
    assert env.extras['log']['Curriculum/target_sampling/404/success_ema'] == 0.5
    assert env.extras['log']['Curriculum/target_sampling/404/probability'] == pytest.approx(0.25)
