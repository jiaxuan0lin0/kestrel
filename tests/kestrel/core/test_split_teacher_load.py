"""The split teacher's load label from the task state's contact sensing (core/mdp/split_observations.py) and its mask:
a tick with a contact fault has no label (NO_LABEL_N), and the teacher's loss and metrics leave those steps out."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from manipulation.tasks.kestrel.core.mdp.split_observations import NO_LABEL_N, SplitTeacherObservation
from manipulation.tasks.kestrel.core.rl.model.d2 import SPLIT_GROUP, TEACHER_GROUP
from manipulation.tasks.kestrel.core.rl.sequence_storage import unpad
from manipulation.tasks.kestrel.core.rl.split_head import load_label
from manipulation.tasks.kestrel.core.scene.scene_cfg import HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES
from manipulation.tasks.kestrel.core.sensing.joint_contact_load import joint_distal_incidence

SENSORS = tuple(HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES)


def test_the_label_is_the_distal_load_and_a_faulted_tick_has_none():
    generator = torch.Generator().manual_seed(0)
    hand_force = torch.rand(4, len(SENSORS), 2, generator=generator) * (
        torch.rand(4, len(SENSORS), 1, generator=generator) < 0.4)
    fault = torch.tensor([[False, False], [True, False], [False, True], [False, False]])
    sensing = SimpleNamespace(hand_force_n=hand_force, contact_fault=fault)
    teacher = SplitTeacherObservation.__new__(SplitTeacherObservation)
    teacher._tracker = SimpleNamespace(sync_latest=lambda: None, contact_sensing=sensing)
    teacher._incidence = joint_distal_incidence(SENSORS)
    label = teacher(None)
    expected = hand_force.sum(-1) @ teacher._incidence.T
    assert bool((expected[[0, 3]] > 0).any())
    assert torch.equal(label[[0, 3]], expected[[0, 3]])
    assert bool((label[[1, 2]] == NO_LABEL_N).all())


def test_the_teacher_masks_the_unlabelled_steps():
    from tests.kestrel.core.test_d2_actor import _alg, _rollout

    alg = _alg()
    actor, teacher = alg.actor, alg.split_teacher
    _rollout(alg, torch.Generator().manual_seed(4))
    batch = next(alg.storage.recurrent_mini_batch_generator(1, 1))
    batch.observations[TEACHER_GROUP][::3] = NO_LABEL_N                 # every third step without a label
    actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
    cache = actor.update_cache
    masks = cache["masks"]
    steps = masks.T.nonzero(as_tuple=True)
    load_n = unpad(cache["obs"][TEACHER_GROUP], steps, len(masks))
    labelled = (load_n >= 0.0).all(-1)
    assert bool(labelled.any()) and not bool(labelled.all())
    with torch.no_grad():
        logits = teacher.head.logits(cache["latent"].detach(), cache["head_obs"][SPLIT_GROUP])
        expected = F.binary_cross_entropy_with_logits(logits[labelled], load_label(load_n[labelled], teacher.config))
        label_mean = load_label(load_n[labelled], teacher.config).mean()
    teacher.step_minibatch()
    sums = teacher._sums
    assert bool(torch.isfinite(sums).all())
    torch.testing.assert_close((sums[0] / sums[1]).float(), expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close((sums[6] / sums[1]).float(), label_mean, rtol=1e-6, atol=1e-7)


def _batch(alg, seed, unlabelled):
    """One minibatch's actor cache of whole 16-step trajectories (2 high-pass windows each) with the steps
    ``unlabelled`` (a step mask over the time axis) without a label."""
    from tests.kestrel.core.test_d2_actor import _rollout

    alg.storage.clear()
    _rollout(alg, torch.Generator().manual_seed(seed))
    alg.storage.dones.zero_()
    batch = next(alg.storage.recurrent_mini_batch_generator(1, 1))
    batch.observations[TEACHER_GROUP][unlabelled(batch.observations[TEACHER_GROUP])] = NO_LABEL_N
    alg.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
    return alg.actor.update_cache


def test_no_window_touches_an_unlabelled_step():
    from manipulation.tasks.kestrel.core.rl.split_teacher import trajectory_highpass_sums
    from tests.kestrel.core.test_d2_actor import _alg

    alg = _alg()
    cache = _batch(alg, 4, lambda obs: torch.arange(obs.shape[0]) == 0)
    masks = cache["masks"]
    steps = masks.T.nonzero(as_tuple=True)
    load_n = unpad(cache["obs"][TEACHER_GROUP], steps, len(masks))
    labelled = (load_n >= 0.0).all(-1, keepdim=True)
    estimate = torch.rand(load_n.shape, generator=torch.Generator().manual_seed(1))
    total, windows = trajectory_highpass_sums(estimate, steps, masks, labelled)
    every = trajectory_highpass_sums(estimate, steps, masks, torch.ones_like(labelled))
    assert int(windows) == int(every[1]) // 2 > 0                         # the window over steps 0-14 is out
    # The estimate at the unlabelled steps changes no counted window.
    moved = torch.where(labelled, estimate, estimate + 0.3)
    assert torch.equal(trajectory_highpass_sums(moved, steps, masks, labelled)[0], total)
    assert not torch.equal(trajectory_highpass_sums(moved, steps, masks, torch.ones_like(labelled))[0], every[0])


def test_a_minibatch_without_labels_changes_neither_the_head_nor_adam():
    from tests.kestrel.core.test_d2_actor import _alg

    alg = _alg()
    teacher = alg.split_teacher
    teacher.actor.update_cache = _batch(alg, 4, lambda obs: torch.zeros(obs.shape[0], dtype=torch.bool))
    teacher.step_minibatch()                                             # Adam has moments now
    before = [value.clone() for value in teacher._state()]
    teacher.actor.update_cache = _batch(alg, 5, lambda obs: torch.ones(obs.shape[0], dtype=torch.bool))
    teacher.step_minibatch()
    for old, new in zip(before, teacher._state(), strict=True):
        assert torch.equal(old, new)
    # A labelled minibatch moves them again.
    teacher.actor.update_cache = _batch(alg, 6, lambda obs: torch.zeros(obs.shape[0], dtype=torch.bool))
    teacher.step_minibatch()
    assert not all(torch.equal(old, new) for old, new in zip(before, teacher._state()))


def _twin(alg, **config):
    """The algorithm's teacher on a new split head of another configuration, seeded."""
    import dataclasses

    from manipulation.tasks.kestrel.core.rl.split_head import SplitHead
    from manipulation.tasks.kestrel.core.rl.split_teacher import SplitTeacher

    settings = dataclasses.replace(alg.actor.split_config, hidden_dims=(16, 12), **config)
    torch.manual_seed(3)
    head = SplitHead(alg.actor._get_latent_dim(), alg.actor.split_head.joints, settings)
    torch.nn.init.normal_(head.net[-1].weight, std=0.3)
    return SplitTeacher(SimpleNamespace(split_config=settings, split_head=head, update_cache=None))


def test_the_square_decay_shrinks_the_weight_matrices_only():
    from tests.kestrel.core.test_d2_actor import _alg

    alg = _alg()
    cache = _batch(alg, 4, lambda obs: torch.zeros(obs.shape[0], dtype=torch.bool))
    kappa = 5.0
    plain, decayed = _twin(alg, layer_norm=True), _twin(alg, layer_norm=True, square_decay=kappa)
    for step in range(3):
        old = [param.detach().clone() for param in plain.parameters]
        for value, start in zip(decayed.parameters, old, strict=True):
            assert step or torch.equal(value, start)
            value.data.copy_(start)                                      # the same point: only the decay differs
        for teacher in (plain, decayed):
            teacher.actor.update_cache = dict(cache)
            teacher.step_minibatch()
        for start, free, held in zip(old, plain.parameters, decayed.parameters, strict=True):
            shrink = kappa * plain.config.learning_rate ** 2 * 3 * start.shape[1] if start.ndim == 2 else 0.0
            torch.testing.assert_close(free - held, shrink * start, rtol=1e-3, atol=1e-7)
    # A minibatch without a label decays nothing either.
    before = [value.clone() for value in decayed._state()]
    decayed.actor.update_cache = _batch(alg, 5, lambda obs: torch.ones(obs.shape[0], dtype=torch.bool))
    decayed.step_minibatch()
    assert all(torch.equal(old, new) for old, new in zip(before, decayed._state(), strict=True))


def test_a_normalized_head_starts_free_and_ignores_the_scale_of_its_hidden_layers():
    from tests.kestrel.core.test_d2_actor import _alg

    alg = _alg()
    joints = alg.actor.split_head.joints
    latent = torch.randn(64, alg.actor._get_latent_dim())
    state = 4.0 * torch.randn(64, 6 * joints)
    normalized, plain = _twin(alg, layer_norm=True).head, _twin(alg).head
    assert [type(layer).__name__ for layer in normalized.net] == ["Linear", "LayerNorm", "ELU"] * 2 + ["Linear"]
    assert [type(layer).__name__ for layer in plain.net] == ["Linear", "ELU"] * 2 + ["Linear"]
    with torch.no_grad():
        moved = []
        for head in (normalized, plain):
            before = head.logits(latent, state)
            for layer in head.net[:-1]:
                if isinstance(layer, torch.nn.Linear):
                    layer.weight.mul_(11.0)
                    layer.bias.mul_(11.0)
            moved.append(float((head.logits(latent, state) - before).abs().max()))
        assert moved[0] < 1e-2 < 1.0 < moved[1]
    from manipulation.tasks.kestrel.core.rl.split_head import INITIAL_LOGIT, SplitHead, SplitHeadConfig

    fresh = SplitHead(latent.shape[1], joints, SplitHeadConfig(layer_norm=True, square_decay=0.04))
    assert torch.equal(fresh.logits(latent, state), torch.full((64, joints), INITIAL_LOGIT))


def test_two_ranks_minimise_the_cross_entropy_over_all_labelled_entries(monkeypatch):
    """Two ranks (threads; all-reduce summed through a barrier) with unequal label counts: the gradient both apply is
    the gradient of the cross-entropy and high-pass means over the union of their labelled entries and windows, and
    their heads stay equal."""
    import copy
    import threading

    from tests.kestrel.core.test_d2_actor import _alg

    alg = _alg()
    caches = [_batch(alg, 7, lambda obs: torch.arange(obs.shape[0]) % 4 != 0),   # a quarter of the steps labelled
              _batch(alg, 8, lambda obs: torch.zeros(obs.shape[0], dtype=torch.bool))]
    base = alg.split_teacher
    teachers = []
    for cache in caches:
        teacher = copy.copy(base)
        teacher.actor = copy.copy(base.actor)
        teacher.head = copy.deepcopy(base.head)
        teacher.actor.split_head = teacher.head
        teacher.parameters = list(teacher.head.parameters())
        teacher.optimizer = torch.optim.Adam(teacher.parameters, lr=teacher.config.learning_rate)
        teacher.distributed, teacher.world_size, teacher._sums, teacher._minibatches = True, 2, None, 0
        teacher.actor.update_cache = cache
        teachers.append(teacher)
    barrier, slots, grads = threading.Barrier(2), {}, {}

    def all_reduce(tensor, op=None):
        slots[threading.get_ident()] = tensor.clone()
        barrier.wait()
        tensor.copy_(sum(slots.values()))
        barrier.wait()

    def clip(parameters, max_norm):
        grads[threading.get_ident()] = [param.grad.clone() for param in parameters]
        return torch.zeros(())

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    threads = [threading.Thread(target=teacher.step_minibatch) for teacher in teachers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    first, second = grads.values()
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(*(teacher.parameters for teacher in teachers), strict=True):
        assert torch.equal(a, b)
    # The pooled loss on a fresh copy of the head.
    from manipulation.tasks.kestrel.core.rl.split_teacher import trajectory_highpass_sums

    head = copy.deepcopy(base.head)
    sums = [0.0, 0.0, 0.0, 0.0]
    for cache in caches:
        masks = cache["masks"]
        steps = masks.T.nonzero(as_tuple=True)
        latent = cache["latent"].detach()
        load_n = unpad(cache["obs"][TEACHER_GROUP], steps, len(masks)).to(latent)
        labelled = (load_n >= 0.0).all(-1, keepdim=True)
        weight = labelled.to(latent.dtype).expand_as(load_n)
        logits = head.logits(latent, cache["head_obs"][SPLIT_GROUP].to(latent))
        target = load_label(torch.where(labelled, load_n, 0.0), base.config)
        sums[0] = sums[0] + (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).sum()
        sums[1] = sums[1] + weight.sum()
        total, windows = trajectory_highpass_sums(torch.sigmoid(logits), steps, masks, labelled)
        sums[2], sums[3] = sums[2] + total, sums[3] + windows
    assert 0 < float(sums[1]) and float(caches[0]["masks"].sum()) > 0
    loss = sums[0] / sums[1] + base.config.highpass_weight * sums[2] / sums[3]
    expected = torch.autograd.grad(loss, list(head.parameters()))
    for a, b in zip(first, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-8)
