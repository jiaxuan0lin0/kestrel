from __future__ import annotations
import torch
from manipulation.tasks.kestrel.core.constants import TOUCH_READY_TIME_S
from manipulation.tasks.kestrel.core.task_state.lifecycle import (
    TouchLifecycle,
)
from manipulation.tasks.kestrel.core.task_state.tracker import (
    duration_to_physics_steps,
)


def _progress():
    return TouchLifecycle(
        num_envs=1, device="cpu", grasp_confirm_steps=2, touch_ready_steps=1
    )


def _tick(progress, touching, *, pose_quality=1.0):
    contact = torch.tensor([touching])
    progress.update(
        establishing_grasp=contact,
        retaining_object=contact,
        pose_within_tolerance=torch.tensor([True]),
        thumb_touching=contact,
        other_finger_touching=contact,
        terminal_pose_quality=torch.tensor([pose_quality]),
    )


def test_contact_can_release_realign_and_recontact_without_lifting():
    progress = _progress()
    for _ in range(2):
        _tick(progress, True)
    assert progress.grasp_established.item()
    assert progress.contact_ready_latched.item()
    for _ in range(4):
        _tick(progress, False, pose_quality=0.0)
    assert not progress.drop_latched.item()
    assert not progress.both_groups_touching.item()
    assert not progress.terminal_pose_eligible.item()
    _tick(progress, True)
    assert progress.both_groups_touching.item()
    assert progress.terminal_pose_eligible.item()


def test_recontact_must_repeat_the_full_contact_hold_after_an_established_grasp():
    required = duration_to_physics_steps(TOUCH_READY_TIME_S, 1.0 / 240.0)
    assert required == 6
    progress = TouchLifecycle(
        num_envs=1,
        device="cpu",
        grasp_confirm_steps=36,
        touch_ready_steps=required,
        physics_dt=1.0 / 240.0,
    )
    for _ in range(required - 1):
        _tick(progress, True)
        assert not progress.contact_ready_latched.item()
    _tick(progress, False)
    assert progress.contact_ready_steps_count.item() == 0
    for step in range(36):
        _tick(progress, True)
        assert progress.contact_ready_latched.item() == (step + 1 >= required)
    assert progress.grasp_established.item()
    record_before = progress.best_contact_ready_quality.clone()
    _tick(progress, False)
    assert not progress.drop_latched.item()
    assert not progress.contact_ready_latched.item()
    assert progress.contact_ready_steps_count.item() == 0
    for _ in range(required - 1):
        _tick(progress, True)
        assert not progress.contact_ready_latched.item()
    _tick(progress, True)
    assert progress.contact_ready_latched.item()
    torch.testing.assert_close(progress.best_contact_ready_quality, record_before)
    progress.reset([0])
    assert progress.contact_ready_steps_count.item() == 0
    assert not progress.contact_ready_latched.item()


def test_core_tracker_tick_and_control_hooks_preserve_order():
    from types import SimpleNamespace as NS
    from manipulation.tasks.kestrel.core.task_state.tracker import (
        TaskStateTracker as Base,
    )

    events = []

    class Template(Base):
        def _tick_begin(self, step):
            events.append(("tick_begin", step))

        def _sample_hand_over_limit(self, step):
            events.append(("over_limit", step))

        def _prepare_contact_sample(self):
            events.append("prepare_contacts")

        def _after_partner_forces(self, force):
            events.append("after_partner")

        def _after_fingers(self, force, contact, possession):
            events.append("after_fingers")
            assert not self.current_contact_signature.any()

        def _reference_pose_metrics(self):
            events.append("reference")
            return tuple((torch.ones(2) * x for x in range(8)))

        def _tick(self, sample):
            events.append("stage_tick")
            assert torch.equal(self.current_contact_signature, sample.finger_contacts)
            assert torch.equal(
                self._sampled_relative_object_height_m, sample.relative_object_height_m
            )

        def _on_control_step_begin(self):
            events.append("control_begin")

        def _after_approach_records(self):
            events.append("after_approach")

        @property
        def relative_object_height(self):
            return torch.tensor([0.1, 0.2])

    tracker = object.__new__(Template)
    tracker.cfg = NS(
        object_partner_column=0, table_partner_column=1, possession_finger_force_n=0.5
    )
    tracker.safety = NS(
        update=lambda *args: events.append("safety"),
        begin_control_step=lambda: events.append("safety_begin"),
    )
    # The tick's contact sensing (core/sensing/contact_sensing.py): one sample, then its per-finger pad loads and the
    # per-body partner forces.
    tracker.contact_sensing = NS(sample=lambda: events.append("contact_sample"),
                                 forces_n=torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]]),
                                 safety_forces_n=lambda: torch.arange(20.0).reshape(2, 5, 2))
    tracker.current_contact_signature = torch.zeros(2, 5, dtype=torch.bool)
    tracker.current_possession = torch.zeros(2, dtype=torch.bool)
    tracker._sampled_relative_object_height_m = torch.zeros(2)
    tracker._last_sample_step = 3

    def observe(t, sample, step):
        events.append("observer")
        assert t._last_sample_step == 3 and step == 4
        assert sample.possession.tolist() == [True, False]

    tracker._tick_observers = [observe]
    tracker._sample_if_new(3)
    assert events == []
    tracker._sample_if_new(4)
    assert events == [
        ("tick_begin", 4),
        "prepare_contacts",
        "contact_sample",
        ("over_limit", 4),
        "safety",
        "after_partner",
        "after_fingers",
        "reference",
        "stage_tick",
        "observer",
    ], events
    assert tracker._last_sample_step == 4
    events.clear()
    tracker._empty_actions = torch.zeros(2, 0)
    tracker.lifecycle = NS(
        initialize_approach_records=lambda *args: events.append("initialize_approach")
    )
    tracker._hand_over_limit = NS(
        meter=NS(begin_control_step=lambda c, d: events.append("meter_begin"))
    )
    tracker._env = NS(
        action_manager=NS(
            get_term=lambda name: NS(discarded_request_increments=torch.zeros(2, 22),
                                     feedforward_discard_increments=torch.zeros(2, 22))
        )
    )
    tracker.process_actions(torch.zeros(2, 0))
    assert events == [
        "safety_begin",
        "control_begin",
        "reference",
        "initialize_approach",
        "after_approach",
        "meter_begin",
    ], events
