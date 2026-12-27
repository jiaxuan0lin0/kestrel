from __future__ import annotations
import math
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class _RejectScalarReadback(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._local_scalar_dense.default:
            raise AssertionError("Reset metrics must use a batched transfer.")
        return func(*args, **kwargs or {})


def _core_reset_tracker(num_envs=4):
    """Core hook double; stage metrics and state remain outside this fixture."""
    from types import SimpleNamespace
    from manipulation.tasks.kestrel.core.task_state.tracker import (
        TaskStateTracker,
        TaskStateCfg,
    )
    from manipulation.tasks.kestrel.core.task_state.lifecycle import (
        TouchLifecycle,
    )
    from manipulation.tasks.kestrel.core.sensing.safety import (
        ContactSafetyState,
    )

    class CoreTracker(TaskStateTracker):
        def _stage_episode_metrics(self, ids, metrics):
            self.events.append("metrics")
            metrics["test/precise"] = self.test_values[ids].mean()
            return self._episode_metrics_goal_index[ids], {
                "test_value": self.test_values[ids]
            }

        def _reset_after_lifecycle(self, ids):
            self.events.append("after_lifecycle")
            self.after_lifecycle_snapshot = self.lifecycle.contact_ready_latched[
                ids
            ].clone()

        def _reset_stage(self, ids):
            self.events.append("reset_stage")
            self.after_safety_snapshot = self.safety.table_peak_force_n[ids].clone()
            self.after_press_snapshot = self.object_table_excess_impulse_n_s[
                ids
            ].clone()

        def _reset_course_state(self, ids):
            self.events.append("reset_course")

    tracker = object.__new__(CoreTracker)
    tracker.cfg = cfg = TaskStateCfg()
    # Past its first step (its resets end episodes), without a solver fault term (no ending episode is faulted).
    tracker._env = SimpleNamespace(device="cpu", num_envs=num_envs, extras={}, common_step_counter=1,
                                   termination_manager=SimpleNamespace(active_terms=(),
                                                                       dones=torch.zeros(num_envs, dtype=torch.bool)))
    # The contact sensing (core/sensing/contact_sensing.py; its rows reset with the tracker's).
    tracker.contact_sensing = SimpleNamespace(reset=lambda env_ids: None)
    tracker.lifecycle = TouchLifecycle(num_envs, "cpu", grasp_confirm_steps=2)
    tracker.safety = ContactSafetyState(
        num_envs=num_envs,
        device="cpu",
        physics_dt=1 / 240,
        hand_table_allowance_n=cfg.hand_table_allowance_n,
        hand_table_duration_cost_rate=cfg.hand_table_duration_cost_rate,
        hand_table_excess_force_cost_rate=cfg.hand_table_excess_force_cost_rate,
        hand_table_max_cost_rate=cfg.hand_table_max_cost_rate,
        hand_table_sustained_limit_n=cfg.hand_table_sustained_limit_n,
        sustained_limit_window_steps=1,
        hand_table_instant_limit_n=cfg.hand_table_instant_limit_n,
        hand_object_instant_limit_n=cfg.hand_object_instant_limit_n,
    )
    tracker._hand_over_limit = tracker._hand_feedforward_fight = None
    tracker._palmar_contact_tracker = None
    tracker.current_contact_signature = torch.zeros(num_envs, 5, dtype=torch.bool)
    tracker.current_possession = torch.zeros(num_envs, dtype=torch.bool)
    for name in (
        "_sampled_relative_object_height_m",
        "object_clearance_m",
        "object_table_contact_force_n",
        "object_table_excess_impulse_n_s",
    ):
        setattr(tracker, name, torch.zeros(num_envs))
    for name in ("object_table_contacting", "airborne_ready", "prelift_airborne_ready"):
        setattr(tracker, name, torch.zeros(num_envs, dtype=torch.bool))
    tracker.episode_goal_index = torch.full((num_envs,), 99, dtype=torch.long)
    tracker._episode_metrics_goal_index = torch.arange(num_envs) + 1
    tracker._object_reset_position_w = torch.zeros(num_envs, 3)
    tracker._object_reset_position_w[:, 2] = torch.arange(num_envs) + 1
    tracker.initial_object_z = torch.full((num_envs,), -1.0)
    tracker.test_values = torch.linspace(
        0.123456789012345, 0.987654321098765, num_envs, dtype=torch.float64
    )
    tracker.events = []
    return tracker


def test_core_reset_batches_metrics_before_ordered_hooks_and_preserves_other_rows():
    tracker = _core_reset_tracker()
    ids = torch.tensor([0, 2])
    tracker.safety.table_peak_force_n[:] = torch.tensor([2.0, 100.0, 6.0, 200.0])
    tracker.lifecycle.contact_ready_latched[:] = True
    tracker.lifecycle.prelift_latched[:] = True
    tracker.object_table_excess_impulse_n_s[:] = torch.tensor([0.1, 0.2, 0.3, 0.4])
    tracker.cfg.object_table_press_cost_rate = 0.05
    existing = {"unrelated": 42.0}
    tracker._env.extras["log"] = existing
    before_rng = torch.random.get_rng_state().clone()
    with _RejectScalarReadback():
        tracker.reset(ids)
    assert tracker.events == [
        "metrics",
        "after_lifecycle",
        "reset_stage",
        "reset_course",
    ]
    assert not tracker.after_lifecycle_snapshot.any()
    assert not tracker.after_safety_snapshot.any()
    assert not tracker.after_press_snapshot.any()
    assert tracker._env.extras["log"] is existing
    assert all(type(value) is float for value in existing.values())
    assert existing["Metrics/table_peak_force_N"] == 4.0
    assert existing["test/precise"] == tracker.test_values[ids].mean().item()
    assert existing["Metrics/target/1/test_value"] == tracker.test_values[0].item()
    assert existing["Metrics/target/3/test_value"] == tracker.test_values[2].item()
    assert tracker._episode_metrics_goal_index.tolist() == [99, 2, 99, 4]
    assert tracker.initial_object_z.tolist() == [1.0, -1.0, 3.0, -1.0]
    assert tracker.lifecycle.prelift_latched.tolist() == [False, True, False, True]
    assert tracker.safety.table_peak_force_n.tolist() == [0.0, 100.0, 0.0, 200.0]
    assert torch.equal(torch.random.get_rng_state(), before_rng)


def test_a_reset_before_the_first_step_records_no_episode():
    # env.reset() at startup ends no episode: its rows' ending buffers hold no tick yet (Kestrel's hand-node
    # maxima are NaN), so nothing is recorded; the rows still reset.
    tracker = _core_reset_tracker()
    tracker._env.common_step_counter = 0
    tracker.safety.table_peak_force_n[:] = torch.tensor([2.0, 100.0, 6.0, 200.0])
    tracker.reset(torch.tensor([0, 2]))
    assert tracker.events == ["after_lifecycle", "reset_stage", "reset_course"]
    assert not any(key.startswith("Metrics/") for key in tracker._env.extras.get("log", {}))
    assert tracker.safety.table_peak_force_n.tolist() == [0.0, 100.0, 0.0, 200.0]


def test_core_empty_reset_does_not_materialize_metrics_and_nonfinite_values_survive():
    tracker = _core_reset_tracker()
    tracker.reset([])
    assert tracker._env.extras == {}
    assert "metrics" not in tracker.events
    tracker.events.clear()
    tracker.safety.table_peak_force_n.fill_(torch.nan)
    tracker.safety.object_peak_force_n.fill_(torch.inf)
    tracker.test_values.fill_(-torch.inf)
    tracker.reset()
    log = tracker._env.extras["log"]
    assert math.isnan(log["Metrics/table_peak_force_N"])
    assert log["Metrics/object_peak_force_N"] == math.inf
    assert log["test/precise"] == -math.inf
