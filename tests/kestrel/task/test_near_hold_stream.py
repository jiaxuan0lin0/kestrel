"""The near-hold check's scheduler (task/tools/near_hold_check.py HoldStream, 12-01) on a fake env:
every stored candidate held once in pass 1 on a lane of its object, pass 2 exactly for pass 1's survivors and on the
same lane, groups fed
while lanes would idle and finished with the verdict of the per-pass outcomes, no lane left idle while holds wait."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from manipulation.tasks.kestrel.core.mdp.arm_starts import KIND_HOVER
from manipulation.tasks.kestrel.task.tools.near_hold_check import (
    REJECT_CAUSES, STATS, HoldStream)

OK, FAIL, MOVED = 0, 1, 2


class FakeTerm:
    def __init__(self, env_object, target_object, stored_of):
        n = len(env_object)
        self._fixed_base_joint_columns = list(range(7))
        self._fixed_hand_joint_columns = list(range(7, 29))
        self._target_ids = torch.arange(100, 100 + len(target_object))
        self._target_slot_object = torch.as_tensor(target_object)
        self._object_catalog = SimpleNamespace(env_object_index=torch.as_tensor(env_object),
                                               count=int(max(env_object)) + 1)
        self._arm_starts = SimpleNamespace(stored_index=lambda s, o, l, c: torch.as_tensor(stored_of(s, o, l, c)))
        self.start_kind = torch.full((n,), KIND_HOVER)
        self.pinned = torch.full((n,), -1)
        self.pinned_slot = torch.full((n,), -1)

    def pin_starts(self, env_ids, slots, stored, near, jitter=None, table_shift_m=None):
        assert bool(near) and jitter is not None and table_shift_m is not None
        assert bool((self._target_slot_object[slots] == self._object_catalog.env_object_index[env_ids]).all())
        self.pinned[env_ids], self.pinned_slot[env_ids] = stored, slots

    def unpin_starts(self, env_ids=None):
        self.pinned[:] = -1


class FakeEnv:
    """Lanes reset only when the episode length is forced (the tool's own resets); a pinned stored cell's k-th reset
    plays outcome[stored][k] (OK, FAIL: hand_object_overload on step 3, MOVED: +1 mm per step) and the start kind
    KIND_HOVER where fallback[stored]."""

    def __init__(self, env_object, target_object, stored_of, outcome, fallback):
        n = self.num_envs = len(env_object)
        self.device, self.step_dt, self.max_episode_length = "cpu", 1.0 / 60.0, 1000
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.term = FakeTerm(env_object, target_object, stored_of)
        self.event_manager = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=self.term))
        self.action_manager = SimpleNamespace(total_action_dim=3)
        self.flags = torch.zeros(n, dtype=torch.bool)
        self.termination_manager = SimpleNamespace(active_terms=["time_out", "hand_object_overload"],
                                                   get_term=lambda name: self.flags.clone())
        pose, velocity = torch.zeros(n, 7), torch.zeros(n, 6)
        pose[:, 6] = 1.0
        self.robot = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.zeros(n, 29))))
        self.object = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=pose),
                                                           root_link_vel_w=SimpleNamespace(torch=velocity)))
        self.scene = FakeScene(self.robot, self.object, torch.zeros(n, 3))
        self._near_hold_recorder = SimpleNamespace(begin=lambda mask: None, window=torch.zeros(n, dtype=torch.bool),
                                                   values={name: torch.zeros(n) for name in STATS})
        self.outcome, self.fallback = outcome, fallback
        self.resets = np.zeros(len(outcome), dtype=np.int64)
        self.lanes_of = {}
        self.current = torch.full((n,), OK)
        self.steps_in_episode = torch.zeros(n, dtype=torch.long)
        self.busy_episodes = []

    def reset(self):
        pass

    def step(self, action):
        self.episode_length_buf += 1
        self.steps_in_episode += 1
        pose = self.object.data.root_link_pose_w.torch
        pose[:, 0] += 1e-3 * (self.current == MOVED)
        self.flags = (self.current == FAIL) & (self.steps_in_episode == 3)
        forced = self.episode_length_buf >= self.max_episode_length
        if bool(forced.any()):
            stored = self.term.pinned
            self.busy_episodes.append(int((stored >= 0).sum()))
            for lane in torch.nonzero(forced).flatten().tolist():
                s = int(stored[lane])
                pose[lane, :3] = 0.0
                self.steps_in_episode[lane] = 0
                self.episode_length_buf[lane] = 0
                if s < 0:
                    self.current[lane], self.term.start_kind[lane] = OK, 0
                    continue
                k = self.resets[s]
                self.resets[s] += 1
                self.lanes_of.setdefault(s, []).append(lane)
                self.current[lane] = int(self.outcome[s][min(k, 1)])
                self.term.start_kind[lane] = KIND_HOVER if self.fallback[s] else 0


class FakeScene:
    def __init__(self, robot, obj, origins):
        self._assets, self.env_origins = {"robot": robot, "object": obj}, origins

    def __getitem__(self, name):
        return self._assets[name]


def test_the_stream_holds_pass_two_for_pass_one_survivors_only_and_keeps_the_lanes_full():
    rng = np.random.default_rng(3)
    objects = 5
    env_object = np.repeat(np.arange(objects), [3, 9, 6, 12, 2])  # 32 lanes, uneven per object
    target_object = np.repeat(np.arange(objects), 4)  # 4 targets per object
    candidates = 600
    # Candidates per object in proportion to its lanes (the script's lane quotas), 4 targets per object.
    lanes = np.bincount(env_object)
    target = 4 * rng.choice(objects, size=candidates, p=lanes / lanes.sum()) + rng.integers(0, 4, candidates)
    stored = np.where(rng.random(candidates) < 0.05, -1, np.arange(candidates))
    outcome = rng.choice([OK, FAIL, MOVED], size=(candidates, 2), p=[0.6, 0.1, 0.3])
    fallback = rng.random(candidates) < 0.03
    stored_of = lambda s, o, l, c: stored[c.numpy()]  # noqa: E731  (the cell index is the candidate index here)
    env = FakeEnv(env_object, target_object, stored_of, outcome, fallback)
    stream = HoldStream(env)
    units = [np.arange(k, candidates, 6) for k in range(6)]
    fed, done = [], {}

    def feed():
        if len(fed) == len(units):
            return False
        rows = units[len(fed)]
        stream.add(len(fed), {"target_id": 100 + target[rows], "orientation": np.zeros(len(rows), np.int64),
                              "level": np.zeros(len(rows), np.int64), "cell": rows})
        fed.append(len(fed))
        return True

    stream.run(feed, lambda key, out: done.setdefault(key, out))
    assert sorted(done) == list(range(len(units)))
    survived_1 = (outcome[:, 0] == OK) & ~fallback
    for key, rows in enumerate(units):
        out = done[key]
        held = stored[rows] >= 0
        assert np.array_equal(out["held"][0], held)
        assert np.array_equal(out["held"][1], held & survived_1[rows])
        # The verdict of the full outcome table (every pass of every candidate): pass 2 only adds rejects.
        expected = held & ~fallback[rows] & (outcome[rows] == OK).all(1)
        assert np.array_equal(out["accepted"], expected)
        reject = out["reject"]
        assert (reject[~held] == REJECT_CAUSES.index("not_stored")).all()
        assert (reject[held & fallback[rows]] == REJECT_CAUSES.index("ik_fallback")).all()
        fail_first = held & ~fallback[rows] & (outcome[rows, 0] == FAIL)
        assert (reject[fail_first] == REJECT_CAUSES.index("hand_object_overload")).all()
        moved_first = held & ~fallback[rows] & (outcome[rows, 0] == MOVED)
        assert (reject[moved_first] == REJECT_CAUSES.index("object_moved")).all()
    # Every hold pinned once per pass: pass 1 for each stored candidate, pass 2 for the survivors, on pass 1's lane
    # (its startup draws, e.g. the friction factors, stay the candidate's).
    assert np.array_equal(env.resets[stored[stored >= 0]], 1 + survived_1[stored >= 0])
    assert all(len(set(lanes)) == 1 for lanes in env.lanes_of.values())
    # Full episodes while holds were queued: only the last ones drain the per-object queues.
    busy = np.array(env.busy_episodes[:-1])
    assert (busy[:len(busy) // 3] == len(env_object)).all() and busy.mean() > 0.8 * len(env_object)
    assert stream.lane_holds == int((stored >= 0).sum() + (survived_1 & (stored >= 0)).sum())


LATE = 3  # a failure termination on the hand-over step only (the step after HOLD_S that forces the next reset)


class FakeRecorder:
    def __init__(self, n):
        self.window = torch.zeros(n, dtype=torch.bool)
        self.values = {name: torch.zeros(n) for name in STATS}

    def begin(self, mask):
        self.window = mask.clone()


class HandOverEnv(FakeEnv):
    """FakeEnv whose LATE outcome terminates on the hand-over step; records whether the recorder's window was open on
    any lane during a hand-over step."""

    def __init__(self, *args):
        super().__init__(*args)
        self._near_hold_recorder = FakeRecorder(self.num_envs)
        self.hand_over = round(0.5 / self.step_dt) + 1
        self.window_open_at_hand_over = []

    def step(self, action):
        hand_over = self.steps_in_episode + 1 == self.hand_over
        if bool(hand_over.any()):
            self.window_open_at_hand_over.append(bool((self._near_hold_recorder.window & hand_over).any()))
        late = (self.current == LATE) & hand_over
        super().step(action)
        self.flags = self.flags | late


def test_the_hand_over_step_counts_for_nothing():
    """Review 12-01 (item 6): the verdict's window is exactly HOLD_S - a termination on the step after it (the hand-over
    step whose auto-reset starts the next episode) does not reject, and the force recorder is closed during it."""
    env_object = np.repeat(np.arange(2), [4, 4])
    target_object = np.array([0, 1])
    outcome = np.array([[OK, OK], [LATE, LATE], [FAIL, FAIL], [LATE, OK], [OK, LATE], [OK, OK]])
    candidates = len(outcome)
    stored_of = lambda s, o, l, c: c.numpy()  # noqa: E731
    env = HandOverEnv(env_object, target_object, stored_of, outcome, np.zeros(candidates, dtype=bool))
    stream = HoldStream(env)
    done = {}
    fed = []

    def feed():
        if fed:
            return False
        rows = np.arange(candidates)
        stream.add(0, {"target_id": 100 + rows % 2, "orientation": np.zeros(candidates, np.int64),
                       "level": np.zeros(candidates, np.int64), "cell": rows})
        fed.append(0)
        return True

    stream.run(feed, lambda key, out: done.setdefault(key, out))
    out = done[0]
    assert np.array_equal(out["accepted"], [True, True, False, True, True, True])
    assert (out["cause"][:, [0, 1, 3, 4, 5]] < 0).all()
    assert env.window_open_at_hand_over and not any(env.window_open_at_hand_over)
