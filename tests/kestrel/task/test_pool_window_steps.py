"""The burn-in windows the continuation pool records, step by step: ContinuationPool.record_step and reset with their
kernels, the paired codec and BurnIn together, over episodes with steps that may not be recorded (LIFTED: off the table,
until it is put back). Every network input, live state and h/c carries its lane and global step, so a staged row says
which steps it holds: its window must be the inputs of the steps right before its frame, its start memory the h/c before
the window's first step (zero at the episode start). CPU, no simulator."""
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from manipulation.tasks.kestrel.task.pool.burn_in import BurnIn
from manipulation.tasks.kestrel.task.pool.paired_memory import PairedMemoryCodec
from tests.kestrel.core.test_sapg_identity import CONFIG, HIDDEN, observations, sapg_models
from tests.kestrel.task.pool_fakes import PoolCodec, bare

TARGET, HOLD, K, CADENCE = 111, 15, 16, 16
LANE = 10000                                                         # a value is LANE * (lane + 1) + the global step


@dataclass
class Episode:
    """``length`` acts: the frames 0 .. length - 1 before them and the terminal frame ``length``. ``lifted``: (first,
    last) frames of each stretch off the table; ``paid``: the frames whose boundary paid a row; ``errors``: the frames'
    errors where they are not 1."""
    length: int
    lifted: tuple = ()
    paid: tuple = ()
    errors: dict = field(default_factory=dict)

    def is_lifted(self, frame):
        return any(first <= frame <= last for first, last in self.lifted)


class Physical(PoolCodec):
    @property
    def layout(self):
        return [(name, [width], self.columns[name].start, self.columns[name].stop)
                for name, width in zip(self.names, self.widths)]


def _recorder(lanes):
    """The pool's recorder of ``lanes`` recording lanes with a recurrent policy's codec and burn-in."""
    actor, critic = sapg_models(CONFIG)
    alg = SimpleNamespace(actor=actor, critic=critic, storage=SimpleNamespace(step=0),
                          transition=SimpleNamespace(hidden_states=None, observations=None))
    codec = PairedMemoryCodec(Physical(lanes), alg, lanes)
    obs = observations(lanes, torch.arange(lanes) % CONFIG.blocks, torch.Generator().manual_seed(2))
    burn = codec.burn_in = BurnIn((actor, critic), obs, torch.arange(lanes), steps=K, cadence=CADENCE, hold=HOLD)
    runtime = bare((TARGET,), codec, n=lanes, recording=torch.arange(lanes), window_shape=burn.window_shape)
    assert runtime.endpoint_hold_steps == HOLD
    codec.record_slot, runtime.burn_in, runtime.alg = runtime.record_slot, burn, alg
    runtime._bind_record_kernel()
    codec.tracker.episode_goal_index[:] = codec.tracker.ladder.ended_target[:] = TARGET
    # The reset around the recordings: no simulator, and no episode statistics of the task state the fakes lack.
    runtime.env.reset_buf, runtime.env.episode_length_buf = torch.ones(lanes, dtype=torch.bool), torch.ones(lanes)
    runtime._original_reset = lambda env_ids: None
    runtime._count_episode_outcomes = runtime._record_episode_groups = lambda *args: None
    return runtime, obs


def _record(lanes):
    """Drive the recorder over each lane's consecutive ``lanes`` episodes (the lanes start together, each episode begins
    at a reset) and return the staged rows as (lane, episode index) -> row, with ``start`` the episode's first step."""
    runtime, obs = _recorder(len(lanes))
    tracker, transition = runtime.state_codec.tracker, runtime.alg.transition
    every = torch.arange(len(lanes))
    base = (LANE * (every + 1)).float()
    starts = [[sum(episode.length for episode in lane[:index]) for index in range(len(lane) + 1)] for lane in lanes]
    current = [0] * len(lanes)

    def frame(step, chosen):
        """The task state at the boundary before ``step`` in the lanes ``chosen``."""
        tracker.live_states[:] = (base + step)[:, None]
        for lane in chosen:
            episode, index = lanes[lane][current[lane]], step - starts[lane][current[lane]]
            tracker.live_errors[lane] = episode.errors.get(index, 1.0)
            tracker.lift.lifted[lane] = episode.is_lifted(index)
            tracker.ladder.step_fresh_paid[lane] = int(index in episode.paid)

    tracker.ladder.h.fill_(3)
    runtime.reset(every)                                             # the episodes start; nothing is recorded yet
    runtime.candidates.clear()
    running = list(range(len(lanes)))
    for step in range(max(ends[-1] for ends in starts)):
        frame(step, running)
        runtime.alg.storage.step = step % CADENCE
        value = base + step
        transition.hidden_states = tuple((value[None, :, None].expand(1, -1, HIDDEN).clone(),) * 2 for _ in range(2))
        transition.observations = TensorDict({name: value[:, None].expand_as(group).clone()
                                              for name, group in obs.items()}, batch_size=[len(lanes)])
        runtime.record_step()
        ending = [lane for lane in running if starts[lane][current[lane] + 1] == step + 1]
        if ending:
            frame(step + 1, ending)
            runtime.reset(torch.tensor(ending))
            for lane in ending:
                current[lane] += 1
            running = [lane for lane in running if current[lane] < len(lanes[lane])]
            # A lane without a further episode records nothing more.
            runtime.record_ready[[lane for lane in ending if lane not in running]] = False
    staged = runtime.candidates.select(runtime.candidates.rows())
    rows = {}
    for index in range(len(staged["uid"])):
        row = {name: value[index] for name, value in staged.items()}
        lane, step = divmod(int(row["states"][0]), LANE)
        # The frame at an episode boundary is the ended episode's terminal one: no episode's first frame is a candidate.
        episode = next(i for i, start in enumerate(starts[lane - 1]) if start >= step) - 1
        rows[lane - 1, episode] = dict(row, lane=lane - 1, step=step, start=starts[lane - 1][episode])
    assert len(rows) == len(staged["uid"])
    return runtime, rows


def _check(runtime, row):
    """The row's window holds the inputs of exactly the steps before its frame, from its start memory's step on."""
    codec, step = runtime.state_codec, row["step"]
    length = int(codec.window_length(row["states"][None]))
    first = step - length
    assert min(K, step - row["start"]) <= length <= K + CADENCE - 1 and first >= row["start"]
    value = LANE * (row["lane"] + 1)
    stored = row["window"][:length]
    assert torch.equal(stored, stored[:, :1].expand_as(stored))                      # one step's inputs in every row
    assert (stored[:, 0] - value).tolist() == list(range(first, step))
    assert not bool(row["window"][length:].any())
    memory = row["states"][codec.physical_width:codec.physical_width + codec.memory_width]
    assert torch.equal(memory, torch.full_like(memory, 0.0 if first == row["start"] else value + first))


BEFORE = Episode(73, paid=(20,))                                     # each case's lane ends another episode first
CASES = {
    # name: (the episode, its candidate's frame, whether that is a milestone)
    "no_lift_milestone": (Episode(90, paid=(70,)), 70, True),
    "no_lift_fallback": (Episode(90, errors={60: 0.1}), 60, False),
    "short_lift": (Episode(100, lifted=((40, 51),), paid=(70,)), 70, True),
    "long_lift": (Episode(150, lifted=((40, 99),), paid=(120,)), 120, True),
    "two_lifts": (Episode(130, lifted=((30, 41), (60, 64)), paid=(90,)), 90, True),
    "lift_right_after_the_start": (Episode(80, lifted=((1, 12),), paid=(30,)), 30, True),
    "milestone_on_the_return": (Episode(80, lifted=((30, 41),), paid=(42,)), 42, True),
    "milestone_just_before_a_lift": (Episode(130, lifted=((41, 100),), paid=(40,)), 40, True),
    "milestone_between_two_lifts": (Episode(160, lifted=((30, 41), (71, 130)), paid=(70,)), 70, True),
    "milestone_off_the_table": (Episode(130, lifted=((50, 70),), paid=(40, 60)), 40, True),
    "fallback_after_a_lift": (Episode(120, lifted=((40, 51),), errors={70: 0.1}), 70, False),
    # A fallback is decided HOLD frames after its capture, all of them recorded: frame 75 decides frame 60.
    "fallback_decided_before_a_lift": (Episode(150, lifted=((76, 120),), errors={50: 0.2, 60: 0.1}), 60, False),
    "fallback_with_a_lift_in_its_hold": (Episode(150, lifted=((75, 86),), errors={50: 0.2, 60: 0.1}), 50, False),
    "fallback_with_a_long_lift_in_its_hold": (Episode(180, lifted=((68, 120),), errors={50: 0.2, 60: 0.1}), 50, False),
    "terminal_milestone_after_a_lift": (Episode(80, lifted=((40, 51),), paid=(30, 80)), 80, True),
    "fallback_decided_at_the_terminal_frame": (Episode(100, lifted=((40, 51),), errors={85: 0.1}), 85, False),
    "ended_off_the_table": (Episode(100, lifted=((20, 31), (70, 100)), paid=(60, 100)), 60, True),
}


@pytest.fixture(scope="module")
def recorded():
    return _record([(BEFORE, episode) for episode, _, _ in CASES.values()])


@pytest.mark.parametrize("name", CASES)
def test_a_recorded_window_holds_the_steps_before_its_frame(recorded, name):
    runtime, rows = recorded
    lane = list(CASES).index(name)
    _, expected, milestone = CASES[name]
    row = rows[lane, 1]
    assert (row["step"] - row["start"], bool(row["milestone"])) == (expected, milestone)
    _check(runtime, row)


def test_the_start_memory_is_the_boundarys_in_every_phase_of_the_rollout():
    """The recorder's ring keeps no start memory: a frame takes it from its boundary's snapshot when it is adopted (a
    milestone at once, a fallback HOLD steps later) or staged (a terminal frame). Every phase of the rollout for each kind,
    with episodes that began before the window and inside it: the right snapshot (_check), also in the last step before the
    next boundary overwrites it."""
    lanes, kinds = [], ("milestone", "fallback", "terminal")
    before = Episode(5 * CADENCE, lifted=((0, 5 * CADENCE),))        # nothing recorded, then an episode at a boundary
    for phase in range(CADENCE):
        for index in (3, 17, 40):                                    # inside the first window, just behind it, far behind
            frame = index + phase
            lanes += [(before, Episode(frame + HOLD + 5, paid=(frame,))), (before, Episode(frame + HOLD + 5, errors={frame: 0.1})),
                      (before, Episode(frame, paid=(frame,)))]
    runtime, rows = _record(lanes)
    burn, ages, zero = runtime.burn_in, {kind: set() for kind in kinds}, 0
    assert burn.boundaries == 3
    for lane in range(len(lanes)):
        kind, row = kinds[lane % 3], rows[lane, 1]
        assert row["step"] - row["start"] == (3, 17, 40)[lane // 3 % 3] + lane // 9 and bool(row["milestone"]) == (kind != "fallback")
        _check(runtime, row)
        length = int(runtime.state_codec.window_length(row["states"][None]))
        if length < row["step"] - row["start"]:                      # from a boundary: its age when the frame took it
            ages[kind].add(length + (HOLD if kind == "fallback" else 0))
        zero += length == row["step"] - row["start"]
    assert ages["milestone"] == ages["terminal"] == set(range(K, K + CADENCE)) and zero > 30
    # The oldest: a step before the snapshot's slot is written again, boundaries x CADENCE steps after it.
    assert ages["fallback"] == set(range(K + HOLD, K + CADENCE + HOLD)) and max(ages["fallback"]) == 3 * CADENCE - 2


def test_every_window_of_a_random_stream_holds_the_steps_before_its_frame():
    """Episodes with random lengths, lifts, payments and errors: every staged row, of either kind."""
    generator = torch.Generator().manual_seed(7)
    integer = lambda low, high: int(torch.randint(low, high, (), generator=generator))  # noqa: E731

    def episode():
        lifted, frame = [], integer(1, 60)
        while frame < 200 and len(lifted) < 3 and integer(0, 3):
            lifted.append((frame, frame + integer(2, 60)))
            frame = lifted[-1][1] + integer(2, 60)
        length = integer(20, 200)
        return Episode(length, tuple(lifted), tuple(integer(1, length + 1) for _ in range(integer(0, 4))),
                       {frame: 1.0 - 0.005 * integer(0, 200) for frame in range(length + 1)})

    lanes = [tuple(episode() for _ in range(6)) for _ in range(24)]
    runtime, rows = _record(lanes)
    after = [bool(row["milestone"]) for (lane, index), row in rows.items()
             if any(first < row["step"] - row["start"] for first, _ in lanes[lane][index].lifted)]
    assert after.count(True) > 20 and after.count(False) > 5                 # rows of either kind recorded after a lift
    for row in rows.values():
        _check(runtime, row)
