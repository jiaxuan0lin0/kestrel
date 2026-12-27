"""The burn-in of a restored continuation-pool frame's LSTM memory (pool/burn_in.py, user 11-21, K = 16): a
frame's window - the h/c at its start (zero at the episode start, else a rollout boundary's) and the inputs from there to
the frame - replayed through the networks gives the memory the lane had before the frame's observation; after a restore
and PPO's done-reset the restored lane holds the replayed memory and a native lane of the same reset zero. CPU, the SAPG
D2 actor and the recurrent critic of test_sapg_identity (their fused groups: policy; policy and progress)."""
from types import SimpleNamespace

import torch

from manipulation.tasks.kestrel.core.mdp.observations import FINAL_GRASP_TARGET_CONDITION_DIM
from manipulation.tasks.kestrel.core.rl.model.model import OBJECT_INDEX_COLUMN
from manipulation.tasks.kestrel.task.pool.burn_in import BurnIn
from tests.kestrel.core.test_sapg_identity import CONFIG, observations, sapg_models

LANES, STEPS, CADENCE, HOLD, K = 6, 112, 16, 3, 16
TARGET = slice(OBJECT_INDEX_COLUMN, OBJECT_INDEX_COLUMN + FINAL_GRASP_TARGET_CONDITION_DIM)


def _stream(seed=5):
    """Observations of LANES lanes for STEPS steps (each lane's target condition fixed, as within an episode) and the
    episode ends (done after the step)."""
    generator = torch.Generator().manual_seed(seed)
    blocks = torch.arange(LANES) % CONFIG.blocks
    target = torch.randn(LANES, FINAL_GRASP_TARGET_CONDITION_DIM, generator=generator)
    stream = []
    for _ in range(STEPS):
        obs = observations(LANES, blocks, generator)
        obs["policy"][:, TARGET] = target
        stream.append(obs)
    dones = torch.zeros(STEPS, LANES, dtype=torch.bool)
    dones[[9, 40, 61, 77], [0, 1, 2, 3]] = True
    return stream, dones


def _memory(models):
    return tuple(tuple(value.clone() for value in model.get_hidden_state()) for model in models)


def _cat(state):
    return torch.cat([value[0] for pair in state for value in pair], -1)


def _run(burn, models, stream, dones, frames):
    """Drive the burn-in as the pool does; at the (step, lane, kind) entries of ``frames`` record a frame: 'terminal'
    (after the step's observation, its window assembled at once) or 'best' (before it, adopted HOLD steps later and
    assembled at the end). Returns the frames with their live memory, window, length and start memory."""
    for model in models:
        model.reset()
        model.ensure_memory(LANES)
    lanes = torch.arange(LANES)
    burn.begin_episodes(lanes)
    recorded, pending = [], []
    with torch.inference_mode():
        for step, obs in enumerate(stream):
            before = _memory(models)
            burn.begin_step(before, step % CADENCE == 0)
            for when, lane, kind in frames:
                if when == step and kind == "best":
                    memory, length = burn.frame_memory(torch.tensor([lane]), False)
                    pending.append(dict(step=step, lane=lane, live=[pair for pair in before], memory=memory,
                                        length=length, episode=int(burn.episode_start[lane])))
            for frame in pending:
                if frame["step"] + HOLD == step and "adopted" not in frame:
                    lane = torch.tensor([frame["lane"]])
                    burn.adopt(lane, torch.tensor([True]), torch.tensor([frame["step"]]), frame["length"])
                    frame["adopted"] = True
            burn.push(obs)
            for model in models:
                model.get_latent(obs)
            for when, lane, kind in frames:
                if when == step and kind == "terminal":
                    memory, length = burn.frame_memory(torch.tensor([lane]), True)
                    window = burn.windows(torch.tensor([lane]), length, torch.tensor([False]))
                    recorded.append(dict(step=step, lane=lane, live=list(_memory(models)), memory=memory,
                                         length=length, window=window, episode=int(burn.episode_start[lane])))
            ended = dones[step]
            # A best frame's window is assembled when its episode ends (or the stream does), as the pool does.
            for frame in pending:
                if "window" not in frame and (bool(ended[frame["lane"]]) or step == len(stream) - 1):
                    lane = torch.tensor([frame["lane"]])
                    frame["window"] = burn.windows(lane, frame["length"], torch.tensor([True]))
                    recorded.append(frame)
            for model in models:
                model.reset(ended)
            burn.begin_episodes(ended.nonzero().flatten())
    return recorded, stream[-1]


def test_a_replayed_window_gives_the_memory_before_the_frame_from_the_episode_start_and_from_a_boundary():
    actor, critic = sapg_models(CONFIG)
    models = (actor, critic)
    stream, dones = _stream()
    burn = BurnIn(models, stream[0], torch.arange(LANES), steps=K, cadence=CADENCE, hold=HOLD)
    assert burn.length == K + CADENCE - 1 and burn.boundaries == 2 and burn.depth == burn.length + HOLD + 1
    # Window widths: the actor's and the critic's policy group once (without the object index and the target
    # condition, rebuilt from the restored frame's observation), the critic's progress.
    width = stream[0]["policy"].shape[-1]
    assert burn.layout.width == width - FINAL_GRASP_TARGET_CONDITION_DIM + 3
    frames = [(5, 4, "terminal"),        # 6 steps into the first episode: from zero, exactly
              (13, 0, "terminal"),       # lane 0's second episode (its first ended at 9): from zero
              (70, 5, "terminal"),       # from the boundary at 48 (70 + 1 - 16 = 55 -> 48): 23 steps
              (95, 5, "terminal"),       # from 80: 16 steps
              (66, 2, "terminal"),       # lane 2's episode started at 62: from zero, 5 steps
              (30, 4, "best"),           # 30 - 16 = 14 -> the boundary at 0, the episode start: from zero, 30
              # steps, adopted at 33 and assembled at the end - every step had left the ring by then
              (52, 3, "best")]           # from the boundary at 32 (52 - 16 = 36 -> 32): 20 steps, assembled at the
    #                                      episode's end (77)
    recorded, last = _run(burn, models, stream, dones, frames)
    expected = {(5, 4): (0, 6), (13, 0): (10, 4), (70, 5): (48, 23), (95, 5): (80, 16), (66, 2): (62, 5),
                (30, 4): (0, 30), (52, 3): (32, 20)}
    worst = 0.0
    for frame in recorded:
        start, length = expected[(frame["step"], frame["lane"])]
        assert int(frame["length"]) == length
        # From zero exactly where the window reaches the episode start.
        assert bool((frame["memory"] == 0).all()) == (start == frame["episode"])
        lane = torch.tensor([frame["lane"]])
        states = burn.replay(lane, frame["memory"], frame["window"], frame["length"], frame["length"].clone(), last)
        for (h, c), (live_h, live_c) in zip(states, frame["live"]):
            for value, live in ((h, live_h), (c, live_c)):
                torch.testing.assert_close(value[:, 0], live[:, frame["lane"]], rtol=0, atol=1e-5)
                worst = max(worst, float((value[:, 0] - live[:, frame["lane"]]).abs().max()))
        # The restored episode's first act (PLAN_C_v2 4.5, A14 (1), both frame kinds): on its own first observation
        # (the new episode's state; here the lane's last one) the actor's action and the critic's value from the
        # replayed memory equal those from the donor's live memory.
        probe = last[frame["lane"]:frame["lane"] + 1]
        with torch.inference_mode():
            for model, (h, c), (live_h, live_c) in zip(models, states, frame["live"]):
                lane = slice(frame["lane"], frame["lane"] + 1)
                replayed = model(probe, hidden_state=(h, c))
                live = model(probe, hidden_state=(live_h[:, lane].contiguous(), live_c[:, lane].contiguous()))
                torch.testing.assert_close(replayed, live, rtol=0, atol=1e-5)
    print(f"burn-in replay vs live memory (CPU): max abs error {worst:.3g}")


def test_one_packed_replay_of_several_windows_equals_each_window_alone():
    actor, critic = sapg_models(CONFIG)
    models = (actor, critic)
    stream, dones = _stream(seed=7)
    burn = BurnIn(models, stream[0], torch.arange(LANES), steps=K, cadence=CADENCE, hold=HOLD)
    frames = [(70, 5, "terminal"), (66, 2, "terminal"), (13, 0, "terminal")]
    recorded, last = _run(burn, models, stream, dones, frames)
    lanes = torch.tensor([frame["lane"] for frame in recorded])
    memory = torch.cat([frame["memory"] for frame in recorded])
    windows = torch.cat([frame["window"] for frame in recorded])
    lengths = torch.cat([frame["length"] for frame in recorded])
    together = burn.replay(lanes, memory, windows, lengths, lengths.clone(), last)
    for k, frame in enumerate(recorded):
        alone = burn.replay(lanes[k:k + 1], frame["memory"], frame["window"], frame["length"],
                            frame["length"].clone(), last)
        for (h, c), (h1, c1) in zip(together, alone):
            torch.testing.assert_close(h[:, k:k + 1], h1, rtol=0, atol=1e-6)
            torch.testing.assert_close(c[:, k:k + 1], c1, rtol=0, atol=1e-6)


def test_a_restore_after_the_done_reset_installs_the_replayed_memory_and_a_native_lane_keeps_zero():
    from manipulation.tasks.kestrel.task.pool.paired_memory import (
        PairedMemoryCodec)

    actor, critic = sapg_models(CONFIG)
    models = (actor, critic)
    stream, dones = _stream(seed=9)
    burn = BurnIn(models, stream[0], torch.arange(LANES), steps=K, cadence=CADENCE, hold=HOLD)
    recorded, last = _run(burn, models, stream, dones, [(70, 5, "terminal")])
    (frame,) = recorded

    class Physical:
        width, layout, columns = 3, [("x", [3], 0, 3)], {"x": slice(0, 3)}

        def attach_memory(self, width):
            pass

        def restore(self, ids, packed):
            self.restored = (ids.clone(), packed.clone())

    alg = SimpleNamespace(actor=actor, critic=critic)
    codec = PairedMemoryCodec(Physical(), alg, LANES)
    codec.burn_in = burn
    row = torch.cat((torch.tensor([[7.0, 8.0, 9.0]]), frame["memory"], frame["length"].float()[:, None]), -1)
    generator = torch.Generator().manual_seed(1)
    for model in models:
        model.set_hidden_state(tuple(torch.randn(1, LANES, model.recurrent_hidden_size, generator=generator)
                                     for _ in range(2)))
    restored, native = 2, 3                 # lane 2 is of another SAPG block than the frame's lane 5
    codec.restore(torch.tensor([restored]), row, frame["window"], frame["length"].clone())
    dones = torch.zeros(LANES, dtype=torch.bool)
    dones[[restored, native]] = True
    # The restored lane's own observation carries the restored episode's target condition.
    last = last.clone()
    last["policy"][restored, TARGET] = last["policy"][frame["lane"], TARGET]
    with torch.inference_mode():
        for model in models:
            model.reset(dones)
        codec.apply_pending(last)
    # The restored lane: the replayed memory (= the frame's lane's live memory); the native lane zero.
    for model, (live_h, live_c) in zip(models, frame["live"]):
        h, c = model.get_hidden_state()
        torch.testing.assert_close(h[:, restored], live_h[:, frame["lane"]], rtol=0, atol=1e-5)
        torch.testing.assert_close(c[:, restored], live_c[:, frame["lane"]], rtol=0, atol=1e-5)
        assert not bool(h[:, native].any()) and not bool(c[:, native].any())
    assert torch.equal(codec.physical.restored[1], row[:, :3]) and not codec.pending
