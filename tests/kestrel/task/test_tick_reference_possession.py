"""A physics tick computes its reference possession once (task_state._tick), from one count of the loaded validated
reference fingers: every read of current_reference_possession inside the tick returns that value, reads outside a tick
compute it; the control boundary's tick also keeps it for the ladder's event (boundary_reference_possession). The tick's
value - the torch steps (reference_possession_at) and the fused launch (tick_kernel.TickKernels.reference_possession) -
equals the separate computation bit for bit."""
from __future__ import annotations

import math

import pytest
import torch

from manipulation.tasks.kestrel.task.state.task_state import KestrelTaskState
from tests.kestrel.task import tick_records

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="The fused kernels run on CUDA.")


def test_reads_inside_a_tick_take_the_tick_value_and_compute_outside():
    tracker = object.__new__(KestrelTaskState)
    computed = []

    def reference_possession_at(level):
        computed.append(level)
        return torch.tensor([True, False])

    tracker.reference_possession_at = reference_possession_at
    tracker.episode_course_lambda = torch.zeros(2)
    assert torch.equal(tracker.current_reference_possession, torch.tensor([True, False])) and len(computed) == 1
    memo = torch.tensor([False, True])
    tracker._tick_reference_possession = memo
    assert tracker.current_reference_possession is memo and len(computed) == 1


def test_the_tick_clears_its_value_also_when_a_step_raises_and_the_boundary_tick_keeps_it():
    tracker = object.__new__(KestrelTaskState)
    tracker._sample_contact_directions = lambda: None
    tracker._tick_reference_possession_now = lambda: (torch.tensor([True, False]), torch.tensor([True, True]))
    tracker.boundary_reference_possession = torch.zeros(2, dtype=torch.bool)

    def fail(sample):
        assert tracker._tick_reference_possession is not None
        raise RuntimeError("step")

    tracker._tick_after_contact = fail
    with pytest.raises(RuntimeError):
        tracker._tick(object())
    assert tracker._tick_reference_possession is None and not tracker.boundary_reference_possession.any()
    assert tracker._tick_identity_possession is None
    tracker._tick_after_contact = lambda sample: None
    tracker._endpoint_sample = True
    tracker._tick(object())
    assert tracker.boundary_reference_possession.tolist() == [True, False]


@pytest.fixture(scope="module")
def table():
    """The default target set's reference-table payload and the body names (each test builds its own table)."""
    from manipulation.tasks.kestrel.core.mdp.reference_contact import (
        ANNOTATION_PATH, ReferenceTable, geometry_arrays)
    from manipulation.tasks.kestrel.core.targets.defaults import DEFAULT_TARGET_SET
    from manipulation.tasks.kestrel.core.targets.reference_contacts import read_reference_table
    from manipulation.tasks.kestrel.core.targets.target_set import resolve

    payload, _ = read_reference_table(str(resolve(DEFAULT_TARGET_SET)))
    return payload, geometry_arrays(ANNOTATION_PATH)[0]


def _levels(device):
    from manipulation.tasks.kestrel.task.course.ladder import (
        FINAL_STAGE_TICK, FINAL_STRICT_TICK, TICKS_PER_LEVEL)
    edge = torch.tensor((FINAL_STAGE_TICK - 0.01) / TICKS_PER_LEVEL, dtype=torch.float32)
    values = [0.0, 0.1, 0.7, 0.8, 1.0, FINAL_STAGE_TICK / TICKS_PER_LEVEL,
              FINAL_STRICT_TICK / TICKS_PER_LEVEL, math.nan, math.inf, -math.inf, 3.0e38,
              float(edge), float(torch.nextafter(edge, torch.tensor(0.0))), float(torch.nextafter(edge, torch.tensor(9.0)))]
    return torch.tensor(values, dtype=torch.float32, device=device)


def _tracker(table, device, semantics, fused, n):
    from manipulation.tasks.kestrel.core.mdp.reference_contact import ReferenceTable
    from tests.kestrel.task.test_tick_kernels import _tracker as tick_tracker

    payload, bodies = table
    t = tick_tracker(n, device, fused, 0.0, {})
    t.cfg.possession_semantics = semantics
    # The tick kernels read the semantics' witnesses at construction: built again for this semantics on first use.
    t._fixed_tick_kernels = None
    reference = ReferenceTable(payload, bodies, device)
    reference.covered[::7] = False  # targets without reference fingers: physical S2
    t._fixed_reference_table, t._fixed_reference_finger_mask = reference, None
    t.current_contact_signature = torch.zeros(n, 5, dtype=torch.bool, device=device)
    t.current_side_realized = torch.zeros(n, 5, dtype=torch.bool, device=device)
    t.current_possession = torch.zeros(n, dtype=torch.bool, device=device)
    t.episode_goal_index = torch.zeros(n, dtype=torch.long, device=device)
    t.episode_course_lambda = torch.zeros(n, dtype=torch.float32, device=device)
    return t


def _draw(t, generator):
    """This tick's inputs into the tracker's buffers (in place, as the contact sample writes them): every row of the
    table, ids outside it (below, between, above, -1), every level of the course and its edge cases."""
    device, n = t.current_possession.device, t.current_possession.shape[0]
    ids = t._fixed_reference_table.target_ids
    known = ids[torch.randint(0, len(ids), (n,), generator=generator, device=device)]
    unknown = torch.tensor([-1, int(ids[0]) - 1, int(ids[-1]) + 1, int(ids[-1]) + 1000, 0], device=device)
    pick = torch.randint(0, len(unknown), (n,), generator=generator, device=device)
    t.episode_goal_index.copy_(torch.where(torch.rand(n, generator=generator, device=device) < 0.1, unknown[pick], known))
    levels = _levels(device)
    t.episode_course_lambda.copy_(levels[torch.randint(0, len(levels), (n,), generator=generator, device=device)])
    rate = 0.1 + 0.8 * torch.rand(1, generator=generator, device=device)
    t.current_contact_signature.copy_(torch.rand(n, 5, generator=generator, device=device) < rate)
    t.current_side_realized.copy_(torch.rand(n, 5, generator=generator, device=device) < rate)
    t.current_possession.copy_(torch.rand(n, generator=generator, device=device) < 0.5)


def _separate(t):
    """The value outside a tick: reference_possession_at the active band's level."""
    assert t._tick_reference_possession is None
    return t.reference_possession_at(t.episode_course_lambda)


def _identity(t):
    """The identity-witness value outside a tick: the loaded validated fingers whatever the semantics."""
    return t.reference_possession_of(t.current_contact_signature, t.episode_goal_index, t.current_possession)


SEMANTICS = ("reference_finger_identity_gates_v2", "reference_side_realized_gates_v1",
             "reference_side_realized_final_gates_v1")


@pytest.mark.parametrize("semantics", SEMANTICS)
@pytest.mark.parametrize("device,fused", [("cpu", False), pytest.param("cuda", False, marks=cuda),
                                          pytest.param("cuda", True, marks=cuda)])
def test_the_ticks_possession_equals_the_separate_computation(table, semantics, device, fused):
    from manipulation.tasks.kestrel.task.state.task_state import POSSESSION_SEMANTICS_VALUES

    assert set(SEMANTICS) == set(POSSESSION_SEMANTICS_VALUES)
    n = 4099
    generator = torch.Generator(device=device).manual_seed(SEMANTICS.index(semantics))
    t = _tracker(table, device, semantics, fused, n)
    for tick in range(12):
        _draw(t, generator)
        expected = _separate(t)
        actual, identity = t._tick_reference_possession_now()
        if fused:
            assert t._fixed_tick_kernels.reference_possession_applies()
        else:
            assert t._fixed_tick_kernels is None
        tick_records.assert_bits_equal(actual, expected, tick)
        # The contact rows' identity S2 (Codex round 3 item 5): the loaded fingers under every semantics, so under the
        # every-band side semantics it differs from the gates' witnesses.
        tick_records.assert_bits_equal(identity, _identity(t), (tick, "identity"))
        if semantics == "reference_side_realized_gates_v1":
            assert bool((identity != actual).any())
        assert bool(expected.any()) and bool((~expected).any())


@cuda
@pytest.mark.parametrize("fused", [False, True])
def test_the_tick_installs_its_value_for_every_read(table, fused):
    from manipulation.tasks.kestrel.task.state.task_state import (
        SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS)

    generator = torch.Generator(device="cuda").manual_seed(7)
    t = _tracker(table, "cuda", SIDE_REALIZED_FINAL_POSSESSION_SEMANTICS, fused, 257)
    _draw(t, generator)
    expected = _separate(t)
    reads = []
    t._sample_contact_directions = lambda: None
    t._tick_after_contact = lambda sample: reads.append(
        (t.current_reference_possession, t.current_reference_possession))
    t._tick(object())
    (reference, again), = reads
    assert again is reference
    tick_records.assert_bits_equal(reference, expected, "reference")
    assert t._tick_reference_possession is None


@cuda
def test_other_layouts_take_the_torch_steps(table):
    generator = torch.Generator(device="cuda").manual_seed(3)
    t = _tracker(table, "cuda", "reference_side_realized_final_gates_v1", True, 64)
    _draw(t, generator)
    t._tick_kernels()
    assert t._fixed_tick_kernels.reference_possession_applies()
    t.episode_course_lambda = t.episode_course_lambda.double()
    assert not t._fixed_tick_kernels.reference_possession_applies()
    tick_records.assert_bits_equal(t._tick_reference_possession_now()[0], _separate(t), "torch steps")

