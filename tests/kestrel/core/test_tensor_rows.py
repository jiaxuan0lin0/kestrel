import math
from types import SimpleNamespace

import pytest
import torch

from manipulation.tensor_rows import fill_rows, row_index

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]
DTYPES = (torch.bool, torch.uint8, torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64)
VALUES = (False, True, 0, 1, -1, 7, 255, 256, 2**40, 0.0, -0.0, 0.1, 1.5, -2.25, 1e-45, 3e38, 70000.0, math.inf,
          -math.inf, math.nan)
SHAPES = ((9,), (9, 3), (9, 2, 4))


def _bits(tensor):
    if tensor.dtype == torch.bool:
        return tensor
    width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[tensor.element_size()]
    return tensor.view(width)


def _indices(device):
    return {
        "int32": torch.tensor([1, 4, 8], dtype=torch.int32, device=device),
        "int64": torch.tensor([0, 3, 3, 7], dtype=torch.int64, device=device),
        "negative": torch.tensor([-1, 2], dtype=torch.int64, device=device),
        "empty_int32": torch.empty(0, dtype=torch.int32, device=device),
        "empty_int64": torch.empty(0, dtype=torch.int64, device=device),
        "scalar": torch.tensor(5, device=device),
        "mask": torch.arange(9, device=device) % 3 == 1,
        "all": slice(None),
        "slice": slice(2, 7),
        "list": [6, 2],
    }


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_fill_rows_writes_what_the_indexed_assignment_writes(device, dtype):
    generator = torch.Generator().manual_seed(3)
    for shape in SHAPES:
        start = (torch.randn(shape, generator=generator, dtype=torch.float64) * 100).to(device)
        start = start > 0 if dtype == torch.bool else start.to(dtype)
        for name, ids in _indices(device).items():
            for value in VALUES:
                reference, filled = start.clone(), start.clone()
                try:
                    reference[ids] = value
                except (RuntimeError, OverflowError) as error:
                    with pytest.raises(type(error)):
                        fill_rows(filled, ids, value)
                    continue
                fill_rows(filled, ids, value)
                assert torch.equal(_bits(reference), _bits(filled)), (shape, name, value)


@pytest.mark.parametrize("device", DEVICES)
def test_row_index_converts_int32_ids_once_and_keeps_every_other_form(device):
    ids = _indices(device)
    assert row_index(None) == slice(None)
    converted = row_index(ids["int32"])
    assert converted.dtype == torch.int64 and torch.equal(converted, ids["int32"].long())
    for name in ("int64", "mask", "all", "slice", "list"):
        assert row_index(ids[name]) is ids[name]


def _reset_states(device):
    """The per-environment states whose resets write through fill_rows, as the task builds them."""
    from manipulation.robots import H22_JOINT_NAMES
    from manipulation.tasks.kestrel.core.mdp.potential import AbsolutePotentialCredit
    from manipulation.tasks.kestrel.core.mdp.reference_contact import (
        RetainedAuxiliaryCredit, SignedAuxiliaryCredit)
    from manipulation.tasks.kestrel.core.sensing.feedforward_fight import HandFeedforwardFightMeter
    from manipulation.tasks.kestrel.core.sensing.hand_command_over_limit import HandOverLimitMeter
    from manipulation.tasks.kestrel.core.sensing.hand_feedforward_bias import joint_fingers
    from manipulation.tasks.kestrel.core.sensing.safety import ContactSafetyState
    from manipulation.tasks.kestrel.core.task_state.certificate_window import CertificateWindow
    from manipulation.tasks.kestrel.core.task_state.lifecycle import TouchLifecycle
    from manipulation.tasks.kestrel.task.guidance.contact_memory import ContactMemory
    from manipulation.tasks.kestrel.task.state.lifecycle import KestrelLifecycle
    from manipulation.tasks.kestrel.task.course.lift import LiftState
    n, dt = 37, 1.0 / 240.0
    steps = dict(grasp_confirm_steps=3, touch_ready_steps=2, grasp_stable_steps=4, pose_gate_release_steps=2,
                 physics_dt=dt)
    return {
        "touch_lifecycle": TouchLifecycle(n, device, **steps),
        "kestrel_lifecycle": KestrelLifecycle(n, device, **steps),
        "safety": ContactSafetyState(n, device, physics_dt=dt, hand_table_allowance_n=5.0,
                                     hand_table_duration_cost_rate=1.0, hand_table_excess_force_cost_rate=1.0,
                                     hand_table_max_cost_rate=2.0, hand_table_sustained_limit_n=30.0,
                                     sustained_limit_window_steps=12, hand_table_instant_limit_n=80.0,
                                     hand_object_instant_limit_n=90.0, hand_object_sustained_limit_n=40.0),
        "potential_credit": AbsolutePotentialCredit(n, device, discount=0.998, components=3, upper_bound=4.0),
        "lift": LiftState(n, device, physics_dt=dt, hold_steps=6, carry_ticks=4, control_ticks=4),
        "hand_over_limit": HandOverLimitMeter(n, len(H22_JOINT_NAMES), dt, 4 * dt, device,
                                              joint_finger=joint_fingers(H22_JOINT_NAMES)),
        "feedforward_fight": HandFeedforwardFightMeter(n, 4 * dt, device),
        "certificate": CertificateWindow(n, device, torch.float32, window_s=0.25, physics_dt=dt),
        "contact_memory": ContactMemory(n, device, dt),
        "auxiliary_credit": SignedAuxiliaryCredit(n, device),
        "retained_credit": RetainedAuxiliaryCredit(n, device),
        "reference_guidance": _Guidance(
            credit=SignedAuxiliaryCredit(n, device), endpoint_credit=RetainedAuxiliaryCredit(n, device),
            diagnostics=SimpleNamespace(recall=torch.zeros(n, device=device),
                                        active=torch.zeros(n, dtype=torch.bool, device=device),
                                        episode_credit=torch.zeros(n, device=device))),
    }


class _Guidance(SimpleNamespace):
    """ReferenceContactGuidance's reset on its per-environment state alone (no manager term)."""

    def reset(self, env_ids=None):
        from manipulation.tasks.kestrel.core.mdp.reference_contact import ReferenceContactGuidance

        ReferenceContactGuidance.reset(self, env_ids)


def _tensors(obj, prefix="", seen=None):
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return {}
    seen.add(id(obj))
    found = {}
    for name, value in sorted(vars(obj).items()):
        if isinstance(value, torch.Tensor):
            found[prefix + name] = value
        elif type(value).__module__.startswith("manipulation") or type(value).__name__ == "SimpleNamespace":
            found.update(_tensors(value, f"{prefix}{name}.", seen))
    return found


def _randomize(obj, generator):
    for tensor in _tensors(obj).values():
        if tensor.dtype == torch.bool:
            tensor.copy_(torch.rand(tensor.shape, generator=generator) > 0.5)
        elif tensor.dtype.is_floating_point:
            tensor.copy_(torch.randn(tensor.shape, generator=generator, dtype=torch.float64) * 10)
        else:
            tensor.copy_(torch.randint(-5, 50, tensor.shape, generator=generator))


def _assignment_reference(monkeypatch):
    """The resets as written before fill_rows: ``buffer[ids] = value`` with the ids as given."""
    import importlib

    def assign(buffer, ids, value):
        buffer[ids] = value

    from manipulation.tasks.kestrel.core.kernels.row_fills import RowFills

    monkeypatch.setattr(RowFills, "__call__", lambda self, ids, entries: [assign(b, ids, v) for b, v in entries])
    for module in ("core.task_state.lifecycle", "task.state.lifecycle", "core.mdp.potential",
                   "core.sensing.safety", "task.course.lift", "core.sensing.hand_command_over_limit",
                   "core.sensing.feedforward_fight", "core.sensing.hand_feedforward_bias",
                   "core.task_state.certificate_window", "task.guidance.contact_memory",
                   "core.mdp.reference_contact"):
        module = importlib.import_module("manipulation.tasks.kestrel." + module)
        if hasattr(module, "fill_rows"):
            monkeypatch.setattr(module, "fill_rows", assign)
        if hasattr(module, "row_index"):
            monkeypatch.setattr(module, "row_index", lambda env_ids: slice(None) if env_ids is None else env_ids)


@pytest.mark.parametrize("device", DEVICES)
def test_the_resets_write_what_the_indexed_assignments_write(device, monkeypatch):
    import copy
    n = 37
    id_forms = {
        "int32": torch.tensor([0, 5, 6, 36, 5], dtype=torch.int32, device=device),
        "int64": torch.tensor([3, 17, 20], dtype=torch.int64, device=device),
        "empty_int32": torch.empty(0, dtype=torch.int32, device=device),
        "mask": torch.arange(n, device=device) % 4 == 1,
        "slice": slice(None),
        "none": None,
    }
    for seed, (name, state) in enumerate(_reset_states(device).items()):
        _randomize(state, torch.Generator().manual_seed(seed))
        for form, ids in id_forms.items():
            fast, reference = copy.deepcopy(state), copy.deepcopy(state)
            fast.reset(ids)
            with monkeypatch.context() as patch:
                _assignment_reference(patch)
                reference.reset(ids)
            a, b = _tensors(fast), _tensors(reference)
            assert a.keys() == b.keys()
            for key in a:
                assert a[key].dtype == b[key].dtype and torch.equal(_bits(a[key]), _bits(b[key])), (name, form, key)
            changed = any(not torch.equal(_bits(a[key]), _bits(_tensors(state)[key])) for key in a)
            assert changed == (form != "empty_int32"), (name, form)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_the_resets_do_not_synchronize(monkeypatch):
    states = _reset_states("cuda")
    ids = torch.tensor([1, 4, 9, 30], dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for state in states.values():
            state.reset(ids)
        with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="synchroniz"):
            _assignment_reference(patch)
            states["safety"].reset(ids)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fill_rows_does_not_synchronize_where_the_indexed_assignment_does():
    buffer = torch.zeros(64, 3, device="cuda")
    ids = row_index(torch.arange(0, 64, 5, dtype=torch.int32, device="cuda"))
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        with pytest.raises(RuntimeError, match="synchroniz"):
            buffer[ids] = 1.5
        for value in (0.0, 2, True, math.inf):
            fill_rows(buffer, ids, value)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def _fill_value(dtype, value):
    """``value`` where fill_rows accepts it for ``dtype`` (no overflow error)."""
    if dtype.is_floating_point:
        return 1.0 if dtype in (torch.float16, torch.bfloat16) and abs(value) > 6e4 else value
    if isinstance(value, float):
        return value if math.isfinite(value) and 0 <= value < 200 else 2.5
    return value if dtype not in (torch.bool, torch.uint8) or 0 <= value < 256 else 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_row_fills_write_what_fill_rows_writes_in_one_launch():
    """RowFills (the resets' merged row fills): every dtype, row shape and value as fill_rows, the table's buffers in
    one launch, the others (float16 / bfloat16, a non-contiguous view) by fill_rows; a changed value or buffer
    rebuilds the table."""
    from manipulation.tasks.kestrel.core.kernels.row_fills import RowFills

    generator = torch.Generator().manual_seed(11)
    buffers = []
    for dtype in DTYPES:
        for shape in SHAPES:
            start = (torch.randn(shape, generator=generator, dtype=torch.float64) * 100).to("cuda")
            buffers.append(start > 0 if dtype == torch.bool else start.to(dtype))
    buffers.append(torch.randn(9, 6, generator=generator).to("cuda")[:, ::2])
    fills = RowFills("cuda")
    ids = torch.tensor([0, 3, 7, 8], dtype=torch.int64, device="cuda")
    values = [value for value in VALUES if not isinstance(value, int) or abs(value) < 2**31]
    for round_ in range(3):
        entries = [(buffer, _fill_value(buffer.dtype, values[(k + 5 * round_) % len(values)]))
                   for k, buffer in enumerate(buffers)]
        reference = [buffer.clone() for buffer in buffers]
        rest = [k for k, b in enumerate(buffers) if b.dtype in (torch.float16, torch.bfloat16) or not b.is_contiguous()]

        def kernels(fn):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
                fn()
                torch.cuda.synchronize()
            return [e.name for e in profile.events()
                    if e.device_type == torch.autograd.DeviceType.CUDA and "Memcpy" not in e.name]

        fallback = kernels(lambda: [fill_rows(reference[k], ids, entries[k][1]) for k in rest])
        for k, (target, (_, value)) in enumerate(zip(reference, entries)):
            if k not in rest:
                fill_rows(target, ids, value)
        merged = kernels(lambda: fills(ids, entries))
        for k, (target, buffer) in enumerate(zip(reference, buffers)):
            assert torch.equal(_bits(target), _bits(buffer)), (round_, k, buffer.dtype, buffer.shape, entries[k][1])
        assert len(merged) == 1 + len(fallback), (merged, fallback)
        if round_ == 1:
            buffers[0] = buffers[0].clone()
