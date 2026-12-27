"""The Newton physics step's health counters (core/newton/solver_health.py) on the hand-box-table worlds of
test_contact_sensing: the per-substep kernel folds MuJoCo Warp's iterations, overflow bits and the capacity peaks into
one counter vector that the contact sensing's drain reads in its one copy, reports and clears."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from manipulation.tasks.kestrel.core.newton import solver_health as sh
from tests.kestrel.core.test_contact_sensing import BOX_HALF, DEVICE, TABLE_TOP_Z, Scene, build


@pytest.fixture(scope="module")
def scene():
    pose = wp.transform(wp.vec3(0.2, 0.2, TABLE_TOP_Z + BOX_HALF + 0.0005), wp.quat_identity())
    s = Scene(build(4, pose, -9.81))
    kinds = [s.solver.ObservableKind.CONTACT_F, s.solver.ObservableKind.OVERFLOW,
             s.solver.ObservableKind.SOLVER_ITERATIONS]
    s.observables = s.solver.observables(kinds, contacts=s.contacts)
    return s


def test_the_counters_hold_the_steps_iterations_and_peaks_and_the_drain_reads_and_clears_them(scene):
    backend = SimpleNamespace(solver=scene.solver, collision_pipeline=scene.pipeline, contacts=scene.contacts)
    health = sh.SolverHealth(backend, scene.observables, DEVICE)
    scene.sensing.health_sources.append(health)
    worlds, steps = 4, 30
    iterations, pairs, rigid, nacon, nefc = [], [], [], [], []
    for _ in range(steps):
        scene.step()
        health.sample(scene.contacts, scene.observables, scene.state_0, 0.0)
        iterations.append(scene.observables.solver_iterations.numpy()[:worlds].copy())
        pairs.append(int(scene.pipeline.broad_phase_pair_count.numpy()[0]))
        rigid.append(int(scene.contacts.rigid_contact_count.numpy()[0]))
        nacon.append(int(scene.solver.mjw_data.nacon.numpy()[0]))
        nefc.append(scene.solver.mjw_data.nefc.numpy()[:worlds].copy())
    iterations, nefc = np.stack(iterations), np.stack(nefc)
    values = health.values()
    assert values["substeps"] == steps
    assert values["iterations_max"] == iterations.max() > 0
    assert values["pairs_peak"] == max(pairs) > 0 and values["rigid_contacts_peak"] == max(rigid) > 0
    assert values["solver_contacts_peak"] == max(nacon) > 0 and values["rows_per_world_peak"] == nefc.max() > 0
    assert values["pair_overflow_substeps"] == 0
    # The histogram: every world-substep in one bin, by the edges.
    edges = np.asarray(sh.ITERATION_EDGES)
    bins = np.where(iterations >= health.iteration_cap, len(edges) + 1, np.searchsorted(edges, iterations))
    names = [f"iterations_le_{e}" for e in edges] + ["iterations_below_cap", "iterations_at_cap"]
    assert [values[n] for n in names] == np.bincount(bins.ravel(), minlength=len(names)).tolist()
    assert all(values[n] == 0 for n in values if n.startswith("overflow_"))  # the box rests: no overflow
    assert not bool(health.pool_overflowed())
    # The drain: the contact sensing's columns unchanged, the solver's shares of their bases; then cleared.
    metrics = scene.sensing.drain()
    own = {k for k in metrics if k.startswith("Metrics/contact_sensing/")}
    assert len(own) == len(scene.cs.HEALTH_COLUMNS)
    assert metrics[f"{sh.PREFIX}iterations_max"] == [float(iterations.max()), 1.0]
    assert metrics[f"{sh.PREFIX}pairs_peak_share"] == [float(max(pairs)), float(health.capacities["shape_pairs_max"])]
    assert metrics[f"{sh.PREFIX}iterations_le_1_share"][1] == float(steps * worlds)
    assert not bool(health.counters.any()) and health.env_steps == 0
    # Faults: counted on the device, their rate against the env-steps (no latch: the box rests).
    assert not bool(health.overflow_latch.any())
    health.take_faults(torch.tensor([True, False, False, False], device=DEVICE))
    assert health.values()["fault_env_steps"] == 1   # the stop rule: test_solver_fault
    scene.sensing.health_sources.remove(health)


def test_a_world_whose_constraint_rows_overflow_njmax_is_latched_and_faulted():
    """MuJoCo Warp's NEFC bit (a world's rows above njmax: the box's table contacts need more than 4) latches every
    world in the captured kernel; the step's termination faults them as overflow faults (finite state) and clears the
    latch; the drain splits the faults."""
    worlds = 4
    pose = wp.transform(wp.vec3(0.2, 0.2, TABLE_TOP_Z + BOX_HALF - 0.0005), wp.quat_identity())
    s = Scene(build(worlds, pose, -9.81), njmax=4)
    s.observables = s.solver.observables([s.solver.ObservableKind.CONTACT_F, s.solver.ObservableKind.OVERFLOW,
                                          s.solver.ObservableKind.SOLVER_ITERATIONS], contacts=s.contacts)
    backend = SimpleNamespace(solver=s.solver, collision_pipeline=s.pipeline, contacts=s.contacts)
    health = sh.SolverHealth(backend, s.observables, DEVICE)
    for _ in range(2):
        s.step()
        health.sample(s.contacts, s.observables, s.state_0, 0.0)
    assert health.values()["overflow_nefc_world_substeps"] == 2 * worlds
    assert health.overflow_latch.tolist() == [1] * worlds
    faults = health.take_faults(torch.zeros(worlds, dtype=torch.bool, device=DEVICE))
    assert faults.tolist() == [True] * worlds and not bool(health.overflow_latch.any())
    values = health.values()
    assert values["fault_overflow_env_steps"] == values["fault_env_steps"] == worlds
    metrics = health.metrics(list(values.values()))
    assert metrics[f"{sh.PREFIX}fault_overflow_rate"] == [float(worlds), float(worlds)]
    assert metrics[f"{sh.PREFIX}fault_nonfinite_rate"] == [0.0, float(worlds)]
    assert not bool(health.pool_overflowed())   # a world's own rows: a fault of that world, no shared buffer


@pytest.mark.parametrize("overrides, counter", [
    ({"rigid_contact_max": 4}, "overflow_contact_pipeline_world_substeps"),
    ({"shape_pairs_max": 2}, "pair_overflow_substeps"),
])
def test_a_shared_buffer_overflow_is_a_run_stop_and_no_world_fault(overrides, counter):
    """The pooled buffers (the pipeline's rigid contacts, every world's box-table contacts above 4; the broad-phase
    candidate pairs, every world's box-table pair above 2) overflow: counted, ``pool_overflowed`` set on the device (the
    rollout check stops the run, test_solver_fault), no world latched; a drain clears it."""
    worlds = 4
    pose = wp.transform(wp.vec3(0.2, 0.2, TABLE_TOP_Z + BOX_HALF - 0.0005), wp.quat_identity())
    s = Scene(build(worlds, pose, -9.81), pipeline_overrides=overrides)
    s.observables = s.solver.observables([s.solver.ObservableKind.CONTACT_F, s.solver.ObservableKind.OVERFLOW,
                                          s.solver.ObservableKind.SOLVER_ITERATIONS], contacts=s.contacts)
    backend = SimpleNamespace(solver=s.solver, collision_pipeline=s.pipeline, contacts=s.contacts)
    health = sh.SolverHealth(backend, s.observables, DEVICE)
    assert not bool(health.pool_overflowed())
    for _ in range(2):
        s.step()
        health.sample(s.contacts, s.observables, s.state_0, 0.0)
    values = health.values()
    assert values[counter] > 0
    assert bool(health.pool_overflowed()) and health.pool_overflowed().device == torch.device(DEVICE)
    assert not bool(health.overflow_latch.any())
    health.clear()
    assert not bool(health.pool_overflowed())
