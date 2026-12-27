"""GPU check of the Kestrel object swap at reset (core/mdp/arm_reset.py ``_swap_objects``) inside a short PPO run
(train/train.py, one GPU, 64-128 envs, every DR item on).

The reset term's swap is wrapped; after every swap, for every reset environment:

1. the catalog's live index is the drawn targets' objects (``env_object_index``, ``global_env_object_index`` and both
   int32 mirrors);
2. the Newton body variant (``mesh_variant_ids``) is that object's spawner variant;
3. the body's mass is the mass event's record (``object_density.mass``) - its own place in the object's range unless
   a restore follows - its centre of mass the object's authored one, its inertia the authored inertia per unit mass
   times the mass, and its live collider rows (count, type, scale) the object's (as first seen in an environment
   that held it at startup);
4. the physics bin is computed afterwards from those values (``native_start_bin`` equals ``native_start_bins`` of the
   recorded mass place and friction factors).

The report counts the swaps (environments whose object changed / reset environments), the drawn objects' shares
against the published probabilities' object shares, and the check failures; the process exits 1 on any failure.

Usage (the train.py command line plus ``--report PATH``):
    python tests/kestrel/task/check_object_swap.py --report out.json \\
        --task Isaac-Kestrel-FR3-H22-v0 --num_envs 128 --max_iterations 10 ...
"""

from __future__ import annotations

import atexit
import json
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
_flag = sys.argv.index("--report")
REPORT = Path(sys.argv[_flag + 1])
del sys.argv[_flag:_flag + 2]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from manipulation.tasks.kestrel.core.mdp import arm_reset  # noqa: E402
from manipulation.tasks.kestrel.core.scene import physics_draws  # noqa: E402

state = {"swaps": 0, "resets": 0, "changed": 0, "failures": [], "drawn": None, "expected": None, "reference": None}


def _fail(message: str) -> None:
    if len(state["failures"]) < 50:
        state["failures"].append(message)


def _reference(term, model, rows, live_mask):
    """Each catalog object's live collider rows (local positions, type, scale), from the first environment holding it
    at startup."""
    catalog = term._object_catalog
    index = catalog.env_object_index.cpu().numpy()
    reference = {}
    for k in range(catalog.count):
        held = np.flatnonzero(index == k)
        if len(held):
            w = int(held[0])
            live = rows[w][live_mask[rows[w]]]
            reference[k] = (live - rows[w][0], model.shape_type.numpy()[live].copy(),
                            model.shape_scale.numpy()[live].copy())
    return reference


def _verify(term, env_ids: torch.Tensor, objects: torch.Tensor) -> None:
    import newton

    env = term._env
    catalog = term._object_catalog
    obj = env.scene["object"]
    model = env.sim.backend_manager.backend.model
    ids = env_ids.long()
    ids_np, objects_np = ids.cpu().numpy(), objects.cpu().numpy()
    bodies = obj._variant_body_indices.numpy()
    shape_body = model.shape_body.numpy()
    rows = [np.flatnonzero(shape_body == b) for b in bodies]
    live_mask = (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
    if state["reference"] is None:
        state["reference"] = _reference(term, model, rows, live_mask)
    # 1. The catalog's live index.
    if not np.array_equal(catalog.env_object_index[ids].cpu().numpy(), objects_np):
        _fail("env_object_index is not the drawn objects")
    slots = catalog.global_slot[objects]
    for name, values in (("global_env_object_index", slots), ("env_object_index_int32", objects),
                         ("global_env_object_index_int32", slots)):
        if not torch.equal(getattr(catalog, name)[ids].long(), values.long()):
            _fail(f"{name} is not the drawn objects'")
    # 2. The body variant.
    variants = obj.mesh_variant_ids.torch[ids].long()
    if not torch.equal(variants, term._object_variant[objects]):
        _fail(f"mesh variants {variants.tolist()[:8]} != the objects' {term._object_variant[objects].tolist()[:8]}")
    # 3. Mass, centre of mass, inertia and colliders.
    density = env._object_density
    mass = model.body_mass.numpy()[bodies[ids_np]]
    com = model.body_com.numpy()[bodies[ids_np]]
    inertia = model.body_inertia.numpy()[bodies[ids_np]].reshape(len(ids_np), 9)
    record = density.mass[ids].cpu().numpy()
    if not np.allclose(mass, record, rtol=1e-6):
        _fail(f"body mass differs from the mass record (max {np.abs(mass - record).max():.3g})")
    authored_com = catalog.center_of_mass_m[objects].cpu().numpy()
    if not np.allclose(com, authored_com, atol=1e-6):
        _fail(f"centre of mass differs from the object's (max {np.abs(com - authored_com).max():.3g} m)")
    per_mass = (catalog.inertia_kg_m2.reshape(-1, 9) / catalog.mass_kg[:, None])[objects].cpu().numpy()
    if not np.allclose(inertia, per_mass * mass[:, None], rtol=1e-4, atol=1e-10):
        _fail("inertia is not the object's inertia per unit mass x the mass")
    for w, k in zip(ids_np, objects_np):
        ref = state["reference"].get(int(k))
        if ref is None:
            continue
        live = rows[w][live_mask[rows[w]]]
        if (not np.array_equal(live - rows[w][0], ref[0]) or not np.array_equal(model.shape_type.numpy()[live], ref[1])
                or not np.array_equal(model.shape_scale.numpy()[live], ref[2])):
            _fail(f"environment {w}: colliders differ from object {k}'s")
    # The counts.
    probabilities = term._target_sampling_probabilities().double()
    expected = torch.zeros(catalog.count, dtype=torch.float64, device=probabilities.device).index_add_(
        0, term._target_slot_object, probabilities)
    state["expected"] = (expected / expected.sum()).cpu().numpy()
    drawn = np.bincount(objects_np, minlength=catalog.count)
    state["drawn"] = drawn if state["drawn"] is None else state["drawn"] + drawn
    state["swaps"] += 1
    state["resets"] += len(ids_np)


_swap = arm_reset.ArmMountedResetMixin._swap_objects
_bins = arm_reset.ArmMountedResetMixin._native_start_bins


def _checked_swap(self, env_ids, objects):
    before = self._object_catalog.env_object_index[env_ids].clone()
    _swap(self, env_ids, objects)
    state["changed"] += int((before != objects).sum())
    _verify(self, env_ids, objects)


def _checked_bins(self, env_ids):
    bins = _bins(self, env_ids)
    # 4. The bin from the environment's own mass place and friction after the swap.
    env = self._env
    density = env._object_density
    if not density.nominal:
        objects = self._object_catalog.env_object_index[env_ids]
        own = physics_draws.own(env, density, "mass", env_ids).double()
        u = density.place_of(own, objects)
        if bool(((u - density.place[env_ids]).abs() > 1e-5).any()):
            _fail("the bin's mass place is not the environment's own place")
    return bins


arm_reset.ArmMountedResetMixin._swap_objects = _checked_swap
arm_reset.ArmMountedResetMixin._native_start_bins = _checked_bins


def _write_report() -> None:
    drawn = state["drawn"]
    report = {"ok": not state["failures"] and state["swaps"] > 0 and state["changed"] > 0,
              "swap_calls": state["swaps"], "reset_environments": state["resets"],
              "changed_object": state["changed"],
              "changed_share": state["changed"] / max(state["resets"], 1),
              "failures": state["failures"]}
    if drawn is not None:
        share = drawn / drawn.sum()
        report["drawn_object_share"] = share.round(4).tolist()
        report["expected_object_share"] = state["expected"].round(4).tolist()
        report["max_share_error"] = float(np.abs(share - state["expected"]).max())
    REPORT.write_text(json.dumps(report, indent=1))
    print(f"[check_object_swap] {json.dumps({k: v for k, v in report.items() if 'share' not in k or 'max' in k})}",
          flush=True)
    if not report["ok"]:
        import os

        os._exit(1)


atexit.register(_write_report)
sys.argv[0] = str(REPO / "train/train.py")
runpy.run_path(sys.argv[0], run_name="__main__")
