"""64 worlds, all basic object-scale keys, original Newton contact code. Run from the Newton project root."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import warp as wp

ROOT = Path(__file__).resolve().parent
PROJ = Path.cwd()
sys.path[:0] = [
    str(ROOT),
    str(PROJ),
    str(PROJ / "scripts/kestrel/newton_producers"),
]
import producer_scene as ps
from build_plan import build
from geometry import TS, read
from manipulation.physics.newton.contact_materials import NUM_SURFACE_CLASSES
from mass_plan import basicPlan
from start_hold_scene import DT, HoldBatch, HoldScene

from manipulation.robots.fr3_h22_cfg import FR3_HOME_JOINT_POS_RAD
from manipulation.robots.h22_common import H22_HOME_JOINT_POS
from manipulation.h22_hand import H22_JOINT_NAMES
from manipulation.tasks.kestrel.core.scene.object_density import (
    TRAINING_DENSITY_RANGE_KG_M3,
    TRAINING_OBJECT_MASS_MAX_KG,
    TRAINING_OBJECT_MASS_RANGE_MIN_RATIO,
    object_mass_ranges,
)
from manipulation.tasks.kestrel.core.targets.target_set import load

wp.config.quiet = True
dev = "cuda:0"


def tensor(x, dtype=torch.float32):
    return torch.as_tensor(x, device=dev, dtype=dtype)


def main():
    ts = load(TS)
    objs = [ts.object(i) for i in range(len(ts.metadata["objects"]))]
    specs = ps.target_specs(objs)
    keys = [s.key for s in specs]
    digest = json.loads((TS / "target_set.json").read_text())["header"]["digest"]
    a = ts.arrays
    slots, j = np.unique(a["object_slot"], return_index=True)
    assert np.array_equal(slots, np.arange(200))
    print(
        "targets",
        len(a["target_id"]),
        "slots",
        len(slots),
        "GPU free GiB",
        torch.cuda.mem_get_info()[0] / 2**30,
    )
    pose = tensor(
        np.column_stack(
            [
                np.zeros((200, 2)),
                a["rest_height_m"][j] + 0.002,
                a["rest_quaternion_xyzw"][j],
            ]
        )
    )
    lo, hi = object_mass_ranges(
        torch.tensor([o.volume_m3 for o in objs], dtype=torch.float64),
        TRAINING_DENSITY_RANGE_KG_M3,
        TRAINING_OBJECT_MASS_MAX_KG,
        TRAINING_OBJECT_MASS_RANGE_MIN_RATIO,
    )
    with tempfile.TemporaryDirectory() as directory:
        build(Path(directory), verify_source=True)
        rows = read(Path(directory) / "mass_basic.csv")
    assert keys == [r["object_key"] for r in rows]
    legacy_error = max(
        np.max(np.abs(t.numpy() * 1000 - np.array([float(r[col]) for r in rows])))
        for col, t in [("old_min_g", lo), ("old_max_g", hi)]
    )
    assert legacy_error < 0.01, legacy_error
    print("legacy max error g", legacy_error)
    n = 64
    plans = {
        scenario: basicPlan(keys, digest, scenario, dev, stream=wp.get_stream(dev))
        for scenario in ("props", "pla")
    }
    # Synthetic mixed inventory for validation only. Include one scale of the wrench, not its siblings.
    printed_slots = {3, 50, 82, 114, 188, 191, 199}
    plans["mixed"] = basicPlan(
        keys,
        digest,
        "props",
        dev,
        stream=wp.get_stream(dev),
        printed_keys=[keys[i] for i in printed_slots],
    )
    assert not plans["mixed"].over_cap_keys
    place = tensor((np.arange(n) + 0.5) / n, torch.float64)
    buf = torch.empty(n, device=dev)
    batch = HoldBatch(
        variant=None,
        mass=buf,
        friction=torch.ones(n, NUM_SURFACE_CLASSES, device=dev),
        arm_q=tensor(FR3_HOME_JOINT_POS_RAD).expand(n, -1).contiguous(),
        hand_q=tensor([H22_HOME_JOINT_POS[j] for j in H22_JOINT_NAMES])
        .expand(n, -1)
        .contiguous(),
        object_pose=None,
        feedforward=torch.zeros(n, 22, device=dev),
    )
    print("building 64 worlds")
    sc = HoldScene(
        specs,
        ps.ObjectLibrary(),
        n,
        device=dev,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
    )
    print("built free GiB", torch.cuda.mem_get_info()[0] / 2**30, "dt", DT)
    m = sc.model
    body = sc.object_body_np
    ref_inertia = np.array([s.inertia for s in specs])
    ref_com = np.array([s.com for s in specs])
    ref_mass = np.array([s.mass for s in specs])
    pointers = [
        x.ptr for x in (m.body_mass, m.body_inertia, m.body_com, m.body_variant)
    ]

    def check(ids):
        assert pointers == [
            x.ptr for x in (m.body_mass, m.body_inertia, m.body_com, m.body_variant)
        ]
        mass = buf.cpu().numpy()
        np.testing.assert_array_equal(m.body_variant.numpy()[body], ids)
        np.testing.assert_array_equal(m.body_mass.numpy()[body], mass)
        np.testing.assert_allclose(m.body_inv_mass.numpy()[body] * mass, 1, rtol=2e-6)
        np.testing.assert_allclose(m.body_com.numpy()[body], ref_com[ids], atol=1e-6)
        target = ref_inertia[ids] * (mass / ref_mass[ids])[:, None, None]
        np.testing.assert_allclose(
            m.body_inertia.numpy()[body], target, rtol=2e-5, atol=1e-10
        )
        np.testing.assert_allclose(
            m.body_inv_inertia.numpy()[body] @ target,
            np.eye(3)[None].repeat(n, 0),
            atol=2e-4,
        )
        mj = sc.solver.mjw_model
        np.testing.assert_allclose(mj.body_mass.numpy()[:, -1], mass, rtol=2e-6)
        np.testing.assert_allclose(
            np.sort(mj.body_inertia.numpy()[:, -1], axis=1),
            np.linalg.eigvalsh(target),
            rtol=2e-4,
            atol=1e-9,
        )

    def run(name, start, eager, ticks=32):
        sc.eager = eager
        v = (torch.arange(n, device=dev) + start) % 200
        plans[name].sample_kg(v, place, buf)
        fields = ("min_g", "max_g")
        scenarios = (
            ["pla" if i in printed_slots else "props" for i in range(len(rows))]
            if name == "mixed"
            else [name] * len(rows)
        )
        tables = np.array(
            [
                [float(r[s + "_" + f]) for f in fields]
                for r, s in zip(rows, scenarios, strict=True)
            ]
        )
        low, high = tables[v.cpu().numpy()].T
        u = (np.arange(n) + 0.5) / n
        expected = low * (high / low) ** u
        np.testing.assert_allclose(
            buf.double().cpu().numpy() * 1000, expected, rtol=0, atol=0.00002
        )
        batch.variant = v.int()
        batch.object_pose = pose[v]
        sc.write(batch)
        check(v.cpu().numpy())
        overflow = torch.zeros_like(wp.to_torch(sc.observables.overflow))
        for _ in range(ticks):
            sc.physics_step()
            overflow.bitwise_or_(wp.to_torch(sc.observables.overflow))
        assert not overflow.cpu().numpy().any()
        pos = sc.state_0.body_q.numpy()[body]
        vel = sc.state_0.body_qd.numpy()[body]
        assert np.isfinite(pos).all() and np.isfinite(vel).all()
        return np.column_stack((pos, vel))

    run("props", 0, False, 2)
    worst = np.zeros(3)
    for name in plans:
        first = None
        for start in [0, 64, 128, 192, 0]:
            g = run(name, start, False)
            e = run(name, start, True)
            delta = np.abs(g - e).max(0)
            err = [delta[:3].max(), delta[3:7].max(), delta[7:].max()]
            worst = np.maximum(worst, err)
            print(name, start, "graph-eager max abs xyz / quat / vel", err)
            np.testing.assert_allclose(g, e, rtol=1e-4, atol=1e-5)
            if first is None:
                first = g
            elif start == 0:
                print("A after swaps max abs", np.max(np.abs(g - first)))
                np.testing.assert_allclose(first, g, rtol=1e-4, atol=1e-5)
    print("PASS worst", worst.tolist(), "64 worlds x 200 variants, 3 plans")


if __name__ == "__main__":
    wp.init()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(dev))):
        main()
