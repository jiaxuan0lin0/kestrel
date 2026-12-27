"""Choose one grasp per target from Dexonomy's candidates, by testing them in the training's physics.

    python scripts/kestrel/grasps/select_grasps.py --candidates SOURCE REFINED/candidates.npz --assets ASSETS \
        --output SELECTED

SOURCE is the folder of grasps that Dexonomy refined (shard_000.npz, meta.json); every row of it is one target. The
candidates of a target are tried in the order of the ``--candidates`` options and, within one file, in Dexonomy's rank.
A grasp must pass all of these:

1. geometry   hand and object overlap by at most 0.3 mm, two parts of the hand by at most 1 mm, two fingers touch the
              object, and the arm's tool (adapter and last link) stays ``--tool-clearance-mm`` away from it
2. holding    six directions, the object's weight as the pull (newton_producers/hold_test.py)
3. choice     it is not nearly equal to the grasp of an earlier target of the same object
4. re-test    1 and 2 again in new scenes, and the pose at rest: without feed-forward, gravity or pull the closed hand
              does not push the object away
5. repeats    2 again ``--copies`` times, mixed with the other grasps; at most ``--allowed-failures`` may fail

A grasp that fails 4 or 5 is dropped and the target's next candidate takes its place. At the end all grasps are tested
once in table order; this last result is recorded and decides nothing.

Outputs in SELECTED: dataset/ (the shard for the target-set builder), evidence.npz (every measurement of the chosen
grasps, the settings and the seed), report.csv (one line per target), state.npz (the results of all tested candidates).

If a target has no candidate left, the program writes SELECTED/next_<n>/ with these targets, prints the commands of the
next round and ends with exit code 3. Run it again with the new candidates added; finished tests are not repeated.

``--check DATASET`` instead tests the grasps of an existing dataset: geometry, tool, holding, pose at rest and repeats.
It lists the grasps that fail and replaces nothing.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

PROJECT_ROOT = Path(__file__).resolve().parents[3]
for path in (PROJECT_ROOT, *(PROJECT_ROOT / "scripts/kestrel" / d for d in ("newton_producers", "task", "grasps"))):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import hold_test as ht  # noqa: E402
import measure_contacts as mc  # noqa: E402
import producer_scene as ps  # noqa: E402
from derive_arm_starts import tool_object_distances, tool_pieces_palm  # noqa: E402
from export_dexonomy_inputs import export_objects  # noqa: E402

from manipulation.h22_joint_limits import h22_joint_limits_rad  # noqa: E402

# Two grasps of one object are nearly equal when all three differences are below these.
NEAR_PALM_M, NEAR_TURN_RAD, NEAR_JOINT_RAD = 0.005, math.radians(5.0), 0.05
CONTACT_TOLERANCE_M = CONTACT_MERGE_M = 0.002
TARGETS_LEFT = 3  # exit code: some targets have no grasp yet
TOOL_BATCH = 256
SAVE_EVERY_S = 60.0
# A candidate's state. CLEAR: it passed the geometry and waits for the holding test.
NEW, CLEAR, GOOD, BAD_GEOMETRY, BAD_TOOL, BAD_HOLD, BAD_RETEST, BAD_REPEAT = range(8)
STATE_NAMES = ("new", "clear", "good", "geometry", "tool", "hold", "retest", "repeat")
FEEDFORWARDS = ("tau_qp", "tau_cells")
OBJECT_ARRAYS = ("object_name", "points", "rest_quat_xyzw", "rest_height")
ROW_ARRAYS = ("object_index", "obj_scale", "done")


def read_npz(path: Path, keys=None) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in (z.files if keys is None else keys)}


def write_npz(path: Path, **arrays) -> None:
    partial = path.with_name(path.stem + ".partial.npz")
    np.savez(partial, **arrays)
    partial.replace(path)


def grasp_vectors(hand, palm, quaternion, torque) -> np.ndarray:
    """(grasps, 51) as hold_test.py uses them; unit quaternions with w >= 0."""
    x = np.concatenate([hand, palm, quaternion, torque], 1).astype(np.float32)
    x[:, ht.QUAT] /= np.linalg.norm(x[:, ht.QUAT], axis=1, keepdims=True)
    x[x[:, ht.QUAT.stop - 1] < 0, ht.QUAT] *= -1
    return x


def near(others: np.ndarray, x: np.ndarray) -> bool:
    """Whether one of ``others`` is nearly the grasp ``x`` (the feed-forward is not compared)."""
    if not len(others):
        return False
    return bool(((np.linalg.norm(others[:, ht.PALM] - x[ht.PALM], axis=1) < NEAR_PALM_M)
                 & (np.abs(others[:, ht.QUAT] @ x[ht.QUAT]) > math.cos(0.5 * NEAR_TURN_RAD))
                 & (np.abs(others[:, ht.HAND] - x[ht.HAND]).max(1) < NEAR_JOINT_RAD)).any())


class Source:
    """The targets: the grasps that Dexonomy refined, their objects and contact links."""

    def __init__(self, folder: Path, assets: Path) -> None:
        self.folder, self.assets = folder, assets
        self.data = read_npz(folder / "shard_000.npz")
        self.meta = json.loads((folder / "meta.json").read_text())
        self.links = self.meta["contact_links"]
        self.variant, self.specs = mc.object_setup(self.data, assets)
        self.targets = len(self.variant)


class Bench:
    """The tests, on one GPU. ``seed`` fixes the order in which the grasps are put into the scenes."""

    def __init__(self, source: Source, args) -> None:
        self.source, self.args = source, args
        self.library = ps.ObjectLibrary()
        self.test = ht.HoldTest(source.specs, self.library, source.links, worlds=args.worlds, device=args.device)
        self.rng = np.random.default_rng(args.seed)
        self.tool = tool_pieces_palm()
        self.pieces = [[np.asarray(p.vertices, np.float64) for p in self.library.get(s).pieces] for s in source.specs]
        joints = tuple(str(n) for n in source.data["joint_names"])
        self.limits = np.asarray(h22_joint_limits_rad(joints, kind="hard"))
        self.simulated = 0  # grasps, for the measured time
        print(f"{args.worlds} worlds, {len(source.specs)} objects, built in {self.test.built_s:.0f} s", flush=True)

    def geometry(self, target: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The separations at the grasp and the distance between the arm's tool and the object [m]."""
        hand = x[:, ht.HAND]
        if (hand < self.limits[:, 0] - 1e-6).any() or (hand > self.limits[:, 1] + 1e-6).any():
            raise ValueError("A grasp is outside the hand's joint limits.")
        variant = self.source.variant[target]
        items = [{"pieces": self.pieces[v], "palm_position_object_m": g[ht.PALM].astype(np.float64),
                  "palm_quaternion_object_xyzw": g[ht.QUAT].astype(np.float64)} for v, g in zip(variant, x)]
        tool = [tool_object_distances(items[a:a + TOOL_BATCH], self.tool, self.test.device)
                for a in range(0, len(items), TOOL_BATCH)]
        return self.test.geometry(variant, x), np.concatenate(tool).astype(np.float32)

    def geometry_state(self, separation: np.ndarray, tool: np.ndarray) -> np.ndarray:
        clear = np.where(tool >= 1e-3 * self.args.tool_clearance_mm, CLEAR, BAD_TOOL)
        return np.where(ht.geometry_ok(separation), clear, BAD_GEOMETRY)

    def hold(self, target: np.ndarray, x: np.ndarray) -> np.ndarray:
        order = self.rng.permutation(len(target))
        out = np.empty((len(target), len(ht.DIRECTIONS), len(ht.FIELDS)), np.float32)
        out[order] = self.test.hold(self.source.variant[target[order]], x[order])
        self.simulated += len(target)
        return out

    def rest(self, target: np.ndarray, x: np.ndarray) -> np.ndarray:
        order = self.rng.permutation(len(target))
        out = np.empty((len(target), len(ht.REST_FIELDS)), np.float32)
        out[order] = self.test.rest(self.source.variant[target[order]], x[order])
        return out

    def repeats(self, target: np.ndarray, x: np.ndarray, others: np.ndarray, others_x: np.ndarray) -> np.ndarray:
        """How often each grasp fails in ``copies`` runs. Similar grasps of one object tend to pass or fail together
        when they share a batch, so at least half of a run are ``others``, drawn at random."""
        fill = min(len(others), max(len(target), self.test.grasps_per_batch - len(target))) if len(others) else 0
        batches = self.args.copies * self.test.batches(len(target) + fill)
        print(f"repeat test: {len(target)} grasps x {self.args.copies} copies x {len(ht.DIRECTIONS)} directions, "
              f"{fill} other grasps per copy: {batches} batches of {self.args.worlds} worlds", flush=True)
        failures = np.zeros(len(target), np.int64)
        for copy in range(self.args.copies):
            drawn = self.rng.choice(len(others), fill, replace=False)
            result = self.hold(np.concatenate([target, others[drawn]]), np.concatenate([x, others_x[drawn]]))
            failures += ~ht.hold_ok(result[: len(target)])
            print(f"  copy {copy + 1}: {int((failures > self.args.allowed_failures).sum())} grasps failed more than "
                  f"{self.args.allowed_failures} times so far", flush=True)
        return failures


class Candidates:
    """All candidates of all targets, sorted by target and then in the order in which they are tried."""

    def __init__(self, source: Source, packages: list[tuple[Path, Path]]) -> None:
        parts = [self._read(source, k, folder, file) for k, (folder, file) in enumerate(packages)]
        joined = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        order = np.lexsort((joined["rank"], joined["package"], joined["target"]))
        for key, value in joined.items():
            setattr(self, key, value[order])
        self.first = np.searchsorted(self.target, np.arange(source.targets + 1))

    def __len__(self) -> int:
        return len(self.target)

    @staticmethod
    def _read(source: Source, package: int, folder: Path, file: Path) -> dict[str, np.ndarray]:
        if not file.is_file():
            raise FileNotFoundError(
                f"{file} is missing. `python -m dexonomy.realistic.refine run` writes it from the Dexonomy version in "
                "third_party/Dexonomy on; an older version keeps only the single best grasp. Update Dexonomy and "
                "refine again.")
        data = read_npz(file)
        shard = read_npz(folder / "shard_000.npz", ("joint_names", "object_index", "obj_scale")
                         + (("source_row",) if package else ()))
        if not np.array_equal(shard["joint_names"], source.data["joint_names"]):
            raise ValueError(f"{folder}: another joint order")
        rows = shard["source_row"] if package else np.arange(source.targets)
        for key in ("object_index", "obj_scale"):
            if not np.array_equal(shard[key], source.data[key][rows]):
                raise ValueError(f"{folder}: its rows are not rows of {source.folder}")
        n = len(data["row"])
        pose = (data["hand_rad"], data["palm_position_object_m"], data["palm_quaternion_object_xyzw"])
        x = np.stack([grasp_vectors(*pose, data[name]) for name in FEEDFORWARDS], 1).reshape(2 * n, -1)
        target = np.repeat(rows[data["row"]], 2)
        # Dexonomy's rank: the ones that hold the nominal object first, then the smaller change from the source grasp,
        # then the larger reserve (above 2 it does not matter). Of a pose, the QP feed-forward comes first.
        alpha, change = data["alpha"], data["palm_deviation"]
        rank = np.empty(n, np.int64)
        rank[np.lexsort((-np.minimum(alpha, 2.0), change, alpha < 1.0))] = np.arange(n)
        rank = 2 * np.repeat(rank, 2) + np.tile([0, 1], n)
        out = {"target": target, "package": np.full(2 * n, package), "rank": rank, "x": x,
               "index": np.repeat(np.arange(n), 2), "feedforward": np.tile([0, 1], n),
               "alpha": np.repeat(alpha, 2), "change": np.repeat(change, 2),
               "pregrasp": np.repeat(data["pregrasp_rad"].astype(np.float32), 2, 0)}
        usable = np.isfinite(x).all(1) & (np.abs(x[:, ht.TORQUE]).max(1) > 1e-7)
        by_rank = np.lexsort((rank, target))  # equal grasps of a target: only the first in rank stays
        by_rank = by_rank[usable[by_rank]]
        _, once = np.unique(np.column_stack([target[by_rank], x[by_rank]]), axis=0, return_index=True)
        keep = by_rank[np.sort(once)]
        return {key: value[keep] for key, value in out.items()}


class Selection:
    """The search. Which grasps are chosen is a function of the test results alone, not of the order of the tests."""

    def __init__(self, source: Source, candidates: Candidates, bench: Bench, args) -> None:
        self.source, self.c, self.bench, self.args = source, candidates, bench, args
        n = len(candidates)
        self.state = np.zeros(n, np.int8)
        self.separation = np.full((n, len(ht.SEPARATIONS)), np.nan, np.float32)
        self.tool = np.full(n, np.nan, np.float32)
        self.retested = np.zeros(n, bool)
        self.failures = np.full(n, -1, np.int64)  # of the repeat test; -1: not repeated
        self.results = {name: {} for name in ("first", "retest", "at_rest")}  # candidate -> its measurement
        self.members = [np.flatnonzero(source.variant == v) for v in range(len(source.specs))]
        self.chosen = np.full(source.targets, -1, np.int64)
        self.waiting = np.full(source.targets, -1, np.int64)  # the first untested candidate that decides a target
        self.stale = np.ones(len(self.members), bool)
        self.saved = time.time()
        self.seconds = 0.0

    # ---------------------------------------------------------------------------------------------- choice

    def choose(self) -> None:
        """Per object, its targets in table order: each takes its first good candidate that is not nearly equal to a
        grasp taken before. An untested candidate stops the search of its target."""
        for v in np.flatnonzero(self.stale):
            taken = np.empty((0, self.c.x.shape[1]), np.float32)
            for t in self.members[v]:
                self.chosen[t] = self.waiting[t] = -1
                span = np.arange(self.c.first[t], self.c.first[t + 1])
                for k in span[self.state[span] <= GOOD]:
                    if self.state[k] != GOOD:
                        self.waiting[t] = k
                        break
                    if not near(taken, self.c.x[k]):
                        self.chosen[t] = k
                        taken = np.concatenate([taken, self.c.x[k][None]])
                        break
        self.stale[:] = False

    def mark(self, k: np.ndarray, state) -> None:
        self.state[k] = state
        self.stale[np.unique(self.source.variant[self.c.target[k]])] = True

    def next_batch(self) -> np.ndarray:
        """The next untested candidates of the waiting targets, one batch: every target's next one before any
        target's second one."""
        targets = np.flatnonzero(self.waiting >= 0)
        room = self.bench.test.grasps_per_batch
        each = max(2, math.ceil(room / len(targets)))
        picked, turn = [], []
        for t in targets:
            span = np.arange(self.waiting[t], self.c.first[t + 1])
            span = span[self.state[span] <= CLEAR][:each]
            picked.append(span)
            turn.append(np.arange(len(span)))
        picked, turn = np.concatenate(picked), np.concatenate(turn)
        return picked[np.argsort(turn, kind="stable")][:room]

    def search(self) -> None:
        """Test candidates until every target has a grasp or none left."""
        self.choose()
        while (self.waiting >= 0).any():
            k = self.next_batch()
            fresh = k[self.state[k] == NEW]
            if len(fresh):
                self.separation[fresh], self.tool[fresh] = self.bench.geometry(self.c.target[fresh], self.c.x[fresh])
                self.mark(fresh, self.bench.geometry_state(self.separation[fresh], self.tool[fresh]))
            k = k[self.state[k] == CLEAR]
            if len(k):
                result = self.bench.hold(self.c.target[k], self.c.x[k])
                self.results["first"].update(zip(k.tolist(), result))
                self.mark(k, np.where(ht.hold_ok(result), GOOD, BAD_HOLD))
            self.choose()
            self.save(SAVE_EVERY_S)
            print(f"search: {int((self.chosen >= 0).sum())} of {len(self.chosen)} targets have a grasp, "
                  f"{int((self.waiting >= 0).sum())} wait, {int((self.state >= GOOD).sum())} candidates tested",
                  flush=True)

    def retest(self) -> int:
        """Test the grasps chosen since the last time in new scenes; the number of failures."""
        k = self.chosen[self.chosen >= 0]
        k = k[~self.retested[k]]
        if not len(k):
            return 0
        target, x = self.c.target[k], self.c.x[k]
        clear = self.bench.geometry_state(*self.bench.geometry(target, x)) == CLEAR
        result, at_rest = self.bench.hold(target, x), self.bench.rest(target, x)
        self.results["retest"].update(zip(k.tolist(), result))
        self.results["at_rest"].update(zip(k.tolist(), at_rest))
        holds, rests = ht.hold_ok(result), ht.rest_ok(at_rest)
        ok = clear & holds & rests
        self.retested[k] = True
        self.mark(k[~ok], BAD_RETEST)
        print(f"re-test: {len(k)} grasps, {int(ok.sum())} pass (geometry {int(clear.sum())}, holding "
              f"{int(holds.sum())}, pose at rest {int(rests.sum())})", flush=True)
        self.save()
        return int((~ok).sum())

    def repeat(self) -> int:
        """The repeat test of the grasps that have not had it; the number of failures."""
        chosen = self.chosen[self.chosen >= 0]
        todo = self.failures[chosen] < 0
        k, others = chosen[todo], chosen[~todo]
        if not len(k):
            return 0
        self.failures[k] = self.bench.repeats(self.c.target[k], self.c.x[k], self.c.target[others], self.c.x[others])
        bad = self.failures[k] > self.args.allowed_failures
        self.mark(k[bad], BAD_REPEAT)
        print(f"repeat test: {int(bad.sum())} of {len(k)} grasps are replaced", flush=True)
        self.save()
        return int(bad.sum())

    def run(self) -> None:
        # Every round without a new failure ends the loop, and every failure uses up a candidate.
        while True:
            self.search()
            if self.retest() == 0 and self.repeat() == 0:
                return

    # ---------------------------------------------------------------------------------------------- state on disk

    def save(self, every_s: float = 0.0) -> None:
        if time.time() - self.saved < every_s:
            return
        known = np.flatnonzero(self.state != NEW)
        results = {}
        for name, table in self.results.items():
            k = np.fromiter(table, np.int64, len(table))
            results |= {f"{name}_candidate": np.searchsorted(known, k),
                        name: np.asarray(list(table.values()), np.float32)}
        write_npz(self.args.output / "state.npz",
                  packages=np.asarray([str(p) for pair in self.args.candidates for p in pair]),
                  settings=np.asarray(json.dumps(settings(self.args))),
                  **{key: getattr(self.c, key)[known] for key in ("package", "index", "feedforward")},
                  **{key: getattr(self, key)[known] for key in ("state", "separation", "tool", "retested", "failures")},
                  **results)
        self.saved = time.time()

    def load(self) -> None:
        """Take over the results of an earlier run whose candidate files are the first ones of this run."""
        path = self.args.output / "state.npz"
        if not path.exists():
            return
        old = read_npz(path)
        packages = [str(p) for pair in self.args.candidates for p in pair]
        if packages[: len(old["packages"])] != old["packages"].tolist():
            raise ValueError(f"{path} belongs to other candidate files; use a new --output or the same files first.")
        before, now = json.loads(str(old["settings"])), settings(self.args)
        if any(before[name] != now[name] for name in ("copies", "allowed_failures", "tool_clearance_mm")):
            raise ValueError(f"{path} was made with other limits: {before}")
        key = lambda s: (s["package"] << 40) + 2 * s["index"] + s["feedforward"]  # noqa: E731
        mine = key({name: getattr(self.c, name) for name in ("package", "index", "feedforward")})
        order = np.argsort(mine)
        known = order[np.searchsorted(mine[order], key(old))]
        for name in ("state", "separation", "tool", "retested", "failures"):
            getattr(self, name)[known] = old[name]
        for name, table in self.results.items():
            table.update(zip(known[old[f"{name}_candidate"]].tolist(), old[name]))
        print(f"{path}: {len(known)} candidates were tested before", flush=True)


def settings(args) -> dict:
    return {"copies": args.copies, "allowed_failures": args.allowed_failures, "worlds": args.worlds, "seed": args.seed,
            "tool_clearance_mm": args.tool_clearance_mm}


def limits() -> dict:
    return {name: getattr(ht, name) for name in ("RAMP_S", "HOLD_S", "PULL_S", "CHECK_S", "MAX_SHIFT_M", "MAX_TURN_RAD",
                                                 "MAX_OBJECT_PENETRATION_M", "MAX_SELF_PENETRATION_M", "TOUCH_M",
                                                 "MIN_FINGERS")}


# ------------------------------------------------------------------------------------------------------------- outputs


def measured_contacts(source: Source, x: np.ndarray, library: ps.ObjectLibrary, args) -> dict[str, np.ndarray]:
    """The contacts of the chosen grasps (measure_contacts.py)."""
    final = {"hand_qpos_grasp_rad": x[:, ht.HAND], "palm_position_object_m": x[:, ht.PALM],
             "palm_quaternion_object_xyzw": x[:, ht.QUAT]}
    parts = [mc.contact_rows(final, source.variant, source.specs, library, source.links,
                             np.arange(a, min(a + args.worlds, len(x))), CONTACT_TOLERANCE_M, args.device)
             for a in range(0, len(x), args.worlds)]
    raw = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    keep = mc.dedup(raw["row"], raw["link"], raw["point"], raw["separation"], CONTACT_MERGE_M)
    offset = np.concatenate([[0], np.cumsum(np.bincount(raw["row"][keep], minlength=len(x)))]).astype(np.int32)
    link = raw["link"][keep].astype(np.uint8)
    out = {"contact_offset": offset, "contact_link": link,
           "contact_point_object_m": raw["point"][keep].astype(np.float32),
           "contact_normal_object": raw["normal"][keep].astype(np.float32),
           "contact_separation_m": raw["separation"][keep].astype(np.float32),
           "contact_finger_count": mc.contact_fingers(offset, link, source.links)}
    if out["contact_finger_count"].min() < ht.MIN_FINGERS:
        few = np.flatnonzero(out["contact_finger_count"] < ht.MIN_FINGERS)
        raise RuntimeError(f"Fewer than {ht.MIN_FINGERS} fingers touch the object: rows {few[:20].tolist()}")
    return out


def write_outputs(s: Selection, args) -> None:
    source, c, k = s.source, s.c, s.chosen
    x = c.x[k]
    ordered = s.bench.test.hold(source.variant, x)
    print(f"last test in table order: {int(ht.hold_ok(ordered).sum())} of {len(k)} hold", flush=True)
    contacts = measured_contacts(source, x, s.bench.library, args)
    mass = np.asarray([spec.mass for spec in source.specs])[source.variant]

    folder = args.output / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    kept = {key: source.data[key] for key in (*OBJECT_ARRAYS, *ROW_ARRAYS, "joint_names")}
    write_npz(folder / "shard_000.npz", **kept,
              hand_qpos_grasp_rad=x[:, ht.HAND], hand_qpos_pregrasp_rad=c.pregrasp[k],
              palm_position_object_m=x[:, ht.PALM], palm_quaternion_object_xyzw=x[:, ht.QUAT],
              squeeze_joint_torque_nm=x[:, ht.TORQUE], reference_mass_kg=mass, **contacts)
    keep = ("joint_names", "contact_links", "frame", "quaternion", "shards", "objects", "grasps", "entries")
    meta = {key: source.meta[key] for key in keep if key in source.meta} | {
        "schema_version": 2, "dataset_name": args.output.name, "training_target_field": "hand_qpos_grasp_rad",
        "contacts": "measured at the stored grasp: every link point within 2 mm of the object, merged per link at 2 mm",
        "squeeze": "squeeze_joint_torque_nm is used as it is (scale 1), in joint_names order",
        "mass": "reference_mass_kg: the object mass of the holding test",
        "selection": {"program": "scripts/kestrel/grasps/select_grasps.py", "settings": settings(args),
                      "limits": limits(), "physics": json.loads(ps.physics_record())}}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))

    result = {name: np.asarray([table[i] for i in k.tolist()], np.float32) for name, table in s.results.items()}
    dropped = np.flatnonzero(s.state >= BAD_RETEST)
    write_npz(args.output / "evidence.npz", x=x, package=c.package[k], index=c.index[k], feedforward=c.feedforward[k],
              **result, ordered=ordered, geometry=s.separation[k], tool_clearance_m=s.tool[k],
              repeat_failures=s.failures[k],
              fields=np.asarray(ht.FIELDS), at_rest_fields=np.asarray(ht.REST_FIELDS),
              geometry_fields=np.asarray(ht.SEPARATIONS), directions=ht.DIRECTIONS,
              dropped=np.column_stack([c.target[dropped], c.package[dropped], c.index[dropped], c.feedforward[dropped],
                                       s.state[dropped]]),
              settings=np.asarray(json.dumps(settings(args) | {"seed_use": "numpy.random.default_rng(seed)"})),
              limits=np.asarray(json.dumps(limits())), physics=np.asarray(ps.physics_record()))

    before = grasp_vectors(*(source.data[n] for n in ("hand_qpos_grasp_rad", "palm_position_object_m",
                                                      "palm_quaternion_object_xyzw", "squeeze_joint_torque_nm")))
    shift = 1e3 * np.linalg.norm(x[:, ht.PALM] - before[:, ht.PALM], axis=1)
    turn = np.degrees(2 * np.arccos(np.abs((x[:, ht.QUAT] * before[:, ht.QUAT]).sum(1)).clip(0, 1)))
    tested = np.bincount(c.target[s.state >= GOOD], minlength=source.targets)
    with (args.output / "report.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["row", "object", "package", "candidate", "feedforward", "candidates_tested", "palm_moved_mm",
                      "palm_turned_deg", "fingers", "tool_clearance_mm", "largest_shift_mm", "largest_turn_deg",
                      "repeat_failures", "last_test_holds"])
        for t in range(source.targets):
            i = k[t]
            out.writerow([t, source.specs[source.variant[t]].key, c.package[i], c.index[i],
                          FEEDFORWARDS[c.feedforward[i]], tested[t], f"{shift[t]:.2f}", f"{turn[t]:.2f}",
                          contacts["contact_finger_count"][t], f"{1e3 * s.tool[i]:.2f}",
                          f"{1e3 * result['retest'][t, :, 1].max():.2f}",
                          f"{np.degrees(result['retest'][t, :, 2].max()):.2f}", s.failures[i],
                          int(ht.hold_ok(ordered[t]))])
    print(f"{len(k)} grasps: {folder}", flush=True)


def write_next_round(s: Selection, missing: np.ndarray, args) -> None:
    """The targets without a grasp as a source folder and object folder that ``refine init`` reads."""
    source, number = s.source, len(args.candidates)
    folder = args.output / f"next_{number}"
    (folder / "source").mkdir(parents=True, exist_ok=True)
    data = source.data
    offset = data["contact_offset"].astype(np.int64)
    entries = np.concatenate([np.arange(offset[t], offset[t + 1]) for t in missing])
    out = {}
    for key, value in data.items():
        if key == "contact_offset":
            out[key] = np.concatenate([[0], np.cumsum(np.diff(offset)[missing])]).astype(value.dtype)
        elif key in ("contact_link", "contact_point_object_m", "contact_normal_object"):
            out[key] = value[entries]
        elif key in ("hand_qpos_grasp_rad", "hand_qpos_pregrasp_rad", "palm_position_object_m",
                     "palm_quaternion_object_xyzw", "squeeze_joint_torque_nm", *ROW_ARRAYS):
            out[key] = value[missing]
        elif key in (*OBJECT_ARRAYS, "joint_names"):
            out[key] = value
    write_npz(folder / "source/shard_000.npz", **out, source_row=missing)
    (folder / "source/meta.json").write_text(json.dumps(source.meta | {"grasps": len(missing)}, indent=1))
    export_objects(folder / "source/shard_000.npz", source.assets, folder / "objects")
    used = [int(read_npz(file, ("seed",))["seed"]) for _, file in args.candidates]
    q = lambda path: shlex.quote(str(path))  # noqa: E731
    earlier = " ".join(f"--candidates {q(a)} {q(b)}" for a, b in args.candidates)
    options = " ".join(f"--{key.replace('_', '-')} {value}" for key, value in settings(args).items())
    tried = np.diff(s.c.first)[missing]
    print(f"\n{len(missing)} targets have no grasp after {int(tried.min())} to {int(tried.max())} candidates each: "
          f"rows {missing.tolist()}\n\nNext round, in Dexonomy (INPUT/cells.json is the file of the first round):\n"
          f"python -m dexonomy.realistic.refine init --shard {q(folder / 'source/shard_000.npz')} "
          f"--objects {q(folder / 'objects')} --source orig --output {q(folder / 'init')}\n"
          f"python -m dexonomy.realistic.refine run --init {q(folder / 'init')} --mode evolve --cells INPUT/cells.json "
          f"--spring-steps 60 --seed {max(used) + 1} --workers \"$(nproc)\" --output {q(folder / 'refined')}\n\n"
          f"Then, here:\npython {q(Path(__file__).relative_to(PROJECT_ROOT))} {earlier} "
          f"--candidates {q(folder / 'source')} {q(folder / 'refined/candidates.npz')} --assets {q(args.assets)} "
          f"--output {q(args.output)} {options}", flush=True)


# --------------------------------------------------------------------------------------------------------------- check


def check(args) -> None:
    """The tests on the grasps of an existing dataset; nothing is replaced."""
    source = Source(args.check, args.assets)
    bench = Bench(source, args)
    target = np.arange(source.targets)
    x = grasp_vectors(*(source.data[n] for n in ("hand_qpos_grasp_rad", "palm_position_object_m",
                                                 "palm_quaternion_object_xyzw", "squeeze_joint_torque_nm")))
    started = time.time()
    separation, tool = bench.geometry(target, x)
    result, at_rest = bench.hold(target, x), bench.rest(target, x)
    failures = bench.repeats(target, x, target[:0], x[:0])
    passed = {"geometry": ht.geometry_ok(separation), "tool": tool >= 1e-3 * args.tool_clearance_mm,
              "holding": ht.hold_ok(result), "pose_at_rest": ht.rest_ok(at_rest),
              "repeats": failures <= args.allowed_failures}
    args.output.mkdir(parents=True, exist_ok=True)
    write_npz(args.output / "check.npz", x=x, geometry=separation, tool_clearance_m=tool, first=result, at_rest=at_rest,
              repeat_failures=failures, **{f"passed_{k}": v for k, v in passed.items()},
              settings=np.asarray(json.dumps(settings(args))), limits=np.asarray(json.dumps(limits())),
              physics=np.asarray(ps.physics_record()))
    for name, ok in passed.items():
        print(f"{name:13s} {int(ok.sum())} of {len(ok)} pass; failing rows {np.flatnonzero(~ok).tolist()}")
    everything = np.logical_and.reduce(list(passed.values()))
    print(f"{'all':13s} {int(everything.sum())} of {len(everything)} pass; repeat failures (count: grasps) "
          f"{dict(zip(*(a.tolist() for a in np.unique(failures, return_counts=True))))}; "
          f"{time.time() - started:.0f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--candidates", nargs=2, type=Path, action="append", metavar=("SOURCE", "FILE"),
                      help="a source folder and Dexonomy's candidates.npz for it; repeat for further rounds")
    what.add_argument("--check", type=Path, metavar="DATASET", help="only test this dataset (shard_000.npz, meta.json)")
    parser.add_argument("--assets", type=Path, required=True, help="object models: manifest.json and usd/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--copies", type=int, default=32, help="runs of the repeat test")
    parser.add_argument("--allowed-failures", type=int, default=1, help="failed runs that a grasp may have")
    parser.add_argument("--tool-clearance-mm", type=float, default=3.0)
    parser.add_argument("--worlds", type=int, default=4032, help="worlds per batch, six per grasp")
    parser.add_argument("--seed", type=int, default=0, help="order of the grasps in the scenes")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.worlds % len(ht.DIRECTIONS):
        parser.error("--worlds must be a multiple of 6")
    wp.init()
    if args.check:
        return check(args)
    started = time.time()
    source = Source(args.candidates[0][0], args.assets)
    candidates = Candidates(source, args.candidates)
    print(f"{source.targets} targets, {len(candidates)} candidates", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    selection = Selection(source, candidates, Bench(source, args), args)
    selection.load()
    selection.run()
    missing = np.flatnonzero(selection.chosen < 0)
    minutes = (time.time() - started) / 60
    print(f"{int(selection.bench.simulated)} holding tests in {minutes:.1f} min", flush=True)
    if len(missing):
        write_next_round(selection, missing, args)
        sys.exit(TARGETS_LEFT)
    write_outputs(selection, args)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
