"""Label the detours: a collision-free path of the whole hand from many starts to every target grasp of every object.

    python train/detour/label_routes.py --pack PACK --assets ASSETS --rest-targets TARGET_SET --hull-balls BALLS \
        --output LABELS [--objects 0 1 2] [--threads N]

One process uses one GPU and works through the objects. Start as many as there are GPUs, on one or several machines that
share OUTPUT: every process takes the next object nobody holds, and a finished object is skipped. For one object:

1. sample hands around each target grasp and drop those that touch the object (``starts.py``);
2. plan a path for every hand with proposals of rising cost (``planner.py``). A path counts when it passes the ball test
   at 16 points per segment and the replay with the simulator's hulls at 4 points per segment (``hull_check.py``);
3. hands that are still without a path are linked once more to the paths found since, as long as that finds new ones;
   these are replayed at 16 points per segment;
4. sample the object's geometry around the paths, for the field's local layer.

labels/<object>.npz, one row per start (N), 97 poses per path:
    tid, kind, Q0     target grasp, kind of start, the start hand (28)
    accepted          the path passed; everything below is only meant for these rows
    q                 the path (N, 97, 28)
    y, suffix         the 24 chain nodes on it (N, 97, 24, 3) in metres, object frame, and how far each node still
                      travels from there (N, 97, 24)
    ref               the target's nodes (N, 24, 3)
    linear_ok         the straight line itself passed
    source            the proposal that passed (1 to 6, SOURCES), 0 without one
    depth, hull_depth, step, steps, end, length, slack      ``paths.measure`` and the hull replay
rays/<object>.npz: 131072 rows of (point 3, direction 3, clearance ahead, its gradient 6).
"""
from __future__ import annotations

import argparse
import fcntl
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.detour.hand_model import NUM_BALLS, HandKinematics, Hands  # noqa: E402
from train.detour.hull_check import HullCheck  # noqa: E402
from train.detour.objects import ObjectInputs, Objects, load_grasps  # noqa: E402
from train.detour.paths import MAX_DEPTH, MAX_END_GAP, POSES, remaining_length  # noqa: E402
from train.detour.planner import Library, plan  # noqa: E402
from train.detour.starts import SEED, sample_starts  # noqa: E402
from train.detour.world import HandTree, World  # noqa: E402

# Paths planned at once on the GPU; the later proposals try many more candidates per start.
BATCH = dict(direct=384, bridge=96, arc=18, link=12, clearance=4)
SOURCES = (*BATCH, "link again")
REPLAY_ROWS = 48  # paths per task of the hull replay
RAYS = 131072
MEASURES = ("depth", "step", "steps", "slack", "length", "end")


def save(path: Path, **arrays) -> None:
    part = path.with_suffix(f".{os.getpid()}.part")
    with open(part, "wb") as file:
        np.savez(file, **arrays)
    part.replace(path)


class Labeler:
    def __init__(self, objects: Objects, balls: dict[str, np.ndarray], output: Path, device: str, threads: int):
        self.objects, self.balls, self.output, self.device = objects, balls, output, device
        self.kin = HandKinematics(device)
        self.kin_cpu = HandKinematics("cpu")
        self.tree = HandTree(self.kin)
        self.pool = ThreadPoolExecutor(max_workers=threads)

    def label(self, slot: int) -> None:
        begin = time.monotonic()
        item = self.objects[slot]
        sdf, grasps = load_grasps(self.kin, item)
        hands = Hands(self.kin, sdf, grasps)
        targets = self.targets(hands, grasps)
        check = HullCheck(self.kin_cpu, item.pieces, target_id=item.target_id, goal=targets["goal"].cpu().numpy(),
                          rotation=hands.rotation.cpu().numpy(), target_nodes=targets["target_nodes"].cpu().numpy(),
                          node_finger=self.tree.node_finger.cpu().numpy())
        starts = self.starts(item, grasps, hands)
        drawn = len(starts["tid"])
        touching = np.concatenate(list(self.pool.map(
            lambda i: check.excess(starts["tid"][i], starts["Q0"][i]),
            np.array_split(np.arange(drawn), max(1, drawn // 1024))))) > MAX_DEPTH
        starts = {k: v[~touching] for k, v in starts.items()}
        world = self.world(sdf, hands, targets, item.target_id, starts)
        labels = self.routes(item, world, check, starts)
        accepted = labels["accepted"]
        rays = self.rays(item, world, labels)
        save(self.output / f"rays/{slot}.npz", slot=np.array([slot]), rows=rays)
        save(self.output / f"labels/{slot}.npz", **labels, drawn=np.array(drawn),
             ball_weights=world.ball_weights.cpu().numpy(), ball_radius=world.radius[:NUM_BALLS].cpu().numpy(),
             ball_finger=world.finger.cpu().numpy(), finger_mean=self.tree.finger_mean.cpu().numpy(),
             target_id=item.target_id, target_nodes=targets["target_nodes"].cpu().numpy(),
             target_allowance=targets["allowance"].cpu().numpy())
        without = np.setdiff1d(item.target_id, labels["tid"][accepted])
        print(f"object {slot} {item.name}: {accepted.sum()} of {len(accepted)} starts have a path "
              f"({drawn - len(accepted)} touched the object), {time.monotonic() - begin:.0f} s"
              + (f"; NO path for target grasps {without.tolist()}" if len(without) else ""), flush=True)

    def targets(self, hands: Hands, grasps) -> dict[str, torch.Tensor]:
        goal = self.kin.clamp(torch.cat([grasp.hand for grasp in grasps]))
        return dict(goal=goal, target_nodes=torch.cat([finger.target for finger in hands.fingers], 1),
                    # Nodes first, then the other balls, finger by finger.
                    allowance=torch.cat([finger.allowance for finger in hands.fingers], 1))

    def world(self, sdf, hands: Hands, targets, target_id: np.ndarray, starts) -> World:
        row = torch.as_tensor(np.searchsorted(target_id, starts["tid"]), device=self.device)
        blocks = [torch.cat([torch.eye(f.ball_weights.shape[1], device=self.device), f.ball_weights])
                  for f in hands.fingers]
        finger = np.concatenate([np.full(len(f.radius), i) for i, f in enumerate(hands.fingers)])
        world = World(self.tree, sdf, start=torch.as_tensor(starts["Q0"], device=self.device),
                      goal=targets["goal"][row], rotation=hands.rotation[row],
                      target_nodes=targets["target_nodes"][row], allowance=targets["allowance"][row],
                      ball_weights=torch.block_diag(*blocks), ball_radius=torch.cat([f.radius for f in hands.fingers]),
                      ball_finger=torch.as_tensor(finger, device=self.device))
        first = torch.as_tensor(np.unique(starts["tid"], return_index=True)[1], device=self.device)
        _, _, gap, depth = world.rows(first).penetration(world.goal[first][:, None])
        if not (gap.amax() < MAX_END_GAP and depth.amax() <= MAX_DEPTH):
            raise RuntimeError("the hand at a target grasp is not where the target's nodes are")
        return world

    def starts(self, item: ObjectInputs, grasps, hands: Hands) -> dict[str, np.ndarray]:
        g = torch.Generator(device=self.device).manual_seed(SEED * 1000003 + item.slot)
        q, kind, tid = [], [], []
        for grasp, rests in zip(grasps, item.rests):
            some, kinds = sample_starts(self.kin, grasp, rests, g)
            q.append(some)
            kind += kinds
            tid += [grasp.target_id] * len(some)
        q = torch.cat(q)
        tid = np.asarray(tid)
        hands = hands.rows(torch.as_tensor(np.searchsorted(item.target_id, tid), device=self.device))
        free = (hands.excess(hands.chains(q)).amax(1) <= 0).cpu().numpy()
        out = dict(tid=tid, kind=np.asarray(kind), Q0=hands.push_out(q, iterations=20).cpu().numpy())
        return {k: v[free] for k, v in out.items()}

    def routes(self, item: ObjectInputs, world: World, check: HullCheck, starts) -> dict[str, np.ndarray]:
        hull_world = world.with_hull_balls(self.balls)
        tid, count = starts["tid"], len(starts["tid"])
        q = np.zeros((count, POSES, 28), np.float32)
        out = dict(accepted=np.zeros(count, bool), linear_ok=np.zeros(count, bool), source=np.zeros(count, np.int8),
                   hull_depth=np.full(count, np.inf),
                   **{k: np.full(count, np.nan, np.float32) for k in MEASURES})
        rejected = {}
        proposals, known, again = list(BATCH), 0, False
        while proposals:
            proposal = proposals.pop(0)
            left = np.flatnonzero(~out["accepted"])
            library = None
            if proposal in ("bridge", "link"):
                library = Library(world, tid, out["accepted"], q)
                left = left[np.isin(tid[left], library.targets)]
                known = int(out["accepted"].sum())
            if not len(left):
                continue
            seeds = None
            if proposal == "arc":
                seeds = q[left]
            elif proposal == "clearance":
                seeds = self.clearance_seeds(rejected, left)
            batches, tasks = [], []
            for start in range(0, len(left), BATCH[proposal]):
                rows = left[start:start + BATCH[proposal]]
                index = torch.as_tensor(rows, device=self.device)
                seed = None if seeds is None else torch.as_tensor(seeds[start:start + len(rows)], device=self.device)
                result = plan(world.rows(index), hull_world.rows(index), proposal,
                              torch.as_tensor(tid[rows], device=self.device), library, seed)
                result = {k: v.cpu().numpy() for k, v in result.items()}
                batches.append(result)
                # The replay of these paths runs while the GPU plans the next ones.
                for a in range(0, len(rows), REPLAY_ROWS):
                    part = slice(a, a + REPLAY_ROWS)
                    tasks.append(self.pool.submit(first_passing, check, tid[rows[part]], result["q"][part],
                                                  result["valid"][part], 16 if again else 4))
            result = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
            choice, depth = (np.concatenate(x) for x in zip(*(task.result() for task in tasks)))
            passed = choice >= 0
            out["hull_depth"][left] = np.minimum(out["hull_depth"][left], depth)
            if proposal == "direct":
                # Rank 0 is the straight line.
                out["linear_ok"][left] = ((result["rank"] == 0) & result["valid"]).any(1)
                q[left] = result["q"][:, 0]  # where the arcs start from; not a label unless accepted
            if proposal in ("arc", "link"):
                rejected[proposal] = (left[~passed], result["q"][~passed])
            rows, choice = left[passed], choice[passed]
            out["accepted"][rows] = True
            out["source"][rows] = SOURCES.index("link again" if again else proposal) + 1
            q[rows] = result["q"][passed, choice]
            for key in MEASURES:
                out[key][rows] = result[key][passed, choice]
            print(f"object {item.slot} {'link again' if again else proposal}: {len(rows)} of {len(left)}", flush=True)
            if not proposals and not out["accepted"].all() and out["accepted"].sum() > known:
                # There are paths that link has not used yet.
                proposals, again = ["link"], True
        nodes, left = remaining_length(world, torch.as_tensor(q, device=self.device))
        labels = dict(**starts, q=q, y=nodes.cpu().numpy(), suffix=left.cpu().numpy(),
                      ref=world.target_nodes.cpu().numpy(), **out)
        if not np.array_equal(q[:, 0], starts["Q0"]):
            raise RuntimeError("a path does not begin at its start")
        return labels

    @staticmethod
    def clearance_seeds(rejected, left: np.ndarray) -> np.ndarray:
        """The 4 rejected arc paths of every row and its 8 rejected link paths (the arcs twice where link had none)."""
        rows, paths = rejected["arc"]
        arc = paths[np.searchsorted(rows, left)]
        if "link" not in rejected:
            return arc
        rows, paths = rejected["link"]
        other = np.repeat(arc, 2, axis=1)
        has = np.isin(left, rows)
        other[has] = paths[np.searchsorted(rows, left[has])]
        return np.concatenate([arc, other], axis=1)

    @torch.no_grad()
    def _ray_points(self, item: ObjectInputs, world: World, labels, count: int) -> torch.Tensor:
        """Points and directions: around the paths' balls, on the object's surface, and anywhere near the object."""
        device = self.device
        put = lambda x: torch.as_tensor(x, device=device)  # noqa: E731
        y, target = put(labels["y"][labels["accepted"]]), put(labels["ref"][labels["accepted"]])
        i = torch.randint(len(target), (count,), device=device)
        j = torch.randint(POSES, (count,), device=device)
        ball = torch.randint(NUM_BALLS, (count,), device=device)
        nodes = y[i, j]
        away = nodes - target[i]
        gap = away.square().sum(2).mean(1, keepdim=True).sqrt()
        rows = torch.cat((nodes, away * (0.064 / (gap + 0.008))[:, :, None]), 2)
        rows = (world.ball_weights[ball][:, None] @ rows)[:, 0].contiguous()
        half, eighth = count // 2, count // 8
        with np.load(item.cloud) as cloud:
            surface = put(cloud["p"])
        rows[:half, :3] = surface[torch.randint(len(surface), (half,), device=device)]
        rows[:half, 3:] = torch.randn(half, 3, device=device) * 0.05
        rows[:, :3] += torch.randn_like(rows[:, :3]) * (0.001 + 0.024 * torch.rand(count, 1, device=device))
        rows[:eighth, :3] = torch.rand(eighth, 3, device=device) * 0.8 - 0.4
        return rows

    def rays(self, item: ObjectInputs, world: World, labels, count: int = RAYS) -> np.ndarray:
        """(point, direction, smallest distance on the way ahead, its gradient): what the field's local layer learns.
        The way ahead goes against the direction, 2 to 16 eightieths of it."""
        if not labels["accepted"].any():
            raise RuntimeError(f"object {item.slot}: no start has a path")
        torch.manual_seed(6433 + item.slot)
        x = self._ray_points(item, world, labels, count).requires_grad_()
        step = torch.arange(2.0, 17.0, 2.0, device=self.device)
        p = x[:, None, :3] - step[None, :, None] * x[:, None, 3:] / 80.0
        offset, soft = (step - 2) * 0.00013, 0.00065
        value = (-soft * torch.logsumexp(-(world.sdf(p) + offset) / soft, -1)
                 + soft * torch.logsumexp(-offset / soft, -1))
        gradient, = torch.autograd.grad(value.sum(), x)
        out = torch.cat([x.detach(), value.detach()[:, None], gradient], 1)
        if not torch.isfinite(out).all():
            raise RuntimeError(f"object {item.slot}: a sample of the geometry is not finite")
        return out.cpu().numpy()


def first_passing(check: HullCheck, tid: np.ndarray, q: np.ndarray, valid: np.ndarray, parts: int
                  ) -> tuple[np.ndarray, np.ndarray]:
    """For paths (B, N, 97, 28), best first: the first valid one that passes the hull replay (-1 without one) and the
    smallest replayed depth."""
    choice, depth = np.full(len(tid), -1, np.int32), np.full(len(tid), np.inf)
    for j in range(q.shape[1]):
        rows = np.flatnonzero(valid[:, j] & (choice < 0))
        if len(rows):
            deepest, _ = check.replay(tid[rows], q[rows, j], parts)
            depth[rows] = np.minimum(depth[rows], deepest)
            choice[rows[deepest <= MAX_DEPTH]] = j
    return choice, depth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", type=Path, required=True, help="rope pack of the grasp set")
    parser.add_argument("--assets", type=Path, required=True, help="object library (manifest.json, geometry/)")
    parser.add_argument("--rest-targets", type=Path, required=True, help="directory of the rest-mode target set")
    parser.add_argument("--hull-balls", type=Path, required=True, help="written by hull_balls.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--objects", type=int, nargs="*", help="object numbers of the pack (default: all)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)),
                        help="threads of the hull replay (default: the CPUs this process may use)")
    args = parser.parse_args()
    torch.set_num_threads(1)  # the replay threads each run one small kinematics batch
    objects = Objects(args.pack, args.assets, args.rest_targets)
    with np.load(args.hull_balls) as z:
        balls = {k: z[k] for k in z.files}
    for folder in ("labels", "rays", "locks"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    labeler = Labeler(objects, balls, args.output, args.device, args.threads)
    for slot in args.objects or objects.used:
        with open(args.output / f"locks/{slot}", "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue  # another process works on it
            if not (args.output / f"labels/{slot}.npz").exists():
                labeler.label(slot)


if __name__ == "__main__":
    main()
