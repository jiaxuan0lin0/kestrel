"""Train the detour field on the labelled paths and export it for the policy's training.

    python train/detour/train_field.py --labels LABELS --pack PACK --assets ASSETS --rest-targets TARGET_SET \
        --shape-table shape_orientations.pt --output FIELD

One GPU. A finished part is kept, so a rerun continues after the last one:

    inputs.pt        checked labels: the tables of the network
    paths.f32        all paths in one file (delete it when the training is done)
    clearance.pt     the object-specific layer, trained alone on the sampled geometry
    stage1.pt        flow matching on states along the paths
    stage2.pt        half of the loss on the value itself: the six Euler steps from zero
    hand_rope_field/ field.ts, lookup.pt, checks.json: what the policy's training reads (hand_rope.py)

The loss of a state is its error in e, relative to the hand's distance from the target, plus the error of the gradient's
direction: following the gradient is following the path. Starts whose straight line is blocked count twice.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from manipulation.tasks.kestrel.core.targets.target_set import load as load_target_set  # noqa: E402
from train.detour.field import EULER_STEPS, NODES, DetourField, ExportedField, ObjectClearance  # noqa: E402
from train.detour.field_inputs import ROW, check_labels, field_inputs, pack_paths, read_paths, read_rays  # noqa: E402
from train.detour.objects import Objects  # noqa: E402
from train.detour.paths import POSES  # noqa: E402


@dataclass(frozen=True)
class Stage:
    steps: int
    batch: int
    lr: float
    clearance_lr: float
    # Share of the loss on the output of the Euler steps; the rest is on one step from a random sample.
    flow_share: float
    # Split the gradient's error into direction and size, so that an uncertain direction does not shrink the gradient.
    split_direction: bool


STAGES = (Stage(144000, 1536, 0.0008, 0.00016, 0.0, False), Stage(9000, 1024, 0.00016, 0.00008, 0.5, True))
WARM_UP = 600
WEIGHT_DECAY = 1.0e-4
MAX_GRADIENT = 1.0
AVERAGE = 0.008  # weight of a step in the exponential average that is kept
AHEAD = 3  # the direction label looks this many poses ahead
TUBE_SCALE, TUBE_SHARE = 0.9, 0.6  # share of the states moved off their path, and how far
BLOCKED_WEIGHT = 2.0
SEED, NOISE_SEED = 118, 9232

CLEARANCE_STEPS, CLEARANCE_BATCH, CLEARANCE_LR = 10000, 768, 0.002


def save(path: Path, value) -> None:
    part = path.with_suffix(".part")
    torch.save(value, part)
    part.replace(path)


def train_clearance(rays: torch.Tensor, steps: int, device: str) -> list[torch.Tensor]:
    """The object-specific layers, all at once: the smallest distance ahead and its gradient. Every 32nd ray is kept out
    of the training and measures the error."""
    torch.manual_seed(3819)
    rays = rays.to(device)
    count = len(rays)
    net = ObjectClearance(count).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=CLEARANCE_LR, weight_decay=1.0e-4)
    generator = torch.Generator(device=device).manual_seed(4388)
    obj = torch.arange(count, device=device)[:, None]
    held_out = rays[:, ::32].contiguous()
    for j in range(steps):
        optimizer.param_groups[0]["lr"] = (CLEARANCE_LR * min(1, (j + 10) / 120)
                                           * (0.52 + 0.48 * math.cos(math.pi * j / steps)))
        u = torch.randint(0, rays.shape[1] // 32 * 31, (count, CLEARANCE_BATCH), generator=generator, device=device)
        row = rays[obj, u + 1 + u // 31]
        x = row[:, :, :6].detach().requires_grad_()
        distance = net(x)
        gradient, = torch.autograd.grad(distance.sum(), x, create_graph=True)
        error = (distance - row[:, :, 6]) / 0.003
        off = (gradient - row[:, :, 7:]).square()
        loss = (F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.2) + 0.45 * off[:, :, :3].sum(2).mean()
                + 3.0 * off[:, :, 3:].sum(2).mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        if (j + 1) % 1000 == 0 or j == steps - 1:
            with torch.no_grad():
                error = (net(held_out[:, :, :6]) - held_out[:, :, 6]).abs() * 1000
                median, p99 = torch.quantile(error.flatten(), error.new_tensor([0.5, 0.99])).tolist()
            if not math.isfinite(median):
                raise RuntimeError("the clearance layer diverged")
            print(f"clearance step {j + 1}: loss {loss.item():.4f}, error {median:.3f} mm (median), {p99:.3f} mm (99 %)",
                  flush=True)
    return [p.detach().cpu() for p in net.weights]


def batch_states(row, path, target_nodes, blocked, target):
    """States on the paths and beside them, with their detours and directions. ``row`` (2, B, 96) are a pose of each path
    and the pose AHEAD of it."""
    count = path.shape[0]
    here, ahead = row[0, :, :72].reshape(count, NODES, 3), row[1, :, :72].reshape(count, NODES, 3)
    goal = target_nodes[target[path]]
    x = here - goal
    detour = (row[0, :, 72:] - x.norm(dim=2)).relu()
    way = here - ahead
    direction = way / (way.square().sum(2).mean(1, keepdim=True) + 1.0e-14).sqrt()[:, :, None]
    # Beside the path: shift, turn and spread the hand, then go back to the pose ahead.
    ahead = ahead - goal
    room = (x - ahead).square().sum(2).mean(1).sqrt().clamp(max=0.02)
    sigma = room * TUBE_SCALE * torch.rand_like(room)
    noise = torch.randn(count, 7, 3, device=row.device)
    turn = torch.linalg.cross(noise[:, 1:2], (here - here.mean(1, keepdim=True)) / 0.12)
    fingers = torch.cat([noise[:, 2:3].expand(-1, 4, -1), noise[:, 3:].repeat_interleave(5, dim=1)], 1)
    beside = x + (0.5 * noise[:, :1] + 0.55 * turn + 0.35 * fingers) * sigma[:, None, None]
    back = beside - ahead
    back_direction = back / (back.square().sum(2).mean(1, keepdim=True) + 1e-14).sqrt()[:, :, None]
    back_detour = (row[1, :, 72:] + back.norm(dim=2) - beside.norm(dim=2)).relu()
    use = torch.rand(count, device=row.device) < TUBE_SHARE
    return (torch.where(use[:, None, None], beside, x), torch.where(use[:, None], back_detour, detour),
            torch.where(use[:, None, None], back_direction, direction), target[path], blocked[path])


def loss_per_state(net: DetourField, x, target, detour, direction, noise, time, stage: Stage):
    """(loss (B,), detours, gradient of the remaining travel, the gradient's gain along the labelled turn, its size)."""
    x = x.detach().requires_grad_()
    state = net.state(x, target, net.codes().index_select(0, target))
    straight, scale = state[2], state[1].detach() + 0.01
    straight_direction = (x / straight[:, :, None]).detach().flatten(1)
    turn = direction.flatten(1) - straight_direction
    turn_square = turn.square().sum(1)
    turn_size = (turn_square + 1.0e-6).sqrt()

    def objective(out):
        gradient, = torch.autograd.grad((straight + out).sum(), x, create_graph=True)
        error = (out - detour) / scale
        if stage.split_direction:
            learned = gradient.flatten(1) - straight_direction
            along = (learned * turn).sum(1) / turn_size
            cosine = along / (learned.square().sum(1) + 0.09).sqrt()
            off = (2 * turn_square * (1 - cosine) + (along - turn_size).square()) / NODES
        else:
            off = (gradient - direction).square().sum(2).mean(1)
        value = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=0.04).mean(1)
        return value + error.square().mean(1) * 0.5 + off, gradient

    out = net.endpoint(state, torch.lerp(noise, detour / scale, time), time)
    loss, gradient = objective(out)
    if stage.flow_share:
        out = net.flow(state)
        flow_loss, gradient = objective(out)
        loss = torch.lerp(loss, flow_loss, stage.flow_share)
    return loss, out, gradient, ((gradient - direction).flatten(1) * turn).sum(1) / turn_size, turn_square


def train_stage(number: int, stage: Stage, inputs, clearance, data, weights, device: str) -> dict[str, torch.Tensor]:
    """One stage from ``weights`` (None: new); returns the averaged weights.

    On a GPU the whole step is captured once as a CUDA graph and replayed, because the launch of its many small
    operations would take longer than they run. The paths stay in host memory: per step the host draws the indices,
    gathers the rows and sets the learning rates, and it prepares the next batch while the graph of this one runs."""
    cuda = torch.device(device).type == "cuda"
    paths, target, blocked = data
    target, blocked = target.to(device), blocked.to(device)
    rows = paths.view(-1, ROW)
    torch.manual_seed(SEED)
    net = DetourField(inputs, clearance)
    if weights is not None:
        net.load_state_dict(weights)
    net.to(device)
    average = copy.deepcopy(net).eval().requires_grad_(False)
    parameters, averages = list(net.parameters()), list(average.parameters())
    rate = [torch.zeros((), dtype=torch.float64, device=device) for _ in range(2)]
    groups = [dict(params=[p for n, p in net.named_parameters() if n.startswith("clearance.") == own], lr=lr)
              for own, lr in zip((False, True), rate)]
    optimizer = torch.optim.AdamW(groups, lr=stage.lr, weight_decay=WEIGHT_DECAY, capturable=cuda)
    torch.manual_seed(SEED)
    generator = torch.Generator(device=device).manual_seed(NOISE_SEED)
    count = stage.batch
    row = torch.zeros(2, count, ROW, device=device)
    path = torch.zeros(count, dtype=torch.long, device=device)
    gathered = torch.zeros(2, count, ROW, pin_memory=cuda)
    keep = torch.zeros((), device=device)
    totals = torch.zeros(5, device=device)

    def draw() -> tuple[torch.Tensor, torch.Tensor]:
        i = torch.randint(len(paths), (count,), device=device)
        j = torch.randint(POSES - 1, (count,), device=device)
        return i, torch.stack((i * POSES + j, i * POSES + (j + AHEAD).clip(max=POSES - 1))).cpu()

    def step() -> None:
        x, detour, direction, t, hard = batch_states(row, path, inputs["target_nodes"], blocked, target)
        time_ = torch.rand(count, 1, device=device, generator=generator)
        noise = torch.randn(count, NODES, device=device, generator=generator)
        loss, out, gradient, along, size = loss_per_state(net, x, t, detour, direction, noise, time_, stage)
        loss = (loss * (1 + (BLOCKED_WEIGHT - 1) * hard.float())).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, MAX_GRADIENT)
        optimizer.step()
        with torch.no_grad():
            for a, p in zip(averages, parameters):
                a.lerp_(p, keep)
            cosine = F.cosine_similarity(gradient.flatten(1), direction.flatten(1))
            turning = (size > 1.0).float()
            gain = ((1 + along / (size + 1.0e-6).sqrt()) * turning).sum() / turning.sum()
            totals.add_(torch.stack([loss, (out - detour).abs().mean() * 1000, cosine.mean(),
                                     (cosine < 0).float().mean(), gain]))

    graph = prepared = None
    side = torch.cuda.Stream() if cuda else None
    begin, since = time.monotonic(), 0
    for j in range(stage.steps):
        warm = min(1, (j + 5) / min(WARM_UP, max(5, stage.steps // 20)))
        factor = warm * (0.53 + 0.47 * math.cos(math.pi * j / stage.steps))
        rate[0].fill_(stage.lr * factor)
        rate[1].fill_(stage.clearance_lr * factor)
        keep.fill_(max(AVERAGE, 1.0 / (j + 1)))
        if prepared is None:
            i, index = draw()
            torch.index_select(rows, 0, index.view(-1), out=gathered.view(-1, ROW))
        else:
            i = prepared
        row.copy_(gathered, non_blocking=True)
        path.copy_(i)
        if cuda:
            copied = torch.cuda.Event()
            copied.record()
            if j == 3:  # the optimizer's state exists now
                graph = torch.cuda.CUDAGraph()
                graph.register_generator_state(generator)
                with torch.cuda.graph(graph):
                    step()
        if graph is None:
            step()
        else:
            graph.replay()
            if j + 1 < stage.steps:
                copied.synchronize()
                with torch.cuda.stream(side):
                    prepared, index = draw()
                torch.index_select(rows, 0, index.view(-1), out=gathered.view(-1, ROW))
        since += 1
        if (j + 1) % 1500 == 0 or j == stage.steps - 1 or j + 1 in (50, 500):
            loss, error, cosine, reverse, gain = (totals / since).tolist()
            if not math.isfinite(loss):
                raise RuntimeError(f"stage {number} diverged")
            print(f"stage {number} step {j + 1}: loss {loss:.4f}, error {error:.3f} mm, direction cosine {cosine:.4f}, "
                  f"reversed {reverse:.4f}, turning gain {gain:.3f}, {time.monotonic() - begin:.0f} s", flush=True)
            totals.zero_()
            since = 0
    return {k: v.cpu() for k, v in average.state_dict().items()}


def value_and_gradient(model, nodes, rows, noise):
    nodes = nodes.detach().requires_grad_()
    out = model(nodes, rows, noise)
    gradient, = torch.autograd.grad(out.sum(), nodes)
    return out.detach(), gradient


def export(net: DetourField, inputs, rest_targets: Path, directory: Path) -> None:
    """Write the field as TorchScript and test the file against the network on a random state of every target."""
    device = inputs["target_nodes"].device
    directory.mkdir(exist_ok=True)
    model = ExportedField(net).eval().requires_grad_(False)
    torch.manual_seed(211203)
    rows = inputs["scene_row"]
    nodes = inputs["target_nodes"][rows] + torch.randn(len(rows), NODES, 3, device=device) * 0.08
    noise = torch.randn(len(rows), NODES, device=device)
    torch.jit.trace(model, (nodes[:96], rows[:96], noise[:96])).save(str(directory / "field.ts"))
    names = dict(target_ids="target_id", scene_ids="scene_id", base_indices="scene_row", ref="target_nodes",
                 objects="objects", ob="target_object")
    torch.save({k: inputs[v].cpu() for k, v in names.items()}, directory / "lookup.pt")
    saved = torch.jit.load(str(directory / "field.ts"), map_location=device).eval()
    worst = torch.zeros(4, device=device)
    for i in torch.arange(len(rows), device=device).split(4096):
        value, gradient = value_and_gradient(model, nodes[i], rows[i], noise[i])
        value2, gradient2 = value_and_gradient(saved, nodes[i], rows[i], noise[i])
        with torch.no_grad():
            state = net.state(nodes[i] - net.target_nodes[rows[i]], rows[i], model.codes[rows[i]])
            trained = net.flow(state)
            other = saved(nodes[i], rows[i], noise[i].flip(0))
        worst = torch.maximum(worst, torch.stack([(value - value2).abs().max() * 1000,
                                                  (gradient - gradient2).abs().max(),
                                                  (trained - value2).abs().max() * 1000,
                                                  (other - value2).abs().max() * 1000]))
    with torch.no_grad():
        every = torch.arange(len(inputs["target_id"]), device=device)
        at_target = max(saved(inputs["target_nodes"][i], i, torch.zeros(len(i), NODES, device=device)).abs().max().item()
                        for i in every.split(4096))
    value_mm, gradient, trained_mm, noise_mm = worst.tolist()
    print(f"exported field against the network: value {value_mm:.2g} mm, gradient {gradient:.2g}, training form "
          f"{trained_mm:.2g} mm, effect of the noise {noise_mm:.2g} mm, at the targets {at_target:.2g} m", flush=True)
    if not (value_mm < 0.05 and gradient < 0.005 and trained_mm < 0.05 and noise_mm < 0.001 and at_target < 1.0e-7):
        raise RuntimeError(f"{directory / 'field.ts'} differs from the trained network")
    target_set = load_target_set(rest_targets)
    checks = dict(name="detour_field", steps=EULER_STEPS, uses_noise=False, kappa=1.0,
                  grasp=len(inputs["target_id"]), scene=len(rows), grasp_digest=target_set.metadata["parent_digest"],
                  scene_digest=target_set.digest, value_mm=value_mm, gradient=gradient, training_form_mm=trained_mm,
                  noise_mm=noise_mm, at_target_m=at_target)
    (directory / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, required=True, help="output of label_routes.py")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--rest-targets", type=Path, required=True)
    parser.add_argument("--shape-table", type=Path, required=True, help="shape_orientations.pt of the shape encoder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--objects", type=int, nargs="*", help="object numbers of the pack (default: all)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, help="steps of every part, for a test")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    objects = Objects(args.pack, args.assets, args.rest_targets)
    slots = args.objects or objects.used
    processes = min(16, len(os.sched_getaffinity(0)))

    if not (out / "inputs.pt").exists():
        files = [args.labels / f"labels/{slot}.npz" for slot in slots]
        missing = [slot for slot, file in zip(slots, files) if not file.exists()]
        if missing:
            raise SystemExit(f"no labels for the objects {missing}; run label_routes.py first")
        with ProcessPoolExecutor(processes) as pool:
            checks = list(pool.map(check_labels, files, [objects[slot].target_id for slot in slots]))
        starts, paths = (sum(c[k] for c in checks) for k in ("starts", "paths"))
        print(f"labels: {paths} of {starts} starts have a path, the longest is "
              f"{max(c['longest'] for c in checks):.3f} m", flush=True)
        save(out / "inputs.pt", field_inputs(args.labels, objects, args.shape_table, args.rest_targets, slots))
    host_inputs = torch.load(out / "inputs.pt", weights_only=True)
    if host_inputs["objects"].tolist() != slots:
        raise SystemExit(f"{out} holds the field of other objects")
    stages = [out / f"stage{number}.pt" for number in range(1, len(STAGES) + 1)]
    if not all(file.exists() for file in stages) and not (out / "paths.f32").exists():
        pack_paths(args.labels, host_inputs, out / "paths.f32", processes)
    inputs = {k: v.to(args.device) for k, v in host_inputs.items()}

    if not (out / "clearance.pt").exists():
        save(out / "clearance.pt", train_clearance(read_rays(args.labels, slots), args.steps or CLEARANCE_STEPS,
                                                   args.device))
    clearance = torch.load(out / "clearance.pt", weights_only=True)

    weights, data = None, None
    for number, (stage, file) in enumerate(zip(STAGES, stages), 1):
        if not file.exists():
            data = data or read_paths(out / "paths.f32")
            if args.steps:
                stage = replace(stage, steps=args.steps)
            save(file, train_stage(number, stage, inputs, clearance, data, weights, args.device))
        weights = torch.load(file, weights_only=True)
    del data
    net = DetourField(inputs, clearance)
    net.load_state_dict(weights)
    export(net.to(args.device).eval().requires_grad_(False), inputs, args.rest_targets, out / "hand_rope_field")


if __name__ == "__main__":
    main()
