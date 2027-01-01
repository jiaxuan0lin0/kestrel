"""Three steps of the reset's start draw, one launch each: the search of a drawn row in its group's interval of a running sum
(reset.ResetScene._search_rows), the environments' physics bins (start_bins.native_start_bins) - the torch steps there are the
reference - and the start chosen from the solved placements (arm_reset._sample_start). The torch operations' precision and order,
without contracted multiply-adds."""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.kestrel.core.kernels.launch import KernelLaunch
from manipulation.tasks.kestrel.core.kernels.warp_math import reciprocal_f32

wp.init()
wp.set_module_options({"fuse_fp": False, "enable_backward": False})

_LAUNCHES: dict = {}


def _launch(kernel, dim: int, args: tuple, device) -> None:
    key = (kernel, device)
    if key not in _LAUNCHES:
        _LAUNCHES[key] = KernelLaunch(kernel, device)
    _LAUNCHES[key](dim, args)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return ::nextafter(x, towards);
#else
    // Warp's CPU build has no math header: one step of the bits (x > 0, as the search's running sums).
    union { double value; long long bits; } u;
    u.value = x;
    if (towards != x) u.bits += towards > x ? 1 : -1;
    return u.value;
#endif
""")
def nextafter_t(x: wp.float64, towards: wp.float64) -> wp.float64:
    """``torch.nextafter``."""
    ...


@wp.kernel
def _search(offsets: wp.array(dtype=wp.int64), rows: wp.array(dtype=wp.int64), cdf: wp.array(dtype=wp.float64),
            groups: wp.array(dtype=wp.int64), uniform: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.int64)):
    i = wp.tid()
    group = int(groups[i])
    first = int(offsets[group])
    last = int(offsets[group + 1])
    base = wp.float64(0.0)
    if first > 0:
        base = cdf[first - 1]
    end = cdf[last - 1]
    threshold = wp.min(base + uniform[i] * (end - base), nextafter_t(end, base))
    # torch.searchsorted(cdf, threshold, right=True)
    low = int(0)
    high = cdf.shape[0]
    while low < high:
        middle = (low + high) // 2
        if cdf[middle] > threshold:
            high = middle
        else:
            low = middle + 1
    out[i] = rows[wp.min(wp.max(low, first), last - 1)]


def search_rows(offsets: torch.Tensor, rows: torch.Tensor, cdf: torch.Tensor, groups: torch.Tensor,
                uniform: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(groups)
    _launch(_search, len(groups), (offsets, rows, cdf, groups, uniform, out), out.device)
    return out


@wp.kernel
def _bins(mass_place: wp.array(dtype=wp.float64), factors: wp.array2d(dtype=float), mass_edges: wp.array(dtype=wp.float64),
          friction_edges: wp.array(dtype=float), surfaces: wp.array2d(dtype=wp.int32), weights: wp.array2d(dtype=float),
          out: wp.array(dtype=wp.int64)):
    i = wp.tid()
    g = float(0.0)
    for p in range(surfaces.shape[0]):
        pair = (weights[p, 0] * factors[i, surfaces[p, 0]] + weights[p, 1] * factors[i, surfaces[p, 1]]) * weights[p, 2]
        if p == 0 or pair < g:
            g = pair
    mass_bin = int(0)
    for e in range(mass_edges.shape[0]):
        if mass_place[i] >= mass_edges[e]:
            mass_bin = mass_bin + 1
    friction_bin = int(0)
    for e in range(friction_edges.shape[0]):
        if g >= friction_edges[e]:
            friction_bin = friction_bin + 1
    out[i] = wp.int64(mass_bin * (friction_edges.shape[0] + 1) + friction_bin)


def start_bins(mass_u: torch.Tensor, surface_factors: torch.Tensor, spec: dict) -> torch.Tensor:
    device = mass_u.device
    if "tables" not in spec:
        pairs = spec["pairs"]
        spec["tables"] = (
            torch.tensor(spec["mass_edges_u"], dtype=torch.float64, device=device),
            torch.tensor(spec["friction_edges_g"], dtype=torch.float32, device=device),
            torch.tensor([(a, b) for _, a, _, b in pairs], dtype=torch.int32, device=device),
            torch.tensor([(m_a, m_b, reciprocal_f32(m_a + m_b)) for m_a, _, m_b, _ in pairs], dtype=torch.float32, device=device))
    out = torch.empty(len(mass_u), dtype=torch.int64, device=device)
    _launch(_bins, len(out), (mass_u, surface_factors, *spec["tables"], out), device)
    return out


@wp.kernel
def _choose(
    near: wp.array(dtype=wp.bool), jittered_ok: wp.array(dtype=wp.bool), centre_ok: wp.array(dtype=wp.bool),
    posture: wp.array(dtype=wp.bool), jitter: wp.array2d(dtype=float), yaw: wp.array(dtype=float),
    position: wp.array2d(dtype=float), quaternion: wp.array2d(dtype=float), centre_yaw: wp.array(dtype=float),
    centre_position: wp.array2d(dtype=float), centre_quaternion: wp.array2d(dtype=float),
    jittered_q: wp.array2d(dtype=float), centre_q: wp.array2d(dtype=float), stored: wp.array(dtype=wp.int64),
    kind: wp.array(dtype=wp.int64), row: wp.array(dtype=wp.int64), bank: wp.array(dtype=wp.int64),
    offset: wp.array(dtype=float), lift: wp.array(dtype=float), level: wp.array(dtype=float),
    origin: wp.array2d(dtype=float), height: wp.array(dtype=float), slots: wp.array(dtype=wp.int64),
    grasp_hand_q: wp.array2d(dtype=float), feedforward: wp.array2d(dtype=float), hover_kind: wp.int64, table_top: float,
    root: wp.array2d(dtype=float), settled: wp.array2d(dtype=float), start_yaw: wp.array(dtype=float),
    start_kind: wp.array(dtype=wp.int64), start_bank: wp.array(dtype=wp.int64), cell: wp.array(dtype=wp.int64),
    held_up: wp.array(dtype=wp.bool), top: wp.array(dtype=float), hand_q: wp.array2d(dtype=float),
    hand_feedforward: wp.array2d(dtype=float), arm_q: wp.array2d(dtype=float), totals: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    count = near.shape[0]
    hover = count + i
    zero = jitter[i, 0] == 0.0 and jitter[i, 1] == 0.0 and jitter[i, 2] == 0.0
    use_jittered = not zero and jittered_ok[i] and posture[i]
    use_centre = not use_jittered and centre_ok[i] and posture[hover]
    started = near[i] and (use_jittered or use_centre)
    if near[i]:
        one = wp.float64(1.0)
        totals[0] += one
        if use_jittered:
            totals[1] += one
        if use_centre:
            totals[2] += one
        if not started:
            totals[3] += one
        if not centre_ok[i]:
            totals[4] += one
        if not zero and jittered_ok[i] and not posture[i]:
            totals[5] += one
        if centre_ok[i] and not posture[hover]:
            totals[6] += one
    drawn = hover
    if started:
        drawn = i
    at_centre = started and not use_jittered
    for k in range(3):
        placed = position[drawn, k]
        if at_centre:
            placed = centre_position[i, k]
        root[i, k] = placed + origin[i, k]
        settled[i, k] = root[i, k]
    for k in range(4):
        root[i, 3 + k] = centre_quaternion[i, k] if at_centre else quaternion[drawn, k]
    start_yaw[i] = centre_yaw[i] if at_centre else yaw[drawn]
    start_kind[i] = kind[i] if started else hover_kind
    start_bank[i] = bank[drawn]
    cell[i] = stored[drawn]
    top[i] = origin[i, 2] + (table_top + offset[drawn] + height[int(row[drawn])])
    held = started and lift[i] > 0.0
    held_up[i] = held
    slot = int(slots[i])
    for j in range(hand_q.shape[1]):
        hand_q[i, j] = level[i] * grasp_hand_q[slot, j]
        hand_feedforward[i, j] = feedforward[i, j] if held else 0.0
    for j in range(arm_q.shape[1]):
        arm_q[i, j] = jittered_q[i, j] if use_jittered else centre_q[i, j]


def choose_start(totals: torch.Tensor, root: torch.Tensor, inputs: tuple) -> tuple[torch.Tensor, ...]:
    """The start of each reset from its placements (``inputs``: _choose's, from ``near`` to ``table_top``; rows [0, count) of the
    doubled arrays the near cell, [count, 2 count) the hover cell): the jittered near placement where it solves and keeps the
    posture rule (a pinned zero jitter: the centre's own solution), else the near cell's centre where it does; neither, or no
    near draw - the hover cell. Writes the object's root pose ``root`` and adds the near draws' outcomes to ``totals``
    (ArmStartLog). Returns (settled position, yaw, start kind, bank index, stored cell, held up, object top, hand q, hand
    feed-forward, arm q)."""
    count, device = len(root), root.device
    hand_q, feedforward, centre_q = (inputs[k] for k in (23, 24, 12))
    longs = [torch.empty(count, dtype=torch.int64, device=device) for _ in range(3)]
    out = (torch.empty(count, 3, device=device), torch.empty(count, device=device), *longs,
           torch.empty(count, dtype=torch.bool, device=device), torch.empty(count, device=device),
           torch.empty(count, hand_q.shape[1], device=device), torch.empty_like(feedforward), torch.empty_like(centre_q))
    _launch(_choose, count, (*inputs, root, *out, totals), device)
    return out


__all__ = ["choose_start", "search_rows", "start_bins"]
