"""The contacts of a grasp dataset, measured in Newton at its final grasps.

Per row: the hand fixed at ``hand_qpos_grasp_rad`` and the object kinematic at the dataset's palm pose, one Newton
collision pass (the training's hand, convex hulls against the object). Every hand-object contact row of a contact link
within ``--contact-tol-mm`` of the object becomes a contact on the object's surface; a point within ``--dedup-mm`` of a
deeper one of the same link is dropped. The output keeps several points per link, in the dataset's CSR format:
``contact_offset`` / ``contact_link`` / ``contact_point_object_m`` (object frame, on the object's surface) /
``contact_normal_object`` (outward, toward the hand), with ``contact_separation_m`` (negative: penetration) and
``contact_finger_count``. A grasp with fewer than ``--min-fingers`` touching fingers is an error: it cannot be a target.

    python scripts/kestrel/newton_producers/measure_contacts.py --dataset .../dataset --mass-root .../assets \
        --output .../contacts.npz

``--dataset`` holds shard_000.npz and meta.json (``contact_links``); ``--mass-root`` holds manifest.json and usd/.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import producer_scene as ps  # noqa: E402
from measure_grasp_squeeze import cell_ids  # noqa: E402

# The finger of every contact link (-1: the palm and the thumb's CMC link), as the reference-contact table reads it.
ANNOTATION = ps.REPO / "assets/robots/h22_wave/contact_surfaces/palmar_contact_surfaces.json"
GRASP = ("hand_qpos_grasp_rad", "palm_position_object_m", "palm_quaternion_object_xyzw")


def qrot(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate ``v`` by the xyzw quaternions ``q``."""
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def object_setup(data: dict, mass_root: Path) -> tuple[np.ndarray, list]:
    """Per row its (object, scale) cell, and the cells' object specs at the authored (dataset) mass."""
    cells = cell_ids(data)
    first = np.unique(cells, return_index=True)[1]
    names = data["object_name"][data["object_index"][first]]
    scales = data["obj_scale"][first].astype(np.float64)
    return cells, ps.manifest_specs(mass_root, list(zip(names.tolist(), scales.tolist())))


def contact_rows(final: dict, cells: np.ndarray, specs: list, library: ps.ObjectLibrary, links: list[str],
                 rows: np.ndarray, tol: float, device: str) -> dict[str, np.ndarray]:
    """The hand-object contact rows (separation <= ``tol``) of ``rows``: row, link, object-frame surface point and
    outward normal, separation; one collision pass on one model."""
    dev = torch.device(device)
    template = ps.new_builder(0.0)
    ps.add_hand(template, floating=False)
    ps.add_object(template, library.variants(specs), kinematic=True)
    model = ps.replicate(template, len(rows), 0.0, device)
    layout = ps.Layout(template, model, links)
    ps.select_variants(model, layout, torch.as_tensor(cells[rows], device=dev))
    stepper = ps.Stepper(model, contact_forces=False)
    f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa: E731
    joint_q = wp.to_torch(stepper.state_0.joint_q)
    palm = wp.to_torch(stepper.state_0.body_q)[layout.palm]
    r_obj = ps.quat_matrix(palm[:, 3:7]) @ ps.quat_matrix(f32(final["palm_quaternion_object_xyzw"][rows])).transpose(-1, -2)
    p_obj = palm[:, :3] - (r_obj @ f32(final["palm_position_object_m"][rows]).unsqueeze(-1)).squeeze(-1)
    q = joint_q.clone()
    q[layout.hand_q] = f32(final["hand_qpos_grasp_rad"][rows])
    q[layout.object_q] = torch.cat([p_obj, ps.matrix_quat_t(r_obj)], -1)
    stepper.write_joint_state(q, torch.zeros_like(wp.to_torch(stepper.state_0.joint_qd)))
    c = stepper.contacts
    stepper.pipeline.collide(stepper.state_0, c)
    n = int(c.rigid_contact_count.numpy()[0])  # one read per model: the row count
    s0 = wp.to_torch(c.rigid_contact_shape0)[:n].long()
    s1 = wp.to_torch(c.rigid_contact_shape1)[:n].long()
    shape_link = torch.as_tensor(layout.shape_link, device=dev).long()
    shape_object = torch.as_tensor(layout.shape_object, device=dev).bool()
    ok = (s0 >= 0) & (s1 >= 0)
    a, b = s0.clamp_min(0), s1.clamp_min(0)
    obj_is_b = ok & shape_object[b] & (shape_link[a] >= 0)
    obj_is_a = ok & shape_object[a] & (shape_link[b] >= 0)
    keep = obj_is_a | obj_is_b
    body_q = wp.to_torch(stepper.state_0.body_q)
    shape_body = torch.as_tensor(model.shape_body.numpy(), device=dev).long()
    shape_world = torch.as_tensor(model.shape_world.numpy(), device=dev).long()
    idx = torch.nonzero(keep).flatten()
    a, b, flip = a[idx], b[idx], obj_is_a[idx]
    ba, bb = shape_body[a], shape_body[b]
    x0 = body_q[ba, :3] + qrot(body_q[ba, 3:7], wp.to_torch(c.rigid_contact_point0)[:n][idx])
    x1 = body_q[bb, :3] + qrot(body_q[bb, 3:7], wp.to_torch(c.rigid_contact_point1)[:n][idx])
    normal = wp.to_torch(c.rigid_contact_normal)[:n][idx]  # from shape 0 to shape 1
    m0, m1 = wp.to_torch(c.rigid_contact_margin0)[:n][idx], wp.to_torch(c.rigid_contact_margin1)[:n][idx]
    sep = (normal * (x1 - x0)).sum(-1) - m0 - m1
    outward = torch.where(flip[:, None], normal, -normal)  # the object's outward normal, toward the hand
    x_obj, m_obj = torch.where(flip[:, None], x0, x1), torch.where(flip, m0, m1)
    surface = x_obj + m_obj[:, None] * outward
    world = shape_world[a]
    link = torch.where(flip, shape_link[b], shape_link[a])
    r_w, p_w = r_obj[world], p_obj[world]  # object frame: R^T (x - p)
    point = (r_w.transpose(-1, -2) @ (surface - p_w).unsqueeze(-1)).squeeze(-1)
    nrm = (r_w.transpose(-1, -2) @ outward.unsqueeze(-1)).squeeze(-1)
    near = sep <= tol
    out = {"row": torch.as_tensor(rows, device=dev)[world[near]], "link": link[near], "point": point[near],
           "normal": torch.nn.functional.normalize(nrm[near], dim=-1), "separation": sep[near]}
    return {k: v.cpu().numpy() for k, v in out.items()}  # one transfer per field


def dedup(row: np.ndarray, link: np.ndarray, point: np.ndarray, separation: np.ndarray, radius: float) -> np.ndarray:
    """Indices kept: per (row, link), deepest first, a point within ``radius`` of a kept one is dropped."""
    order = np.lexsort((separation, link, row))
    keep = []
    key = row[order] * 64 + link[order]
    bounds = np.flatnonzero(np.diff(key)) + 1
    for group in np.split(order, bounds):  # per (row, link) group (an offline producer; groups are small)
        kept = []
        for i in group:
            if all(np.linalg.norm(point[i] - point[j]) > radius for j in kept):
                kept.append(i)
        keep.extend(kept)
    keep = np.asarray(keep, np.int64)
    return keep[np.lexsort((link[keep], row[keep]))]


def contact_fingers(offset: np.ndarray, link: np.ndarray, links: list[str]) -> np.ndarray:
    """Per row, the number of fingers with a contact: the reference-contact table's coverage_fingers (the annotation's
    finger of each contact link; the palm and the thumb's CMC link belong to none)."""
    finger_of = {body["body_name"]: int(body["finger_index"]) for body in json.loads(ANNOTATION.read_text())["bodies"]}
    finger = np.asarray([finger_of.get(name, -1) for name in links])[link.astype(np.int64)]
    owner = np.repeat(np.arange(len(offset) - 1), np.diff(offset))
    hit = np.zeros((len(offset) - 1, 5), bool)
    np.logical_or.at(hit, (owner[finger >= 0], finger[finger >= 0]), True)
    return hit.sum(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, required=True, help="shard_000.npz and meta.json of the grasps.")
    parser.add_argument("--mass-root", type=Path, required=True, help="Object assets: manifest.json and usd/.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-tol-mm", type=float, default=2.0,
                        help="A link this near the object touches it (Dexonomy's contact threshold, filter.contact.thre).")
    parser.add_argument("--dedup-mm", type=float, default=2.0, help="Merge radius of one link's points.")
    parser.add_argument("--min-fingers", type=int, default=2, help="Fewest touching fingers of a valid grasp.")
    parser.add_argument("--worlds", type=int, default=4000, help="Rows per collision model.")
    parser.add_argument("--rows", type=int, default=None, help="Only the first N rows (a pilot).")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    t0 = time.time()
    with np.load(args.dataset / "shard_000.npz", allow_pickle=False) as shard:
        data = {key: shard[key] for key in ("object_name", "object_index", "obj_scale", *GRASP)}
    if args.rows is not None:
        data = {key: value if key == "object_name" else value[: args.rows] for key, value in data.items()}
    links = json.loads((args.dataset / "meta.json").read_text())["contact_links"]
    n = len(data["hand_qpos_grasp_rad"])
    wp.init()
    cells, specs = object_setup(data, args.mass_root)
    library = ps.ObjectLibrary()
    parts = []
    for a in range(0, n, args.worlds):
        parts.append(contact_rows(data, cells, specs, library, links, np.arange(a, min(a + args.worlds, n)),
                                  args.contact_tol_mm * 1e-3, args.device))
        gc.collect()  # the chunk's model and solver
    raw = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    keep = dedup(raw["row"], raw["link"], raw["point"], raw["separation"], args.dedup_mm * 1e-3)
    row = raw["row"][keep]
    offset = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=n))]).astype(np.int32)
    link = raw["link"][keep].astype(np.uint8)
    fingers = contact_fingers(offset, link, links)
    out = {"contact_offset": offset, "contact_link": link,
           "contact_point_object_m": raw["point"][keep].astype(np.float32),
           "contact_normal_object": raw["normal"][keep].astype(np.float32),
           "contact_separation_m": raw["separation"][keep].astype(np.float32), "contact_finger_count": fingers,
           **{key: data[key] for key in GRASP}, "contact_tol_m": np.float32(args.contact_tol_mm * 1e-3),
           "dedup_m": np.float32(args.dedup_mm * 1e-3), "physics": np.asarray(ps.physics_record())}
    per_row = np.diff(offset)
    print(f"[contacts] {n} rows: {int(offset[-1])} contacts ({len(raw['row'])} rows within the tolerance before the "
          f"merge), per row p0/p50/p100 {np.percentile(per_row, (0, 50, 100)).tolist()}, touching fingers "
          f"{np.bincount(fingers, minlength=6).tolist()}, {time.time() - t0:.0f} s", flush=True)
    if not all(np.isfinite(out[key]).all() for key in ("contact_point_object_m", "contact_normal_object")):
        raise RuntimeError("Non-finite contacts.")
    few = np.flatnonzero(fingers < args.min_fingers)
    if len(few):
        raise RuntimeError(f"{len(few)} grasps touch the object with fewer than {args.min_fingers} fingers: rows "
                           f"{few[:20].tolist()}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial.npz")
    np.savez_compressed(partial, **out)
    partial.replace(args.output)


if __name__ == "__main__":
    main()
