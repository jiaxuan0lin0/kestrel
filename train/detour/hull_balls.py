"""Balls inside the simulator's finger collision hulls, for the route planner.

    python train/detour/hull_balls.py --output hull_balls.npz

The simulator collides convex hulls; the planner needs a distance with a gradient, so every finger hull gets a few balls
that lie inside it and cover most of its volume: more on the two metacarpals, whose shape a few balls miss. The balls
only guide the planner. The hulls themselves decide whether a route is accepted (``hull_check.py``).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

HAND_HULLS = Path(__file__).resolve().parents[2] / "assets/robots/fr3_h22/fr3_h22_hifi_newton_collision_hulls.npz"
PALM_LINK = "right_hand_C_MC"
BALLS = {"right_thumb_MC": 26, "right_pinky_MC": 16}  # per hull; any other hull has BALLS_OTHER
BALLS_OTHER = 6


def finger_hulls(path: Path = HAND_HULLS) -> list[tuple[str, np.ndarray]]:
    """(link, vertices in the link frame) of every collision hull on the fingers, in the file's order."""
    out = []
    with np.load(path) as raw:
        for key in raw.files:
            if key.startswith("hand_block_") and key.endswith("_counts"):
                link = key[len("hand_block_"):-len("_counts")]
                if link != PALM_LINK:
                    vertices = raw[key[:-len("_counts")] + "_vertices_m"]
                    out += [(link, part.astype(float)) for part in np.split(vertices, raw[key].cumsum()[:-1])]
    return out


def fit_balls(vertices: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Up to ``count`` balls inside a convex hull, chosen one by one for the most volume not covered yet."""
    hull = ConvexHull(vertices)
    normal, offset = hull.equations[:, :3], -hull.equations[:, 3]
    # The centre of the largest ball inside, then random points of the volume and points towards the corners.
    centre = linprog([0.0, 0.0, 0.0, -1.0], A_ub=np.c_[normal, np.ones(len(normal))], b_ub=offset, bounds=(None, None),
                     method="highs").x[:3]
    rng = np.random.default_rng(3196)
    triangles = vertices[hull.simplices]
    volume = np.abs(np.linalg.det(triangles - centre))
    corner = triangles[rng.choice(len(triangles), size=4096, p=volume / volume.sum())]
    inside = centre + np.einsum("ij,ijk->ik", rng.dirichlet(np.ones(4), len(corner))[:, :3], corner - centre)
    surface = np.einsum("ij,ijk->ik", rng.dirichlet(np.ones(3), len(corner)), corner)
    seed = np.vstack([centre, inside, centre + (vertices - centre) * 0.59])
    radius = np.min(offset[None, :] - seed @ normal.T, axis=1)
    big = radius > min(0.0015, radius.max() * 0.4)
    seed, radius = seed[big], radius[big]
    target = np.vstack([inside[:1024], surface[:480], vertices])
    weight = np.r_[np.ones(1024), np.ones(480) * 0.5, np.ones(len(vertices)) * 0.2].astype(np.float32)
    cover = np.clip(0.0016 - (cdist(seed, target) - radius[:, None]), 0, 0.0025).astype(np.float32)
    left = np.full(len(target), 0.0025, dtype=np.float32)
    chosen = []
    for _ in range(count):
        best = (np.maximum(cover - (0.0025 - left), 0) @ weight).argmax()
        if best in chosen:
            break
        chosen.append(best)
        left = np.minimum(left, 0.0025 - cover[best])
    return seed[chosen], radius[chosen]


def fit_hand(path: Path = HAND_HULLS) -> dict[str, np.ndarray]:
    link, offset, radius = [], [], []
    for name, vertices in finger_hulls(path):
        centres, radii = fit_balls(vertices, BALLS.get(name, BALLS_OTHER))
        link += [name] * len(radii)
        offset.append(centres)
        radius.append(radii)
    return dict(link=np.array(link), offset=np.concatenate(offset), radius=np.concatenate(radius))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hand-hulls", type=Path, default=HAND_HULLS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    balls = fit_hand(args.hand_hulls)
    np.savez(args.output, **balls)
    print(f"{len(balls['radius'])} balls on {len(np.unique(balls['link']))} links: {args.output}")


if __name__ == "__main__":
    main()
