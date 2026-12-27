"""An earlier rest table (rest_poses.npz) with every training entry also at other sizes: what validate_rest_poses.py and
write_rest_table.py start from after targets/add_sizes.py.

    python scripts/kestrel/newton_producers/resize_rest_table.py EARLIER OUTPUT --factors 0.8 0.9 1 1.1 1.2

The objects of assets/objects/basic/base_sizes.json start from their base size instead of the table's. An object rests in
the same orientations at any size, at heights that grow with the size. validate_rest_poses.py then settles every entry again.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from manipulation.object_names import object_key  # noqa: E402

BASE_SIZES = ROOT / "assets/objects/basic/base_sizes.json"
LENGTHS = ("start_height_m", "top_height_m", "bottom_m", "footprint_radius_m")
PER_OBJECT = ("object_name", "scales", "spawn_clearance_m", "rule")
EMPTY = {"b": False, "f": np.nan, "i": -1, "U": ""}


def resize(table: dict[str, np.ndarray], factors: list[float], base: dict[str, float] = {}) -> dict[str, np.ndarray]:
    """``base``: the base size of an object at a size of the table (object_key), where it is another one."""
    n, s = np.nonzero(table["train_scale"])
    n, s, factor = np.tile(n, len(factors)), np.tile(s, len(factors)), np.repeat(factors, len(n))
    old = table["scales"].astype(np.float64)[s]
    # The values of add_sizes.py: a new size is stored in single precision.
    keys = [object_key(name, size) for name, size in zip(table["object_name"][n].tolist(), old)]
    first_size = np.array([np.float32(base[key]) if key in base else size for key, size in zip(keys, old)], np.float64)
    size = np.where(factor == 1.0, first_size, (first_size * factor).astype(np.float32).astype(np.float64))
    factor = factor * first_size / old
    # An object's name keeps six decimals of the size.
    _, first, column = np.unique(np.round(size, 6), return_index=True, return_inverse=True)
    if len(set(zip(n.tolist(), column.tolist()))) != len(n):
        raise ValueError("Two sizes of an object are equal")
    out = {key: table[key] for key in PER_OBJECT} | {"scales": size[first]}
    for key, value in table.items():
        if key in PER_OBJECT:
            continue
        out[key] = np.full((value.shape[0], len(first)) + value.shape[2:], EMPTY[value.dtype.kind], value.dtype)
        rows = value[n, s]
        out[key][n, column] = rows * factor.reshape((-1,) + (1,) * (rows.ndim - 1)) if key in LENGTHS else rows
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--factors", type=float, nargs="+", required=True)
    args = parser.parse_args()
    base = {key: entry["scale"] for key, entry in json.loads(BASE_SIZES.read_text()).items()}
    out = resize(dict(np.load(args.earlier)), args.factors, base)
    np.savez_compressed(args.output, **out)
    print(f"{int(out['train_scale'].sum())} objects at a size, {len(out['scales'])} scales: {args.output}")


if __name__ == "__main__":
    main()
