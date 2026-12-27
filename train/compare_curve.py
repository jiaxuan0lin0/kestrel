"""Compare a run's learning curve with the reference run's.

    python train/compare_curve.py RUNS/NAME [--reference train/reference/curve_65536envs.csv] [--tolerance 3]

Every value is the mean of the 100 updates around a point, in percent of finished episodes. Exit code 1 if a value at the
last common point differs by more than the tolerance (percentage points), 2 if there is nothing to compare yet.
"""
import argparse
import csv
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HALF_WINDOW = 50
TAGS = {
    "A10": "Ladder/row_11_A10/reached_rate",
    "B5": "Ladder/row_17_B5/reached_rate",
    "B10": "Ladder/row_22_B10/reached_rate",
    "lift": "Ladder/milestone/lift_rate",
    "final": "Ladder/milestone/final_rate",
    "near_final": "LadderFunnel/native_near/final_given_row0_rate",
    "far_final": "LadderFunnel/native_hover/final_given_row0_rate",
}


def read_scalars(path: Path, tags: dict[str, str]) -> dict[str, dict[int, float]]:
    """The wanted scalars of one TensorBoard file; records without a wanted tag are skipped unparsed."""
    from tensorboard.compat.proto import event_pb2
    from tensorboard.util import tensor_util

    names = {tag: name for name, tag in tags.items()}
    needles = tuple(tag.encode() for tag in names)
    data, values, position = path.read_bytes(), {name: {} for name in tags}, 0
    while position + 12 <= len(data):
        size = struct.unpack_from("<Q", data, position)[0]
        record = data[position + 12:position + 12 + size]
        if len(record) < size:
            break  # still being written
        position += 12 + size + 4
        if not any(needle in record for needle in needles):
            continue
        event = event_pb2.Event.FromString(record)
        for value in event.summary.value:
            if value.tag in names:
                number = value.simple_value if value.HasField("simple_value") else tensor_util.make_ndarray(value.tensor).item()
                values[names[value.tag]][event.step] = 100.0 * float(number)
    return values


def read_run(run: Path) -> dict[str, dict[int, float]]:
    """All starts of a run as one curve: a later start replaces the updates from its first one on."""
    files = sorted(run.rglob("events.out.tfevents.*"), key=lambda path: (path.name.split(".")[3], path.name))
    curve = {name: {} for name in TAGS}
    for path in files:
        part = read_scalars(path, TAGS)
        steps = [step for series in part.values() for step in series]
        if steps:
            first = min(steps)
            for name, series in part.items():
                curve[name] = {step: value for step, value in curve[name].items() if step < first} | series
    return curve


def window_mean(series: dict[int, float], center: int) -> float | None:
    values = [series[step] for step in range(center - HALF_WINDOW, center + HALF_WINDOW) if step in series]
    return sum(values) / len(values) if len(values) >= HALF_WINDOW else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", type=Path, default=HERE / "reference" / "curve_65536envs.csv")
    parser.add_argument("--tolerance", type=float, default=3.0)
    args = parser.parse_args()
    with args.reference.open() as file:
        reference = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]
    curve = read_run(args.run)
    print("update  " + "".join(f"{name:>20}" for name in TAGS) + "\n        " + "        run (diff)   " * len(TAGS))
    last = None
    for row in reference:
        update = int(row["update"])
        ours = {name: window_mean(curve[name], update) for name in TAGS}
        if any(value is None for value in ours.values()):
            continue
        last = {name: ours[name] - row[name] for name in TAGS}
        print(f"{update:6d}  " + "".join(f"{ours[name]:11.1f} ({last[name]:+5.1f})" for name in TAGS))
    if last is None:
        print("No common point yet: the run needs about 150 updates.")
        return 2
    wrong = [name for name, difference in last.items() if abs(difference) > args.tolerance]
    print(f"\nLast common point: {'outside' if wrong else 'within'} {args.tolerance:g} points"
          + (f" ({', '.join(wrong)})" if wrong else ""))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
