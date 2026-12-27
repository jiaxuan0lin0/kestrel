"""Run PrusaSlicer 2.7.2 for the 200 exported meshes. Net model material only. No machine G-code is delivered."""

import concurrent.futures as pool
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import ROOT, read, write

tmp = Path(os.environ["TMPM"])
slicer = os.environ["PRUSA"]
args = [
    "--export-gcode",
    "--threads",
    "1",
    "--bed-shape",
    "0x0,500x0,500x500,0x500",
    "--center",
    "250,250",
    "--max-print-height",
    "500",
    "--nozzle-diameter",
    "0.4",
    "--filament-diameter",
    "1.75",
    "--filament-density",
    "1.24",
    "--layer-height",
    "0.2",
    "--first-layer-height",
    "0.2",
    "--perimeters",
    "3",
    "--top-solid-layers",
    "4",
    "--bottom-solid-layers",
    "4",
    "--fill-density",
    "10%",
    "--fill-pattern",
    "rectilinear",
    "--skirts",
    "0",
    "--brim-width",
    "0",
]


def one(i, cpu):
    stl = tmp / "stl" / f"{i:03}.stl"
    with tempfile.TemporaryDirectory(dir=tmp) as wk:
        path = Path(wk) / "model.gcode"
        p = subprocess.run(
            ["taskset", "-c", str(cpu), slicer, *args, "--output", str(path), str(stl)],
            check=False,
            cwd=wk,
            env=dict(os.environ, HOME=wk, LC_ALL="C"),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=240,
        )
        if p.returncode:
            raise RuntimeError(p.stdout[-1000:])
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 65536))
            tail = f.read().decode("utf-8", "replace")

        def field(label):
            return float(
                re.search(
                    "^; " + re.escape(label) + " = ([0-9.]+)", tail, re.MULTILINE
                )[1]
            )

        mass = field("total filament used [g]")
        cc = field("filament used [cm3]")
        assert (
            mass > 0 and abs(cc * 1.24 - mass) < 0.03 and field("support_material") == 0
        )
        return [
            i,
            mass,
            cc,
            int("support" in p.stdout.lower() and "enabling" in p.stdout.lower()),
        ]


if __name__ == "__main__":
    version = subprocess.check_output(
        [slicer, "--help"], env=dict(os.environ, HOME=str(tmp)), text=True
    ).splitlines()[0]
    if not version.startswith("PrusaSlicer-2.7.2"):
        raise RuntimeError(version)
    rows = read(ROOT / "geometry.csv")
    assert len(rows) == 200 and [int(r["slot"]) for r in rows] == list(range(200))
    cores = sorted(os.sched_getaffinity(0))[:8]

    def batch(cpu, indices):
        return [one(i, cpu) for i in indices]

    with pool.ThreadPoolExecutor(len(cores)) as th:
        tasks = [
            th.submit(batch, c, range(n, 200, len(cores))) for n, c in enumerate(cores)
        ]
        results = sorted(x for task in tasks for x in task.result())
    write(
        ROOT / "print_estimates.csv",
        [
            {
                "object_key": rows[i]["object_key"],
                "grams": g,
                "volume_cc": v,
                "support_hint": warning,
            }
            for i, g, v, warning in results
        ],
    )
