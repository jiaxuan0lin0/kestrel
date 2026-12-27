"""Test both inverse CDFs against independent interpolation, including catalog permutations and bin edges."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import warp as wp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from build_plan import DIGEST, build
from geometry import read, write
from mass_plan import DEFAULT, basicPlan


def check_policy(rows, payload):
    # Independent of the rule lookup. Fail if a later coefficient edit brings liquid loads back.
    entries = payload["objects"]
    assert len(entries) == len(rows) == 200
    scaled = 0
    max_scale_error = 0.0
    for i, r in enumerate(rows):
        k = r["object_key"]
        a = entries[k]
        p = a["props"]
        assert a["slot"] == i and a["entry"] == int(r["entry"])
        assert 0 < p["raw_g"] <= 500 and not p["over_cap"]
        assert float(r["props_raw_g"]) == p["raw_g"]
        assert a["assumption"] == r["assumption"]
        assert all(label not in a["assumption"] for label in ("瓷", "玻璃", "陶器"))
        if r["category"] in (
            "bowl",
            "cup",
            "mug",
            "plate",
            "vase",
            "wine bottle",
            "teapot",
        ):
            assert "塑料" in a["assumption"] or "PET" in a["assumption"]
        if r["category"] == "teapot":
            # TW-3717 is the median of the three reference shell factors.
            ref = 180 / (np.pi * 10.8 * (12.5 + 10.8 / 2))
            center = ref * min(float(r["area_cm2"]), float(r["hull_area_cm2"]))
            assert abs(p["raw_g"] - center) < 1e-6
        for plan in ("props", "pla"):
            d = a[plan]
            m = min(d["raw_g"], 500)
            lo, hi = 0.5 * m, min(2 * m, 500.0)
            assert d["min_g"] == lo and d["max_g"] == hi
            assert abs(d["p50_g"] - np.sqrt(lo * hi)) < 1e-6
            assert abs(d["mean_g"] - (hi - lo) / np.log(hi / lo)) < 1e-6
            assert d["over_cap"] == (d["raw_g"] > 500)
            assert d["truncated"] == (2 * d["raw_g"] > 500)
        if r["category"] in (
            "camera",
            "speaker",
            "radio",
            "baking pan",
            "frying pan",
            "saucepan",
            "drill",
            "pliers",
            "knife",
        ):
            assert r["substitution"] == "True"
        if r["category"] in ("scissors", "screwdriver"):
            assert r["substitution"] == "False" and r["evidence"].startswith("YCB")
        if r["category"] == "hammer":
            assert (
                r["evidence"] == "GU40-55"
                and abs(float(r["head_g"]) + float(r["handle_g"]) - p["raw_g"]) < 0.002
            )
        if r["category"] == "book":
            assert "平装书" in r["assumption"] and p["raw_g"] < float(
                r["reference_raw_g"]
            )
        if r["category"] == "spray bottle":
            assert p["raw_g"] < float(r["old_min_g"])
        base = a["anchor_key"]
        if base != k:
            scaled += 1
            obj, scale = k.rsplit("_s", 1)
            src, ref = base.rsplit("_s", 1)
            assert src == obj
            ratio = (float(scale) / float(ref)) ** 3
            base_mass = entries[base]["props"]["raw_g"] * ratio
            lo, hi = base_mass * 0.5, min(500.0, base_mass * 2)
            for field, expected in [("raw_g", base_mass), ("min_g", lo), ("max_g", hi)]:
                max_scale_error = max(max_scale_error, abs(p[field] - expected))
            for q in (0.1, 0.5, 0.9):
                max_scale_error = max(
                    max_scale_error, abs(lo * (hi / lo) ** q - p[f"p{int(100 * q)}_g"])
                )
    books = [rows[i] for i in (130, 131, 129, 132)]
    for key in (
        "reference_raw_g",
        "props_raw_g",
        "props_min_g",
        "props_p50_g",
        "props_mean_g",
    ):
        assert np.all(np.diff([float(r[key]) for r in books]) > 0)
    assert scaled == 4 and max_scale_error < 0.001
    print(
        "PASS material checks, 3 multi-scale families. Maximum scaling discrepancy in g",
        max_scale_error,
    )


def main(tmp):
    wp.config.quiet = True
    payload = json.loads(DEFAULT.read_text())
    digest = DIGEST
    build(tmp)
    assert payload == json.loads((tmp / "mass_plan.json").read_text())
    rows = read(tmp / "mass_basic.csv")
    assert (payload["version"], payload["cap_g"], payload["distribution"]) == (
        3,
        500,
        "log_uniform",
    )
    check_policy(rows, payload)
    assert sum(float(r["props_max_g"]) > 400 for r in rows) == 41
    assert sum(float(r["props_max_g"]) == 500 for r in rows) == 24
    assert sum(r["pla_over_cap"] == "True" for r in rows) == 7
    keys = [r["object_key"] for r in rows]
    rng = np.random.default_rng(20261219)
    order = rng.permutation(200)
    shuffled = [keys[i] for i in order]
    variant = np.argsort(order)
    # An explicit list must follow object keys even when the catalog is reordered.
    printed = keys[::2]
    for device in ("cpu", "cuda:0"):
        test = basicPlan(shuffled, digest, "props", device, printed_keys=printed)
        assert test.over_cap_keys == {
            r["object_key"] for r in rows[::2] if r["pla_over_cap"] == "True"
        }
        places = torch.full((200,), 0.5, device=device, dtype=torch.float64)
        out = torch.empty_like(places, dtype=torch.float32)
        test.sample_kg(torch.as_tensor(variant, device=device), places, out)
        expected = [
            float(r["pla_p50_g" if i % 2 == 0 else "props_p50_g"])
            for i, r in enumerate(rows)
        ]
        np.testing.assert_allclose(
            out.cpu().double().numpy() * 1000, expected, atol=0.00003, rtol=0
        )
    try:
        basicPlan(keys, digest, "props", "cpu", printed_keys=["unknown_scale"])
    except ValueError:
        pass
    else:
        raise AssertionError("Unrecognized printed key")
    print(
        "PASS mixed selection, reordered CPU and CUDA catalogs, over-cap and missing keys"
    )
    for wrong, hash_, scenario in [
        (keys, "bad", "pla"),
        (keys[:-1], digest, "props"),
        (keys[:-1] + keys[:1], digest, "pla"),
        (keys, digest, "unselected"),
    ]:
        try:
            basicPlan(wrong, hash_, scenario, "cpu")
        except ValueError:
            continue
        raise AssertionError("Input validation failed")
    bins = []
    for name in ("props", "pla"):
        # Include endpoints, bin edges and equal-weight integration samples.
        mid = (np.arange(10000) + 0.5) / 10000
        u = np.r_[0.0, 1 / 6, 1 / 3, 0.5, 2 / 3, 0.8, 5 / 6, 1.0, mid]
        ids = np.repeat(variant, len(u))
        expected = []
        means = []
        for i, k in enumerate(keys):
            a = payload["objects"][k][name]
            v = a["min_g"] * (a["max_g"] / a["min_g"]) ** u
            expected.append(v)
            means.append(a["mean_g"])
            assert abs(a["p50_g"] - v[3]) < 2e-5
            bins.append(
                dict(
                    scenario=name,
                    slot=i,
                    object_key=k,
                    **{
                        field: round(v[z], 6)
                        for field, z in zip(
                            (
                                "p0_g",
                                "p1_6_g",
                                "p1_3_g",
                                "p1_2_g",
                                "p2_3_g",
                                "p5_6_g",
                                "p1_g",
                            ),
                            (0, 1, 2, 3, 4, 6, 7),
                        )
                    },
                )
            )
        expected = np.array(expected)
        for dev in ("cpu", "cuda:0"):
            plan = basicPlan(shuffled, digest, name, dev)
            slot = torch.as_tensor(ids, device=dev, dtype=torch.int64)
            places = torch.as_tensor(
                np.tile(u, len(keys)), device=dev, dtype=torch.float64
            )
            out = torch.empty(slot.shape, dtype=torch.float32, device=dev)
            plan.sample_kg(slot[:0], places[:0], out[:0])
            plan.sample_kg(slot, places, out)
            mass = out.cpu().numpy().astype(np.float64).reshape(expected.shape) * 1000
            err = np.abs(expected - mass).max()
            err_mean = np.abs(mass[:, 8:].mean(axis=1) - means).max()
            assert err < 0.00002 and err_mean < 0.00002
            assert (
                mass.min() > 0
                and mass.max() <= float(np.float32(0.5)) * 1000
                and mass[:, 8:].max() < 500.0
            )
            assert (np.diff(mass[:, 8:], axis=1) > 0).all()
            print(
                name,
                dev,
                "n",
                mass.size,
                "max error g",
                err,
                "max mean error g",
                err_mean,
            )
            if dev.startswith("cuda"):
                # Small batch timing. Excludes assembly of inputs, allocations, compilation and all physics.
                x, y, z = slot[:64], places[:64], out[:64]
                result = []
                for _ in range(6):
                    start, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    start.record()
                    for _ in range(500):
                        plan.sample_kg(x, y, z)
                    end.record()
                    end.synchronize()
                    result.append(start.elapsed_time(end) * 2)
                print(
                    "64 worlds median wall on stream us/call",
                    round(np.median(result[1:]), 2),
                )
    write(tmp / "mass_bins.csv", bins)
    print("PASS", len(bins), "rows of mass bin test points")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        main(Path(directory))
