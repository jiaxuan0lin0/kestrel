"""Offline basic mass priors. Never edits a target set, checkpoint, USD or training configuration."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import ROOT, TS, objects, read, write

# Specific object identities take precedence over a generic category.
SPECIAL = {
    "ddg_ycb_011_banana": (66, 190, 2, "YCB11", "塑料香蕉"),
    "ddg_ycb_017_orange": (47, 73, 2, "YCB17", "塑料橙子"),
    "ddg_ycb_044_flat_screwdriver": (98.4, 215, 2.5, "YCB44", "复合柄一字螺丝刀"),
    "ddg_ycb_056_tennis_ball": (58, 64.7, 2, "YCB55", "放大网球"),
}
CAP = 500.0


def teapot_shell_g_cm2(row):
    # Closed cylindrical envelope, using depth as diameter. The total width includes the handle and spout.
    diameter = float(row["depth_mm"]) / 10
    height = float(row["height_mm"]) / 10
    return float(row["empty_g"]) / (math.pi * diameter * (height + diameter / 2))


PLASTIC_POT_G_CM2 = median(
    teapot_shell_g_cm2(r) for r in read(ROOT / "plastic_teapots.csv")
)
PAPER_G_CC = median(
    float(r["mass_g"])
    * 1000
    / (float(r["height_mm"]) * float(r["width_mm"]) * float(r["thickness_mm"]))
    for r in read(ROOT / "paperbacks.csv")
)
# Ordinary paperbacks available for the grasp task. Preserve a same-thickness comparison separately.
# 24 mm for a mid-size paperback. Keep the relative thickness of the two nearly equal footprints.
# Keep the selected thin edition even when the DR cap changes.
PAPERBACK_MM = {129: 24, 130: 24, 131: 21, 132: 16}
# One reference scale per multi-scale asset. This is for props, not independent slicer runs.
ANCHORS = {
    "63b96539e5da4fcebd868de736aa572e": "0.11",
    "ddg_gd_drill_poisson_000": "0.17",
    "ddg_gd_pliers_poisson_017": "0.11",
}
TOOLS = {
    "hammer",
    "dumbbell",
    "wrench",
    "pliers",
    "knife",
    "drill",
    "screwdriver",
    "scissors",
    "can opener",
    "pistol",
    "tape measure",
    "stapler",
}
EMPTY = {
    "spray bottle",
    "pitcher",
    "bottle",
    "detergent",
    "shampoo",
    "deodorant",
    "toothpaste",
    "pill bottle",
    "can",
    "jar",
    "milk carton",
    "wine bottle",
    "mug",
    "cup",
    "bowl",
    "teapot",
    "flower pot",
    "vase",
}
DIGEST = "3d27883da4e94ae39e78287ea16f928770f84349a256abdef9f8fe42ee61fe83"


def profile(mass):
    """Grams. Truncate the support before drawing. Oversized prints have separate raw and proxy masses."""
    mass = round(mass, 6)
    base = min(mass, CAP)
    low, high = 0.5 * base, min(2 * base, CAP)
    assert 0 < low < high <= CAP
    log_span = math.log(high / low)

    def quantile(u):
        return low * math.exp(u * log_span)

    return {
        "raw_g": mass,
        "base_g": base,
        "min_g": low,
        "max_g": high,
        "mean_g": round((high - low) / log_span, 7),
        "p10_g": round(quantile(0.1), 7),
        "p50_g": round(quantile(0.5), 7),
        "p90_g": round(quantile(0.9), 7),
        "truncated": 2 * base > CAP,
        "over_cap": mass > CAP,
    }


def estimate(row, rule):
    key = row["object_key"].rsplit("_s", 1)[0]
    if key in SPECIAL:
        coef, ref, power, origin, label = SPECIAL[key]
        rule = dict(
            rule,
            law="length",
            coefficient=coef,
            ref_mm=ref,
            power=power,
            evidence=origin,
            assumption=label,
            extra_g=0,
        )
    vol, length = float(row["volume_cc"]), float(row["length_mm"])
    skin = min(float(row["area_cm2"]), float(row["hull_area_cm2"]))
    evidence, law, label = rule["evidence"], rule["law"], rule["assumption"]
    coef, extra = float(rule["coefficient"]), float(rule["extra_g"])
    ref = float(rule["ref_mm"] or 1)
    power = float(rule["power"] or 1)
    diameter, head, handle = None, None, None
    if law == "length":
        value = (length / ref) ** power
        formula = f"{coef:g}*(L/{ref:g})^{power:g}"
    elif law == "volume":
        value, formula = vol, f"{coef:g}*V"
    elif law == "skin":
        value, formula = skin, f"{coef:g}*A"
    elif law == "plastic_pot":
        value = PLASTIC_POT_G_CM2 * skin
        formula = f"{PLASTIC_POT_G_CM2:.6f}*A"
    elif law == "trigger":
        # Only these four reconstructed sealed sprayers. V is a size proxy including the nozzle.
        value, formula = (vol / 500) ** power, f"{coef:g}*(V/500)^{power:g}"
    elif law == "spanner":
        # Compare with a conventional steel double-open-end wrench, not a solid block from the stylized mesh.
        from numpy import interp

        value = float(
            interp(length, [159, 206, 223, 265, 279], [40, 108, 145.5, 289, 344])
        )
        formula = "Unior 110/1 (L)"
    elif law in ("paper", "paperback"):
        thickness, short, long = sorted(float(row[f"{axis}_mm"]) for axis in "xyz")
        if law == "paperback":
            thickness = PAPERBACK_MM[int(row["slot"])]
            label += f"（按{thickness}毫米厚）"
        value = PAPER_G_CC * short * long * thickness / 1000.0
        formula = f"{PAPER_G_CC:.5f}×{short:g}×{long:g}×{thickness:g}/1000"
    elif law == "mallet":
        # basic's five meshes: the shortest thickness is transverse to the handle.
        # Stay in the lightweight GU40-GU55 mass class even if a mesh is bulkier.
        diameter = min(float(row[f"{axis}_mm"]) for axis in "xyz")
        value = (min(55.0, diameter) / ref) ** power
        head, handle = coef * value, 45.0 * length / 280.0
        extra = handle
        formula = f"{coef:g}*(min(55,{diameter:g})/{ref:g})^{power:g}"
    else:
        raise ValueError(law)
    if extra:
        formula += f"+{extra:g}"
    mass = coef * value + extra
    flags = []
    if law == "paperback":
        flags.append("厚度与网格不同")
    if row["category"] in EMPTY:
        flags.append("空容器")
    if law == "mallet":
        flags.append("轻型橡胶头")
        if diameter < 40:
            flags.append("小尺寸外推")
        elif diameter > 55:
            flags.append("按55毫米轻型头估算")
    if key in ("core_bowl_64d7f5eb886cfa48ce6101c7990e61d4", "ddg_gd_pan_poisson_017"):
        flags.append("顶面封闭")
    if (
        row["category"] in ("cup", "mug", "bowl", "flower pot", "teapot", "frying pan")
        and float(row["area_hull_ratio"]) > 1.2
    ):
        flags.append("可见内壁")
    if row["category"] == "spray bottle":
        flags.append("喷头独立估算")
    if law == "length" and not 0.75 <= length / ref <= 1.33:
        flags.append("尺寸外推")
    if row["category"] in (
        "pencil",
        "pen",
        "toothbrush",
        "knife",
        "pistol",
        "hammer",
        "toy car",
        "drill",
        "dumbbell",
    ):
        flags.append("几何或用途待核")
    if law == "plastic_pot" and skin > math.pi * 11.9 * (13.5 + 11.9 / 2):
        flags.append("壶身尺寸外推")
    if row["category"] in (
        "teapot",
        "bowl",
        "plate",
        "vase",
        "wine bottle",
        "mug",
        "cup",
    ):
        flags.append("塑料道具")
    if row["category"] in EMPTY and float(row["fill"]) > 0.75:
        flags.append("容器高占积")
    if mass > CAP:
        flags.append("日用超限")
    if row["category"] == "spray bottle" and not 400 <= vol <= 1200:
        flags.append("喷瓶尺寸外推")
    if mass < float(row["old_min_g"]):
        flags.append("旧下限偏高")
    if mass > float(row["old_max_g"]):
        flags.append("旧上限偏低")
    return (
        {
            "assumption": label,
            "evidence": evidence,
            "formula": formula,
            "empty_container": row["category"] in EMPTY,
            "head_size_mm": diameter,
            "head_g": None if head is None else round(head, 3),
            "handle_g": None if handle is None else round(handle, 3),
        },
        profile(mass),
        flags,
    )


def build(output_dir, *, verify_source=False):
    rows, rules = read(ROOT / "geometry.csv"), read(ROOT / "priors.csv")
    lookup = {r["category"]: r for r in rules}
    choices = read(ROOT / "prop_choices.csv")
    options = {r["category"]: r for r in choices}
    assert len(options) == len(choices) and options.keys() <= lookup.keys()
    assert all(r["apply"] in ("all", "over") for r in choices)
    assert len(lookup) == len(rules) and set(lookup) == {r["category"] for r in rows}
    if verify_source:
        header = json.loads((TS / "target_set.json").read_text())["header"]
        assert header["digest"] == DIGEST
        for row, (obj, meta) in zip(rows, objects(), strict=True):
            assert obj["object_key"] == row["object_key"] and int(row["entry"]) == int(
                meta["entry"]
            )
            assert int(row["slot"]) == obj["slot"]
            assert math.isclose(
                float(row["volume_cc"]), obj["volume_m3"] * 1e6, rel_tol=2e-5
            )
    prints = read(ROOT / "print_estimates.csv")
    slices = {
        r["object_key"]: (
            float(r["grams"]),
            float(r["volume_cc"]),
            int(r["support_hint"]),
        )
        for r in prints
    }
    index = {r["object_key"]: r for r in rows}
    if (
        len(index) != 200
        or len(rows) != 200
        or len(prints) != 200
        or slices.keys() != index.keys()
    ):
        raise ValueError(
            "Expected the same 200 object-scale keys in both source tables"
        )
    counts = Counter(k.rsplit("_s", 1)[0] for k in index)
    assert set(ANCHORS) == {k for k, n in counts.items() if n > 1}
    result, plans = [], {}
    for i, row in enumerate(rows):
        key = row["object_key"]
        assert int(row["slot"]) == i
        info, real, flags = estimate(row, lookup[row["category"]])
        reference = {
            "reference_raw_g": real["raw_g"],
            "reference_assumption": info["assumption"],
            "reference_formula": info["formula"],
            "reference_evidence": info["evidence"],
        }
        choice = options.get(row["category"])
        substitute = choice is not None and (
            choice["apply"] == "all" or real["over_cap"]
        )
        base = key.rsplit("_s", 1)[0]
        anchor = index[base + "_s" + ANCHORS[base]] if base in ANCHORS else row
        ratio = float(row["volume_cc"]) / float(anchor["volume_cc"])
        if substitute or base in ANCHORS:
            rule = choice if substitute else lookup[row["category"]]
            info, real, flags = estimate(anchor, rule)
            if base in ANCHORS:
                assert anchor["category"] == row["category"]
                gram = real["raw_g"] * ratio
                real = profile(gram)
                assert gram <= CAP
                flags = [s for s in flags if s not in ("旧下限偏高", "旧上限偏低")]
                if gram < float(row["old_min_g"]) - 0.001:
                    flags.append("旧下限偏高")
                if gram > float(row["old_max_g"]) + 0.001:
                    flags.append("旧上限偏低")
                if key == anchor["object_key"]:
                    flags.append("同模型基准")
                else:
                    info["formula"] = f"#{anchor['slot']} × {ratio:.6f}"
                    flags.append("按体积比缩放")
            if substitute:
                flags.insert(
                    0,
                    "真品估计超限"
                    if reference["reference_raw_g"] > CAP
                    else "轻质替代",
                )
        info.update(anchor_slot=int(anchor["slot"]), volume_ratio=round(ratio, 9))
        info.update(reference, substitution=substitute, tool=row["category"] in TOOLS)
        grams, cc, warn = slices[key]
        assert grams > 0 and abs(cc * 1.24 - grams) < 0.03
        fdm = profile(grams)
        assert not real["over_cap"], (i, real)
        if real["truncated"]:
            flags.append("上界截至500克")
        if fdm["over_cap"]:
            flags.append("PLA超限")
        if max(grams / real["raw_g"], real["raw_g"] / grams) >= 2:
            flags.append("场景差异≥2倍")
        plans[key] = {
            "slot": i,
            "entry": int(row["entry"]),
            "category": row["category"],
            "assumption": info["assumption"],
            "anchor_key": anchor["object_key"],
            "volume_ratio": round(ratio, 9),
            "props": real,
            "pla": fdm,
        }
        record = {
            **row,
            **info,
            "pla_volume_cc": cc,
            "support_hint": warn,
            "flags": "｜".join(flags),
        }
        for name, dist in [("props", real), ("pla", fdm)]:
            record.update({name + "_" + k: v for k, v in dist.items()})
            record[name + "_legacy_nom_in_dr"] = (
                dist["min_g"] <= float(row["old_nom_g"]) <= dist["max_g"]
            )
            record[name + "_raw_in_legacy"] = (
                float(row["old_min_g"]) <= dist["raw_g"] <= float(row["old_max_g"])
            )
        result.append(record)
    assert len(plans) == 200
    output_dir.mkdir(parents=True, exist_ok=True)
    write(output_dir / "mass_basic.csv", result)
    columns = (
        "slot",
        "entry",
        "object_key",
        "category",
        "assumption",
        "props_raw_g",
        "props_min_g",
        "props_p50_g",
        "props_max_g",
        "props_mean_g",
        "old_min_g",
        "old_max_g",
        "anchor_slot",
        "volume_ratio",
        "reference_raw_g",
        "pla_raw_g",
        "flags",
    )
    write(output_dir / "recommended.csv", [{k: r[k] for k in columns} for r in result])
    data = {
        "version": 3,
        "distribution": "log_uniform",
        "multipliers": [0.5, 2.0],
        "target_set_digest": DIGEST,
        "units": "g",
        "cap_g": CAP,
        "objects": plans,
    }
    (output_dir / "mass_plan.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--verify-source",
        action="store_true",
        help="Check installed basic source and Newton TargetSet",
    )
    args = parser.parse_args()
    result = build(args.output_dir, verify_source=args.verify_source)
    print(f"Wrote {len(result)} basic entries to {args.output_dir}")
