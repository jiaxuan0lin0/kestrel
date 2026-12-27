"""Standalone basic inverse CDF. Preload once and index by *current* variant; place belongs to the world."""

import json
import math
from pathlib import Path

import torch
import warp as wp

DEFAULT = Path(__file__).with_name("mass_plan.json")
TARGET_SETS = Path(__file__).resolve().parents[4] / "manipulation/tasks/kestrel/data/target_sets"


def plan_path(target_digest):
    """Look up the adjacent plan by digest. The constructor checks the full digest before use."""
    for name in ("h22_basic", "h22_basic_restmodes"):
        path = TARGET_SETS / f"{name}-{target_digest[:12]}.mass_plan.json"
        if path.is_file():
            return path
    return DEFAULT


@wp.kernel
def _mass(
    table: wp.array2d(dtype=wp.float64),
    variant: wp.array(dtype=wp.int64),
    place: wp.array(dtype=wp.float64),
    out: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    k = variant[i]
    out[i] = wp.float32(wp.exp(table[k, 0] + table[k, 1] * place[i]))


class basicPlan:
    """Use scenario='props' and printed_keys for an explicit mix. Scenario='pla' is the all-printed comparison.

    The material is bound by mesh and scale at startup. Only the selected quantile varies across worlds.
    Device inputs are valid catalog indices and u in [0,1].
    """

    def __init__(
        self,
        keys,
        target_digest,
        scenario,
        device,
        path=None,
        stream=None,
        *,
        printed_keys=(),
    ):
        data = json.loads((plan_path(target_digest) if path is None else Path(path)).read_text())
        if (
            data["version"],
            data["units"],
            data["cap_g"],
            data["distribution"],
            data["multipliers"],
            data["target_set_digest"],
        ) != (3, "g", 500, "log_uniform", [0.5, 2.0], target_digest):
            raise ValueError("Wrong basic plan, distribution, TargetSet or units")
        entries = data["objects"]
        if len(keys) != 200 or len(entries) != 200 or set(keys) != set(entries):
            raise ValueError(
                "All and only the 200 distinct basic object-scale keys are required"
            )
        if scenario not in ("props", "pla"):
            raise ValueError("Explicitly select props or pla")
        printed = frozenset(printed_keys)
        if not printed.issubset(entries) or (printed and scenario != "props"):
            raise ValueError(
                "printed_keys must be basic object-scale keys used with props"
            )
        self.printed_keys = printed if scenario == "props" else frozenset(entries)
        self.over_cap_keys = frozenset(
            k for k in self.printed_keys if entries[k]["pla"]["over_cap"]
        )
        rows = []
        for key in keys:
            a = entries[key]["pla" if key in self.printed_keys else "props"]
            lo, hi = a["min_g"], a["max_g"]
            base = min(a["raw_g"], 500.0)
            if not (
                0 < lo < hi <= 500 and lo == 0.5 * base and hi == min(2 * base, 500.0)
            ):
                raise ValueError(key)
            rows.append([math.log(lo / 1000.0), math.log(hi / lo)])
        wp.init()
        self.params = torch.tensor(rows, device=device, dtype=torch.float64)
        self.table = wp.from_torch(self.params)
        self.device = self.params.device
        self.stream = stream
        if self.params.is_cuda and self.stream is None:
            self.stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))

    def sample_kg(self, variant, place, out):
        """One Warp launch, preallocated output. Variants int64, startup places float64, output kg float32."""
        if (
            variant.ndim != 1
            or variant.shape != place.shape
            or place.shape != out.shape
        ):
            raise ValueError("Expected three vectors with the same length")
        if (variant.dtype, place.dtype, out.dtype) != (
            torch.int64,
            torch.float64,
            torch.float32,
        ):
            raise TypeError("Expected int64, float64, float32")
        if not (
            variant.device == place.device == out.device == self.device
            and variant.is_contiguous()
            and place.is_contiguous()
            and out.is_contiguous()
        ):
            raise ValueError("Expected contiguous inputs on plan device")
        if out.numel():
            if (
                out.is_cuda
                and torch.cuda.current_stream(self.device).cuda_stream
                != self.stream.cuda_stream
            ):
                raise RuntimeError("Use the same CUDA stream as during setup")
            wp.launch(
                _mass,
                dim=out.numel(),
                inputs=[self.table, wp.from_torch(variant), wp.from_torch(place)],
                outputs=[wp.from_torch(out)],
                device=self.table.device,
                stream=self.stream,
            )
        return out
