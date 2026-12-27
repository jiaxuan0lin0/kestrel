# basic mass priors and log-uniform sampling

The [basic baseline](../basic/README.md) binds the prop and print estimates
to both published TargetSets. The sampler picks the adjacent mass plan by
digest or accepts an explicit `path`. The original [mass_plan.json](mass_plan.json)
remains the input to the rebuild and covers historical set
`h22_basic_restmodes-3d27883da4e9`. Estimates are in grams. The sampler
returns kilograms.

## Distribution

Use the selected prop or print mass as the baseline. For each mesh and scale,
let `m = min(raw_g, 500)`, `lo = 0.5*m`, and `hi = min(2*m, 500)`.
A uniform quantile `u` gives `lo*(hi/lo)**u`. Truncating the support before
sampling avoids a point mass at 500 g. The median is the geometric mean of
the endpoints. With each key equally likely, the prop distribution has mean
132.0 g, median 101.0 g and a 2.97% probability of exceeding 400 g.

- `props` uses empty containers, plastic teapots, rubber mallets, lightweight
  stand-ins for cookware and electronic devices, and paperbacks. Values are
  estimates. The largest books use thinner editions with the same cover
  footprint. The mesh and contact geometry stay fixed. Repeated meshes use
  the baseline of one anchor scale times the volume ratio before truncation.
- `pla` uses net material per independently sliced mesh. Seven prints exceed
  500 g. Their raw estimates are retained and their proxy range is 250–500 g.
  Inspect `plan.over_cap_keys` before using a print as a real-world target.
- For a mixed inventory, pass the exact mesh and scale keys of the printed
  items to `printed_keys` with the `props` scenario. The material choice is
  fixed for each key.

```python
from scripts.kestrel.targets.basic_mass.mass_plan import basicPlan

plan = basicPlan(
    keys_in_catalog_order, target_set_digest, "props", device, printed_keys=printed_keys
)
plan.sample_kg(variant_ids, quantiles, mass_kg)
```

Set up the plan once on the calling CUDA stream. Pass contiguous, equally sized
vectors on the same device. Each world supplies its current catalog index
(int64 in [0, 199]), a uniform quantile (float64 in [0, 1]) and a preallocated
output element (float32). Keep the world's quantile when swapping objects.
The call uses one Warp kernel and no host readback. The plan sets no scene
properties on its own. When applying the draw, scale inertia by the mass ratio.
This retains the original COM and inertia per kg, including for hollow props.

The published rest-mode sets use the authored prop mass for the startup
draw and record the distribution in the checkpoint contract. Rebuild
mass-dependent start filters and use
`log(mass/lo)/log(hi/lo)` to recover the quantile. Keep historical checkpoints
on their original distributions.

## Reproduce the historical priors

Run from this directory on a compute node. The checked-in tables are sufficient
for an offline build. The check also uses PyTorch, Warp and a CUDA device.

```bash
out=$(mktemp -d)
python -I build_plan.py "$out"
cmp mass_plan.json "$out/mass_plan.json"
python -I check_plan.py
```

The build also writes `recommended.csv` and `mass_basic.csv` to the output
directory. The latter includes formulas, original estimates, alternative
materials, quantiles and flags. Set `W` to the workspace containing
`datasets/` and add `--verify-source` to check the original basic
entries, digest, volumes and ordering. Only the optional geometry refresh
uses the visual meshes. To refresh, set `TMPM` to a writable scratch directory
and `PRUSA` to the absolute path of PrusaSlicer 2.7.2. Run `geometry.py` then
`print_estimates.py` to replace both source CSVs together. The slicer uses
PLA at 1.24 g/cm³, a 0.4 mm nozzle, 0.2 mm layers, three perimeters, four
top and bottom layers, 10% rectilinear infill and no support. Check support
and printability separately.

For the optional Newton regression, run `python -I /path/to/check_newton.py`
from the Newton port checkout at `14429f58642cd8616c521181ce6fdcf6626671f3`
with the Newton environment and source datasets. This exercises 64 worlds,
all 200 variants, three material selections and graph versus eager physics.

## Calibration

The category rules are in [priors.csv](priors.csv) and the prop selections
in [prop_choices.csv](prop_choices.csv). Entries marked `prior` are engineering
estimates. Surface estimates use the smaller of mesh and convex hull area in
cm². Volume is in cm³ and length is in mm. The initial comparison range in
`geometry.csv` uses the Newton port's linear density-based sampler.

- See the source measurements for [paperbacks](paperbacks.csv) and
  [plastic teapots](plastic_teapots.csv).
- Spray bottles use a 24 g trigger estimate plus a size-dependent shell.
  See the [trigger data sheet](https://www.semaonline.co.uk/wp-content/uploads/2023/07/T4-28-410-NATSC-260_Natural_Datasheet.pdf)
  and [500 mL shell](https://embaco.com/product/trigger-500/).
- Tools use [Unior 110/1](https://uniortools.com/eng/product/110-1-open-end-wrench),
  [Hultafors GU](https://hultafors.com/en-gl/products/rubber-mallet-gu)
  and [YCB Table I](https://people.eecs.berkeley.edu/~pabbeel/papers/2015-ICAR-YCB-object-set.pdf#page=4)
  as reference points. The empty wine bottle uses a
  [PET reference](https://product-catalogue.alpla.com/product/750-ml-bordeaux-wine-bottle).
