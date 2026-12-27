//! The detour fields of the way table: the extra length of a ball's way round one object to a place centre c0, over the
//! straight line, on a 3 mm grid.
//!
//! nodes   every free grid cell centre and, for every cell within one cell of the clearance surface, its surface node:
//!         the centre projected onto {signed distance = clearance + 0.3 mm}. A way bends only at surface nodes (or goes
//!         straight to c0).
//! values  W(node) = min over bend candidates a in sight of the node of W(a) + |node - a|; W = |node - c0| in sight of
//!         c0. Candidates are handed on between grid neighbours in the order of the grid distance to c0, then twice more
//!         in that order.
//! sight   the grid's own signed distance (trilinear) never below clearance - 0.7 mm on the segment, sampled every 1.5 mm.
//! table   every second cell; a cell inside the clearance takes the nearest free cell's value plus its depth.
use crate::mesh::{Mesh, V3, dot, norm, sub};
use rayon::prelude::*;

pub const VOX: f64 = 0.003;
const TOLERANCE: f64 = 0.0007;
const LIFT: f64 = 0.0003;
pub const UNIT: f64 = 1.0e-4;
const MARGIN: f64 = 0.055;
pub const STEP: usize = 2;
const PASSES: usize = 3;
/// Beyond this the signed distance is not needed: on the grid, and while a place centre is moved out.
const FAR: f32 = 0.5;
const FAR_CENTRE: f32 = 0.2;
const SIGHT_STEP: f32 = 0.0015;

type P3 = [f64; 3];

fn to32(p: P3) -> V3 {
    p.map(|x| x as f32)
}
fn length(p: P3) -> f64 {
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
}
fn minus(a: P3, b: P3) -> P3 {
    std::array::from_fn(|k| a[k] - b[k])
}

/// The free space round one object at one clearance, shared by every place on the object.
pub struct Grid {
    lo: P3,
    shape: [usize; 3],
    threshold: f32,
    /// The largest slope of the trilinear signed distance, over its three axes together.
    slope: f32,
    sd: Vec<f32>,
    /// Of every grid cell its number among the free cells, or -1; with one cell of -1 all round.
    number: Vec<i32>,
    /// The number array's index of every free cell.
    cells: Vec<u32>,
    centre: Vec<V3>,
    surface: Vec<V3>,
    has_surface: Vec<bool>,
    around: [isize; 26],
    pub table_shape: [usize; 3],
    /// Of every table cell the free cell it takes its value from, and its signed distance.
    source: Vec<u32>,
    table_sd: Vec<f32>,
}

pub struct Field {
    pub origin: V3,
    pub shape: [usize; 3],
    pub data: Vec<u16>,
    pub centre: P3,
    /// The share of the free cells in sight of the centre, the largest detour [m], how far the centre was moved [m].
    pub stats: [f64; 3],
}

impl Grid {
    pub fn new(mesh: &Mesh, vertices: &[V3], clear: f64) -> Grid {
        let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for v in vertices {
            for k in 0..3 {
                low[k] = low[k].min(v[k] as f64);
                high[k] = high[k].max(v[k] as f64);
            }
        }
        let lo = low.map(|x| x - MARGIN);
        let shape: [usize; 3] = std::array::from_fn(|k| ((high[k] + MARGIN - lo[k]) / VOX).ceil() as usize + 1);
        let [nx, ny, nz] = shape;
        let place = |g: [usize; 3]| -> P3 { std::array::from_fn(|k| lo[k] + g[k] as f64 * VOX) };
        let mut sd = vec![0.0f32; nx * ny * nz];
        sd.par_chunks_mut(nz).enumerate().for_each(|(r, row)| {
            mesh.signed_row((0..nz).map(|z| to32(place([r / ny, r % ny, z]))), VOX as f32, FAR, row);
        });
        let slope = (0..nx * ny * nz)
            .into_par_iter()
            .map(|i| {
                let (x, y, z) = (i / (ny * nz), i / nz % ny, i % nz);
                let next = |inside: bool, j: usize| if inside { (sd[i + j] - sd[i]).abs() } else { 0.0 };
                next(x + 1 < nx, ny * nz).max(next(y + 1 < ny, nz)).max(next(z + 1 < nz, 1))
            })
            .reduce(|| 0.0, f32::max)
            / VOX as f32
            * 3.0f32.sqrt()
            * 1.001;

        let clear32 = clear as f32;
        let (py, pz) = (ny + 2, nz + 2);
        let mut number = vec![-1i32; (nx + 2) * py * pz];
        let (mut cells, mut free) = (Vec::new(), Vec::new());
        for (i, &d) in sd.iter().enumerate() {
            if d >= clear32 {
                let g = [i / (ny * nz), i / nz % ny, i % nz];
                let at = ((g[0] + 1) * py + g[1] + 1) * pz + g[2] + 1;
                number[at] = cells.len() as i32;
                cells.push(at as u32);
                free.push(g);
            }
        }
        let mut around = [0isize; 26];
        let steps = (0..27).filter(|&m| m != 13).map(|m| [m / 9 - 1, m / 3 % 3 - 1, m % 3 - 1]);
        for (slot, d) in around.iter_mut().zip(steps) {
            *slot = (d[0] * py as isize + d[1]) * pz as isize + d[2];
        }

        // The surface nodes: the cells near the clearance surface, moved onto it along the mesh's own distance.
        let signed = |p: P3| mesh.signed(to32(p), FAR) as f64;
        let nodes: Vec<(V3, V3, bool)> = free
            .par_iter()
            .map(|&g| {
                let centre = place(g);
                let near = (sd[(g[0] * ny + g[1]) * nz + g[2]] as f64) < clear + VOX;
                if near {
                    let mut p = centre;
                    for _ in 0..3 {
                        let s = signed(p);
                        let mut slope: P3 = std::array::from_fn(|k| {
                            let shifted = |d: f64| {
                                let mut q = p;
                                q[k] += d;
                                signed(q)
                            };
                            shifted(0.0005) - shifted(-0.0005)
                        });
                        let size = length(slope).max(1e-9);
                        slope = slope.map(|x| x / size);
                        p = std::array::from_fn(|k| p[k] - (s - clear - LIFT) * slope[k]);
                    }
                    if (signed(p) - clear - LIFT).abs() < 0.0003 && length(minus(p, centre)) < 2.5 * VOX {
                        return (to32(centre), to32(p), true);
                    }
                }
                (to32(centre), to32(centre), false)
            })
            .collect();
        let centre = nodes.iter().map(|n| n.0).collect();
        let surface = nodes.iter().map(|n| n.1).collect();
        let has_surface = nodes.iter().map(|n| n.2).collect();

        let nearest = nearest_free(&sd, shape, clear32);
        let table_shape = shape.map(|n| n.div_ceil(STEP));
        let origin = to32(lo);
        let spacing = (VOX * STEP as f64) as f32 as f64;
        let table: Vec<[usize; 3]> = (0..table_shape[0])
            .flat_map(|x| (0..table_shape[1]).flat_map(move |y| (0..table_shape[2]).map(move |z| [x, y, z])))
            .collect();
        let source = table
            .iter()
            .map(|t| {
                let n = nearest[(t[0] * STEP * ny + t[1] * STEP) * nz + t[2] * STEP];
                number[((n[0] as usize + 1) * py + n[1] as usize + 1) * pz + n[2] as usize + 1] as u32
            })
            .collect();
        let mut table_sd = vec![0.0f32; table.len()];
        table_sd.par_chunks_mut(table_shape[2]).zip(table.par_chunks(table_shape[2])).for_each(|(out, row)| {
            let points = row.iter().map(|t| to32(std::array::from_fn(|k| origin[k] as f64 + t[k] as f64 * spacing)));
            mesh.signed_row(points, spacing as f32, FAR, out);
        });
        let threshold = (clear - TOLERANCE) as f32;
        Grid { lo, shape, threshold, slope, sd, number, cells, centre, surface, has_surface, around, table_shape, source,
               table_sd }
    }

    #[inline]
    fn sd_at(&self, lo: V3, inverse: f32, p: V3) -> f32 {
        let (mut at, mut t) = ([0usize; 3], [0.0f32; 3]);
        for k in 0..3 {
            let x = ((p[k] - lo[k]) * inverse).max(0.0).min((self.shape[k] - 1) as f32 - 1.0e-4);
            at[k] = x as usize;
            t[k] = x - at[k] as f32;
        }
        let (row, plane) = (self.shape[2], self.shape[1] * self.shape[2]);
        let i = at[0] * plane + at[1] * row + at[2];
        let s = &self.sd;
        let pair = |i: usize| s[i] * (1.0 - t[2]) + s[i + 1] * t[2];
        (pair(i) * (1.0 - t[1]) + pair(i + row) * t[1]) * (1.0 - t[0])
            + (pair(i + plane) * (1.0 - t[1]) + pair(i + plane + row) * t[1]) * t[0]
    }

    /// Whether the segment stays above the threshold at its samples. Samples that the slope rules out are not read.
    #[inline]
    fn sight(&self, lo: V3, inverse: f32, a: V3, b: V3) -> bool {
        let d = sub(b, a);
        let size = norm(d);
        let n = ((size / SIGHT_STEP) as i32).max(2);
        let per_sample = self.slope * size / n as f32;
        let mut s = 0;
        while s <= n {
            let x = s as f32 / n as f32;
            let above = self.sd_at(lo, inverse, [a[0] + d[0] * x, a[1] + d[1] * x, a[2] + d[2] * x]) - self.threshold;
            if above < 0.0 {
                return false;
            }
            s += (((above - 5.0e-6) / per_sample).min(1.0e6) as i32).max(1);
        }
        true
    }

    /// The free cell that holds a point, else the free cell with the nearest centre.
    fn cell_of(&self, p: P3) -> usize {
        let g: [usize; 3] = std::array::from_fn(|k| {
            ((p[k] - self.lo[k]) / VOX).round_ties_even().clamp(0.0, (self.shape[k] - 1) as f64) as usize
        });
        let (py, pz) = (self.shape[1] + 2, self.shape[2] + 2);
        let own = self.number[((g[0] + 1) * py + g[1] + 1) * pz + g[2] + 1];
        if own >= 0 {
            return own as usize;
        }
        let away = |i: usize| {
            let at = self.cells[i] as usize;
            let g = [at / (py * pz) - 1, at / pz % py - 1, at % pz - 1];
            let d: P3 = std::array::from_fn(|k| self.lo[k] + g[k] as f64 * VOX - p[k]);
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        };
        (0..self.cells.len()).min_by(|&i, &j| away(i).total_cmp(&away(j))).expect("a grid without free cells")
    }

    /// The free cells connected with ``start``, in the order of their distance over the grid's 26 neighbours. No step is
    /// shorter than one cell, so the cells of one bucket of that width cannot change each other's distance.
    fn order(&self, start: usize) -> Vec<u32> {
        let width = VOX * 0.999;
        let steps: [f64; 26] = std::array::from_fn(|m| {
            let m = if m < 13 { m } else { m + 1 };
            let d = [m / 9, m / 3 % 3, m % 3].iter().filter(|&&x| x != 1).count();
            VOX * (d as f64).sqrt()
        });
        let mut distance = vec![f64::INFINITY; self.cells.len()];
        let mut done = vec![false; self.cells.len()];
        let mut order = Vec::with_capacity(self.cells.len());
        let mut buckets: Vec<Vec<u32>> = vec![vec![start as u32]];
        distance[start] = 0.0;
        let mut k = 0;
        while k < buckets.len() {
            let mut own = std::mem::take(&mut buckets[k]);
            own.retain(|&i| !std::mem::replace(&mut done[i as usize], true));
            own.sort_unstable_by(|&i, &j| distance[i as usize].total_cmp(&distance[j as usize]).then(i.cmp(&j)));
            for &i in &own {
                let (at, from) = (self.cells[i as usize] as isize, distance[i as usize]);
                for (offset, step) in self.around.iter().zip(steps) {
                    let j = self.number[(at + offset) as usize];
                    if j >= 0 && from + step < distance[j as usize] {
                        distance[j as usize] = from + step;
                        let b = ((from + step) / width) as usize;
                        if b >= buckets.len() {
                            buckets.resize_with(b + 1, Vec::new);
                        }
                        buckets[b].push(j as u32);
                    }
                }
            }
            order.append(&mut own);
            k += 1;
        }
        order
    }

    pub fn solve(&self, raw: P3, c0: P3, radius: f64) -> Field {
        const UNSET: i32 = -2;
        const STRAIGHT: i32 = -1;
        const NONE: i32 = -9;
        let n = self.cells.len();
        let (lo, inverse, c) = (to32(self.lo), (1.0 / VOX) as f32, to32(c0));
        let start = self.cell_of(c0);
        // Way lengths of the cell centres and of the surface nodes, and the bend each of them goes to first.
        let (mut wc, mut ws) = (vec![1.0e9f32; n], vec![1.0e9f32; n]);
        let (mut bend_c, mut bend_s) = (vec![UNSET; n], vec![UNSET; n]);
        let place = |i: usize| -> P3 {
            let (at, py, pz) = (self.cells[i] as usize, self.shape[1] + 2, self.shape[2] + 2);
            let g = [at / (py * pz) - 1, at / pz % py - 1, at % pz - 1];
            std::array::from_fn(|k| self.lo[k] + g[k] as f64 * VOX)
        };
        wc[start] = length(minus(place(start), c0)) as f32;
        bend_c[start] = STRAIGHT;
        let order = self.order(start);
        for _ in 0..PASSES {
            for &i in &order {
                let i = i as usize;
                let mut near = [-1i32; 27];
                for (slot, offset) in near.iter_mut().zip(self.around) {
                    *slot = self.number[(self.cells[i] as isize + offset) as usize];
                }
                near[26] = i as i32;
                for surface in [true, false] {
                    if surface && !self.has_surface[i] {
                        continue;
                    }
                    let (x, mut best, mut bend) =
                        if surface { (self.surface[i], ws[i], bend_s[i]) } else { (self.centre[i], wc[i], bend_c[i]) };
                    let mut refused = [NONE; 4];
                    for &j in &near {
                        if j < 0 {
                            continue;
                        }
                        let own = j as usize;
                        let on = self.has_surface[own];
                        for a in [if on && !(surface && own == i) { j } else { NONE }, if on { bend_s[own] } else { NONE },
                                  bend_c[own]] {
                            if a < STRAIGHT || a == bend || refused.contains(&a) || (surface && a == i as i32) {
                                continue;
                            }
                            let (pa, wa) = if a >= 0 { (self.surface[a as usize], ws[a as usize]) } else { (c, 0.0) };
                            let way = sub(x, pa);
                            let through = wa + dot(way, way).sqrt();
                            if through < best - 1.0e-6 && self.sight(lo, inverse, pa, x) {
                                (best, bend) = (through, a);
                            } else {
                                refused = [a, refused[0], refused[1], refused[2]];
                            }
                        }
                    }
                    if surface {
                        (ws[i], bend_s[i]) = (best, bend);
                    } else {
                        (wc[i], bend_c[i]) = (best, bend);
                    }
                }
            }
        }
        let mut extra: Vec<f32> = (0..n).map(|i| (wc[i] as f64 - length(minus(place(i), c0))).max(0.0) as f32).collect();
        // A free cell that no way reaches counts as the farthest detour of the reached ones.
        let reached = |i: usize| wc[i] as f64 <= 1.0e8;
        let largest = (0..n).filter(|&i| reached(i)).map(|i| extra[i]).fold(0.0, f32::max);
        (0..n).filter(|&i| !reached(i)).for_each(|i| extra[i] = largest);
        let radius = radius as f32;
        let data = self
            .source
            .iter()
            .zip(&self.table_sd)
            .map(|(&i, &sd)| {
                let way = (extra[i as usize] / UNIT as f32).round_ties_even().min(65535.0) as u32;
                let depth = ((radius - sd).max(0.0) / UNIT as f32).round_ties_even() as u32;
                (way + depth).min(65535) as u16
            })
            .collect();
        let seen = bend_c.iter().filter(|&&b| b == STRAIGHT).count();
        Field { origin: to32(self.lo), shape: self.table_shape, data, centre: c0,
                stats: [seen as f64 / n as f64, largest as f64, length(minus(c0, raw))] }
    }
}

/// A place centre closer than ``clear`` + 0.5 mm to the object moved out along the distance's slope, at most six steps.
pub fn free_point(mesh: &Mesh, raw: P3, clear: f64) -> P3 {
    let signed = |p: P3| mesh.signed(to32(p), FAR_CENTRE) as f64;
    let mut c = raw;
    for _ in 0..6 {
        let s = signed(c);
        if s >= clear + 0.0005 {
            break;
        }
        let slope: P3 = std::array::from_fn(|k| {
            let shifted = |d: f64| {
                let mut q = c;
                q[k] += d;
                signed(q)
            };
            shifted(0.001) - shifted(-0.001)
        });
        let size = length(slope);
        if size < 1e-9 {
            break;
        }
        c = std::array::from_fn(|k| c[k] + (clear + 0.001 - s) * slope[k] / size);
    }
    c
}

/// Of every grid cell the nearest cell with a signed distance of at least ``clear`` (Maurer, Qi and Raghavan 2003, one
/// axis after the other; equal distances are resolved as scipy.ndimage.distance_transform_edt does).
pub fn nearest_free(sd: &[f32], shape: [usize; 3], clear: f32) -> Vec<[i32; 3]> {
    let [nx, ny, nz] = shape;
    let stride = [ny * nz, nz, 1];
    let mut feature: Vec<[i32; 3]> = sd
        .iter()
        .enumerate()
        .map(|(i, &d)| if d >= clear { [(i / (ny * nz)) as i32, (i / nz % ny) as i32, (i % nz) as i32] } else { [-1; 3] })
        .collect();
    let longest = nx.max(ny).max(nz);
    let (mut f, mut g) = (vec![[0i32; 3]; longest], vec![0usize; longest]);
    for axis in 0..3 {
        let others: [usize; 2] = [[1, 2], [0, 2], [0, 1]][axis];
        for u in 0..shape[others[0]] {
            for v in 0..shape[others[1]] {
                let base = u * stride[others[0]] + v * stride[others[1]];
                let mut at = [0i32; 3];
                (at[others[0]], at[others[1]]) = (u as i32, v as i32);
                line(&mut feature, base, stride[axis], shape[axis], axis, at, &mut f, &mut g);
            }
        }
    }
    feature
}

fn line(feature: &mut [[i32; 3]], base: usize, stride: usize, len: usize, axis: usize, at: [i32; 3], f: &mut [[i32; 3]],
        g: &mut [usize]) {
    let off = |p: [i32; 3]| -> f64 {
        (0..3).filter(|&k| k != axis).map(|k| ((p[k] - at[k]) as f64).powi(2)).sum()
    };
    let mut kept = 0usize;
    for i in 0..len {
        f[i] = feature[base + i * stride];
        if f[i][0] < 0 {
            continue;
        }
        let (fd, wr) = (f[i][axis] as f64, off(f[i]));
        while kept >= 2 {
            let (one, two) = (f[g[kept - 1]], f[g[kept - 2]]);
            let (a, b) = ((one[axis] - two[axis]) as f64, fd - one[axis] as f64);
            let c = a + b;
            if c * off(one) - b * off(two) - a * wr - a * b * c <= 0.0 {
                break;
            }
            kept -= 1;
        }
        g[kept] = i;
        kept += 1;
    }
    if kept == 0 {
        return;
    }
    let mut l = 0;
    for i in 0..len {
        let away = |l: usize| off(f[g[l]]) + ((f[g[l]][axis] - i as i32) as f64).powi(2);
        let mut own = away(l);
        while l + 1 < kept {
            let next = away(l + 1);
            if own <= next {
                break;
            }
            own = next;
            l += 1;
        }
        feature[base + i * stride] = f[g[l]];
    }
}
