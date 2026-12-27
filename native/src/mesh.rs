//! A triangle mesh in a bounding volume hierarchy: closest distance, and inside / outside by the generalized winding
//! number (it stays right where a single ray slips through an edge).
use std::collections::HashMap;

pub type V3 = [f32; 3];

#[inline(always)]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline(always)]
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline(always)]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline(always)]
pub fn norm(a: V3) -> f32 {
    dot(a, a).sqrt()
}

/// A subtree counts as one dipole from this many of its radii on.
const DIPOLE_DISTANCE: f32 = 3.0;
const LEAF: usize = 4;

struct Node {
    lo: V3,
    hi: V3,
    /// A leaf's first triangle, or the first of the two children.
    first: u32,
    /// The triangles of a leaf; 0: not a leaf.
    count: u32,
    /// Sum of the triangles' area vectors, their area-weighted centre, and the reach of the triangles around it.
    area: V3,
    centre: V3,
    reach: f32,
}

pub struct Mesh {
    nodes: Vec<Node>,
    triangles: Vec<[V3; 3]>,
    /// Every edge joins two triangles that run through it in opposite directions: the winding number is then constant
    /// between two points that no surface separates.
    closed: bool,
}

impl Mesh {
    pub fn new(vertices: &[V3], faces: &[[i32; 3]]) -> Mesh {
        let mut edges: HashMap<(i32, i32), i32> = HashMap::new();
        for f in faces {
            for k in 0..3 {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
        let closed = edges.values().all(|&n| n == 0);
        let mut triangles: Vec<[V3; 3]> = faces.iter().map(|f| f.map(|i| vertices[i as usize])).collect();
        let mut nodes = Vec::with_capacity(2 * triangles.len() / LEAF + 2);
        let blank = || Node { lo: [0.0; 3], hi: [0.0; 3], first: 0, count: 0, area: [0.0; 3], centre: [0.0; 3], reach: 0.0 };
        nodes.push(blank());
        let mut open = vec![(0usize, 0usize, triangles.len())];
        while let Some((at, start, end)) = open.pop() {
            let own = &mut triangles[start..end];
            let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
            let (mut area, mut centre, mut total) = ([0.0f64; 3], [0.0f64; 3], 0.0f64);
            for t in own.iter() {
                let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
                let size = 0.5 * norm(n) as f64;
                total += size;
                for k in 0..3 {
                    area[k] += 0.5 * n[k] as f64;
                    centre[k] += size * (t[0][k] as f64 + t[1][k] as f64 + t[2][k] as f64) / 3.0;
                    for p in t {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
            }
            let centre: V3 = std::array::from_fn(|k| if total > 0.0 { (centre[k] / total) as f32 } else { 0.5 * (lo[k] + hi[k]) });
            let reach = own.iter().flatten().map(|&p| norm(sub(p, centre))).fold(0.0, f32::max);
            let mut node = Node { lo, hi, first: start as u32, count: own.len() as u32, area: area.map(|x| x as f32), centre, reach };
            if own.len() > LEAF {
                let axis = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).unwrap();
                let half = own.len() / 2;
                own.select_nth_unstable_by(half, |s, t| {
                    (s[0][axis] + s[1][axis] + s[2][axis]).total_cmp(&(t[0][axis] + t[1][axis] + t[2][axis]))
                });
                (node.first, node.count) = (nodes.len() as u32, 0);
                open.push((nodes.len(), start, start + half));
                open.push((nodes.len() + 1, start + half, end));
                nodes.push(blank());
                nodes.push(blank());
            }
            nodes[at] = node;
        }
        Mesh { nodes, triangles, closed }
    }

    /// The distance to the nearest triangle, or ``limit`` where none is nearer.
    pub fn distance(&self, p: V3, limit: f32) -> f32 {
        let gap = |n: &Node| {
            let mut s = 0.0;
            for k in 0..3 {
                let d = (n.lo[k] - p[k]).max(p[k] - n.hi[k]).max(0.0);
                s += d * d;
            }
            s
        };
        let mut best = limit * limit;
        let mut found = false;
        let mut stack = [(0u32, 0.0f32); 64];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let (at, near) = stack[top];
            if near >= best {
                continue;
            }
            let node = &self.nodes[at as usize];
            if node.count > 0 {
                for t in &self.triangles[node.first as usize..(node.first + node.count) as usize] {
                    let d = triangle_distance2(p, t);
                    if d < best {
                        (best, found) = (d, true);
                    }
                }
                continue;
            }
            let (l, r) = (node.first, node.first + 1);
            let (dl, dr) = (gap(&self.nodes[l as usize]), gap(&self.nodes[r as usize]));
            let order = if dl < dr { [(r, dr), (l, dl)] } else { [(l, dl), (r, dr)] };
            for child in order {
                if child.1 < best {
                    stack[top] = child;
                    top += 1;
                }
            }
        }
        if found { best.sqrt() } else { limit }
    }

    pub fn inside(&self, p: V3) -> bool {
        let mut angle = 0.0f64;
        let mut stack = [0u32; 64];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let node = &self.nodes[stack[top] as usize];
            let d = sub(node.centre, p);
            let far = norm(d);
            if far > DIPOLE_DISTANCE * node.reach {
                angle += (dot(node.area, d) / (far * far * far)) as f64;
            } else if node.count > 0 {
                for t in &self.triangles[node.first as usize..(node.first + node.count) as usize] {
                    angle += solid_angle(p, t) as f64;
                }
            } else {
                stack[top] = node.first;
                stack[top + 1] = node.first + 1;
                top += 2;
            }
        }
        angle > 0.5 * 4.0 * std::f64::consts::PI
    }

    /// The signed distance (negative inside); ``limit`` in size where the surface is farther than that.
    pub fn signed(&self, p: V3, limit: f32) -> f32 {
        let d = self.distance(p, limit);
        if self.inside(p) { -d } else { d }
    }

    /// The signed distance at points in a row, each at most ``step`` from the one before.
    pub fn signed_row(&self, points: impl Iterator<Item = V3>, step: f32, limit: f32, out: &mut [f32]) {
        let mut last: Option<f32> = None;
        for (p, o) in points.zip(out) {
            let d = match last {
                Some(s) => {
                    let bound = (s.abs() + step) * 1.0001 + 1e-6;
                    if bound < limit { self.distance(p, bound) } else { self.distance(p, limit) }
                }
                None => self.distance(p, limit),
            };
            let inside = match last {
                Some(s) if self.closed && s.abs() > 1.001 * step => s < 0.0,
                _ => self.inside(p),
            };
            *o = if inside { -d } else { d };
            last = Some(*o);
        }
    }
}

/// The squared distance from a point to a triangle (Ericson, Real-Time Collision Detection, 5.1.5).
#[inline]
fn triangle_distance2(p: V3, t: &[V3; 3]) -> f32 {
    let [a, b, c] = *t;
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    let to = |q: V3| {
        let d = sub(p, q);
        dot(d, d)
    };
    let along = |s: V3, d: V3, x: f32| [s[0] + d[0] * x, s[1] + d[1] * x, s[2] + d[2] * x];
    if d1 <= 0.0 && d2 <= 0.0 {
        return to(a);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return to(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return to(along(a, ab, d1 / (d1 - d3)));
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return to(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return to(along(a, ac, d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return to(along(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let sum = 1.0 / (va + vb + vc);
    to(along(along(a, ab, vb * sum), ac, vc * sum))
}

/// The solid angle of a triangle seen from a point, positive from inside of an outward-facing surface.
#[inline]
fn solid_angle(p: V3, t: &[V3; 3]) -> f32 {
    let [a, b, c] = t.map(|v| sub(v, p));
    let (la, lb, lc) = (norm(a), norm(b), norm(c));
    2.0 * dot(a, cross(b, c)).atan2(la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb)
}
