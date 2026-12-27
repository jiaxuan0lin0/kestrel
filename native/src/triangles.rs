//! Closest points on triangles in double precision.
type P3 = [f64; 3];

fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: P3, b: P3) -> P3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The distance from ``p`` to a triangle and its closest point: the projection onto the plane where it falls inside the
/// triangle, else the nearest point of the edges (the first of equal ones).
pub fn closest(p: P3, [a, b, c]: [P3; 3]) -> (f64, P3) {
    let (ab, ac) = (sub(b, a), sub(c, a));
    let normal = cross(ab, ac);
    let height = dot(sub(p, a), normal) / dot(normal, normal);
    let plane: P3 = std::array::from_fn(|k| p[k] - height * normal[k]);
    let v = sub(plane, a);
    let (aa, bb, cc) = (dot(ab, ab), dot(ab, ac), dot(ac, ac));
    let (ad, cd) = (dot(v, ab), dot(v, ac));
    let den = aa * cc - bb * bb;
    let (u, w) = ((cc * ad - bb * cd) / den, (aa * cd - bb * ad) / den);
    let away = |q: P3| dot(sub(p, q), sub(p, q));
    let mut best = if u >= 0.0 && w >= 0.0 && u + w <= 1.0 { (away(plane), plane) } else { (f64::INFINITY, plane) };
    for (start, end) in [(a, b), (b, c), (c, a)] {
        let edge = sub(end, start);
        let t = (dot(sub(p, start), edge) / dot(edge, edge)).clamp(0.0, 1.0);
        let q: P3 = std::array::from_fn(|k| start[k] + t * edge[k]);
        let d = away(q);
        if d < best.0 {
            best = (d, q);
        }
    }
    (best.0.sqrt(), best.1)
}
