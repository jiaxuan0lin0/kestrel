"""The way tables' solve: the detour excess E of a ball of radius ``clear`` round one object to a place centre c0, on a
3 mm grid (the training tables' builder, logs/analysis/way_resolution_20261125/builder_src/wayfield2.py, Claude 11-22,
with the object's signed distance signed by the generalized winding number: P3-B 12-19, evb_wn/wayfield2_wn.py, here
unchanged but for the parts the table builder does not use).

nodes   every free grid cell centre and, for every cell within one cell of the clearance surface, its surface node: the
        centre projected onto {signed distance = clearance + 0.3 mm} with the mesh's own distance. A way bends only at
        surface nodes (or goes straight to c0).
values  W(node) = min over bend candidates a in sight of the node of W(a) + |node - a|; W = |node - c0| in sight of c0.
        Candidates are handed on between grid neighbours in the order of the grid Dijkstra distance, then twice more in
        that order.
sight   the grid's own signed distance (trilinear) never below clearance - 0.7 mm on the segment, sampled every 1.5 mm.
The signed distance: the closest point's distance (``far`` beyond it), signed by the winding number (accuracy 2, inside
above 0.5, its closest-point reach 1 km), not by the first face one fixed ray hits (that ray can slip through an edge
of the near face: sem_Plate_6372c4d2 s0.20 read 9 cells up to 108 mm outside as inside).
CPU (Warp on the CPU device).
"""

import numpy as np
import warp as wp
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

VOX, TOL, LIFT, UNIT = 0.003, 0.0007, 0.0003, 1.0e-4
NB = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])


@wp.func
def sdf_at(sd: wp.array3d(dtype=float), lo: wp.vec3, inv: float, p: wp.vec3):
    g = (p - lo) * inv
    x = wp.clamp(g[0], 0.0, float(sd.shape[0] - 1) - 1.0e-4)
    y = wp.clamp(g[1], 0.0, float(sd.shape[1] - 1) - 1.0e-4)
    z = wp.clamp(g[2], 0.0, float(sd.shape[2] - 1) - 1.0e-4)
    i = int(x)
    j = int(y)
    k = int(z)
    tx = x - float(i)
    ty = y - float(j)
    tz = z - float(k)
    c00 = sd[i, j, k] * (1.0 - tz) + sd[i, j, k + 1] * tz
    c01 = sd[i, j + 1, k] * (1.0 - tz) + sd[i, j + 1, k + 1] * tz
    c10 = sd[i + 1, j, k] * (1.0 - tz) + sd[i + 1, j, k + 1] * tz
    c11 = sd[i + 1, j + 1, k] * (1.0 - tz) + sd[i + 1, j + 1, k + 1] * tz
    return (c00 * (1.0 - ty) + c01 * ty) * (1.0 - tx) + (c10 * (1.0 - ty) + c11 * ty) * tx


@wp.func
def sight(sd: wp.array3d(dtype=float), lo: wp.vec3, inv: float, a: wp.vec3, b: wp.vec3, thr: float):
    d = b - a
    n = int(wp.length(d) / 0.0015)
    if n < 2:
        n = 2
    ok = int(1)
    for s in range(n + 1):
        if sdf_at(sd, lo, inv, a + d * (float(s) / float(n))) < thr:
            ok = 0
            break
    return ok


@wp.func
def offer(a: int, x: wp.vec3, best: float, c0: wp.vec3, pos_s: wp.array(dtype=wp.vec3), ws: wp.array(dtype=float),
          sd: wp.array3d(dtype=float), lo: wp.vec3, inv: float, thr: float):
    """The length through bend candidate a (-1: straight to c0) when it beats `best` and is in sight, else `best`."""
    pa = c0
    wa = float(0.0)
    if a >= 0:
        pa = pos_s[a]
        wa = ws[a]
    cand = wa + wp.length(x - pa)
    out = best
    if cand < best - 1.0e-6:
        if sight(sd, lo, inv, pa, x, thr) == 1:
            out = cand
    return out


@wp.kernel
def sweep(order: wp.array(dtype=int), nb: wp.array2d(dtype=int), pos_c: wp.array(dtype=wp.vec3), pos_s: wp.array(dtype=wp.vec3),
          has_s: wp.array(dtype=int), c0: wp.vec3, sd: wp.array3d(dtype=float), lo: wp.vec3, inv: float, thr: float,
          wc: wp.array(dtype=float), ws: wp.array(dtype=float), ac: wp.array(dtype=int), an: wp.array(dtype=int)):
    """One ordered pass (a single thread walks the cells in the order given): every cell's surface node, then its centre,
    takes the best bend candidate in sight among its grid neighbours' surface nodes and anchors."""
    for q in range(order.shape[0]):
        i = order[q]
        for part in range(2):
            if part == 0 and has_s[i] == 0:
                continue
            x = pos_c[i]
            best = wc[i]
            anc = ac[i]
            if part == 0:
                x = pos_s[i]
                best = ws[i]
                anc = an[i]
            r0 = int(-9)
            r1 = int(-9)
            r2 = int(-9)
            r3 = int(-9)
            for m in range(27):
                n = i
                if m < 26:
                    n = nb[i, m]
                if n < 0:
                    continue
                for kind in range(3):
                    a = int(-9)
                    if kind == 0:
                        if has_s[n] == 1 and not (part == 0 and n == i):
                            a = n
                    if kind == 1:
                        if has_s[n] == 1:
                            a = an[n]
                    if kind == 2:
                        a = ac[n]
                    if a < -1 or a == anc or a == r0 or a == r1 or a == r2 or a == r3:
                        continue
                    if part == 0 and a == i:
                        continue
                    new = offer(a, x, best, c0, pos_s, ws, sd, lo, inv, thr)
                    if new < best:
                        best = new
                        anc = a
                    else:
                        r3 = r2
                        r2 = r1
                        r1 = r0
                        r0 = a
            if part == 0:
                ws[i] = best
                an[i] = anc
            else:
                wc[i] = best
                ac[i] = anc


@wp.kernel
def _sdf(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), far: float, out: wp.array(dtype=float)):
    i = wp.tid()
    p = pts[i]
    q = wp.mesh_query_point_no_sign(mesh, p, far)
    d = float(far)
    if q.result:
        d = wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v))
    w = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0e3, 2.0, 0.5)
    out[i] = d * w.sign


def mesh_sdf(mesh, pts, far: float = 0.5):
    """Signed distance (float32 points, float64 result; negative inside) of a ``wmesh``; the grid's ``far`` 0.5, the
    place centres' 0.2 (free_point)."""
    pts = np.atleast_2d(np.asarray(pts, np.float32))
    out = wp.zeros(len(pts), dtype=float, device="cpu")
    wp.launch(_sdf, dim=len(pts), inputs=[mesh.id, wp.array(pts, dtype=wp.vec3, device="cpu"), float(far), out],
              device="cpu")
    return out.numpy().astype(np.float64)


class Grid:
    """The free-space grid of one object at one clearance, with the surface nodes (shared by every place on the object)."""

    def __init__(self, mesh, v, clear, margin=0.055):
        self.mesh, self.clear = mesh, float(clear)
        self.lo = v.min(0) - margin
        self.shape = np.ceil((v.max(0) + margin - self.lo) / VOX).astype(int) + 1
        g = np.stack(np.meshgrid(*[np.arange(n) for n in self.shape], indexing="ij"), -1).reshape(-1, 3)
        self.sd = mesh_sdf(mesh, self.lo + g * VOX).reshape(self.shape).astype(np.float32)
        free = self.sd >= clear
        self.idx = -np.ones(self.shape, np.int32)
        self.idx[free] = np.arange(int(free.sum()), dtype=np.int32)
        self.cells = g[free.reshape(-1)]
        n = len(self.cells)
        self.pos_c = self.lo + self.cells * VOX
        nb = -np.ones((n, 26), np.int32)
        rows, cols, w = [], [], []
        for m, d in enumerate(NB):
            q = self.cells + d
            ok = ((q >= 0) & (q < self.shape)).all(1)
            j = np.full(n, -1, np.int32)
            j[ok] = self.idx[tuple(q[ok].T)]
            nb[:, m] = j
            keep = j >= 0
            rows.append(np.flatnonzero(keep)); cols.append(j[keep]); w.append(np.full(int(keep.sum()), VOX * np.linalg.norm(d)))
        self.graph = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
        self.nb = nb
        # surface nodes: cells within one cell of the clearance surface, projected onto it with the mesh's distance
        sdc = self.sd[tuple(self.cells.T)].astype(np.float64)
        near = np.flatnonzero(sdc < clear + VOX)
        p = self.pos_c[near].copy()
        e = 0.0005
        for _ in range(3):
            s = mesh_sdf(mesh, p)
            grad = np.stack([mesh_sdf(mesh, p + d) - mesh_sdf(mesh, p - d) for d in (np.array([e, 0, 0]), np.array([0, e, 0]), np.array([0, 0, e]))], 1)
            grad /= np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-9)
            p = p - (s - clear - LIFT)[:, None] * grad
        good = (np.abs(mesh_sdf(mesh, p) - clear - LIFT) < 0.0003) & (np.linalg.norm(p - self.pos_c[near], axis=1) < 2.5 * VOX)
        self.has_s = np.zeros(n, np.int32)
        self.has_s[near[good]] = 1
        self.pos_s = self.pos_c.copy()
        self.pos_s[near[good]] = p[good]

    def node(self, p):
        g = np.clip(np.round((p - self.lo) / VOX).astype(int), 0, self.shape - 1)
        if self.idx[tuple(g)] >= 0:
            return int(self.idx[tuple(g)])
        return int(np.argmin(np.linalg.norm(self.pos_c - p, axis=1)))

    def solve(self, c0, passes=3):
        """(E dense (grid shape) m, W at the cell centres, W at the surface nodes) for the place centre c0."""
        c0 = np.asarray(c0, float)
        n = len(self.cells)
        dist = dijkstra(self.graph, indices=self.node(c0), directed=False)
        reach = np.isfinite(dist)
        order = np.argsort(dist)
        order = order[reach[order]].astype(np.int32)
        wc, ws = np.full(n, 1.0e9), np.full(n, 1.0e9)
        ac, an = np.full(n, -2, np.int32), np.full(n, -2, np.int32)
        # Only the cell that holds c0 starts with "straight to c0" (anchor -1); every other cell in sight of c0 receives that
        # candidate from a neighbour nearer to c0 during the sweep. (Until 11-22 the sight of EVERY cell from c0 was tested
        # up front: 2.5 of the 3.5 s of a field, same result.)
        j0 = self.node(c0)
        wc[j0], ac[j0] = np.linalg.norm(self.pos_c[j0] - c0), -1
        dev = "cpu"
        arr = lambda a, t: wp.array(a, dtype=t, device=dev)
        wcw, wsw, acw, anw = arr(wc.astype(np.float32), float), arr(ws.astype(np.float32), float), arr(ac, int), arr(an, int)
        inputs = [arr(order, int), arr(self.nb, int), arr(self.pos_c.astype(np.float32), wp.vec3), arr(self.pos_s.astype(np.float32), wp.vec3), arr(self.has_s, int),
                  wp.vec3(*[float(x) for x in c0]), arr(self.sd, float), wp.vec3(*[float(x) for x in self.lo]), 1.0 / VOX, float(self.clear - TOL), wcw, wsw, acw, anw]
        for _ in range(passes):
            wp.launch(sweep, dim=1, inputs=inputs, device=dev)
        wc = wcw.numpy().astype(np.float64)
        straight = np.linalg.norm(self.pos_c - c0, axis=1)
        e = np.maximum(wc - straight, 0.0)
        bad = wc > 1.0e8
        e[bad] = e[~bad].max() if (~bad).any() else 0.0
        dense = np.zeros(self.shape, np.float32)
        free = self.idx >= 0
        dense[free] = e[self.idx[free]]
        dense = dense[tuple(distance_transform_edt(~free, return_distances=False, return_indices=True))]
        return dense, wc, wsw.numpy().astype(np.float64), acw.numpy() == -1


def wmesh(v, f):
    """The Warp mesh ``mesh_sdf`` reads (with the winding-number data its sign needs)."""
    return wp.Mesh(points=wp.array(np.asarray(v, np.float32), dtype=wp.vec3, device="cpu"),
                   indices=wp.array(np.asarray(f, np.int32).flatten(), dtype=int, device="cpu"),
                   support_winding_number=True)


def free_point(mesh, c, clear: float) -> np.ndarray:
    """A place centre closer than ``clear`` + 0.5 mm to the object moved out along the distance gradient (central
    differences of 1 mm, ``far`` 0.2), at most six steps (detour104.free_point)."""
    c = np.asarray(c, np.float64)
    for _ in range(6):
        s = mesh_sdf(mesh, c, far=0.2)[0]
        if s >= clear + 0.0005:
            break
        e = 0.001
        g = np.array([mesh_sdf(mesh, c + d, far=0.2)[0] - mesh_sdf(mesh, c - d, far=0.2)[0]
                      for d in (np.array([e, 0, 0]), np.array([0, e, 0]), np.array([0, 0, e]))])
        ng = np.linalg.norm(g)
        if ng < 1e-9:
            break
        c = c + (clear + 0.001 - s) * g / ng
    return c
