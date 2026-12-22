"""Sculpting engine of the helmets: signed distance fields -> dense mesh -> light mesh + baked normal, occlusion and colour maps.

A helmet is a set of parts. Every part is a function f(p) on points (n, 3) in millimetres (game axes, p[:, 2] >= 0: only the right half is modelled), negative inside.
Creases, recesses and openings are smooth maxima with small radii, so edges are as sharp or as round as real moulded ones. `dense` meshes the field on a
1 mm grid, `light` reduces it to few triangles (quadric error), `Bake` unwraps the painted parts into one atlas and reads normals, occlusion and paint
from the dense mesh. Needs numba, scikit-image, embreex and xatlas (pip) besides bpy.
"""
import math, os
os.environ.setdefault('NUMBA_NUM_THREADS', '2')
import numba as nb
import numpy as np
from gear_head_geo import RAD, Mesh, interp, round_poly, sell, smax, smin, sstep, unit  # noqa: F401


# ------------------------------------------------------------------------------------------------------------------ 2D shapes
@nb.njit(parallel=True, fastmath=True, cache=True)
def _psd(P, Q, closed):
    n, m = len(P), len(Q); out = np.empty(n)
    for i in nb.prange(n):
        x, y = P[i, 0], P[i, 1]; best = 1e18; ins = False
        for j in range(m if closed else m - 1):
            k = j + 1 if j + 1 < m else 0; ax, ay, bx, by = Q[j, 0], Q[j, 1], Q[k, 0], Q[k, 1]; ex, ey = bx - ax, by - ay; wx, wy = x - ax, y - ay
            t = (wx * ex + wy * ey) / (ex * ex + ey * ey + 1e-12); t = min(1.0, max(0.0, t)); dx, dy = wx - t * ex, wy - t * ey; d = dx * dx + dy * dy
            if d < best: best = d
            if (ay > y) != (by > y) and x < ax + ex * (y - ay) / (by - ay): ins = not ins
        out[i] = -math.sqrt(best) if ins and closed else math.sqrt(best)
    return out


def psd(P, Q):
    """Signed distance to a closed polygon (corners may carry a radius: (x, y, r)), negative inside."""
    Q = np.asarray(round_poly(Q, 0) if len(Q[0]) > 2 or any(len(q) > 2 for q in Q) else Q, float); return _psd(np.ascontiguousarray(P, float), np.ascontiguousarray(Q), True)


def along(P, C):
    """Open polyline C: (signed distance, positive on the left of its direction; run length 0..1 of the nearest point)."""
    C = np.asarray(C, float); a, b = C[:-1], C[1:]; L = np.r_[0, np.cumsum(np.linalg.norm(b - a, axis=1))]; best = np.full(len(P), 1e9); sg = np.zeros(len(P)); T = np.zeros(len(P))
    for i in range(len(a)):
        e = b[i] - a[i]; w = P - a[i]; t0 = (w @ e) / (e @ e); t = np.clip(t0, 0, 1); d = np.hypot(*(w - t[:, None] * e).T); k = d < best - 1e-9; best = np.where(k, d, best); s = np.sign(e[0] * w[:, 1] - e[1] * w[:, 0]); sg = np.where(k, s, sg); T = np.where(k, (L[i] + t * (L[i + 1] - L[i])) / L[-1], T)
    return best * sg, T


def frame(p, az):
    """Orthographic view from azimuth az (degrees: 0 front, 90 right side, 180 back): (u to the viewer's right mirrored to 'forward', height), depth towards the viewer."""
    c, s = math.cos(az * RAD), math.sin(az * RAD); z = np.abs(p[:, 2]); return np.stack([p[:, 0] * s - z * c, p[:, 1]], 1), p[:, 0] * c + z * s


def ring_sd(x, z, rx, rz, n):
    """2D superellipse, first-order distance."""
    a, b = np.abs(x) / rx, np.abs(z) / rz; s = a ** n + b ** n + 1e-12; g = s ** (1 / n); f = s ** (1 / n - 1); return (g - 1) / (np.hypot(f * a ** (n - 1) / rx, f * b ** (n - 1) / rz) + 1e-9)


def carve(O, sd, depth, m=.35, k=1.2, floor=1.5):
    """Lowers the surface O inside the outline sd by `depth` (number or per point); walls lean by m, edges are rounded by k, the inner corner by `floor`."""
    return smax(O, -smax((sd - m * O) / math.hypot(1, m), -O - depth, floor), k)


def cut(S, O, sd, m=.12, k=1.6):
    """Opening right through the part S; m: how much it narrows per mm below the outer surface O."""
    return smax(S, -(sd - m * O), k)


def cast(F, view, pts, far=260.0):
    """3D points on the surface F seen in a view: 'side' (x, y), 'rear' (z, y), 'front' (z, y), 'top' (x, z)."""
    a = np.asarray(pts, float)[:, :2]; n = len(a); f = np.full(n, far)
    O, D = dict(side=lambda: (np.c_[a, f], [0, 0, -1.]), rear=lambda: (np.c_[-f, a[:, 1], a[:, 0]], [1., 0, 0]), front=lambda: (np.c_[f, a[:, 1], a[:, 0]], [-1., 0, 0]), top=lambda: (np.c_[a[:, 0], f, a[:, 1]], [0, -1., 0]))[view](); D = np.array(D)
    t = np.linspace(0, far, 180); v = np.stack([F(O + D * x) for x in t]) < 0; i = np.argmax(v, 0); i = np.where(v.any(0), i, len(t) - 1); lo, hi = t[np.maximum(i - 1, 0)], t[i]
    for _ in range(20): m = (lo + hi) / 2; s = F(O + D * m[:, None]) < 0; hi = np.where(s, m, hi); lo = np.where(s, lo, m)
    return O + D * hi[:, None]


def view(F, to, frm, pts):
    """Outline drawn in one view of the surface F ('side', 'rear', ...), given back in the frame of azimuth `to` (keeps corner radii)."""
    X = cast(F, frm, pts); q = frame(X, to)[0]; return [(*q[i], *pts[i][2:]) for i in range(len(pts))]


# ------------------------------------------------------------------------------------------------------------------ dense mesh
def dense(f, h=1.0, lo=(-190, -175, 0), hi=(250, 175, 150)):
    """Marching cubes on a narrow band. -> vertices, exact normals, faces. The half ends exactly on z = 0."""
    from skimage.measure import marching_cubes
    b = 6; H = h * b; lo = np.asarray(lo, float); nc = np.ceil((np.asarray(hi) - lo) / H).astype(int); C = np.stack(np.meshgrid(*[np.arange(n) for n in nc], indexing='ij'), -1).reshape(-1, 3); X = lo + (C + .5) * H
    d = np.concatenate([f(X[i:i + 400000]) for i in range(0, len(X), 400000)]); near = np.abs(d) < H * .87 * 1.2 + 1.2; N = nc * b + 1; V = np.repeat(np.repeat(np.repeat(d.reshape(nc).astype(np.float32), b, 0), b, 1), b, 2); V = np.pad(V, ((0, 1),) * 3, mode='edge')
    o = np.stack(np.meshgrid(*[np.arange(b + 1)] * 3, indexing='ij'), -1).reshape(-1, 3); ids = C[near] * b; sx, sy = N[1] * N[2], N[2]; mask = np.zeros(int(np.prod(N)), bool)
    for q in o: j = ids + q; mask[j[:, 0] * sx + j[:, 1] * sy + j[:, 2]] = True
    k = np.nonzero(mask)[0]; J = np.stack([k // sx, (k // sy) % N[1], k % N[2]], 1); P = lo + J * h; W = V.reshape(-1); W[k] = np.concatenate([f(P[i:i + 400000]) for i in range(0, len(P), 400000)])
    P, F, _, _ = marching_cubes(V, 0.0, spacing=(h,) * 3, allow_degenerate=False); P = P + lo; F = F.astype(int)
    G = grad(f, P); g = np.linalg.norm(G, axis=1, keepdims=True); d = f(P)[:, None]; step = np.clip(d / np.maximum(g, .3), -.4 * h, .4 * h); m0 = P[:, 2] < 1e-6; P = P - G / np.maximum(g, 1e-6) * step; P[m0, 2] = 0; P[~m0, 2] = np.maximum(P[~m0, 2], 1e-4); Nn = G / np.maximum(g, 1e-6); Nn[m0, 2] = 0; Nn = unit(Nn)
    a = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    if np.sum(a * Nn[F].mean(1)) < 0: F = F[:, ::-1]
    return P, Nn, F


def grad(f, P, e=.12):
    out = np.empty((len(P), 3))
    for s in range(0, len(P), 400000):
        p = P[s:s + 400000]
        for i, d in enumerate(np.eye(3) * e): out[s:s + 400000, i] = (f(p + d) - f(p - d)) / (2 * e)
    return out


def drop_bits(P, N, F, least=60):
    """Throws away crumbs (connected pieces with few triangles)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.vstack([F[:, :2], F[:, 1:]]); _, l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(P),) * 2), directed=False); c = np.bincount(l[F[:, 0]], minlength=l.max() + 1); k = c[l[F[:, 0]]] >= least; u, inv = np.unique(F[k], return_inverse=True); return P[u], N[u], inv.reshape(-1, 3)


# ------------------------------------------------------------------------------------------------------------------ light mesh
def light(P, F, tris, weight=None):
    """Quadric edge collapse (Blender) down to `tris` triangles; the open border on z = 0 stays there. weight: importance of each vertex, 0..1."""
    import bpy
    me = bpy.data.meshes.new('d'); me.from_pydata(P.tolist(), [], F.tolist()); me.update(); ob = bpy.data.objects.new('d', me); bpy.context.scene.collection.objects.link(ob); md = ob.modifiers.new('d', 'DECIMATE'); md.ratio = tris / len(F); md.use_collapse_triangulate = True
    if weight is not None:
        g = ob.vertex_groups.new(name='w'); w = np.round(np.clip(1 - weight, 0, 1) * 20) / 20
        for v in np.unique(w): g.add(np.nonzero(w == v)[0].tolist(), float(v), 'REPLACE')
        md.vertex_group = 'w'; md.vertex_group_factor = 1.0
    r = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); n, m = len(r.vertices), len(r.polygons); X = np.empty(n * 3, np.float32); r.vertices.foreach_get('co', X); T = np.empty(m * 3, np.int32); r.loops.foreach_get('vertex_index', T); bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    X = X.reshape(-1, 3).astype(float); T = T.reshape(-1, 3).astype(int); e = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, c = np.unique(e, axis=0, return_counts=True); rim = np.unique(u[c == 1]); X[rim[X[rim, 2] < 1.5], 2] = 0; X[:, 2] = np.maximum(X[:, 2], 0)
    a = np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1) / 2; flat = np.all(X[T][:, :, 2] < 1e-6, axis=1); return X, T[(a > 1e-4) & ~flat]


def corner_normals(P, F, angle=48.0):
    """Normals per corner: smooth over edges flatter than `angle`, hard elsewhere. -> (m, 3, 3)"""
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); fn = unit(fn); A = np.empty((len(F), 3))
    for i in range(3): a, b = unit(P[F[:, (i + 1) % 3]] - P[F[:, i]]), unit(P[F[:, (i + 2) % 3]] - P[F[:, i]]); A[:, i] = np.arccos(np.clip(np.sum(a * b, 1), -1, 1))
    edge = {}
    for t, f in enumerate(F):
        for i in range(3): a, b = f[i], f[(i + 1) % 3]; edge.setdefault((min(a, b), max(a, b)), []).append((t, i))
    par = np.arange(len(F) * 3)

    def root(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    c = math.cos(angle * RAD)
    for (a, b), l in edge.items():
        if len(l) != 2 or fn[l[0][0]] @ fn[l[1][0]] < c: continue
        for v in (a, b): x, y = (3 * t + int(np.nonzero(F[t] == v)[0][0]) for t, _ in l); par[root(x)] = root(y)
    r = np.array([root(i) for i in range(len(par))]); S = np.zeros((len(par), 3)); np.add.at(S, r, (fn[:, None] * A[..., None]).reshape(-1, 3)); mid = P[F.ravel(), 2] < 1e-6; M = np.zeros(len(par), bool); M[r[mid]] = True; S[M, 2] = 0; return unit(S[r]).reshape(-1, 3, 3), r.reshape(-1, 3)


# ------------------------------------------------------------------------------------------------------------------ rays
class Rays:
    """Embree scene of triangle soups; `mirror` adds the left half."""
    def __init__(self, parts, mirror=True):
        from embreex import rtcore_scene as rs
        from embreex.mesh_construction import TriangleMesh
        T = [P[F] for P, F in parts]; self.n = sum(len(t) for t in T); T = T + [(t * [1, 1, -1])[:, ::-1] for t in T] if mirror else T; self.tri = np.concatenate(T).astype(np.float32); self.s = rs.EmbreeScene(); self.m = TriangleMesh(self.s, self.tri)

    def hit(self, O, D):
        """-> (triangle or -1, distance, u, v)"""
        r = self.s.run(np.ascontiguousarray(O, np.float32), np.ascontiguousarray(D, np.float32), output=1); return r['primID'], r['tfar'], r['u'], r['v']

    def ao(self, X, N, rays=64, dist=80.0, lift=.6, power=.8):
        """Open share of the sky above each point, near walls count more."""
        k = np.arange(rays) + .5; ph = k * math.pi * (3 - math.sqrt(5)); r = np.sqrt(k / rays); base = np.stack([r * np.cos(ph), r * np.sin(ph), np.sqrt(1 - r * r)], 1); a = np.where(np.abs(N[:, :1]) < .8, [[1., 0, 0]], [[0, 1., 0]]); t = unit(np.cross(N, a)); b = np.cross(N, t); out = np.zeros(len(X)); O = X + N * lift
        for q in base:
            D = t * q[0] + b * q[1] + N * q[2]; i, d, _, _ = self.hit(O, D); out += np.where((i >= 0) & (d < dist), 1 - (np.clip(d, 0, dist) / dist) ** power, 0)
        return 1 - out / rays


# ------------------------------------------------------------------------------------------------------------------ atlas
def raster(uv, F, size):
    """Which triangle covers each texel. -> triangle index (-1 none), barycentric weights"""
    return _raster(np.ascontiguousarray(uv * size), np.ascontiguousarray(F).astype(np.int64), size)


@nb.njit(cache=True)
def _raster(Q, F, n):
    T = np.full((n, n), -1, np.int32); B = np.zeros((n, n, 3), np.float32)
    for t in range(len(F)):
        a, b, c = Q[F[t, 0]], Q[F[t, 1]], Q[F[t, 2]]; d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(d) < 1e-9: continue
        x0, x1 = int(max(0, min(a[0], b[0], c[0]) - 1)), int(min(n - 1, max(a[0], b[0], c[0]) + 1)); y0, y1 = int(max(0, min(a[1], b[1], c[1]) - 1)), int(min(n - 1, max(a[1], b[1], c[1]) + 1))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + .5, y + .5; v = ((px - a[0]) * (c[1] - a[1]) - (py - a[1]) * (c[0] - a[0])) / d; w = ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])) / d; u = 1 - v - w
                if u >= -1e-4 and v >= -1e-4 and w >= -1e-4: T[y, x] = t; B[y, x, 0] = u; B[y, x, 1] = v; B[y, x, 2] = w
    return T, B


def unwrap(P, F, CN, size=1024, pad=5, scale=None):
    """Charts and packing (xatlas); hard edges become seams. -> positions, normals, uv, faces, texels per mm"""
    import xatlas
    V = np.concatenate([P[F].reshape(-1, 3), CN.reshape(-1, 3)], 1); _, first, inv = np.unique(np.round(V * [1e3] * 3 + [0] * 3 if False else np.c_[V[:, :3] * 1e3, V[:, 3:] * 200]).astype(np.int64), axis=0, return_index=True, return_inverse=True); V = V[first]; G = inv.reshape(-1, 3)
    A = xatlas.Atlas(); X = V[:, :3] if scale is None else V[:, :3]; A.add_mesh(X.astype(np.float32), G.astype(np.uint32), V[:, 3:].astype(np.float32)); co = xatlas.ChartOptions(); co.normal_seam_weight = 2000.0; co.normal_deviation_weight = 1.2; co.roundness_weight = .02; co.straightness_weight = 4.0; co.max_iterations = 4; co.max_cost = 3.2
    po = xatlas.PackOptions(); po.padding = pad; po.bilinear = True; po.rotate_charts = True; po.bruteForce = False; lo, hi = .6, 6.0; best = None
    for _ in range(9):                                      # largest scale that still fits one square page
        m = (lo + hi) / 2; po.texels_per_unit = m; po.resolution = size; A.generate(co, po) if best is None and _ == 0 else A.generate(co, po)
        if A.atlas_count == 1 and A.width <= size and A.height <= size: best = m; lo = m; r = A.get_mesh(0)[0:3], (A.width, A.height)
        else: hi = m
        if hi - lo < .04: break
    (vm, idx, uv), wh = r; uv = uv * np.array(wh) / size; return V[vm, :3], V[vm, 3:], uv, idx.astype(int), best


def spread(a, keep, n=6):
    """Bleeds texels into the empty gaps between the charts."""
    from scipy import ndimage as nd
    i = nd.distance_transform_edt(~keep, return_distances=False, return_indices=True); return a[tuple(i)]


class Bake:
    """Light mesh with an atlas on one side, dense mesh on the other: every texel knows its point, normal and part on the dense surface."""
    def __init__(self, P, F, CN, hi, size=1024, reach=6.0):
        """hi: [(P, N, F)] dense parts in one list."""
        self.P, self.N, self.uv, self.F, self.k = unwrap(P, F, CN, size); self.size = size; n = size; T, B = raster(self.uv, self.F, n); self.on = T >= 0; j, i = np.nonzero(self.on); t, b = T[j, i], B[j, i].astype(float); self.ji = j, i
        f = self.F[t]; X = np.einsum('ni,nij->nj', b, self.P[f]); M = unit(np.einsum('ni,nij->nj', b, self.N[f])); self.Xl, self.Nl = X, M
        Ph = np.concatenate([p for p, _, _ in hi]); Nh = np.concatenate([q for _, q, _ in hi]); o = np.cumsum([0] + [len(p) for p, _, _ in hi]); Fh = np.concatenate([g + o[k] for k, (_, _, g) in enumerate(hi)]); part = np.concatenate([np.full(len(g), k) for k, (_, _, g) in enumerate(hi)]); R = Rays([(Ph, Fh)], False)
        best = np.full(len(X), 1e9); ti = np.full(len(X), -1); bu, bv = np.zeros(len(X)), np.zeros(len(X)); FN = unit(np.cross(Ph[Fh[:, 1]] - Ph[Fh[:, 0]], Ph[Fh[:, 2]] - Ph[Fh[:, 0]])).astype(np.float32)
        for s, e in ((1, .0), (-1, .0)):                   # outwards and inwards along the smooth normal
            q, d, u, v = R.hit(X - M * .02 * s, M * s); ok = (q >= 0) & (d < reach) & (d < best); ok &= np.sum(FN[np.maximum(q, 0)] * M, 1) > .1; best = np.where(ok, d, best); ti = np.where(ok, q, ti); bu = np.where(ok, u, bu); bv = np.where(ok, v, bv)
        miss = ti < 0
        if miss.any():
            from scipy.spatial import cKDTree
            _, v = cKDTree(Ph).query(X[miss]); fv = np.zeros(len(Ph), int); fv[Fh.ravel()] = np.repeat(np.arange(len(Fh)), 3); ti[miss] = fv[v]; Xm, Nm = Ph[v], Nh[v]
        g = Fh[ti]; w = np.stack([1 - bu - bv, bu, bv], 1); self.X = np.einsum('ni,nij->nj', w, Ph[g]); self.Nh = unit(np.einsum('ni,nij->nj', w, Nh[g]))
        if miss.any(): self.X[miss], self.Nh[miss] = Xm, Nm
        self.part = part[ti]; self.missed = float(miss.mean())
        # tangent frame as the shader derives it: from the uv gradients of the light mesh
        e1, e2 = self.P[f[:, 1]] - self.P[f[:, 0]], self.P[f[:, 2]] - self.P[f[:, 0]]; d1, d2 = self.uv[f[:, 1]] - self.uv[f[:, 0]], self.uv[f[:, 2]] - self.uv[f[:, 0]]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; det = np.where(np.abs(det) < 1e-12, 1e-12, det)[:, None]
        Tx = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det; Bx = (e2 * d1[:, :1] - e1 * d2[:, :1]) / det
        # three.js: T and B are taken in the plane across N, scaled by the longer of the two
        q0, q1 = Tx - M * np.sum(Tx * M, 1, keepdims=True), Bx - M * np.sum(Bx * M, 1, keepdims=True); s = np.maximum(np.linalg.norm(q0, axis=1), np.linalg.norm(q1, axis=1))[:, None]; self.Tn, self.Bn = unit(q0), unit(q1)

    def image(self, v, soft=0.0):
        """Per-texel values -> image with bled borders."""
        a = np.zeros((self.size, self.size) + np.shape(v)[1:], np.float32); a[self.ji] = v; return spread(a, self.on)

    def normal(self, N):
        """World normals -> tangent-space map (glTF convention: green up = -v)."""
        A = np.stack([self.Tn, -self.Bn, self.Nl], -1); q = np.linalg.solve(A + np.eye(3) * 1e-9, N[..., None])[..., 0]; q[:, 2] = np.maximum(q[:, 2], .06); q = unit(q); return self.image(q * .5 + .5)


def bump(h, X, N, e=.25):
    """Tilts the normals N by a height function h(points) in mm (grooves, weave, grain that need no geometry)."""
    a = np.where(np.abs(N[:, :1]) < .8, [[1., 0, 0]], [[0, 1., 0]]); t = unit(np.cross(N, a)); b = np.cross(N, t); return unit(N - t * ((h(X + t * e) - h(X - t * e)) / (2 * e))[:, None] - b * ((h(X + b * e) - h(X - b * e)) / (2 * e))[:, None])


# ------------------------------------------------------------------------------------------------------------------ preview
def studio(parts, out, size=(700, 700), az=90.0, el=0.0, D=1100.0, at=(28., -26, 0), scale=1.566, bg=(1, 1, 1), rays=24, env=1.0):
    """Quick product picture. parts: [(P, N, F, colour, gloss)] right halves. scale: px per mm at the target. az: 90 = right side, 180 = back."""
    from PIL import Image
    w, h = size; T = [(np.vstack([P, P * [1, 1, -1]]), np.vstack([N, N * [1, 1, -1]]), np.vstack([F, F[:, ::-1] + len(P)])) for P, N, F, *_ in parts]; o = np.cumsum([0] + [len(t[0]) for t in T]); P = np.concatenate([t[0] for t in T]); N = np.concatenate([t[1] for t in T]); F = np.concatenate([t[2] + o[i] for i, t in enumerate(T)]); pid = np.concatenate([np.full(len(t[2]), i) for i, t in enumerate(T)])
    R = Rays([(P, F)], False); a, e = az * RAD, el * RAD; d = np.array([math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)]); right = unit(np.cross([0, 1., 0], d)); up = np.cross(d, right); at = np.asarray(at, float); eye = at + d * D
    y, x = np.mgrid[0:h, 0:w]; q = at + ((x.ravel() + .5 - w / 2) / scale)[:, None] * right - ((y.ravel() + .5 - h / 2) / scale)[:, None] * up; V = unit(q - eye); i, t, u, v = R.hit(np.broadcast_to(eye, V.shape).copy(), V); k = i >= 0; i, u, v, V = i[k], u[k], v[k], V[k]; g = F[i]; W = np.stack([1 - u - v, u, v], 1); X = np.einsum('ni,nij->nj', W, P[g]); M = unit(np.einsum('ni,nij->nj', W, N[g])); col = np.array([p[3] for p in parts])[pid[i]]; gl = np.array([p[4] for p in parts])[pid[i]]

    def sky(D):                                             # white cyclorama with a big soft box above and a darker floor
        y_ = D[:, 1]; s = .30 + .70 * sstep(-.7, .6, y_); box = sstep(.55, .75, y_ * .9 + .25 * D @ (right * -.6 + d * .3)); return s * (.62 + .1 * (D @ right)) + .62 * box
    kk = np.arange(rays) + .5; ph = kk * math.pi * (3 - math.sqrt(5)); r = np.sqrt(kk / rays); base = np.stack([r * np.cos(ph), r * np.sin(ph), np.sqrt(1 - r * r)], 1); ax = np.where(np.abs(M[:, :1]) < .8, [[1., 0, 0]], [[0, 1., 0]]); t1 = unit(np.cross(M, ax)); t2 = np.cross(M, t1); E = np.zeros(len(X)); O = X + M * .5; jit = np.random.default_rng(1).uniform(0, 6.283, len(X)); cj, sj = np.cos(jit), np.sin(jit); T1, T2 = t1 * cj[:, None] + t2 * sj[:, None], t2 * cj[:, None] - t1 * sj[:, None]
    for b in base: Dd = T1 * b[0] + T2 * b[1] + M * b[2]; q_, dd, _, _ = R.hit(O, Dd); E += np.where(q_ < 0, sky(Dd), .28 * np.clip(dd / 90, 0, 1))
    E /= rays; Rf = V - 2 * np.sum(V * M, 1, keepdims=True) * M; q_, _, _, _ = R.hit(O, Rf); fr = .04 + .96 * (1 - np.clip(-np.sum(V * M, 1), 0, 1)) ** 5; c = col * (E * 1.02)[:, None] * env + (gl * fr * np.where(q_ < 0, sky(Rf) * 1.1, .05))[:, None]
    im = np.ones((h * w, 3)) * bg; im[k] = np.clip(c, 0, 1.0) ** (1 / 1.0); im = im.reshape(h, w, 3); im = np.where(im <= .0031308, im * 12.92, 1.055 * np.clip(im, 1e-9, 1) ** (1 / 2.4) - .055); Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(out); return X
