"""Rider generator A, part 16: turns distance-field gear (helmet, goggles, shoes) into game meshes.

Every piece goes: field → dense isosurface → edge collapse → removal of triangles nobody can ever see → UV charts; then all
pieces that share a texture are packed together and each texel marches back onto the exact field for its normal.
"""
import numpy as np
import rider_a_bake as BK
import rider_a_native as NV
from rider_a_sdf import *


class Piece:
    """f: detailed field; low: field the mesh is made from (default f); h: cell of the isosurface; tris: target after the collapse; tone: vertex colour factor;
    dens: relative texel density; reach: how far the detailed surface may lie from the mesh. Or a ready mesh: V, T, N, with per-corner UV in metres (uvc) if it brings its own."""
    def __init__(self, name, f=None, box=None, h=.002, tris=500, low=None, keep=1, tone=1.0, dens=1.0, reach=.003, sym=False, smart=62, cull=True, V=None, T=None, N=None, seams=None, method='ANGLE_BASED', coord=None, dirs=None, small=.03, always=None, uvc=None):
        self.dirs, self.small, self.always, self.uvc = dirs, small, always, uvc; self.name, self.f, self.box, self.h, self.tris, self.low, self.keep, self.tone, self.dens, self.reach, self.sym, self.smart, self.cull = name, f, box, h, tris, low or f, keep, tone, dens, reach, sym, smart, cull
        self.V, self.T, self.N, self.seams, self.method, self.coord = V, T, N, seams, method, coord; self.given = V is not None

    def make(self):
        if self.given: self.Vh, self.Th = (self.V, self.T) if self.f is None else mesh(self.f, *self.box, self.h, polish=1); return self
        self.Vh, self.Th = components(*mesh(self.low, *self.box, self.h, polish=2), self.keep); self.V, self.T = BK.decimate(self.Vh, self.Th, self.tris, self.sym); P = self.V[self.T]; self.T = self.T[np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) > 2e-9]; return self


def compact(V, T):
    u, i = np.unique(T, return_inverse=True); return u, i.reshape(T.shape)


def visible(bvh, V, T, ns=36, eps=.0009, least=3):
    """True for triangles from which at least a few sample rays get away."""
    P = V[T]; n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20; free = np.zeros(len(T)); i = np.arange(ns) + .5; r = np.sqrt(i / ns); a = np.pi * (1 + 5 ** .5) * i
    t = np.cross(n, np.where(np.abs(n[:, :1]) < .8, [[1., 0, 0]], [[0, 1., 0]])); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-20; u = np.cross(n, t); D = (t[:, None] * (r * np.cos(a))[None, :, None] + u[:, None] * (r * np.sin(a))[None, :, None] + n[:, None] * np.sqrt(1 - r * r)[None, :, None]).reshape(-1, 3)
    for w in ((1, 1, 1), (4, 1, 1), (1, 4, 1), (1, 1, 4), (3, 3, .4), (.4, 3, 3), (3, .4, 3)):
        w = np.array(w, float) / sum(w); O = np.repeat(np.einsum('k,nkj->nj', w, P) + n * eps, ns, 0); hit, _, _ = bvh.cast(O, D, 1.5); free += (hit < 0).reshape(-1, ns).sum(1)
    return free >= least


def charts(V, T, dirs=6, smooth=4, small=.03, seed=1):
    """Seams for soft shapes: faces are grouped by the main direction of their smoothed normals, and crumbs join the neighbour they share most border with."""
    from scipy import sparse; from scipy.sparse.csgraph import connected_components
    m = len(T); P = V[T]; n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); ar = np.linalg.norm(n, axis=1) / 2; E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); fe = np.tile(np.arange(m), 3); key = E[:, 0] * (len(V) + 1) + E[:, 1]; o = np.argsort(key, kind='stable'); k = key[o]; same = np.where(k[1:] == k[:-1])[0]
    a, b = fe[o[same]], fe[o[same + 1]]; e = E[o[same]]; ln = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1); A = sparse.coo_matrix((np.concatenate([ln, ln]), (np.concatenate([a, b]), np.concatenate([b, a]))), (m, m)).tocsr(); q = n.copy()
    for _ in range(smooth): q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12); q = q * 1.0 + (A @ (q * 1.0)) / (np.asarray(A.sum(1)) + 1e-9)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    if np.isscalar(dirs):                                                                        # spherical k-means, started from evenly spread directions
        C = [q[np.argmax(ar)]]
        while len(C) < dirs: C.append(q[np.argmin(np.max(q @ np.array(C).T, 1))])
        C = np.array(C)
        for _ in range(12): l = np.argmax(q @ C.T, 1); C = np.array([(q[l == i] * ar[l == i, None]).sum(0) if (l == i).any() else C[i] for i in range(len(C))]); C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
    else: C = np.asarray(dirs, float); C /= np.linalg.norm(C, axis=1, keepdims=True)
    l = np.argmax(q @ C.T, 1); total = ar.sum()
    for _ in range(40):
        keep = l[a] == l[b]; _, c = connected_components(sparse.coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), (m, m)), False); sz = np.bincount(c, ar); w = sparse.coo_matrix((np.concatenate([ln, ln]), (np.concatenate([c[a], c[b]]), np.concatenate([c[b], c[a]]))), (len(sz), len(sz))).tolil(); w.setdiag(0); w = w.tocsr(); order = [i for i in np.argsort(sz) if sz[i] < small * total and w[i].nnz]
        if not order: break
        l = c.copy(); done = set()
        for i in order:
            r = w[i].tocoo(); j = int(r.col[np.argmax(r.data)])
            if i in done or j in done: continue
            l[c == i] = j; done |= {i, j}
    cut = l[a] != l[b]; return e[cut]


def metric(V, T, uv):
    """Scales charts so that one UV unit is one metre (mean over the piece)."""
    P = V[T]; a = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum(); d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; b = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum(); return uv * np.sqrt(a / b)


def plate(outline, holes, lines, sides, fill=.02):
    """Thin shell over a flat shape: constrained triangulation of the outline with holes and crease lines, lifted onto sides(x, y) → (z above, z below), closed with a rim."""
    import bpy; from mathutils import Vector; from mathutils.geometry import delaunay_2d_cdt
    pts, E = [], []
    def add(q, closed=True): k, n = len(pts), len(q); pts.extend(map(tuple, np.asarray(q, float))); E.extend((k + i, k + (i + 1) % n) for i in range(n if closed else n - 1))
    add(outline); [add(h) for h in holes]; [add(l, False) for l in lines]; C = np.array(pts); lo, hi = C.min(0), C.max(0); inside = lambda q: (poly2(q[:, 0], q[:, 1], outline) < 0) & np.all([poly2(q[:, 0], q[:, 1], h) > 0 for h in holes] or [np.ones(len(q), bool)], 0)
    for j in range(int((hi[1] - lo[1]) / fill * 1.155) + 2):                                       # filling points, kept away from edges and creases
        for i in range(int((hi[0] - lo[0]) / fill) + 2):
            q = lo + [(i + .5 * (j % 2)) * fill, j * fill * .866]
            if np.min(np.linalg.norm(C - q, axis=1)) > .62 * fill and inside(q[None])[0]: pts.append(tuple(q))
    r = delaunay_2d_cdt([Vector(p) for p in pts], E, [], 0, 1e-7); P = np.array([tuple(v) for v in r[0]]); T = np.array(r[2]); T = T[inside(P[T].mean(1))]; a = P[T]; w = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]); T[w < 0] = T[w < 0][:, ::-1]; T = T[np.abs(w) > 1e-9]
    zt, zb = sides(P[:, 0].astype(F32), P[:, 1].astype(F32)); n = len(P); d = {(int(t[i]), int(t[(i + 1) % 3])) for t in T for i in range(3)}; rim = [(a, b) for a, b in d if (b, a) not in d]; R = [f for a, b in sorted(rim) for f in ((a, a + n, b + n), (a, b + n, b))]
    V = np.vstack([np.column_stack([P, zt]), np.column_stack([P, zb])]); return compact2(V, np.vstack([T, T[:, ::-1] + n, R]))


def compact2(V, T): u, T = compact(V, T); return V[u], T


class Gear:
    """One texture set: pieces merged, unwrapped, rasterised and marched."""
    def __init__(self, pieces, size, occluders=(), margin=4, log=print, name='', aod=.05):
        for p in pieces: p.make()
        vs, ts, off = [], [], 0
        for v, t in [(p.Vh, p.Th) for p in pieces] + list(occluders): vs.append(v); ts.append(t + off); off += len(v)
        bvh = self.bvh = NV.BVH(np.vstack(vs), np.vstack(ts)); log(name, 'pieces', {p.name: len(p.T) for p in pieces}); Vs, Ts, Ns, uvs, pid, src, off = [], [], [], [], [], [], 0
        for k, p in enumerate(pieces):
            see = visible(bvh, p.V, p.T) if p.cull else np.ones(len(p.T), bool); see = see | p.always(p.V[p.T].mean(1).astype(F32)) if p.always else see; T = p.T[see]; assert len(T), p.name + ' is completely hidden'; own = None if p.uvc is None else p.uvc[see]; u, T = compact(p.V, T); V = p.V[u]; N = p.N[u] if p.N is not None else vnormals(p.V, p.T)[u]
            back = {int(a): i for i, a in enumerate(u)}; sm = None if p.seams is None else [(back[a], back[b]) for a, b in p.seams if a in back and b in back]
            if p.dirs is not None: sm = charts(V, T, p.dirs, small=p.small)
            uv = metric(V, T, own if own is not None else BK.unwrap(V, T, sm, size, smart=None if sm is not None else p.smart, method=p.method, pack=False)) * p.dens; Vs.append(V); Ts.append(T + off); Ns.append(N); uvs.append(uv); pid.append(np.full(len(T), k)); src.append(u); off += len(V)
        self.pieces = pieces; self.V, self.T, self.N, self.pid = np.vstack(Vs), np.vstack(Ts), np.vstack(Ns), np.concatenate(pid); self.src = np.concatenate(src); self.vp = np.concatenate([np.full(len(v), k) for k, v in enumerate(Vs)])
        self.uv = BK.pack(self.V, self.T, np.concatenate(uvs), size, margin); log(name, 'after culling', {p.name: int((self.pid == k).sum()) for k, p in enumerate(pieces)}, 'charts', len(np.unique(BK.islands(self.T, self.uv))))
        at = self.at = BK.Atlas(size, self.V, self.T, self.N, self.uv); self.pt = self.pid[at.t]; self.P = at.P.copy(); self.Nh = at.N.copy(); d1, d2 = self.uv[:, 1] - self.uv[:, 0], self.uv[:, 2] - self.uv[:, 0]; over = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum() / 2 * size * size / len(at.t) - 1; log(name, 'texels', len(at.t), round(at.px * 1000, 3), 'mm, overlap', round(float(over) * 100, 1), '%')
        for k, p in enumerate(pieces):
            m = self.pt == k
            if p.f is None or not m.any(): continue
            X, _ = BK.march(p.f, at.P[m], at.N[m], p.reach); g = BK.unit(grad(p.f, X, 3e-4)); bad = np.einsum('ij,ij->i', g, at.N[m]) < .05; g[bad] = at.N[m][bad]; self.P[m] = X; self.Nh[m] = g
        self.ao = BK.low_ao(at, bvh, size // 2, 48, aod, .0012, self.P + self.Nh * .0004, self.Nh); log(name, 'marched, occlusion', round(float(self.ao.mean()), 2))

    def on(self, *names): return np.isin(self.pt, [k for k, p in enumerate(self.pieces) if p.name in names])

    def coord(self, name, n):
        """Per-corner coordinates of a ready-made piece, on the texels (zero elsewhere)."""
        k = [p.name for p in self.pieces].index(name); p = self.pieces[k]; a = np.zeros((len(self.V), p.coord.shape[1])); m = self.vp == k; a[m] = p.coord[self.src[m]]; return self.at.corner(a[self.T])

    def images(self, L, h, rough, metal=0.0, half=True):
        nh = self.at.bump(self.Nh, h) if h is not None else self.Nh; s = self.at.size; return dict(mask=self.at.texture(L.mask()) if L is not None else None, normal=self.at.normal_texture(nh), orm=self.at.texture(np.stack([self.ao, np.broadcast_to(rough, self.ao.shape), np.broadcast_to(metal, self.ao.shape)], 1), s // 2 if half else s))

    def prim(self, mat):
        vi, uv, Ti = BK.split(self.V, self.T, self.uv); tone = np.array([p.tone for p in self.pieces])[self.vp[vi]]; a = self.bvh.ao(self.V + self.N * .001, self.N, 48, .05, .0012)[vi]; c = tone * (.55 + .45 * a)
        return dict(V=self.V[vi], N=self.N[vi], T=Ti, UV=uv, COL=np.stack([c, c, c, 0 * c], 1), mat=mat), vi
