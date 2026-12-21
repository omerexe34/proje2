"""rider_b: numpy mesh tools. Quad cages, Catmull-Clark subdivision that keeps parent vertices first (so a game mesh and its
high-poly share vertices and UVs), normals, UV unwrapping and packing, and small builders for hard-surface parts."""
import math
import numpy as np
from scipy.sparse import coo_matrix, diags


def edges_of(F):
    """Unique edges, per-face edge index, per-edge face count. F: quad array."""
    F = np.asarray(F); k = F.shape[1]
    e = np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2); s = np.sort(e, 1)
    key = s[:, 0].astype(np.int64) * (F.max() + 1) + s[:, 1]
    _, first, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
    return s[first], inv.reshape(-1, k), cnt


def subdivide(V, F, UV=None, crease=None, linear=False, attrs=()):
    """One Catmull-Clark step on an all-quad mesh (borders become B-spline curves). Vertices 0..n-1 of the result descend from V.
    UV: (faces, 4, 2) face-varying, subdivided linearly. crease: {(a, b): sharpness}. attrs: vertex arrays, interpolated linearly.
    → V, F, UV, crease, attrs (F: child quads, 4 per parent, in parent order; child k keeps parent corner k first)."""
    V, F = np.asarray(V, float), np.asarray(F); n, m = len(V), len(F)
    E, FE, cnt = edges_of(F); ne = len(E); fp = V[F].mean(1); mid = V[E].mean(1); border = cnt == 1
    sh = np.zeros(ne)
    if crease:
        lut = {tuple(e): i for i, e in enumerate(map(tuple, E.tolist()))}
        for (a, b), s in crease.items():
            i = lut.get((min(a, b), max(a, b)))
            if i is not None: sh[i] = s
    if linear: ep, vp = mid, V.copy()
    else:
        ef = np.zeros((ne, 3)); np.add.at(ef, FE.ravel(), np.repeat(fp, 4, 0)); smooth = (V[E].sum(1) + ef) / 4
        hard = border | (sh >= 1); t = np.where(border, 1.0, np.clip(sh, 0, 1))[:, None]
        ep = np.where(hard[:, None], mid, smooth * (1 - t) + mid * t)
        val = np.zeros(n); np.add.at(val, E.ravel(), 1)
        Fs = np.zeros((n, 3)); np.add.at(Fs, F.ravel(), np.repeat(fp, 4, 0)); nf = np.zeros(n); np.add.at(nf, F.ravel(), 1)
        Rs = np.zeros((n, 3)); np.add.at(Rs, E.ravel(), np.repeat(mid, 2, 0)); k = np.maximum(val, 1)[:, None]
        vs = (Fs / np.maximum(nf, 1)[:, None] + 2 * Rs / k + (k - 3) * V) / k
        s2 = np.where(border, 10.0, sh); hc = np.zeros(n); np.add.at(hc, E.ravel(), np.repeat(s2 > 0, 2))
        hs = np.zeros((n, 3)); h_e = s2 > 0; np.add.at(hs, E[h_e].ravel(), V[E[h_e][:, ::-1]].reshape(-1, 3)); ssum = np.zeros(n); np.add.at(ssum, E[h_e].ravel(), np.repeat(s2[h_e], 2))
        vc = (6 * V + hs) / 8; tt = np.clip(ssum / np.maximum(hc, 1), 0, 1)[:, None]
        vp = np.where((hc == 2)[:, None], vs * (1 - tt) + vc * tt, np.where((hc > 2)[:, None], vs * (1 - tt) + V * tt, vs))
        corner = (nf == 1) & (hc == 2) & (val == 2)                               # border corners of open sheets stay put
        vp = np.where(corner[:, None], V, vp)
    NV = np.concatenate([vp, ep, fp]); ei = n + FE; fi = n + ne + np.arange(m)
    NF = np.stack([np.stack([F[:, k], ei[:, k], fi, ei[:, k - 1]], 1) for k in range(4)], 1).reshape(-1, 4)
    NU = None
    if UV is not None:
        U = np.asarray(UV, float); mu = (U + np.roll(U, -1, 1)) / 2; cu = U.mean(1)
        NU = np.stack([np.stack([U[:, k], mu[:, k], cu, mu[:, k - 1]], 1) for k in range(4)], 1).reshape(-1, 4, 2)
    NC = None
    if crease:
        NC = {}
        for i in np.nonzero(sh > 1)[0]:
            a, b = E[i]; c = n + i; NC[(int(a), int(c))] = sh[i] - 1; NC[(int(b), int(c))] = sh[i] - 1
    out = []
    for A in attrs:
        A = np.asarray(A, float); out.append(np.concatenate([A, A[E].mean(1), A[F].mean(1)]))
    return NV, NF, NU, NC, out


def refine(V, F, n, UV=None, crease=None, linear=False, attrs=()):
    for _ in range(n): V, F, UV, crease, attrs = subdivide(V, F, UV, crease, linear, attrs)
    return V, F, UV, crease, attrs


def face_normals(V, F):
    F = np.asarray(F); a = V[F[:, 2]] - V[F[:, 0]]; b = V[F[:, 3 if F.shape[1] == 4 else 1]] - V[F[:, 1 if F.shape[1] == 4 else 0]]
    return np.cross(a, b) if F.shape[1] == 4 else np.cross(b, a)


def vertex_normals(V, F):
    """Angle-weighted vertex normals."""
    V, F = np.asarray(V, float), np.asarray(F); k = F.shape[1]; N = np.zeros_like(V)
    for i in range(k):
        p, q, r = V[F[:, i]], V[F[:, (i + 1) % k]], V[F[:, i - 1]]; a, b = q - p, r - p
        c = np.cross(a, b); l = np.linalg.norm(c, axis=1); ang = np.arctan2(l, (a * b).sum(1)); np.add.at(N, F[:, i], c / np.maximum(l, 1e-15)[:, None] * ang[:, None])
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-15)


def lap_matrix(F, n):
    """Row-normalised neighbour average."""
    E, _, _ = edges_of(F); A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    return diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def smooth(V, F, it=5, lam=0.5, mu=None, keep=None):
    """Laplacian (mu=None) or Taubin smoothing; keep: mask of vertices that must not move."""
    M = lap_matrix(F, len(V)); V = V.copy()
    for _ in range(it):
        for l in ((lam,) if mu is None else (lam, mu)):
            D = (M @ V - V) * l
            if keep is not None: D[keep] = 0
            V = V + D
    return V


def border_verts(F):
    E, _, c = edges_of(F); return np.unique(E[c == 1])


# ---- UV ----------------------------------------------------------------------------------------------------------

def unwrap(V, F, seams, method='ANGLE_BASED'):
    """Blender's unwrapper on a quad mesh with the given seam edges [(a, b), …]. → (faces, 4, 2) and island id per face."""
    import bpy
    from bkit import select
    me = bpy.data.meshes.new('_uv'); me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F]); me.update()
    o = bpy.data.objects.new('_uv', me); bpy.context.collection.objects.link(o); me.uv_layers.new(name='UVMap')
    S = {(min(a, b), max(a, b)) for a, b in seams}
    for e in me.edges: e.use_seam = tuple(sorted(e.vertices)) in S
    select(o); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.unwrap(method=method, margin=0.0); bpy.ops.object.mode_set(mode='OBJECT')
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv)
    bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    k = np.asarray(F).shape[1]
    return uv.reshape(-1, k, 2).astype(float), islands(F, S)


def islands(F, seams):
    """Connected face groups when the mesh is cut along the seam edges."""
    from scipy.sparse.csgraph import connected_components
    F = np.asarray(F); E, FE, cnt = edges_of(F); S = {(min(a, b), max(a, b)) for a, b in seams}
    own = [[] for _ in range(len(E))]
    for f, es in enumerate(FE):
        for e in es: own[e].append(f)
    a, b = [], []
    for i, fs in enumerate(own):
        if len(fs) == 2 and (int(E[i, 0]), int(E[i, 1])) not in S: a.append(fs[0]); b.append(fs[1])
    n = len(F); return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]


def island_scale(V, F, UV, sel):
    """Average texture units per metre of an island."""
    k = F.shape[1]; P, U = V[F[sel]], UV[sel]
    a3 = np.linalg.norm(np.cross(P[:, 2] - P[:, 0], P[:, k - 1] - P[:, 1]), axis=1).sum() / 2
    d1, d2 = U[:, 2] - U[:, 0], U[:, k - 1] - U[:, 1]; a2 = np.abs((d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum()) / 2
    return math.sqrt(a2 / a3)


def grid(nu, nv, closed_u=False, base=0, flip=False):
    """Quads of a (nv rows + 1) × (nu columns [+ 1]) vertex grid, row-major."""
    w = nu if closed_u else nu + 1; out = []
    for j in range(nv):
        for i in range(nu):
            a, b = base + j * w + i, base + j * w + (i + 1) % w; q = (a, b, b + w, a + w); out.append(q[::-1] if flip else q)
    return out


def orient(V, F, ref=None):
    """Makes the winding of a closed-ish mesh point away from its centre (or along ref normals)."""
    F = np.asarray(F); n = face_normals(V, F); c = V[F].mean(1); d = (c - c.mean(0)) if ref is None else ref
    return F if (n * d).sum() > 0 else F[:, ::-1]


def compact(V, F, *attrs):
    """Drops unused vertices."""
    F = np.asarray(F); u, inv = np.unique(F, return_inverse=True)
    return (V[u], inv.reshape(F.shape)) + tuple(a[u] for a in attrs)


def consistent(V, F, outward=True):
    """Flips faces so that neighbours agree (flood fill per connected part), then points every part outwards. → F, flipped count"""
    F = np.asarray(F).copy(); m, k = F.shape; E, FE, cnt = edges_of(F); own = {}
    for f in range(m):
        for i in range(k): own.setdefault(FE[f, i], []).append((f, F[f, i] < F[f, (i + 1) % k]))
    nb = [[] for _ in range(m)]
    for fs in own.values():
        if len(fs) == 2: (a, da), (b, db) = fs; nb[a].append((b, da == db)); nb[b].append((a, da == db))
    flip = np.full(m, -1); parts = []
    for s in range(m):
        if flip[s] >= 0: continue
        flip[s] = 0; st = [s]; part = [s]
        while st:
            f = st.pop()
            for g, bad in nb[f]:
                if flip[g] < 0: flip[g] = flip[f] ^ int(bad); st.append(g); part.append(g)
        parts.append(np.array(part))
    F[flip == 1] = F[flip == 1][:, ::-1]
    if outward:
        for p in parts:
            n = face_normals(V, F[p]); c = V[F[p]].mean(1)
            if (n * (c - c.mean(0))).sum() < 0: F[p] = F[p][:, ::-1]; flip[p] ^= 1
    return F, int(flip.sum())


def decimate(V, F, target):
    """Blender's edge-collapse decimation of a triangle mesh to about `target` triangles; open borders are kept."""
    import bpy
    from bkit import select
    from rider_b_native import tris_of
    T = tris_of(F); me = bpy.data.meshes.new('_d'); me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in T]); me.update()
    o = bpy.data.objects.new('_d', me); bpy.context.collection.objects.link(o)
    m = o.modifiers.new('d', 'DECIMATE'); m.decimate_type = 'COLLAPSE'; m.ratio = target / len(T); m.use_collapse_triangulate = True
    select(o); bpy.ops.object.modifier_apply(modifier='d'); me = o.data
    v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v); me.calc_loop_triangles(); f = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('vertices', f)
    bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    return v.reshape(-1, 3), f.reshape(-1, 3)


def weld(V, F, dist=1e-6):
    """Merges coincident vertices and drops collapsed faces (quads with one collapsed edge are kept as triangles when F is triangular)."""
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    pr = cKDTree(V).query_pairs(dist, output_type='ndarray'); n = len(V); lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)), directed=False)[1] if len(pr) else np.arange(n)
    k = lab.max() + 1; C = np.zeros((k, 3)); np.add.at(C, lab, V); C /= np.bincount(lab, minlength=k)[:, None]; F = lab[np.asarray(F)]
    good = np.ones(len(F), bool)
    for i in range(F.shape[1]): good &= F[:, i] != F[:, i - 1]
    return C, F[good]


# ---- parametric patches --------------------------------------------------------------------------------------------

def patch(pos, us, vs, closed=False):
    """Samples pos(u, v) on a grid. → V, F (quads), PAR (per-corner u, v), UV in metres (arc length based). closed: u = 1 joins u = 0."""
    us, vs = np.asarray(us, float), np.asarray(vs, float); nu, nv = len(us), len(vs); U, W = np.meshgrid(us, vs); P = pos(U.ravel(), W.ravel()).reshape(nv, nu, 3)
    lu = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1); lv = np.linalg.norm(np.diff(P, axis=0), axis=2).sum(0)
    su = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2).mean(0))]; sv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1))]
    w = nu - 1 if closed else nu; V = P[:, :w].reshape(-1, 3); F, PR, UV = [], [], []
    for j in range(nv - 1):
        for i in range(nu - 1):
            a, b = j * w + i, j * w + (i + 1) % w; F.append((a, b, b + w, a + w)); PR.append([(us[i], vs[j]), (us[i + 1], vs[j]), (us[i + 1], vs[j + 1]), (us[i], vs[j + 1])]); UV.append([(su[i], sv[j]), (su[i + 1], sv[j]), (su[i + 1], sv[j + 1]), (su[i], sv[j + 1])])
    return V, np.array(F), np.array(PR), np.array(UV)


def patch_normal(pos, u, v, eps=1e-3, sign=1.0, closed=False):
    """Normals of pos at (u, v) by central differences."""
    cl = (lambda t: t) if closed else (lambda t: np.clip(t, 0, 1)); c = lambda t: np.clip(t, 0, 1)
    n = np.cross(pos(cl(u + eps), v) - pos(cl(u - eps), v), pos(u, c(v + eps)) - pos(u, c(v - eps))); return sign * n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
