"""kit_rocks.glb: rocks, boulders, cliffs, logs, stump, roots, snow rocks and icicles of the nature kit. Run through nature.py, or while tuning:
    python tools/blender/nature_rocks.py rock_a ...   writes tmp/nature/rocks.glb with these props only.

Rocks are sculpted as distance fields: broken planes (joint sets and random fractures), chipped corners, cracks, bedding steps and a little
roughness -> marching cubes -> quadric decimation -> charts along the fracture planes with planar UVs in metres -> hard and soft normals,
ambient occlusion, worn edges, soil, moss and lichen in the vertex colours."""
import sys, os, heapq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nature_common import *

UP = np.array([0, 0, 1.0])


# ----------------------------------------------------------------------------------------------------------- distance fields
def smax(D, k):
    """Smooth maximum over the first axis."""
    m = D.max(0); return m + k * np.log(np.exp((D - m) / k).sum(0))


class Rock:
    """Intersection of half spaces with chips, cracks, bedding and roughness. size: extent in metres (x, y, z above ground)."""

    def __init__(s, seed, size, kind='blocky', round_=0.03, planes=12, chips=26, chip=(0.02, 0.09), cracks=2, strata=0.0, rough=0.018, bite=2, lean=0.10, tilt=None, base=0.14, yaw=None, joint=0):
        s.__dict__.update(size=np.array(size, float), kind=kind, rough=rough, strata=strata, seed=seed); s.r = r = np.random.default_rng(seed); h = s.size / 2; s.m = m = float(np.cbrt(np.prod(s.size))); s.k = round_ * m; s.base = -base * s.size[2]
        R = rot(UP, r.uniform(0, 6.28) if yaw is None else yaw) @ rot((1, 0, 0), r.normal(0, lean) if tilt is None else tilt) @ rot((0, 1, 0), r.normal(0, lean)); N, D = [], []; top = s.size[2]; c = np.array([0, 0, top * 0.42]); sup = lambda n: float(np.linalg.norm(n * h * np.array([1, 1, 1.12])))
        if kind in ('blocky', 'slab'):
            for ax in range(3):
                for sg in (-1, 1): e = np.eye(3)[ax] * sg; n = unit(R @ e + r.normal(0, 0.10 if kind == 'blocky' else 0.07, 3)); N.append(n); D.append((np.abs(n) @ h) * r.uniform(0.78, 0.92) if ax < 2 else h[2] * r.uniform(0.98, 1.08))
        g = np.arange(planes) + 0.5; ph = g * 2.39996 + r.uniform(0, 6); z = 1 - 1.7 * g / planes; F = np.stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z], 1)
        for f in F: n = unit(f + r.normal(0, 0.22, 3)); N.append(n); D.append(sup(n) * (r.uniform(0.86, 1.06) if kind == 'round' else r.uniform(0.95, 1.12)))
        for i in range(bite): n = unit(np.array([*r.normal(0, 1, 2), r.uniform(0.1, 1.2)])); N.append(n); D.append(sup(n) * r.uniform(0.60, 0.76))                       # large fresh fractures
        N.append(-UP); D.append(c[2] - s.base); s.N, s.D, s.c = np.array(N), np.array(D), c; V = s.corners()
        for i in range(chips):                                            # chips along edges and corners
            v = unit(r.normal(0, 1, 3) * [1, 1, 0.9] + UP * 0.45); d = float((V @ v).max()) - m * r.uniform(*chip); s.N, s.D = np.vstack([s.N, v]), np.append(s.D, d)
        s.cr = []
        for i in range(cracks): n = unit(R @ np.eye(3)[(i + joint) % 3] + r.normal(0, 0.25, 3)); s.cr.append((n, r.uniform(-0.24, 0.24) * m, 0.012 * m + 0.004, r.uniform(0.012, 0.030) * m, r.choice([-1, 1]) * r.uniform(0.045, 0.085) * m))
        s.bed = unit(R @ UP + r.normal(0, 0.06, 3)); s.split = None

    def corners(s):
        """Vertices of the polytope relative to its centre."""
        from scipy.spatial import HalfspaceIntersection
        return HalfspaceIntersection(np.column_stack([s.N, -s.D]), np.zeros(3)).intersections

    def body(s, q):
        """Convex body with roughness, q relative to the centre."""
        m = s.m; w = q + 0.035 * m * np.stack([noise(q * 2.1 / m + 3.1, s.seed), noise(q * 2.1 / m + 7.7, s.seed + 1), noise(q * 2.1 / m + 1.9, s.seed + 2)], -1); d = np.empty(len(q))
        for a in range(0, len(q), 200000): d[a:a + 200000] = smax(s.N @ w[a:a + 200000].T - s.D[:, None], s.k)
        return d

    def __call__(s, p):
        m, sd = s.m, s.seed; q = p - s.c
        if s.split:                                                       # two halves that drifted apart
            n, gap, ang, a = s.split; side = q @ n; o = np.where(side > 0, 1.0, -1.0); Q = (q - n * (o * gap)[:, None]); M = rot(a, ang); Q = np.where((side > 0)[:, None], Q @ M, Q @ M.T); d = np.maximum(s.body(Q), -(np.abs(side) - gap * 0.8 - 0.02 * m * noise(p * 4 / m, sd + 9)))
        else: d = s.body(q)
        near = np.abs(d) < 0.16 * m; e = np.zeros(len(p)); q, P = q[near], p[near]
        if len(P):
            x = P / m; v = s.rough * m * (0.75 * fbm(x * 3.0, 4, sd + 3) + 0.55 * (ridged(x * 4.2, 3, sd + 4) - 0.35)); f1, f2, cid = worley(x * 3.4 + 0.25 * noise(x * 5, sd)[:, None], sd + 5); v = v + s.rough * m * 0.9 * (cid - 0.5) * smooth(0.0, 0.16, f2 - f1)             # flat spalls
            if s.strata: b = q @ s.bed / (0.115 * m) + 0.35 * noise(x * 1.5, sd + 6); fr = b - np.floor(b); v = v + s.strata * m * (smooth(0.0, 0.75, fr) - 0.5) * (1 - np.abs(np.tile(s.bed, (len(q), 1)) @ UP) * 0.0)
            for n, o, wd, dp, st in s.cr: t = q @ n - o + 0.05 * m * noise(x * 2.4, sd + 11) + 0.02 * m * noise(x * 9, sd + 12); v = v + st * (smooth(-0.6 * wd, 0.6 * wd, t) - 0.5) + dp * np.exp(-(t / wd) ** 2)
            e[near] = v
        return d + e


def polygonise(f, lo, hi, cell):
    """Zero surface of f on a regular grid -> vertices, triangles, the sampled field."""
    from skimage.measure import marching_cubes
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); n = np.ceil((hi - lo) / cell).astype(int) + 1; ax = [lo[k] + np.arange(n[k]) * cell for k in range(3)]; D = np.empty(n, np.float32)
    for i in range(0, n[0], 24): X, Y, Z = np.meshgrid(ax[0][i:i + 24], ax[1], ax[2], indexing='ij'); D[i:i + 24] = f(np.stack([X, Y, Z], -1).reshape(-1, 3)).reshape(X.shape)
    D[[0, -1]] = np.maximum(D[[0, -1]], cell); D[:, [0, -1]] = np.maximum(D[:, [0, -1]], cell); D[:, :, [0, -1]] = np.maximum(D[:, :, [0, -1]], cell); V, F, _, _ = marching_cubes(D, 0.0, spacing=(cell,) * 3); return V + lo, F.astype(np.int64), (D, lo, cell)


def decimate(V, F, tris):
    """Quadric edge collapse (Blender), repeated while the target is missed clearly."""
    import bpy, bkit
    for _ in range(4):
        bkit.reset(); o = fast_mesh('m', V, F); md = o.modifiers.new('d', 'DECIMATE'); md.ratio = min(1.0, tris / len(F)); md.use_collapse_triangulate = True; n = len(F); V, F = mesh_arrays(o)
        if len(F) <= tris * 1.08 or len(F) > n * 0.97: break
    return V, F


def face_n(P, F): n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); a = np.linalg.norm(n, axis=1); return n / np.maximum(a, 1e-12)[:, None], a / 2


def neighbours(F):
    """Edge neighbours of every triangle (-1 = open edge)."""
    E = {}; out = np.full((len(F), 3), -1)
    for i, f in enumerate(F):
        for k in range(3):
            e = (min(f[k], f[(k + 1) % 3]), max(f[k], f[(k + 1) % 3]))
            if e in E: j, l = E.pop(e); out[i, k] = j; out[j, l] = i
            else: E[e] = (i, k)
    return out


def charts(P, F, k, iters=7, seed=1):
    """Groups triangles into k connected, nearly flat regions (variational shape approximation): seams end up in the creases."""
    n, a = face_n(P, F); nb = neighbours(F); r = np.random.default_rng(seed); seeds = [int(a.argmax())]; best = np.full(len(F), 9.0)
    while len(seeds) < min(k, len(F)): best = np.minimum(best, 1 - n @ n[seeds[-1]]); seeds.append(int((best * a).argmax()))
    proxy = n[seeds]
    for it in range(iters):
        lab = np.full(len(F), -1); q = [(0.0, s, i) for i, s in enumerate(seeds)]; heapq.heapify(q)
        while q:
            e, t, l = heapq.heappop(q)
            if lab[t] >= 0: continue
            lab[t] = l
            for j in nb[t]:
                if j >= 0 and lab[j] < 0: heapq.heappush(q, (float(1 - n[j] @ proxy[l]) * a[j], int(j), l))
        lab[lab < 0] = 0; proxy = np.array([unit((n[lab == l] * a[lab == l, None]).sum(0)) if (lab == l).any() else proxy[l] for l in range(len(seeds))]); err = 1 - (n * proxy[lab]).sum(1); seeds = [int(np.where(lab == l, err, 9).argmin()) if (lab == l).any() else seeds[l] for l in range(len(seeds))]
    return lab, proxy


def finish_mesh(P, F, k, crease=38, uv_scale=1.0, keep=None):
    """Splits vertices at chart borders and creases; planar UVs in metres (v points up the slope). Returns Geo and the source vertex of each vertex."""
    lab, proxy = charts(P, F, k); n, a = face_n(P, F); box = np.vstack([np.eye(3), -np.eye(3)]); odd = (n * proxy[lab]).sum(1) < 0.52; lab = np.where(odd, len(proxy) + (n @ box.T).argmax(1), lab); proxy = np.vstack([proxy, box])        # triangles that turn away from their chart use a box projection
    cosc = math.cos(math.radians(crease)); inc = [[] for _ in range(len(P))]
    for i, f in enumerate(F):
        for v in f: inc[v].append(i)
    key, ix, src, NN, UV = {}, np.empty_like(F), [], [], []; T = np.empty((len(proxy), 3)); B = np.empty((len(proxy), 3))
    for l, q in enumerate(proxy): t = np.cross(UP, q); t = unit(t) if np.linalg.norm(t) > 0.38 else unit(np.array([1.0, 0, 0]) - q * q[0]); T[l], B[l] = t, np.cross(q, t)
    for v, fs in enumerate(inc):                                          # smoothing groups: faces around a corner that are joined by soft edges share one normal
        grp = {i: i for i in fs}

        def top(i):
            while grp[i] != i: i = grp[i]
            return i
        for i in fs:
            for j in fs:
                if j > i and n[i] @ n[j] > cosc and len(set(F[i]) & set(F[j])) > 1: grp[top(j)] = top(i)
        for i in fs:
            g = top(i); kk = (v, int(lab[i]), g)
            if kk not in key: m = sum(n[j] * a[j] for j in fs if top(j) == g); key[kk] = len(src); src.append(v); NN.append(m / (np.linalg.norm(m) + 1e-12)); UV.append([P[v] @ T[lab[i]] * uv_scale, P[v] @ B[lab[i]] * uv_scale])
            ix[i, list(F[i]).index(v)] = key[kk]
    src = np.array(src); return Geo(P[src], ix, np.array(UV), np.array(NN)), src


# ------------------------------------------------------------------------------------------------------------------ colour
def curvature(field, P, m):
    """Worn edges > 0, hollows < 0: difference between a blurred and the sharp distance field."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    D, lo, cell = field; q = ((P - lo) / cell).T; out = 0
    for s, w in ((0.035 * m / cell, 0.5), (0.085 * m / cell, 0.5)): out = out + w * map_coordinates(gaussian_filter(np.clip(D, -4 * s * cell, 4 * s * cell), s) - np.clip(D, -4 * s * cell, 4 * s * cell), q, order=1, mode='nearest') / (s * cell)
    return out


def paint(g, field, m, seed, moss=0.6, lichen=0.5, soil=0.35, height=1.0, occ=None, tone=(0.86, 0.85, 0.83), ground=0.0, dist=None, base=0.84, mossc=(0.38, 0.61, 0.14)):
    """Vertex colours of a stone (they multiply T_rock)."""
    P, N = g.P, g.N; ao = ray_ao(P, N, occ or [(P, g.F, 1.0)], dist=dist or 0.7 * m, samples=48, bias=0.012 * m, up=0.35, ground=ground); cv = curvature(field, P, m) if field else np.zeros(len(P)); x = P / m
    v = base * (0.36 + 0.68 * np.clip(ao * 1.12, 0, 1)) * (1 + 0.9 * np.clip(cv, 0, 0.30) + 1.6 * np.clip(cv, -0.25, 0)) * (1 + 0.10 * fbm(x * 2.6, 3, seed + 20)); C = v[:, None] * unit(np.array(tone))[None] * math.sqrt(3)
    if soil: w = (soil * smooth(0.22 * height, 0.0, P[:, 2] + 0.05 * height * noise(x * 4, seed + 21)))[:, None]; C = C * (1 - w) + C * w * np.array([0.80, 0.60, 0.42])
    _, q = np.unique(np.round(P, 4), axis=0, return_inverse=True); q = q.ravel(); a = np.zeros((q.max() + 1, 3)); np.add.at(a, q, N); up = 0.25 * N[:, 2] + 0.75 * unit(a)[q][:, 2]    # moss creeps over edges
    if lichen: w = lichen * smooth(0.10, 0.45, fbm(x * 4.5, 3, seed + 22) + 0.25 * up - 0.05); C = C * (1 - w[:, None]) + C * w[:, None] * np.array([1.12, 1.13, 0.92])
    if moss: w = moss * smooth(0.24, 0.74, up + 0.55 * fbm(x * 2.4, 3, seed + 23) - 0.6 * np.clip(cv, 0, 0.3) + 0.25 * np.clip(-N[:, 1], -1, 0)); w = w[:, None]; C = C * (1 - w) + (0.10 + 0.95 * np.clip(ao, 0, 1) ** 1.25)[:, None] * np.array(mossc) * 1.05 * w
    g.C[:, :3] = np.clip(C, 0, 1); g.C[:, 3] = 0; return ao


# ------------------------------------------------------------------------------------------------------------------ stones
def stone(name, seed, size, tris, lod1=None, cell=None, split=None, k=None, moss=0.6, lichen=0.5, snow=None, crease=38, **kw):
    f = Rock(seed, size, **kw); f.split = split; m = f.m; pad = 0.16 * m + (split[1] * 2 if split else 0); cell = cell or m / 62; lo = np.array([-size[0] / 2 - pad, -size[1] / 2 - pad, f.base - pad * 0.5]); hi = np.array([size[0] / 2 + pad, size[1] / 2 + pad, size[2] * 1.12 + pad]); V, F, field = polygonise(f, lo, hi, cell); V, F = biggest(V, F, 2 if split else 1)
    out = []; cap = snow_cap(field, *snow) if snow else None
    for lod, n in enumerate((tris, lod1)):
        if not n: continue
        P, T = decimate(V, F, n); g, src = finish_mesh(P, T, k or (max(8, int(9 + n / 55)) if not lod else 9), crease); w = snow_mesh(cap, field, int(n * 0.75), m, seed, size[2]) if snow else None; occ = [(P, T, 1.0)] + ([(w.P, w.F, 1.0)] if snow else [])
        paint(g, field, m, seed, moss if not snow else 0, lichen, soil=0.35 if not snow else 0, height=size[2], occ=occ); p = Prop(name + ('_lod1' if lod else '')).add('T_rock', g)
        if snow: a = np.clip(ray_ao(w.P, w.N, occ, dist=0.5, samples=40, bias=0.02, up=0.5) * 1.12, 0, 1)[:, None]; w.C[:, :3] = np.array([0.56, 0.66, 0.82]) * (1 - a) + a; p.add('T_snow', w)
        out.append(p)
    return out


def biggest(V, F, keep=1):
    """Drops crumbs that float free of the main body."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    n, l = connected_components(coo_matrix((np.ones(len(F) * 2), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), (len(V), len(V))), directed=False); c = np.bincount(l[F[:, 0]], minlength=n); ok = np.isin(l[F[:, 0]], np.argsort(-c)[:keep]); F = F[ok]; u = np.unique(F); mp = np.zeros(len(V), int); mp[u] = np.arange(len(u)); return V[u], mp[F]


# -------------------------------------------------------------------------------------------------------------------- snow
def snow_cap(field, h, inset, sig=3.2):
    """Snow that fell on a stone: the stone pushed up by h, pulled in at the sides and rounded. Returns a distance grid like the stone's."""
    from scipy.ndimage import gaussian_filter
    D, lo, cell = field; n = max(1, int(round(h / cell))); E = D.copy()
    for k in range(1, n + 1): E[:, :, k:] = np.minimum(E[:, :, k:], D[:, :, :-k])
    return np.maximum(gaussian_filter(np.clip(E, -6 * cell, 6 * cell) + inset, sig), -(D + 1.2 * cell)), lo, cell


def snow_mesh(cap, field, tris, m, seed, height):
    """Mesh of a snow cap: only what can be seen, soft normals, bluish hollows."""
    from skimage.measure import marching_cubes; from scipy.ndimage import map_coordinates
    D, lo, cell = cap; V, F, _, _ = marching_cubes(D, 0.0, spacing=(cell,) * 3); V, F = biggest(V + lo, F.astype(np.int64), 1); c = V[F].mean(1); d = map_coordinates(field[0], ((c - lo) / cell).T, order=1, mode='nearest'); F = F[(d > -1.0 * cell) & (c[:, 2] > 0.10 * height)]; u = np.unique(F); mp = np.zeros(len(V), int); mp[u] = np.arange(len(u)); V, F = V[u], mp[F]
    P, T = decimate(V, F, tris); n, a = face_n(P, T); N = np.zeros_like(P); [np.add.at(N, T[:, k], n * a[:, None]) for k in range(3)]; return Geo(P, T, P[:, :2] + 0.6 * P[:, 2:], unit(N))


# ------------------------------------------------------------------------------------------------------------------ cliffs
def cells2(q, seed, n=None):
    """Jittered cells in the plane: distance to the nearest and second nearest centre, centre, random numbers of the cell."""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed); lo, hi = np.floor(q.min(0)) - 2, np.ceil(q.max(0)) + 2; X, Y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing='ij'); C = np.stack([X, Y], -1).reshape(-1, 2) + 0.5 + r.uniform(-0.38, 0.38, (X.size, 2)); R = r.random((len(C), 4)); d, i = cKDTree(C).query(q, k=2); return d[:, 0], d[:, 1], q - C[i[:, 0]], R[i[:, 0]]


def cliff_field(seed, W, H, dip=0.12):
    """Wall of jointed rock. Local axes: u along the dipping beds, w across them; the wall faces -y."""
    r = np.random.default_rng(seed); led = [(H * a + r.uniform(-0.4, 0.4), r.uniform(0.40, 0.80), r.uniform(0, 40)) for a in (0.33, 0.62, 0.85)]; cd, sd = math.cos(dip), math.sin(dip); line = lambda a, b=0.0: np.stack([a, 0 * a + b, 0 * a], -1)

    def f(p):
        x, y, z = p.T; wx = x + 0.45 * noise(p * [0.45, 0, 0.45] + 3, seed) + 0.10 * noise(p * [2, 0, 2], seed + 21); wz = z + 0.45 * noise(p * [0.45, 0, 0.45] + 8, seed + 1) + 0.10 * noise(p * [2, 0, 2], seed + 22); u, w = wx * cd + wz * sd, wz * cd - wx * sd
        Y = 0.10 * z + 0.9 * noise(np.stack([x * 0.21, z * 0.14, 0 * x], -1), seed + 2)
        for wi, dp, ph in led: k = smooth(-0.35, 0.35, noise(line(u * 0.24 + ph), seed + 4)); Y = Y + dp * (0.05 + 1.2 * k) * smooth(-0.12, 0.12, w - wi - 0.35 * noise(line(u * 0.5 + ph), seed + 3))              # beds step back, but not all along the wall
        for (su, sw, amp, tl, cr) in ((2.9, 3.3, 1.15, 0.24, 0.24), (1.25, 1.6, 0.34, 0.22, 0.07), (0.50, 0.62, 0.085, 0.18, 0.0)):          # blocks between the joints: every one has its own depth and tilt
            off = np.floor(w / sw) * 0.37; q = np.stack([u / su + off, w / sw], -1); d1, d2, o, R = cells2(q, seed + int(su * 100)); Y = Y + amp * (R[:, 0] - 0.5) + tl * ((R[:, 1] - 0.5) * 1.6 * o[:, 0] * su + (R[:, 2] - 0.62) * o[:, 1] * sw) + (cr * np.exp(-((d2 - d1) / 0.055) ** 2) if cr else 0)
        end = np.abs(x) + 0.45 * noise(np.stack([z * 0.6, np.sign(x) * 3, 0 * x], -1), seed + 7); Y = Y + 0.075 * fbm(p * 1.7, 4, seed + 5) + 0.045 * (ridged(p * [2.2, 2.2, 1.6], 3, seed + 6) - 0.3) + 6.0 * smooth(W / 2 - 1.3, W / 2 + 0.2, end) ** 1.6
        d1, d2, o, R = cells2(np.stack([u / 3.0, 0 * u], -1), seed + 31); top = H * (0.89 + 0.13 * noise(line(x * 0.27), seed + 8) + 0.09 * (R[:, 0] - 0.5)) - 0.30 * H * smooth(W / 2 - 2.8, W / 2 - 0.2, np.abs(x)) * (0.5 + 1.0 * R[:, 1]) + 0.20 * fbm(p * 0.9, 3, seed + 9) + 0.12 * y + 0.10 * o[:, 0]
        return smax(np.stack([(Y - y) * 0.85, z - top]), 0.06)
    return f


def cliff(name, seed, W=12.0, H=8.0, depth=3.6, tris=3200, lod1=800, dip=0.12):
    f = cliff_field(seed, W, H, dip); lo, hi = np.array([-W / 2 - 0.5, -2.6, -0.6]), np.array([W / 2 + 0.5, depth, H * 1.16]); V, F, field = polygonise(f, lo, hi, 0.09); c = V[F]; back = (c[..., 1] > depth - 0.12).any(1) | (c[..., 2] < -0.50).any(1) | (np.abs(c[..., 0]) > W / 2 + 0.40).any(1); F = F[~back]; V, F = biggest(V, F, 1); out = []
    for lod, n in enumerate((tris, lod1)):
        P, T = decimate(V, F, n); g, src = finish_mesh(P, T, (72, 30)[lod], 42); paint(g, field, 2.2, seed, moss=0.75, lichen=0.5, soil=0.45, height=H * 0.55, dist=2.0, base=0.86); out.append(Prop(name + ('_lod1' if lod else '')).add('T_rock', g))
    return out


# ------------------------------------------------------------------------------------------------------------------- scree
def pebble(r, size, n=11):
    """Small convex stone with flat faces."""
    from scipy.spatial import HalfspaceIntersection, ConvexHull
    g = np.arange(n) + 0.5; ph = g * 2.39996 + r.uniform(0, 6); z = 1 - 2 * g / n; N = unit(np.stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z], 1) + r.normal(0, 0.28, (n, 3))); h = np.array(size) / 2; D = np.linalg.norm(N * h, axis=1) * r.uniform(0.80, 1.08, n)
    V = HalfspaceIntersection(np.column_stack([N, -D]), np.zeros(3)).intersections; key = np.unique(np.round(V / (max(size) * 0.05)).astype(int), axis=0, return_index=True)[1]; V = V[np.sort(key)]; c = ConvexHull(V); F = c.simplices.copy(); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); flip = (fn * c.equations[:, :3]).sum(1) < 0; F[flip] = F[flip][:, ::-1]; return V, F


def scree(name, seed=6, n=15):
    r = np.random.default_rng(seed); G = []; spots = []
    for i in range(n):
        s = (0.36, 0.30, 0.26, 0.22)[i] if i < 4 else r.uniform(0.09, 0.19)
        for _ in range(200):
            x, y = r.normal(0, 0.46), r.normal(0, 0.27)
            if all(math.hypot(x - a, y - b) > (s + c) * 0.48 for a, b, c in spots): break
        spots.append((x, y, s)); V, F = pebble(r, (s * r.uniform(0.9, 1.2), s * r.uniform(0.7, 1.0), s * r.uniform(0.50, 0.75)), 12 if s > 0.2 else 9); V = V @ rot(UP, r.uniform(0, 6.28)).T @ rot((1, 0, 0), r.normal(0, 0.25)).T; V[:, 2] -= V[:, 2].min() + s * 0.13; V[:, :2] += [x, y]; g, _ = finish_mesh(V, F, 5, 30); g.UV += r.uniform(0, 4, 2); g.C[:, :3] = r.uniform(0.80, 1.0) * np.array([1, r.uniform(0.96, 1.0), r.uniform(0.90, 1.0)]); G.append(g)
    g = merge(G); t = g.C[:, :3].copy(); paint(g, None, 0.35, seed, moss=0.35, lichen=0.45, soil=0.5, height=0.20, dist=0.5); g.C[:, :3] *= t; return [Prop(name).add('T_rock', g)]


# -------------------------------------------------------------------------------------------------------------------- wood
WOOD = 'T_plaster__cfa676'                                               # sawn wood: rings through vertex colours


def saw_cut(P, axis, seed, radii=(1.0, 0.86, 0.55, 0.25), fresh=1.0, bark=0.55):
    """Sawn face with year rings on the ring of points P (closed, first point not repeated)."""
    r = np.random.default_rng(seed); c = P.mean(0) + (P[0] - P.mean(0)) * 0.0; axis = unit(axis); n = len(P); c = c + (P - c).mean(0) + unit(np.cross(axis, UP + 0.01)) * np.linalg.norm(P - c, axis=1).mean() * r.normal(0, 0.08); V = np.vstack([c + (P - c) * q for q in radii] + [c[None]]); m = len(radii); F = []
    for k in range(m - 1): F += [[k * n + j, k * n + (j + 1) % n, (k + 1) * n + (j + 1) % n] for j in range(n)] + [[k * n + j, (k + 1) * n + (j + 1) % n, (k + 1) * n + j] for j in range(n)]
    F += [[(m - 1) * n + j, (m - 1) * n + (j + 1) % n, m * n] for j in range(n)]; x = unit(np.cross(UP, axis)) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0]); y = np.cross(axis, x); g = Geo(V, F, np.stack([V @ x, V @ y], 1), np.tile(axis, (len(V), 1))).orient(); tone = np.array([bark, 1.0, 0.74, 0.96, 0.72, 0.6][:m + 1]); tone[-1] = 0.62 if m < 4 else 0.9 * tone[m - 1]; w = np.repeat(tone, [n] * m + [1])[:, None] * (1 + r.normal(0, 0.05, (len(V), 1))); g.C[:, :3] = np.clip(w * np.array([1, 0.97, 0.93]) * (0.75 + 0.25 * fresh), 0, 1); return g


def moss_on(g, seed, amount, m=0.4, col=(0.50, 0.86, 0.26)):
    """Moss on the upper side of bark."""
    w = (amount * smooth(0.15, 0.75, g.N[:, 2] + 0.7 * fbm(g.P / m * 1.6, 3, seed)))[:, None]; g.C[:, :3] = g.C[:, :3] * (1 - w) + g.C[:, :3].mean(1, keepdims=True) * np.array(col) * 1.25 * w


def shade_wood(p, dist=0.6, lo=0.34, ground=0.0):
    occ = [(g.P, g.F, 1.0) for g in p.parts.values()]
    for g in p.parts.values(): g.C[:, :3] = np.clip(g.C[:, :3] * (lo + (1.08 - lo) * ray_ao(g.P, g.N, occ, dist=dist, samples=40, bias=0.012, up=0.3, ground=ground))[:, None], 0, 1)
    return p


def stub(o, d, L, r0, seed, sides=5):
    """Broken branch: a short bark tube with a splintered pale end."""
    r = np.random.default_rng(seed); d = unit(d); P = np.array([o, o + d * L * 0.6, o + d * L + UP * L * 0.05]); t = tube(P, [r0 * 1.35, r0, r0 * 0.8], sides, cap=False); end = t.P[-(sides + 1):-1]; x = unit(P[2] - P[1]); tip = P[2] + x * r0 * 1.2; V = np.vstack([end, tip[None]]); F = [[j, (j + 1) % sides, sides] for j in range(sides)]; g = Geo(V, F, V[:, :2]); g.N = unit(V - P[2] + x * r0); g.orient(); g.C[:, :3] = 0.8; return t, g


def log(name, seed, L, r0, r1, sides=11, rings=9, stubs=4, moss=0.5, broken=(False, False), bend=0.05, flare=0.0):
    """Tree trunk on the ground along X."""
    r = np.random.default_rng(seed); q = np.linspace(0, 1, rings); R = (r0 + (r1 - r0) * q) * (1 + flare * np.exp(-q / 0.06)); P = np.column_stack([(q - 0.5) * L, bend * L * np.sin(q * 3.0) * 0.5 + 0.02 * np.sin(q * 11), R * 0.80]); ph = r.uniform(0, 6)
    p = Prop(name); k0 = r.integers(1, rings - 1, 3); g = tube(P, R, sides, wobble=lambda k, a: 1 + 0.05 * np.cos(3 * a + ph + q[k] * 5) + 0.035 * np.cos(5 * a - q[k] * 9) + (0.10 * np.cos(a - ph * k) if k in k0 else 0), cap=False); p.add('T_bark', g)
    for e, br in enumerate(broken):
        i0 = 0 if not e else (rings - 1) * (sides + 1); ring = slice(i0, i0 + sides); ax = unit(P[0] - P[1]) if not e else unit(P[-1] - P[-2])
        if br:                                                            # torn end: long splinters around a dark core
            j = r.uniform(0.05, 0.55, sides) * np.where(np.arange(sides) % 2, 1.2, 0.35); T = p.parts['T_bark']; T.P[i0:i0 + sides + 1] += ax * np.append(j, j[0])[:, None]; rim = T.P[ring].copy(); c = P[0 if not e else -1]; inner = c + (rim - c) * 0.72 - ax * 0.12; V = np.vstack([rim, inner, (c - ax * 0.10)[None]]); F = [[a, (a + 1) % sides, sides + (a + 1) % sides] for a in range(sides)] + [[a, sides + (a + 1) % sides, sides + a] for a in range(sides)] + [[sides + a, sides + (a + 1) % sides, 2 * sides] for a in range(sides)]
            h = Geo(V, F, np.column_stack([V[:, 1], V[:, 0]])); h.N = unit(np.vstack([np.tile(ax, (sides, 1)), unit(c - inner) * 0.6 + ax, ax[None]])); h.orient(); h.C[sides:, :3] = 0.55; h.C[:sides, :3] = 0.9; p.add(WOOD, h)
        else: p.add(WOOD, saw_cut(p.parts['T_bark'].P[ring], ax, seed + e, fresh=0.8 - 0.3 * moss))
    for i in range(stubs):
        t = r.uniform(0.12, 0.92); a = r.uniform(-0.4, 3.5); c = np.array([np.interp(t, q, P[:, k]) for k in range(3)]); rr = np.interp(t, q, R); d = unit(np.array([0.35, math.cos(a), max(math.sin(a), -0.1)])); s, w = stub(c + d * rr * 0.75, d, r.uniform(0.10, 0.34), rr * r.uniform(0.14, 0.24), seed + i, 5); p.add('T_bark', s); p.add(WOOD, w)
    if moss: moss_on(p.parts['T_bark'], seed, moss)
    return [shade_wood(p)]


def pile(name, seed=5):
    """Stacked logs, sawn ends towards the camera, held by four stakes."""
    r = np.random.default_rng(seed); p = Prop(name); rows = []; n0 = 5; R = r.uniform(0.155, 0.205, n0); x = np.concatenate([[0], np.cumsum(np.sqrt(4 * R[:-1] * R[1:]))]); x -= x.mean(); c = [(x[i], R[i] + 0.10, R[i]) for i in range(n0)]; rows.append(c)
    for lv in range(2):                                                   # every upper log rests on two lower ones
        up = []
        for (x0, z0, a), (x1, z1, b) in zip(rows[-1][:-1], rows[-1][1:]):
            q = r.uniform(0.15, 0.205); d = math.hypot(x1 - x0, z1 - z0); A, B = a + q, b + q; t = (A * A - B * B + d * d) / (2 * d); h = math.sqrt(max(A * A - t * t, 1e-4)); ux, uz = (x1 - x0) / d, (z1 - z0) / d; up.append((x0 + ux * t - uz * h, z0 + uz * t + ux * h, q))
        rows.append(up)
    L = 2.3; all_ = [c for row in rows for c in row]
    for i, (x0, z0, q) in enumerate(all_):
        y0 = -L / 2 + r.normal(0, 0.06); l = L + r.normal(0, 0.08); sd = 10; P = np.array([[x0, y0, z0], [x0, y0 + l, z0]]); ph = r.uniform(0, 6); t = tube(P, [q, q * 0.95], sd, wobble=lambda k, a: 1 + 0.035 * np.cos(2 * a + ph) + 0.03 * np.cos(5 * a + ph * 2), cap=False); t.UV += r.uniform(0, 1, 2) * [0, 1]; t.C[:, :3] = r.uniform(0.82, 1.0); p.add('T_bark', t); k = r.uniform(0.84, 1.0)
        for ring, ax, rad in ((t.P[:sd], [0, -1.0, 0], (1.0, 0.86, 0.45)), (t.P[-(sd + 1):-1], [0, 1.0, 0], (1.0,))): g = saw_cut(ring, ax, seed + i, rad); g.C[:, :3] *= k * np.array([1, r.uniform(0.94, 1.0), r.uniform(0.88, 1.0)]); p.add(WOOD, g)
    w = max(abs(c[0]) + c[2] for c in rows[0])
    for sx in (-1, 1):
        for y in (-0.72, 0.72): p.add('T_bark', tube(np.array([[sx * (w + 0.05), y, -0.2], [sx * (w + 0.065), y, 0.6], [sx * (w + 0.09), y, 1.05]]), [0.040, 0.037, 0.033], 6))
    for y in (-0.72, 0.72): p.add('T_bark', tube(np.array([[-w - 0.15, y, 0.045], [w + 0.15, y, 0.05]]), [0.06, 0.055], 6))
    return [shade_wood(p, dist=0.7)]


def stump(name, seed=9):
    r = np.random.default_rng(seed); z = np.array([-0.12, 0.0, 0.07, 0.16, 0.30, 0.46]); n = 20; ph = r.uniform(0, 6); w = np.array([1.0, 1.0, 0.85, 0.55, 0.28, 0.16]); lob = lambda k, a: 1 + w[k] * (0.30 * np.cos(5 * a + ph) + 0.16 * np.cos(3 * a - ph) + 0.08 * np.cos(8 * a)); R = 0.27 * (1 + 0.95 * np.exp(-np.clip(z, 0, None) / 0.11)); P = np.column_stack([0.02 * z, 0 * z, z]); g = tube(P, R, n, wobble=lob, cap=False)
    top = g.P[-(n + 1):]; top[:, 2] += 0.10 * top[:, 0] - 0.05 * top[:, 1]; p = Prop(name).add('T_bark', g); ring = p.parts['T_bark'].P[-(n + 1):-1]; cut = saw_cut(ring, unit(np.array([-0.10, 0.05, 1.0])), seed, (1.0, 0.90, 0.72, 0.50, 0.26), fresh=0.55); cut.C[:, :3] *= 0.92; p.add(WOOD, cut)
    for i in range(5):                                                    # roots that run out into the ground
        a = (i * 2 * math.pi - ph) / 5 + r.normal(0, 0.10); d = np.array([math.cos(a), math.sin(a), 0]); s = np.array([-d[1], d[0], 0]); L = r.uniform(0.40, 0.75); b = r.normal(0, 0.25); Q = smooth_path([d * 0.30 + UP * 0.07, d * (0.30 + L * 0.5) + s * b * L * 0.4 + UP * 0.015, d * (0.30 + L) + s * b * L - UP * 0.07], 5); p.add('T_bark', tube(Q, [0.085, 0.070, 0.052, 0.036, 0.018], 6, cap=False))
    moss_on(p.parts['T_bark'], seed, 0.75, 0.35); return [shade_wood(p, dist=0.5)]


def roots(name, seed=15):
    """Roots laid bare across the trail (they run along Y): wavy, forking, and sinking into the ground at both ends."""
    r = np.random.default_rng(seed); p = Prop(name); main = []; m = 11; t = np.linspace(0, 1, m)
    for i in range(5):
        x0 = (i - 2) * 0.46 + r.normal(0, 0.07); L = r.uniform(1.9, 2.6); k = r.uniform(0, 6, 3); a = -math.pi / 2 + (i - 2) * 0.10 + r.normal(0, 0.12) + 0.42 * np.sin(k[0] + t * 5.2) + 0.22 * np.sin(k[1] + t * 11); P = np.zeros((m, 3)); P[0] = [x0 - 0.10 * (i - 2), L * 0.5, 0]
        for j in range(1, m): P[j, :2] = P[j - 1, :2] + np.array([math.cos(a[j]), math.sin(a[j])]) * L / (m - 1)
        R = r.uniform(0.050, 0.078) * (1 - 0.42 * t) * (1 + 0.12 * np.sin(k[2] + t * 17)); P[:, 2] = R * (0.42 + 0.50 * np.sin(k[1] * 2 + t * 8.5)) - (R + 0.02) * 1.9 * (smooth(0.26, 0.0, t) + smooth(0.72, 1.0, t)); main.append((P, R)); p.add('T_bark', tube(P, R, 6, wobble=lambda q, b: 1 + 0.10 * np.cos(3 * b + q) + 0.05 * np.cos(2 * b - q), cap=False))
    for i, j0, j1, sd in ((0, 2, 6, 1), (1, 3, 7, 1), (2, 2, 5, -1), (3, 3, 6, 1), (4, 4, 8, -1), (2, 6, 9, 1)):                    # forks that grow into the neighbour
        A, Ra = main[i]; B, Rb = main[min(max(i + sd, 0), 4)]; a, b = A[j0], B[j1]; u = np.linspace(0, 1, 6)[:, None]; w = u * u * (3 - 2 * u); Q = a + (b - a) * np.concatenate([w, u, u], 1) + 0.05 * np.sin(u * 9 + i) * np.array([1.0, 0, 0]) * u * (1 - u) * 4; q = u[:, 0]; R = Ra[j0] * (0.62 - 0.20 * q); Q[:, 2] = R * (0.25 + 0.45 * np.sin(i * 2 + q * 6)) * (1 - q * 0.6) - 0.010 * q; p.add('T_bark', tube(Q, R, 5, cap=False))
    moss_on(p.parts['T_bark'], seed, 0.40, 0.4); return [shade_wood(p, dist=0.3, lo=0.42)]


def icicles(name, seed=7, W=1.7, n=16):
    """Icicles below an edge. Origin: middle of the edge they hang from; everything is below it."""
    r = np.random.default_rng(seed); G = []; x = np.sort(np.linspace(-0.45, 0.45, n) + r.normal(0, 0.012, n)) * W
    for i, a in enumerate(x):
        L = (0.16 + 0.62 * r.random() ** 1.6) * (1 - 0.55 * (abs(a) / (W / 2)) ** 2) * (1.25 if i % 4 == 1 else 0.8); q = 0.020 + 0.040 * L; y = r.normal(0, 0.022); k = 5 if L > 0.3 else 4; t = np.array([0, 0.14, 0.42, 0.72, 1.0]) if k == 5 else np.array([0, 0.2, 0.6, 1.0]); P = np.column_stack([a + r.normal(0, 0.006, k), np.full(k, y), -0.035 - t * L]); f = np.interp(t, [0, 0.14, 0.42, 0.72, 1.0], [1.25, 1.0, 0.74, 0.44, 0.03]) * r.uniform(0.9, 1.12, k)
        g = tube(P, q * f, 6 if L > 0.4 else 5, cap=False); g.C[:, :3] = np.interp(-g.P[:, 2], [0.03, 0.03 + L], [0.80, 1.0])[:, None] * np.array([0.92, 0.98, 1.0]); G.append(g)
    m = 17; q = np.linspace(-1, 1, m); P = np.column_stack([q * W * 0.52, 0.010 * np.sin(q * 9), -0.040 + 0.006 * np.sin(q * 13)]); R = (0.052 + 0.010 * np.sin(q * 11 + 1) + r.uniform(0, 0.010, m)) * np.sqrt(np.clip(1.01 - q ** 2, 0.01, 1)) ** 0.7; g = tube(P, R, 7, cap=True); g.C[:, :3] = [0.88, 0.95, 1.0]; G.append(g); return [Prop(name).add('T_ice', merge(G))]


# ------------------------------------------------------------------------------------------------------------------- props
ROCKS = {
    'rock_a': dict(seed=3, size=(1.05, 0.85, 0.74), tris=520, lod1=130, kind='blocky', planes=8, chips=16, cracks=2, round_=0.018, chip=(0.03, 0.13), bite=2, base=0.22),
    'rock_b': dict(seed=11, size=(1.35, 1.05, 0.78), tris=520, lod1=130, kind='round', planes=15, chips=12, round_=0.035, cracks=1, bite=3, chip=(0.02, 0.08), base=0.22),
    'rock_c': dict(seed=17, size=(1.60, 1.15, 0.46), tris=520, lod1=150, kind='slab', planes=8, chips=20, strata=0.045, cracks=1, bite=1, base=0.25),
    'rock_d': dict(seed=23, size=(0.95, 0.85, 1.10), tris=600, lod1=150, kind='blocky', planes=10, chips=18, cracks=1, joint=1, round_=0.02, base=0.18, split=(unit(np.array([1.0, 0.25, 0.12])), 0.045, 0.07, np.array([0, 1.0, 0]))),
    'rock_e': dict(seed=31, size=(0.60, 0.46, 0.60), tris=340, lod1=90, kind='blocky', planes=8, chips=10, cracks=0, round_=0.018, bite=4, lean=0.35, base=0.22),
    'rock_f': dict(seed=41, size=(0.42, 0.34, 0.27), tris=260, lod1=70, kind='round', planes=14, chips=8, round_=0.035, cracks=0, bite=2, chip=(0.02, 0.07), base=0.22),
    'boulder_a': dict(seed=51, size=(4.3, 3.5, 3.1), tris=1900, lod1=460, kind='round', planes=13, chips=30, round_=0.014, cracks=3, bite=4, chip=(0.015, 0.09), base=0.16, rough=0.015),
    'boulder_b': dict(seed=62, size=(5.6, 3.9, 3.5), tris=2300, lod1=560, kind='blocky', planes=9, chips=34, round_=0.012, cracks=2, joint=1, bite=2, chip=(0.02, 0.10), base=0.16, strata=0.010, rough=0.015, split=(unit(np.array([1.0, 0.35, 0.10])), 0.13, 0.05, np.array([0, 1.0, 0]))),
    'boulder_c': dict(seed=73, size=(3.1, 2.7, 4.6), tris=2000, lod1=480, kind='blocky', planes=10, chips=34, round_=0.012, cracks=3, bite=3, chip=(0.02, 0.10), lean=0.16, base=0.14, strata=0.012, rough=0.015),
}
SNOWY = {
    'rock_snow_a': dict(seed=84, size=(1.30, 1.05, 0.80), tris=440, lod1=130, kind='blocky', planes=9, chips=16, cracks=1, round_=0.02, bite=1, base=0.22, snow=(0.15, 0.060)),
    'rock_snow_b': dict(seed=95, size=(1.75, 1.35, 1.35), tris=520, lod1=150, kind='round', planes=14, chips=16, cracks=2, round_=0.03, bite=2, base=0.18, snow=(0.20, 0.080)),
}
MAKE = {**{k: (lambda k=k: stone(k, **ROCKS[k])) for k in ROCKS}, **{k: (lambda k=k: stone(k, **SNOWY[k])) for k in SNOWY},
        'cliff_a': lambda: cliff('cliff_a', 101), 'cliff_b': lambda: cliff('cliff_b', 118, dip=-0.20, H=7.4), 'scree_a': lambda: scree('scree_a'),
        'log_a': lambda: log('log_a', 4, 3.4, 0.215, 0.165, stubs=4, moss=0.45), 'log_b': lambda: log('log_b', 12, 4.8, 0.27, 0.17, sides=12, rings=12, stubs=6, moss=0.9, broken=(True, True), bend=0.09, flare=0.25),
        'log_pile_a': lambda: pile('log_pile_a'), 'stump_a': lambda: stump('stump_a'), 'roots_a': lambda: roots('roots_a'), 'icicles_a': lambda: icicles('icicles_a')}
ALL = ['rock_a', 'rock_b', 'rock_c', 'rock_d', 'rock_e', 'rock_f', 'boulder_a', 'boulder_b', 'boulder_c', 'cliff_a', 'cliff_b', 'scree_a', 'log_a', 'log_b', 'log_pile_a', 'stump_a', 'roots_a',
       'rock_snow_a', 'rock_snow_b', 'icicles_a']


def build(names):
    """Props are cached in WORK/props as pickles, so the long list can be built in several short runs."""
    import pickle; os.makedirs(os.path.join(WORK, 'props'), exist_ok=True); out = []
    for n in names:
        f = os.path.join(WORK, 'props', n + '.pkl')
        if '--keep' in sys.argv and os.path.exists(f): out += pickle.load(open(f, 'rb')); continue
        t = time.time(); ps = MAKE[n](); pickle.dump(ps, open(f, 'wb')); out += ps; print(f"{n}: {' / '.join(str(p.tris) for p in ps)} tris, {time.time() - t:.1f} s", flush=True)
    return out, {}


if __name__ == '__main__':
    props, img = build([a for a in sys.argv[1:] if a[0] != '-'] or ALL)
    write_glb(os.path.join(ROOT, 'tmp', 'nature', 'rocks.glb'), props, img)
