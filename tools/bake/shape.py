"""Mesh builder for architecture, street furniture and ramps (plain numpy, no Blender). Exact dimensions in metres.

Axes: x to the right along the front, y into the picture (the camera and the street are at y < 0), z up. The game turns this
into its own axes when the kit is written. `with b.at(...)` nests transforms:

    b = B('house', seed=3)
    b.wall(0, 6, 0, 9, y=0, holes=[(1, 2, 0.9, 2.6)], mat=wall)
    with b.at(y=8, rot=-90): b.wall(0, 8, 0, 9, 0, [], wall)      # left side wall: x runs from the back (0) to the street (8)
"""
import math
from contextlib import contextmanager
import numpy as np


def T(x=0, y=0, z=0): m = np.eye(4); m[:3, 3] = (x, y, z); return m
def R(axis, deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a); m = np.eye(4); i, j = {'x': (1, 2), 'y': (2, 0), 'z': (0, 1)}[axis]; m[i, i] = m[j, j] = c; m[i, j] = -s; m[j, i] = s; return m
def SC(k): m = np.eye(4); m[[0, 1, 2], [0, 1, 2]] = k; return m


class B:
    def __init__(s, name, seed=1):
        s.name = name; s.v = []; s.f = []; s.mi = []; s.uv = []; s.rn = []; s.sm = []; s.mats = []; s.idx = {}; s.M = np.eye(4); s.flipped = False; s.r = np.random.default_rng(seed); s.extras = {}; s.anim = []; s._an = (0.0, 0.0, 0.0)

    # ---- transforms and materials
    @contextmanager
    def at(s, x=0, y=0, z=0, rot=0, rx=0, ry=0, scale=1, m=None):
        """rot turns about z (counter-clockwise from above), rx/ry tilt. A mirrored scale keeps the faces the right way round."""
        old, of = s.M, s.flipped; k = m if m is not None else T(x, y, z) @ R('z', rot) @ R('y', ry) @ R('x', rx) @ SC(scale); s.M = old @ k; s.flipped = np.linalg.det(s.M[:3, :3]) < 0
        try: yield s
        finally: s.M, s.flipped = old, of

    @contextmanager
    def moving(s, wind=0.0, hop=0.0, wave=0.0):
        """Everything built inside moves in the game: wind (leaves, cloth, flags), hop (people jump up and down), wave (arms swing sideways).
        Each is a weight 0..1 or a function of the local point (x, y, z) → weight."""
        old = s._an; s._an = (wind, hop, wave)
        try: yield s
        finally: s._an = old

    def mat(s, m):
        if m.name not in s.idx: s.idx[m.name] = len(s.mats); s.mats.append(m)
        return s.idx[m.name]

    # ---- faces
    def face(s, pts, mat, uv=None, rnd=None, flip=False, smooth=0):
        """Planar polygon, counter-clockwise seen from its visible side. smooth: non-zero ids share soft normals."""
        i = len(s.v); M = s.M
        for p in pts:
            s.v.append((M[0, 0] * p[0] + M[0, 1] * p[1] + M[0, 2] * p[2] + M[0, 3], M[1, 0] * p[0] + M[1, 1] * p[1] + M[1, 2] * p[2] + M[1, 3], M[2, 0] * p[0] + M[2, 1] * p[1] + M[2, 2] * p[2] + M[2, 3]))
            s.anim.append(tuple(float(a(p)) if callable(a) else a for a in s._an))
        k = list(range(i, i + len(pts))); uv = list(uv) if uv is not None else [(0.0, 0.0)] * len(pts)
        if flip != s.flipped: k.reverse(); uv.reverse()
        s.f.append(k); s.mi.append(s.mat(mat)); s.uv.append(uv); s.rn.append(float(s.r.random()) if rnd is None else float(rnd)); s.sm.append(smooth)

    def quad(s, a, b, c, d, mat, rnd=None, smooth=0): s.face((a, b, c, d), mat, ((0, 0), (1, 0), (1, 1), (0, 1)), rnd, False, smooth)     # a = lower left seen from the front

    def box(s, x0, x1, y0, y1, z0, z1, mat, skip='', bev=0.0):
        """Axis-parallel box; skip: letters of faces to leave out (f front, b back, l left, r right, t top, u underside). bev: chamfer."""
        if bev: return s.bevbox(x0, x1, y0, y1, z0, z1, mat, bev, skip)
        p = ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
        for k, i in (('f', (0, 1, 5, 4)), ('r', (1, 2, 6, 5)), ('b', (2, 3, 7, 6)), ('l', (3, 0, 4, 7)), ('t', (4, 5, 6, 7)), ('u', (3, 2, 1, 0))):
            if k not in skip: s.quad(p[i[0]], p[i[1]], p[i[2]], p[i[3]], mat)

    def bevbox(s, x0, x1, y0, y1, z0, z1, mat, c, skip=''):
        """Box with chamfered front corners and top edges (c metres): catches the light like a real edge."""
        c = min(c, (x1 - x0) * .45, (y1 - y0) * .45, (z1 - z0) * .45); a = ((x0, y0 + c), (x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1), (x0, y1)); zt = z1 - c
        for i in range(6):
            if (i == 4 and 'b' in skip) or (i == 3 and 'r' in skip) or (i == 5 and 'l' in skip): continue
            p, q = a[i], a[(i + 1) % 6]; s.quad((*p, z0), (*q, z0), (*q, zt), (*p, zt), mat)
        if 't' not in skip:
            t = ((x0 + c, y0 + c), (x1 - c, y0 + c), (x1 - c, y1), (x0 + c, y1)); s.quad((*a[1], zt), (*a[2], zt), (*t[1], z1), (*t[0], z1), mat); s.quad((*a[3], zt), (*a[4], zt), (*t[2], z1), (*t[1], z1), mat); s.quad((*a[5], zt), (*a[0], zt), (*t[0], z1), (*t[3], z1), mat); s.face(((*a[0], zt), (*a[1], zt), (*t[0], z1)), mat); s.face(((*a[2], zt), (*a[3], zt), (*t[1], z1)), mat); s.quad((*t[0], z1), (*t[1], z1), (*t[2], z1), (*t[3], z1), mat)
        if 'u' not in skip: s.face([(*p, z0) for p in a[::-1]], mat)

    def prism(s, poly, d0, d1, mat, axis='y', caps='both', cap_mat=None, smooth=0):
        """Polygon extruded from d0 to d1 (d0 < d1). axis 'y': points (x, z), counter-clockwise seen from the street; 'x': (y, z) counter-clockwise
        seen from the right; 'z': (x, y) counter-clockwise seen from above. caps: 'both' | 'near' (street side / right / top) | 'none'."""
        P = {'y': lambda p, d: (p[0], d, p[1]), 'x': lambda p, d: (d, p[0], p[1]), 'z': lambda p, d: (p[0], p[1], d)}[axis]; n = len(poly); near, far = (d0, d1) if axis == 'y' else (d1, d0); cm = cap_mat or mat
        for i in range(n): a, b = poly[i], poly[(i + 1) % n]; s.quad(P(b, near), P(a, near), P(a, far), P(b, far), mat, smooth=smooth)
        if caps != 'none': s.face([P(p, near) for p in poly], cm, [(p[0], p[1]) for p in poly])
        if caps == 'both': s.face([P(p, far) for p in poly[::-1]], cm)

    def tube(s, pts, r, mat, n=6, caps=False, closed=False):
        """Round bar along a polyline; r: radius or list of radii."""
        P = np.asarray(pts, float); m = len(P); rings = []; prev = None
        for i in range(m):
            a = P[i - 1] if i or closed else P[i]; b = P[(i + 1) % m] if i < m - 1 or closed else P[i]; t = b - a; t = t / (np.linalg.norm(t) + 1e-12); u = np.cross(t, (0, 0, 1.0)) if prev is None else prev - t * (prev @ t); L = np.linalg.norm(u); u = u / L if L > 1e-4 else np.cross(t, (0, 1.0, 0)) / max(1e-9, np.linalg.norm(np.cross(t, (0, 1.0, 0)))); prev = u; w = np.cross(t, u); q = r[i] if isinstance(r, (list, tuple, np.ndarray)) else r; k = np.arange(n) * 2 * math.pi / n; rings.append(P[i] + q * (np.cos(k)[:, None] * u + np.sin(k)[:, None] * w))
        sid = s._sid()
        for i in range(m if closed else m - 1):
            A, C = rings[i], rings[(i + 1) % m]
            for k in range(n): j = (k + 1) % n; s.quad(A[k], A[j], C[j], C[k], mat, smooth=sid)
        if caps: s.face(rings[0][::-1], mat); s.face(rings[-1], mat)

    def lathe(s, prof, mat, n=12, x=0, y=0, z=0, a0=0, a1=360):
        """Profile ((radius, height), …) from bottom to top (outside visible) turned around a vertical axis through (x, y)."""
        full = a1 - a0 >= 360; m = n if full else n + 1; k = np.radians(a0 + (a1 - a0) * np.arange(m) / n); c, q = np.cos(k), np.sin(k); P = [np.stack([x + r * c, y + r * q, np.full(m, z + h)], 1) for r, h in prof]; sid = s._sid()
        for i in range(len(P) - 1):
            for a in range(n):
                b = (a + 1) % m
                if prof[i][0] < 1e-6 and prof[i + 1][0] < 1e-6: continue
                if prof[i][0] < 1e-6: s.face((P[i][a], P[i + 1][b], P[i + 1][a]), mat, smooth=sid)
                elif prof[i + 1][0] < 1e-6: s.face((P[i][a], P[i][b], P[i + 1][a]), mat, smooth=sid)
                else: s.quad(P[i][a], P[i][b], P[i + 1][b], P[i + 1][a], mat, smooth=sid)

    def blob(s, x, y, z, rx, ry, rz, mat, seed=0, rough=0.25, n=10, m=7):
        """Lumpy closed form (bushes, sacks, stones): an ellipsoid with a noisy surface."""
        q = np.random.default_rng(seed); ph = q.uniform(0, 6.28, (4, 3)); fr = q.uniform(1.5, 4.0, (4, 3)); sid = s._sid(); rows = []
        for i in range(m + 1):
            t = math.pi * i / m; row = []
            for j in range(n): a = 2 * math.pi * j / n; d = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)]); k = 1 + rough * float(np.mean(np.sin(fr @ d * 2 + ph[:, 0]))); row.append((x + d[0] * rx * k, y + d[1] * ry * k, z + d[2] * rz * k))
            rows.append(row)
        for i in range(m):
            for j in range(n):
                k = (j + 1) % n
                if i == 0: s.face((rows[0][0], rows[1][k], rows[1][j]), mat, smooth=sid)
                elif i == m - 1: s.face((rows[i][j], rows[i][k], rows[m][0]), mat, smooth=sid)
                else: s.quad(rows[i][j], rows[i][k], rows[i + 1][k], rows[i + 1][j], mat, smooth=sid)

    def sheet(s, f, nu, nv, mat, two_sided=False, uvs=(1, 1)):
        """Curved surface: f(u, v) → point for u, v in 0..1; visible side: u to the right, v up."""
        sid = s._sid(); P = [[f(i / nu, j / nv) for i in range(nu + 1)] for j in range(nv + 1)]
        for j in range(nv):
            for i in range(nu):
                q = (P[j][i], P[j][i + 1], P[j + 1][i + 1], P[j + 1][i]); t = [((i + a) / nu * uvs[0], (j + b) / nv * uvs[1]) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]; s.face(q, mat, t, 0.5, False, sid)
                if two_sided: s.face((q[0], q[3], q[2], q[1]), mat, (t[0], t[3], t[2], t[1]), 0.5, False, sid + 1)      # same diagonal as the front, so that the two sides never cut through each other

    def _sid(s): s._n = getattr(s, '_n', 0) + 2; return s._n

    # ---- walls with openings
    def wall(s, x0, x1, z0, z1, y, holes, mat, depth=0.2, reveal=None, top=None):
        """Front wall in the plane y (visible from -y). holes: (xa, xb, za, zb[, arch rise]); the reveals go `depth` into the wall.
        top: (x, z) points from left to right for a gable or curved parapet above the straight upper edge."""
        reveal = reveal or mat; xs = sorted({x0, x1, *[h[0] for h in holes], *[h[1] for h in holes]}); zs = sorted({z0, z1, *[h[2] for h in holes], *[h[3] for h in holes]} | ({0.0} if z0 < 0 < z1 else set())); xs = [v for v in xs if x0 <= v <= x1]; zs = [v for v in zs if z0 <= v <= z1]; ny = len(zs) - 1
        free = [[not any(h[0] - 1e-6 < (xs[i] + xs[i + 1]) / 2 < h[1] and h[2] < (zs[j] + zs[j + 1]) / 2 < h[3] for h in holes) for j in range(ny)] for i in range(len(xs) - 1)]; used = [[False] * ny for _ in free]
        for i in range(len(free)):                                            # merge cells: first upwards (never across street level), then sideways
            for j in range(ny):
                if used[i][j] or not free[i][j]: continue
                j1 = j
                while j1 + 1 < ny and free[i][j1 + 1] and not used[i][j1 + 1] and zs[j1 + 1] != 0.0: j1 += 1
                i1 = i
                while i1 + 1 < len(free) and all(free[i1 + 1][q] and not used[i1 + 1][q] for q in range(j, j1 + 1)): i1 += 1
                for a in range(i, i1 + 1):
                    for q in range(j, j1 + 1): used[a][q] = True
                s.quad((xs[i], y, zs[j]), (xs[i1 + 1], y, zs[j]), (xs[i1 + 1], y, zs[j1 + 1]), (xs[i], y, zs[j1 + 1]), mat)
        for h in holes:
            a, b, c, d = h[:4]; arch = h[4] if len(h) > 4 else 0; e = y + depth; s.quad((a, y, c), (a, e, c), (a, e, d - arch), (a, y, d - arch), reveal); s.quad((b, e, c), (b, y, c), (b, y, d - arch), (b, e, d - arch), reveal)
            if c > z0 + 1e-6: s.quad((a, y, c), (b, y, c), (b, e, c), (a, e, c), reveal)
            if not arch: s.quad((a, e, d), (b, e, d), (b, y, d), (a, y, d), reveal)
            else:
                p = arch_pts(a, b, d - arch, arch); m = len(p) // 2; sid = s._sid()
                for i in range(len(p) - 1): s.quad((p[i][0], e, p[i][1]), (p[i + 1][0], e, p[i + 1][1]), (p[i + 1][0], y, p[i + 1][1]), (p[i][0], y, p[i][1]), reveal, smooth=sid)
                for i in range(m): s.face(((a, y, d), (p[i][0], y, p[i][1]), (p[i + 1][0], y, p[i + 1][1])), mat)
                for i in range(m, len(p) - 1): s.face(((b, y, d), (p[i][0], y, p[i][1]), (p[i + 1][0], y, p[i + 1][1])), mat)
        if top: s.face([(x0, y, z1), (x1, y, z1)] + [(px, y, pz) for px, pz in top[::-1]], mat)

    def cornice(s, x0, x1, y, z, prof, mat, left=True, right=True):
        """Moulding along x. prof: (outwards, up) points from bottom to top, measured from the wall plane y; mitred returns at both ends."""
        for i in range(len(prof) - 1):
            (o0, h0), (o1, h1) = prof[i], prof[i + 1]; a0, a1 = (o0, o1) if left else (0, 0); b0, b1 = (o0, o1) if right else (0, 0); s.quad((x0 - a0, y - o0, z + h0), (x1 + b0, y - o0, z + h0), (x1 + b1, y - o1, z + h1), (x0 - a1, y - o1, z + h1), mat)
            if left: s.quad((x0 - o0, y + .02, z + h0), (x0 - o0, y - o0, z + h0), (x0 - o1, y - o1, z + h1), (x0 - o1, y + .02, z + h1), mat)
            if right: s.quad((x1 + o0, y - o0, z + h0), (x1 + o0, y + .02, z + h0), (x1 + o1, y + .02, z + h1), (x1 + o1, y - o1, z + h1), mat)

    def light(s, x, y, z, color='#ffd2a0', power=0.5, size=0.04, to=None):
        """A lamp that belongs to the model and shines on it in the bake (it is not visible itself). power 0.5 = light bulb, 26 = street lamp;
        size: radius (soft shadows); to=(x, y, z): a glowing line from the first point, e.g. a neon tube."""
        w = lambda p: tuple(float(v) for v in (s.M @ np.array([*p, 1.0]))[:3]); a = w((x, y, z)); s.lights = getattr(s, 'lights', []); s.lights.append((a, w(to) if to is not None else a, color, float(power), float(size)))

    # ---- result
    def mesh(s): return Mesh.from_builder(s)


class Mesh:
    """V (n, 3), tri (m, 3) corner indices into V, per triangle: poly, mat, rnd, uv (m, 3, 2), corner normals (m, 3, 3)."""
    @staticmethod
    def from_builder(b):
        s = Mesh(); s.name = b.name; s.mats = b.mats; s.extras = dict(b.extras); s.lights = list(getattr(b, 'lights', ())); s.anim = np.asarray(b.anim, np.float32); s.anim = s.anim if len(s.anim) and s.anim.any() else None; V = np.asarray(b.v, np.float64); tri, poly, uv = [], [], []
        for i, (f, t) in enumerate(zip(b.f, b.uv)):
            for q in (((0, 1, 2),) if len(f) == 3 else ((0, 1, 2), (0, 2, 3)) if len(f) == 4 else ears(V[f])): tri.append([f[k] for k in q]); uv.append([t[k] for k in q]); poly.append(i)
        s.V = V; s.tri = np.asarray(tri, np.int64); s.uv = np.asarray(uv, np.float64); s.poly = np.asarray(poly); s.mat = np.asarray(b.mi)[s.poly]; s.rnd = np.asarray(b.rn)[s.poly]; s.smooth = np.asarray(b.sm)[s.poly]; return s.clean()

    @staticmethod
    def from_arrays(name, V, tri, mats, mat=None, uv=None, rnd=None, smooth_angle=0):
        s = Mesh(); s.name = name; s.extras = {}; s.anim = None; s.V = np.asarray(V, float); s.tri = np.asarray(tri); n = len(s.tri); s.mats = mats; s.mat = np.zeros(n, int) if mat is None else np.asarray(mat); s.uv = np.zeros((n, 3, 2)) if uv is None else np.asarray(uv, float); s.rnd = np.zeros(n) if rnd is None else np.asarray(rnd, float); s.poly = np.arange(n); s.smooth = np.full(n, 1 if smooth_angle else 0); s.angle = smooth_angle or 50; return s.clean()

    angle = 50

    def clean(s):
        a, b, c = (s.V[s.tri[:, i]] for i in range(3)); n = np.cross(b - a, c - a); L = np.linalg.norm(n, axis=1); k = L > 1e-10; s.area = L[k] / 2; s.fn = n[k] / L[k][:, None]
        for q in ('tri', 'uv', 'poly', 'mat', 'rnd', 'smooth'): setattr(s, q, getattr(s, q)[k])
        s.weld(); return s

    def weld(s):
        """Shared vertex ids by position, then soft corner normals inside each smoothing group."""
        q = np.round(s.V * 5000).astype(np.int64); _, inv = np.unique(q, axis=0, return_inverse=True); s.w = inv.reshape(-1)[s.tri]; s.cn = np.repeat(s.fn[:, None], 3, 1).copy(); g = np.nonzero(s.smooth)[0]
        if len(g):
            key = s.w[g].astype(np.int64) * 100003 + s.smooth[g][:, None]; u, iv = np.unique(key.ravel(), return_inverse=True); acc = np.zeros((len(u), 3)); np.add.at(acc, iv, np.repeat(s.fn[g] * s.area[g][:, None], 3, 0)); m = acc[iv].reshape(-1, 3, 3); m /= np.linalg.norm(m, axis=-1, keepdims=True) + 1e-12; ok = (m * s.fn[g][:, None]).sum(-1) > math.cos(math.radians(s.angle)); s.cn[g] = np.where(ok[..., None], m, s.fn[g][:, None])

    def keep(s, k):
        for q in ('tri', 'uv', 'poly', 'mat', 'rnd', 'smooth', 'area', 'fn', 'w', 'cn', 'part', 'off'):
            if hasattr(s, q): setattr(s, q, getattr(s, q)[k])
        return s

    def moved(s, d): s.V = s.V + np.asarray(d, float); return s

    @staticmethod
    def join(ms, name='set'):
        """Several meshes in one (the materials are merged by name). .part tells which mesh a triangle came from."""
        o = Mesh(); o.name = name; o.extras = {}; o.mats = []; idx = {}; off = 0; po = 0; an = [m.anim if m.anim is not None else np.zeros((len(m.V), 3), np.float32) for m in ms]; o.anim = np.concatenate(an) if any(m.anim is not None for m in ms) else None; acc = {q: [] for q in ('tri', 'uv', 'poly', 'mat', 'rnd', 'smooth', 'area', 'fn', 'cn', 'w')}; V = []; part = []; wo = 0
        for i, m in enumerate(ms):
            for x in m.mats:
                if x.name not in idx: idx[x.name] = len(o.mats); o.mats.append(x)
            mp = np.array([idx[x.name] for x in m.mats]); V.append(m.V)
            for q in acc: acc[q].append({'tri': m.tri + off, 'poly': m.poly + po, 'mat': mp[m.mat], 'w': m.w + wo}.get(q, getattr(m, q)))
            off += len(m.V); po += m.poly.max() + 1; wo += m.w.max() + 1; part.append(np.full(len(m.tri), i))
        for q in acc: setattr(o, q, np.concatenate(acc[q]))
        o.V = np.concatenate(V); o.part = np.concatenate(part); return o


def ears(P):
    """Triangles of a planar polygon (ear clipping), as index triples."""
    n = len(P); N = np.zeros(3)
    for i in range(n): N += np.cross(P[i], P[(i + 1) % n])
    ax = int(np.argmax(np.abs(N))); q = np.delete(P, ax, 1); sg = np.sign(N[ax]) * (-1 if ax == 1 else 1); idx = list(range(n)); out = []; cr = lambda a, b, c: ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * sg; guard = 0
    while len(idx) > 3 and guard < 4000:
        guard += 1; best = None
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]; A = cr(q[a], q[b], q[c])
            if A <= 1e-12:
                if abs(A) <= 1e-12: best = k if best is None else best
                continue
            if any(cr(q[a], q[b], q[p]) >= -1e-12 and cr(q[b], q[c], q[p]) >= -1e-12 and cr(q[c], q[a], q[p]) >= -1e-12 for p in idx if p not in (a, b, c)): continue
            out.append((a, b, c)); idx.pop(k); break
        else:
            if best is None: break
            idx.pop(best)
    if len(idx) == 3: out.append(tuple(idx))
    return out


def arch_pts(a, b, z, h, n=10):
    """Points of an arch from the left springer to the right one; h = rise (half the width gives a semicircle)."""
    w = (b - a) / 2; c = (a + b) / 2
    if h >= w - 1e-6: return [(c - w * math.cos(math.pi * i / n), z + h * math.sin(math.pi * i / n)) for i in range(n + 1)]
    r = (w * w + h * h) / (2 * h); t = math.asin(min(1, w / r)); return [(c + r * math.sin(-t + 2 * t * i / n), z + h - r + r * math.cos(-t + 2 * t * i / n)) for i in range(n + 1)]


def pointed_arch(a, b, z, h, n=10):
    """Pointed (Seljuk / Ottoman) arch from two arcs."""
    c = (a + b) / 2; w = (b - a) / 2; r = (w * w + h * h) / (2 * w); out = []; t1 = math.asin(min(1, h / r))
    for i in range(n // 2 + 1): t = t1 * i / (n // 2); out.append((a + r - r * math.cos(t), z + r * math.sin(t)))
    return out + [(2 * c - x, zz) for x, zz in out[-2::-1]]


def scallop(x0, x1, z, n, depth, steps=6):
    """Lower edge of an awning or a carved board: n round teeth."""
    w = (x1 - x0) / n; return [(x0 + (i + k / steps) * w, z - depth * math.sin(math.pi * k / steps)) for i in range(n) for k in range(steps)] + [(x1, z)]
