"""Stones of the mountain kit (uludag): granite boulders, a cliff piece, the rideable slab; and their materials (granite, moss, earth)."""
import math
import numpy as np
import surf as S
from kit_street_parts import C, Mat, mix, rand, sc, step
from noise import cells, fbm
from shape import B

TAU = 2 * math.pi


# ---------------------------------------------------------------------------------------------------- materials
def granite(name='granite', moss=.5, seed=0, c=('#717573', '#8a8c86', '#a3a095'), soil=.6, wet=0.0, path=None, tint=0.0, crack=1.0, lichen=1.0, soft=.035, mossy=('#3f5a22', '#7d9040'), where=None, detail=0.0, net=1.0):
    """Weathered grey granite: speckled, cracked, with pale and ochre lichen; moss on everything that looks up; earth stains near the ground.
    path: function (q) → 0..1 where tyres have polished the stone and kept the moss away. soft: how gently the moss ends, mossy: its dark and its light green, where: function (q) → more (+) or less (−) of it. detail: chips, specks and cushions of moss
    as large as one can see them from the saddle (0: none)."""
    A, B2, D = (C(x) for x in c)

    def f(q):
        s = seed * 17 + 3; w = np.stack([q.fbm(1.3, 3, .6, s + k) for k in (1, 2, 3)], 1) - .5; X = q.P + w * .55; big = q.fbm(.8, 4, .6, s + 4); mid = q.fbm(3.4, 5, .62, s + 5); fine = q.fbm(17, 4, .62, s + 6); _, e0, r0, _ = cells(X * (1, 1, 1.5), .95, .95, s + 7); _, e1, r1, _ = cells(X * (1, 1, 1.3) + 5, .36, .95, s + 8); gr = q.fbm(75, 2, .6, s + 9)
        cr = np.maximum(step(e0, .014, .003) * step(mid, .40, .60), .40 * step(e1, .008, .002) * step(big, .52, .66)) * crack; c = mix(mix(A, B2, step(mid * .6 + r0 * .4, .25, .7)), D, step(big, .5, .8) * .7); c = sc(c, (.70 + .46 * mid) * (.80 + .40 * fine) * (.86 + .28 * gr) * (.90 + .2 * r1)); c = mix(c, C('#b08f6c'), step(q.fbm(1.9, 5, .6, s + 10), .58, .78) * .38)
        li = step(q.fbm(5.5, 6, .68, s + 11) + .10 * big, .67, .74); c = mix(c, C('#c3c7b2'), li * .55 * lichen); oc = step(q.fbm(7.5, 6, .66, s + 12), .72, .77); c = mix(c, C('#b58c3c'), oc * .5 * lichen); dk = step(q.fbm((6, 6, .8), 4, .6, s + 13), .56, .78) * (1 - np.abs(q.NG[:, 2])); c = sc(c, 1 - .38 * dk); c = mix(c, c * .22, cr)
        if detail:
            _, e2, r2, _ = cells(X * (1, 1, 1.2) + 9, .13, .95, s + 21); sp = q.fbm(40, 2, .5, s + 22); c = sc(c, 1 + detail * (.42 * (r2 - .5) + .30 * (mid - .5))); c = sc(c, 1 - detail * net * .50 * step(e2, .009, .001) * step(mid, .46, .58)); c = mix(c, C('#cfcbbd'), step(sp, .60, .68) * .42 * detail); c = sc(c, 1 - detail * .38 * step(sp, .40, .33)); c = mix(c, C('#5a5246'), step(q.fbm((3, 3, 1.1), 5, .62, s + 25), .56, .70) * .30 * detail)
        up = np.clip(q.N[:, 2], -.2, 1); ms = step(q.fbm(2.3, 6, .64, s + 14) + (.16 * detail * (q.fbm(12, 3, .62, s + 24) - .5) if detail else 0) + .46 * up + .10 * q.ao + .16 * cr + (0 if where is None else where(q)), 1.005 - soft - .30 * moss, 1.005 + soft - .30 * moss) * (moss > 0); pt = np.zeros(q.n, np.float32) if path is None else path(q); ms = ms * (1 - pt); mc = mix(C(mossy[0]), C(mossy[1]), step(q.fbm(9, 4, .6, s + 15), .3, .75)); cu = 1
        if detail: _, e3, r3, _ = cells((q.P + w * .03).astype(np.float32), .05, .9, s + 23); cu = 1 + detail * ((.62 + .55 * step(e3, 0, .016)) * (.78 + .44 * r3) - 1)          # moss grows in cushions
        c = mix(c, sc(mc, (.50 + .72 * fine) * cu), ms); c = mix(c, sc(np.broadcast_to(C('#a39e90'), (q.n, 3)), .62 + .55 * fine), pt * .55)
        lo = step(q.z + (mid - .5) * .5, .42, .02) * soil * (1 - .5 * ms); c = mix(c, sc(np.broadcast_to(C('#6e553a'), (q.n, 3)), .6 + .8 * fine), lo * .8); c = mix(c, c * 1.35 + .01, q.edge * .45 * (1 - ms)); c = sc(c, 1 - .55 * step(q.ao, .1, .9)); h = .055 * mid + .016 * fine + .02 * r1 * step(e1, 0, .05) - .030 * cr + .012 * ms * (.5 + fine) + .002 * gr; return dict(c=c, h=h * (1 - .6 * pt), paint=tint, rough=.9)
    return Mat(name, f, avg=(A + B2) * .45, rough=.9, spec=.2)


def earth(name='earth', seed=0, grass=1.0, c='#6a543e', gz=.55, green=('#456826', '#8aa048')):
    """Earth bank: soil with small stones and roots, green above."""
    A = C(c)

    def f(q):
        s = seed * 13 + 1; n = q.fbm(7, 5, .62, s); big = q.fbm(1.1, 4, .6, s + 1); f1, e, r, _ = cells(q.P + (n[:, None] - .5) * .04, .085, .95, s + 2); st = step(f1, .034, .026) * (r > .84); c = sc(np.broadcast_to(A, (q.n, 3)), (.5 + .9 * n) * (.85 + .3 * big)); c = mix(c, sc(mix(C('#6f6c65'), C('#9a9384'), r), .7 + .6 * n), st); rt = step(np.abs(q.fbm((3.5, 3.5, 5), 3, .55, s + 4) - .5), .014, .004) * step(big, .42, .6); c = mix(c, C('#a58560') * (.8), rt * .8); g = step(np.clip(q.N[:, 2], 0, 1) + (q.fbm(4, 5, .62, s + 5) - .5) * .9, gz - .1, gz + .1) * grass; gc = mix(C(green[0]), C(green[1]), q.fbm((26, 26, 26), 3, .6, s + 6)); c = mix(c, sc(gc, .6 + .7 * n), g); return dict(c=sc(c, 1 - .5 * step(q.ao, .1, .9)), h=.03 * n + .02 * st + .012 * rt + .02 * g * q.fbm(40, 2, .6, s + 7), paint=0., rough=.95)
    return Mat(name, f, avg=A * .8, rough=.95, spec=.05)


# ---------------------------------------------------------------------------------------------------- shapes
_ico = {}
def ico(sub):
    """Ball of nearly equal triangles → points, triangles."""
    if sub not in _ico:
        t = (1 + 5 ** .5) / 2; V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]; F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]; V = [np.array(v) / np.linalg.norm(v) for v in V]
        for _ in range(sub):
            mid = {}; G = []
            def m(a, b):
                k = (min(a, b), max(a, b))
                if k not in mid: v = V[a] + V[b]; V.append(v / np.linalg.norm(v)); mid[k] = len(V) - 1
                return mid[k]
            for a, b, c in F: x, y, z = m(a, b), m(b, c), m(c, a); G += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
            F = G
        _ico[sub] = np.array(V), np.array(F)
    return _ico[sub]


def chunk(b, x, y, z, rx, ry, rz, mat, seed=0, planes=11, rot=0.0, low=-.6):
    """Small broken stone: a body bounded by a few planes, flat faces, crisp edges (20–40 triangles)."""
    from scipy.spatial import HalfspaceIntersection
    r = np.random.default_rng(seed + 7); n = planes + 3; i = np.arange(n) + .5; ph = np.arccos(1 - 2 * i / n); th = math.pi * (1 + 5 ** .5) * i + r.uniform(0, 6.28); N = np.column_stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]) + r.normal(0, .22, (n, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True); h = r.uniform(.70, .98, n); V = HalfspaceIntersection(np.column_stack([N, -h]), np.zeros(3)).intersections; V = V / max(1.0, np.linalg.norm(V, axis=1).max() / 1.3); a = math.radians(rot + r.uniform(0, 360)); rn = float(r.random())
    q = V * (1.0, r.uniform(.8, 1.), r.uniform(.8, 1.05)); W = np.column_stack([(q[:, 0] * math.cos(a) - q[:, 1] * math.sin(a)) * rx + x, (q[:, 0] * math.sin(a) + q[:, 1] * math.cos(a)) * ry + y, q[:, 2] * rz + z])
    from scipy.spatial import ConvexHull
    H = ConvexHull(W); g = {}
    for s, e in zip(H.simplices, H.equations): g.setdefault(tuple(np.round(e[:3], 3)), set()).update(s.tolist())
    for nn, ids in g.items():
        nn = np.array(nn); ids = np.array(sorted(ids)); c = W[ids].mean(0); u = W[ids[0]] - c; u = u - nn * (u @ nn); u /= np.linalg.norm(u) + 1e-9; v = np.cross(nn, u); o = np.argsort(np.arctan2((W[ids] - c) @ v, (W[ids] - c) @ u)); F = W[ids[o]]
        if F[:, 2].max() < low or (nn[2] < -.55 and low > -5): continue      # low -9: closed all round (slopes, valley)
        b.face([tuple(p) for p in F], mat, None, rn)


def rockform(b, x, y, z, rx, ry, rz, mat, seed=0, sub=3, planes=16, rough=.10, flat=None, rot=0.0, low=-.6, foot=None, crisp=False):
    """Broken block: a ball cut by random planes, slightly worn, with an uneven skin. flat: extra planes ((nx, ny, nz), distance 0..1).
    crisp: broken faces with hard edges between them (granite), otherwise worn round like a pebble.
    Faces below z = low (metres) are left out; foot: cut off flat at this height instead (closed all round, for slopes and the valley)."""
    if sub <= 1: return chunk(b, x, y, z, rx, ry, rz, mat, seed, planes, rot, low)
    r = np.random.default_rng(seed); D, F = ico(sub); N = r.normal(0, 1, (planes, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True); h = r.uniform(.66, .96, planes)
    if flat: N = np.concatenate([N, [np.array(n) / np.linalg.norm(n) for n, _ in flat]]); h = np.concatenate([h, [q for _, q in flat]])
    c = D @ N.T; t = np.where(c > .08, h / np.maximum(c, .08), 9.0); t = np.minimum(t, 1.12); k = 60.0; R = -np.log(np.exp(-k * t).sum(1) + math.exp(-k * 1.10)) / k; P = D * R[:, None]; q = fbm((P * 1.7 + seed).astype(np.float32), 1, 4, .55, seed) - .5; P = P * (1 + rough * 2.0 * q[:, None]); a = math.radians(rot); P = P * (rx, ry, rz); P = np.column_stack([P[:, 0] * math.cos(a) - P[:, 1] * math.sin(a) + x, P[:, 0] * math.sin(a) + P[:, 1] * math.cos(a) + y, P[:, 2] + z]); sid = b._sid(); rn = float(r.random())
    if foot is not None: low = -99.; P[:, 2] = np.maximum(P[:, 2], foot)
    own = np.where(c > .08, h / np.maximum(c, .08), 9.0)[F].mean(1); on = own.argmin(1); on[own.min(1) > 1.06] = len(h); ids = {k: b._sid() for k in np.unique(on)} if crisp else None          # which cut a face belongs to
    for f, k in zip(F, on):
        if P[f, 2].max() < low: continue
        b.face([P[i] for i in f], mat, None, rn, False, ids[k] if crisp else sid)
    return P


def block(b, x, y, z, rx, ry, rz, mat, seed=0, planes=13, rot=0.0, low=-.6, bevel=.075):
    """Broken granite: a body of a few large planes whose edges are knocked off (a narrow face along every edge), flat faces, hard edges."""
    from scipy.spatial import HalfspaceIntersection, ConvexHull
    r = np.random.default_rng(seed + 70); i = np.arange(planes) + .5; ph = np.arccos(1 - 2 * i / planes); th = math.pi * (1 + 5 ** .5) * i + r.uniform(0, 6.28); N = np.column_stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]) + r.normal(0, .26, (planes, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True); h = r.uniform(.70, 1.0, planes); cut = lambda N, h: HalfspaceIntersection(np.column_stack([N, -h]), np.zeros(3)).intersections
    V = cut(N, h); on = np.abs(V @ N.T - h) < 1e-6; E = [(a, c, V[on[:, a] & on[:, c]]) for a in range(planes) for c in range(a) if (on[:, a] & on[:, c]).sum() > 1]; n2 = []; h2 = []
    for a, c, W in E:
        if N[a] @ N[c] > .93: continue
        q = N[a] + N[c]; q /= np.linalg.norm(q); n2.append(q); h2.append((W @ q).min() - bevel * r.uniform(.45, 1.5))
    N, h = np.concatenate([N, n2]), np.concatenate([h, h2]); V = cut(N, h); a = math.radians(rot); V = np.column_stack([V[:, 0] * rx, V[:, 1] * ry, V[:, 2] * rz]); V = np.column_stack([V[:, 0] * math.cos(a) - V[:, 1] * math.sin(a) + x, V[:, 0] * math.sin(a) + V[:, 1] * math.cos(a) + y, V[:, 2] + z]); H = ConvexHull(V); g = {}; rn = float(r.random())
    for t, e in zip(H.simplices, H.equations): g.setdefault(tuple(np.round(e[:3], 3)), set()).update(t.tolist())
    for nn, ids in g.items():
        nn = np.array(nn); ids = np.array(sorted(ids)); c = V[ids].mean(0); u = V[ids[0]] - c; u = u - nn * (u @ nn); u /= np.linalg.norm(u) + 1e-9; v = np.cross(nn, u); o = np.argsort(np.arctan2((V[ids] - c) @ v, (V[ids] - c) @ u)); F = V[ids[o]]
        if F[:, 2].max() < low: continue
        F[:, 2] = np.maximum(F[:, 2], low - .05); b.face([tuple(p) for p in F], mat, None, rn)


# ==================================================================================================== models
def stone(name, seed, r3, planes=13, moss=.5, n=2, low=-.4):
    """Broken granite block, half sunk, with the pieces that came off it."""
    b = B(name, seed); m = granite('granite', moss=moss, detail=1.0, mossy=('#3a4f21', '#6d7c3a')); rx, ry, rz = r3; block(b, 0, 0, rz * .34, rx, ry, rz * 1.12, m, seed, planes, seed * 40, low)
    for i in range(n): a = b.r.uniform(0, TAU); q = b.r.uniform(.24, .42) * min(rx, ry); block(b, math.cos(a) * rx * .98, math.sin(a) * ry * .98, q * .28, q, q * .8, q * .7, m, seed + 7 * i + 1, 9, i * 70, -.12, .10)
    for i in range(4): a = b.r.uniform(0, TAU); q = b.r.uniform(.045, .09); chunk(b, math.cos(a) * (rx * 1.05 + .1), math.sin(a) * (ry * 1.05 + .1), q * .3, q, q * .8, q * .7, m, seed + 90 + i, 6, 0, -.03)
    b.extras = dict(kind='rock'); return b


def rock(name, seed, r3, planes=15, sub=3, moss=.45, n=1, foot=-.5):
    b = B(name, seed); m = granite('granite', moss=moss, detail=.7, mossy=('#3a4f21', '#6d7c3a')); rx, ry, rz = r3; rockform(b, 0, 0, rz * .34, rx, ry, rz * 1.15, m, seed, sub, planes, .10, rot=seed * 40, foot=foot)
    for i in range(n): a = b.r.uniform(0, TAU); q = b.r.uniform(.22, .38) * min(rx, ry); rockform(b, math.cos(a) * rx * .95, math.sin(a) * ry * .95, q * .3, q, q * .8, q * .7, m, seed + 7 * i + 1, 1, 9, .12, low=-9.)
    b.extras = dict(kind='rock'); return b


def rock_a(): return stone('rock_a', 11, (.78, .64, .52), 13, .45, 2, -.44)
def rock_b(): return stone('rock_b', 24, (.96, .58, .82), 14, .6, 2, -.59)
def rock_c(): return stone('rock_c', 33, (.66, .88, .42), 12, .75, 3, -.32)
def boulder_a(): return rock('boulder_a', 45, (1.65, 1.40, 1.45), 18, 3, .55, 3, -.49)
def boulder_b(): return rock('boulder_b', 58, (2.05, 1.50, 1.10), 18, 3, .75, 3, -.478)


def blades(b, m, pts, n, h=.22, seed=0, lean=(0, -.5, 0)):
    """Real grass blades (single triangles) around the given points: a green fringe on an opaque model."""
    r = np.random.default_rng(seed); pts = np.asarray(pts, float)
    for i in range(n):
        j = int(r.integers(len(pts) - 1)); p = pts[j] + (pts[j + 1] - pts[j]) * r.random() + (0, r.uniform(-.10, .06), -.03); a = r.uniform(0, TAU); d = np.array([math.cos(a), math.sin(a), 0]) * .017; L = h * r.uniform(.5, 1.2); t = p + np.array([r.normal(lean[0], .35), r.normal(lean[1], .3), r.uniform(.45, 1.0)]) * L; b.face((p - d, p + d, t), m, ((0, 0), (1, 0), (.5, 1))); b.face((p + d, p - d, t), m, ((0, 0), (1, 0), (.5, 1)))


def cliff_a():
    """Rock wall for the uphill side: 8 m wide, 4 m high, front near y = 0; ledges with moss, earth and grass on top. Both ends turn back."""
    b = B('cliff_a', 71); m = granite('cliffrock', moss=.62, seed=5, soil=.35); top = earth('clifftop', 2, 1.0, gz=.25); r = np.random.default_rng(71); N = 24; pl = r.normal(0, 1, (N, 3)); c = np.column_stack([np.linspace(-4.4, 4.4, N) + r.uniform(-.4, .4, N), r.uniform(-.55, .45, N), r.uniform(-.2, 4.2, N)]); sx, sz = r.uniform(-.42, .42, N), r.uniform(-.02, .34, N)
    nx, nz = 32, 17; X = np.linspace(-4.1, 4.1, nx + 1); Z = np.linspace(-1.2, 4.15, nz + 1); hz = lambda x: 3.85 + .30 * math.sin(x * 1.1 + 1) + .18 * math.sin(x * 2.7); rows = []
    for z in Z:
        row = []
        for x in X:
            jx, jz = .07 * math.sin(x * 9 + z * 5), .06 * math.sin(x * 5 - z * 11); d = np.hypot(x + jx - c[:, 0], (z + jz - c[:, 2]) * 1.35); i = np.argsort(d)[:2]; w = 1 / (1 + math.exp(min(30, (d[i[0]] - d[i[1]]) * 26 + 0))); f = lambda k: c[k, 1] + sx[k] * (x - c[k, 0]) + sz[k] * (z - c[k, 2]) + .10 * z; y = f(i[0]) * w + f(i[1]) * (1 - w); w2 = max(0, abs(x) - 3.2); y += w2 ** 1.6 * 1.1 + .10 * (fbm(np.array([[x, 0, z]], np.float32), 1.8, 4, .6, 3)[0] - .5) * 2; row.append((x + jx, y, min(z, hz(x)) if z > 3 else z))
        rows.append(row)
    sid = b._sid()
    for j in range(nz):
        for i in range(nx):
            q = (rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]); k = rows[j][i]; tri = ((0, 1, 2), (0, 2, 3)) if (i + j) % 2 else ((0, 1, 3), (1, 2, 3))
            for t in tri: b.face([q[a] for a in t], m, None, .4, False, sid)
    e = rows[-1]; s2 = b._sid(); mid = [(x, y - .10 + .05 * math.sin(i * 2.1), z + .10 + .05 * math.sin(i * 1.3)) for i, (x, y, z) in enumerate(e)]; lip = [(x, y - .13, z - .16 - .10 * abs(math.sin(i * 1.7))) for i, (x, y, z) in enumerate(e)]; back = [(x, max(y + .9, 1.3), z + .30) for x, y, z in e]; far = [(x, 3.0, z + .55) for x, y, z in e]
    for A, B2 in ((lip, mid), (mid, back), (back, far)):
        for i in range(nx): b.face((A[i], A[i + 1], B2[i + 1], B2[i]), top, None, .5, False, s2)
    gr = S.leaf('blades', '#4a7030', '#98b050', soft=.5); blades(b, gr, mid, 170, .26, 3)
    for i, (x, y, q) in enumerate(((-3.2, -.45, .42), (-1.2, -.6, .30), (.9, -.55, .52), (2.6, -.40, .34), (3.5, .1, .45))): rockform(b, x, y, q * .3, q, q * .8, q * .7, m, 730 + i, 1, 10, .12, low=-.3)
    b.extras = dict(kind='wall', wall=8.0); return b


def slab_path(q): return step(np.abs(q.y - .15 - .12 * np.sin(q.x * .8)), .62, .30) * step(q.fbm((1.6, 5, 5), 4, .6, 77), .30, .55) * np.maximum(q.NG[:, 2] > .8, step(q.z, -.30, -.02))          # (it fades out down the worn edge: cut off at the rim, the moss began there as with a ruler)


def slabrock(name='slabrock', **k):
    """Granite that ice has ground flat: a few joints that run all the way through, wide and full of earth and moss in one place, a hair's breadth in the next,
    with chipped edges; shallow shells that have burst off, scratches of the ice, veins of quartz, hollows in which rain stands. No net of short
    cracks and no lines of equal width: from the saddle that looked like drawn with a pen."""
    g = granite(name, seed=8, soil=.0, c=('#6b675e', '#837e72', '#9c9484'), crack=.0, lichen=.7, detail=.55, net=0., **k); f0 = g.f

    def f(q):
        o = f0(q); c, h = o['c'], o['h']; n1 = q.fbm(1.1, 4, .55, 811) - .5; n2 = q.fbm(6.5, 3, .6, 812) - .5; n3 = q.fbm(24, 3, .62, 814) - .5; fi = q.fbm(60, 2, .6, 815); top = step(q.NG[:, 2], .5, .8); run = np.maximum(top, step(q.z, -1.30, -.42))      # (run: joints go over the broken edge and down the faces below it)
        along = [np.abs(q.y - y0 - s * q.x - .30 * n1 - .07 * n2 - .022 * n3) + 9 * ((q.x < a) | (q.x > e)) for y0, s, a, e in ((-.70, .035, 2.35, 9.5), (.86, -.05, -.5, 5.2))]
        across = [np.abs(q.x - x0 - s * q.y - .38 * n1 - .09 * n2 - .022 * n3) + 9 * ((q.y < a) | (q.y > e)) for x0, s, a, e in ((2.35, .25, -1.9, .70), (5.15, -.18, -.45, 1.9), (7.40, .12, -1.9, 1.9))]
        j = np.minimum.reduce(along + across); op = step(q.fbm(1.5, 3, .6, 816), .46, .72); wd = .0025 + .024 * op; jo = step(j, wd + .004, wd - .001) * run; chip = step(j - .055 * step(q.fbm(9, 3, .6, 817), .50, .70), wd + .010, wd - .002) * run * (1 - jo); rim = step(j, .11, .02) * top * (1 - jo)
        F = q.fbm(.55, 3, .5, 813) * 5 + .22 * n2; lay = np.floor(F); e = F - lay; tone = .5 + .5 * np.sin(lay * 12.9898); tone = tone + (.5 + .5 * np.sin((lay + 1) * 12.9898) - tone) * step(e, .90, 1.0); fresh = step(e, .22, .0) * step(e, .0, .05) * top; soft = lay + step(e, .0, .45)      # (the shells fall off gently: a sharp step would draw a dark line around each of them)
        c = sc(c, (.90 + .20 * tone) * (.90 + .20 * q.fbm((.7, 42, 42), 3, .6, 818))); c = mix(c, c * 1.20, fresh * .4)
        v = np.minimum(np.abs(q.y + .25 - .42 * (q.x - 3.4) - .5 * n1 - .10 * n2) + 9 * ((q.x < 1.4) | (q.x > 6.1)), np.abs(q.y - .30 + .30 * (q.x - 7.6) - .5 * n1 - .10 * n2) + 9 * (q.x < 5.4)); ve = step(v, .034 * (.35 + .9 * q.fbm(1.9, 3, .6, 819)), .004) * top; c = mix(c, sc(np.broadcast_to(C('#c9c2b0'), (q.n, 3)), .66 + .5 * fi), ve * .34)
        f1, _, k1, _ = cells(q.P.astype(np.float32) + .02 * n3[:, None], .62, .9, 820); pit = step(f1, .10 + .10 * k1, .05 + .06 * k1) * (k1 > .62) * top; c = mix(c, c * .58, pit * .7)
        c = mix(c, c * 1.12, rim * step(q.fbm(5, 3, .6, 821), .40, .62) * .8); c = mix(c, c * 1.34, chip * .55); fill = sc(mix(C('#4a3a29'), C('#515f2c'), step(q.fbm(3.4, 4, .6, 822), .46, .60)), .40 + .80 * fi); c = mix(c, mix(c * .30, fill, step(op, .10, .45)), jo)
        return {**o, 'c': c, 'h': h * (1 - .62 * top) + .010 * soft * top - .022 * jo - .006 * chip - .010 * pit + .004 * ve}
    m = Mat(name, f, avg=(C('#6b675e') + C('#837e72')) * .45, rough=.9, spec=.2); return m


def shady(m, k=(.52, .13, -.30)):
    """What turns away from the sun gets light from the sunny ground beside it, not only from the blue sky: warmer there (without it the shaded side of the stone looked like blue foil)."""
    import kit_street_parts as P
    f0 = m.f; L = np.asarray(P.Now.look.dir, np.float32) if getattr(P.Now, 'look', None) is not None else np.array([-.4, .5, .75], np.float32)

    def f(q): o = f0(q); w = step(-(q.NG @ L), -.12, .22) * (1 - np.clip(q.NG[:, 2], 0, 1)); o['c'] = o['c'] * (1 + w[:, None] * np.asarray(k, np.float32)); return o
    m.f = f; return m


SLAB_L, SLAB_W = 9.0, 1.5


def slab_edge(x):
    """Half the width of the slab. The same on both sides and from both ends: the game may lay the picture of the top on it the other way round, so that slabs in a row are not all alike (src/render/biomes/uludag.js)."""
    u = abs(x - SLAB_L / 2); return SLAB_W + .075 * math.sin(2.1 * u + .6) + .060 * math.sin(4.7 * u + 1.3) + .035 * math.sin(9.3 * u + .4)


def slab_chip(x): u = abs(x - SLAB_L / 2); return max(0., math.sin(3.3 * u + 1.1) * math.sin(1.37 * u + .5) - .22) / .78      # 0 … 1: where a piece of the edge has broken off


def rock_slab():
    """Rideable block of granite, 9 m long and 3 m wide: riding surface exactly z = 0 from x = 0 to 9 (y -1.5 … 1.5), rock and earth down to -5. The same stone on top, over the worn and broken edge and down the sides;
    its left end is a broken wall of rock that the rider sees first and the camera from close up."""
    b = B('rock_slab', 81); L, hw = SLAB_L, SLAB_W; olive = ('#39452a', '#66703f')

    def where(q):                                                                  # moss sits along the edge all round and hangs over it, a hand to a foot deep
        x, y = q.P[:, 0], np.abs(q.P[:, 1]); d = np.minimum(np.minimum(hw - y, x), L - x); lip = step(q.z, -.05 - .30 * q.fbm(2.4, 3, .6, 79), -.015); return -.30 + .46 * step(-d + .5 * (q.fbm(1.6, 4, .6, 77) - .5), -.50, .12) + .44 * (1 - np.clip(q.N[:, 2], 0, 1)) * lip * step(-q.z, .003, .045)
    kw = dict(moss=.30, path=lambda q: .6 * slab_path(q), soft=.10, mossy=olive, where=where); mt, mf, m = (shady(slabrock(n, **kw)) for n in ('slabtop', 'slabfront', 'slabrock')); mt.dens, mf.dens, m.dens = 1.40, 2.45, .80; mo = shady(granite('slabfoot', moss=.42, seed=9, soil=.0, soft=.07, mossy=olive, c=('#66645d', '#7d7a70', '#958e80'), crack=.35, detail=.5)); mo.dens = .55
    n = 24; xs = np.linspace(0, L, n + 1); end = (-1.05, -.55, -.05, .45, .95); R = [(x, -slab_edge(x), slab_chip(x)) for x in xs] + [(L + .03 + .05 * math.sin(3 * y + 1), y, .24 + .24 * math.sin(5 * y)) for y in end] + [(x, slab_edge(x), slab_chip(x)) for x in xs[::-1]] + [(-.03 - .05 * math.sin(3 * y + 1), y, .24 + .24 * math.sin(5 * y)) for y in end[::-1]]
    P2, ch = np.array([q[:2] for q in R]), np.array([q[2] for q in R]); M = len(P2); cx = np.clip(P2[:, 0], 1.2, L - 1.2); D = np.column_stack([P2[:, 0] - cx, P2[:, 1]]); D /= np.linalg.norm(D, axis=1, keepdims=True); D = (D + np.roll(D, 1, 0) + np.roll(D, -1, 0)); D /= np.linalg.norm(D, axis=1, keepdims=True); row = lambda o, z: np.column_stack([P2 + D * np.broadcast_to(np.asarray(o, float), (M,))[:, None], np.broadcast_to(np.asarray(z, float), (M,))])
    # worn edge: from the flat top over four rings into the wall, where a piece is missing it begins further in and falls off faster (the same left and right: slab_edge)
    rows = [row(-.10 - .17 * ch, 0.), row(-.035 - .10 * ch, -.012 - .022 * ch), row(.010 - .045 * ch, -.050 - .055 * ch), row(.040 - .01 * ch, -.13 - .05 * ch)]; cr = np.random.default_rng(5); s_ = np.cumsum(np.concatenate([[0], np.linalg.norm(np.diff(P2, axis=0), axis=1)])); q1 = [int(round(v / 1.05)) for v in s_]; off = {}
    for j, (z, o) in enumerate(((-.27, .055), (-.60, .10), (-.98, .02), (-1.10, .20), (-1.66, .27), (-2.05, .20), (-2.2, .46), (-3.0, .60), (-4.0, .8), (-5.0, .95))):      # broken in blocks and ledges
        k = np.array([off.setdefault((j // 2, q1[i] + 5 * (j // 2)), cr.uniform(-.13, .13)) for i in range(M)]) * (0 if j < 1 else 1); i_ = np.arange(M); rows.append(row(o + k + (.035 * np.sin(i_ * 2.3 + j * 1.9) + .02 * np.sin(i_ * 5.1 + j) if j else .012 * np.sin(i_ * 2.7)), z + (.055 * np.sin(i_ * 1.3 + j) + .03 * np.sin(i_ * 3.7 + 2 * j) if j else 0)))
    sid = b._sid(); T0 = rows[0]
    R_ = lambda i: M - len(end) - 1 - i; at = lambda *k: [T0[q % M] for q in k]; e0, e1 = (T0[1] + T0[R_(1)]) / 2, (T0[n - 1] + T0[R_(n - 1)]) / 2      # the flat top: slices from side to side, a fan at either end (its outline runs in and out, one fan for all of it lay over the broken edge in places)
    for i in range(1, n - 1): b.face([*at(i), *at(i + 1), *([e1] if i == n - 2 else []), *at(R_(i + 1)), *at(R_(i)), *([e0] if i == 1 else [])][(1 if i == 1 else 0):] + (at(1) if i == 1 else []), mt, None, .4, False, sid)
    for c_, ring in ((e1, range(n - 1, R_(n - 1) + 1)), (e0, range(R_(1), M + 2))):
        for k in ring[:-1]: b.face([c_, *at(k), *at(k + 1)], mt, None, .4, False, sid)
    for j in range(len(rows) - 1):
        for i in range(M):
            c = (i + 1) % M; a, e, g, h = rows[j + 1][i], rows[j + 1][c], rows[j][c], rows[j][i]; front = i >= 2 * n + len(end) or i == M - 1; mat = mt if j < 3 else (mf if front else m) if j < 7 else mo
            for t in (((a, e, h), (e, g, h)) if (i + j) % 2 else ((a, e, g), (a, g, h))): b.face(t, mat, None, .4, False, sid if j < 4 else sid + 1)
    b._n += 2
    for i, (x, y, z, q) in enumerate(((-.5, -1.4, -2.5, .75), (-.7, .4, -2.6, .85), (1.4, -1.95, -2.6, .7), (2.6, -1.9, -2.75, .5), (4.4, -2.0, -2.8, .95), (7.0, -1.95, -2.8, .7), (9.2, -.6, -3.0, .8), (-.45, 1.6, -2.5, .7), (3.2, -1.72, -1.5, .36), (6.2, -1.72, -1.6, .42))): rockform(b, x, y, z, q, q * .85, q * .8, mo, 830 + i, 1, 10, .12, low=-9)
    b.extras = dict(kind='roof', top=[[0., 0.], [L, 0.]], surf='rock', half=1.5, body=2.2); return b


def bark_mat(lying=False):
    from kit_uludag_green import bark_fir
    return bark_fir('bark_log' if lying else 'bark_stump', '#8a7a66', '#54463a', .9, .80, lying)


def rings(name='endgrain', c='#c79a62', d='#8a5f38'):
    """Sawn end of a trunk: year rings, cracks. uv = position from the pith in metres."""
    A, D = C(c), C(d)

    def f(q): w = q.fbm(4, 3, .6, 3) - .5; u, v = q.uv[:, 0], q.uv[:, 1]; R = np.hypot(u, v); a = np.arctan2(v, u); g = .5 + .5 * np.sin((R + w * .02) * 2 * math.pi / .021); k = step(np.abs(((a + 3.2 + w * .3) * 9 / TAU) % 1 - .5), .5 - .02, .5) * step(R, .04, .14); c_ = mix(mix(A, D, g * .55 + step(R, .0, .5) * .1), C('#a89b86'), step(q.fbm(2.2, 4, .6, 5), .4, .7) * .5); c_ = sc(c_, (.8 + .4 * q.fbm(20, 3, .6, 4)) * (1 - .55 * k)); return dict(c=sc(c_, 1 - .4 * step(q.ao, .1, .9)), h=.002 * g - .008 * k, paint=0., rough=.85)
    return Mat(name, f, avg=A * .8, rough=.85, spec=.12)


def trunk_x(b, x0, x1, y, z, r0, r1, bk, en, seed=0, n=12, m=7, ends=(True, True), wob=.03):
    """Lying trunk along x with bark and sawn ends."""
    r = np.random.default_rng(seed); ph = r.uniform(0, 6.28, 4); rows = []; sid = b._sid()
    for i in range(m + 1): t = i / m; x = x0 + (x1 - x0) * t; R = r0 + (r1 - r0) * t; rows.append([(x, y + wob * math.sin(3 * t + ph[0]) + R * (1 + .05 * math.sin(3 * TAU * k / n + ph[1] + t * 2)) * math.sin(TAU * k / n), z + wob * math.sin(4 * t + ph[2]) + R * (1 + .05 * math.sin(2 * TAU * k / n + ph[3])) * math.cos(TAU * k / n)) for k in range(n)])
    for i in range(m):
        for k in range(n): c = (k + 1) % n; b.face((rows[i][k], rows[i][c], rows[i + 1][c], rows[i + 1][k]), bk, None, .4, True, sid)
    for e, on in ((0, ends[0]), (m, ends[1])):
        if on: P = rows[e]; c = np.mean(P, 0); b.face(P if e == 0 else P[::-1], en, [(p[1] - c[1], p[2] - c[2]) for p in (P if e == 0 else P[::-1])], .5)
    return rows


def log_a():
    """Old fallen trunk beside the trail, 3.4 m, mossy, with a branch stub and fungi."""
    b = B('log_a', 91); bk = bark_mat(True); en = rings(); trunk_x(b, -1.7, 1.65, 0, .27, .33, .26, bk, en, 91, 14, 7); b.tube([(.5, -.05, .45), (.62, -.10, .72), (.60, -.12, .95)], [.06, .045, .03], bk, 6, True); b.tube([(-.7, .1, .45), (-.85, .3, .66)], [.05, .035], bk, 6, True); fu = S.flat('fungus', '#d8a860', .7, .15); b.r = np.random.default_rng(4)
    for i in range(9): x = b.r.uniform(-1.5, 1.4); a = b.r.uniform(.1, 1.0); y, z = -.31 * math.cos(a), .27 + .30 * math.sin(a); q = b.r.uniform(.04, .085); b.lathe([(q * .5, -.012), (q, .0), (q * .8, .016), (0, .022)], fu, 7, x, y - q * .3, z)
    b.extras = dict(kind='prop'); return b


def stump():
    """Stump with roots, 0.55 m high."""
    b = B('stump', 92); bk = bark_mat(); en = rings('endgrain2', '#c9a068', '#8d6640'); n = 15; h = .52; ph = 1.3; rows = []
    for z, R, f in ((-.25, .62, .22), (.02, .50, .16), (.16, .37, .07), (.34, .315, .02), (h, .30, .012)): rows.append([((R + f * math.cos(5 * TAU * i / n + ph)) * math.cos(TAU * i / n), (R + f * math.cos(5 * TAU * i / n + ph)) * math.sin(TAU * i / n), z + (.02 * math.sin(i * 2) if z == h else 0)) for i in range(n)])
    sid = b._sid()
    for j in range(4):
        for i in range(n): c = (i + 1) % n; b.quad(rows[j][i], rows[j][c], rows[j + 1][c], rows[j + 1][i], bk, .4, sid)
    q = np.random.default_rng(92); wo = S.wood('torn', '#d9b070', .3) if hasattr(S, 'wood') else en                                                                       # the strip that tore off when the tree fell
    for i in range(9): a = math.radians(188 + i * 9 + q.uniform(-2, 2)); R = .262 + q.uniform(-.012, .012); d = .040; H = h + q.uniform(.05, .17) * (1 - abs(i - 4) / 6); u, v = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a)); P = [(u[0] * (R + s_ * d * .5) + v[0] * t_ * .026, u[1] * (R + s_ * d * .5) + v[1] * t_ * .026) for s_, t_ in ((1, -1), (1, 1), (-1, 1), (-1, -1))]; T_ = (u[0] * (R + .01) + v[0] * q.uniform(-.01, .01), u[1] * (R + .01), H); [b.face([(*P[k], h - .02), (*P[(k + 1) % 4], h - .02), T_], wo, [(0, 0), (.05, 0), (.025, .2)], float(q.random())) for k in range(4)]
    cap = S.flat('stumpcap', '#b5794a', .6, .2); ste = S.flat('stumpstem', '#e6d9bd', .7, .1)
    for x, y, r_ in ((-.40, -.12, .038), (-.44, -.05, .026), (-.42, .05, .032)): b.lathe([(.011, 0), (.009, .05 + r_)], ste, 6, x, y, .06); b.lathe([(r_, -.004), (r_ * .86, .012), (r_ * .45, .024), (0, .028)], cap, 8, x, y, .10 + r_)
    b.face(rows[0][::-1], bk, None, .4); b.face(rows[4], en, [(p[0], p[1]) for p in rows[4]]); m = granite('stumpmoss', moss=1.0, seed=4); [rockform(b, x, y, .02, q, q * .8, q * .5, m, 920 + i, 1, 8, .15) for i, (x, y, q) in enumerate(((.55, -.32, .16), (-.60, -.15, .20), (.25, .58, .17)))]; b.extras = dict(kind='prop'); return b


import kit_uludag_stone as N  # noqa: E402      (the stones beside the trail are layered gneiss)
PROPS = dict(cliff_a=cliff_a, rock_slab=rock_slab, **N.ROCKS)
