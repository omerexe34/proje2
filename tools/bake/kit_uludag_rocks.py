"""Stones of the mountain kit (uludag): granite boulders, a cliff piece, the rideable slab; and their materials (granite, moss, earth)."""
import math
import numpy as np
import surf as S
from kit_street_parts import C, Mat, mix, rand, sc, step
from noise import cells, fbm
from shape import B

TAU = 2 * math.pi


# ---------------------------------------------------------------------------------------------------- materials
def granite(name='granite', moss=.5, seed=0, c=('#8f9290', '#a9aaa4', '#c0beb4'), soil=.6, wet=0.0, path=None, tint=0.0):
    """Weathered grey granite: speckled, cracked, with pale and ochre lichen; moss on everything that looks up; earth stains near the ground.
    path: function (q) → 0..1 where tyres have polished the stone and kept the moss away."""
    A, B2, D = (C(x) for x in c)

    def f(q):
        s = seed * 17 + 3; w = np.stack([q.fbm(1.3, 3, .6, s + k) for k in (1, 2, 3)], 1) - .5; X = q.P + w * .55; big = q.fbm(.8, 4, .6, s + 4); mid = q.fbm(3.4, 5, .62, s + 5); fine = q.fbm(17, 4, .62, s + 6); _, e0, r0, _ = cells(X * (1, 1, 1.5), .95, .95, s + 7); _, e1, r1, _ = cells(X * (1, 1, 1.3) + 5, .36, .95, s + 8); gr = q.fbm(75, 2, .6, s + 9)
        cr = np.maximum(step(e0, .020, .004), .55 * step(e1, .010, .002) * step(big, .48, .62)); c = mix(mix(A, B2, step(mid * .6 + r0 * .4, .25, .7)), D, step(big, .5, .8) * .7); c = sc(c, (.70 + .46 * mid) * (.80 + .40 * fine) * (.86 + .28 * gr) * (.90 + .2 * r1)); c = mix(c, C('#b08f6c'), step(q.fbm(1.9, 5, .6, s + 10), .58, .78) * .38)
        li = step(q.fbm(5.5, 6, .68, s + 11) + .10 * big, .64, .70); c = mix(c, C('#d6d9c4'), li * .62); oc = step(q.fbm(7.5, 6, .66, s + 12), .70, .75); c = mix(c, C('#c79a3e'), oc * .6); dk = step(q.fbm((6, 6, .8), 4, .6, s + 13), .56, .78) * (1 - np.abs(q.NG[:, 2])); c = sc(c, 1 - .38 * dk); c = mix(c, c * .22, cr)
        up = np.clip(q.N[:, 2], -.2, 1); ms = step(q.fbm(2.3, 6, .64, s + 14) + .46 * up + .10 * q.ao + .16 * cr, .97 - .30 * moss, 1.04 - .30 * moss) * (moss > 0); pt = np.zeros(q.n, np.float32) if path is None else path(q); ms = ms * (1 - pt); mc = mix(C('#4e7228'), C('#98b04a'), step(q.fbm(9, 4, .6, s + 15), .3, .75)); c = mix(c, sc(mc, .55 + .8 * fine), ms); c = mix(c, sc(np.broadcast_to(C('#b8b3a6'), (q.n, 3)), .62 + .55 * fine), pt * .55)
        lo = step(q.z + (mid - .5) * .5, .42, .02) * soil * (1 - .5 * ms); c = mix(c, sc(np.broadcast_to(C('#6e553a'), (q.n, 3)), .6 + .8 * fine), lo * .8); c = mix(c, c * 1.35 + .01, q.edge * .45 * (1 - ms)); c = sc(c, 1 - .55 * step(q.ao, .1, .9)); h = .055 * mid + .016 * fine + .02 * r1 * step(e1, 0, .05) - .030 * cr + .012 * ms * (.5 + fine) + .002 * gr; return dict(c=c, h=h * (1 - .6 * pt), paint=tint, rough=.9)
    return Mat(name, f, avg=(A + B2) * .45, rough=.9, spec=.2)


def earth(name='earth', seed=0, grass=1.0, c='#7d5c3c', gz=.55):
    """Earth bank: soil with small stones and roots, green above."""
    A = C(c)

    def f(q):
        s = seed * 13 + 1; n = q.fbm(7, 5, .62, s); big = q.fbm(1.1, 4, .6, s + 1); f1, e, r, _ = cells(q.P + (n[:, None] - .5) * .04, .085, .95, s + 2); st = step(f1, .034, .026) * (r > .62); c = sc(np.broadcast_to(A, (q.n, 3)), (.5 + .9 * n) * (.85 + .3 * big)); c = mix(c, sc(mix(C('#8d8a82'), C('#c0b7a4'), r), .7 + .6 * n), st); rt = step(np.abs(q.fbm((3.5, 3.5, 5), 3, .55, s + 4) - .5), .014, .004) * step(big, .42, .6); c = mix(c, C('#a58560') * (.8), rt * .8); g = step(np.clip(q.N[:, 2], 0, 1) + (q.fbm(4, 5, .62, s + 5) - .5) * .9, gz - .1, gz + .1) * grass; gc = mix(C('#4d7a2a'), C('#a2c055'), q.fbm((26, 26, 26), 3, .6, s + 6)); c = mix(c, sc(gc, .6 + .7 * n), g); return dict(c=sc(c, 1 - .5 * step(q.ao, .1, .9)), h=.03 * n + .02 * st + .012 * rt + .02 * g * q.fbm(40, 2, .6, s + 7), paint=0., rough=.95)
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


def rockform(b, x, y, z, rx, ry, rz, mat, seed=0, sub=3, planes=16, rough=.10, flat=None, rot=0.0, low=-.6):
    """Broken block: a ball cut by random planes, slightly worn, with an uneven skin. flat: extra planes ((nx, ny, nz), distance 0..1).
    Faces below z = low (metres) are left out."""
    r = np.random.default_rng(seed); D, F = ico(sub); N = r.normal(0, 1, (planes, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True); h = r.uniform(.66, .96, planes)
    if flat: N = np.concatenate([N, [np.array(n) / np.linalg.norm(n) for n, _ in flat]]); h = np.concatenate([h, [q for _, q in flat]])
    c = D @ N.T; t = np.where(c > .08, h / np.maximum(c, .08), 9.0); t = np.minimum(t, 1.12); k = 26.0; R = -np.log(np.exp(-k * t).sum(1) + math.exp(-k * 1.10)) / k; P = D * R[:, None]; q = fbm((P * 1.7 + seed).astype(np.float32), 1, 4, .55, seed) - .5; P = P * (1 + rough * 2.0 * q[:, None]); a = math.radians(rot); P = P * (rx, ry, rz); P = np.column_stack([P[:, 0] * math.cos(a) - P[:, 1] * math.sin(a) + x, P[:, 0] * math.sin(a) + P[:, 1] * math.cos(a) + y, P[:, 2] + z]); sid = b._sid(); rn = float(r.random())
    for f in F:
        if P[f, 2].max() < low: continue
        b.face([P[i] for i in f], mat, None, rn, False, sid)
    return P
