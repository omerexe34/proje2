"""Building blocks of the Mardin kit: carved limestone, a mesh builder with arches, mouldings and bands, windows, portals, cornices, stone
lace, stairs, and everything people put there (jars, rugs, vines, lamps, doves …). Used by kit_mardin.py.

Stone is drawn by three materials: ashlar() (cut blocks in courses), hewn() (single carved pieces, one block per face) and carved()
(bands and panels with a relief picture that brings its own raking shadows).
"""
import copy, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake import ROOT, Look, lin  # noqa: E402,F401
from shape import B, arch_pts, pointed_arch  # noqa: E402
from noise import cells, courses, fbm, rand, step  # noqa: E402
from surf import C, Mat, mix, sample, sat, sc  # noqa: E402
import houses as H  # noqa: E402
import surf as S  # noqa: E402
import backs as BB  # noqa: E402

LOOK = Look('mardin'); SUN = LOOK.dir
BASE = -4.0                                                            # walls go this far below street level


# ==================================================================================================== carved relief as pictures
def _shadow_tint():
    """Light on a front wall in its own shadow, relative to the full light (per colour)."""
    r = np.random.default_rng(1); u, v = r.random(4000), r.random(4000); a = np.sqrt(u); p = 2 * math.pi * v; d = np.column_stack([a * np.cos(p), -np.sqrt(1 - u), a * np.sin(p)]).astype(np.float32); amb = LOOK.env(d).mean(0); sun = LOOK.sun / math.pi * max(0, -SUN[1]); return (amb / (amb + sun)).astype(np.float32)


TINT = _shadow_tint()


def _blur(a, k):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(a, k, mode=('nearest', 'wrap'))


def bump_(d, w): return np.clip(1 - np.abs(d) / w, 0, 1)                # a ridge of half width w around d = 0
def dome_(d, w): return np.sqrt(np.clip(1 - (d / w) ** 2, 0, 1))        # the same with a round back
def rail_(Y, w=0.07): return step(np.abs(Y - 0.5), 0.5 - w, 0.5 - w * 0.75)      # flat fillets along both edges


def p_rope(X, Y, a): t = (X / a + (Y - 0.5) * 0.9 / a * 0.55) % 1; return dome_(Y - 0.5, 0.5) * (0.35 + 0.65 * np.abs(np.sin(math.pi * t)) ** 0.7)


def p_braid(X, Y, a):
    w = 2 * math.pi * X / a; c = np.cos(w); s = 0.24 * np.sin(w); k = 0.115 * np.sqrt(1 + (0.24 * 2 * math.pi / a * c) ** 2) ** 0.8; h1, h2 = dome_(Y - 0.5 - s, k), dome_(Y - 0.5 + s, k); top1 = c > 0; hi, lo = np.where(top1, h1, h2), np.where(top1, h2, h1); near = np.where(top1, np.abs(Y - 0.5 - s), np.abs(Y - 0.5 + s)) < k * 1.35
    h = np.where(hi > 0, 0.45 + 0.55 * hi, np.where(near, 0.05, lo * 0.75)); eye = np.hypot((X / a * 2 % 1 - 0.5) * a / 2, Y - 0.5); return np.maximum(np.maximum(h, dome_(eye, 0.07) * 0.7), rail_(Y))


def p_star(X, Y, a):
    """Eight-pointed stars and crosses, the classic of the old stone masons."""
    x, y = X - a / 2, Y - 0.5; d = np.minimum(np.maximum(np.abs(x), np.abs(y)), np.maximum(np.abs(x + y), np.abs(x - y)) / math.sqrt(2)) - 0.335; r, t = np.hypot(x, y), np.arctan2(y, x); h = 0.18 + 0.82 * step(np.abs(d), 0.045, 0.028); h = np.where(d < -0.045, 0.22 + 0.55 * dome_(r - 0.155, 0.10) * (0.35 + 0.65 * np.abs(np.cos(4 * t)) ** 0.6) + 0.5 * dome_(r, 0.05), h)
    x2, y2 = np.minimum(X, a - X), np.minimum(Y, 1 - Y); r2 = np.hypot(x2, y2); t2 = np.arctan2(y2, x2); return np.maximum(h, np.where(d > 0.045, 0.15 + 0.7 * dome_(r2 - 0.09, 0.06) * (0.5 + 0.5 * np.abs(np.cos(2 * t2))), 0))


def p_palm(X, Y, a):
    """A row of pointed leaves, each with a fan inside."""
    x = X - a / 2; e, R, y0 = 0.17, 0.50, 0.40; ax = np.abs(x); d = np.where(Y > y0, np.hypot(ax + e, (Y - y0) * 0.86) - R, ax + e - R) * 1.0; h = 0.12 + 0.88 * step(np.abs(d + 0.035), 0.040, 0.022); q = np.hypot(x, Y - 0.12); t = np.arctan2(x, Y - 0.12); fan = np.abs(np.cos(t * 3.2)) ** 0.7 * step(q, 0.60, 0.50) * step(q, 0.10, 0.16) * (np.abs(t) < 1.45); h = np.where(d < -0.075, 0.15 + 0.62 * fan, h)
    b = np.minimum(X, a - X); bud = dome_(np.hypot(b * 1.6, Y - 0.80), 0.15); return np.maximum(np.maximum(h, np.where(d > 0.01, bud * 0.75, 0)), rail_(Y, 0.06))


def p_vine(X, Y, a):
    """Vine scroll with grapes and leaves."""
    w = 2 * math.pi * X / a; s = 0.22 * np.sin(w); k = 0.045 * np.sqrt(1 + (0.22 * 2 * math.pi / a * np.cos(w)) ** 2); h = 0.10 + 0.75 * dome_(Y - 0.5 - s, k); rr = np.random.default_rng(3)
    for i, (cx, cy) in enumerate(((0.25 * a, 0.33), (0.75 * a, 0.67))):
        x = (X - cx + a / 2) % a - a / 2; y = (Y - cy) * (1 if i else -1)
        if i == 0:
            for r in range(4):
                for c in range(4 - r): h = np.maximum(h, 0.25 + 0.75 * dome_(np.hypot(x - (c - (3 - r) / 2) * 0.115, y + 0.13 - r * 0.098), 0.066) * (np.hypot(x - (c - (3 - r) / 2) * 0.115, y + 0.13 - r * 0.098) < 0.066))
        else:
            q, t = np.hypot(x, y), np.arctan2(y, x); R = 0.255 * (0.66 + 0.34 * np.abs(np.cos(2.5 * (t - math.pi / 2)))); leaf = step(q - R, 0.012, -0.012); h = np.maximum(h, leaf * (0.45 + 0.45 * np.abs(np.cos(2.5 * (t - math.pi / 2))) ** 0.5 * np.clip(q / 0.12, 0.3, 1)))
    del rr
    for i in range(4): x = (X - (0.12 + 0.25 * i) * a + a / 2) % a - a / 2; q = np.hypot(x, Y - (0.80 if i in (0, 1) else 0.20)); h = np.maximum(h, 0.7 * dome_(q - 0.07, 0.035))
    return np.maximum(h, rail_(Y, 0.05))


def p_rosette(X, Y, a, n=12):
    x, y = X - a / 2, Y - 0.5; r, t = np.hypot(x, y), np.arctan2(y, x); pet = np.abs(np.cos(n / 2 * t)); h = 0.10 + 0.0 * r; R = 0.355; h = np.maximum(h, step(r, R * (0.72 + 0.28 * pet), R * (0.70 + 0.28 * pet) - 0.02) * (0.30 + 0.60 * pet ** 0.5 * np.clip(r / 0.2, 0.4, 1)) * (r > 0.10)); h = np.maximum(h, dome_(r, 0.09)); h = np.maximum(h, dome_(r - 0.43, 0.05) * (0.55 + 0.45 * np.abs(np.cos(18 * t + r * 30)))); return np.where(r > 0.485, 0.85, h)


def p_zig(X, Y, a): t = np.abs(X / a % 1 - 0.5) * 2; d = (Y - 0.15 - 0.55 * t); return np.maximum(np.maximum(dome_(d, 0.11), 0.7 * dome_(d - 0.24, 0.07)), rail_(Y, 0.08)) * 0.95 + 0.05


def p_niche(X, Y, a):
    """Small blind arches with a fluted shell in each head."""
    x = np.abs(X - a / 2); w = a * 0.36; y0 = 0.55; e = 0.10; R = w + e; d = np.where(Y > y0, np.hypot(x + e, Y - y0) - R, x - w); inside = d < 0; q, t = np.hypot(x, Y - y0 + 0.02), np.arctan2(x, Y - y0 + 0.02); sh = 0.10 + 0.45 * np.abs(np.cos(t * 4)) * np.clip(q / w, 0, 1); h = np.where(inside, np.where(Y > y0, sh, 0.08), 0.72 + 0.28 * step(np.abs(d - 0.05), 0.05, 0.03)); return np.where(Y < 0.09, 1.0, h)


def p_net(X, Y, a): u, v = X / a, Y * 2; d = np.minimum(np.abs((u + v) % 1 - 0.5), np.abs((u - v) % 1 - 0.5)); c = np.hypot(((u + 0.0) % 1 - 0.5) * a, ((v + 0.5) % 1 - 0.5) * 0.5); return 0.15 + 0.85 * np.maximum(step(np.abs(0.5 - d), 0.09, 0.05), 0.8 * dome_(c, 0.09))


def p_scale(X, Y, a):
    """Overlapping round scales."""
    n = 3; best = np.zeros_like(X); y = Y * n
    for j in range(-1, n + 1):
        cx = ((X / a - 0.5 * (j % 2)) % 1 - 0.5) * a * n; d = np.hypot(cx, y - j - 0.95); ok = (d < 0.98) & (best == 0); best = np.where(ok, 0.25 + 0.75 * step(d, 0.60, 0.95) + 0.001, best)
    return np.clip(best, 0.12, 1)


PATTERNS = {'rope': (p_rope, 0.55), 'braid': (p_braid, 1.10), 'star': (p_star, 1.0), 'palm': (p_palm, 0.74), 'vine': (p_vine, 1.6), 'rosette': (p_rosette, 1.0), 'zig': (p_zig, 0.60), 'niche': (p_niche, 0.62), 'net': (p_net, 0.5), 'scale': (p_scale, 0.5)}
_maps = {}


def relief(pat, h, depth, N=96):
    """Relief picture of a pattern `h` metres high → height (metres), darkening of its hollows, sun shadows for 16 directions of the band."""
    key = (pat, round(h, 3), round(depth, 4))
    if key in _maps: return _maps[key]
    from scipy.ndimage import map_coordinates
    f, a = PATTERNS[pat]; n = max(8, int(round(a * N))); X, Y = np.meshgrid((np.arange(n) + .5) / N, 1 - (np.arange(N) + .5) / N); Z = _blur(np.clip(f(X, Y, n / N), 0, 1).astype(np.float32), 0.7) * depth; px = N / h; ao = np.zeros_like(Z)
    for s_ in (0.010, 0.026): ao = np.maximum(ao, np.clip((_blur(Z, s_ * px) - Z) / (s_ * 0.75), 0, 1))
    lo = max(0.05, -SUN[1]); far = depth / lo; P = np.concatenate([Z, Z, Z], 1); yy, xx = np.mgrid[0:N, 0:n]; sh = []
    for k in range(16):
        t = 2 * math.pi * k / 16; lx, lz = SUN[0] * math.cos(t) + SUN[2] * math.sin(t), -SUN[0] * math.sin(t) + SUN[2] * math.cos(t); m = np.zeros_like(Z)
        for d in np.linspace(far / 14, far, 14): m = np.maximum(m, map_coordinates(P, [yy - lz * d * px, xx + n + lx * d * px], order=1, mode='nearest') - Z - lo * d)
        sh.append(_blur(step(m, 0.0004, 0.0035), 0.6))
    _maps[key] = (Z[..., None], ao[..., None], [x[..., None] for x in sh], n / N); return _maps[key]


# ==================================================================================================== stone
HONEY = ('#dacbab', '#d0bd96', '#e3d7bb', '#c9b48c', '#d7c6a1', '#c3ac82', '#decfae', '#d3c19c')
PALE = ('#e1d6bf', '#d8c9ab', '#e7decb', '#d3c3a3', '#ded0b6', '#cdbc9d')
BLOCK = ('#c8bba2', '#baab90', '#d2c6ae', '#ac9d82', '#c0b196')
OLD = ('#c6b697', '#b9a784', '#cfc1a5', '#ae9b79', '#bfae8c', '#a49171')


def patina(q, c, age, s, ground=0.9):
    """Weather on limestone: ochre skin, dark crust under ledges and in the rain's path, washed-out edges, dust near the street."""
    wall = 1 - np.abs(q.NG[:, 2]); big = q.fbm(0.30, 4, 0.6, s + 31); mid = q.fbm(1.1, 4, 0.6, s + 32); c = mix(c, c * C('#f1d3a4') * 1.10, step(big, 0.46, 0.74) * 0.55 * age); c = mix(c, sat(c, 0.55, 1.10), step(mid, 0.58, 0.80) * 0.45)
    under = np.exp(-np.minimum(q.up, 9) / 0.40) * wall; st = q.fbm((3.6, 3.6, 0.22), 4, 0.62, s + 33); k = np.clip(step(st, 0.50, 0.78) * (0.30 + 1.0 * under) * age + step(under + (st - 0.5) * 0.6, 0.45, 1.0) * 0.45 * age, 0, 0.85) * wall; c = c * mix(1.0, C('#a2937e'), k)
    d = step(q.ao, 0.20, 0.95) * (0.30 + 0.45 * age); c = c * mix(1.0, C('#9c8261'), d); g = step(q.z + mid * 0.8 - 0.4, ground, -0.1) * step(q.z, -4.5, -3.0) * wall * (0.25 + 0.4 * age); c = mix(c, c * C('#cbbfab') * 1.02, g); return c, np.clip(k * 0.6 + d * 0.5 + g * 0.5, 0, 1)


def ashlar(name, seed=0, size=0.52, course=0.29, age=0.5, pal=HONEY, joint=0.014, tint=1.0, rough_=1.0, wear=0.35, ground=0.9, period=0.0):
    """Cut limestone in courses of slightly different height; every block has its own tone, some have weathered back and gone pitted.
    period: the pattern repeats along the wall after this length (pieces that stand end to end)."""
    P = np.array([lin(x) for x in pal]); avg = P.mean(0)

    def f(q):
        s = seed * 41 + 7; Pn = q.P
        if period: a = q.u / period * 2 * math.pi; Pn = np.column_stack([period / 2 / math.pi * np.cos(a), period / 2 / math.pi * np.sin(a) + 40, q.v]).astype(np.float32)
        nz = lambda k, o=4, g=0.6, e=0: fbm(Pn, k, o, g, s + e)
        w1 = nz(1.3, 3, 0.6, 1) - 0.5; v = q.v + 0.034 * np.sin(q.v * 3.3 + s) + 0.016 * np.sin(q.v * 8.1 + 2.1 * s) + w1 * 0.020; u = q.u + w1 * 0.03 + 0.5 * size
        d, r, (fx, fy), row = courses(u, v, size, course, joint, 0.62, None, s); n = nz(7, 4, 0.62, 2); fine = nz(42, 3, 0.6, 3); dx, dy = np.minimum(fx, 1 - fx) * size, np.minimum(fy, 1 - fy) * course; cr = 0.055 * (0.35 + 1.1 * nz(2.7, 3, 0.6, 4)); corner = cr - np.hypot(np.maximum(cr - dx, 0), np.maximum(cr - dy, 0)); d = np.minimum(d, corner - joint / 2) + (n - 0.56) * 0.020 * rough_
        m = step(d, -0.002, 0.007); i = (r * len(P) * 0.9999).astype(int); r2 = rand((r * 99991).astype(int), seed=s + 1); r3 = rand((r * 99991).astype(int), seed=s + 2); c = sc(mix(P[i], avg, 0.15), (0.86 + 0.26 * r2) * (0.82 + 0.36 * n) * (0.95 + 0.10 * fine))
        worn = np.clip(step(r3, 1 - wear, 1 - wear * 0.45) * step(n + (nz(1.9, 3, 0.6, 5) - 0.5) * 0.8, 0.40, 0.60), 0, 1); f1, _, r4, _ = cells(Pn, 0.045, 0.95, s + 6); pit = step(f1, 0.016 * r4, 0.007 * r4) * worn; c = mix(c, c * C('#e0cfb2') * 0.92, worn * 0.8); c = sc(c, 1 - 0.50 * pit)
        pil = step(d, 0.0, 0.050); lip = 1 - step(d, 0.006, 0.030); c = sc(c, 1 + 0.10 * lip * m); jc = sc(C('#a58d68'), (0.55 + 0.55 * n)); deep = step(d, 0.004, -0.004); c = mix(c, jc, (1 - m) * 0.85); c = sc(c, 1 - 0.30 * deep)
        h = m * 0.010 + pil * 0.010 * rough_ + (r2 - 0.5) * 0.010 + (n - 0.5) * 0.010 * rough_ + fine * 0.0016 - worn * 0.010 - pit * 0.008; c, dd = patina(q, c, age, s, ground); c = mix(c, sat(c, 0.9, 1.22), q.edge * 0.45); return dict(c=c, h=h, paint=tint * (1 - 0.25 * dd), rough=0.92)
    return Mat(name, f, avg=avg * 0.92, rough=0.92, spec=0.2)


def hewn(name, seed=0, age=0.4, pal=PALE, tint=1.0, joints=True, vary=0.22, worn=1.0, rough=1.0):
    """Single dressed pieces: arch stones, sills, posts, steps. One tone per face (rnd); joints: a fine dark line where uv leaves 0..1. worn: share of the pits and of the lichen; rough: of the uneven skin (low sun along it drew speckles)."""
    P = np.array([lin(x) for x in pal]); avg = P.mean(0)

    def f(q):
        s = seed * 43 + 11; r = q.rnd; r2 = rand((r * 99991).astype(int), seed=s); n = q.fbm(8, 4, 0.62, s + 1); fine = q.fbm(48, 3, 0.6, s + 2); mid = q.fbm(1.6, 3, 0.6, s + 3); c = sc(P[(r * len(P) * 0.9999).astype(int)], (1 - vary / 2 + vary * r2) * (0.82 + 0.34 * n) * (0.94 + 0.12 * fine)); f1, _, r4, _ = cells(q.P, 0.040, 0.95, s + 4); pit = step(f1, 0.012 * r4, 0.005 * r4) * step(mid, 0.52, 0.66) * worn; c = sc(c, 1 - 0.40 * pit); h = ((n - 0.5) * 0.008 + fine * 0.0014 - pit * 0.006) * rough
        if joints: e = np.minimum(q.uv[:, 0], 1 - q.uv[:, 0]); has = np.abs(q.uv[:, 0]) + np.abs(q.uv[:, 1]) > 0; k = np.where(has, step(e, 0.055, 0.015), 0); c = sc(c, 1 - 0.55 * k); h = h - 0.006 * k
        top = step(q.NG[:, 2], 0.55, 0.85); a, m2 = q.fbm(1.9, 4, 0.6, s + 5), q.fbm(11, 3, 0.6, s + 6); c = c * mix(1.0, C('#a4977f'), top * step(a + 0.4 * (m2 - 0.5), 0.45, 0.72) * (0.35 + 0.6 * age)); f2, _, r5, _ = cells(q.P, 0.060, 0.9, s + 7); c = mix(c, C('#c79a4e') * 0.9, top * step(f2, 0.018 * r5, 0.010 * r5) * step(a, 0.52, 0.64) * 0.55 * worn)      # what lies open to the sky: a grey skin and ochre lichen
        c, dd = patina(q, c, age, s); c = mix(c, sat(c, 0.9, 1.25), q.edge * 0.6); return dict(c=c, h=h, paint=tint * (1 - 0.25 * dd), rough=0.9)
    return Mat(name, f, avg=avg * 0.9, rough=0.9, spec=0.22)


def carved(name, pat, h, depth=0.030, seed=0, age=0.4, pal=PALE, tint=1.0, dens=1.7, fit=True):
    """Carved band or panel. uv: (metres along, 0..1 across) as written by MB.sweep and MB.band; rnd = direction of the band (angle / 360°)."""
    P = np.array([lin(x) for x in pal]); avg = P.mean(0)

    def f(q):
        Z, ao, sh, a = relief(pat, h, depth); s = seed * 47 + 3; lod = max(1.0, 96 / h / 170); U, V = q.uv[:, 0] / (h * a), np.clip(q.uv[:, 1], 0.001, 0.999); z = sample(Z, U, V, True, lod)[:, 0]; o = sample(ao, U, V, True, lod)[:, 0]; k = (np.round(q.rnd * 16).astype(int)) % 16; front = step(-q.NG[:, 1], 0.6, 0.9); m = np.zeros(q.n, np.float32)
        for j in np.unique(k): w = k == j; m[w] = sample(sh[j], U[w], V[w], True, lod)[:, 0]
        n = q.fbm(8, 4, 0.62, s + 1); fine = q.fbm(48, 3, 0.6, s + 2); i = np.floor(q.uv[:, 0] / max(0.45, h * a * round(0.55 / (h * a)) if h * a < 0.55 else h * a)); r = rand(i.astype(int), seed=s); c = sc(P[(r * len(P) * 0.9999).astype(int)], (0.92 + 0.14 * r) * (0.86 + 0.28 * n) * (0.95 + 0.10 * fine)); c = c * mix(1.0, C('#a88f6c') * 0.80, np.clip(o * 1.15, 0, 1)); c = c * mix(1.0, TINT * 1.05, m * front); hi = step(z / depth, 0.7, 1.0) * (1 - m); c = sc(c, 1 + 0.10 * hi); wear = step(q.fbm(1.7, 4, 0.6, s + 4), 0.62, 0.80) * 0.4; c = mix(c, sc(avg[None] * np.ones((q.n, 3), np.float32), 0.75 + 0.3 * n), wear)
        c, dd = patina(q, c, age, s); return dict(c=c, h=z * (1 - wear) + (n - 0.5) * 0.004, paint=tint * (1 - 0.25 * dd), rough=0.9)
    m = Mat(name, f, avg=avg * 0.78, rough=0.9, spec=0.2, bump=0.8); m.dens = dens; return m


def grooved(name, seed=0, age=0.35, pal=PALE):
    """Pierced panels: a line cut around every opening and along the edges (uv v: 0 at the opening, 1 at the border of the piece)."""
    base = hewn(name + '_b', seed, age, pal, joints=False, vary=0.08)

    def f(q): o = base.f(q); v = q.uv[:, 1]; k = step(np.abs(v - 0.30), 0.13, 0.05); e = step(v, 0.90, 1.0) * 0.6; o['c'] = sc(o['c'] * mix(1.0, C('#a98f6d'), np.maximum(k, e) * 0.75), 1 - 0.25 * k); o['h'] = o['h'] - 0.012 * k - 0.006 * e; return o
    return Mat(name, f, avg=base.avg, rough=0.9, spec=0.22)


def screed(name, seed=0, color='#cdbb99', age=0.5, slabs=0.0, tint=0.6):
    """Flat roofs: lime plaster smoothed by hand, cracked and mended; slabs: size of stone flags instead."""
    base = C(color); P = np.array([lin(x) for x in ('#d2bf99', '#c6b189', '#dccba8', '#bda680', '#cfba90')])

    def f(q):
        s = seed * 53 + 9; big = q.fbm(0.45, 4, 0.6, s); n = q.fbm(4, 5, 0.62, s + 1); fine = q.fbm(40, 3, 0.6, s + 2)
        if slabs:
            w = (q.fbm(1.4, 3, 0.6, s + 3) - 0.5) * 0.05; d, r, _, _ = courses(q.u + w, q.v + w, slabs * 1.35, slabs, 0.016, 0.55, None, s); d = d + (n - 0.55) * 0.016; m = step(d, -0.002, 0.008); r2 = rand((r * 9999).astype(int), seed=s); c = sc(P[(r * 4.999).astype(int)], (0.86 + 0.24 * r2) * (0.84 + 0.32 * n) * (0.95 + 0.1 * fine)); c = mix(c, sc(C('#94805f'), 0.6 + 0.6 * n), (1 - m) * 0.9); h = m * 0.007 + step(d, 0, 0.05) * 0.005 + (r2 - .5) * 0.004 + n * 0.004; pol = step(big, 0.45, 0.7); c = mix(c, sat(c, 0.85, 1.12), pol * 0.5)
        else:
            c = sc(mix(base * 0.88, base * 1.08, step(big, 0.3, 0.7)), 0.80 + 0.36 * n); w = np.stack([q.fbm(1.7, 4, 0.6, s + k) for k in (4, 5, 6)], 1) - 0.5; _, e, r, _ = cells(q.P + w * 0.8, 1.5, 0.9, s + 7); k = step(e, 0.012, 0.003) * step(big, 0.42, 0.55); c = sc(c, 1 - 0.5 * k); patch = (r > 0.80) * step(n, 0.40, 0.55); c = mix(c, C('#dccdb0') * 0.95, patch * 0.5); h = n * 0.006 + fine * 0.0012 - k * 0.004
        d = step(q.ao, 0.12, 0.85) * 0.6; c = c * mix(1.0, C('#a08a68'), d); dust = step(q.fbm(1.0, 5, 0.65, s + 8), 0.60, 0.75) * 0.35 * age; c = mix(c, C('#b59c74'), dust); return dict(c=c, h=h, paint=tint, rough=0.9)
    return Mat(name, f, avg=(P.mean(0) if slabs else base) * 0.88, rough=0.9, spec=0.2)


def cliffstone(name, seed=0, age=0.6, period=0.0, tint=1.0, size=0.95, course=0.50, pal=OLD):
    """Big rough blocks of retaining walls: bossed faces, wide joints, weeds of the wall as dark spots."""
    P = np.array([lin(x) for x in pal]); avg = P.mean(0)

    def f(q):
        s = seed * 59 + 13; Pn = q.P
        if period: a = q.u / period * 2 * math.pi; R = period / 2 / math.pi; Pn = np.column_stack([R * np.cos(a), R * np.sin(a) + 40, q.v]).astype(np.float32)
        nz = lambda k, o=4, g=0.6, e=0: fbm(Pn, k, o, g, s + e)
        w1 = nz(1.1, 3, 0.6, 1) - 0.5; w2 = nz(1.1, 3, 0.6, 9) - 0.5; v = q.v + 0.06 * np.sin(q.v * 2.1 + s) + w1 * 0.05; u = q.u + w2 * 0.06; row = np.floor(v / course).astype(int); off = rand(row, seed=s); x = u / size + off * (1 if not period else 1); col = np.floor(x).astype(int); fx = x - col; nc = max(1, int(round(period / size))) if period else 1 << 30; cm = np.mod(col, nc); a = (rand(cm, row, seed=s + 5) - 0.5) * 0.6; b_ = (rand(np.mod(col + 1, nc), row, seed=s + 5) - 0.5) * 0.6; lf, rt = fx < a, fx > 1 + b_; col = np.where(lf, col - 1, np.where(rt, col + 1, col)); cm = np.mod(col, nc); a = (rand(cm, row, seed=s + 5) - 0.5) * 0.6; b_ = (rand(np.mod(col + 1, nc), row, seed=s + 5) - 0.5) * 0.6; W = 1 + b_ - a; fx = (x - col - a) / W; fy = v / course - row
        n = nz(4.5, 5, 0.62, 2); fine = nz(30, 3, 0.6, 3); dx, dy = np.minimum(fx, 1 - fx) * W * size, np.minimum(fy, 1 - fy) * course; cr = 0.10 * (0.4 + 1.1 * nz(2.2, 3, 0.6, 4)); d = np.minimum(np.minimum(dx, dy), cr - np.hypot(np.maximum(cr - dx, 0), np.maximum(cr - dy, 0))) - 0.012 + (n - 0.55) * 0.05; m = step(d, -0.004, 0.012); r = rand(cm, row, seed=s + 1); r2 = rand(cm, row, seed=s + 2); boss = np.sqrt(np.clip(d / (0.30 * course), 0, 1))
        c = sc(mix(P[(r * len(P) * 0.9999).astype(int)], avg, 0.15), (0.84 + 0.28 * r2) * (0.72 + 0.52 * n) * (0.93 + 0.14 * fine)); c = sc(c, 0.86 + 0.20 * boss); c = mix(c, sc(C('#6d5a40'), 0.45 + 0.6 * n), (1 - m) * 0.9); f1, _, r4, _ = cells(Pn, 0.06, 0.95, s + 6); pit = step(f1, 0.020 * r4, 0.009 * r4) * step(nz(1.5, 3, 0.6, 7), 0.50, 0.64); c = sc(c, 1 - 0.5 * pit); h = m * 0.018 + boss * 0.045 * (0.5 + 0.8 * r2) + (n - 0.5) * 0.030 + fine * 0.003 - pit * 0.010
        big = nz(0.45, 4, 0.6, 8); c = mix(c, c * C('#efcf9f') * 1.1, step(big, 0.48, 0.72) * 0.45); st = fbm(Pn, (3.0, 3.0, 0.20), 4, 0.62, s + 10); k = step(st, 0.52, 0.80) * 0.55 * age; c = c * mix(1.0, C('#8d7d68'), k); li = step(nz(2.4, 6, 0.68, 11), 0.62, 0.70) * 0.5 * age; c = mix(c, sc(C('#a39a78'), 0.6 + 0.7 * n), li); c = c * mix(1.0, C('#9c8261'), step(q.ao, 0.2, 0.95) * 0.5); c = mix(c, sat(c, 0.9, 1.25), q.edge * 0.5); return dict(c=c, h=h, paint=tint * (1 - 0.3 * k), rough=0.93)
    return Mat(name, f, avg=avg * 0.80, rough=0.93, spec=0.2)


# ==================================================================================================== metal and leaves
EYE0 = np.array((-1.5, -13.0, 4.5), np.float32)


def shiny(name, color, base=None, rough=0.25, hammer=0.0, tarnish=0.35, seed=0, art=None):
    """Copper, brass, tinned copper: mirrors the evening sky, the street and the sun in its own colour; brown skin in the hollows.
    art: function of the sample set → normal offset (n, 3), dark grooves 0..1."""
    T_ = C(color); D = C(base) if base else T_ * 0.35

    def f(q):
        n = q.N.astype(np.float32); s = seed * 31 + 5; w = np.stack([q.fbm(16, 2, 0.5, s + k) - 0.5 for k in range(3)], 1) * 0.16
        if hammer: f1, _, _, _ = cells(q.P, 0.030, 0.9, s + 9); w = w + np.stack([q.fbm(38, 1, 0.5, s + 3 + k) - 0.5 for k in range(3)], 1) * hammer; w = w * (1.0 + step(f1, 0.016, 0.004)[:, None])
        n = n + w; dk = 0.0
        if art: dn, dk = art(q); n = n + dn
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; v = q.P - EYE0; v /= np.linalg.norm(v, axis=1, keepdims=True); r = v - 2 * (v * n).sum(1)[:, None] * n; e = np.zeros((q.n, 3), np.float32); g = np.random.default_rng(3)
        for k in range(5): d = r + g.normal(0, rough * 0.8, 3).astype(np.float32); d /= np.linalg.norm(d, axis=1, keepdims=True); dim = 0.30 + 0.95 * step(d[:, 2], 0.05, 0.75) + 0.55 * step(d[:, 2], -0.15, -0.8); e += sc(LOOK.env(d.astype(np.float32)), dim) / 5
        free = (q.up > 90) | (q.up < 0.14); roof = np.where(free, 1.0, 0.45); vis = np.clip(1 - 0.85 * q.ao, 0, 1) * roof; hot = np.clip((r * SUN).sum(1), 0, 1) ** (2.2 / rough ** 2) * (q.ao < 0.5) * free; t = np.clip(step(q.fbm(5, 4, 0.62, s + 7), 0.45, 0.75) * tarnish + step(q.ao, 0.3, 0.9) * 0.5 + dk, 0, 0.88); tone_ = T_[None] * (1 - 0.65 * t[:, None])
        return dict(c=sc(D[None] * np.ones((q.n, 3), np.float32), 1 - 0.4 * t), h=np.zeros(q.n, np.float32), rough=0.8, emit=(tone_ * (sc(e, vis) + LOOK.sun[None] * (0.55 * hot)[:, None])).astype(np.float32))
    return Mat(name, f, avg=T_ * 0.6, rough=0.8, spec=0.2)


def engraving(q):
    """Chased ornament of a round tray (uv −1..1 over the disc): star in the middle, ring of petals, plaited band, line rings; slightly hollow."""
    def h(X, Z):
        p = np.hypot(X, Z); t = np.arctan2(Z, X); o = sum(bump_(p - a, 0.016) for a in (0.31, 0.35, 0.63, 0.67, 0.90)); s8 = p * (1 + 0.30 * np.abs(((t * 8 / (2 * math.pi)) % 1) - 0.5) * 2); o = np.maximum(o, np.where(p < 0.30, np.maximum(bump_(s8 - 0.26, 0.035), 0.8 * step(s8, 0.17, 0.12)), 0)); a = np.abs(((t * 12 / (2 * math.pi)) % 1) - 0.5) * 2; r = (p - 0.37) / 0.24; pet = (0.92 - a) - 0.9 * np.clip(r, 0, 1) ** 1.7
        o = np.maximum(o, np.where((p > 0.36) & (p < 0.62), np.maximum(bump_(pet, 0.16), 0.75 * step(pet, 0.28, 0.40)), 0)); w = 0.075 * np.sin(t * 14); return np.maximum(o, np.where((p > 0.67) & (p < 0.90), np.maximum(bump_(p - 0.785 - w, 0.030), bump_(p - 0.785 + w, 0.030)), 0))
    X, Z = q.uv[:, 0], q.uv[:, 1]; e = 0.012; h0 = h(X, Z); gx, gz = (h(X + e, Z) - h0) / e, (h(X, Z + e) - h0) / e; ex = np.array([[1, 0, 0]], np.float32); ez = np.where(np.abs(q.NG[:, 2:3]) > 0.7, np.array([[0, 1, 0]], np.float32), np.array([[0, 0, 1]], np.float32)); p = np.hypot(X, Z); return (-(0.030 * gx + 0.36 * X)[:, None] * ex - (0.030 * gz + 0.36 * Z)[:, None] * ez).astype(np.float32), ((1 - np.clip(h0, 0, 1)) * 0.42 * step(p, 0.92, 0.88)).astype(np.float32)


def terracotta(name, color='#b97a52', seed=0, wave=False):
    """Fired clay from the wheel: turning lines, smoky patches, pale lime near the ground. wave: band with a scratched wavy line."""
    A = C(color); lime = C('#e2cfb2'); smoke = C('#6b4632')

    def f(q):
        s = seed * 13 + 7; n = q.fbm(4.0, 4, 0.6, s); fine = q.fbm(42, 3, 0.6, s + 1); tl = np.sin(q.z * 390 + (q.fbm(3, 2, 0.5, s + 2) - 0.5) * 9) * 0.5 + 0.5; c = sc(A, (0.80 + 0.42 * n) * (0.90 + 0.20 * fine) * (0.95 + 0.08 * tl)); fire = step(q.fbm(1.7, 3, 0.6, s + 3), 0.54, 0.74) * 0.50; c = mix(c, sc(smoke, 0.8 + 0.5 * n), fire); b = step(q.z + (q.fbm(6, 3, 0.6, s + 4) - 0.5) * 0.5, 0.36, 0.05) * 0.42 + step(q.fbm(9, 4, 0.65, s + 5), 0.60, 0.72) * 0.30; c = mix(c, lime, b); h = tl * 0.0010 + fine * 0.0008
        if wave: u, v = q.uv[:, 0], q.uv[:, 1]; d = np.abs(v - 0.5 - 0.26 * np.sin(u * 2 * math.pi)); g = step(d, 0.13, 0.06); c = sc(c, 1 - 0.50 * g); h = h - 0.004 * g
        c = sc(c, 1 - 0.35 * step(q.ao, 0.3, 0.9)); c = mix(c, c * 1.25, q.edge * 0.5); return dict(c=c, h=h, rough=0.88)
    return Mat(name, f, avg=A * 0.85, rough=0.88, spec=0.2)


CLAY = {}
def clay(color='#b97a52', wave=False):
    key = 'clay' + ('w' if wave else '') + color.lstrip('#')
    if key not in CLAY: CLAY[key] = terracotta(key, color, len(CLAY), wave)
    return CLAY[key]


def leafmass(name, cols, size=0.055, seed=0, dark=0.62):
    """Dense foliage seen from outside: overlapping leaves with dark gaps, drawn on simple lumps (single leaves stand in front of it)."""
    P = np.array([lin(x) for x in cols])

    def f(q):
        s = seed * 29 + 3; w = np.stack([q.fbm(9, 2, 0.5, s + k) - 0.5 for k in range(3)], 1) * size * 0.9; f1, e, r, _ = cells(q.P + w, size, 0.95, s); g1, _, r2, _ = cells(q.P + w, size * 2.6, 0.95, s + 5); k = np.clip(f1 / (size * 0.62), 0, 1); c = P[(r * len(P) * 0.9999).astype(int)]; c = sc(c, (1.12 - 0.55 * k ** 1.6) * (0.72 + 0.50 * r2)); gap = step(k, 0.70, 1.0); c = sc(c, 1 - dark * gap); return dict(c=c, h=(1 - k) * 0.018, rough=0.7)
    return Mat(name, f, avg=P.mean(0) * 0.7, rough=0.7, spec=0.2, soft=0.12)


# ==================================================================================================== builder with arches, mouldings, bands
def flat_top(a, b, z, h, n=1): return [(a, z), (b, z)]
def nseg(w): return 6 if w < 0.62 else 8 if w < 1.35 else 12 if w < 2.6 else 14          # pieces of an arch: hole, ring and glass must agree
def round_arch(a, b, z, h=None, n=10): return arch_pts(a, b, z, (b - a) / 2 if h is None else h, n)
def ogee(a, b, z, h, n=10):
    """Arch whose tip bends upwards (the elegant evening line of Artuqid windows)."""
    c, w = (a + b) / 2, (b - a) / 2; p = []
    for i in range(n // 2 + 1): t = i / (n // 2); p.append((a + w * (1 - math.cos(math.pi / 2 * t)) * 0.92 + w * 0.08 * t ** 3, z + h * (0.80 * math.sin(math.pi / 2 * t) + 0.20 * t ** 4)))
    return p + [(2 * c - x, zz) for x, zz in p[-2::-1]]


class MB(B):
    def box(s, x0, x1, y0, y1, z0, z1, mat, skip='', bev=0.0):
        """Like B.box; the foot of a house is cut 1.1 m below the street, so that only its visible part gets a sharp picture."""
        if z0 <= BASE + 1e-6 and -0.6 < z1 < 1.0 and not bev: super().box(x0, x1, y0, y1, z0, -1.1, mat, skip); super().box(x0, x1, y0, y1, -1.1, z1, mat, skip)
        else: super().box(x0, x1, y0, y1, z0, z1, mat, skip, bev)

    def awall(s, x0, x1, z0, z1, y, holes, mat, depth=0.35, reveal=None, top=None, n=None):
        """Front wall in the plane y. holes: (xa, xb, za, zb[, rise[, arch function[, depth]]]). top: points of a stepped or curved upper edge."""
        reveal_ = reveal; xs = sorted({x0, x1, *[h[0] for h in holes], *[h[1] for h in holes]}); zs = sorted({z0, z1, *[h[2] for h in holes], *[h[3] for h in holes]} | ({0.0} if z0 < 0 < z1 else set()) | ({-1.1} if z0 == BASE and z1 > 0 else set())); xs = [v for v in xs if x0 <= v <= x1]; zs = [v for v in zs if z0 <= v <= z1]; ny = len(zs) - 1
        free = [[not any(h[0] - 1e-6 < (xs[i] + xs[i + 1]) / 2 < h[1] and h[2] < (zs[j] + zs[j + 1]) / 2 < h[3] for h in holes) for j in range(ny)] for i in range(len(xs) - 1)]; used = [[False] * ny for _ in free]
        for j in range(ny):                                                   # sideways first; upwards only while the run keeps its width (no slivers)
            for i in range(len(free)):
                if used[i][j] or not free[i][j]: continue
                i1 = i
                while i1 + 1 < len(free) and free[i1 + 1][j] and not used[i1 + 1][j]: i1 += 1
                j1 = j
                while j1 + 1 < ny and zs[j1 + 1] != 0.0 and all(free[a][j1 + 1] and not used[a][j1 + 1] for a in range(i, i1 + 1)) and not (i and free[i - 1][j1 + 1] and not used[i - 1][j1 + 1]) and not (i1 + 1 < len(free) and free[i1 + 1][j1 + 1] and not used[i1 + 1][j1 + 1]): j1 += 1
                for a in range(i, i1 + 1):
                    for q in range(j, j1 + 1): used[a][q] = True
                s.quad((xs[i], y, zs[j]), (xs[i1 + 1], y, zs[j]), (xs[i1 + 1], y, zs[j1 + 1]), (xs[i], y, zs[j1 + 1]), mat)
        for h in holes:
            a, b, c, d = h[:4]; rise = h[4] if len(h) > 4 else 0; fn = (h[5] if len(h) > 5 else None) or arch_pts; dp = h[6] if len(h) > 6 else depth; e = y + dp; reveal = (reveal_ or mat) if dp < 0.9 else mat; s.quad((a, y, c), (a, e, c), (a, e, d - rise), (a, y, d - rise), reveal); s.quad((b, e, c), (b, y, c), (b, y, d - rise), (b, e, d - rise), reveal)
            if c > z0 + 1e-6: s.quad((a, y, c), (b, y, c), (b, e, c), (a, e, c), reveal)
            if not rise: s.quad((a, e, d), (b, e, d), (b, y, d), (a, y, d), reveal); continue
            p = fn(a, b, d - rise, rise, n or nseg(b - a)); m = max(range(len(p)), key=lambda i: p[i][1]); sid = s._sid()
            for i in range(len(p) - 1): s.quad((p[i][0], e, p[i][1]), (p[i + 1][0], e, p[i + 1][1]), (p[i + 1][0], y, p[i + 1][1]), (p[i][0], y, p[i][1]), reveal, smooth=sid)
            for i in range(m): s.face(((a, y, d), (p[i][0], y, p[i][1]), (p[i + 1][0], y, p[i + 1][1])), mat)
            for i in range(m, len(p) - 1): s.face(((b, y, d), (p[i][0], y, p[i][1]), (p[i + 1][0], y, p[i + 1][1])), mat)
        if top: s.face([(x0, y, z1), (x1, y, z1)] + [(px, y, pz) for px, pz in top[::-1]], mat)

    def sweep(s, path, prof, y, mat, closed=False, mats=None, ends=True):
        """Moulding along a line in the plane y. path: (x, z) points, the outer side lies on the left of the walking direction (left springer →
        apex → right springer); prof: (outwards, towards the street) points from the inner to the outer edge; mats: material of each strip."""
        P = np.asarray(path, float); n = len(P); m = n if closed else n - 1; d = np.array([P[(i + 1) % n] - P[i] for i in range(m)]); L = np.linalg.norm(d, axis=1); d /= L[:, None]; N = np.stack([-d[:, 1], d[:, 0]], 1); at = np.concatenate([[0], np.cumsum(L)]); M = []
        for i in range(n): a = N[(i - 1) % m] if closed or i > 0 else N[0]; b = N[i % m] if closed or i < m else N[-1]; M.append((a + b) / max(0.35, 1 + a @ b))
        kink = [i > 0 and N[i - 1] @ N[i] < 0.80 for i in range(m)]; R = [round(math.atan2(d[i][1], d[i][0]) / 2 / math.pi % 1, 4) for i in range(m)]
        for j in range(len(prof) - 1):
            (o0, p0), (o1, p1) = prof[j], prof[j + 1]; mt = mats[j] if mats and mats[j] else mat; sid = s._sid()
            for i in range(m):
                if kink[i]: sid = s._sid()
                k = (i + 1) % n; a, b = P[i] + M[i] * o0, P[k] + M[k] * o0; c, e = P[k] + M[k] * o1, P[i] + M[i] * o1; q = ((a[0], y - p0, a[1]), (b[0], y - p0, b[1]), (c[0], y - p1, c[1]), (e[0], y - p1, e[1])); uv = ((at[i], 0), (at[i + 1], 0), (at[i + 1], 1), (at[i], 1)) if hasattr(mt, 'dens') else ((0.5, 0), (0.5, 0), (0.5, 1), (0.5, 1)); s.face(q, mt, uv, R[i] if hasattr(mt, 'dens') else 0.37 + 0.05 * (j % 3), False, sid)
        if ends and not closed:
            for i, f in ((0, True), (n - 1, False)): s.face([(P[i][0] + M[i][0] * o, y - p, P[i][1] + M[i][1] * o) for o, p in prof] + [(P[i][0] + M[i][0] * prof[-1][0], y + .01, P[i][1] + M[i][1] * prof[-1][0]), (P[i][0] + M[i][0] * prof[0][0], y + .01, P[i][1] + M[i][1] * prof[0][0])], mat, flip=not f)

    def band(s, x0, x1, z0, z1, y, mat, start=0.0):
        """Flat carved strip on the front (its picture runs in metres along x)."""
        s.face(((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)), mat, ((start, 0), (start + x1 - x0, 0), (start + x1 - x0, 1), (start, 1)), 0.0)

    def disc(s, x, z, r, y, mat, n=14, out=0.0):
        """Round carved panel (rosette): the picture fills the square around it."""
        p = [(x + r * math.cos(2 * math.pi * i / n), z + r * math.sin(2 * math.pi * i / n)) for i in range(n)]; s.face([(a, y - out, c) for a, c in p], mat, [((a - x + r), (c - z + r) / 2 / r) for a, c in p], 0.0)

    def vouss(s, path, w, y, out, mat, n=None, key=0.0, side=True):
        """Ring of arch stones along the edge `path` (points of an arch): one face per stone, keystone a little larger."""
        P = np.asarray(path, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); n = n or max(5, int(round(L[-1] / 0.30)) | 1); at = lambda t: np.array([np.interp(t, L, P[:, 0]), np.interp(t, L, P[:, 1])]); T = np.linspace(0, L[-1], n + 1)

        def nrm(t): a, b = at(max(0, t - 0.02 * L[-1])), at(min(L[-1], t + 0.02 * L[-1])); d = b - a; d /= np.linalg.norm(d) + 1e-9; return np.array([-d[1], d[0]])
        Q = [at(t) for t in T]; W = [nrm(t) for t in T]; W[0] = np.array([-1.0, 0]); W[-1] = np.array([1.0, 0]); mid = [k for k in range(len(P)) if T[0] < L[k] < T[-1]]
        for i in range(n):
            o = out + 0.004 * ((i * 7) % 3) + (key if i == n // 2 else 0); ww = w + (0.05 if i == n // 2 and key else 0); inner = [Q[i]] + [P[k] for k in mid if T[i] + 1e-3 < L[k] < T[i + 1] - 1e-3] + [Q[i + 1]]; a, b = Q[i] + W[i] * ww, Q[i + 1] + W[i + 1] * ww
            if W[i] @ W[i + 1] < 0.93: c = (Q[i] + Q[i + 1]) / 2 + (W[i] + W[i + 1]) / np.linalg.norm(W[i] + W[i + 1]) * ww * 1.02; outer = [b, c, a]
            else: outer = [b, a]
            pts = inner + outer; k = len(inner); uv = [(j / (k - 1), 0) for j in range(k)] + [(1, 1), (0, 1)] if len(outer) == 2 else [(j / (k - 1), 0) for j in range(k)] + [(1, 1), (0.5, 1), (0, 1)]; s.face([(p[0], y - o, p[1]) for p in pts], mat, uv)
            if side:
                for p, q in zip(outer[:-1], outer[1:]) if o > 0.045 else (): s.face(((q[0], y - o, q[1]), (p[0], y - o, p[1]), (p[0], y + .01, p[1]), (q[0], y + .01, q[1])), mat, ((0.5, 0), (0.5, 0), (0.5, 1), (0.5, 1)))
                for p, q in zip(inner[:-1], inner[1:]): s.face(((p[0], y + .01, p[1]), (q[0], y + .01, q[1]), (q[0], y - o, q[1]), (p[0], y - o, p[1])), mat, ((0.5, 0), (0.5, 0), (0.5, 1), (0.5, 1)))
        s.face([(Q[0][0], y - out, Q[0][1]), (Q[0][0], y + .01, Q[0][1]), (Q[0][0] - w, y + .01, Q[0][1]), (Q[0][0] - w, y - out, Q[0][1])], mat); s.face([(Q[-1][0], y - out, Q[-1][1]), (Q[-1][0] + w, y - out, Q[-1][1]), (Q[-1][0] + w, y + .01, Q[-1][1]), (Q[-1][0], y + .01, Q[-1][1])], mat)

    def pierce(s, x0, x1, z0, z1, y, hole, t, mat, back=False, front=None):
        """Rectangular plate with one star-shaped opening (points counter-clockwise from the street): one triangle per edge of the opening
        and one per side of the plate. uv v: 0 at the opening, 1 at the edge of the plate."""
        c = np.mean(hole, 0); m = len(hole); R = [(x1, z0), (x1, z1), (x0, z1), (x0, z0)]; A = [math.atan2(p[1] - c[1], p[0] - c[0]) for p in hole]; near = lambda a: min(range(m), key=lambda i: (abs((A[i] - a + math.pi) % (2 * math.pi) - math.pi), i)); pv = [near(a) for a in (0, math.pi / 2, math.pi, -math.pi / 2)]; T3 = []
        for q in range(4):                                                    # side q: from corner q to corner q + 1, seen from the pivot of that side
            a, b = R[q], R[(q + 1) % 4]; T3.append(((hole[pv[q]], 0), (a, 1), (b, 1))); i = pv[q]
            while i != pv[(q + 1) % 4]: j = (i + 1) % m; T3.append(((hole[j], 0), (hole[i], 0), (b, 1))); i = j
        for tri in T3:
            s.face([(p[0], y, p[1]) for p, _ in tri], front or mat, [(0.5, v) for _, v in tri], 0.4)
            if back: s.face([(p[0], y + t, p[1]) for p, _ in tri[::-1]], mat, rnd=0.4)
        for i in range(m): j = (i + 1) % m; s.quad((hole[i][0], y, hole[i][1]), (hole[j][0], y, hole[j][1]), (hole[j][0], y + t, hole[j][1]), (hole[i][0], y + t, hole[i][1]), mat, 0.4)

    FAR = {'house': (-0.4, 4.7), 'school': (-0.4, 4.7), 'shops': (-0.4, 4.7), 'pigeon': (-0.4, 4.7), 'terrace': (-1.8, 3.5), 'arch': (-0.4, 7.5)}      # below and above these heights no eye comes near

    def tube(s, path, r, mat, n=6, *a, **kw):
        """Thin wires and bars need three sides only."""
        q = max(r) if np.ndim(r) else r; return super().tube(path, r, mat, 3 if q < 0.0125 else min(n, 5) if q < 0.03 else n, *a, **kw)

    def slab(s, x0, x1, y0, y1, z0, z1, mat, c=0.02, skip='b'):
        """Block with worn edges; far from the eye (see FAR) and on thin plates a plain box, whose edges only the picture rounds."""
        z = float(s.M[2, 3]) + (z0 + z1) / 2; q = sorted((x1 - x0, y1 - y0, z1 - z0)); far = s.FAR.get(s.name.split('_')[0])
        if (far and not far[0] < z < far[1]) or q[1] < 0.13: s.box(x0, x1, y0, y1, z0, z1, mat, skip)
        else: s.bevbox(x0, x1, y0, y1, z0, z1, mat, c, skip)

    def pillar(s, x, y, z0, z1, r, mat, n=8, cap=None, a0=150, a1=390, carve=None):
        """Slender column: stepped foot, swelling shaft, leaf capital with a square slab on top."""
        cap = cap or mat; h = z1 - z0; f = min(0.16, h * 0.12); k = min(0.22, h * 0.17); s.box(x - r * 1.7, x + r * 1.7, y - r * 1.7, y + r * 1.7, z0, z0 + f * 0.45, mat, 'bu'); s.lathe([(r * 1.6, f * 0.45), (r * 1.55, f * 0.68), (r * 1.02, f), (r * 0.93, h - k * 1.05), (r * 1.16, h - k * 0.97), (r * 1.02, h - k * 0.88), (r * 1.85, h - k * 0.28)], mat, n, x, y, z0, a0, a1); s.box(x - r * 1.95, x + r * 1.95, y - r * 1.95, y + r * 1.95, z1 - k * 0.28, z1, cap, 'b')


def star_hole(x, z, r, n=8, k=0.72, turn=0.0): return [(x + (r if i % 2 == 0 else r * k) * math.cos(math.pi * i / n + turn), z + (r if i % 2 == 0 else r * k) * math.sin(math.pi * i / n + turn)) for i in range(2 * n)]
def clover_hole(x, z, r, n=10): return [(x + r * (0.70 + 0.30 * abs(math.cos(2 * t)) ** 0.8) * math.cos(t), z + r * (0.70 + 0.30 * abs(math.cos(2 * t)) ** 0.8) * math.sin(t)) for t in (np.arange(n) + 0.0) * 2 * math.pi / n]
def cross_hole(x, z, r, k=0.36): p = [(1, -k), (1, k), (k, k), (k, 1), (-k, 1), (-k, k), (-1, k), (-1, -k), (-k, -k), (-k, -1), (k, -1), (k, -k)]; return [(x + a * r, z + c * r) for a, c in p]
def arch_hole(x, z, w, h, fn=pointed_arch): return [(x - w, z), (x + w, z)] + fn(x - w, x + w, z + h - w * 1.15, w * 1.15, 6)[::-1]


METAL = {'copper': shiny('copper', '#d99a78', '#6a3a24', 0.22, 0.10), 'brass': shiny('brass', '#d9b878', '#6b5024', 0.22, 0.08, 0.30, 1), 'tin': shiny('tin', '#c9ccc9', '#55585a', 0.35, 0.05, 0.3, 2)}
ETCHED = {'copper': shiny('copper_e', '#d99a78', '#6a3a24', 0.20, 0.05, 0.25, 0, engraving), 'brass': shiny('brass_e', '#d9b878', '#6b5024', 0.20, 0.04, 0.22, 1, engraving), 'tin': shiny('tin_e', '#c9ccc9', '#55585a', 0.30, 0.03, 0.25, 2, engraving)}


# ==================================================================================================== materials of one building
class K(H.Kit):
    """seed: pattern and wear; tone 'honey' | 'pale' | 'old'; door, shut: colours of the woodwork or sheet iron; lit: share of windows with
    the lamp on (it is evening)."""
    def __init__(k, seed, tone='honey', door='#3f7f9c', shut=None, sash='#5b4636', age=0.5, lit=0.25, iron_door=False, size=0.52, course=0.29):
        super().__init__(seed, age=age, wood=door, lit=lit); n = f'm{seed}_'; main, trim = {'honey': (HONEY, PALE), 'pale': (PALE, PALE), 'old': (OLD, HONEY)}[tone]; k.pal = main; k.tpal = trim
        k.wall = ashlar(n + 'wall', seed, size, course, age, main); k.side = ashlar(n + 'side', seed + 50, size, course, age + 0.1, main, wear=0.45); k.plain = k.side; k.trim = hewn(n + 'trim', seed, age * 0.8, trim); k.stone = k.trim; k.smooth = hewn(n + 'smooth', seed + 1, age * 0.6, trim, joints=False, vary=0.10); k.step = hewn(n + 'step', seed + 2, age + 0.1, main, joints=False); k.big = ashlar(n + 'big', seed + 9, 0.86, 0.47, age + 0.2, BLOCK, 0.018, rough_=1.8, wear=0.55)
        k.groove = grooved(n + 'groove', seed, age * 0.7, trim); k.roof = screed(n + 'roof', seed, age=age); k.flag = screed(n + 'flag', seed, age=age, slabs=0.62); k.doorc = S.metal(n + 'doorm', door, 0.30, seed, gloss=0.55) if iron_door else S.paintwood(n + 'doorw', door, 'v', 0.0, 0.34, seed + 1, tint=0.0); k.door = k.doorc; k.sash = S.paintwood(n + 'sash', sash, 'v', 0, 0.30, seed + 2, tint=0.0); k.shut = S.paintwood(n + 'shut', shut or door, 'v', 0.0, 0.42, seed + 3, tint=0.0)
        k.glass = S.glass(n + 'glass', lit=lit, seed=seed, tone_='#2b2a2c', warm='#e8974a'); k.black = S.flat('mblack', '#1c1916', 0.9, dirt=0); k.copper = METAL['copper']; k.brass = METAL['brass']; k.tin = METAL['tin']; k.rope = S.flat('rope', '#a58a60', 0.9); k.beam = S.wood('mbeam', '#94704c', 'u', 0, 0.5, seed); k.pole = S.wood('mpole', '#97744f', 'v', 0, 0.5, seed); k.clay = clay(); k.seed = seed; k._c = {}

    def carve(k, pat, h, depth=None, dens=1.7):
        key = f'm{k.seed}_{pat}_{int(h * 100)}'
        if key not in k._c: k._c[key] = carved(key, pat, h, depth or min(0.034, 0.11 * h + 0.004), k.seed, 0.35, k.tpal, dens=dens)
        return k._c[key]


BL = {}
def paint(color, name=None, age=0.3, gloss=0.5):
    key = name or 'pt' + color.lstrip('#')
    if key not in BL: BL[key] = S.paintwood(key, color, 'v', 0, age, 5, tint=0.0, gloss=gloss)
    return BL[key]


def block(b, x0, x1, y0, y1, z0, z1, k, holes=(), left=(), right=True, wall=None, depth=0.35, roof=True, base=None, side=None, back=False):
    """One storey or tower: front wall with openings, side walls, flat roof. left: openings of the left wall, x from its street corner (0) to the back."""
    m = wall or k.wall; sd = side or k.side; b.awall(x0, x1, z0, z1, y0, list(holes), m, depth, k.smooth); D = y1 - y0
    with b.at(x=x0, y=y1, rot=-90): b.awall(0, D, z0, z1, 0, [(D - h[1], D - h[0], *h[2:]) for h in left], sd, 0.30, k.smooth)
    if right:
        with b.at(x=x1, y=y0, rot=90): b.awall(0, D, z0, z1, 0, [] if right is True else list(right), sd, 0.30, k.smooth)      # right: list of openings, x from the street to the back
    if back:
        with b.at(x=x1, y=y1, rot=180): b.awall(0, x1 - x0, z0, z1, 0, [], sd)
    if roof: b.quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), k.roof if roof is True else roof)      # roof: True or a material of its own (roofing)


def block_sides(b, x0, x1, y0, y1, z0, z1, k, left=(), right=True, side=None):
    """Only the side walls of a block."""
    sd = side or k.side; D = y1 - y0
    with b.at(x=x0, y=y1, rot=-90): b.awall(0, D, z0, z1, 0, [(D - h[1], D - h[0], *h[2:]) for h in left], sd, 0.30, k.smooth)
    if right:
        with b.at(x=x1, y=y0, rot=90): b.awall(0, D, z0, z1, 0, [], sd)


# ==================================================================================================== windows
def lights(b, x0, x1, z0, zs, y, k, rise=0.0, fn=arch_pts, cols=2, rows=2, rnd=None, s=0.05, n=None):
    """Glazed timber frame that fills an (arched) opening: x0 … x1, z0 … springing line zs, arch of height `rise`. Glass 3 cm behind y."""
    g = y + 0.03; w = x1 - x0; H_ = zs + rise - z0; rnd = b.r.random() if rnd is None else rnd; p = fn(x0, x1, zs, rise, n or nseg(w)) if rise else [(x0, zs), (x1, zs)]; uv = lambda q: ((q[0] - x0) / w, (q[1] - z0) / H_)
    b.face([(x0, g, z0), (x1, g, z0)] + [(q[0], g, q[1]) for q in p[::-1]], k.glass, [uv((x0, z0)), uv((x1, z0))] + [uv(q) for q in p[::-1]], rnd)
    b.box(x0, x0 + s, y, g, z0, zs, k.sash, 'btul'); b.box(x1 - s, x1, y, g, z0, zs, k.sash, 'btur'); b.box(x0 + s, x1 - s, y, g, z0, z0 + s * 1.2, k.sash, 'blru')
    if rise: b.sweep(p, [(-s, 0), (-s, 0.03), (0, 0.03)], g, k.sash, ends=False)
    if rise or rows > 1: zt = zs if rise else z0 + H_ * 0.66; b.box(x0 + s, x1 - s, y + 0.002, g, zt - 0.025, zt + 0.02, k.sash, 'blr')
    else: zt = zs
    if not rise: b.box(x0 + s, x1 - s, y, g, zs - s, zs, k.sash, 'blrt')
    for i in range(1, cols): x = x0 + w * i / cols; b.box(x - 0.018, x + 0.018, y + 0.004, g, z0 + s, zs + rise * (0.86 if rise else 0), k.sash, 'btu')
    if rows > 2: z = (z0 + zt) / 2; b.box(x0 + s, x1 - s, y + 0.006, g, z - 0.014, z + 0.014, k.sash, 'blr')


def bars(b, x0, x1, z0, z1, y, k, step_=0.13, rings=True):
    """Wrought iron grille with a row of rings."""
    n = max(2, int(round((x1 - x0) / step_))); d = (x1 - x0) / n
    for i in range(1, n): x = x0 + d * i; b.tube([(x, y, z0), (x, y, z1)], 0.010, k.iron, 4)
    zs = (z0 + 0.10, z0 + (z1 - z0) * 0.5, z0 + (z1 - z0) * 0.5 + d, z1 - 0.12) if rings else (z0 + 0.10, (z0 + z1) / 2, z1 - 0.12)
    for z in zs: b.box(x0, x1, y - 0.012, y + 0.008, z - 0.010, z + 0.010, k.iron, 'blr')
    if rings:
        for i in range(n): c = x0 + d * (i + .5); zc = z0 + (z1 - z0) * 0.5 + d / 2; b.sweep([(c + (d / 2 - 0.018) * math.cos(t), zc + (d / 2 - 0.018) * math.sin(t)) for t in np.arange(6) * math.pi / 3][::-1], [(-0.007, 0.004), (0.007, 0.004)], y, k.iron, closed=True)


def sill(b, x0, x1, y, z, k, out=0.14, h=0.10, feet=True):
    b.slab(x0, x1, y - out, y + 0.02, z - h, z, k.trim, 0.02)
    if feet:
        for x in (x0 + 0.10, x1 - 0.10): b.prism([(y + .01, z - h - 0.20), (y + .01, z - h), (y - out * 0.85, z - h), (y - out * 0.7, z - h - 0.07), (y - 0.04, z - h - 0.18)], x - 0.055, x + 0.055, k.trim, 'x')


def hood(b, x0, x1, y, z, k, out=0.16, dent=True):
    """Moulded shelf above a window, with teeth."""
    b.cornice(x0, x1, y, z, [(0.02, 0), (0.05, 0.03), (0.05, 0.08), (out * 0.75, 0.13), (out, 0.17), (out, 0.22), (0, 0.27)], k.trim)
    if dent:
        n = max(3, int((x1 - x0) / 0.17))
        for i in range(n): x = x0 + (x1 - x0) * (i + .5) / n; b.box(x - 0.042, x + 0.042, y - out * 0.66, y - 0.045, z + 0.035, z + 0.105, k.trim, 'btr')


def frame_rect(b, x0, x1, z0, z1, y, k, pat='braid', w=0.22, out=0.05, lip=0.045):
    """Carved frame on three sides of an opening: plain fillet, carved band, raised outer moulding."""
    path = [(x0, z0), (x0, z1), (x1, z1), (x1, z0)]; b.sweep(path, [(0, -0.02), (0, out * 0.8), (0.035, out * 0.8), (0.035, out * 0.45), (0.035 + w, out * 0.45), (0.035 + w, out + lip * 0.5), (0.055 + w, out + lip), (0.085 + w, out + lip), (0.115 + w, out * 0.5), (0.115 + w, 0)], y, k.trim, mats=[None, None, None, k.carve(pat, w), None, None, None, None, None]); return 0.115 + w


def frame_arch(b, p, zs0, y, k, pat='rope', w=0.12, out=0.04, foot=True, lining=0.0, **kw):
    """Carved moulding around an arched opening: up the left jamb, over the arch, down the right one. lining: so deep it goes on into the opening, as one round piece."""
    q = [(p[0][0], zs0)] + list(p) + [(p[-1][0], zs0)] if foot else list(p); mt = k.carve(pat, w, dens=2.6 if lining else 1.7) if pat else None; tr = k.trim
    if lining: mt = mt and keen(mt, 0.2); tr = keen(tr, 0.2)
    b.sweep(q, [(0, -lining or -0.02), (0, out), (0.03, out * 0.5), (0.03 + w, out * 0.5), (0.03 + w, out + 0.02), (0.10 + w, 0)], y, tr, mats=[None, None, mt, None, None]); return 0.10 + w


def twin(b, x, z, w, h, y, k, fn=pointed_arch, frame='braid', top='star', fw=0.20, grille=False, sillout=0.16, hooded=True, closed=False, n=2, deep=0.17, m=None):
    """Window of two or more arched lights side by side on slender columns, set back in a carved frame, rosettes between the heads.
    (x, z): lower left corner of the recess, w × h its size; closed: True or a tuple of the lights with shut boards. → hole for the wall."""
    d = 0.16; gap = 0.15; ow = (w - gap * (n - 1)) / n; rise = ow / 2 if fn is arch_pts else ow * 0.62; zs = z + h - rise - 0.30; zt = zs + rise; yi = y + d; hs = []; r = min(0.155, (z + h - zs) * 0.34); zr = zt + 0.02 + r * 0.35
    for i in range(n):
        a = x + i * (ow + gap) + (0.02 if i == 0 else 0); c = x + i * (ow + gap) + ow - (0.02 if i == n - 1 else 0); hs.append((a, c, z, zt, rise, fn)); p = fn(a, c, zs, rise, nseg(c - a))
        if closed is True or (closed and i in closed): shutter_leaf(b, a, c, z, zs, yi + 0.10, k.shut, p)
        else: lights(b, a, c, z, zs, yi + deep, k, rise, fn, 2 if ow > 0.62 else 1)
        b.sweep(p, [(0, 0.022), (0.045, 0.022), (0.06, 0)], yi, k.trim)
        if i < n - 1: cx = c + gap / 2 + (0 if i < n - 1 else 0); b.pillar(cx, yi - 0.02, z, zs + 0.02, 0.055, k.smooth, 7); b.disc(cx, zr, r, yi, k.carve('rosette' if top == 'rosette' else 'star', r * 2, 0.022, 2.4), 12, 0.028); b.sweep([(cx + r * math.cos(t), zr + r * math.sin(t)) for t in -np.arange(12) * math.pi / 6], [(0, 0.028), (0.035, 0.0)], yi, k.trim, closed=True)
    b.awall(x, x + w, z, z + h, yi, hs, m or k.smooth, deep + 0.01, k.smooth); b.quad((x, yi, z), (x + w, yi, z), (x + w, yi + deep + 0.05, z), (x, yi + deep + 0.05, z), k.trim)
    if frame: q = frame_rect(b, x, x + w, z, z + h, y, k, frame, fw)
    else: q = 0.10; b.sweep([(x, z), (x, z + h), (x + w, z + h), (x + w, z)], [(0, 0), (0, 0.035), (0.06, 0.035), (0.10, 0)], y, k.trim)
    if hooded: hood(b, x - q, x + w + q, y, z + h + q - 0.02, k)
    sill(b, x - q - 0.04, x + w + q + 0.04, y, z, k, sillout)
    if grille: bars(b, x + 0.02, x + w - 0.02, z + 0.02, zs + 0.05, y + 0.05, k)
    return (x, x + w, z, z + h, 0, None, d + 0.01)


def shutter_leaf(b, x0, x1, z0, z1, y, m, arch=None, planks=3):
    """Closed door-like shutter pair of boards with battens (arch: points of the head)."""
    if arch: b.face([(x0, y, z0), (x1, y, z0)] + [(p[0], y, p[1]) for p in arch[::-1]], m)
    else: b.quad((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1), m)
    c = (x0 + x1) / 2; h = z1 - z0
    for a, e in ((x0 + 0.03, c - 0.012), (c + 0.012, x1 - 0.03)):
        for t0, t1 in ((0.05, 0.45), (0.52, 0.93)): H.panel(b, a + 0.03, e - 0.03, z0 + h * t0, z0 + h * t1, y, m, 0.03, 0.014)
    b.box(c - 0.02, c + 0.02, y - 0.018, y, z0, z1, m, 'bu')


def arched(b, x, z, w, h, y, k, fn=pointed_arch, rise=None, ring='vouss', grille=True, sill_=True, depth=0.30, frame=None, open_shut=None, closed=False, cols=2):
    """Single window with an arch: arch stones or carved moulding, iron grille, sill; optional open shutters. → hole"""
    rise = rise if rise is not None else (w / 2 if fn is arch_pts else w * 0.62); zs = z + h - rise; p = fn(x, x + w, zs, rise, nseg(w))
    if closed: shutter_leaf(b, x, x + w, z, zs, y + 0.14, k.shut, p)
    else: lights(b, x, x + w, z, zs, y + depth - 0.06, k, rise, fn, cols, 3 if h > 1.7 else 2)
    if ring == 'vouss': b.vouss(p, 0.24, y, 0.022, k.trim, key=0.03)
    elif ring: frame_arch(b, p, z, y, k, ring, 0.13)
    if grille and not closed: bars(b, x + 0.01, x + w - 0.01, z + 0.02, zs + rise * 0.25, y + 0.06, k)
    if sill_: sill(b, x - 0.14, x + w + 0.14, y, z, k, 0.13, 0.09, feet=False)
    if open_shut:
        for sd in (-1, 1):
            a = 6 + 14 * b.r.random(); hx = x - 0.02 if sd < 0 else x + w + 0.02
            with b.at(x=hx, y=y - 0.05, rot=(180 + a) if sd < 0 else -a): board_shutter(b, w / 2, z + 0.02, zs + rise * 0.35, open_shut, sd < 0)
    return (x, x + w, z, z + h, rise, fn)


def board_shutter(b, w, z0, z1, m, inward):
    """Open leaf of a shutter: boards with two battens and a brace; hinge at x = 0."""
    b.box(0, w, -0.018, 0.018, z0, z1, m, 'u'); s = 1 if inward else -1; y = 0.018 * s; h = z1 - z0
    for t in (0.14, 0.80): z = z0 + h * t; b.box(0.02, w - 0.02, min(y, y + s * 0.02), max(y, y + s * 0.02), z, z + 0.09, m, 'lr')
    q = [(0.05, z0 + h * 0.22), (0.13, z0 + h * 0.22), (w - 0.05, z0 + h * 0.80), (w - 0.13, z0 + h * 0.80)]; pts = [(a, y + s * 0.014, c) for a, c in q]; b.face(pts if not inward else pts[::-1], m)


def round_win(b, x, z, r, y, k, pat='rosette'):
    """Small round carved panel with a moulded ring."""
    n = 24; b.disc(x, z, r, y, keen(k.carve(pat, r * 2, 0.03, 2.6), 0.2), n, 0.012); b.sweep([(x + r * math.cos(t), z + r * math.sin(t)) for t in -np.arange(n) * 2 * math.pi / n], [(0, 0.012), (0.012, 0.05), (0.045, 0.055), (0.07, 0)], y, keen(k.trim, 0.2), closed=True)


# ==================================================================================================== doors and portals
def nailed(m, w, h, rows=(0.02, 0.33, 0.69, 0.98), n=5):
    """Door leaf of material m with rows of round nail heads (drawn: at this size a real nail would be smaller than a dot of the picture)."""
    key = f'{m.name}_n{int(w * 20)}'

    def f(q):
        o = dict(m.f(q)); u, v = q.uv[:, 0] * w, q.uv[:, 1] * h; g = (w - 0.10) / (n - 1); du = u - 0.05 - np.clip(np.round((u - 0.05) / g), 0, n - 1) * g; dv = np.abs(v[:, None] - np.array(rows, np.float32) * h).min(1); d = np.hypot(du, dv); t = step(d, 0.024, 0.015); o['c'] = sc(mix(o['c'], C('#4a4038'), t * 0.8), 1 - 0.35 * step(d, 0.042, 0.022) * (1 - t)); o['h'] = o.get('h', 0) + 0.012 * dome_(d, 0.022); return o
    if key not in BL: BL[key] = Mat(key, f, avg=m.avg, rough=m.rough, spec=m.spec)
    return BL[key]


def knocker(b, x, y, z, k):
    with b.at(x=x, y=y, z=z, rx=90): b.lathe([(0.055, 0.0), (0.030, 0.026), (0, 0.034)], k.brass, 6)
    b.sweep([(x + 0.045 * math.sin(t), z - 0.05 + 0.055 * math.cos(t)) for t in np.arange(7) * 2 * math.pi / 7], [(-0.011, 0.018), (0.011, 0.018)], y - 0.012, k.brass, closed=True)


def leaves(b, x0, x1, z0, z1, y, k, m=None, studs=True):
    """Two door leaves of sheet iron or planks with rows of round nails, a middle strip and ring knockers."""
    m = m or k.doorc; c = (x0 + x1) / 2; h = z1 - z0; f = nailed(m, c - x0, h) if studs else m; b.quad((x0, y, z0), (c - 0.004, y, z0), (c - 0.004, y, z1), (x0, y, z1), f); b.quad((c + 0.004, y, z0), (x1, y, z0), (x1, y, z1), (c + 0.004, y, z1), f); b.box(c - 0.035, c + 0.035, y - 0.022, y, z0, z1, m, 'btu')
    for a, e in ((x0, c - 0.035), (c + 0.035, x1)):
        for t0, t1 in ((0.04, 0.30), (0.36, 0.66), (0.72, 0.96)): H.panel(b, a + 0.06, e - 0.05, z0 + h * t0, z0 + h * t1, y, m, 0.035, 0.018)
        knocker(b, (a + e) / 2 + (0.12 if a == x0 else -0.12), y - 0.004, z0 + h * 0.60, k)


def portal(b, x, z, w, h, y, k, fn=pointed_arch, rise=None, dw=1.15, dh=2.05, pat='vine', steps=2, ring=True, deep=0.24, m=None, lamp=True, fan='star', fw=0.17):
    """House entrance: deep arched niche with a carved band around it, inside a door under a flat arch of wedge stones and a carved panel in
    the head. (x, z) lower left corner of the niche. → hole"""
    rise = rise if rise is not None else (w / 2 if fn is arch_pts else w * 0.60); zs = z + h - rise; o = 0.07 if ring else 0.0; p = fn(x, x + w, zs, rise, 18 if ring else nseg(w)); P = fn(x - o, x + w + o, zs, rise + o, nseg(w)); yi = y + deep; c = x + w / 2; d0, d1 = c - dw / 2, c + dw / 2; zl = z + dh          # (the hole in the wall is a hand wider than the arch: its few corners lie hidden behind the round moulding)
    b.face([(x - o, yi, z), (d0, yi, z), (d0, yi, zl), (d1, yi, zl), (d1, yi, z), (x + w + o, yi, z)] + [(q[0], yi, q[1]) for q in P[::-1]], k.wall)
    leaves(b, d0, d1, z, zl, yi + 0.14, k, m)
    for a, e in ((d0, 1), (d1, -1)): b.quad(*(((a, yi, z), (a, yi + 0.14, z), (a, yi + 0.14, zl), (a, yi, zl)) if e > 0 else ((a, yi + 0.14, z), (a, yi, z), (a, yi, zl), (a, yi + 0.14, zl))), k.smooth)
    n = 7; W = dw + 0.44; X0 = c - W / 2                                       # flat arch of wedge stones
    for i in range(n): a0, a1 = X0 + W * i / n, X0 + W * (i + 1) / n; t0, t1 = (a0 - c) * 0.22, (a1 - c) * 0.22; b.face(((max(a0, d0 - 0.22), yi - 0.02, zl), (min(a1, d1 + 0.22), yi - 0.02, zl), (a1 + t1, yi - 0.02, zl + 0.30), (a0 + t0, yi - 0.02, zl + 0.30)), k.trim, ((0, 0), (1, 0), (1, 1), (0, 1)))
    b.quad((X0, yi, zl), (X0 + W, yi, zl), (X0 + W, yi - 0.02, zl), (X0, yi - 0.02, zl), k.trim)
    r = min(0.27, (z + h - zl - 0.36) * 0.36)
    if r > 0.12: round_win(b, c, zl + 0.37 + r, r, yi, k, fan)
    b.sweep([(d0, z), (d0, zl)], [(0, 0), (0, 0.03), (0.10, 0.03), (0.13, 0)], yi, k.trim); b.sweep([(d1, zl), (d1, z)], [(0, 0), (0, 0.03), (0.10, 0.03), (0.13, 0)], yi, k.trim)
    if ring: frame_arch(b, p, z, y, k, pat, fw, 0.05, lining=deep + 0.004)
    b.slab(x - 0.10, x + w + 0.10, y - 0.10, yi + 0.16, z - 0.16, z, k.step, 0.02)
    for i in range(1, steps): b.slab(x - 0.18, x + w + 0.18, y - 0.10 - 0.32 * i, y - 0.05, z - 0.17 * (i + 1), z - 0.17 * i, k.step, 0.02)
    if lamp: lantern(b, x + w + 0.42, y, z + 2.35, k)
    return (x - o, x + w + o, z, z + h + o, rise + o, fn, deep)


def ribbed(name, color, emit=1.1, rib='#7a4526', w=0.07):
    """Glowing glass panes with metal ribs between them (each strip of a turned form is one pane)."""
    c0 = C(color); cr = C(rib)

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; k = step(np.minimum(u, 1 - u), w * 1.4, w * 0.8); n = q.fbm(9, 3, 0.6, 5); hot = 0.72 + 0.55 * np.exp(-((v - 0.5) / 0.42) ** 2) * (0.8 + 0.4 * n); return dict(c=mix(sc(c0 * 0.8 * np.ones((q.n, 3), np.float32), hot), cr, k), h=0.006 * k, rough=0.3, emit=sc(c0 * emit * np.ones((q.n, 3), np.float32), hot * (1 - k)))
    return Mat(name, f, avg=c0 * 0.8, rough=0.3, spec=0.6)


def arcade(b, x0, x1, z0, zs, zw, y, k, n=2, fn=arch_pts, rise=None, dp=0.34, gap=0.28, r=0.085, ring=0.14, m=None):
    """Arches on free-standing columns between x0 and x1: open from z0, springing line zs, wall above them up to zw. → hole for the wall."""
    ow = (x1 - x0 - gap * (n - 1)) / n; rise = rise or ow / 2; hs = []
    for i in range(n): a = x0 + i * (ow + gap); hs.append((a, a + ow, zs, zs + rise, rise, fn, dp)); b.vouss(fn(a, a + ow, zs, rise, nseg(ow)), ring, y, 0.024, k.trim, key=0.02)
    b.awall(x0, x1, zs, zw, y, hs, m or k.wall, dp, k.smooth)
    for i in range(1, n): c = x0 + i * (ow + gap) - gap / 2; b.pillar(c, y + dp / 2, z0, zs - 0.09, r, k.smooth, 10); b.slab(c - gap / 2 - 0.04, c + gap / 2 + 0.04, y - 0.05, y + dp + 0.04, zs - 0.10, zs, k.trim, 0.022, '')
    for a, c in ((x0 - 0.10, x0 + 0.07), (x1 - 0.07, x1 + 0.10)): b.slab(a, c, y - 0.05, y + dp, zs - 0.10, zs, k.trim, 0.022, '')
    return (x0, x1, z0, zw, 0, None, dp)


def plank_door(b, x, z, w, h, y, k, m, fn=arch_pts, rise=None, depth=0.42, ring=0.30, wicket=True, straps=True):
    """Wide arched gate of a store or stable: two leaves of boards with iron straps, a small door inside one leaf. → hole"""
    rise = rise if rise is not None else w / 2; zs = z + h - rise; p = fn(x, x + w, zs, rise, nseg(w)); e = y + depth; c = x + w / 2; b.vouss(p, ring, y, 0.03, k.trim, None, 0.035); b.face([(x, e, z), (x + w, e, z)] + [(q[0], e, q[1]) for q in p[::-1]], m); b.box(c - 0.045, c + 0.045, e - 0.04, e, z, z + h - 0.06, m, 'bu'); n = max(3, int(round(w / 2 / 0.19)))
    for sd in (-1, 1):
        for i in range(1, n): X = c + sd * (0.045 + (w / 2 - 0.045) * i / n); zt = float(np.interp(X, [q[0] for q in p], [q[1] for q in p])) - 0.03; b.quad((X - 0.009, e - 0.002, z), (X + 0.009, e - 0.002, z), (X + 0.009, e - 0.002, zt), (X - 0.009, e - 0.002, zt), k.black)
        if straps:
            for t in (0.16, 0.86): Z = z + (zs - z) * t; a = x + 0.03 if sd < 0 else x + w - 0.03; b.box(min(a, a - sd * w * 0.40), max(a, a - sd * w * 0.40), e - 0.018, e, Z, Z + 0.065, k.iron, 'b')
    if wicket: a = c + 0.12; q = [(a, z + 0.10), (a, z + 1.72), (a + min(0.72, w / 2 - 0.22), z + 1.72), (a + min(0.72, w / 2 - 0.22), z + 0.10)]; b.sweep(q, [(0, 0), (0, 0.035), (0.05, 0.035), (0.05, 0)], e, m, closed=False); knocker(b, a + 0.10, e - 0.004, z + 1.05, k)
    b.slab(x - 0.12, x + w + 0.12, y - 0.10, e, z - 0.14, z, k.step, 0.02); return (x, x + w, z, z + h, rise, fn, depth)


def balcony(b, x0, x1, z, y, k, out=0.95, rail='iron', n=3, pat=None):
    """Stone slab with a moulded edge on stepped corbels; iron railing or stone lace. z: walking level"""
    b.cornice(x0 + 0.05, x1 - 0.05, y - out + 0.10, z - 0.20, [(0, 0), (0.03, 0.02), (0.05, 0.07), (0.10, 0.10), (0.10, 0.17)], k.trim); b.slab(x0 - 0.06, x1 + 0.06, y - out - 0.02, y + 0.02, z - 0.08, z, k.trim, 0.02); b.box(x0 + 0.05, x1 - 0.05, y - out + 0.10, y, z - 0.20, z - 0.08, k.trim, 'bt'); corbels(b, x0 + 0.24, x1 - 0.24, y, z - 0.20, k, out * 0.92, n, 0.66)
    if rail == 'iron': rail_iron(b, [(x0 + 0.03, y - 0.02, z), (x0 + 0.03, y - out + 0.05, z), (x1 - 0.03, y - out + 0.05, z), (x1 - 0.03, y - 0.02, z)], k, 0.95, 0.20, knob=False)
    else:
        lace(b, x0, x1, y - out, z, k, rail, 0.90, 0.12, posts=2.0)
        with b.at(x=x0 + 0.02, y=y, rot=-90): lace(b, 0.0, out - 0.13, 0, z, k, rail, 0.90, 0.12, posts=9, finial=False)
        b.box(x1 - 0.12, x1, y - out + 0.12, y, z + 0.0, z + 0.88, k.smooth, 'fbu')


def lantern(b, x, y, z, k, s=1.0, arm=True, glow=True, tint_='#ffb863'):
    """Iron lantern on a curled arm; glows a little in the evening."""
    m = BL.setdefault('lampglass', ribbed('lampglass', '#ffc46b', 1.5, '#221d18', 0.09))
    if arm: b.tube([(x, y, z), (x, y - 0.12, z + 0.14), (x, y - 0.26, z + 0.16), (x, y - 0.32, z + 0.06)], 0.013, k.iron, 5); b.box(x - 0.03, x + 0.03, y - 0.012, y, z - 0.10, z + 0.12, k.iron, 'b')
    X, Y, Z = x, y - (0.32 if arm else 0), z + 0.05; b.lathe([(0.035 * s, -0.36 * s), (0.055 * s, -0.33 * s), (0.092 * s, -0.10 * s)], m if glow else k.white, 6, X, Y, Z); b.lathe([(0.118 * s, -0.10 * s), (0.112 * s, -0.075 * s), (0.04 * s, -0.005 * s), (0.0, 0.03)], k.iron, 6, X, Y, Z); b.lathe([(0.0, -0.40 * s), (0.030 * s, -0.37 * s), (0.062 * s, -0.33 * s)], k.iron, 6, X, Y, Z)
    if glow: b.light(X, Y - 0.02, Z - 0.22 * s, tint_, 0.9, 0.05)


# ==================================================================================================== cornices, parapets, string courses
def string(b, x0, x1, y, z, k, pat=None, h=0.16, out=0.05, left=True, right=True):
    """String course: carved band between two mouldings. z: lower edge. → upper edge"""
    b.cornice(x0, x1, y, z, [(0, 0), (out, 0.03), (out, 0.06), (out * 0.5, 0.075)], k.trim, left, right); z += 0.075
    if pat: b.band(x0 - out * 0.5, x1 + out * 0.5, z, z + h, y - out * 0.5, k.carve(pat, h)); b.quad((x0 - out * 0.5, y + .02, z), (x0 - out * 0.5, y - out * 0.5, z), (x0 - out * 0.5, y - out * 0.5, z + h), (x0 - out * 0.5, y + .02, z + h), k.trim); z += h
    b.cornice(x0, x1, y, z, [(out * 0.5, 0), (out * 1.3, 0.03), (out * 1.6, 0.055), (out * 1.6, 0.09), (0, 0.12)], k.trim, left, right); return z + 0.12


def stones(x0, x1, size=0.88, seed=5):
    """Joints of a course of stones between x0 and x1."""
    n = max(1, int(round((x1 - x0) / size))); r = np.random.default_rng(seed); return [x0 + (x1 - x0) * (i + (0 if i in (0, n) else r.uniform(-0.15, 0.15))) / n for i in range(n + 1)]


def laid(b, x0, x1, y, z, prof, m, left=True, right=True, size=0.88, seed=5):
    """A cornice like MB.cornice, but laid of single stones that meet without a gap: each has its own tone, the joints are painted. (The light net makes one piece of them again.)"""
    E = stones(x0, x1, size, seed); r = np.random.default_rng(seed + 1); n = len(E) - 1
    for i in range(n):
        g = float(r.random()); a, c = E[i], E[i + 1]; w = c - a
        for (o0, h0), (o1, h1) in zip(prof[:-1], prof[1:]):
            a0, a1 = (o0, o1) if left and i == 0 else (0, 0); c0, c1 = (o0, o1) if right and i == n - 1 else (0, 0); P = lambda x, o, h: (x, y - o, z + h); b.face([P(a - a0, o0, h0), P(c + c0, o0, h0), P(c + c1, o1, h1), P(a - a1, o1, h1)], m, ((0, 0.01), (1, 0.01), (1, 1), (0, 1)), (g + 0.13 * h0) % 1)
    for ok, x, d in ((left, x0, -1), (right, x1, 1)):
        for (o0, h0), (o1, h1) in zip(prof[:-1], prof[1:]):
            if ok: q = [(x + d * o0, y + .02, z + h0), (x + d * o0, y - o0, z + h0), (x + d * o1, y - o1, z + h1), (x + d * o1, y + .02, z + h1)]; b.face(q if d < 0 else [q[1], q[0], q[3], q[2]], m)


def laid_slab(b, x0, x1, prof, m, size=1.05, seed=5):
    """A course of stones with the cross-section prof [(y, z), …] (from below in front over the top to the back), laid like laid(): each its own tone, the joints painted, for the light net one straight edge without steps and gaps."""
    E = stones(x0, x1, size, seed); r = np.random.default_rng(seed + 1)
    for a, c in zip(E[:-1], E[1:]):
        g = float(r.random())
        for (y0, z0), (y1, z1) in zip(prof[:-1], prof[1:]): b.face(((a, y0, z0), (c, y0, z0), (c, y1, z1), (a, y1, z1)), m, ((0, 0.01), (1, 0.01), (1, 1), (0, 1)), g)
    b.face([(x0, y, z) for y, z in prof], m, None, float(r.random())); b.face([(x1, y, z) for y, z in prof[::-1]], m, None, float(r.random()))


def post8(b, x, y, prof, m, ch=0.16):
    """Square post with broken corners, closed on all sides and on top: prof [(half width, height), …] from the foot to the top."""
    ring = lambda w, z: [(x + w * u, y + w * v, z) for u, v in ((-1 + ch, -1), (1 - ch, -1), (1, -1 + ch), (1, 1 - ch), (1 - ch, 1), (-1 + ch, 1), (-1, 1 - ch), (-1, -1 + ch))]; R = [ring(*p) for p in prof]; g = float(b.r.random())
    for A, C_ in zip(R[:-1], R[1:]):
        for i in range(8): j = (i + 1) % 8; b.quad(A[i], A[j], C_[j], C_[i], m, g)
    b.face(R[-1], m, None, g)


def crown(b, x0, x1, y, z, k, pat='palm', h=0.24, out=0.24, teeth=True, left=True, right=True):
    """Main cornice: carved frieze, a row of little brackets, a heavy slab. z: lower edge. → upper edge"""
    z = string(b, x0, x1, y, z, k, None, 0, 0.03, left, right) - 0.10
    if pat: b.band(x0 - 0.02, x1 + 0.02, z, z + h, y - 0.02, k.carve(pat, h)); b.quad((x0 - .02, y + .02, z), (x0 - .02, y - .02, z), (x0 - .02, y - .02, z + h), (x0 - .02, y + .02, z + h), k.trim); z += h
    if teeth:
        n = max(3, int((x1 - x0) / 0.50))
        for i in range(n + 1): x = x0 + 0.05 + (x1 - x0 - 0.10) * i / n; b.prism([(y + .01, z + 0.17), (y - out * 0.82, z + 0.17), (y - out * 0.82, z + 0.09), (y + 0.01, z - 0.02)], x - 0.065, x + 0.065, k.trim, 'x')
        b.quad((x0, y - .015, z), (x1, y - .015, z), (x1, y - .015, z + 0.17), (x0, y - .015, z + 0.17), k.smooth); z += 0.17
    laid(b, x0, x1, y, z, [(0, 0), (out * 0.9, 0.0), (out * 0.95, 0.03), (out * 0.95, 0.07), (out * 1.15, 0.11), (out * 1.2, 0.16), (0.05, 0.20)], k.trim, left, right); BB.returns(b, x0, x1, y, z, [(0, 0), (out * 0.9, 0.0), (out * 0.95, 0.03), (out * 0.95, 0.07), (out * 1.15, 0.11), (out * 1.2, 0.16), (0.05, 0.20)], k.trim, left, right); return z + 0.20


def lace(b, x0, x1, y, z, k, kind='clover', h=0.86, t=0.13, posts=2.6, back=False, m=None, finial=True, fine=False):
    """Stone lace parapet: foot, pierced panels, coping, posts with rounded heads. Stands on z, front in the plane y."""
    m = m or k.smooth; b.box(x0, x1, y - 0.02, y + t + 0.02, z, z + 0.12, k.trim, 'ub'); L = x1 - x0; n = max(1, int(round(L / posts))); pw = 0.24; zt = z + h - 0.12; za = z + 0.12; hh = zt - za
    for i in range(n + 1):
        x = x0 + (L - pw) * i / n; b.slab(x, x + pw, y - 0.045, y + t + 0.045, z + 0.0, z + h + 0.04, k.trim, 0.02); knob(b, x + pw / 2, y + t / 2, z + h + 0.03, k.smooth, 1.0, 11 if fine else 7) if finial else None
        if i == n: break
        a, c = x + pw, x0 + (L - pw) * (i + 1) / n; q = {'clover': 0.92, 'star': 0.86, 'star8': 1.0, 'cross': 0.92, 'arch': 0.52, 'round': 0.92}[kind] * hh; cn = max(1, int(round((c - a) / q))); cw = (c - a) / cn
        for j in range(cn):
            u0 = a + cw * j; cx = u0 + cw / 2; cz = za + hh / 2; r = min(cw, hh) * 0.43; hole = clover_hole(cx, cz, r) if kind == 'clover' else star_hole(cx, cz, r * 1.12, 4, 0.50, 0.0) if kind == 'star' else star_hole(cx, cz, r, 8, 0.74, math.pi / 8) if kind == 'star8' else cross_hole(cx, cz, r) if kind == 'cross' else arch_hole(cx, za + 0.05, cw * 0.31, hh - 0.11) if kind == 'arch' else [(cx + r * math.cos(s_), cz + r * math.sin(s_)) for s_ in np.arange(16) * math.pi / 8]
            b.pierce(u0, u0 + cw, za, zt, y, hole, t, keen(m, 0.16) if kind == 'round' else m, back, keen(k.groove, 0.16) if kind == 'round' else k.groove)
    if fine: coping(b, x0 - 0.02, x1 + 0.02, y - 0.05, y + t + 0.05, zt, z + h, k)
    else: E = stones(x0 - 0.02, x1 + 0.02, 0.80, int(x1 * 10) + 3); [b.slab(p, q, y - 0.05, y + t + 0.05, zt, z + h, k.trim, 0.018, 'l' * (i > 0) + 'r' * (i < len(E) - 2)) for i, (p, q) in enumerate(zip(E[:-1], E[1:]))]
    return z + h


def wall_parapet(b, x0, x1, y, z, k, h=0.55, t=0.22, back=True):
    """Plain low roof wall with coping slabs."""
    b.box(x0, x1, y, y + t, z, z + h - 0.07, k.wall, 'ub' if not back else 'u'); n = max(1, int(round((x1 - x0) / 0.9)))
    for i in range(n): a = x0 + (x1 - x0) * i / n; b.slab(a + 0.004, a + (x1 - x0) / n - 0.004, y - 0.05, y + t + 0.05, z + h - 0.07, z + h, k.trim, 0.02, '')


def quoins(b, x, y, z0, z1, k, side=1, step_=0.29 * 2):
    """Long and short corner stones, slightly raised."""
    n = int((z1 - z0) / 0.36); h = (z1 - z0) / n
    for i in range(n): w = 0.46 if i % 2 else 0.28; a, c = (x, x + w) if side > 0 else (x - w, x); b.box(a, c, y - 0.022, y, z0 + h * i + 0.006, z0 + h * (i + 1) - 0.006, k.trim, 'bu')


def corbels(b, x0, x1, y, z, k, out=0.7, n=3, h=0.62, w=0.26):
    """Stepped, rounded brackets under a balcony (z: underside of the slab)."""
    for i in range(n):
        x = x0 + (x1 - x0) * i / max(1, n - 1)
        for j in range(3):
            o = out * (1 - j / 3) * 0.96; hh = h / 3; zt = z - hh * j; pts = [(y + .01, zt), (y - o, zt), (y - o, zt - hh * 0.40)] + [(y - o + (out / 3) * 0.96 * math.sin(t), zt - hh * 0.40 - hh * 0.60 * (1 - math.cos(t))) for t in (0.6, 1.1, 1.57)] + [(y + .01, zt - hh)]; b.prism(pts, x - w / 2, x + w / 2, k.trim, 'x')


# ==================================================================================================== what people put there
def kilim_art(seed, w=96, h=168):
    """Woven rug of our own drawing: borders, rows of stepped diamonds, hooks and combs. → linear RGBA"""
    r = np.random.default_rng(seed); sets = (('#8f2d22', '#1f2f4a', '#d9b36a', '#efe3c8', '#3f6b52'), ('#233f5f', '#a63a2a', '#e6c88c', '#f1e8d4', '#7a4d2c'), ('#b5532d', '#3a2620', '#e9cf9a', '#f3ead6', '#2f6470'), ('#5a2230', '#c98a35', '#efe0bf', '#27424a', '#a8472f'), ('#2f5a4c', '#b8402f', '#ecd9ac', '#1f2a33', '#d69a45')); P = np.array([lin(c) for c in sets[seed % len(sets)]]); x = np.abs(np.arange(w) - (w - 1) / 2); y = np.arange(h); X, Y = np.meshgrid(x, y); a = np.zeros((h, w), int); bx = w / 2 - X - 0.5; by = np.minimum(Y, h - 1 - Y); e = np.minimum(bx, by); n = 3 + seed % 2; ph = (h - 36) / n; yy = (Y - 18) % ph - ph / 2; q = lambda v, s_: np.floor(v / s_) * s_
    d = q(X, 3) / (w * 0.36) + q(np.abs(yy), 3) / (ph * 0.46); a = np.where(d < 1, 1, a); a = np.where(d < 0.80, 3, a); a = np.where(d < 0.66, 4 if seed % 2 else 2, a); a = np.where(d < 0.40, 1, a); a = np.where(d < 0.20, 3, a); hook = (d >= 1) & (d < 1.16) & (np.floor(X / 3) % 2 == 0); a = np.where(hook, 2, a); c = (np.abs(X - w * 0.36) < 4) & (np.abs(np.abs(yy) - ph / 2) < 7) & (q(np.abs(X - w * 0.36), 2) + q(np.abs(np.abs(yy) - ph / 2), 2) < 7); a = np.where(c, 2, a)
    zig = np.abs((Y + X * 0) % 12 - 6) + 6; side = bx < 13; a = np.where(side, 1, a); a = np.where(side & (np.abs(bx - zig * 0.8) < 1.6), 3, a); end = by < 15; a = np.where(end, 2, a); a = np.where(end & (by > 2) & (by < 6), 0, a); a = np.where(end & (by >= 8) & (by < 12) & (np.floor(X / 4) % 2 == 0), 4, a); a = np.where((e >= 13) & (e < 15) & ~end, 2, a); a = np.where(bx < 2, 0, a); im = P[a] * (0.88 + 0.20 * r.random((h, 1, 1))) * (0.94 + 0.12 * r.random((h, w, 1))); return np.dstack([im, np.ones((h, w))]).astype(np.float32)


KL = {}
def kilim(seed):
    if seed not in KL: KL[seed] = S.printed(f'kilim{seed}', kilim_art(seed), 0.12, 0.9, lod=1.0); KL[seed].spec = 0.05; KL[seed].avg = kilim_art(seed)[..., :3].reshape(-1, 3).mean(0)
    return KL[seed]


GRAPE = [S.flat('grape_a', '#5a2f55', 0.35, 0.25, dirt=0), S.flat('grape_b', '#8fa04a', 0.35, 0.2, dirt=0)]
VMASS = leafmass('vmass', ('#4f6f28', '#6b8a34', '#86a140', '#5d7a2c', '#9aa948'), 0.10, 1); BMASS = leafmass('bmass', ('#b3246a', '#c93a80', '#a01d5c', '#5b7f38', '#d85a9a', '#b92c70'), 0.065, 2)
BOUG = [S.leaf('boug_a', '#c22a72', '#e0579b', 6), S.leaf('boug_b', '#a81f63', '#d4418a', 7), S.leaf('boug_c', '#5b7f38', '#86a04c', 8)]


def _unit(v): return v / (np.linalg.norm(v) + 1e-9)


def _wave(x, scale, r):
    """Soft random curve 0..1 along x."""
    k = r.random(int(np.max(x) / scale) + 4); t = np.asarray(x) / scale; i = np.floor(t).astype(int); f = t - i; f = f * f * (3 - 2 * f); return k[i] * (1 - f) + k[i + 1] * f


CLIMBERS = ('house_round', 'house_stair', 'house_iwan', 'house_blue', 'garden_wall')          # their climbing plants are models of their own, <house>_leaf (kit_mardin_green.climbing), which the game puts in front of them


def vine(b, pts, k, n=40, *a, **kw):
    """Climbing plant. Dense ones (rib) on the houses of CLIMBERS: here grow only the stems, b.climb notes the way they take; all others are modelled leaf by leaf (_vine)."""
    if not (kw.get('rib') and CUT.on and b.name in CLIMBERS): return _vine(b, pts, k, n, *a, **kw)
    thrown_away(b, lambda: _vine(b, pts, k, n, *a, **kw)); P = np.array(pts, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); at = lambda t: np.array([np.interp(t, L, P[:, i]) for i in range(3)]); sd = kw.get('seed', a[4] if len(a) > 4 else 0); r0 = kw.get('r0', a[3] if len(a) > 3 else 0.04); m = max(5, int(L[-1] / 0.45))
    with BB.own(b, 60 + sd):
        for j, (f, w) in enumerate(((0.0, 1.0), (2.6, 0.62))): b.tube([at(L[-1] * i / m) + np.array([0.045 * math.sin(2.1 * i + f), -0.012 - 0.02 * math.cos(1.7 * i + f), 0.0]) for i in range(m + 1)], [r0 * w * (1 - 0.65 * i / m) for i in range(m + 1)], k.pole, 5)
    b.climb = [*(getattr(b, 'climb', None) or ()), dict(M=b.M.copy(), pts=[tuple(map(float, p)) for p in pts], kind='boug' if kw.get('mats') is BOUG else 'grape', wide=float(kw['rib']), start=float(kw.get('start', 0.0)), seed=int(sd), grapes=int(kw.get('grapes', a[2] if len(a) > 2 else 0)))]


def _vine(b, pts, k, n=40, spread_=0.25, size=0.15, grapes=0, r0=0.03, seed=0, wind=0.25, hang=0.5, stem=True, start=0.0, mats=None, share=(0.65, 0.35), mass=0, mr=(0.24, 0.11, 0.17), mm=None, rib=0.0, out=(0, -1, 0)):
    """Climbing plant along a line: twisted stem, leaves around it (from the share `start` of its length on), hanging bunches.
    rib: half width of a dense body of leaves that lies on the wall (out = direction away from the wall); mass, mr: lumps instead (pergolas)."""
    r = np.random.default_rng(seed); P = np.array(pts, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); at = lambda t: np.array([np.interp(t * L[-1], L, P[:, i]) for i in range(3)]); T = np.linspace(0, 1, max(4, len(pts) * 2)); mats = mats or VLEAF
    if stem: b.tube([at(t) + r.normal(0, 0.012, 3) for t in T], [r0 * (1 - 0.6 * t) for t in T], k.pole, 5)
    for i in range(mass): c = at(start + (1 - start) * (i + 0.2 + 0.6 * r.random()) / mass) + r.normal(0, spread_ * 0.35, 3) * np.array([1, 0.15, 0.8]); g = 0.75 + 0.5 * r.random(); sd = int(r.integers(1000)); b.blob(c[0], c[1] + 0.02, c[2], mr[0] * g, mr[1] * g, mr[2] * g, lush(mm or VMASS), sd, 0.45, 7, 5); HULL.on and b.blob(c[0], c[1] - 0.01, c[2], mr[0] * g * 1.18, mr[1] * g * 1.3, mr[2] * g * 1.18, life_body(0.12, 0.25, 1.2), sd, 0.45, 6, 4)
    real = (lambda q: q if i % 4 == 0 else lush(q)) if HULL.on and (rib or mass) else (lambda q: q); n = int(n * 1.5) if HULL.on and (rib or mass) else n; size = size * 0.92 if HULL.on and (rib or mass) else size
    if rib:
        o = np.asarray(out, float); nv = max(4, int(L[-1] * (1 - start) / 0.17)); g = np.linspace(0, 1, nv + 1); ends = np.clip(np.minimum(g, 1 - g) / 0.07, 0.12, 1) ** 0.6; hw = [rib * ends * (0.30 + 1.15 * _wave(g * L[-1], 0.48, r)) for _ in range(2)]; wob = rib * 1.1 * ends * (_wave(g * L[-1], 0.8, np.random.default_rng(seed + 77)) - 0.5); dp = 0.5 * rib * (0.75 + 0.5 * _wave(g * L[-1], 0.4, r)) * ends; J = r.uniform(-1, 1, (nv + 1, 7)); side = lambda t: _unit(np.cross(_unit(at(min(1, t + 0.02)) - at(max(0, t - 0.02))), o))

        def body(u, v): j = int(round(v * nv)); i = int(round(u * 6)); x = 2 * u - 1; t = start + (1 - start) * v; w = hw[0 if x < 0 else 1][j]; return tuple(at(t) + side(t) * (x * w * (1 + 0.16 * J[j, i]) + wob[j]) + o * (dp[j] * (1 - x * x) ** 0.6 * (1 + 0.35 * J[j, i]) + 0.012) + np.array([0, 0, 0.03 * J[j, 6 - i]]))
        with BB.both(b): b.sheet(body, 6, nv, lush(mm or VMASS))
        if HULL.on:                                                        # in the net a coarser body that lies on the wall; it shows what lies on and under it
            nn = max(3, int(round(nv * 0.55))); sid = b._sid(); X = [[tuple(np.array(body(u, j / nn)) + (o * 0.045 if 0 < u < 1 else -o * 0.02 + side(start + (1 - start) * j / nn) * (0.05 if u else -0.05))) for u in (0, 0.25, 0.5, 0.75, 1)] for j in range(nn + 1)]; up = float(np.cross(np.array(X[1][2]) - np.array(X[0][2]), np.array(X[0][3]) - np.array(X[0][1])) @ o) > 0
            for j in range(nn):
                for i in range(4): q = (X[j][i], X[j][i + 1], X[j + 1][i + 1], X[j + 1][i]); b.quad(*(q[::-1] if up else q), life_body(0.12, 0.30, 1.2), smooth=sid)
    with b.moving(wind=wind):
        for i in range(int(L[-1] * (1 - start) / 0.12) if rib and HULL.on else 0):          # shoots that stand out over the edge of the body, in the net of the game too: loose, not a ribbon
            v = min(0.995, max(0.005, (i + r.random()) / (L[-1] * (1 - start) / 0.12))); t = start + (1 - start) * v; x = (1 if i % 2 else -1) * (0.80 + 0.55 * r.random()); w = float(np.interp(v, g, hw[0 if x < 0 else 1])) + 0.05; q = at(t) + side(t) * (x * w + float(np.interp(v, g, wob))) + o * (0.05 + float(np.interp(v, g, dp)) * (0.25 + 0.8 * r.random())); m = keen(mats[int(r.choice(len(mats), p=share))], 0.3)
            for j in range(2 if i % 3 else 3): vine_leaf(b, q + r.normal(0, 0.055, 3) - np.array([0, 0, 0.075 * j]), side(t) * x * (0.9 - 0.3 * j) + o * (0.55 * r.random()) + np.array([0, 0, -0.25 - 0.55 * r.random()]), min(0.21, size * (1.25 + 0.5 * r.random())), m)
        for i in range(n if rib else 0):
            v = r.random(); t = start + (1 - start) * v; x = (1 if r.random() < 0.5 else -1) * (0.55 + 0.75 * r.random()) if r.random() < 0.7 else r.uniform(-0.8, 0.8); w = float(np.interp(v, g, hw[0 if x < 0 else 1])); c = at(t) + side(t) * (x * w + float(np.interp(v, g, wob))) + o * (float(np.interp(v, g, dp)) * max(0.12, 1 - x * x) ** 0.6 + 0.03 + 0.03 * r.random()); d = side(t) * x * 0.9 + np.array([0, 0, -hang - 0.5 * r.random()]) + o * 0.3; vine_leaf(b, c, d, size * (0.75 + 0.6 * r.random()), real(mats[int(r.choice(len(mats), p=share))]))
        for i in range(0 if rib else n): c = at(start + (1 - start) * r.random()) + r.normal(0, spread_, 3) * np.array([1, 0.55, 0.55]) + np.array([0, -0.05, 0.03]); vine_leaf(b, c, (r.normal(0, 0.8), -0.3 - 0.5 * r.random(), -hang - 0.6 * r.random()), size * (0.75 + 0.6 * r.random()), real(mats[int(r.choice(len(mats), p=share))]))
        for i in range(grapes): c = at(start + (1 - start) * (0.15 + 0.85 * r.random())) + np.array([r.normal(0, spread_ * 0.6), -0.12 - 0.1 * r.random(), -0.12 - 0.16 * r.random()]); bunch(b, c, 0.85 + 0.4 * r.random(), GRAPE[int(r.random() < 0.4)], r)


def bunch(b, c, s, m, r):
    """Bunch of grapes from a few round lumps."""
    if HULL.on: return grapes(b, np.asarray(c, float), s, m, r)
    for z, w, n in ((0, 0.055, 5), (-0.075, 0.045, 5), (-0.14, 0.028, 4)): b.lathe([(0, -0.045 * s), (w * s, -0.025 * s), (w * 1.12 * s, 0.008 * s), (w * 0.6 * s, 0.042 * s), (0, 0.05 * s)], m, n, c[0] + r.normal(0, 0.006), c[1], c[2] + z * s)


def dish_tv(b, x, y, z, k, r=0.40, az=-35): BB.dish(b, x, y, z, k, r, az)


def tank(b, x, y, z, k, blue=False):
    """Water tank on an iron stand, as on every flat roof in the south."""
    m = BL.setdefault('tank_b', S.flat('tank_b', '#3d7fb5', 0.45)) if blue else BL.setdefault('tank_w', S.flat('tank_w', '#dcdcd6', 0.45, dirt=0.4))
    for a in (-0.42, 0.42):
        for c in (-0.3, 0.3): b.box(x + a - 0.02, x + a + 0.02, y + c - 0.02, y + c + 0.02, z, z + 0.55, k.iron, 'tu')
    b.box(x - 0.50, x + 0.50, y - 0.34, y + 0.34, z + 0.52, z + 0.56, k.iron); b.lathe([(0.45, 0.0), (0.46, 0.20), (0.435, 0.25), (0.46, 0.30), (0.46, 0.60), (0.40, 0.70), (0.18, 0.77), (0.16, 0.83), (0, 0.84)], m, 11, x, y, z + 0.56)


def roof_bed(b, x, y, z, k, seed=0, w=1.9, d=1.35, rot=0):
    """The high wooden bed on which people sleep under the stars in summer: posts, low railing, mattress, quilt, cushions."""
    with b.at(x=x, y=y, z=z, rot=rot):
        for a in (-w / 2, w / 2 - 0.07):
            for c in (-d / 2, d / 2 - 0.07): b.box(a, a + 0.07, c, c + 0.07, 0, 0.98, k.beam, 'u'); b.box(a - 0.012, a + 0.082, c - 0.012, c + 0.082, 0.98, 1.02, k.beam, 'u')
        b.box(-w / 2, w / 2, -d / 2, d / 2, 0.40, 0.50, k.beam, 'u')
        for zz in (0.72, 0.88): b.box(-w / 2, w / 2, d / 2 - 0.05, d / 2 - 0.01, zz, zz + 0.04, k.beam, 'u'); b.box(-w / 2 + 0.01, -w / 2 + 0.05, -d / 2, d / 2, zz, zz + 0.04, k.beam, 'u'); b.box(w / 2 - 0.05, w / 2 - 0.01, -d / 2, d / 2, zz, zz + 0.04, k.beam, 'u')
        for i in range(9): a = -w / 2 + w * (i + 1) / 10; b.box(a - 0.012, a + 0.012, d / 2 - 0.042, d / 2 - 0.018, 0.5, 0.88, k.beam, 'btu')
        cushion(b, 0, 0, 0.50, w - 0.18, d - 0.16, 0.13, S.cloth('mattress', '#e9e2d2', '#b8564a', 'stripe', 9)); q = kilim(seed); b.sheet(lambda u, v: (-w * 0.05 + (w * 0.52) * u, -d / 2 - 0.03 + (d - 0.05) * v if v > 0.12 else -d / 2 - 0.035, 0.665 + 0.012 * math.sin(u * 11) if v > 0.12 else 0.665 - 0.22 * (1 - v / 0.12)), 6, 8, q); cushion(b, -w / 2 + 0.36, 0.05, 0.63, 0.42, 0.72, 0.16, BL.setdefault('pillow', S.cloth('pillow', '#f3efe6', '#7d9bb5', 'band')))


def cushion(b, x, y, z, w, d, h, m, rot=0, n=4):
    """Soft cushion: swollen box."""
    with b.at(x=x, y=y, z=z, rot=rot):
        f = lambda u, v, sg: (w * (u - 0.5), d * (v - 0.5), h * 0.5 + sg * h * 0.5 * (1 - (2 * u - 1) ** 6) ** 0.5 * (1 - (2 * v - 1) ** 6) ** 0.5 if 0 < u < 1 and 0 < v < 1 else h * 0.42)
        b.sheet(lambda u, v: f(u, v, 1), n, n, m); b.quad((-w / 2, -d / 2, 0), (w / 2, -d / 2, 0), (w / 2, -d / 2, h * 0.42), (-w / 2, -d / 2, h * 0.42), m); b.quad((-w / 2, d / 2, 0), (-w / 2, -d / 2, 0), (-w / 2, -d / 2, h * 0.42), (-w / 2, d / 2, h * 0.42), m); b.quad((w / 2, -d / 2, 0), (w / 2, d / 2, 0), (w / 2, d / 2, h * 0.42), (w / 2, -d / 2, h * 0.42), m)


GLOW = {}
def lamp_glass(color):
    if color not in GLOW: GLOW[color] = ribbed('gl' + color.lstrip('#'), color, 1.1)
    return GLOW[color]


def hang_lamp(b, x, y, z, k, color='#ffb14a', s=1.0, drop=0.5, power=1.2, n=8, metal_=None):
    """Lantern on a chain (z: hook): copper cap and foot, a belly of coloured glass between ribs, a tassel."""
    m = metal_ or k.copper; g = lamp_glass(color) if isinstance(color, str) else color; color = color if isinstance(color, str) else '#ffb861'; b.tube([(x, y, z), (x, y, z - drop)], 0.006, k.iron, 3); Z = z - drop; r = 0.115 * s; b.lathe([(0.0, 0.0), (0.028 * s, -0.045 * s), (r * 0.66, -0.09 * s)][::-1], m, n, x, y, Z); prof = [(r * 0.45, -0.34 * s), (r * 0.85, -0.28 * s), (r * 1.0, -0.20 * s), (r * 0.88, -0.13 * s), (r * 0.62, -0.09 * s)]; b.lathe(prof, g, n, x, y, Z); b.lathe([(0, -0.42 * s), (0.02 * s, -0.375 * s), (r * 0.50, -0.335 * s)], m, n, x, y, Z)
    if power: b.light(x, y, Z - 0.22 * s, color, power, 0.06)


def mosaic(color, seed=0):
    """Lamp of coloured glass tesserae: rings of small panes in one colour family, some amber ones, dark joints of metal between them."""
    key = 'mos' + color.lstrip('#')
    if key in GLOW: return GLOW[key]
    c0 = C(color); warm = C('#ffb347'); dk = C('#3a2414')

    def f(q):
        v = q.uv[:, 1]; w, e, r, _ = cells(q.P, 0.026, 0.55, 7 + seed); k = step(e, 0.0012, 0.0030); r2 = rand((r * 9973).astype(int), seed=3); hot = 0.45 + 0.85 * np.exp(-((v - 0.5) / 0.38) ** 2); c = sc(c0, (0.45 + 1.0 * r2)); c = np.where((r > 0.80)[:, None], warm * 1.05, c); c = np.where((r < 0.10)[:, None], C('#f6ead0') * 0.8, c); c = sc(c, hot); return dict(c=mix(np.broadcast_to(dk, (q.n, 3)), c * 0.6, k), h=0.003 * k, rough=0.18, emit=sc(c * 0.95, k))
    GLOW[key] = Mat(key, f, avg=c0 * 0.8, rough=0.2, spec=0.9); return GLOW[key]


def stacked_wood(b, u, z, w, h, k, fn=arch_pts, d=0.30):
    """Arched recess full of firewood. → hole"""
    def f(q):
        s = 5; x, y = q.uv[:, 0], q.uv[:, 1]; p = np.column_stack([x, y * 1.08, np.zeros(q.n)]).astype(np.float32); f1, e, r, _ = cells(p, 0.145, 0.75, s); r2 = rand((r * 9973).astype(int), seed=s); n = q.fbm(26, 3, 0.6, s); rings = 0.5 + 0.5 * np.sin((f1 + 0.004 * n) * 2 * math.pi / 0.011 + r * 9); m = step(e, 0.003, 0.016); c = mix(np.broadcast_to(C('#f0c88c') * 1.35, (q.n, 3)), np.broadcast_to(C('#cf9a62') * 1.25, (q.n, 3)), r2); c = sc(c, (0.86 + 0.18 * rings) * (0.80 + 0.35 * n) * (1.05 - 0.9 * f1 / 0.145 * 0.35)); bark_ = step(e, 0.022, 0.010); c = mix(c, C('#7a5a42'), bark_ * 0.9); c = sc(c, 0.08 + 0.92 * m); return dict(c=c, h=m * 0.05 * (0.4 + 0.6 * r2), rough=0.9)
    mt = BL.setdefault('firewood', Mat('firewood', f, avg='#a07a4e', rough=0.9, spec=0.15)); mt.dens = 1.3; rise = w / 2 if fn is arch_pts else w * 0.62; p = fn(u, u + w, z + h - rise, rise, nseg(w)); Z = z + h - 0.30; q = [(x, zz) for x, zz in p[::-1] if zz < Z]
    xs = sorted(p, key=lambda t: t[0]); lo = [t for t in xs if t[0] < u + w / 2 and t[1] < Z]; hi = [t for t in xs if t[0] > u + w / 2 and t[1] < Z]; mid = [(u + w * (0.24 + 0.52 * i / 4), Z + (0.0, 0.05, -0.02, 0.06, 0.0)[i]) for i in range(5)]; P = [(u, z), (u + w, z)] + hi[::-1] + mid[::-1] + lo[::-1]; b.face([(x, d * 0.45, zz) for x, zz in P], mt, [(x - u, zz - z) for x, zz in P])
    b.face([(u, d, z + h * 0.4), (u + w, d, z + h * 0.4)] + [(x, d, zz) for x, zz in p[::-1]], k.black); b.vouss(p, 0.26, 0, 0.028, k.trim, key=0.03); b.slab(u - 0.10, u + w + 0.10, -0.08, 0.02, z - 0.10, z, k.trim, 0.015); del q
    r = np.random.default_rng(4)
    for i in range(4): x = u + w * (0.18 + 0.2 * i); b.tube([(x, -0.42 + 0.05 * i, z - 0.03), (x + 0.05, -0.05, z - 0.03 + 0.02)], 0.055 + 0.012 * r.random(), k.pole, 7, caps=True)
    return (u, u + w, z, z + h, rise, fn, d)


LINEN = [('#f1ece0', '#c9d6de', 'band', 6), ('#e8e2d3', '#e8e2d3', 'plain', 1), ('#7f9fb8', '#e9e4d8', 'stripe', 7), ('#b85c4a', '#efe4cd', 'band', 5), ('#efe9dc', '#a9583f', 'stripe', 12), ('#d9b25a', '#f0e6cf', 'band', 4), ('#5f8f8a', '#e8e0cf', 'dots', 9), ('#f3efe6', '#7d8f5d', 'stripe', 10)]


def laundry(b, p, q, k, seed=0, wind=0.35):
    zt = max(p[2], q[2]); r = np.random.default_rng(seed); CL = [BL.setdefault(f'linen{i}', S.cloth(f'linen{i}', *c)) for i, c in enumerate(LINEN)]; CL = [CL[i] for i in r.permutation(len(CL))]
    with b.moving(wind=lambda c: wind * np.clip((zt - c[2] - 0.1) / 0.9, 0, 1)): BB.laundry(b, p, q, k, seed, CL)


def cat(b, x, y, z, rot=0, color='#c98a4a'):
    """A sitting cat."""
    m = BL.setdefault('cat' + color, S.flat('cat' + color, color, 0.9, 0.18, dirt=0.1)); w = BL.setdefault('catw', S.flat('catw', '#efe6d8', 0.9, dirt=0))
    with b.at(x=x, y=y, z=z, rot=rot):
        b.lathe([(0, 0), (0.085, 0.0), (0.105, 0.05), (0.095, 0.13), (0.065, 0.22), (0.045, 0.265)], m, 8, -0.02, 0, 0); b.lathe([(0, -0.055), (0.045, -0.04), (0.062, 0.0), (0.05, 0.035), (0, 0.055)], m, 8, 0.03, 0, 0.30)
        for sd in (-1, 1): b.face(((0.035, sd * 0.045 - 0.018, 0.335), (0.035, sd * 0.045 + 0.018, 0.335), (0.03, sd * 0.052, 0.385)), m); b.face(((0.02, sd * 0.045 + 0.018, 0.335), (0.02, sd * 0.045 - 0.018, 0.335), (0.03, sd * 0.052, 0.385)), m); b.tube([(0.055, sd * 0.03, 0.17), (0.075, sd * 0.032, 0.01)], 0.017, w, 5)
        b.blob(0.085, 0, 0.29, 0.022, 0.026, 0.018, w, 1, 0.05, 6, 4); b.tube([(-0.10, 0.02, 0.03), (-0.14, -0.06, 0.025), (-0.08, -0.13, 0.025), (0.02, -0.13, 0.03)], [0.022, 0.022, 0.018, 0.010], m, 5, caps=True)


def sacks(b, x, y, z, k, colors, r=0.24, gap=0.52):
    """Open sacks with spices."""
    for i, c in enumerate(colors):
        X = x + gap * i; m = BL.setdefault('jute', S.cloth('jute', '#b99a6b', '#a98a5c', 'check', 14)); b.lathe([(0, 0), (r * 0.9, 0.0), (r * 1.05, 0.10), (r * 1.02, 0.26), (r * 0.92, 0.36), (r * 1.05, 0.40), (r * 1.02, 0.43), (r * 0.88, 0.40)], m, 10, X, y, z); b.lathe([(r * 0.90, 0.385), (r * 0.6, 0.45), (0, 0.51)], S.flat('spice' + c.lstrip('#'), c, 0.95, 0.12, dirt=0), 10, X, y, z)


def stairs(b, x0, x1, y0, y1, z0, z1, n, k, up='right', m=None, base=None, nose=0.03, ground=None):
    """Solid flight along x between y0 (street) and y1, each step one block. ground: bottom of the stringer wall."""
    m = m or k.step; g = z0 if ground is None else ground; dx = (x1 - x0) / n; dz = (z1 - z0) / n
    for i in range(n):
        a = x0 + dx * i if up == 'right' else x1 - dx * (i + 1); z = z0 + dz * (i + 1); b.slab(a - (nose if up == 'right' else 0), a + dx + (0 if up == 'right' else nose), y0 - nose, y1, z - min(0.16, dz), z, m, 0.015, 'b')
    w = base or k.wall; prof = [(x0, g), (x1, g)] + ([(x1, z1 - dz)] + [p for i in range(n - 1, 0, -1) for p in ((x0 + dx * i, z0 + dz * i), (x0 + dx * i, z0 + dz * (i - 1)))] if up == 'right' else [p for i in range(1, n) for p in ((x1 - dx * i, z0 + dz * (i - 1)), (x1 - dx * i, z0 + dz * i))] + [(x0, z1 - dz)]); q = []
    for p in prof:
        if not q or abs(p[0] - q[-1][0]) + abs(p[1] - q[-1][1]) > 1e-6: q.append(p)
    if g < z0 - 0.2: q = [(p[0], max(p[1], z0)) for p in q]; b.quad((x0, y0, g), (x1, y0, g), (x1, y0, z0), (x0, y0, z0), w)      # the part below the street is a face of its own
    q = [p for i, p in enumerate(q) if abs(p[0] - q[i - 1][0]) + abs(p[1] - q[i - 1][1]) > 1e-6]; b.face([(p[0], y0, p[1]) for p in q], w)


def rail_iron(b, P, k, h=0.92, step_=0.24, knob=True):
    """Iron railing along points P (foot line), with one twisted bar per step."""
    P = np.asarray(P, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); n = max(1, int(round(L[-1] / step_))); at = lambda t: np.array([np.interp(t, L, P[:, i]) for i in range(3)]); up = np.array([0, 0, 1.0])
    for i in range(n + 1): p = at(L[-1] * i / n); b.tube([p, p + up * h], 0.011 if i % 4 else 0.017, k.iron, 4)
    for t, r in ((h, 0.021), (h * 0.80, 0.010), (0.10, 0.010)): b.tube([p + up * t for p in P], r, k.iron, 5)
    if knob:
        for p in (P[0], P[-1]): b.lathe([(0.02, 0), (0.04, 0.03), (0.03, 0.065), (0, 0.075)], k.brass, 7, p[0], p[1], p[2] + h)


# ==================================================================================================== rooms, domes, inscriptions, goods
def room(b, x0, x1, y0, y1, z0, z1, k, holes=(), wall=None, floor=None, ceil=None, side=True, depth=0.20):
    """Inside of a niche, arcade or shop seen through its opening: back wall (with openings), side walls, floor, ceiling."""
    m = wall or k.wall; b.awall(x0, x1, z0, z1, y1, list(holes), m, depth, k.smooth); ye = y1 + (depth if any(h[2] <= z0 + 1e-6 for h in holes) else 0); b.quad((x0, y0, z0), (x1, y0, z0), (x1, ye, z0), (x0, ye, z0), floor or k.flag); b.quad((x0, y1, z1), (x1, y1, z1), (x1, y0, z1), (x0, y0, z1), ceil or m)
    if side: b.quad((x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1), m); b.quad((x1, y1, z0), (x1, y0, z0), (x1, y0, z1), (x1, y1, z1), m)


def letters(b, x0, x1, z0, z1, y, text, k, size=0.62, color='#5e4a30', bg=None, font='BarlowCondensed-700', frame=True, name=None):
    """Inscription tablet: letters cut into a smooth stone panel (or painted on a board of colour bg)."""
    import lettering as T
    w, h = x1 - x0, z1 - z0; pw = 512; ph = max(32, int(pw * h / w)); im = T.canvas(pw, ph, bg or '#d9caa9'); T.write(im, text, (pw / 2, ph / 2), int(ph * size), color, font=font, max_width=pw * 0.88)
    if not bg: from PIL import ImageChops, ImageFilter; a = np.asarray(im.convert('RGBA'), np.float32); lo = np.roll(np.roll(a, 2, 0), 2, 1); d = np.clip((a - lo)[..., :1], -60, 60); a[..., :3] = np.clip(a[..., :3] + d * 0.55, 0, 255); from PIL import Image; im = Image.fromarray(a.astype(np.uint8)); del ImageChops, ImageFilter
    m = S.printed(name or 'txt_' + ''.join(c for c in text.lower() if c.isascii() and c.isalnum()) + str(int(w * 100)), T.art(im), 0.25, 0.85, lod=max(1.0, pw / w / 110), tint=0.0 if bg else 0.8); m.dens = 1.6; b.quad((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1), m)
    if frame: b.sweep([(x0, z0), (x0, z1), (x1, z1), (x1, z0)], [(0, 0), (0, 0.03), (0.05, 0.035), (0.075, 0)], y, k.trim if not bg else k.beam, closed=True)


def tray(b, x, y, z, r, k, m=None, n=14, tilt=90, rot=0):
    """Hammered round tray; tilt 90 = hanging with its face to the street, 0 = lying."""
    m = m or k.copper; e = ETCHED[m.name]; A = 2 * np.pi * np.arange(n) / n
    with b.at(x=x, y=y, z=z, rot=rot, rx=tilt): b.lathe([(r, 0.0), (r * 0.99, 0.034), (r * 0.90, 0.009)], m, n); b.face([(r * 0.90 * math.cos(a), r * 0.90 * math.sin(a), 0.009) for a in A], e, [(math.cos(a), math.sin(a)) for a in A])


def ewer(b, x, y, z, k, s=1.0, m=None, rot=0, n=8):
    """Tall jug with a curved spout, a handle and an onion lid."""
    m = m or k.copper
    with b.at(x=x, y=y, z=z, rot=rot, scale=s): b.lathe([(0.060, 0), (0.030, 0.03), (0.075, 0.085), (0.085, 0.13), (0.058, 0.19), (0.026, 0.25), (0.025, 0.32), (0.044, 0.35), (0.028, 0.39), (0, 0.44)], m, n); b.tube([(0.07, 0, 0.12), (0.12, 0, 0.15), (0.13, 0, 0.24), (0.165, 0, 0.30)], [0.018, 0.014, 0.010, 0.008], m, 5); b.tube([(-0.03, 0, 0.335), (-0.10, 0, 0.32), (-0.12, 0, 0.23), (-0.078, 0, 0.14)], 0.008, m, 4)


def kettle(b, x, y, z, k, r=0.16, m=None, n=8):
    """Round pot with a wide rim (cauldron)."""
    b.lathe([(r * 0.6, 0.0), (r * 0.95, r * 0.35), (r * 1.0, r * 0.75), (r * 0.86, r * 1.05), (r * 1.02, r * 1.16), (r * 0.80, r * 1.10), (0, r * 0.90)], m or k.copper, n, x, y, z)


SOAPS = {}
def soap_mat(color):
    if color not in SOAPS: SOAPS[color] = S.brick('soap' + color.lstrip('#'), color, S_mul(color, 0.82), S_mul(color, 0.45), 0.105, 0.052, 0.15, 3)
    return SOAPS[color]


def S_mul(c, k): h = c.lstrip('#'); return '#' + ''.join(f'{int(int(h[i:i + 2], 16) * k):02x}' for i in (0, 2, 4))


def soap_tower(b, x, y, z, r, h, color, n=8):
    """Soap bars stacked into a hollow cone to dry, the way soap makers do it."""
    m = soap_mat(color); st = 6; pr = []
    for i in range(st): t0, t1 = i / st, (i + 1) / st; q = lambda t: r * (1 - 0.72 * t ** 1.25); pr += [(q(t0), h * t0), (q(t0), h * t1), (q(t1), h * t1)]
    b.lathe(pr + [(0, h)], m, n, x, y, z)


CLOTHS = [('#b3262e', '#e9c46a', 'floral', 9), ('#1f5f8b', '#e8d8b0', 'dots', 9), ('#2f7f5f', '#f0d58a', 'check', 8), ('#d2762a', '#7a1f3d', 'stripe', 10), ('#6a2c70', '#f1b24a', 'floral', 8), ('#e0b13a', '#a8322a', 'band', 6), ('#efe6d2', '#b3423a', 'check', 10), ('#134e6f', '#cfe3e8', 'stripe', 14)]
def fabric(i): c = CLOTHS[i % len(CLOTHS)]; return BL.setdefault(f'fab{i % len(CLOTHS)}', S.cloth(f'fab{i % len(CLOTHS)}', c[0], c[1], c[2], c[3], soft=0.2))


def bolts(b, x0, x1, y, z, k, rows=2, r=0.075, seed=0, length=0.55):
    """Rolls of cloth lying on a shelf, round ends to the street."""
    n = max(1, int((x1 - x0) / (2 * r))); d = (x1 - x0) / n; q = np.random.default_rng(seed); core = BL.setdefault('core', S.flat('core', '#c9b48c', 0.9))
    for j in range(rows):
        for i in range(n - j):
            m = fabric(int(q.integers(8)))
            with b.at(x=x0 + d * (i + .5 + j / 2), y=y, z=z + r + j * r * 1.75, rx=90): b.lathe([(0, -length), (r * 0.98, -length), (r * 0.98, 0.0), (r * 0.25, 0.004)], m, 9); b.lathe([(r * 0.25, 0.004), (0, 0.0)], core, 7)


def folded(b, x0, x1, y, z, k, h=0.34, d=0.30, seed=0):
    """Shelf full of folded cloth: stacks of flat bundles in all colours."""
    q = np.random.default_rng(seed); n = max(1, int(round((x1 - x0) / 0.40))); w = (x1 - x0) / n
    for i in range(n):
        zz = z; top = z + h * (0.55 + 0.45 * q.random())
        while zz < top: t = 0.045 + 0.05 * q.random(); a = 0.02 * q.random(); b.box(x0 + w * i + 0.02 + a, x0 + w * (i + 1) - 0.02 - 0.02 * q.random(), y + 0.03 * q.random(), y + d, zz, zz + t, fabric(int(q.integers(8))), 'bu'); zz += t + 0.004


def shawl(name, w, h, cols, kind=0):
    """Woven shawl of w x h metres: broad bands across it with rows of diamonds, zigzags or steps between thin lines, borders along its sides, a fringe below."""
    C_ = [C(c) for c in cols]; A = C_[0]

    def f(q):
        u, v = q.uv[:, 0] * w, q.uv[:, 1] * h; n = q.n; c = np.broadcast_to(A, (n, 3)).copy(); per = (0.30, 0.24, 0.36)[kind % 3]; t = (v - 0.10) % per; put = lambda c, col, on: mix(c, col, np.clip(on, 0, 1)); line = lambda a, d: step(np.abs(t - a), d + 0.003, d - 0.002); x = (u / 0.06) % 1 - 0.5
        c = put(c, C_[1], line(per * 0.5, 0.052)); c = put(c, C_[2], line(per * 0.5 - 0.066, 0.007) + line(per * 0.5 + 0.066, 0.007)); d = np.abs(t - per * 0.5)
        if kind % 3 == 0: c = put(c, C_[3], step(np.abs(x) * 0.06 + d * 0.72, 0.030, 0.026)); c = put(c, A, step(np.abs(x) * 0.06 + d * 0.72, 0.013, 0.009))
        elif kind % 3 == 1: c = put(c, C_[3], step(np.abs(t - per * 0.5 - (np.abs(x) - 0.25) * 0.11), 0.014, 0.009))
        else: c = put(c, C_[3], (np.floor((u + np.floor(t / 0.021) * 0.021) / 0.042) % 2 == 0) * line(per * 0.5, 0.042))
        c = put(c, C_[2], line(0.018, 0.006)); side = np.minimum(u, w - u); c = put(c, C_[1], step(side, 0.026, 0.022)); c = put(c, C_[2], step(np.abs(side - 0.032), 0.006, 0.003)); fr = step(v, 0.066, 0.062); c = put(c, sc(np.broadcast_to(C_[2], (n, 3)), 0.55 + 0.65 * ((u / 0.018) % 1 < 0.62)), fr)
        weave = 0.95 + 0.07 * np.sin(u * 2 * math.pi / 0.011) * np.sin(v * 2 * math.pi / 0.011); c = sc(c, weave * (0.92 + 0.14 * q.fbm(4, 3, 0.6, 7))); return dict(c=c, h=np.zeros(n, np.float32), rough=0.85)
    m = Mat(name, f, avg=A * 0.7 + C_[1] * 0.3, rough=0.85, spec=0.12, soft=0.22); return m


SHAWLS = (('#1f5f8b', '#efe3c6', '#d9a441', '#b3322e'), ('#efe4cb', '#2f7f6a', '#b3422f', '#1f4f6b'), ('#c8542c', '#5a1f38', '#efc76a', '#f3e4c4'), ('#6a2c70', '#e6b04a', '#efe2c4', '#2f6f7f'), ('#b3262e', '#f0dfb8', '#1f4a66', '#d99a35'), ('#e3b548', '#8f2f3a', '#f6ecd2', '#2c6a7a'), ('#2f6b4c', '#efe0bb', '#c9622f', '#8a2338'), ('#f1e6d0', '#b3423a', '#335f86', '#d8a23f'))


def scarf(b, x, y, z, w, h, m, seed=0, wind=0.5):
    """Shawl hanging from a rod in soft folds, laid over it at the top."""
    ph = seed * 1.7; m = BL.setdefault(f'shawl{seed}', shawl(f'shawl{seed}', w, h, SHAWLS[seed % len(SHAWLS)], seed)); q = 0.05 / h
    def f(u, v): t = np.clip((1 - v - q) / (1 - q), 0, 1); return (x + w * (u - 0.5) * (1 - 0.16 * t + 0.06 * math.sin(3 * t + ph)), y - 0.024 + 0.022 * math.sin(u * 14 + ph) * (0.25 + 0.75 * t) - (0.0 if v < 1 else -0.03), z + 0.022 - h * (1 - v) - 0.014 * math.sin(u * 9 + ph) * t)
    with b.moving(wind=lambda p: wind * float(np.clip((z - p[2]) / h, 0, 1))): drape(b, f, 6, 3, m, 4, 0.004, 0.030, 2.4)


def shop_awning(b, x0, x1, y, z, m, k, out=1.15, drop=0.5, valance=0.2, stripes=8):
    """Canvas awning of a shop on a light iron frame: it sinks a little between wall and front bar; each stripe of the valance ends in its own round tongue. Upper and lower side; nothing of it is made coarser in the net of the game."""
    w = x1 - x0; f = y - out; n = stripes * 2; fall = lambda t: drop * t + 0.055 * math.sin(math.pi * t); zz = z - fall(1); X = [x0 + w * i / n for i in range(n + 1)]; q = m.__dict__.get('_exact')
    if q is None: q = copy.copy(m); q.name = m.name + '='; q.exact = True; q.dens = 1.5; m._exact = q
    with BB.both(b, 0.004):
        b.sheet(lambda u, v: (x0 + w * u, y - out * (1 - v), z - fall(1 - v)), 1, 5, q)
        for i in range(n):
            a, c = X[i], X[i + 1]; r = c - a; P = [(a, zz - valance * 0.70), (a + r * 0.14, zz - valance * 0.90), (a + r * 0.5, zz - valance), (c - r * 0.14, zz - valance * 0.90), (c, zz - valance * 0.70), (c, zz), (a, zz)]; b.face([(p, f - 0.006, h) for p, h in P], q, [((p - x0) / w, 0.05 + 0.9 * (h - zz + valance) / valance) for p, h in P], 0.5)
        for x, fl in ((x0, True), (x1, False)): b.face([(x, f, zz), (x, f, zz - valance * 0.66), (x, y, z - 0.30), (x, y, z)], q, [(0.02, 0.5)] * 4, 0.5, flip=not fl)
    for x in (x0 + 0.08, x1 - 0.08): b.tube([(x, y, z - 0.55), (x, f + 0.05, zz - 0.02)], 0.014, k.iron, 5)
    b.tube([(x0 + 0.01, f + 0.012, zz - 0.012), (x1 - 0.01, f + 0.012, zz - 0.012)], 0.014, k.iron, 5)


def basket(b, x, y, z, r, h, k, fill=None):
    m = BL.setdefault('basket', S.cloth('basket', '#a9834f', '#8a6638', 'check', 16)); b.lathe([(0, 0), (r * 0.78, 0), (r, h), (r * 1.06, h), (r * 1.06, h + 0.02), (r * 0.92, h), (r * 0.9, h * 0.8)], m, 10, x, y, z)
    if fill: b.lathe([(r * 0.93, h * 0.85), (r * 0.6, h * 1.12), (0, h * 1.22)], fill, 10, x, y, z)


# ==================================================================================================== used by several models
def copper_goods(b, x, y, z, k, seed=0, w=1.5):
    """Table with copper pots, ewers and trays standing up."""
    r = np.random.default_rng(seed); b.slab(x - w / 2, x + w / 2, y - 0.32, y + 0.32, z + 0.62, z + 0.68, k.beam, 0.01, 'b')
    for a in (-w / 2 + 0.08, w / 2 - 0.08):
        for c in (-0.26, 0.26): b.box(x + a - 0.03, x + a + 0.03, y + c - 0.03, y + c + 0.03, z, z + 0.62, k.beam, 'tu')
    b.box(x - w / 2 + 0.05, x + w / 2 - 0.05, y - 0.28, y + 0.28, z + 0.18, z + 0.21, k.beam, 'b'); zt = z + 0.68; n = max(3, int(w / 0.30))
    for i in range(n): X = x - w / 2 + w * (i + .5) / n; (ewer if i % 2 else kettle)(b, X, y - 0.10 + 0.05 * r.random(), zt, k, *((0.85 + 0.35 * r.random(),) if i % 2 else (0.11 + 0.04 * r.random(),)), m=(k.copper, k.brass, k.copper, k.tin)[int(r.integers(4))])
    for i in range(3): tray(b, x - w / 2 + 0.25 + (w - 0.5) * i / 2, y + 0.20, zt + 0.20, 0.20 + 0.02 * (i % 2), k, (k.copper, k.brass)[i % 2], 12, 72)
    for i in range(2): kettle(b, x - w * 0.22 + w * 0.44 * i, y - 0.02, z + 0.21, k, 0.17 + 0.03 * i)


def wall_fountain(b, x, z, w, h, y, k):
    """Street fountain in a pointed niche: carved slab with a brass spout, basin, a cup on a chain. → hole"""
    rise = w * 0.60; zs = z + h - rise; p = pointed_arch(x, x + w, zs, rise, nseg(w)); d = 0.34; e = y + d; frame_arch(b, p, z, y, k, 'star', 0.15, 0.05); b.awall(x, x + w, z, z + h, e, [], k.wall); c = x + w / 2; b.band(x + 0.10, x + w - 0.10, z + 1.55, z + 1.85, e - 0.012, k.carve('vine', 0.30)); round_win(b, c, z + 2.12, 0.20, e, k, 'star'); b.slab(x + 0.16, x + w - 0.16, e - 0.05, e, z + 0.72, z + 1.45, k.trim, 0.02); b.disc(c, z + 1.10, 0.20, e - 0.05, k.carve('rosette', 0.40, 0.03, 2.2), 14, 0.004)
    b.tube([(c, e - 0.05, z + 1.02), (c, e - 0.17, z + 1.02), (c, e - 0.19, z + 0.98)], [0.026, 0.022, 0.020], k.brass, 7); b.lathe([(0.012, 0), (0.024, 0.02), (0.008, 0.05), (0, 0.06)], k.brass, 6, c, e - 0.10, z + 1.04); wt = BL.setdefault('water', S.flat('water', '#6f98a0', 0.08, 0.1, spec=1.6, dirt=0)); b.tube([(c, e - 0.195, z + 0.98), (c, e - 0.20, z + 0.40)], [0.010, 0.014], BL.setdefault('spray', S.flat('spray', '#dfeef2', 0.2, 0.1, dirt=0, emit=0.25)), 5)
    ya = y - 0.42; b.slab(x - 0.02, x + w + 0.02, ya, y + 0.02, z, z + 0.46, k.trim, 0.03, 'b'); b.box(x + 0.12, x + w - 0.12, ya + 0.12, y - 0.02, z + 0.462, z + 0.463, wt, 'fblru'); b.sweep([(x + 0.09, z + 0.12), (x + 0.09, z + 0.36), (x + w - 0.09, z + 0.36), (x + w - 0.09, z + 0.12)], [(-0.02, 0), (-0.02, 0.012), (0.012, 0.012), (0.012, 0)], ya, k.trim, closed=True); return (x, x + w, z, z + h, rise, pointed_arch, d)


CAPER = [S.leaf('caper_a', '#5f7f4a', '#9db56a', 11, dead=0.02), S.leaf('caper_b', '#77935a', '#b9c784', 12, dead=0.03)]
CMASS = leafmass('cmass', ('#54733f', '#6d8a4c', '#88a45e', '#4a6638', '#9bb06c'), 0.075, 4)
PETAL = S.flat('caperflower', '#f6ecec', 0.6, 0.05, dirt=0); STAMEN = S.flat('stamen', '#b58ac2', 0.6, dirt=0)


def caper(b, x, z, s=1.0, seed=0, y=0.0):
    """Caper bush growing out of a joint: round leaves on hanging twigs, white flowers with violet threads."""
    r = np.random.default_rng(seed); n = int(5 + 3 * s); b.blob(x, y - 0.05, z - 0.03, 0.17 * s, 0.12 * s, 0.13 * s, CMASS, seed, 0.35, 8, 5)
    with b.moving(wind=0.12):
        for i in range(n):
            a = -math.pi / 2 + (i - (n - 1) / 2) * (2.5 / n) + r.normal(0, 0.1); L = s * r.uniform(0.32, 0.62); P = [np.array((x + math.cos(a) * L * t * 0.9, y - 0.06 - (0.24 * t - 0.16 * t * t) * s, z + 0.05 * s + math.sin(a) * L * t * 0.45 - 0.55 * L * t * t)) for t in np.linspace(0, 1, 5)]; b.tube(P[1:], [0.007, 0.006, 0.005, 0.003], k_twig, 3)
            for t in np.linspace(0.25, 1, int(5 + 3 * s)): c = np.array([np.interp(t, np.linspace(0, 1, 5), [p[q] for p in P]) for q in range(3)]) + r.normal(0, 0.018, 3); vine_leaf(b, c + np.array([0, -0.02, 0]), (r.normal(0, 0.8), -0.5, r.normal(-0.2, 0.5)), 0.082 * (0.8 + 0.4 * r.random()), CAPER[int(r.random() < 0.4)])
            if r.random() < 0.42:
                c = P[int(r.integers(2, 5))] + np.array([0, -0.05, 0.02]); w = 0.042
                for q in range(4): t = q * math.pi / 2 + 0.4; u = np.array([math.cos(t), 0, math.sin(t)]); v = np.array([-math.sin(t), 0, math.cos(t)]); b.face((c, c + (u * 0.7 - v * 0.45) * w * 1.3 + (0, -0.012, 0), c + u * w * 1.5 + (0, -0.006, 0), c + (u * 0.7 + v * 0.45) * w * 1.3 + (0, -0.012, 0)), PETAL)
                b.blob(c[0], c[1] - 0.016, c[2], 0.013, 0.013, 0.013, STAMEN, 1, 0.0, 4, 2)


k_twig = S.flat('twig', '#7a6a4a', 0.9, 0.15)


def fruit(b, x, y, z, r, k):
    """Pomegranate with its little crown."""
    m = BL.setdefault('nar', S.flat('nar', '#b8352a', 0.4, 0.30, dirt=0.1, spec=0.5)); b.lathe([(0, -r), (r * 0.72, -r * 0.70), (r, -r * 0.05), (r * 0.78, r * 0.62), (r * 0.25, r * 0.95)], m, 8, x, y, z); b.tube([(x, y, z + r * 0.9), (x, y, z + r * 1.7)], 0.006, k_twig, 3); [b.face(((x + 0.3 * r * math.cos(t), y + 0.3 * r * math.sin(t), z - r * 0.92), (x + 0.3 * r * math.cos(t + 1), y + 0.3 * r * math.sin(t + 1), z - r * 0.92), (x + 0.45 * r * math.cos(t + .5), y + 0.45 * r * math.sin(t + .5), z - r * 1.35))[::-1], m) for t in np.arange(5) * 1.2566]


from kit_mardin_life import *  # noqa: E402,F401,F403      # plants, tins, pots, jars, doves, rugs, vine leaves, stone heads, roof life (that module looks things up here when it builds)
H.foliage = foliage  # noqa: F405                                      # houses.py plants with it too: only while this kit is built
