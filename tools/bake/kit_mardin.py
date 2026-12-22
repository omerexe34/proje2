"""Mardin: the honey-coloured limestone town on the slope above the plain. Baked with the light of the level 'mardin' (golden evening).

    python tools/bake/kit_mardin.py [names or groups …] [--draft] [--sheet folder] [--cache folder] [--pack] [--out file.glb]
Names: see MODELS at the end. Small things share a picture (SETS): naming one member bakes its whole set. With --cache every finished
bake is kept as a file, so that the kit can be baked bit by bit; --pack writes the GLB from all cached models.

Stone is drawn by three materials: ashlar() (cut blocks in courses), hewn() (single carved pieces, one block per face) and carved()
(bands and panels with a relief picture that brings its own raking shadows).
"""
import argparse, math, os, pickle, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake import ROOT, Look, Mesh, View, bake, bake_many, lin, save_kit, shoot, show, tone  # noqa: E402
from shape import B, arch_pts, pointed_arch  # noqa: E402
from noise import cells, courses, fbm, rand, step  # noqa: E402
from surf import C, Mat, mix, sample, sat, sc  # noqa: E402
import houses as H  # noqa: E402
import surf as S  # noqa: E402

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
BLOCK = ('#c6bca8', '#b8ac97', '#d1c7b4', '#aa9e89', '#beb29d')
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


def hewn(name, seed=0, age=0.4, pal=PALE, tint=1.0, joints=True, vary=0.22):
    """Single dressed pieces: arch stones, sills, posts, steps. One tone per face (rnd); joints: a fine dark line where uv leaves 0..1."""
    P = np.array([lin(x) for x in pal]); avg = P.mean(0)

    def f(q):
        s = seed * 43 + 11; r = q.rnd; r2 = rand((r * 99991).astype(int), seed=s); n = q.fbm(8, 4, 0.62, s + 1); fine = q.fbm(48, 3, 0.6, s + 2); mid = q.fbm(1.6, 3, 0.6, s + 3); c = sc(P[(r * len(P) * 0.9999).astype(int)], (1 - vary / 2 + vary * r2) * (0.82 + 0.34 * n) * (0.94 + 0.12 * fine)); f1, _, r4, _ = cells(q.P, 0.040, 0.95, s + 4); pit = step(f1, 0.012 * r4, 0.005 * r4) * step(mid, 0.52, 0.66); c = sc(c, 1 - 0.40 * pit); h = (n - 0.5) * 0.008 + fine * 0.0014 - pit * 0.006
        if joints: e = np.minimum(q.uv[:, 0], 1 - q.uv[:, 0]); has = np.abs(q.uv[:, 0]) + np.abs(q.uv[:, 1]) > 0; k = np.where(has, step(e, 0.055, 0.015), 0); c = sc(c, 1 - 0.55 * k); h = h - 0.006 * k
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


# ==================================================================================================== builder with arches, mouldings, bands
def flat_top(a, b, z, h, n=1): return [(a, z), (b, z)]
def round_arch(a, b, z, h=None, n=10): return arch_pts(a, b, z, (b - a) / 2 if h is None else h, n)
def ogee(a, b, z, h, n=10):
    """Arch whose tip bends upwards (the elegant evening line of Artuqid windows)."""
    c, w = (a + b) / 2, (b - a) / 2; p = []
    for i in range(n // 2 + 1): t = i / (n // 2); p.append((a + w * (1 - math.cos(math.pi / 2 * t)) * 0.92 + w * 0.08 * t ** 3, z + h * (0.80 * math.sin(math.pi / 2 * t) + 0.20 * t ** 4)))
    return p + [(2 * c - x, zz) for x, zz in p[-2::-1]]


class MB(B):
    def awall(s, x0, x1, z0, z1, y, holes, mat, depth=0.35, reveal=None, top=None, n=10):
        """Front wall in the plane y. holes: (xa, xb, za, zb[, rise[, arch function[, depth]]]). top: points of a stepped or curved upper edge."""
        reveal = reveal or mat; xs = sorted({x0, x1, *[h[0] for h in holes], *[h[1] for h in holes]}); zs = sorted({z0, z1, *[h[2] for h in holes], *[h[3] for h in holes]} | ({0.0} if z0 < 0 < z1 else set())); xs = [v for v in xs if x0 <= v <= x1]; zs = [v for v in zs if z0 <= v <= z1]; ny = len(zs) - 1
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
            a, b, c, d = h[:4]; rise = h[4] if len(h) > 4 else 0; fn = h[5] if len(h) > 5 else arch_pts; e = y + (h[6] if len(h) > 6 else depth); s.quad((a, y, c), (a, e, c), (a, e, d - rise), (a, y, d - rise), reveal); s.quad((b, e, c), (b, y, c), (b, y, d - rise), (b, e, d - rise), reveal)
            if c > z0 + 1e-6: s.quad((a, y, c), (b, y, c), (b, e, c), (a, e, c), reveal)
            if not rise: s.quad((a, e, d), (b, e, d), (b, y, d), (a, y, d), reveal); continue
            p = fn(a, b, d - rise, rise, n); m = max(range(len(p)), key=lambda i: p[i][1]); sid = s._sid()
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
                for p, q in zip(outer[:-1], outer[1:]): s.face(((q[0], y - o, q[1]), (p[0], y - o, p[1]), (p[0], y + .01, p[1]), (q[0], y + .01, q[1])), mat, ((0.5, 0), (0.5, 0), (0.5, 1), (0.5, 1)))
                for p, q in zip(inner[:-1], inner[1:]): s.face(((p[0], y + .01, p[1]), (q[0], y + .01, q[1]), (q[0], y - o, q[1]), (p[0], y - o, p[1])), mat, ((0.5, 0), (0.5, 0), (0.5, 1), (0.5, 1)))
        s.face([(Q[0][0], y - out, Q[0][1]), (Q[0][0], y + .01, Q[0][1]), (Q[0][0] - w, y + .01, Q[0][1]), (Q[0][0] - w, y - out, Q[0][1])], mat); s.face([(Q[-1][0], y - out, Q[-1][1]), (Q[-1][0] + w, y - out, Q[-1][1]), (Q[-1][0] + w, y + .01, Q[-1][1]), (Q[-1][0], y + .01, Q[-1][1])], mat)

    def pierce(s, x0, x1, z0, z1, y, hole, t, mat, back=False):
        """Rectangular plate with one star-shaped opening (points counter-clockwise from the street)."""
        c = np.mean(hole, 0); m = len(hole); R = [(x1, z0), (x1, z1), (x0, z1), (x0, z0)]; ang = lambda p: math.atan2(p[1] - c[1], p[0] - c[0]); A = [ang(p) for p in hole]; out = []

        def edge(a):
            dx, dz = math.cos(a), math.sin(a); k = min(((x1 - c[0]) / dx if dx > 1e-9 else (x0 - c[0]) / dx if dx < -1e-9 else 1e9), ((z1 - c[1]) / dz if dz > 1e-9 else (z0 - c[1]) / dz if dz < -1e-9 else 1e9)); return (c[0] + dx * k, c[1] + dz * k)
        for i in range(m):
            j = (i + 1) % m; a0, a1 = A[i], A[j]; a1 = a1 + 2 * math.pi if a1 < a0 - 1e-9 else a1; cs = [r for r in R if a0 + 1e-6 < (ang(r) - a0) % (2 * math.pi) + a0 < a1 - 1e-6]; cs.sort(key=lambda r: (ang(r) - a0) % (2 * math.pi)); pts = [hole[j], hole[i], edge(a0), *cs, edge(a1)]
            s.face([(p[0], y, p[1]) for p in pts], mat, rnd=0.4)
            if back: s.face([(p[0], y + t, p[1]) for p in pts[::-1]], mat, rnd=0.4)
            s.quad((hole[i][0], y, hole[i][1]), (hole[j][0], y, hole[j][1]), (hole[j][0], y + t, hole[j][1]), (hole[i][0], y + t, hole[i][1]), mat, 0.4)
        del out

    def slab(s, x0, x1, y0, y1, z0, z1, mat, c=0.02, skip='b'): s.bevbox(x0, x1, y0, y1, z0, z1, mat, c, skip)

    def pillar(s, x, y, z0, z1, r, mat, n=10, cap=None, a0=150, a1=390, carve=None):
        """Slender column: stepped foot, swelling shaft, leaf capital with a square slab on top."""
        cap = cap or mat; h = z1 - z0; f = min(0.16, h * 0.12); k = min(0.22, h * 0.17); s.box(x - r * 1.7, x + r * 1.7, y - r * 1.7, y + r * 1.7, z0, z0 + f * 0.45, mat, 'bu'); s.lathe([(r * 1.55, f * 0.45), (r * 1.6, f * 0.6), (r * 1.15, f * 0.8), (r * 1.05, f), (r, f * 1.15), (r * 0.93, h - k * 1.05), (r * 1.12, h - k), (r * 1.0, h - k * 0.93), (r * 1.25, h - k * 0.55), (r * 1.85, h - k * 0.28)], mat, n, x, y, z0, a0, a1); s.box(x - r * 1.95, x + r * 1.95, y - r * 1.95, y + r * 1.95, z1 - k * 0.28, z1, cap, 'b')


def star_hole(x, z, r, n=8, k=0.72, turn=0.0): return [(x + (r if i % 2 == 0 else r * k) * math.cos(math.pi * i / n + turn), z + (r if i % 2 == 0 else r * k) * math.sin(math.pi * i / n + turn)) for i in range(2 * n)]
def clover_hole(x, z, r, n=16): return [(x + r * (0.74 + 0.26 * abs(math.cos(2 * t))) * math.cos(t), z + r * (0.74 + 0.26 * abs(math.cos(2 * t))) * math.sin(t)) for t in np.arange(n) * 2 * math.pi / n]
def cross_hole(x, z, r, k=0.36): p = [(1, -k), (1, k), (k, k), (k, 1), (-k, 1), (-k, k), (-1, k), (-1, -k), (-k, -k), (-k, -1), (k, -1), (k, -k)]; return [(x + a * r, z + c * r) for a, c in p]
def arch_hole(x, z, w, h, fn=pointed_arch): return [(x - w, z), (x + w, z)] + fn(x - w, x + w, z + h - w * 1.15, w * 1.15, 6)[::-1]


# ==================================================================================================== materials of one building
class K(H.Kit):
    """seed: pattern and wear; tone 'honey' | 'pale' | 'old'; door, shut: colours of the woodwork or sheet iron; lit: share of windows with
    the lamp on (it is evening)."""
    def __init__(k, seed, tone='honey', door='#3f7f9c', shut=None, sash='#5b4636', age=0.5, lit=0.25, iron_door=False, size=0.52, course=0.29):
        super().__init__(seed, age=age, wood=door, lit=lit); n = f'm{seed}_'; main, trim = {'honey': (HONEY, PALE), 'pale': (PALE, PALE), 'old': (OLD, HONEY)}[tone]; k.pal = main; k.tpal = trim
        k.wall = ashlar(n + 'wall', seed, size, course, age, main); k.side = ashlar(n + 'side', seed + 50, size, course, age + 0.1, main, wear=0.45); k.plain = k.side; k.trim = hewn(n + 'trim', seed, age * 0.8, trim); k.stone = k.trim; k.smooth = hewn(n + 'smooth', seed + 1, age * 0.6, trim, joints=False, vary=0.10); k.step = hewn(n + 'step', seed + 2, age + 0.1, main, joints=False); k.big = ashlar(n + 'big', seed + 9, 0.86, 0.47, age + 0.2, BLOCK, 0.018, rough_=1.8, wear=0.55)
        k.roof = screed(n + 'roof', seed, age=age); k.flag = screed(n + 'flag', seed, age=age, slabs=0.62); k.doorc = S.metal(n + 'doorm', door, 0.30, seed, gloss=0.55) if iron_door else S.paintwood(n + 'doorw', door, 'v', 0.0, 0.34, seed + 1, tint=0.0); k.door = k.doorc; k.sash = S.paintwood(n + 'sash', sash, 'v', 0, 0.30, seed + 2, tint=0.0); k.shut = S.paintwood(n + 'shut', shut or door, 'v', 0.0, 0.42, seed + 3, tint=0.0)
        k.glass = S.glass(n + 'glass', lit=lit, seed=seed, tone_='#2b2a2c', warm='#e8974a'); k.black = S.flat('mblack', '#1c1916', 0.9, dirt=0); k.copper = S.flat('copper', '#c8713f', 0.30, 0.10, 0.0, spec=0.95); k.tin = S.flat('tin', '#a9adb0', 0.35, 0.10, spec=0.8); k.rope = S.flat('rope', '#a58a60', 0.9); k.beam = S.wood('mbeam', '#7a5a3c', 'u', 0, 0.5, seed); k.pole = S.wood('mpole', '#8a6a48', 'v', 0, 0.5, seed); k.clay = S.flat('clay', '#b97a52', 0.85, vary=0.14); k.seed = seed; k._c = {}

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
        with b.at(x=x1, y=y0, rot=90): b.awall(0, D, z0, z1, 0, [], sd)
    if back:
        with b.at(x=x1, y=y1, rot=180): b.awall(0, x1 - x0, z0, z1, 0, [], sd)
    if roof: b.quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), k.roof)


# ==================================================================================================== windows
def lights(b, x0, x1, z0, zs, y, k, rise=0.0, fn=arch_pts, cols=2, rows=2, rnd=None, s=0.05, n=10):
    """Glazed timber frame that fills an (arched) opening: x0 … x1, z0 … springing line zs, arch of height `rise`. Glass 3 cm behind y."""
    g = y + 0.03; w = x1 - x0; H_ = zs + rise - z0; rnd = b.r.random() if rnd is None else rnd; p = fn(x0, x1, zs, rise, n) if rise else [(x0, zs), (x1, zs)]; uv = lambda q: ((q[0] - x0) / w, (q[1] - z0) / H_)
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
        for i in range(n): c = x0 + d * (i + .5); zc = z0 + (z1 - z0) * 0.5 + d / 2; b.sweep([(c + (d / 2 - 0.018) * math.cos(t), zc + (d / 2 - 0.018) * math.sin(t)) for t in np.arange(8) * math.pi / 4][::-1], [(-0.007, 0.004), (0.007, 0.004)], y, k.iron, closed=True)


def sill(b, x0, x1, y, z, k, out=0.14, h=0.10, feet=True):
    b.slab(x0, x1, y - out, y + 0.02, z - h, z, k.trim, 0.02)
    if feet:
        for x in (x0 + 0.10, x1 - 0.10): b.prism([(y + .01, z - h - 0.20), (y + .01, z - h), (y - out * 0.85, z - h), (y - out * 0.7, z - h - 0.07), (y - 0.04, z - h - 0.18)], x - 0.055, x + 0.055, k.trim, 'x')


def hood(b, x0, x1, y, z, k, out=0.16, dent=True):
    """Moulded shelf above a window, with teeth."""
    b.cornice(x0, x1, y, z, [(0.02, 0), (0.05, 0.03), (0.05, 0.08), (out * 0.75, 0.13), (out, 0.17), (out, 0.22), (0, 0.27)], k.trim)
    if dent:
        n = max(3, int((x1 - x0) / 0.17))
        for i in range(n): x = x0 + (x1 - x0) * (i + .5) / n; b.box(x - 0.042, x + 0.042, y - out * 0.66, y - 0.045, z + 0.035, z + 0.105, k.trim, 'bt')


def frame_rect(b, x0, x1, z0, z1, y, k, pat='braid', w=0.22, out=0.05, lip=0.045):
    """Carved frame on three sides of an opening: plain fillet, carved band, raised outer moulding."""
    path = [(x0, z0), (x0, z1), (x1, z1), (x1, z0)]; b.sweep(path, [(0, -0.02), (0, out * 0.8), (0.035, out * 0.8), (0.035, out * 0.45), (0.035 + w, out * 0.45), (0.035 + w, out + lip * 0.5), (0.055 + w, out + lip), (0.085 + w, out + lip), (0.115 + w, out * 0.5), (0.115 + w, 0)], y, k.trim, mats=[None, None, None, k.carve(pat, w), None, None, None, None, None]); return 0.115 + w


def frame_arch(b, p, zs0, y, k, pat='rope', w=0.12, out=0.04, foot=True, **kw):
    """Carved moulding around an arched opening: up the left jamb, over the arch, down the right one."""
    q = [(p[0][0], zs0)] + list(p) + [(p[-1][0], zs0)] if foot else list(p); mt = k.carve(pat, w) if pat else None; b.sweep(q, [(0, -0.02), (0, out), (0.03, out), (0.03, out * 0.4), (0.03 + w, out * 0.4), (0.03 + w, out + 0.02), (0.075 + w, out + 0.02), (0.10 + w, 0)], y, k.trim, mats=[None, None, None, mt, None, None, None]); return 0.10 + w


def twin(b, x, z, w, h, y, k, fn=pointed_arch, frame='braid', top='star', fw=0.20, grille=False, sillout=0.16, hooded=True, closed=False):
    """Twin window: two arched lights side by side on a slender column, set back in a carved frame, a rosette between the heads.
    (x, z): lower left corner of the recess, w × h its size. → hole for the wall."""
    d = 0.16; gap = 0.15; ow = (w - gap) / 2; rise = ow / 2 if fn is arch_pts else ow * 0.62; zs = z + h - rise - 0.30; zt = zs + rise; yi = y + d; hs = []
    for i in range(2):
        a = x + i * (ow + gap) + 0.02 * (1 - i); c = a + ow - 0.02; hs.append((a, c, z, zt, rise, fn)); p = fn(a, c, zs, rise)
        if closed: shutter_leaf(b, a, c, z, zs, yi + 0.10, k.shut, p)
        else: lights(b, a, c, z, zs, yi + 0.17, k, rise, fn)
        b.sweep(p, [(0, 0.0), (0, 0.022), (0.045, 0.022), (0.06, 0)], yi, k.trim)
    b.awall(x, x + w, z, z + h, yi, hs, k.smooth, 0.18, k.smooth); b.pillar(x + w / 2, yi - 0.02, z, zs + 0.02, 0.055, k.smooth, 10)
    r = min(0.155, (z + h - zs) * 0.34); b.disc(x + w / 2, zt + 0.02 + r * 0.35, r, yi, k.carve('rosette' if top == 'rosette' else 'star', r * 2, 0.022, 2.4), 14, 0.028); b.sweep([(x + w / 2 + r * math.cos(t), zt + 0.02 + r * 0.35 + r * math.sin(t)) for t in -np.arange(12) * math.pi / 6], [(0, 0.028), (0.018, 0.04), (0.035, 0.0)], yi, k.trim, closed=True)
    if frame: m = frame_rect(b, x, x + w, z, z + h, y, k, frame, fw)
    else: m = 0.10; b.sweep([(x, z), (x, z + h), (x + w, z + h), (x + w, z)], [(0, 0), (0, 0.035), (0.06, 0.035), (0.10, 0)], y, k.trim)
    if hooded: hood(b, x - m, x + w + m, y, z + h + m - 0.02, k)
    sill(b, x - m - 0.04, x + w + m + 0.04, y, z, k, sillout)
    if grille: bars(b, x + 0.02, x + w - 0.02, z + 0.02, zs + 0.05, y + 0.05, k)
    return (x, x + w, z, z + h)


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
    rise = rise if rise is not None else (w / 2 if fn is arch_pts else w * 0.62); zs = z + h - rise; p = fn(x, x + w, zs, rise)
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
    b.disc(x, z, r, y, k.carve(pat, r * 2, 0.03, 2.2), 16, 0.012); b.sweep([(x + r * math.cos(t), z + r * math.sin(t)) for t in -np.arange(16) * math.pi / 8], [(0, 0.012), (0, 0.05), (0.04, 0.055), (0.07, 0)], y, k.trim, closed=True)


# ==================================================================================================== doors and portals
def knocker(b, x, y, z, k):
    b.lathe([(0, 0), (0.05, 0.0), (0.045, 0.012), (0.02, 0.03), (0, 0.032)][::1], k.brass, 8, 0, 0, 0) if False else None
    with b.at(x=x, y=y, z=z, rx=90): b.lathe([(0.052, 0.0), (0.045, 0.012), (0.018, 0.030), (0, 0.034)], k.brass, 8)
    b.sweep([(x + 0.045 * math.sin(t), z - 0.05 + 0.055 * math.cos(t)) for t in np.arange(8) * math.pi / 4], [(-0.008, 0.018), (0.008, 0.018)], y - 0.012, k.brass, closed=True)


def leaves(b, x0, x1, z0, z1, y, k, m=None, studs=True, planks=False):
    """Two door leaves of sheet iron or planks with rows of round nails, a middle strip and ring knockers."""
    m = m or k.doorc; c = (x0 + x1) / 2; b.quad((x0, y, z0), (c - 0.004, y, z0), (c - 0.004, y, z1), (x0, y, z1), m); b.quad((c + 0.004, y, z0), (x1, y, z0), (x1, y, z1), (c + 0.004, y, z1), m); b.box(c - 0.035, c + 0.035, y - 0.022, y, z0, z1, m, 'btu'); h = z1 - z0
    for a, e in ((x0, c - 0.035), (c + 0.035, x1)):
        for t0, t1 in ((0.04, 0.30), (0.36, 0.66), (0.72, 0.96)): H.panel(b, a + 0.06, e - 0.05, z0 + h * t0, z0 + h * t1, y, m, 0.035, 0.018)
        if studs:
            for t in (0.02, 0.33, 0.69, 0.98):
                n = 5
                for i in range(n): X = a + 0.05 + (e - a - 0.10) * i / (n - 1); Z = z0 + h * t; r = 0.014; b.face(((X - r, y - 0.001, Z), (X, y - 0.001, Z - r), (X, y - 0.014, Z)), k.iron); b.face(((X, y - 0.001, Z - r), (X + r, y - 0.001, Z), (X, y - 0.014, Z)), k.iron); b.face(((X + r, y - 0.001, Z), (X, y - 0.001, Z + r), (X, y - 0.014, Z)), k.iron); b.face(((X, y - 0.001, Z + r), (X - r, y - 0.001, Z), (X, y - 0.014, Z)), k.iron)
        knocker(b, (a + e) / 2 + (0.12 if a == x0 else -0.12), y - 0.004, z0 + h * 0.60, k)


def portal(b, x, z, w, h, y, k, fn=pointed_arch, rise=None, dw=1.15, dh=2.05, pat='vine', steps=2, ring=True, deep=0.45, m=None, lamp=True, fan='star', fw=0.17):
    """House entrance: deep arched niche with a carved band around it, inside a door under a flat arch of wedge stones and a carved panel in
    the head. (x, z) lower left corner of the niche. → hole"""
    rise = rise if rise is not None else (w / 2 if fn is arch_pts else w * 0.60); zs = z + h - rise; p = fn(x, x + w, zs, rise, 12); yi = y + deep; c = x + w / 2; d0, d1 = c - dw / 2, c + dw / 2; zl = z + dh
    b.face([(x, yi, z), (d0, yi, z), (d0, yi, zl), (d1, yi, zl), (d1, yi, z), (x + w, yi, z)] + [(q[0], yi, q[1]) for q in p[::-1]], k.wall)
    leaves(b, d0, d1, z, zl, yi + 0.14, k, m)
    for a, e in ((d0, 1), (d1, -1)): b.quad(*(((a, yi, z), (a, yi + 0.14, z), (a, yi + 0.14, zl), (a, yi, zl)) if e > 0 else ((a, yi + 0.14, z), (a, yi, z), (a, yi, zl), (a, yi + 0.14, zl))), k.smooth)
    n = 7; W = dw + 0.44; X0 = c - W / 2                                       # flat arch of wedge stones
    for i in range(n): a0, a1 = X0 + W * i / n, X0 + W * (i + 1) / n; t0, t1 = (a0 - c) * 0.22, (a1 - c) * 0.22; b.face(((max(a0, d0 - 0.22), yi - 0.02, zl), (min(a1, d1 + 0.22), yi - 0.02, zl), (a1 + t1, yi - 0.02, zl + 0.30), (a0 + t0, yi - 0.02, zl + 0.30)), k.trim, ((0, 0), (1, 0), (1, 1), (0, 1)))
    b.quad((X0, yi, zl), (X0 + W, yi, zl), (X0 + W, yi - 0.02, zl), (X0, yi - 0.02, zl), k.trim)
    r = min(0.34, (z + h - zl - 0.42) * 0.42)
    if r > 0.12: zc = zl + 0.36 + r * 1.02; round_win(b, c, zc, r, yi, k, fan)
    b.sweep([(d0, z), (d0, zl)], [(0, 0), (0, 0.03), (0.10, 0.03), (0.13, 0)], yi, k.trim); b.sweep([(d1, zl), (d1, z)], [(0, 0), (0, 0.03), (0.10, 0.03), (0.13, 0)], yi, k.trim)
    if ring: frame_arch(b, p, z, y, k, pat, fw, 0.05)
    b.slab(x - 0.10, x + w + 0.10, y - 0.10, yi + 0.16, z - 0.16, z, k.step, 0.02)
    for i in range(1, steps): b.slab(x - 0.18, x + w + 0.18, y - 0.10 - 0.32 * i, y - 0.05, z - 0.17 * (i + 1), z - 0.17 * i, k.step, 0.02)
    if lamp: lantern(b, x + w + 0.42, y, z + 2.35, k)
    return (x, x + w, z, z + h, rise, fn, deep)


def lantern(b, x, y, z, k, s=1.0, arm=True, glow=True, tint_='#ffb863'):
    """Iron lantern on a curled arm; glows a little in the evening."""
    m = BL.setdefault('lampglass', S.flat('lampglass', '#ffc46b', 0.3, 0.05, emit=1.5, dirt=0))
    if arm: b.tube([(x, y, z), (x, y - 0.12, z + 0.14), (x, y - 0.26, z + 0.16), (x, y - 0.32, z + 0.06)], 0.013, k.iron, 5); b.box(x - 0.03, x + 0.03, y - 0.012, y, z - 0.10, z + 0.12, k.iron, 'b')
    X, Y, Z = x, y - (0.32 if arm else 0), z + 0.05; b.lathe([(0.035 * s, -0.36 * s), (0.055 * s, -0.33 * s), (0.092 * s, -0.10 * s)], m if glow else k.white, 6, X, Y, Z); b.lathe([(0.115 * s, -0.10 * s), (0.115 * s, -0.08 * s), (0.05 * s, -0.01 * s), (0.015 * s, 0.0), (0.0, 0.03)], k.iron, 6, X, Y, Z); b.lathe([(0.0, -0.40 * s), (0.02 * s, -0.375 * s), (0.045 * s, -0.36 * s), (0.062 * s, -0.33 * s)], k.iron, 6, X, Y, Z)
    for i in range(6): t = math.pi / 3 * i; b.tube([(X + 0.058 * s * math.cos(t), Y + 0.058 * s * math.sin(t), Z - 0.33 * s), (X + 0.095 * s * math.cos(t), Y + 0.095 * s * math.sin(t), Z - 0.10 * s)], 0.006 * s, k.iron, 3)
    if glow: b.light(X, Y - 0.02, Z - 0.22 * s, tint_, 0.9, 0.05)


# ==================================================================================================== cornices, parapets, string courses
def string(b, x0, x1, y, z, k, pat=None, h=0.16, out=0.05, left=True, right=True):
    """String course: carved band between two mouldings. z: lower edge. → upper edge"""
    b.cornice(x0, x1, y, z, [(0, 0), (out, 0.03), (out, 0.06), (out * 0.5, 0.075)], k.trim, left, right); z += 0.075
    if pat: b.band(x0 - out * 0.5, x1 + out * 0.5, z, z + h, y - out * 0.5, k.carve(pat, h)); b.quad((x0 - out * 0.5, y + .02, z), (x0 - out * 0.5, y - out * 0.5, z), (x0 - out * 0.5, y - out * 0.5, z + h), (x0 - out * 0.5, y + .02, z + h), k.trim); z += h
    b.cornice(x0, x1, y, z, [(out * 0.5, 0), (out * 1.3, 0.03), (out * 1.6, 0.055), (out * 1.6, 0.09), (0, 0.12)], k.trim, left, right); return z + 0.12


def crown(b, x0, x1, y, z, k, pat='palm', h=0.24, out=0.24, teeth=True, left=True, right=True):
    """Main cornice: carved frieze, a row of little brackets, a heavy slab. z: lower edge. → upper edge"""
    z = string(b, x0, x1, y, z, k, None, 0, 0.03, left, right) - 0.10
    if pat: b.band(x0 - 0.02, x1 + 0.02, z, z + h, y - 0.02, k.carve(pat, h)); b.quad((x0 - .02, y + .02, z), (x0 - .02, y - .02, z), (x0 - .02, y - .02, z + h), (x0 - .02, y + .02, z + h), k.trim); z += h
    if teeth:
        n = max(3, int((x1 - x0) / 0.36))
        for i in range(n + 1): x = x0 + 0.05 + (x1 - x0 - 0.10) * i / n; b.prism([(y + .01, z + 0.17), (y - out * 0.82, z + 0.17), (y - out * 0.82, z + 0.10), (y - 0.04, z), (y + 0.01, z - 0.02)], x - 0.065, x + 0.065, k.trim, 'x')
        b.quad((x0, y - .015, z), (x1, y - .015, z), (x1, y - .015, z + 0.17), (x0, y - .015, z + 0.17), k.smooth); z += 0.17
    b.cornice(x0, x1, y, z, [(0, 0), (out * 0.9, 0.0), (out * 0.95, 0.03), (out * 0.95, 0.07), (out * 1.15, 0.11), (out * 1.2, 0.16), (0.05, 0.20)], k.trim, left, right); return z + 0.20


def lace(b, x0, x1, y, z, k, kind='clover', h=0.86, t=0.13, posts=2.6, back=False, m=None, finial=True):
    """Stone lace parapet: foot, pierced panels, coping, posts with rounded heads. Stands on z, front in the plane y."""
    m = m or k.smooth; b.box(x0, x1, y - 0.02, y + t + 0.02, z, z + 0.12, k.trim, 'ub'); L = x1 - x0; n = max(1, int(round(L / posts))); pw = 0.24; zt = z + h - 0.12; za = z + 0.12; hh = zt - za
    for i in range(n + 1):
        x = x0 + (L - pw) * i / n; b.slab(x, x + pw, y - 0.045, y + t + 0.045, z + 0.0, z + h + 0.04, k.trim, 0.02); b.lathe([(0.085, 0), (0.06, 0.03), (0.10, 0.10), (0.095, 0.16), (0.05, 0.22), (0.0, 0.25)], k.smooth, 8, x + pw / 2, y + t / 2, z + h + 0.03) if finial else None
        if i == n: break
        a, c = x + pw, x0 + (L - pw) * (i + 1) / n; q = {'clover': 1.0, 'star': 1.0, 'cross': 1.0, 'arch': 0.52, 'round': 0.98}[kind] * hh; cn = max(1, int(round((c - a) / q))); cw = (c - a) / cn
        for j in range(cn):
            u0 = a + cw * j; cx = u0 + cw / 2; cz = za + hh / 2; r = min(cw, hh) * 0.43; hole = clover_hole(cx, cz, r, 16) if kind == 'clover' else star_hole(cx, cz, r, 8, 0.74, math.pi / 8) if kind == 'star' else cross_hole(cx, cz, r) if kind == 'cross' else arch_hole(cx, za + 0.05, cw * 0.31, hh - 0.11) if kind == 'arch' else [(cx + r * math.cos(s_), cz + r * math.sin(s_)) for s_ in np.arange(12) * math.pi / 6]
            b.pierce(u0, u0 + cw, za, zt, y, hole, t, m, back)
            if kind == 'round':                                               # a small cross inside the ring
                for q0, q1 in (((cx - 0.028, cx + 0.028, cz - r, cz + r)), ((cx - r, cx + r, cz - 0.028, cz + 0.028))) if False else []: pass
    b.slab(x0 - 0.02, x1 + 0.02, y - 0.05, y + t + 0.05, zt, z + h, k.trim, 0.025, 'u' if not back else ''); return z + h


def wall_parapet(b, x0, x1, y, z, k, h=0.55, t=0.22, back=True):
    """Plain low roof wall with coping slabs."""
    b.box(x0, x1, y, y + t, z, z + h - 0.07, k.wall, 'ub' if not back else 'u'); n = max(1, int(round((x1 - x0) / 0.9)))
    for i in range(n): a = x0 + (x1 - x0) * i / n; b.slab(a + 0.004, a + (x1 - x0) / n - 0.004, y - 0.05, y + t + 0.05, z + h - 0.07, z + h, k.trim, 0.02, 'u')


def quoins(b, x, y, z0, z1, k, side=1, step_=0.29 * 2):
    """Long and short corner stones, slightly raised."""
    n = int((z1 - z0) / 0.36); h = (z1 - z0) / n
    for i in range(n): w = 0.46 if i % 2 else 0.28; a, c = (x, x + w) if side > 0 else (x - w, x); b.bevbox(a, c, y - 0.022, y, z0 + h * i + 0.006, z0 + h * (i + 1) - 0.006, k.trim, 0.012, 'bu')


def corbels(b, x0, x1, y, z, k, out=0.7, n=3, h=0.62, w=0.26):
    """Stepped, rounded brackets under a balcony (z: underside of the slab)."""
    for i in range(n):
        x = x0 + (x1 - x0) * i / max(1, n - 1)
        for j in range(3):
            o = out * (1 - j / 3) * 0.96; hh = h / 3; zt = z - hh * j; pts = [(y + .01, zt), (y - o, zt), (y - o, zt - hh * 0.40)] + [(y - o + (out / 3) * 0.96 * math.sin(t), zt - hh * 0.40 - hh * 0.60 * (1 - math.cos(t))) for t in (0.6, 1.1, 1.57)] + [(y + .01, zt - hh)]; b.prism(pts, x - w / 2, x + w / 2, k.trim, 'x')


# ==================================================================================================== what people put there
def tin_pot(b, x, y, z, k, seed=0, s=1.0, flower=0, color=None, n=20):
    """Olive-oil tin used as a flower pot."""
    m = paint(('#c9402f', '#2f7f63', '#e2b23a', '#3b78a8', '#d8d2c2')[seed % 5] if color is None else color, None, 0.35); w = 0.115 * s; h = 0.30 * s; b.bevbox(x - w, x + w, y - w, y + w, z, z + h, m, 0.008, 'ub'); b.box(x - w * 1.02, x + w * 1.02, y - w * 1.02, y + w, z + h - 0.02, z + h, k.tin, 'btu'); H.foliage(b, x, y, z + h + 0.13 * s, 0.20 * s, k, n, flower)


def clay_pot(b, x, y, z, k, s=1.0, flower=None, n=24):
    b.lathe([(0.0, 0.0), (0.095 * s, 0.0), (0.135 * s, 0.21 * s), (0.15 * s, 0.21 * s), (0.15 * s, 0.255 * s), (0.12 * s, 0.255 * s), (0.11 * s, 0.21 * s), (0, 0.21 * s)], k.clay, 9, x, y, z); H.foliage(b, x, y, z + 0.37 * s, 0.25 * s, k, int(n * s), flower)


def jar(b, x, y, z, k, h=1.0, n=14, handles=True, m=None, rx=0, rot=0):
    """Big storage jar with two ears and a wavy band."""
    m = m or k.clay; r = h * 0.33
    with b.at(x=x, y=y, z=z, rx=rx, rot=rot):
        b.lathe([(0, 0), (r * 0.42, 0), (r * 0.50, h * 0.03), (r * 0.88, h * 0.30), (r * 1.0, h * 0.52), (r * 0.95, h * 0.66), (r * 0.70, h * 0.80), (r * 0.46, h * 0.88), (r * 0.44, h * 0.93), (r * 0.56, h * 0.97), (r * 0.56, h), (r * 0.42, h), (r * 0.36, h * 0.93), (0, h * 0.90)], m, n)
        for t in (0.60, 0.665): b.lathe([(r * 0.985, h * t - h * 0.012), (r * 1.03, h * t), (r * 0.965, h * t + h * 0.012)], m, n)
        if handles:
            for sd in (-1, 1): b.tube([(sd * r * 0.92, 0, h * 0.68), (sd * r * 1.12, 0, h * 0.76), (sd * r * 0.95, 0, h * 0.86), (sd * r * 0.52, 0, h * 0.90)], h * 0.026, m, 5)


def kilim_art(seed, w=96, h=168):
    """Woven rug of our own drawing: borders, rows of stepped diamonds, hooks and combs. → linear RGBA"""
    r = np.random.default_rng(seed); sets = (('#8f2d22', '#1f2f4a', '#d9b36a', '#efe3c8', '#3f6b52'), ('#233f5f', '#a63a2a', '#e6c88c', '#f1e8d4', '#7a4d2c'), ('#b5532d', '#3a2620', '#e9cf9a', '#f3ead6', '#2f6470'), ('#5a2230', '#c98a35', '#efe0bf', '#27424a', '#a8472f'), ('#2f5a4c', '#b8402f', '#ecd9ac', '#1f2a33', '#d69a45')); P = np.array([lin(c) for c in sets[seed % len(sets)]]); x = np.abs(np.arange(w) - (w - 1) / 2); y = np.arange(h); X, Y = np.meshgrid(x, y); a = np.zeros((h, w), int); bx = w / 2 - X - 0.5; by = np.minimum(Y, h - 1 - Y); e = np.minimum(bx, by); n = 3 + seed % 2; ph = (h - 36) / n; yy = (Y - 18) % ph - ph / 2; q = lambda v, s_: np.floor(v / s_) * s_
    d = q(X, 3) / (w * 0.36) + q(np.abs(yy), 3) / (ph * 0.46); a = np.where(d < 1, 1, a); a = np.where(d < 0.80, 3, a); a = np.where(d < 0.66, 4 if seed % 2 else 2, a); a = np.where(d < 0.40, 1, a); a = np.where(d < 0.20, 3, a); hook = (d >= 1) & (d < 1.16) & (np.floor(X / 3) % 2 == 0); a = np.where(hook, 2, a); c = (np.abs(X - w * 0.36) < 4) & (np.abs(np.abs(yy) - ph / 2) < 7) & (q(np.abs(X - w * 0.36), 2) + q(np.abs(np.abs(yy) - ph / 2), 2) < 7); a = np.where(c, 2, a)
    zig = np.abs((Y + X * 0) % 12 - 6) + 6; side = bx < 13; a = np.where(side, 1, a); a = np.where(side & (np.abs(bx - zig * 0.8) < 1.6), 3, a); end = by < 15; a = np.where(end, 2, a); a = np.where(end & (by > 2) & (by < 6), 0, a); a = np.where(end & (by >= 8) & (by < 12) & (np.floor(X / 4) % 2 == 0), 4, a); a = np.where((e >= 13) & (e < 15) & ~end, 2, a); a = np.where(bx < 2, 0, a); im = P[a] * (0.88 + 0.20 * r.random((h, 1, 1))) * (0.94 + 0.12 * r.random((h, w, 1))); return np.dstack([im, np.ones((h, w))]).astype(np.float32)


KL = {}
def kilim(seed):
    if seed not in KL: KL[seed] = S.printed(f'kilim{seed}', kilim_art(seed), 0.12, 0.9, lod=1.0); KL[seed].spec = 0.05; KL[seed].avg = kilim_art(seed)[..., :3].reshape(-1, 3).mean(0)
    return KL[seed]


def hang_rug(b, x0, x1, y, z, k, seed=0, drop=1.3, over=0.35, thick=0.06, n=6, sway=0.0, fringe=True):
    """Rug laid over a rail or wall at height z (rail centre y): long side to the street, short side behind."""
    m = kilim(seed); w = x1 - x0; r = np.random.default_rng(seed); ph = r.uniform(0, 6)

    def f(u, v):
        s_ = (1 - v) * (drop + over + 0.20) - over; bulge = 0.028 * math.sin(u * 7 + ph) * np.clip(s_ / drop, 0, 1)
        if s_ < 0: return (x0 + w * u, y + thick + 0.02, z + s_)
        if s_ < 0.20: t = s_ / 0.20 * math.pi; return (x0 + w * u, y + math.cos(t) * thick, z + math.sin(t) * 0.05)
        return (x0 + w * u + 0.015 * math.sin(s_ * 3), y - thick - 0.012 + bulge, z - (s_ - 0.20))
    with b.moving(wind=(lambda p: sway * np.clip((z - p[2]) / drop, 0, 1)) if sway else 0.0):
        b.sheet(f, n, 12, m)
        if fringe:
            for i in range(int(w / 0.05)): a = x0 + 0.02 + 0.05 * i; yb = f((a - x0) / w, 0.0)[1]; b.quad((a, yb, z - drop - 0.07), (a + 0.022, yb, z - drop - 0.07), (a + 0.024, yb, z - drop + 0.004), (a - 0.002, yb, z - drop + 0.004), k.rope)


GRAPE = [S.flat('grape_a', '#5a2f55', 0.35, 0.25, dirt=0), S.flat('grape_b', '#8fa04a', 0.35, 0.2, dirt=0)]
VLEAF = [S.leaf('vine_a', '#5a7d2c', '#a3b84a', 4), S.leaf('vine_b', '#6f8a30', '#c2b04a', 5, dead=0.12)]


def vine_leaf(b, c, d, size, m):
    """Five-cornered leaf lying at c, tip towards d, face to the camera."""
    d = np.asarray(d, float); d /= np.linalg.norm(d) + 1e-9; n = np.array([-0.15 + 0.5 * (b.r.random() - 0.5), -0.75, 0.45 + 0.5 * (b.r.random() - 0.5)]); n = n - d * (n @ d); n /= np.linalg.norm(n) + 1e-9; u = np.cross(d, n); c = np.asarray(c, float); p = [c, c + (u * 0.58 + d * 0.28) * size, c + (u * 0.30 + d * 0.72) * size + n * 0.02, c + d * size - n * 0.015, c + (-u * 0.30 + d * 0.72) * size + n * 0.02, c + (-u * 0.58 + d * 0.28) * size]; b.face(p[::-1] if np.cross(p[1] - p[0], p[3] - p[0]) @ n < 0 else p, m, [(0.5, 0), (1, 0.3), (0.8, 0.7), (0.5, 1), (0.2, 0.7), (0, 0.3)][::-1] if np.cross(p[1] - p[0], p[3] - p[0]) @ n < 0 else [(0.5, 0), (1, 0.3), (0.8, 0.7), (0.5, 1), (0.2, 0.7), (0, 0.3)])


def vine(b, pts, k, n=40, spread_=0.25, size=0.17, grapes=0, r0=0.03, seed=0, wind=0.25, hang=0.5, stem=True):
    """Grapevine along a line: twisted stem, leaves around it, hanging bunches."""
    r = np.random.default_rng(seed); P = np.array(pts, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); at = lambda t: np.array([np.interp(t * L[-1], L, P[:, i]) for i in range(3)])
    if stem: b.tube([at(t) + r.normal(0, 0.012, 3) for t in np.linspace(0, 1, max(4, len(pts) * 2))], [r0 * (1 - 0.6 * t) for t in np.linspace(0, 1, max(4, len(pts) * 2))], k.pole, 5)
    with b.moving(wind=wind):
        for i in range(n): c = at(r.random() ** 0.8) + r.normal(0, spread_, 3) * np.array([1, 0.55, 0.8]) + np.array([0, -0.06, 0]); vine_leaf(b, c, (r.normal(0, 0.7), -0.4 - 0.5 * r.random(), -hang - 0.6 * r.random()), size * (0.7 + 0.6 * r.random()), VLEAF[int(r.random() < 0.35)])
        for i in range(grapes): c = at(0.35 + 0.65 * r.random()) + np.array([r.normal(0, spread_ * 0.6), -0.12 - 0.1 * r.random(), -0.10 - 0.18 * r.random()]); bunch(b, c, 0.85 + 0.4 * r.random(), GRAPE[int(r.random() < 0.4)], r)


def bunch(b, c, s, m, r):
    """Bunch of grapes from a few round lumps."""
    for z, w, n in ((0, 0.055, 5), (-0.075, 0.045, 5), (-0.14, 0.028, 4)): b.lathe([(0, -0.045 * s), (w * s, -0.025 * s), (w * 1.12 * s, 0.008 * s), (w * 0.6 * s, 0.042 * s), (0, 0.05 * s)], m, n, c[0] + r.normal(0, 0.006), c[1], c[2] + z * s)


def pigeon(b, x, y, z, rot=0, s=1.0, white=True, seed=0):
    """Dove sitting: body, head, tail; about 25 cm long. Looks along +x before turning."""
    m = BL.setdefault('dove_w', S.flat('dove_w', '#efece6', 0.7, 0.05, dirt=0.1)) if white else BL.setdefault('dove_g', S.flat('dove_g', '#8d95a3', 0.6, 0.12, dirt=0.1)); q = BL.setdefault('dove_t', S.flat('dove_t', '#5a6070', 0.6, dirt=0)) if not white else m; o = BL.setdefault('dove_b', S.flat('dove_b', '#d98a6a', 0.6, dirt=0))
    with b.at(x=x, y=y, z=z, rot=rot, scale=s):
        sid = b._sid(); R = [(-0.115, 0.098, 0.018), (-0.06, 0.092, 0.050), (0.01, 0.095, 0.062), (0.065, 0.118, 0.046), (0.088, 0.158, 0.026)]; n = 7; rings = [[(cx + (0 if i else 0), r * math.cos(2 * math.pi * j / n), cz + r * 1.05 * math.sin(2 * math.pi * j / n)) for j in range(n)] for i, (cx, cz, r) in enumerate(R)]
        for i in range(len(rings) - 1):
            for j in range(n): e = (j + 1) % n; b.quad(rings[i][j], rings[i][e], rings[i + 1][e], rings[i + 1][j], m, smooth=sid)
        b.lathe([(0, -0.03), (0.026, -0.018), (0.031, 0.004), (0.022, 0.025), (0, 0.032)], m, 7, 0.098, 0, 0.178); b.face(((0.124, -0.008, 0.178), (0.150, 0, 0.170), (0.124, 0.008, 0.178)), o); b.face(((0.124, 0.008, 0.172), (0.150, 0, 0.169), (0.124, -0.008, 0.172)), o); b.box(-0.225, -0.10, -0.028, 0.028, 0.086, 0.096, q)
        for sd in (-1, 1): p = [(-0.15, sd * 0.040, 0.100), (0.02, sd * 0.066, 0.075), (0.055, sd * 0.052, 0.115), (-0.02, sd * 0.060, 0.135)]; b.face(p if sd < 0 else p[::-1], q); b.box(0.008, 0.016, sd * 0.02 - 0.004, sd * 0.02 + 0.004, 0, 0.045, o, 'tu')


def dish_tv(b, x, y, z, k, r=0.40, az=-35): H.dish(b, x, y, z, k, r, az)


def tank(b, x, y, z, k, blue=False):
    """Water tank on an iron stand, as on every flat roof in the south."""
    m = BL.setdefault('tank_b', S.flat('tank_b', '#3d7fb5', 0.45)) if blue else BL.setdefault('tank_w', S.flat('tank_w', '#dcdcd6', 0.45, dirt=0.4))
    for a in (-0.42, 0.42):
        for c in (-0.3, 0.3): b.box(x + a - 0.02, x + a + 0.02, y + c - 0.02, y + c + 0.02, z, z + 0.55, k.iron, 'tu')
    b.box(x - 0.50, x + 0.50, y - 0.34, y + 0.34, z + 0.52, z + 0.56, k.iron); b.lathe([(0, 0), (0.44, 0.0), (0.46, 0.04), (0.44, 0.10), (0.46, 0.30), (0.44, 0.36), (0.46, 0.58), (0.44, 0.66), (0.40, 0.72), (0.18, 0.78), (0.16, 0.83), (0, 0.84)], m, 12, x, y, z + 0.56)


def roof_bed(b, x, y, z, k, seed=0, w=1.9, d=1.35, rot=0):
    """The high wooden bed on which people sleep under the stars in summer: posts, low railing, mattress, quilt, cushions."""
    with b.at(x=x, y=y, z=z, rot=rot):
        for a in (-w / 2, w / 2 - 0.07):
            for c in (-d / 2, d / 2 - 0.07): b.box(a, a + 0.07, c, c + 0.07, 0, 0.95, k.beam, 'u'); b.lathe([(0.03, 0), (0.05, 0.03), (0.03, 0.08), (0, 0.09)], k.beam, 6, a + 0.035, c + 0.035, 0.95)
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
    if color not in GLOW: GLOW[color] = S.flat('gl' + color.lstrip('#'), color, 0.25, 0.10, emit=1.1, dirt=0, spec=0.6)
    return GLOW[color]


def hang_lamp(b, x, y, z, k, color='#ffb14a', s=1.0, drop=0.5, power=1.2, n=8, metal_=None):
    """Lantern on a chain (z: hook): copper cap and foot, a belly of coloured glass between ribs, a tassel."""
    m = metal_ or k.copper; g = lamp_glass(color); b.tube([(x, y, z), (x, y, z - drop)], 0.006, k.iron, 3); Z = z - drop; r = 0.115 * s; b.lathe([(0.0, 0.0), (0.02 * s, -0.01 * s), (0.03 * s, -0.05 * s), (r * 0.62, -0.09 * s)][::-1], m, n, x, y, Z); prof = [(r * 0.45, -0.34 * s), (r * 0.85, -0.28 * s), (r * 1.0, -0.20 * s), (r * 0.88, -0.13 * s), (r * 0.62, -0.09 * s)]; b.lathe(prof, g, n, x, y, Z); b.lathe([(0, -0.42 * s), (0.012 * s, -0.40 * s), (0.02 * s, -0.37 * s), (r * 0.48, -0.345 * s), (r * 0.48, -0.33 * s)], m, n, x, y, Z)
    for i in range(n): t = 2 * math.pi * i / n; b.tube([(x + q * 1.02 * math.cos(t), y + q * 1.02 * math.sin(t), Z + h) for q, h in prof], 0.005 * s, m, 3)
    if power: b.light(x, y, Z - 0.22 * s, color, power, 0.06)


def laundry(b, p, q, k, seed=0, wind=0.35):
    zt = max(p[2], q[2])
    with b.moving(wind=lambda c: wind * np.clip((zt - c[2] - 0.1) / 0.9, 0, 1)): H.laundry(b, p, q, k, seed)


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
    b.face([(p[0], y0, p[1]) for p in q], w)


def rail_iron(b, P, k, h=0.92, step_=0.24, knob=True):
    """Iron railing along points P (foot line), with one twisted bar per step."""
    P = np.asarray(P, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); n = max(1, int(round(L[-1] / step_))); at = lambda t: np.array([np.interp(t, L, P[:, i]) for i in range(3)]); up = np.array([0, 0, 1.0])
    for i in range(n + 1): p = at(L[-1] * i / n); b.tube([p, p + up * h], 0.011 if i % 4 else 0.017, k.iron, 4)
    for t, r in ((h, 0.021), (h * 0.80, 0.010), (0.10, 0.010)): b.tube([p + up * t for p in P], r, k.iron, 5)
    if knob:
        for p in (P[0], P[-1]): b.lathe([(0.02, 0), (0.04, 0.03), (0.03, 0.065), (0, 0.075)], k.brass, 7, p[0], p[1], p[2] + h)


# ==================================================================================================== houses
def left(b, x, y1): return b.at(x=x, y=y1, rot=-90)


def left_windows(b, x, y1, y0, holes, k, y=0, ring=True):
    """Windows of the left wall. holes as in block(): x from the street corner to the back, arch function in place 5."""
    D = y1 - y0
    with left(b, x, y1):
        for q in holes:
            a, c = D - q[1], D - q[0]; rise = q[4] if len(q) > 4 else 0; fn = q[5] if len(q) > 5 else arch_pts; lights(b, a, c, q[2], q[3] - rise, 0.20, k, rise, fn)
            if rise and ring: b.vouss(fn(a, c, q[3] - rise, rise), 0.20, 0, 0.02, k.trim, n=5)
            b.slab(a - 0.08, c + 0.08, -0.07, 0.02, q[2] - 0.08, q[2], k.trim, 0.015)


def house_twin(lit=0.25):
    """Two storeys: carved portal and barred windows below, two twin windows on slender columns above, palmette frieze, stone lace on the roof."""
    b = MB('house_twin', 21); k = K(21, 'honey', '#2f6d8a', lit=lit); w, g, h = 6.6, 4.0, 8.35; D = 6.5; hs = []
    hs.append(portal(b, 4.15, 0.32, 1.75, 3.15, 0, k, pat='vine')); hs.append(arched(b, 0.85, 1.35, 0.85, 1.45, 0, k)); hs.append(arched(b, 2.45, 1.35, 0.85, 1.45, 0, k))
    zz = string(b, 0, w, 0, g - 0.20, k, 'zig', 0.17)
    for x in (0.72, 3.88): hs.append(twin(b, x, zz + 0.52, 2.0, 2.15, 0, k))
    zt = crown(b, 0, w, 0, h - 0.72, k); lh = [(1.2, 2.0, 5.2, 6.75, 0.5, pointed_arch), (4.0, 4.8, 5.2, 6.75, 0.5, pointed_arch)]; left_windows(b, 0, D, 0, lh, k)
    block(b, 0, w, 0, D, BASE, h, k, hs, lh); b.box(-0.03, w + 0.03, -0.06, 0, BASE, 0.32, k.big, 'b'); lace(b, 0, w, 0.03, zt - 0.02, k, 'clover'); tank(b, 1.5, 3.4, h, k); laundry(b, (2.6, 2.2, h + 1.9), (6.2, 2.4, h + 1.9), k, 3)
    for x in (2.6, 6.2): b.tube([(x, 2.3, h), (x, 2.3, h + 1.95)], 0.025, k.pole, 5)
    tin_pot(b, 3.85, -0.16, 0.0, k, 0, 1.15, 0); tin_pot(b, 3.52, -0.18, 0.0, k, 2, 0.9, 1); b.extras = dict(kind='house', door=5.0, floors=2); return b


def house_stair(lit=0.3):
    """An outside stair climbs along the front to the carved door of the upper floor; a dark arched store below the landing, flower tins on the steps."""
    b = MB('house_stair', 22); k = K(22, 'honey', '#3f7a5a', lit=lit); w, h, D = 7.8, 8.0, 6.5; hs = []; ys = -1.25; zl = 3.36; x0, x1, x2 = 0.25, 4.45, 6.55; n = 18
    stairs(b, x0, x1, ys, 0.02, 0, zl, n, k, 'right', ground=BASE)
    hole = (x1 + 0.38, x2 - 0.38, 0.06, 2.55, 0.55, pointed_arch, 1.1); b.awall(x1, x2, BASE, zl - 0.14, ys, [hole], k.wall, 1.1, k.smooth); b.vouss(pointed_arch(hole[0], hole[1], 2.0, 0.55), 0.24, ys, 0.02, k.trim, key=0.03); b.slab(x1 - 0.06, x2 + 0.08, ys - 0.08, 0.02, zl - 0.15, zl, k.step, 0.02)
    with b.at(x=x2, y=ys, rot=90): b.awall(0, -ys, BASE, zl - 0.14, 0, [], k.side)
    with b.at(y=-0.14): shutter_leaf(b, hole[0], hole[1], 0.06, 2.0, 0, k.shut, pointed_arch(hole[0], hole[1], 2.0, 0.55))
    rail_iron(b, [(x0 + 0.12, ys + 0.07, 0.19), (x1, ys + 0.07, zl), (x2 - 0.03, ys + 0.07, zl)], k); rail_iron(b, [(x2 - 0.03, ys + 0.07, zl), (x2 - 0.03, -0.05, zl)], k, knob=False)
    hs.append(portal(b, 4.75, zl + 0.02, 1.45, 2.95, 0, k, fn=arch_pts, dw=1.0, dh=1.95, pat='rope', steps=0, deep=0.30, lamp=False, fw=0.12, fan='rosette')); lantern(b, 6.62, 0, zl + 2.3, k)
    hs.append(twin(b, 1.05, 4.42, 1.85, 2.0, 0, k, fn=arch_pts, frame='palm', fw=0.22)); hs.append(arched(b, 6.85, 1.25, 0.62, 1.15, 0, k, arch_pts))
    zz = string(b, 0, w, 0, 7.02, k, 'braid', 0.20); zt = crown(b, 0, w, 0, h - 0.40, k, None, 0, 0.22)
    lh = [(1.6, 2.5, 4.6, 6.2, 0.45, arch_pts), (4.2, 5.1, 4.6, 6.2, 0.45, arch_pts)]; left_windows(b, 0, D, 0, lh, k); block(b, 0, w, 0, D, BASE, h, k, hs, lh); wall_parapet(b, 0, w, 0.02, zt - 0.01, k, 0.42)
    for i, (t, c, f) in enumerate(((2, 0, 0), (5, 1, 1), (8, 3, 0), (11, 2, 3), (14, 4, 0))): tin_pot(b, x0 + (x1 - x0) * (t + .5) / n, -0.16, zl * (t + 1) / n, k, c, 1.0, f)
    clay_pot(b, 6.25, -0.22, zl, k, 1.15, 1); clay_pot(b, 4.68, -0.20, zl, k, 0.9, 0); jar(b, 7.25, -0.42, 0, k, 1.0)
    vine(b, [(7.62, -0.10, 0), (7.60, -0.08, 2.0), (7.45, -0.10, 3.7), (7.3, -0.12, 5.3), (6.6, -0.12, 6.45), (5.2, -0.12, 6.75), (3.9, -0.12, 6.75)], k, 95, 0.24, 0.20, 7, 0.045, 5); del zz
    laundry(b, (1.2, 2.6, h + 2.2), (5.6, 2.8, h + 2.2), k, 8); [b.tube([(x, 2.7, h), (x, 2.7, h + 2.25)], 0.025, k.pole, 5) for x in (1.2, 5.6)]; dish_tv(b, 6.9, 1.6, h, k); b.extras = dict(kind='house', door=5.5, floors=2); return b


BUILD = {'house_twin': house_twin, 'house_stair': house_stair}
SETS = {}
MODELS = {**BUILD}


# ==================================================================================================== command line
def weight(d): return np.array([getattr(x, 'dens', 1.0) for x in d.mats])[d.mat]


def save_cache(folder, ms):
    """Finished bakes as small files (without their materials)."""
    os.makedirs(folder, exist_ok=True)
    for m in ms: q = {n: getattr(m, n, None) for n in ('name', 'V', 'tri', 'uvt', 'at', 'rgba', 'cut', 'dens', 'extras', 'anim')}; q['box'] = getattr(m, 'box', (m.V.min(0), m.V.max(0))); q['atlas'] = getattr(m, 'atlas', m.name); pickle.dump(q, open(os.path.join(folder, m.name + '.pkl'), 'wb'), 4)


def main():
    a = argparse.ArgumentParser(); a.add_argument('names', nargs='*'); a.add_argument('--size', type=int, default=1024); a.add_argument('--draft', action='store_true'); a.add_argument('--sheet'); a.add_argument('--cache'); a.add_argument('--pack', action='store_true'); a.add_argument('--tint', default='#ffffff'); a.add_argument('--out', default=os.path.join(ROOT, 'assets/models/kit_mardin.glb')); q = a.parse_args(); done = []
    for n in q.names:
        t = time.time(); m = MODELS[n]().mesh(); print(n, 'modelled', len(m.tri), 'tris', round(time.time() - t, 1), 's', flush=True); r = bake(m, LOOK, 512 if q.draft else q.size, n_sun=6 if q.draft else 12, n_sky=8 if q.draft else 24, weight=weight); done.append(r)
        if q.sheet: show([r], os.path.join(q.sheet, n + '.png'), places=[(0, 0, 0, 0, False, lin(q.tint) ** (1 / 2.2))], bg='#c9d3dc')
    if q.cache: save_cache(q.cache, done)


if __name__ == '__main__': main()
