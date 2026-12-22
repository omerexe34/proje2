"""Sky and far scenery of the trail "Erciyes": a deep blue winter sky, the volcano above a sea of clouds, and nearer rocky ridges.

    PY=<python with numpy, scipy, pillow>;  $PY tools/sky/erciyes.py [sky] [massif] [ridge]      (nothing = all; about 2 minutes)

Everything is computed: mountains are height fields (ridged noise, then rain erosion with moving droplets) seen in true
perspective by marching along every picture column, with sun, cast shadows, sky light, snow cover by slope and haze.
Axes: X = right, S = into the picture (-Z in the game), H = up. Sun: azimuth 62 deg (from the right, behind), elevation 31 deg.
  assets/sky/erciyes.webp               equirectangular, azimuth -100..100, elevation -10..80
  assets/backdrop/erciyes_massif.webp   panorama strip (cylinder), azimuth -45..85, elevation -13..+13, alpha = skyline
  assets/backdrop/erciyes_ridge.webp    tileable ridge with alpha
"""
import os, sys, time
import numpy as np
from scipy import ndimage as nd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.environ.get('SKY_OUT', ROOT)                       # another folder for trials
SCALE = float(os.environ.get('SKY_SCALE', '1'))             # smaller pictures for trials
SUN_AZ, SUN_EL = np.radians(62), np.radians(31)
SUN = np.array([np.sin(SUN_AZ) * np.cos(SUN_EL), np.cos(SUN_AZ) * np.cos(SUN_EL), np.sin(SUN_EL)], np.float32)     # X, S, H
f32 = np.float32


def smooth(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    t = np.asarray(t)[..., None] if np.ndim(a) == np.ndim(t) + 1 or (np.ndim(a) == 1 and np.ndim(t) > 0) else t
    return a + (np.asarray(b) - a) * t


def lin(c):
    c = np.array([int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)], f32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(f32)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


# ------------------------------------------------------------------------------------------------------------- noise
def _h(i, j, seed):
    n = (i.astype(np.int64) * 374761393 + j.astype(np.int64) * 668265263 + seed * 1274126177) & 0xffffffff
    n = ((n ^ (n >> 13)) * 1274126177) & 0xffffffff
    return n ^ (n >> 16)


def gnoise(x, y, seed=0, per=None):
    """Gradient noise, about -1..1. per: period along x in cells (tileable)."""
    i, j = np.floor(x), np.floor(y)
    fx, fy = (x - i).astype(f32), (y - j).astype(f32)
    i, j = i.astype(np.int64), j.astype(np.int64)
    u, v = fx * fx * fx * (fx * (fx * 6 - 15) + 10), fy * fy * fy * (fy * (fy * 6 - 15) + 10)

    def g(a, b, dx, dy):
        q = np.mod(i + a, per) if per else i + a
        k = _h(q, j + b, seed).astype(np.float64) * (2 * np.pi / 4294967296)
        return (np.cos(k) * dx + np.sin(k) * dy).astype(f32)
    a = g(0, 0, fx, fy) * (1 - u) + g(1, 0, fx - 1, fy) * u
    b = g(0, 1, fx, fy - 1) * (1 - u) + g(1, 1, fx - 1, fy - 1) * u
    return (a * (1 - v) + b * v) * 1.5


def fbm(x, y, octv=5, seed=0, gain=0.5, per=None):
    s, a, n = 0, 1.0, 0
    for o in range(octv):
        s = s + a * gnoise(x, y + o * 17.3, seed + o, per); n += a; a *= gain; x = x * 2; y = y * 2; per = per * 2 if per else None
    return s / n


def ridged(x, y, octv=7, seed=0, gain=0.5, per=None, sharp=2.0):
    """Musgrave's ridged multifractal: crests with side ridges."""
    s, a, w, n = 0, 1.0, 1.0, 0
    for o in range(octv):
        r = np.maximum(0, 1 - np.abs(gnoise(x, y + o * 11.1, seed + o, per))) ** sharp
        s = s + a * r * w; n += a; w = np.clip(r * 1.6, 0, 1); a *= gain; x = x * 2; y = y * 2; per = per * 2 if per else None
    return s / n


def cells(x, y, seed=0, per=None):
    """Distance to the nearest random point (Worley F1)."""
    i, j = np.floor(x), np.floor(y); best = np.full(x.shape, 9, f32)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            qi = (np.mod(i + a, per) if per else i + a).astype(np.int64); q = _h(qi, (j + b).astype(np.int64), seed)
            px, py = (q & 0xffff) / 65535.0, (q >> 16) / 65535.0
            best = np.minimum(best, np.hypot(i + a + px - x, j + b + py - y).astype(f32))
    return best


# --------------------------------------------------------------------------------------------------------- landscape
def erode(H, n=50000, rounds=10, steps=70, seed=3, cap=6.0, wrap=False, cell=1.0):
    """Rain: droplets run downhill, cut gullies and drop what they carry. H in metres, cell = metres per cell."""
    r = np.random.default_rng(seed); h, w = H.shape; H = (H / cell).astype(np.float64)
    for q in range(rounds):
        x, y = r.uniform(1, w - 2, n), r.uniform(1, h - 2, n); dx = np.zeros(n); dy = np.zeros(n); sp = np.ones(n); wa = np.ones(n); sed = np.zeros(n)
        for s in range(steps):
            ix, iy = x.astype(int), y.astype(int); fx, fy = x - ix, y - iy; ix1 = (ix + 1) % w if wrap else ix + 1; k = iy * w; A, B, C, D = H.ravel()[k + ix], H.ravel()[k + ix1], H.ravel()[k + w + ix], H.ravel()[k + w + ix1]
            gx, gy = (B - A) * (1 - fy) + (D - C) * fy, (C - A) * (1 - fx) + (D - B) * fx; h0 = A * (1 - fx) * (1 - fy) + B * fx * (1 - fy) + C * (1 - fx) * fy + D * fx * fy
            dx = dx * 0.35 - gx * 0.65; dy = dy * 0.35 - gy * 0.65; L = np.hypot(dx, dy) + 1e-9; dx /= L; dy /= L; X, Y = x + dx, y + dy
            if wrap: X = np.mod(X, w - 1e-6)
            ok = (X > 1) & (X < w - 2) & (Y > 1) & (Y < h - 2) if not wrap else (Y > 1) & (Y < h - 2); X = np.clip(X, 0, w - 1.001); Y = np.clip(Y, 1, h - 2.001)
            jx, jy = X.astype(int), Y.astype(int); gx, gy = X - jx, Y - jy; jx1 = (jx + 1) % w if wrap else np.minimum(jx + 1, w - 1); m = jy * w; F = H.ravel(); h1 = F[m + jx] * (1 - gx) * (1 - gy) + F[m + jx1] * gx * (1 - gy) + F[m + w + jx] * (1 - gx) * gy + F[m + w + jx1] * gx * gy
            dh = h1 - h0; c = np.maximum(-dh, 0.01) * sp * wa * cap; up = dh > 0
            dep = np.where(up, np.minimum(dh, sed), np.maximum(0, (sed - c) * 0.30)); ero = np.where((~up) & (sed < c), np.minimum((c - sed) * 0.30, -dh), 0); d = (dep - ero) * ok; sed -= d
            np.add.at(F, np.concatenate([k + ix, k + ix1, k + w + ix, k + w + ix1]), np.concatenate([d * (1 - fx) * (1 - fy), d * fx * (1 - fy), d * (1 - fx) * fy, d * fx * fy]))
            sp = np.sqrt(np.maximum(0.05, sp * sp - dh * 4)); wa *= 0.98; x = np.where(ok, X, r.uniform(1, w - 2, n)); y = np.where(ok, Y, r.uniform(1, h - 2, n)); sed = np.where(ok, sed, 0); wa = np.where(ok, wa, 1); sp = np.where(ok, sp, 1)
        H = H.reshape(h, w)
    return (H * cell).astype(f32)


def cast(H, cell, steps=90, soft=0.05, wrap=False):
    """Share of sunlight reaching every point (soft edged)."""
    h, w = H.shape; t = SUN[2] / np.hypot(SUN[0], SUN[1]); ux, uy = SUN[0] / np.hypot(SUN[0], SUN[1]), SUN[1] / np.hypot(SUN[0], SUN[1]); out = np.ones_like(H); hm = H.max(); yy, xx = np.mgrid[0:h, 0:w].astype(f32); d = 1.5
    for _ in range(steps):
        if d * cell * t > hm - H.min(): break
        q = nd.map_coordinates(H, [yy + uy * d, xx + ux * d], order=1, mode='grid-wrap' if wrap else 'nearest'); out = np.minimum(out, smooth(soft, -soft, (q - H) / (d * cell) - t)); d *= 1.06; d += 0.4
    return out


def normals(H, cell, wrap=False):
    gx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) / (2 * cell) if wrap else np.gradient(H, cell, axis=1); gy = np.gradient(H, cell, axis=0); l = np.sqrt(gx * gx + gy * gy + 1); return -gx / l, -gy / l, 1 / l


class View:
    """Picture of height fields. Every column looks along (dx, ds); ty = height / distance per row, top to bottom."""
    def __init__(self, dx, ds, ty):
        self.dx, self.ds, self.ty = dx.astype(f32), ds.astype(f32), ty.astype(f32); self.W, self.H = len(dx), len(ty)

    def march(self, height, r0, r1, n=1300):
        """height(X, S, r) in metres above the eye. Returns the distance r per pixel (inf = nothing hit)."""
        r = np.geomspace(r0, r1, n).astype(f32); D = np.full((self.H, self.W), np.inf, f32); step = 256
        for c0 in range(0, self.W, step):
            dx, ds = self.dx[c0:c0 + step], self.ds[c0:c0 + step]; R = np.repeat(r[:, None], len(dx), 1); e = height(R * dx, R * ds, R) / R; run = np.maximum.accumulate(e, 0)
            for c in range(len(dx)):
                k = np.searchsorted(run[:, c], self.ty); ok = k < n; k0 = np.clip(k - 1, 0, n - 1); k1 = np.minimum(k, n - 1); t = np.clip((self.ty - e[k0, c]) / np.maximum(e[k1, c] - e[k0, c], 1e-6), 0, 1); D[ok, c0 + c] = (r[k0] + (r[k1] - r[k0]) * t)[ok]
        return D


def sample(M, X, S, x0, s0, cell, wrap=False):
    return nd.map_coordinates(M, [(S - s0) / cell, (X - x0) / cell], order=1, mode='grid-wrap' if wrap else 'nearest')


# ------------------------------------------------------------------------------------------------------------- colours
SKY_TOP, SKY_MID, SKY_LOW, HAZE = lin('#0d3a86'), lin('#1f63bd'), lin('#6fadea'), lin('#cfe3f6')
SNOW_SUN, SNOW_SHADE = np.array([1.02, 0.965, 0.89], f32), np.array([0.235, 0.355, 0.62], f32)
ROCK_SUN, ROCK_SHADE = np.array([0.215, 0.175, 0.155], f32), np.array([0.050, 0.060, 0.098], f32)


def skycol(az, el):
    """Clear sky (radians). High-altitude winter blue: deep already a few degrees above the haze."""
    e = np.degrees(el); c = np.empty(np.broadcast(az, el).shape + (3,), f32)
    c[:] = HAZE; c = mix(c, SKY_LOW, smooth(-1.0, 4.0, e)); c = mix(c, SKY_MID, smooth(1.5, 13, e)); c = mix(c, SKY_TOP, smooth(9, 48, e))
    cs = np.sin(el) * SUN[2] + np.cos(el) * np.cos(SUN_EL) * np.cos(az - SUN_AZ); g = np.degrees(np.arccos(np.clip(cs, -1, 1)))
    glow = 0.55 * np.exp(-g / 9.0) + 0.34 * np.exp(-g / 26.0); c = c + glow[..., None] * np.array([0.92, 0.96, 1.0], f32)
    return c * (1 - 0.10 * smooth(60, 150, g))[..., None]


def cirrus(az, el):
    """Thin ice clouds: fibres combed by the wind."""
    k = 1 / (np.sin(np.maximum(el, 0.02)) + 0.16); x, y = np.sin(az) * k, np.cos(az) * k; a = 0.5; u, v = x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)
    wx, wy = fbm(u * 0.7, v * 0.7, 3, 40), fbm(u * 0.7 + 9, v * 0.7, 3, 45); u2, v2 = u + 0.55 * wx, v + 0.38 * wy
    fib = fbm(u2 * 1.6, v2 * 11, 5, 50, 0.6) * 0.5 + 0.5; big = smooth(0.02, 0.42, fbm(u * 0.62 + 3.1, v * 0.9, 4, 60)); veil = 0.5 + 0.5 * fbm(u2 * 3, v2 * 5, 4, 70)
    return np.clip(big * (smooth(0.36, 0.85, fib) * 0.85 + 0.22 * veil), 0, 1) * smooth(np.radians(3.0), np.radians(12), el)


def dither(c, seed=1):
    return c + (np.random.default_rng(seed).random(c.shape[:2] + (1,), f32) - 0.5) / 255.0 * 1.6


def save(path, rgb, alpha=None, q=86):
    p = os.path.join(OUT, path); os.makedirs(os.path.dirname(p), exist_ok=True); a = dither(srgb(rgb)); a = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
    if alpha is not None: a = np.dstack([a, np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)])
    Image.fromarray(a).save(p, quality=q, method=6, **({'alpha_quality': 90, 'exact': True} if alpha is not None else {})); print(f'{path}: {a.shape[1]}x{a.shape[0]}, {os.path.getsize(p) / 1024:.0f} KB')


def sky():
    W, H = int(3072 * SCALE), int(1382 * SCALE); az = np.radians(np.linspace(-100, 100, W))[None].astype(f32); el = np.radians(np.linspace(80, -10, H))[:, None].astype(f32); az, el = np.broadcast_arrays(az, el)
    c = skycol(az, el); k = cirrus(az, el); cs = np.sin(el) * SUN[2] + np.cos(el) * np.cos(SUN_EL) * np.cos(az - SUN_AZ); white = np.array([0.93, 0.955, 1.0], f32) * (0.80 + 0.5 * np.clip(cs, 0, 1) ** 8)[..., None]
    c = mix(c, white, np.clip(k * 0.62, 0, 1)); below = smooth(0.4, -3, np.degrees(el)); c = mix(c, lin('#c3d8ef'), below * 0.7); save('assets/sky/erciyes.webp', c * 0.93, q=88)


def billow(x, y, seed, per=None):
    """Cauliflower heads: spheres on three scales."""
    h = 0
    for k, (f, a) in enumerate(((1, 1.0), (2.3, 0.42), (5.1, 0.19), (11.3, 0.08))): h = h + a * np.sqrt(np.maximum(0, 1 - (cells(x * f + 5.1 * k, y * f + 2.7 * k, seed + k) / 0.92) ** 2))
    return h


def shade_mountain(X, S, Hf, x0, s0, cell, sunm, aom, hs, seed=0, snowline=0.0):
    """Colour of a mountain at the points (X, S): snow and dark rock by slope, fine relief added on the fly."""
    e = 3.0
    def det(x, s): return 7.0 * fbm(x / 46, s / 46, 4, seed + 80, 0.55) + 13.0 * ridged(x / 120 + 3, s / 120, 4, seed + 90, 0.5) * hs
    d0 = det(X, S); gx = (det(X + e, S) - d0) / e; gs = (det(X, S + e) - d0) / e; b = cell
    H0 = sample(Hf, X, S, x0, s0, cell); gx = gx + (sample(Hf, X + b, S, x0, s0, cell) - sample(Hf, X - b, S, x0, s0, cell)) / (2 * b); gs = gs + (sample(Hf, X, S + b, x0, s0, cell) - sample(Hf, X, S - b, x0, s0, cell)) / (2 * b)
    l = np.sqrt(gx * gx + gs * gs + 1); nx, ns, nh = -gx / l, -gs / l, 1 / l
    ndl = np.clip(nx * SUN[0] + ns * SUN[1] + nh * SUN[2], 0, 1); sh = sample(sunm, X, S, x0, s0, cell); ao = sample(aom, X, S, x0, s0, cell)
    ledge = fbm(X / 210 + 7, S / 210, 3, seed + 60) * 9 + (H0 + d0) / 13; led = 0.5 + 0.5 * gnoise(ledge, X / 90 + S / 70, seed + 61); n1 = fbm(X / 70, S / 70, 4, seed + 62)
    cover = smooth(0.60, 0.80, nh + 0.20 * n1 + 0.20 * (led - 0.45) + snowline)
    amb = (0.55 + 0.45 * nh) * ao; snow = SNOW_SUN * (ndl * sh)[..., None] * 1.12 + SNOW_SHADE * amb[..., None]
    vr = (0.75 + 0.5 * led + 0.35 * n1)[..., None]; rock = ROCK_SUN * vr * (ndl * sh)[..., None] * 1.6 + ROCK_SHADE * vr * amb[..., None] * 1.5
    return mix(rock, snow, cover)


def massif():
    """The volcano above the sea of clouds, distant ranges, all the way down into the haze."""
    W, H = int(4096 * SCALE), int(800 * SCALE); A0, A1, T0, T1 = -45, 85, np.tan(np.radians(12.5)), -np.tan(np.radians(12.0)); az = np.radians(np.linspace(A0, A1, W)); ty = np.linspace(T0, T1, H); V = View(np.sin(az), np.cos(az), ty)
    cell = 10.0; x0, s0 = -4200.0, 700.0; nx, ns = 1280, 860; xx, ss = np.meshgrid(x0 + np.arange(nx) * cell, s0 + np.arange(ns) * cell); xx = xx.astype(f32); ss = ss.astype(f32)
    # stratovolcano: concave cone, jagged crest between two summits, ridges running down on all sides
    cx, cs = 2050.0, 3700.0; ca, sa = np.cos(0.30), np.sin(0.30); u, v = (xx - cx) * ca + (ss - cs) * sa, -(xx - cx) * sa + (ss - cs) * ca; u2 = np.sign(u) * np.maximum(0, np.abs(u) - 330); r = np.hypot(u2, v * 1.12)
    th = np.arctan2(v, u2 + 1e-3); wob = fbm(xx / 900, ss / 900, 3, 5); H0 = -400 + 1120 * np.exp(-(r / 1750) ** 0.92)
    rad = ridged(th * 2.6 + 0.5 * wob, r / 2600 + 3, 4, 11, 0.45, sharp=1.6); H0 += 270 * (rad - 0.42) * smooth(0, 700, r) * smooth(3400, 700, r)
    H0 += 300 * (ridged(xx / 1500 + 0.35 * wob, ss / 1500 + 0.2, 6, 21, 0.5) - 0.42) * (0.35 + 0.65 * smooth(200, 1700, r)); H0 += 95 * gnoise(u / 260, v * 0 + 0.3, 31) * np.exp(-(r / 420) ** 2); H0 += 40 * fbm(xx / 160, ss / 160, 4, 33) * smooth(1800, 200, r)
    H0 = erode(H0, 30000, 9, 64, 5, 5.0, cell=cell); H0 = nd.gaussian_filter(H0, 0.55)
    sunm = cast(H0, cell, 70); bl = nd.gaussian_filter(H0, 9); aom = np.clip(1 + (H0 - bl) / 75, 0.45, 1.12).astype(f32)
    level = -345.0
    def clouds(X, S, R): f = 1 / 620.0; w = fbm(X * f * 0.3, S * f * 0.3, 3, 70); fade = smooth(26000, 5000, R); return level + 40 * w + (95 * billow(X * f + 0.3 * w, S * f, 71) + 120 * smooth(0.0, 0.5, fbm(X * f * 0.21 + 4, S * f * 0.21, 3, 76))) * fade
    def ranges(X, S, R): a = np.arctan2(X, S); return -1200 + (1150 + 330 * smooth(0.0, 0.5, gnoise(a * 2.6 + 1, a * 0, 90)) + 520 * ridged(a * 9, a * 0 + 1.5, 6, 91, 0.55)) * np.exp(-((R - 34000) / 3000) ** 2)
    def ground(X, S, R): return np.where(R < 9200, sample(H0, X, S, x0, s0, cell), -9999)
    D = V.march(lambda X, S, R: np.maximum(np.maximum(ground(X, S, R), clouds(X, S, R)), ranges(X, S, R)), 950, 60000, 900)
    hit = np.isfinite(D); yi, xi = np.nonzero(hit); r = D[yi, xi]; X, S = r * V.dx[xi], r * V.ds[xi]; azp = az[xi]; g = ground(X, S, r); c = clouds(X, S, r); q = ranges(X, S, r); top = np.maximum(g, np.maximum(c, q)); hz = skycol(azp, np.zeros_like(azp) + 0.004)
    col = np.zeros((len(r), 3), f32); m = g >= top - 0.5; col[m] = shade_mountain(X[m], S[m], H0, x0, s0, cell, sunm, aom, 1.0)
    m = (c >= top - 0.5) & ~m; e = 24.0; Xc, Sc, Rc = X[m], S[m], r[m]; c0 = clouds(Xc, Sc, Rc); gx = (clouds(Xc + e, Sc, Rc) - c0) / e; gs = (clouds(Xc, Sc + e, Rc) - c0) / e; l = np.sqrt(gx * gx + gs * gs + 1); nl = (-gx * SUN[0] - gs * SUN[1] + SUN[2]) / l; deep = smooth(-20, 95, c0 - level); fw = np.clip(np.cos(azp[m] - SUN_AZ), 0, 1) ** 4
    col[m] = SNOW_SUN * (0.10 + 0.78 * smooth(-0.35, 0.95, nl) * (0.45 + 0.55 * deep) + 0.18 * fw * deep)[:, None] + np.array([0.24, 0.35, 0.58], f32) * (0.55 + 0.45 * deep)[:, None]
    m = (q >= top - 0.5) & (g < top - 0.5) & (c < top - 0.5); a = azp[m]; e = 0.0015; n = (ranges(np.sin(a + e) * 34000, np.cos(a + e) * 34000, 34000) - ranges(np.sin(a - e) * 34000, np.cos(a - e) * 34000, 34000)) / 600; lit = smooth(0.9, -0.9, n + 0.6 * gnoise(a * 260, q[m] / 60, 95)); col[m] = mix(np.array([0.33, 0.46, 0.72], f32)[None] * np.ones((len(a), 1), f32), np.array([0.80, 0.84, 0.90], f32), lit)
    # air: blue first, then the bright haze of the horizon
    k = 1 - np.exp(-(r / 15500.0) ** 1.05); air = mix(np.array([0.36, 0.56, 0.86], f32)[None] * np.ones((len(r), 1), f32), hz * 0.98, smooth(3000, 26000, r)); col = mix(col, air, np.clip(k, 0, 0.97) * 0.92)
    out = np.zeros((H, W, 3), f32); el = np.arctan(ty)[:, None]; out[:] = skycol(np.broadcast_to(az[None], (H, W)), np.broadcast_to(el, (H, W))); out[yi, xi] = col; al = hit.astype(f32)
    # soft skyline: one pixel of anti-aliasing
    al = nd.gaussian_filter(al, 0.55); ed = (al > 0.001) & ~hit; ix = nd.distance_transform_edt(~hit, return_distances=False, return_indices=True); out = np.where(hit[..., None], out, out[ix[0], ix[1]]); out = nd.gaussian_filter(out, (0.35, 0.35, 0)); void = ed
    save('assets/backdrop/erciyes_massif.webp', out, al, q=84)


if __name__ == '__main__':
    todo = sys.argv[1:] or ['sky', 'massif', 'ridge']; t0 = time.time()
    for n in todo: globals()[n](); print(n, f'{time.time() - t0:.0f} s')
