"""Ground seen from a few metres away: height fields with real light, and thousands of single stones. Used by tiles.py.

Pictures are n x n (n a power of two), row 0 = top, everything wraps around. Lengths are metres, x = u to the right, y = v up, z out of the picture."""
import math, os
import numpy as np
from scipy import fft as sfft
os.environ.setdefault('NUMBA_THREADING_LAYER', 'workqueue')
import numba as nb

F = np.float32
JIT = dict(cache=True, fastmath=True)


def grain(cv, seed, wl0, wl1, slope=0.0, ax=1.0, ay=1.0, rot=0.0, patch=2048):
    """Noise with features of wl0 … wl1 metres, down to single pixels (Canvas.spectral ends at 512 waves per picture). One patch is laid several times: at
    the size of grains nobody sees that. Unit deviation; ax, ay > 1 stretch along x, y."""
    n = cv.n; m = min(n, patch); rng = np.random.default_rng(cv.seed * 7919 + 50000 + seed); kx = sfft.rfftfreq(m, cv.px).astype(F)[None, :]; ky = (-sfft.fftfreq(m, cv.px)).astype(F)[:, None]; c, d = math.cos(rot), math.sin(rot)
    k = np.hypot((kx * c + ky * d) * ax, (-kx * d + ky * c) * ay); a = 1 / (1 + (1 / (wl1 * np.maximum(k, 1e-3))) ** 6) / (1 + np.minimum(k * wl0, 1e2) ** 6)
    if slope: a = a * np.maximum(k, 1e-3) ** (-slope / 2)
    z = (rng.standard_normal(k.shape, F) + 1j * rng.standard_normal(k.shape, F)) * a; o = sfft.irfft2(z.astype(np.complex64), s=(m, m), workers=2); o = ((o - o.mean()) / o.std()).astype(F); return np.tile(o, (n // m, n // m)) if n > m else o


# ---------------------------------------------------------------- light
@nb.njit(parallel=True, **JIT)
def sun_seen(H, px, dx, dy, t0, t1, reach):
    """Share of the sun that reaches every point past the relief. dx, dy: unit vector towards the sun in the picture, t0 … t1: tangents of the height at
    which the sun starts to be covered and is gone, reach: how far to look (m)."""
    n = H.shape[0]; m = n - 1; out = np.empty((n, n), F); a = max(abs(dx), abs(dy)); sx = dx / a; sy = -dy / a; L = px / a; K = int(reach / L) + 1; wide = abs(dx) >= abs(dy); top = H.max()
    for r in nb.prange(n):
        for c in range(n):
            h0 = H[r, c]; best = np.float32(-1e9)
            for k in range(1, K + 1):
                d = k * L
                if h0 + d * t0 > top: break
                if wide: y = r + sy * k; i = math.floor(y); f = np.float32(y - i); q = (c + (k if sx > 0 else -k)) & m; h = H[i & m, q] * (1 - f) + H[(i + 1) & m, q] * f
                else: x = c + sx * k; i = math.floor(x); f = np.float32(x - i); q = (r + (k if sy > 0 else -k)) & m; h = H[q, i & m] * (1 - f) + H[q, (i + 1) & m] * f
                s = (h - h0) / d
                if s > best:
                    best = s
                    if best > t1: break
            v = min(max((best - t0) / (t1 - t0), 0.0), 1.0); out[r, c] = 1 - v * v * (3 - 2 * v)
    return out


@nb.njit(parallel=True, **JIT)
def sky_seen(H, px, ox, oy, near):
    """Light of an even sky, 1 = open flat ground: horizon in every direction, weighted with the slope of the point itself. ox, oy (directions, steps): offsets
    in pixels; near: how much each step counts (fades out with the distance)."""
    n = H.shape[0]; m = n - 1; D, S = ox.shape; out = np.empty((n, n), F); co = np.empty(D, F); si = np.empty(D, F); inv = np.empty((D, S), F)
    for i in range(D):
        q = math.hypot(ox[i, S - 1], oy[i, S - 1]); co[i] = ox[i, S - 1] / q; si[i] = -oy[i, S - 1] / q
        for j in range(S): inv[i, j] = near[j] / (math.hypot(ox[i, j], oy[i, j]) * px)
    for r in nb.prange(n):
        for c in range(n):
            h0 = H[r, c]; gx = (H[r, (c + 1) & m] - H[r, (c - 1) & m]) / (2 * px); gy = (H[(r - 1) & m, c] - H[(r + 1) & m, c]) / (2 * px); nz = 1 / math.sqrt(1 + gx * gx + gy * gy); E = 0.0
            for i in range(D):
                t = np.float32(0.0)
                for j in range(S):
                    s = (H[(r + oy[i, j]) & m, (c + ox[i, j]) & m] - h0) * inv[i, j]
                    if s > t: t = s
                q = 1 / (1 + t * t); E += nz * (q - (gx * co[i] + gy * si[i]) * (math.pi / 2 - math.atan(t) - t * q))
            out[r, c] = max(E / D, 0.0)
    return out


def sky(cv, H, reach=.05, dirs=12, steps=9):
    """→ sky light 0..1 (see sky_seen) with a horizon of `reach` metres."""
    R = np.unique(np.maximum(1, np.round(np.geomspace(1, reach / cv.px, steps))).astype(int)); a = (np.arange(dirs) + .5) * 2 * np.pi / dirs; ox = np.round(np.cos(a)[:, None] * R).astype(np.int64); oy = np.round(-np.sin(a)[:, None] * R).astype(np.int64)
    return sky_seen(H.astype(F), cv.px, ox, oy, (1 - .7 * (R * cv.px / reach) ** 2).astype(F))


def sun(cv, H, d, size=.6, reach=.12):
    """→ share of the sun 0..1. d: direction to the sun (x, y, z), size: its width in degrees (a little more than the real one hides the pixels)."""
    e = math.atan2(d[2], math.hypot(d[0], d[1])); q = math.radians(size); h = math.hypot(d[0], d[1]); return sun_seen(H.astype(F), cv.px, d[0] / h, d[1] / h, math.tan(e - q), math.tan(e + q), min(reach, float(np.ptp(H)) / math.tan(e - q) + cv.px))


# ---------------------------------------------------------------- stones
@nb.njit(**JIT)
def _strew(H, W, px, X, Y, Z, R, E, U, sides, steep, tilt, flat, start, rag):
    """Puts stone after stone on the height field: a convex body cut by planes, `sides` around and three on top. U: random numbers (stones, 32)."""
    n = H.shape[0]; m = n - 1; co = np.empty(8, F); si = np.empty(8, F); di = np.empty(8, F); st = np.empty(8, F)
    for i in range(len(X)):
        u = U[i]; rad = R[i]; k = sides + int(u[0] * 2.99) - 1; turn = u[1] * 6.2832; e = E[i]; ce = math.cos(u[2] * 6.2832); se = math.sin(u[2] * 6.2832)
        for j in range(k): a = turn + (j + (u[3 + j] - .5) * .75) * 6.2832 / k; co[j] = math.cos(a); si[j] = math.sin(a); di[j] = rad * (1 - rag + rag * u[11 + j]); st[j] = steep * (.6 + .8 * u[19 + j])
        cx = X[i] / px - .5; cy = n - Y[i] / px - .5; q = int(rad * 1.3 / px) + 1; jx = int(math.floor(cx)); jy = int(math.floor(cy)); top = rad * flat; g = tilt
        t1x, t1y, t2x, t2y, t3x, t3y = (u[27] - .5) * g, (u[28] - .5) * g, (u[29] - .5) * g * 2, (u[30] - .5) * g * 2, (u[31] - .5) * g * 2, (u[1] - .5) * g * 2; z1 = top * (.92 + .16 * u[2]); z2 = top * (.92 + .16 * u[0])
        for a in range(jy - q, jy + q + 2):
            y0 = (cy - a) * px
            for b in range(jx - q, jx + q + 2):
                x0 = (b - cx) * px; x = (x0 * ce + y0 * se); y = (y0 * ce - x0 * se) / e; h = top - t1x * x - t1y * y; h = min(h, z1 - t2x * x - t2y * y); h = min(h, z2 - t3x * x - t3y * y)
                for j in range(k):
                    h = min(h, (di[j] - x * co[j] - y * si[j]) * st[j])
                    if h <= 0: break
                if h <= 0: continue
                z = Z[i] + h; r, c = a & m, b & m
                if z > H[r, c]: H[r, c] = z; W[r, c] = start + i


def strew(cv, H, W, x, y, z, r, seed, sides=6, steep=1.6, tilt=.5, flat=.6, oval=(.65, 1.0), start=1, rag=.28):
    """Lays stones on H (changed in place) and writes their numbers to W (int32, 0 = ground). z: level of the lower side, r: radius, flat: height as a share of
    the radius, steep: slope of the sides, tilt: slope of the top faces, rag: how uneven the outline is."""
    g = np.random.default_rng(seed); n = len(x); _strew(H, W, cv.px, np.asarray(x, F), np.asarray(y, F), np.asarray(z, F), np.asarray(r, F), g.uniform(*oval, n).astype(F), g.random((n, 32)).astype(F), sides, steep, tilt, flat, start, rag); return H, W


@nb.njit(**JIT)
def _bite(H, px, X, Y, MX, MY, L, W, D, U, out):
    n = H.shape[0]; m = n - 1
    for i in range(len(X)):
        l = L[i]; w = W[i]; d = D[i]; mx = MX[i]; my = MY[i]; cx = X[i] / px - .5; cy = n - Y[i] / px - .5; q = int(max(l, w) * 1.3 / px) + 2; jx = int(math.floor(cx)); jy = int(math.floor(cy)); s = l * 1.05
        z0 = H[int(math.floor(n - (Y[i] + my * s) / px)) & m, int(math.floor((X[i] + mx * s) / px)) & m]; k1 = (U[i, 0] - .5) * 1.4; k2 = .35 + U[i, 1] * .5; k3 = (U[i, 2] - .5) * 1.2; lean = (U[i, 3] - .5) * 1.0
        for a in range(jy - q, jy + q + 2):
            y = (cy - a) * px
            for b in range(jx - q, jx + q + 2):
                x = (b - cx) * px; u = x * mx + y * my
                if u < -out: continue
                u = max(u / l, -.2); v = (y * mx - x * my) / w; t = v - lean * u; r, c = a & m, b & m; s1 = abs(v)
                h = max(max(u, k2 * u + k3 * t + k2 * .3), max(u * .6 + s1 * (.62 + (k1 if v > 0 else -k1) * .25), s1 * s1))          # broken faces that meet
                z = z0 - d * (1 - h)
                if h < 1 and z < H[r, c]: H[r, c] = z


def bite(cv, H, quads, seed, per=9.0, l=(.004, .022), wide=(.7, 2.2), deep=(.25, .5), keep=lambda x, y, mx, my: None, out=.004):
    """Breaks chips off the edges of the stones (quads, counter-clockwise): `per` of them on a metre of edge, l: how far they reach in, wide and deep: half width
    and depth as shares of that, out: how far they reach over the edge (half the gap). keep(x, y, mx, my) → probability per chip (m: the way into the stone). Changes H in place."""
    g = np.random.default_rng(seed); X, Y, A, B = [], [], [], []
    for Q in quads:
        Q = np.asarray(Q, float)
        for a, b in zip(Q, np.roll(Q, -1, 0)):
            t = b - a; q = math.hypot(*t); k = g.poisson(q * per); s = g.random(k); X.append(a[0] + t[0] * s); Y.append(a[1] + t[1] * s); A.append(np.full(k, -t[1] / q)); B.append(np.full(k, t[0] / q))
    X, Y, A, B = (np.concatenate(v) for v in (X, Y, A, B)); p = keep(X, Y, A, B)
    if p is not None: q = g.random(len(X)) < p; X, Y, A, B = X[q], Y[q], A[q], B[q]
    n = len(X); L = l[0] + (l[1] - l[0]) * g.random(n) ** 3; th = g.normal(size=n) * .35; c, s = np.cos(th), np.sin(th); f = lambda v: np.asarray(v, F)
    _bite(H, cv.px, f(X), f(Y), f(A * c - B * s), f(B * c + A * s), f(L), f(L * g.uniform(*wide, n)), f(L * g.uniform(*deep, n)), g.random((n, 4)).astype(F), out); return H


def crystals(cv, seed, r0, r1, patch=2048, sides=6):
    """The grains of a stone: a mosaic of small angular cells that touch each other → (number of the cell, how many)."""
    n = min(cv.n, patch); c = type(cv)(n, n * cv.px, cv.seed); g = np.random.default_rng(cv.seed * 31 + seed); H = np.zeros((n, n), F); W = np.zeros((n, n), np.int32); s = 1
    for q, lo, hi in ((1.6, .5, 1.0), (2.6, .0, .6)):
        a, b = r0 + (r1 - r0) * lo, r0 + (r1 - r0) * hi; k = int(q * c.size ** 2 / (math.pi * ((a + b) / 2) ** 2)); x, y = g.random(k) * c.size, g.random(k) * c.size; strew(c, H, W, x, y, g.random(k) * r0 * 4, g.uniform(a, b, k), seed + s, sides=sides, steep=6, tilt=0, flat=.6, start=s); s += k
    return (np.tile(W, (cv.n // n,) * 2) if cv.n > n else W), s


def at(cv, A, x, y):
    """Values of a picture at points (metres)."""
    n = cv.n; return A[np.floor(n - np.asarray(y) / cv.px).astype(np.int64) % n, np.floor(np.asarray(x) / cv.px).astype(np.int64) % n]


def points(g, size, n, where=None, cv=None):
    """n random places; where: picture with the relative frequency 0..1."""
    if where is None: return g.random(n) * size, g.random(n) * size
    X, Y = [], []; k = 0
    while k < n: x, y = g.random(n) * size, g.random(n) * size; q = at(cv, where, x, y) > g.random(n); X.append(x[q]); Y.append(y[q]); k += int(q.sum())
    return np.concatenate(X)[:n], np.concatenate(Y)[:n]


def spread(g, size, n, tries=3):
    """n places that keep a little distance from each other (jittered grid with random order)."""
    k = int(math.ceil(math.sqrt(n))); i = g.permutation(k * k)[:n]; return ((i % k + .5 + g.uniform(-.62, .62, n)) / k * size) % size, ((i // k + .5 + g.uniform(-.62, .62, n)) / k * size) % size


# ---------------------------------------------------------------- cracks
def crack(g, x, y, th, L, w, rough=.32, fork=.5, depth=0):
    """A crack as polylines (x, y, width): bends at every scale like a break in stone, thins out towards its ends and splits now and then."""
    k = 1 << max(3, int(math.log2(max(8, L / .012)))); t = np.linspace(0, 1, k + 1); dev = np.zeros(k + 1); s, a = k, L * rough * .5
    while s > 1:                                                        # midpoints move sideways, less at every finer step
        for i in range(s // 2, k, s): dev[i] = (dev[i - s // 2] + dev[i + s // 2]) / 2 + g.normal() * a * .42
        s //= 2; a *= .56
    c, q = math.cos(th), math.sin(th); X, Y = x + t * L * c - dev * q, y + t * L * q + dev * c; W = w * np.sin(np.pi * np.clip(t * .96 + .02, 0, 1)) ** .45 * np.exp(.35 * np.convolve(g.normal(size=k + 1), np.ones(5) / 2.2, 'same')); out = [np.column_stack([X, Y, W])]
    if depth < 3:
        for i in range(2, k - 2):
            if g.random() < fork / k * (4 if depth == 0 else 3): out += crack(g, X[i], Y[i], th + g.choice([-1, 1]) * g.uniform(.35, 1.1), L * g.uniform(.15, .5) * (1 - t[i] * .4), W[i] * .7, rough, fork, depth + 1)
    return out
