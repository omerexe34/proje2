"""Fast procedural patterns on arrays of points (numba). Points are (n, 3) or (n, 2) float arrays in metres; results are float32."""
import os
import numpy as np
os.environ.setdefault('NUMBA_THREADING_LAYER', 'workqueue')                 # the baker forks: OpenMP would not survive that
import numba as nb

nb.set_num_threads(min(3, nb.get_num_threads()))


@nb.njit(inline='always')
def _h(x, y, z, s):
    n = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791) ^ (s * 2654435761); n &= 0xffffffff
    n = ((n ^ (n >> 15)) * 2246822519) & 0xffffffff; n = ((n ^ (n >> 13)) * 3266489917) & 0xffffffff; return n ^ (n >> 16)


@nb.njit(inline='always')
def _grad(h, x, y, z):
    h &= 15; u = x if h < 8 else y; v = y if h < 4 else (x if h == 12 or h == 14 else z); return (u if h & 1 == 0 else -u) + (v if h & 2 == 0 else -v)


@nb.njit(inline='always')
def _perlin(x, y, z, s):
    X, Y, Z = int(np.floor(x)), int(np.floor(y)), int(np.floor(z)); x -= X; y -= Y; z -= Z
    u = x * x * x * (x * (x * 6 - 15) + 10); v = y * y * y * (y * (y * 6 - 15) + 10); w = z * z * z * (z * (z * 6 - 15) + 10)
    a = _grad(_h(X, Y, Z, s), x, y, z); b = _grad(_h(X + 1, Y, Z, s), x - 1, y, z); c = _grad(_h(X, Y + 1, Z, s), x, y - 1, z); d = _grad(_h(X + 1, Y + 1, Z, s), x - 1, y - 1, z)
    e = _grad(_h(X, Y, Z + 1, s), x, y, z - 1); f = _grad(_h(X + 1, Y, Z + 1, s), x - 1, y, z - 1); g = _grad(_h(X, Y + 1, Z + 1, s), x, y - 1, z - 1); h = _grad(_h(X + 1, Y + 1, Z + 1, s), x - 1, y - 1, z - 1)
    a += u * (b - a); c += u * (d - c); e += u * (f - e); g += u * (h - g); a += v * (c - a); e += v * (g - e); return a + w * (e - a)


@nb.njit(parallel=True, cache=True)
def _fbm(P, sx, sy, sz, ox, oy, oz, octaves, gain, seed, ridged):
    n = len(P); out = np.empty(n, np.float32)
    for i in nb.prange(n):
        x, y, z = P[i, 0] * sx + ox, P[i, 1] * sy + oy, P[i, 2] * sz + oz; a = 1.0; t = 0.0; m = 0.0
        for k in range(octaves):
            q = _perlin(x, y, z, seed + k); t += a * ((1 - 2 * abs(q)) if ridged else q); m += a; a *= gain; x = x * 2.03 + 17.1; y = y * 2.03 + 5.3; z = z * 2.03 + 9.7
        out[i] = t / m
    return out


def fbm(P, scale=1.0, octaves=4, gain=0.55, seed=0, loc=(0, 0, 0), ridged=False):
    """Fractal noise around 0.5, mostly 0.2 … 0.8. scale: one number or (x, y, z), features per metre."""
    s = (scale,) * 3 if np.isscalar(scale) else scale; r = _fbm(_3(P), float(s[0]), float(s[1]), float(s[2]), *(float(v) for v in loc), int(octaves), float(gain), int(seed), bool(ridged))
    return r if ridged else 0.5 + 0.85 * r


def _3(P):
    P = np.asarray(P, np.float32); return P if P.shape[1] == 3 else np.column_stack([P, np.zeros(len(P), np.float32)])


@nb.njit(parallel=True, cache=True)
def _cells(P, scale, jitter, seed, dims):
    n = len(P); f1 = np.empty(n, np.float32); edge = np.empty(n, np.float32); idn = np.empty(n, np.float32); cx = np.empty((n, 3), np.float32)
    for i in nb.prange(n):
        x, y, z = P[i, 0] * scale, P[i, 1] * scale, (P[i, 2] * scale if dims == 3 else 0.0); X, Y, Z = int(np.floor(x)), int(np.floor(y)), int(np.floor(z)); b1 = 1e9; b2 = 1e9; bi = 0; bx = by = bz = 0.0; r = range(-1, 2) if dims == 3 else range(0, 1); sx = sy = sz = 0.0
        for dz in r:
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    h = _h(X + dx, Y + dy, Z + dz, seed); px = X + dx + 0.5 + jitter * ((h & 1023) / 1023.0 - 0.5); py = Y + dy + 0.5 + jitter * (((h >> 10) & 1023) / 1023.0 - 0.5); pz = Z + dz + 0.5 + jitter * (((h >> 20) & 1023) / 1023.0 - 0.5) if dims == 3 else 0.0
                    d = (px - x) ** 2 + (py - y) ** 2 + (pz - z) ** 2
                    if d < b1: b2 = b1; sx, sy, sz = bx, by, bz; b1 = d; bi = h; bx, by, bz = px, py, pz
                    elif d < b2: b2 = d; sx, sy, sz = px, py, pz
        d1 = np.sqrt(b1); f1[i] = d1 / scale; L = np.sqrt((sx - bx) ** 2 + (sy - by) ** 2 + (sz - bz) ** 2) + 1e-9; edge[i] = (b2 - b1) / (2 * L) / scale; idn[i] = ((bi * 7919) & 0xffff) / 65535.0; cx[i, 0] = bx / scale; cx[i, 1] = by / scale; cx[i, 2] = bz / scale
    return f1, edge, idn, cx


def cells(P, size=0.1, jitter=0.8, seed=0):
    """Voronoi cells about `size` metres wide → distance to the centre, distance to the border (metres), a random number per cell, centre."""
    P = np.asarray(P, np.float32); return _cells(P if P.shape[1] == 3 else _3(P), 1.0 / size, float(jitter), int(seed), P.shape[1])


def rand(*ints, seed=0):
    """Repeatable random numbers 0..1 from integer arrays."""
    a = [np.asarray(i).astype(np.int64) for i in ints] + [np.int64(0)] * (3 - len(ints)); n = (a[0] * 73856093) ^ (a[1] * 19349663) ^ (a[2] * 83492791) ^ (int(seed) * 2654435761); n = n & 0xffffffff; n = ((n ^ (n >> 15)) * 2246822519) & 0xffffffff; n = ((n ^ (n >> 13)) * 3266489917) & 0xffffffff; return ((n ^ (n >> 16)) & 0xffffff).astype(np.float32) / 0xffffff


def step(a, lo, hi):
    """Smooth 0 → 1 between lo and hi (hi may be smaller than lo)."""
    t = np.clip((np.asarray(a, np.float32) - lo) / (hi - lo), 0, 1); return t * t * (3 - 2 * t)


def courses(u, v, w, h, joint=0.01, wj=0.0, shift=0.5, seed=0, wave=0.0):
    """Masonry in rows. u, v in metres; w × h: size of one stone (joint included); wj: 0..1 variation of the lengths.
    → distance to the nearest joint edge in metres (negative inside the joint), random number per stone, position in the stone (0..1, 0..1), row."""
    v = np.asarray(v, np.float32); u = np.asarray(u, np.float32); row = np.floor(v / h).astype(np.int64); fv = v / h - row; off = rand(row, seed=seed) if shift is None else (row % 2) * shift; x = u / w + off; col = np.floor(x).astype(np.int64); fx = x - col
    if wj:                                                                      # move the joints between neighbouring stones
        a = (rand(col, row, seed=seed + 5) - 0.5) * wj; b = (rand(col + 1, row, seed=seed + 5) - 0.5) * wj; left = fx < a; right = fx > 1 + b; col = np.where(left, col - 1, np.where(right, col + 1, col)); a = (rand(col, row, seed=seed + 5) - 0.5) * wj; b = (rand(col + 1, row, seed=seed + 5) - 0.5) * wj; fx = x - col; W = 1 + b - a; fx = (fx - a) / W
    else: W = 1.0
    d = np.minimum(np.minimum(fx, 1 - fx) * W * w, np.minimum(fv, 1 - fv) * h) - joint / 2
    return d.astype(np.float32), rand(col, row, seed=seed + 1), (fx.astype(np.float32), fv.astype(np.float32)), row
