"""Cumulus clouds with a shape of their own, for the sky pictures (sky.py).

A cloud is grown from balls (towers on a flat base, smaller balls on the big ones, smaller ones again on those), becomes a distance field of voxels
roughened with cell noise, and is lit once: how much cloud lies towards the sun, towards the open sky and towards the ground. A sky is some dozens of
them at their true distance; every ray walks through those it meets. Axes as in look.py: x right, y into the picture, z up, metres."""
import math

import numba as nb
import numpy as np

N = (168, 132, 116); HX = 1.30; V = 2 * HX / N[0]; HY, Z0 = N[1] * V / 2, -.16; Z1 = Z0 + N[2] * V   # voxels of a cloud; its box in units of its half width
BAND = .22


def _buds(rng, P, m, lo, hi, out, low):
    """m smaller balls on every ball, more of them on top."""
    o = []
    for x, y, z, r in P:
        d = rng.normal(size=(m * 2, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); d = d[d[:, 2] > low][:m]; q = r * rng.uniform(lo, hi, len(d)); o.append(np.column_stack([np.array((x, y, z)) + d * (r * out), q]))
    return np.concatenate(o)


def grow(rng, tall=.8, lobes=7):
    """Balls (x, y, z, r) of one cloud: half width about 1, base at z = 0."""
    C = []
    for _ in range(int(rng.integers(lobes - 1, lobes + 3))):
        a, q = rng.uniform(0, 2 * math.pi), rng.random() ** .6; x, y = math.cos(a) * q * .84, math.sin(a) * q * .52; top = tall * (1 - .78 * q ** 1.7) * rng.uniform(.62, 1.); r = rng.uniform(.19, .33) * (1 - .32 * q); z = r * .30
        while True:
            C.append((x, y, z, r))
            if z + r >= top: break
            z += r * rng.uniform(.55, .85); x += rng.normal(0, r * .24); y += rng.normal(0, r * .2); r *= rng.uniform(.84, .97)
    A = np.array(C); B = _buds(rng, A, 13, .34, .60, .80, -.25); B = B[B[:, 2] > -.02]; D = _buds(rng, B, 8, .32, .56, .84, -.3); D = D[D[:, 2] > -.02]; P = np.concatenate([A, B, D]).astype(np.float64); k = 1.12 / max((np.abs(P[:, 0]) + P[:, 3]).max(), (np.abs(P[:, 1]) + P[:, 3]).max() * HX / HY); return P * min(1.25, k)


@nb.njit(parallel=True, cache=True, fastmath=True)
def _field(P, soft):
    """Distance to the balls, clipped at BAND."""
    G = np.full(N, BAND, np.float32)
    for i in nb.prange(N[0]):
        x = -HX + (i + .5) * V
        for s in range(len(P)):
            cx, cy, cz, r = P[s]; R = r + BAND; ax = abs(x - cx)
            if ax >= R: continue
            m = math.sqrt(R * R - ax * ax); j0, j1 = max(0, int((cy - m + HY) / V)), min(N[1], int((cy + m + HY) / V) + 1); k0, k1 = max(0, int((cz - m - Z0) / V)), min(N[2], int((cz + m - Z0) / V) + 1)
            for j in range(j0, j1):
                y = -HY + (j + .5) * V - cy; q = ax * ax + y * y
                for k in range(k0, k1):
                    z = Z0 + (k + .5) * V - cz; d = math.sqrt(q + z * z) - r; g = G[i, j, k]; h = max(0., min(1., .5 + .5 * (g - d) / soft)); G[i, j, k] = min(g, g * (1 - h) + d * h - soft * h * (1 - h))
    return G


@nb.njit(cache=True, fastmath=True)
def _tile(T, x, y, z):
    n = T.shape[0]; x = (x % 1.) * n; y = (y % 1.) * n; z = (z % 1.) * n; i, j, k = int(x) % n, int(y) % n, int(z) % n; fx, fy, fz = x - int(x), y - int(y), z - int(z); a, b, c = (i + 1) % n, (j + 1) % n, (k + 1) % n
    return ((T[i, j, k] * (1 - fx) + T[a, j, k] * fx) * (1 - fy) + (T[i, b, k] * (1 - fx) + T[a, b, k] * fx) * fy) * (1 - fz) + ((T[i, j, c] * (1 - fx) + T[a, j, c] * fx) * (1 - fy) + (T[i, b, c] * (1 - fx) + T[a, b, c] * fx) * fy) * fz


@nb.njit(cache=True, fastmath=True)
def _at(G, x, y, z):
    x = min(max((x + HX) / V - .5, 0.), N[0] - 1.001); y = min(max((y + HY) / V - .5, 0.), N[1] - 1.001); z = min(max((z - Z0) / V - .5, 0.), N[2] - 1.001); i, j, k = int(x), int(y), int(z); a, b, c = x - i, y - j, z - k
    return ((G[i, j, k] * (1 - a) + G[i + 1, j, k] * a) * (1 - b) + (G[i, j + 1, k] * (1 - a) + G[i + 1, j + 1, k] * a) * b) * (1 - c) + ((G[i, j, k + 1] * (1 - a) + G[i + 1, j, k + 1] * a) * (1 - b) + (G[i, j + 1, k + 1] * (1 - a) + G[i + 1, j + 1, k + 1] * a) * b) * c


@nb.njit(parallel=True, cache=True, fastmath=True)
def _rough(G, T, ox, oy, amp, torn=.10):
    """Cell noise pushes the skin out into billows; the base is flat and a little torn."""
    O = np.empty_like(G)
    for i in nb.prange(N[0]):
        for j in range(N[1]):
            for k in range(N[2]):
                x, y, z = -HX + (i + .5) * V, -HY + (j + .5) * V, Z0 + (k + .5) * V
                # the balls are pushed out of shape first: no cloud shows that it was built from them
                p = x + .26 * (_tile(T, x * .19 + ox, y * .19 + .3, z * .19 + oy) - .5); q = y + .24 * (_tile(T, x * .19 + .6, y * .19 + oy, z * .19 + ox) - .5); r = z + .18 * (_tile(T, x * .24 + oy, y * .24 + ox, z * .24 + .1) - .5) * max(0., min(1., z * 3.)); d = _at(G, p, q, r)
                if d < BAND * .99: e = _tile(T, x * .62 + ox, y * .62 + oy, z * .62 + .2); u = _tile(T, x * 1.7 + oy, y * 1.7 + ox, z * 1.7 + .6); v = _tile(T, x * 4.3 + .2, y * 4.3 + ox, z * 4.3 + oy); h = max(0., min(1., z * 2.2 + .35)); d -= amp * h * ((e - .5) * .52 + (u - .5) * .32 + (v - .5) * .16) * 2
                b = _tile(T, x * .8 + oy, y * .8 + .3, .5) - .5; O[i, j, k] = max(d, (torn * b - z) * .8)
    return O


@nb.njit(cache=True, fastmath=True)
def _d(G, s, x, y, z):
    """Distance at a point of the cloud's box."""
    x = (x + HX) / V - .5; y = (y + HY) / V - .5; z = (z - Z0) / V - .5
    if x < 0 or y < 0 or z < 0 or x >= N[0] - 1 or y >= N[1] - 1 or z >= N[2] - 1: return BAND
    i, j, k = int(x), int(y), int(z); a, b, c = x - i, y - j, z - k
    return ((G[s, i, j, k, 0] * (1 - a) + G[s, i + 1, j, k, 0] * a) * (1 - b) + (G[s, i, j + 1, k, 0] * (1 - a) + G[s, i + 1, j + 1, k, 0] * a) * b) * (1 - c) + ((G[s, i, j, k + 1, 0] * (1 - a) + G[s, i + 1, j, k + 1, 0] * a) * (1 - b) + (G[s, i, j + 1, k + 1, 0] * (1 - a) + G[s, i + 1, j + 1, k + 1, 0] * a) * b) * c


@nb.njit(cache=True, fastmath=True)
def _l(G, s, x, y, z):
    """The three lights at a point: depth towards the sun, share of the sky, share of the ground."""
    x = min(max((x + HX) / V - .5, 0.), N[0] - 1.001); y = min(max((y + HY) / V - .5, 0.), N[1] - 1.001); z = min(max((z - Z0) / V - .5, 0.), N[2] - 1.001); i, j, k = int(x), int(y), int(z); a, b, c = x - i, y - j, z - k; o0 = o1 = o2 = 0.
    for p in range(8):
        u, v, w = p & 1, p >> 1 & 1, p >> 2; q = (a if u else 1 - a) * (b if v else 1 - b) * (c if w else 1 - c); g = G[s, i + u, j + v, k + w]; o0 += q * g[1]; o1 += q * g[2]; o2 += q * g[3]
    return o0, o1, o2


@nb.njit(cache=True, fastmath=True)
def _fine(T, s, x, y, z):
    """Small billows, too fine for the voxels."""
    return (_tile(T, x * 4.1 + .37 * s, y * 4.1, z * 4.1) - .5) * .060 + (_tile(T, x * 10.7, y * 10.7 + .37 * s, z * 10.7) - .5) * .032 + (_tile(T, x * 25.3 + .2, y * 25.3, z * 25.3 + .37 * s) - .5) * .013


@nb.njit(cache=True, fastmath=True)
def _through(G, s, x, y, z, dx, dy, dz, k, w):
    """Optical depth from a point to the outside."""
    o = 0.; t = V * .8; q = V * 1.5
    for _ in range(34):
        X, Y, Z = x + dx * t, y + dy * t, z + dz * t
        if abs(X) > HX or abs(Y) > HY or Z > Z1 or Z < Z0: break
        d = _d(G, s, X, Y, Z); o += max(0., min(1., -d / w + .5)) * q * k
        if d > .1: t += d * .8; continue
        t += q; q *= 1.05
    return o


@nb.njit(parallel=True, cache=True, fastmath=True)
def _light(G, s, L, k, w):
    c = math.sqrt(.5)
    for i in nb.prange(N[0]):
        for j in range(N[1]):
            for m in range(N[2]):
                if G[s, i, j, m, 0] > .07: G[s, i, j, m, 2] = 1; G[s, i, j, m, 3] = 1; continue
                x, y, z = -HX + (i + .5) * V, -HY + (j + .5) * V, Z0 + (m + .5) * V; G[s, i, j, m, 1] = _through(G, s, x, y, z, L[0], L[1], L[2], k, w)
                G[s, i, j, m, 2] = .32 * math.exp(-.10 * _through(G, s, x, y, z, 0., 0., 1., k, w)) + .17 * (math.exp(-.10 * _through(G, s, x, y, z, c, 0., c, k, w)) + math.exp(-.10 * _through(G, s, x, y, z, -c, 0., c, k, w)) + math.exp(-.10 * _through(G, s, x, y, z, 0., -c, c, k, w)) + math.exp(-.10 * _through(G, s, x, y, z, 0., c, c, k, w)))
                G[s, i, j, m, 3] = math.exp(-.10 * _through(G, s, x, y, z, 0., 0., -1., k, w))


def shapes(T, L, seed, kinds, k=34., w=.03, torn=.10):
    """All shapes of a sky, lit from L: [shape, x, y, z, (distance, towards the sun, sky, ground)]."""
    G = np.zeros((len(kinds), *N, 4), np.float32)
    for s, (tall, lobes) in enumerate(kinds): r = np.random.default_rng(seed * 101 + s); G[s, ..., 0] = _rough(_field(grow(r, tall, lobes), .035), T, r.random(), r.random(), .110, torn); _light(G, s, np.asarray(L, np.float64), k, w)
    return G


def place(rng, n, size, base, kinds, near=2600., far=42000., a0=-44., a1=132., gap=1.0, tries=60):
    """Clouds (x, y, z, half width, shape), the nearest first: n of them per 100 km² at most, none in another."""
    O = []; area = math.radians(a1 - a0) / 2 * (far ** 2 - near ** 2) / 1e8; ph = rng.uniform(0, 6.28, 4)
    for _ in range(int(area * n)):
        for _ in range(tries):
            a, r = math.radians(rng.uniform(a0, a1)), math.sqrt(rng.uniform(near ** 2, far ** 2)); x, y = math.sin(a) * r, math.cos(a) * r; g = math.sin(x / 5200 + ph[0] + math.sin(y / 7100 + ph[1])) * math.sin(y / 4300 + ph[2] + math.sin(x / 8800 + ph[3]))      # they come in groups
            if rng.random() > .45 + .55 * g: continue
            S = size[0] * (size[1] / size[0]) ** rng.random() ** 1.5 * (1 + .25 * g)
            if all((x - q[0]) ** 2 + (y - q[1]) ** 2 > (gap * (S + q[3])) ** 2 for q in O): O.append((x, y, base * (1 + rng.uniform(-.04, .04)), S, 0)); break
    O.sort(key=lambda q: q[0] ** 2 + q[1] ** 2); R = []
    for x, y, z, S, _ in O:                                                                         # neighbours never have the same shape
        used = {q[4] for q in R if math.hypot(q[0] / math.hypot(q[0], q[1]) - x / math.hypot(x, y), q[1] / math.hypot(q[0], q[1]) - y / math.hypot(x, y)) < .35}; free = [s for s in range(len(kinds)) if s not in used] or list(range(len(kinds))); R.append((x, y, z, S, free[int(rng.integers(len(free)))]))
    return np.array(R, np.float64)


@nb.njit(parallel=True, cache=True, fastmath=True)
def walk(G, T, I, dirs, L, jit, k, fray=1., soft=1.):
    """→ (n, 5) as `march` of sky.py: sun light caught, light from above, light from below, transparency, mean distance. fray, soft: how torn and how soft the rims are (1: as before)."""
    n = len(dirs); O = np.zeros((n, 5), np.float32); m = len(I); C = np.empty((m, 4))
    for q in range(m): x, y, z, S = I[q, 0], I[q, 1], I[q, 2] + I[q, 3] * .6, I[q, 3]; r = math.sqrt(x * x + y * y + z * z); C[q, 0], C[q, 1], C[q, 2] = x / r, y / r, z / r; C[q, 3] = math.cos(math.atan2(1.75 * S, r))
    for i in nb.prange(n):
        dx, dy, dz = float(dirs[i, 0]), float(dirs[i, 1]), float(dirs[i, 2]); O[i, 3] = 1
        if dz < -.02: continue
        A = 1.; su = am = gr = dist = wt = 0.; mu = dx * L[0] + dy * L[1] + dz * L[2]; p0 = .26 * (1 - .50 ** 2) / (1 + .50 ** 2 - 2 * .50 * mu) ** 1.5 + .22; p1 = .40 * (1 - .3 ** 2) / (1 + .3 ** 2 - 2 * .3 * mu) ** 1.5
        for q in range(m):
            if dx * C[q, 0] + dy * C[q, 1] + dz * C[q, 2] < C[q, 3]: continue
            S = I[q, 3]; s = int(I[q, 4]); ox, oy, oz = -I[q, 0] / S, -I[q, 1] / S, -I[q, 2] / S; t0, t1 = 0., 1e9                 # the ray in the cloud's own units
            for a in range(3):
                o_, d_, lo, hi = (ox, dx, -HX, HX) if a == 0 else (oy, dy, -HY, HY) if a == 1 else (oz, dz, Z0, Z1)
                if abs(d_) < 1e-9:
                    if o_ < lo or o_ > hi: t1 = -1.
                    continue
                u, v = (lo - o_) / d_, (hi - o_) / d_; t0, t1 = max(t0, min(u, v)), min(t1, max(u, v))
            if t1 <= t0: continue
            t = t0 + jit[i] * .012; st = .0125
            while t < t1 and A > .01:
                x, y, z = ox + dx * t, oy + dy * t, oz + dz * t; d = _d(G, s, x, y, z)
                if d > .062 * fray: t += max(st, (d - .046 * fray) * .85); continue
                h = max(0., min(1., z * 1.8)); m_ = .45 + .55 * h; f = _fine(T, s, x, y, z) * fray; e = d - f * m_; w = (.062 - .040 * h) * soft; r = max(0., min(1., -e / w + .25))
                if r > .002:
                    # what the fine billows throw on each other, then the depth of the whole cloud
                    od = 0.
                    for c in range(2): g = .012 + .020 * c; X, Y, Z = x + L[0] * g, y + L[1] * g, z + L[2] * g; e = _d(G, s, X, Y, Z) - _fine(T, s, X, Y, Z) * fray * m_; od += max(0., min(1., -e / w + .25)) * k * .018
                    g = .044; o0, o1, o2 = _l(G, s, x + L[0] * g, y + L[1] * g, z + L[2] * g); od += o0; _, o1, o2 = _l(G, s, x, y, z); b = 1 - math.exp(-r * k * st); a_ = A * b
                    su += a_ * (p0 * math.exp(-od) + p1 * math.exp(-od * .22) + .24 * math.exp(-od * .05)) * .50; am += a_ * o1; gr += a_ * o2; dist += a_ * t * S; wt += a_; A *= 1 - b
                t += st
            if A <= .01: A = 0.; break
        O[i, 0], O[i, 1], O[i, 2], O[i, 3], O[i, 4] = su, am, gr, A, dist / max(wt, 1e-6)
    return O
