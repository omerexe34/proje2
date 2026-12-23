"""Sky picture of Kapadokya (assets/sky/kapadokya.webp): the clouds of sky.py at sunrise, in front of them a traced landscape: the valley with its
gullies (rain erosion, drop by drop), cones with dark hats, orchards, table mountains, the snowy volcano, mist on the ground, and on top of
everything dozens of balloons.

    python tools/bake/kapadokya_sky.py [--draft] [--out file]        (about 6 minutes)
World in metres: x = riding direction (azimuth 90), y = left of the rider, the eye at (0, 0, EYE) above the floor of the valley. The game shows azimuth
90 all the time (camera behind the rider): the best of the picture lies between 72 and 108 degrees, a little above and below the horizon. That part gets
most of the pixels (AM, EM: the same numbers stand in skyArea of src/render/biomes/kapadokya.js)."""
import math, os, sys, time
import numba as nb
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import sky as K
from look import ROOT, Look, lin, tone
from noise import fbm

EYE = 205.0
CELL, NG, OX, OY = 4.0, 2048, 3500.0, 0.0                                       # the valley: 8 km, cells of 4 m, its middle
VOLCANO = 26500.0, 3700.0
CFAR, NF, FX, FY = 40.0, 1024, 14000.0, 0.0                                     # the country around it: 41 km, cells of 40 m
CLOUDS = dict(heap=dict(seed=15, spot=8, n=3.5, size=(350., 1050.), base=2300., tall=(.24, .44), kinds=9, near=9000.), high=.6, seed=8)
LAYERS = [(0, '#dcc6a2'), (20, '#ecdcbf'), (44, '#deb491'), (60, '#efdcbd'), (80, '#dba686'), (102, '#cf9474'), (120, '#ebcda8'), (140, '#cc906f'), (158, '#e0b184'), (180, '#c58c68'), (204, '#d8a67c'), (232, '#b17a5a'), (270, '#c2946e')]          # colour of the rock by height
TINT = dict(hor='#ffbf88', mid='#b0add9', zen='#3f74c2')                         # the first half hour of the day: deeper than the light that the models were baked with
CLEAR = (30000., 26500., 23000.)                                                 # how far one sees through the morning air (m), red, green, blue
K.A1 = 150.                                                                     # the pictures of the menu look further to the right than the trail: up to there, otherwise the cliffs would be mirrored in the middle of the picture
AM, EM = [(60., .37), (110., .84)], [(-10., .16), (20., .75)]                       # (angle, share of the picture up to there): azimuth, elevation
AIR = '#b5b1cf'                                                                 # thin air close by is lilac, far away it takes the colour of the horizon


def place(v, a, b, m): return np.interp(v, [a, *[q for q, _ in m], b], [0, *[t for _, t in m], 1])
def angle(t, a, b, m): return np.interp(t, [0, *[t for _, t in m], 1], [a, *[q for q, _ in m], b])
def row(e, h): return int((1 - place(e, K.E0, K.E1, EM)) * h)
def directions(w, h, jx=.5, jy=.5):
    a, e = np.meshgrid(np.radians(angle((np.arange(w) + jx) / w, K.A0, K.A1, AM)), np.radians(angle(1 - (np.arange(h) + jy) / h, K.E0, K.E1, EM))); return np.stack([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)], -1).astype(np.float32)


K.directions = directions                                                       # the clouds of sky.py as well


def st(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mx(a, b, t): return a + (b - a) * t[:, None]
def grid(n, cell, ox, oy): c = (np.arange(n) + .5) * cell - n * cell / 2; return np.meshgrid(c + ox, c + oy)
def noise2(X, Y, s, o, seed, ridged=False): P = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)]).astype(np.float32); return fbm(P / np.float32(s), 1.0, o, .5, seed, ridged=ridged).reshape(X.shape)


@nb.njit(cache=True, fastmath=True)
def rain(H, n, seed, steps, inertia, capacity, deposit, erode, evap, hard):
    """Drops that run downhill, take earth with them where they are fast and leave it where they slow down. hard: how firm the ground is (picture)."""
    np.random.seed(seed); N = H.shape[0]; bx = np.array([-2, -1, 0, 1, 2, -2, -1, 0, 1, 2, -2, -1, 0, 1, 2, -2, -1, 0, 1, 2, -2, -1, 0, 1, 2]); by = np.repeat(np.arange(-2, 3), 5); bw = np.maximum(0.0, 2.3 - np.sqrt(bx * bx + by * by + 0.0)); bw = bw / bw.sum()
    for _ in range(n):
        x = np.random.random() * (N - 8) + 4; y = np.random.random() * (N - 8) + 4; dx = dy = 0.0; v = 1.0; w = 1.0; s = 0.0
        for _ in range(steps):
            i, j = int(x), int(y); u, q = x - i, y - j; a, b, c, d = H[j, i], H[j, i + 1], H[j + 1, i], H[j + 1, i + 1]; gx = (b - a) * (1 - q) + (d - c) * q; gy = (c - a) * (1 - u) + (d - b) * u; h = (a * (1 - u) + b * u) * (1 - q) + (c * (1 - u) + d * u) * q
            dx = dx * inertia - gx * (1 - inertia); dy = dy * inertia - gy * (1 - inertia); l = math.sqrt(dx * dx + dy * dy)
            if l < 1e-6: break
            dx /= l; dy /= l; x2 = x + dx; y2 = y + dy
            if x2 < 3 or y2 < 3 or x2 > N - 5 or y2 > N - 5: break
            i2, j2 = int(x2), int(y2); u2, q2 = x2 - i2, y2 - j2; h2 = (H[j2, i2] * (1 - u2) + H[j2, i2 + 1] * u2) * (1 - q2) + (H[j2 + 1, i2] * (1 - u2) + H[j2 + 1, i2 + 1] * u2) * q2; dh = h2 - h; cap = max(-dh, .02) * v * w * capacity
            if s > cap or dh > 0:
                m = min(dh, s) if dh > 0 else (s - cap) * deposit; s -= m; H[j, i] += m * (1 - u) * (1 - q); H[j, i + 1] += m * u * (1 - q); H[j + 1, i] += m * (1 - u) * q; H[j + 1, i + 1] += m * u * q
            else:
                m = min((cap - s) * erode * hard[j, i], -dh)
                for k in range(25): H[j + by[k], i + bx[k]] -= m * bw[k]
                s += m
            v = math.sqrt(max(0.0, v * v - dh * 1.2)); v = min(v, 6.0); w *= 1 - evap; x, y = x2, y2


def course(X):
    """The middle of the valley: it swings from side to side, so that spurs from both sides stand one behind the other in the middle of the picture."""
    return 250 * np.sin(X / 640 - 1.15) * st(X, 300, 1100) * (1 - .35 * st(X, 2600, 5200)) + 90 * np.sin(X / 270 + .6) - 30


def valley():
    """The valley below the trail → height, how many cones stand where, what grows where (over 1: a row of poplars)."""
    X, Y = grid(NG, CELL, OX, OY); w1, w2 = (noise2(X, Y, 760, 4, 3) - .5) * 420, (noise2(X, Y, 760, 4, 4) - .5) * 420; Xw, Yw = X + w1, Y + w2; axis = course(X); d = np.abs(Yw - axis); half = 120 + .040 * np.clip(X, 0, 9000)
    s = np.clip((d - half) / 780, 0, 1); s = s * s * (3 - 2 * s); far = st(X, 4600, 7000); s = np.maximum(s, far * (.42 + .35 * noise2(X, Y, 1500, 3, 9))); up = s * (232 + 62 * (noise2(X, Y, 1500, 3, 5) - .5) * 2)
    spur = noise2(Xw, Yw, 430, 4, 6, True); up = up + (np.clip(spur, 0, 1) - .3) * 150 * np.clip(s * (1.25 - s) * 3.2, 0, 1); low = np.clip(noise2(Xw * .7, Yw, 210, 4, 7, True), 0, 1); up = up + low ** 1.5 * 70 * (1 - s) * st(noise2(X, Y, 520, 3, 8), .40, .58)          # spurs from both sides, whalebacks on the floor
    # hard layers stand as cliffs, soft ones lie flat between them
    k = up / 74.; i = np.floor(k); f = k - i; up = (i + np.clip(f * .55 + .45 * st(f, .52, .86), 0, 1)) * 74. * .5 + up * .5; H = (up + 10 * (noise2(X, Y, 320, 4, 10) - .5) + 4 * (noise2(X, Y, 60, 4, 11) - .5)).astype(np.float32)
    near = np.hypot(X, Y); H = np.where(near < 900, np.minimum(H, EYE - 62 - .05 * near), H).astype(np.float32); hard = (1.15 - .75 * st(np.mod(H / 74., 1.), .5, .8)).astype(np.float32); G = H / np.float32(CELL); rain(G, 2600000, 5, 72, .10, 5.0, .22, .22, .018, hard); H2 = G * np.float32(CELL); H = .15 * H + .85 * H2; H = nd.gaussian_filter(H, .55)
    base = st(-s, -.46, -.02) * st(s, .0, .05); cones = (base * st(noise2(X, Y, 420, 3, 21), .42, .58) + .34 * st(noise2(X, Y, 240, 3, 22), .55, .64) * (1 - s)) * st(np.hypot(X, Y), 500, 800); gy, gx = np.gradient(H, CELL); g = np.hypot(gx, gy); flat = st(-g, -.42, -.14); cones = cones * st(-g, -.9, -.5); green = .62 * flat * st(-s, -.7, -.25) * st(noise2(X, Y, 300, 4, 23), .36, .54)
    q = np.abs(Y - axis - 46 * np.sin(X / 118 + 2 * noise2(X, Y, 500, 2, 24)) - 24); row = (q < 7) & (g < .5) & (noise2(X, Y, 210, 3, 25) > .44); green = np.where(row, 2.0, green); return H.astype(np.float32), cones.astype(np.float32), green.astype(np.float32)


def country():
    """What lies behind the valley: plains, table mountains with steep upper edges, low hills."""
    X, Y = grid(NF, CFAR, FX, FY); r = np.hypot(X, Y); w = (noise2(X, Y, 2600, 4, 31) - .5) * 1500; H = 60 + 90 * noise2(X, Y, 5200, 4, 32) + 40 * noise2(X, Y, 900, 4, 33)
    def mesa(x, y, a, b, h, turn, edge=420.):          # table mountain: middle, half axes, height
        c, q = math.cos(turn), math.sin(turn); u, v = (X - x) * c + (Y - y) * q, (Y - y) * c - (X - x) * q; d = (np.sqrt((u / a) ** 2 + (v / b) ** 2) - 1) * min(a, b) + w * .35 + (noise2(X, Y, 700, 4, 35, True) - .5) * -300; top = h * (.94 + .06 * noise2(X, Y, 1500, 3, 36)); cliff = st(-d, -60, 60) * .34; slope = np.clip(1 - np.maximum(d, 0) / (edge * 3.2), 0, 1) ** 1.7 * .66; return top * (cliff + slope)
    for m in ((8200, 2500, 2500, 760, 395, .10), (11800, -1500, 2300, 900, 430, -.12), (6900, 5200, 1500, 900, 380, .9), (14500, 5200, 3600, 1300, 520, .3), (8600, -5600, 2600, 800, 400, -.7), (17500, -900, 2600, 1300, 560, .15), (1500, 7600, 3000, 900, 390, .05), (-3600, 9500, 2600, 1200, 470, .2)): H = np.maximum(H, mesa(*m))
    H = H + 26 * (noise2(X, Y, 420, 4, 37) - .5) * st(H, 120, 260)
    d = np.hypot(X - VOLCANO[0], Y - VOLCANO[1]) / 1000 * (1 + .16 * (noise2(X, Y, 3600, 4, 38) - .5)); g = np.clip(noise2(X, Y, 1500, 5, 39, True), 0, 1); v = 2380 * np.exp(-(d / 5.0) ** 1.12) * (1 - .16 * g * st(d, .3, 2.5)) + 620 * np.exp(-((np.hypot(X - VOLCANO[0] + 900, Y - VOLCANO[1] - 3300) / 1500) ** 1.3)); H = np.maximum(H, v) + .12 * np.minimum(H, v)
    return np.where(r < 4000, np.minimum(H, 150), H).astype(np.float32)


@nb.njit(cache=True, fastmath=True)
def _bil(H, x, y, cell, ox, oy, out):
    n = H.shape[0]; u = (x - ox) / cell + n / 2 - .5; v = (y - oy) / cell + n / 2 - .5; i = int(math.floor(u)); j = int(math.floor(v))
    if i < 1 or j < 1 or i > n - 3 or j > n - 3: return np.float32(out)
    a, b = u - i, v - j; return (H[j, i] * (1 - a) + H[j, i + 1] * a) * (1 - b) + (H[j + 1, i] * (1 - a) + H[j + 1, i + 1] * a) * b


@nb.njit(cache=True, fastmath=True)
def _h2(i, j, s):
    q = (i * 374761393 + j * 668265263 + s * 1274126177) & 0xffffffff; q = ((q ^ (q >> 13)) * 1103515245) & 0xffffffff; return ((q ^ (q >> 16)) & 0xffff) / 65535.


@nb.njit(cache=True, fastmath=True)
def _things(x, y, F, G, V):
    """What stands on the ground: cones with hats on a jittered 24 m grid, trees and bushes on a 9 m grid, houses on a 15 m grid
    → (height above the ground, kind 1 cone 2 hat 3 tree 4 poplar 5 house, number)."""
    best, kind, idn = 0., 0., 0.
    if F > .02:
        for big in range(2):
            g = 24. if big == 0 else 74.; sd = big * 40; i0, j0 = int(math.floor(x / g)), int(math.floor(y / g))
            for j in range(j0 - 1, j0 + 2):
                for i in range(i0 - 1, i0 + 2):
                    r = _h2(i, j, 1 + sd)
                    if r > (F if big == 0 else F * .60): continue
                    q = _h2(i, j, 4 + sd); h = (7. + 15. * q * q + 6. * F) if big == 0 else 22. + 24. * q * q; cx = (i + .5 + (_h2(i, j, 2 + sd) - .5) * .75) * g; cy = (j + .5 + (_h2(i, j, 3 + sd) - .5) * .75) * g; R = h * ((.44 + .18 * _h2(i, j, 5 + sd)) if big == 0 else .50 + .16 * _h2(i, j, 5 + sd)); dx, dy = x - cx, y - cy
                    if abs(dx) > R * 1.6 or abs(dy) > R * 1.6: continue
                    t = q * 44.; c, s = math.cos(t), math.sin(t); u, v = (dx * c + dy * s) / 1.22, (dy * c - dx * s) * 1.12; a = math.atan2(v, u); d = math.hypot(u, v) / R * (1 + .11 * math.sin(a * 5 + q * 40) + .06 * math.sin(a * 11 + q * 90))
                    if big: d = min(d, math.hypot(u - R * .50, v + R * .12) / (R * .66), math.hypot(u + R * .55, v - R * .10) / (R * .54))
                    if d >= 1: continue
                    hat = _h2(i, j, 6 + sd) < (.5 if big == 0 else .3); e = 1 - d; z = h * (e * .78 + .22 * e * e * (3 - 2 * e)); k = 1.
                    if hat and d < .19: z = h * (.79 + .20 * math.sqrt(max(0., 1 - (d / .19) ** 2))); k = 2.
                    elif hat and d < .28: z = min(z, h * .69)
                    if z > best: best = z; kind = k; idn = q
    if G > .02:
        g = 8.5; i0, j0 = int(math.floor(x / g)), int(math.floor(y / g))
        for j in range(j0 - 1, j0 + 2):
            for i in range(i0 - 1, i0 + 2):
                r = _h2(i, j, 11); line = G > 1.
                if r > (.58 if line else G * .5): continue
                pop = line or _h2(i, j, 14) < .025; cx = (i + .5 + (_h2(i, j, 12) - .5) * .6) * g; cy = (j + .5 + (_h2(i, j, 13) - .5) * .6) * g; h = (8. + 9. * _h2(i, j, 15)) if pop else (2.2 + 2.6 * _h2(i, j, 15)); R = 1.05 + .45 * _h2(i, j, 17) if pop else h * .66; d = math.hypot(x - cx, y - cy) / R
                if d >= 1: continue
                z = h * (1 - d ** (1.5 if pop else 2.6)) ** (.95 if pop else .6) * (1 - .18 * _h2(int(x * 1.7), int(y * 1.7), 18) if pop else 1.)
                if z > best: best = z; kind = 4. if pop else 3.; idn = _h2(i, j, 16)
    if V > .02:
        g = 15.; i0, j0 = int(math.floor(x / g)), int(math.floor(y / g)); r = _h2(i0, j0, 21)
        if r < V:
            u, v = x - i0 * g, y - j0 * g; a, b = 1.5 + 3 * _h2(i0, j0, 22), 1.5 + 3 * _h2(i0, j0, 23)
            if a < u < g - b and b < v < g - a:
                z = 4. + 6. * _h2(i0, j0, 24) + (3. if u > 7.5 and _h2(i0, j0, 25) < .4 else 0.)
                if z > best: best = z; kind = 5.; idn = r / max(V, .01)
    return best, kind, idn


@nb.njit(cache=True, fastmath=True)
def _ground(Hn, Hf, x, y):
    a = max(abs(x - OX), abs(y - OY)) / (NG * CELL / 2); k = min(max((a - .86) / .12, 0.), 1.); k = k * k * (3 - 2 * k)
    if k >= 1: return _bil(Hf, x, y, CFAR, FX, FY, 60.)
    n = _bil(Hn, x, y, CELL, OX, OY, 60.); return n if k <= 0 else n * (1 - k) + _bil(Hf, x, y, CFAR, FX, FY, 60.) * k


@nb.njit(parallel=True, cache=True, fastmath=True)
def trace(Hn, Hf, Fo, Gr, Vi, D, far):
    """First hit of every ray → distance (-1: sky), height of the thing, its kind and number."""
    n = len(D); o = np.zeros((n, 4), np.float32)
    for k in nb.prange(n):
        dx, dy, dz = D[k]; t = 330.; hit = False; p = 0.
        while t < far:
            x, y, z = dx * t, dy * t, EYE + dz * t
            if z > 2450 and dz > 0: break
            e = z - _ground(Hn, Hf, x, y)
            if e < 48 and t < 6200:
                F = _bil(Fo, x, y, CELL, OX, OY, 0.); G = _bil(Gr, x, y, CELL, OX, OY, 0.); V = _bil(Vi, x, y, CELL, OX, OY, 0.); q, kd, w = _things(x, y, F, G, V)
                if e < q: hit = True; o[k, 1] = q; o[k, 2] = kd; o[k, 3] = w; break
                if e < 0: hit = True; break
                p = t; t += max(.5 + t * .00035, (e - 47) * .5)
            else:
                if e < 0: hit = True; break
                p = t; t += max(1.2 + t * .0008, (e - 46) * .5 if t < 6200 else e * .5)
        if hit and o[k, 2] == 0:                                                # the exact place on bare ground
            a, b = p, t
            for _ in range(7):
                m = .5 * (a + b)
                if EYE + dz * m < _ground(Hn, Hf, dx * m, dy * m): b = m
                else: a = m
            t = b
        o[k, 0] = t if hit else -1
    return o


@nb.njit(cache=True, fastmath=True)
def _full(Hn, Hf, Fo, Gr, Vi, x, y, far):
    h = _ground(Hn, Hf, x, y)
    if far: return h
    q, kd, w = _things(x, y, _bil(Fo, x, y, CELL, OX, OY, 0.), _bil(Gr, x, y, CELL, OX, OY, 0.), _bil(Vi, x, y, CELL, OX, OY, 0.)); return h + q


@nb.njit(parallel=True, cache=True, fastmath=True)
def shade(Hn, Hf, Fo, Gr, Vi, P, T, L):
    """Slope of what was hit, sun past hills and cones (soft with the distance), openness to the sky → (gx, gy, sun, open)."""
    n = len(P); o = np.ones((n, 4), np.float32)
    for k in nb.prange(n):
        x, y, z = P[k]; far = T[k] > 6200; e = .9 + T[k] * .0006 if not far else 18.; o[k, 0] = (_full(Hn, Hf, Fo, Gr, Vi, x + e, y, far) - _full(Hn, Hf, Fo, Gr, Vi, x - e, y, far)) / (2 * e); o[k, 1] = (_full(Hn, Hf, Fo, Gr, Vi, x, y + e, far) - _full(Hn, Hf, Fo, Gr, Vi, x, y - e, far)) / (2 * e)
        t = 1.5 if not far else 30.; m = 1.
        while t < 2600:
            q = z + .8 + L[2] * t - _full(Hn, Hf, Fo, Gr, Vi, x + L[0] * t, y + L[1] * t, far or t > 120); m = min(m, .5 + q / (t * .035 + .5))
            if m <= 0: break
            t += max(1.6 if t < 120 else 12., q * .6)
        o[k, 2] = max(0., m); s = 0.
        for i in range(8):
            a = i * .7854 + .39; b = 0.
            for d in (4., 11., 28., 70., 170.):
                q = (_full(Hn, Hf, Fo, Gr, Vi, x + math.cos(a) * d, y + math.sin(a) * d, far or d > 30) - z) / d; b = max(b, q)
            s += 1 / (1 + b * b)
        o[k, 3] = s / 8
    return o


@nb.njit(parallel=True, cache=True, fastmath=True)
def fog(M, P, T, D, deep):
    """Mist on the floor of the valley between the eye and every point: M: how much lies where."""
    n = len(T); o = np.zeros(n, np.float32)
    for k in nb.prange(n):
        s = 0.; N = 28
        for i in range(N):
            t = T[k] * ((i + .5) / N); z = EYE + D[k, 2] * t; s += math.exp(-max(z - 8., 0.) / deep) * _bil(M, D[k, 0] * t, D[k, 1] * t, 16., 5000., 0., .35)
        o[k] = s * T[k] / N
    return o


def low_sun(az, el): a, e = math.radians(az), math.radians(el); return np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)], np.float32)          # the far land is lit a little more from the side than the models: its shapes come out better


def air(look, D, T):
    """Colour of the air in front of something T metres away."""
    s = np.clip(D @ look.dir.astype(np.float32), 0, 1); hz = look.hor * look.power * (.84 + .42 * look.glow * s[:, None] ** 4) * np.array([1.0, .97, .97], np.float32); return mx(hz, np.broadcast_to(lin(AIR) * look.power * 1.02, hz.shape), (.80 * np.exp(-T / 6500.) + .10) * (1 - .6 * s ** 3)).astype(np.float32)


def streaks(look, dirs):
    """Long thin clouds that the first sun lights from below: rose, towards the sun gold → colour, how dense."""
    e = np.maximum(dirs[:, 2], .012); t = 5200 / (e + .02); a = math.radians(24); x, y = dirs[:, 0] * t, dirs[:, 1] * t; u, v = x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a); P = np.column_stack([u / 26000, v / 5200, np.zeros(len(u))]).astype(np.float32); w = fbm(P * np.float32(.9), 1.0, 3, .5, 81) - .5; P[:, 1] += w * 1.2; q = fbm(P, 1.0, 6, .56, 82); m = fbm(P * np.array([.45, .30, 1], np.float32), 1.0, 2, .5, 83)
    k = np.clip((q + .75 * (m - .5) - .50) * 3.4, 0, 1) ** 1.35 * st(dirs[:, 2], .012, .09) * (1 - .6 * st(dirs[:, 2], .35, .75)); s = np.clip(dirs @ look.dir.astype(np.float32), 0, 1); c = mx(np.broadcast_to(lin('#ffb8a2'), dirs.shape), lin('#ffd9a0'), s ** 3) * look.power * (1.12 + .8 * s ** 4)[:, None]; return c.astype(np.float32), (k * .74).astype(np.float32)


PAL = ['#c8202c', '#e8641c', '#f5b81e', '#1c4f9c', '#1f8f95', '#6b2f86', '#f3ead8', '#17305e', '#3f8a3c', '#d43f74', '#f08a24', '#8f1a2c']
DRESS = [(0, 3), (0, 6), (2, 7), (1, 2, 0), (3, 6), (4, 6, 2), (5, 2), (9, 6, 5), (0, 2, 3), (7, 10), (8, 2, 6), (11, 6, 2), (3, 2, 0), (1, 5, 2), (6, 0), (4, 7, 6), (10, 0, 6), (2, 0), (7, 0, 6), (9, 2)]


@nb.njit(cache=True, fastmath=True)
def _cloth(y, th, kind, n):
    """Which colour of its dress a balloon has at height y, angle th."""
    g = th / 6.2832
    if kind == 0: return int(math.floor(g * 12)) % n
    if kind == 1: return int(math.floor(g * 24)) % n
    if kind == 2: q = g * 12 - math.floor(g * 12); return int(math.floor((y + 1.5) * 2.6 + abs(q - .5) * 1.3)) % n
    if kind == 3: return 1 if abs(y + .02) < .20 else (n - 1 if y > .62 or y < -1.0 else 0)
    if kind == 4: return int(math.floor(g * 8 + (y + 2) * 1.5)) % n
    if kind == 5: return (int(math.floor(g * 16)) + int(math.floor((y + 2) * 3.6))) % n
    if kind == 6: return (n - 1 if y > .45 else (int(math.floor(g * 16)) % 2 if y > -.55 else 0))
    return 0 if y > -.35 + .25 * math.sin(g * 6.2832 * 6) else 1


@nb.njit(parallel=True, cache=True)
def _balloons(img, B, C, sun, amb, L, hz, AX, EY):
    """B: azimuth, elevation, radius (degrees), kind, colours, turn, haze, fire, first row of its colours. AX, EY: angles of the pixels' borders. Every pixel 5 x 5 times."""
    H, W, _ = img.shape
    for r in nb.prange(H):
        for b in range(len(B)):
            az, el, R, kind, n, turn, T, fire, first = B[b]
            if EY[r + 1] > el + R * 1.1 or EY[r] < el - R * 2.3: continue
            a = math.radians(az); lr = L[0] * math.cos(a) - L[1] * math.sin(a); lf = -(L[0] * math.sin(a) + L[1] * math.cos(a)); lu = L[2]          # the sun: to the right of the balloon, towards us, up
            sx = 1 / max(.2, math.cos(math.radians(el)))
            for c in range(max(0, np.searchsorted(AX, az - R * sx * 1.1) - 1), min(W, np.searchsorted(AX, az + R * sx * 1.1) + 1)):
                o0 = o1 = o2 = al = 0.
                for i in range(5):
                    for j in range(5):
                        x = (AX[c] + (i + .5) / 5 * (AX[c + 1] - AX[c]) - az) / R / sx; y = (EY[r] + (j + .5) / 5 * (EY[r + 1] - EY[r]) - el) / R; k0 = k1 = k2 = 0.; hit = 0.
                        if y > .93 or y < -2.06: continue
                        if y >= -1.45:
                            if y > 0: w = math.sqrt(max(0., 1 - (y / .93) ** 2)); ny = (y / .93) / .93
                            else: q = -y / 1.45; w = 1 - .84 * q ** 1.8; ny = -.84 * 1.8 * q ** .8 / 1.45 * .8
                            if abs(x) < w:
                                sn = x / w; cs = math.sqrt(max(0., 1 - sn * sn)); th = math.atan2(sn, cs) + turn; col = C[int(first) + _cloth(y, th % 6.2832, int(kind), int(n))]; gr = math.cos(th * 24); nx, nz = (sn * w if y > 0 else sn), (cs * w if y > 0 else cs); l = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6; nx /= l; ny1 = ny / l; nz /= l; dif = max(0., nx * lr + nz * lf + ny1 * lu); thr = .5 + .5 * (nx * lr * 1.1 + ny1 * .35); edge = .86 + .14 * gr; hit = 1.
                                for ch in range(3):
                                    q = col[ch]; v = q * (amb[ch] * (.62 + .38 * ny1) + sun[ch] * (1.05 * dif + .30 * thr * thr * (.35 + .65 * q))) * edge
                                    if fire > 0: v += q * fire * (2.6, 1.15, .35)[ch] * math.exp(-max(0., y + 1.45) * 1.25)
                                    if ch == 0: k0 = v
                                    elif ch == 1: k1 = v
                                    else: k2 = v
                        elif y < -1.80 and y > -1.98 and abs(x) < .15: hit = 1.; k0, k1, k2 = .16 * (amb[0] + .4), .10 * (amb[1] + .3), .07 * (amb[2] + .2)
                        elif y >= -1.80 and abs(abs(x) - .145) < .018: hit = .6; k0 = k1 = k2 = .06
                        if fire > 0 and y < -1.40 and y > -1.72 and abs(x) < .05: hit = 1.; k0, k1, k2 = 9. * fire, 5.5 * fire, 2. * fire
                        o0 += k0 * hit; o1 += k1 * hit; o2 += k2 * hit; al += hit
                if al > 0:
                    al /= 25; e = math.exp(-T); d = .9 * e
                    for ch in range(3): v = (o0, o1, o2)[ch] / 25; img[r, c, ch] = img[r, c, ch] * (1 - al) + v * e + hz[b, ch] * (1 - e) * al


def balloons(look, img):
    """The balloons of the morning, everything from 700 m on: most of them where the trail looks, a few higher up, single ones to the left."""
    H, W, _ = img.shape; r = np.random.default_rng(77); C = np.array([lin(PAL[i]) for d in DRESS for i in d], np.float32); first = np.cumsum([0] + [len(d) for d in DRESS]); out = []; near = []
    # those that carry the picture: azimuth, elevation, distance, fire
    for a, e, d, f in ((83.2, 5.0, 720, .0), (96.4, 7.6, 900, .5), (89.6, 2.6, 1250, .0), (101.8, 2.2, 1050, .0), (77.0, 9.4, 1150, .0), (92.8, 11.6, 1500, .0), (86.6, .0, 1900, .8), (71.0, 3.4, 980, .0), (108.5, 8.2, 1000, .0), (99.0, 13.8, 1800, .0), (62.0, 7.0, 1150, .4), (116.0, 4.4, 1300, .0), (48.0, 10.5, 1000, .0), (22.0, 8.0, 1200, .0), (4.0, 12.5, 1000, .0), (-17.0, 9.0, 1250, .0), (127.0, 9.5, 1100, .0), (137.5, 6.0, 1500, .0), (143.0, 12.5, 1250, .0)): near.append((a, e, d, f))
    def free(a, e, R): return all(math.hypot((a - b[0]) * math.cos(math.radians(e)), e + .5 * R - b[1] - .5 * b[2]) > (R + b[2]) * 1.12 + .12 for b in out)
    for a, e, d, f in near: out.append((a, e, math.degrees(8.6 / d), d, f))
    n = 0
    for _ in range(9000):
        if n >= 100: break
        q = r.random(); d = 1300 + 5200 * r.random() ** .8; a = 90 + r.normal(0, 9.5) if q < .62 else r.uniform(-30, 148); e = r.normal(1.6, 3.4) * (1.0 if d < 3500 else .72) + .4 + (6 * r.random() ** 2 if r.random() < .22 else 0); R = math.degrees(8.6 * r.uniform(.85, 1.12) / d)
        if e < -5.5 or a > 148 or a < -34 or not free(a, e, R): continue
        out.append((a, e, R, d, r.uniform(.5, .9) if r.random() < .10 else 0)); n += 1
    out.sort(key=lambda b: -b[3]); B = []; last = [-1, -1, -1]
    for a, e, R, d, f in out:
        k = r.integers(len(DRESS))
        while k in last: k = r.integers(len(DRESS))
        last = last[1:] + [k]; B.append((a, e, R, r.choice([0, 0, 1, 2, 3, 4, 5, 6, 7]), len(DRESS[k]), r.uniform(0, 6.28), max(0, d - 350) / 9500, f, first[k]))
    B = np.array(B, np.float64); a, e = np.radians(B[:, 0]), np.radians(B[:, 1]); D = np.column_stack([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)]).astype(np.float32); hz = air(look, D, np.array([b[3] for b in out], np.float32)); _balloons(img, B, C, look.sun.astype(np.float32) / 3.1, ((look.zen * .30 + look.mid * .45 + look.hor * .45) * look.power * .95).astype(np.float32), look.dir.astype(np.float32), hz, angle(np.arange(W + 1) / W, K.A0, K.A1, AM), angle(1 - np.arange(H + 1) / H, K.E0, K.E1, EM)); return len(B)


def land(look, w, h, y0):
    """Rows y0 … h → (which pixels, colour, distance)."""
    t0 = time.time(); cache = os.environ.get('CACHE')          # a folder: keeps the ground while working on the colours
    if cache and os.path.exists(cache + '/ground.npz'): z = np.load(cache + '/ground.npz'); Hn, Fo, Gr, Hf = z['a'], z['b'], z['c'], z['d']
    else:
        Hn, Fo, Gr = valley(); Hf = country()
        if cache: np.savez(cache + '/ground.npz', a=Hn, b=Fo, c=Gr, d=Hf)
    print(f'terrain {time.time() - t0:.0f} s', flush=True); X, Y = grid(NG, CELL, OX, OY); gy, gx = np.gradient(Hn, CELL); flat = st(-np.hypot(gx, gy), -.30, -.10); Vi = (np.exp(-(((X - 2250) / 230) ** 2 + ((Y - 330) / 190) ** 2) * 1.2) * 1.5 + np.exp(-(((X - 3300) / 300) ** 2 + ((Y + 420) / 220) ** 2) * 1.2) * 1.3).clip(0, .85) * flat; Gr = np.where((Vi > .15) & (Gr < 1), Gr * .3, Gr).astype(np.float32); Vi = Vi.astype(np.float32); Fo = np.where(Vi > .1, 0, Fo).astype(np.float32)
    lap = nd.gaussian_filter(Hn, 6) - Hn; D = K.directions(w, h).reshape(h, w, 3)[y0:].reshape(-1, 3).astype(np.float32); o = trace(Hn, Hf, Fo, Gr, Vi, D, 33000.); print(f'traced {time.time() - t0:.0f} s', flush=True); t, hh, kd, num = o.T; on = np.nonzero(t > 0)[0]; T = t[on]; D = D[on]; P = (D * T[:, None] + np.array([0, 0, EYE], np.float32)).astype(np.float32); hh, kd, num = hh[on], kd[on], num[on]; L = low_sun(140., 19.); sh = shade(Hn, Hf, Fo, Gr, Vi, P, T, L); print(f'shaded {time.time() - t0:.0f} s', flush=True); q3 = P; f = lambda s, k, sd, r=False: fbm(q3 / np.float32(s), 1.0, k, .55, sd, ridged=r)
    g = np.column_stack([-sh[:, 0], -sh[:, 1], np.ones(len(on))]).astype(np.float32); slp = np.hypot(sh[:, 0], sh[:, 1]); near = st(-T, -5200, -1500); e = 1.1 * near * st(slp, .15, .6); g[:, 0] += (f(9, 4, 44) - .5) * e * 1.6; g[:, 1] += (f(9, 4, 45) - .5) * e * 1.6; N = g / np.linalg.norm(g, axis=1, keepdims=True); sun = np.clip(N @ L, 0, 1) * sh[:, 2]; op = sh[:, 3]
    z = P[:, 2] - np.where((kd == 1) | (kd == 2), hh * .45, 0); lay = z + (f(620, 3, 50) - .5) * 96 + (f(170, 3, 51) - .5) * 26 + .012 * P[:, 0]; ks = [k for k, _ in LAYERS]; cs = np.array([lin(c) for _, c in LAYERS]); al = np.stack([np.interp(lay + 1.8 * np.sin(lay * .6 + 7 * f(90, 2, 57)), ks, cs[:, i]) for i in range(3)], -1).astype(np.float32); al = al * (.90 + .055 * np.sin(lay * .95 + 11 * f(75, 3, 52)) * st(f(130, 3, 58), .42, .62) * near + .24 * (f(38, 5, 53) - .5) + .16 * (f(7, 4, 54) - .5) * near)[:, None]
    u, v = (P[:, 0] - OX) / CELL + NG / 2 - .5, (P[:, 1] - OY) / CELL + NG / 2 - .5; S = lambda im: nd.map_coordinates(im, [v, u], order=1, mode='constant').astype(np.float32); inn = (np.abs(P[:, 0] - OX) < NG * CELL * .47) & (np.abs(P[:, 1] - OY) < NG * CELL * .47); gr = np.where(inn, S(Gr), 0); ga = np.where(inn, S(lap.astype(np.float32)), 0); bare = (kd == 0)
    fl = st(-slp, -.40, -.12); al = np.where(bare[:, None], mx(al, lin('#c2a376') * (.82 + .36 * f(22, 4, 61))[:, None], fl * .72), al)          # ash and dry grass on the flat parts, fields and vineyards on the floor
    fd = np.zeros((len(on), 2), np.float32); a = .35; _fields(P[:, 0] * math.cos(a) - P[:, 1] * math.sin(a), P[:, 0] * math.sin(a) + P[:, 1] * math.cos(a), 92., fd); pa = np.abs(f(420, 3, 65) - .5); al = np.where(bare[:, None], mx(al, lin('#ead7b4'), st(-pa, -.0052, -.0022) * fl * near * .8), al); cols = np.array([lin(q) for q in ('#cbab74', '#a8945a', '#96904e', '#d6bb88', '#b4845a', '#8a8748', '#c6a274', '#a59a58')]); fc = cols[(fd[:, 0] * 7.99).astype(int)]; rows = .5 + .5 * np.sin((P[:, 0] * np.cos(fd[:, 0] * 7) + P[:, 1] * np.sin(fd[:, 0] * 7)) * 1.6); fc = fc * (1 - .34 * rows * (T < 2600) * (fd[:, 0] > .3))[:, None]; fc = mx(fc, lin('#8b7a4e'), st(-fd[:, 1], -7, -2) * .8); fk = st(gr, .25, .5) * fl * bare; al = mx(al, fc, fk * .92)
    al = np.where(bare[:, None], mx(al, lin('#857a4c'), st(f(7, 4, 62) * .62 + f(48, 3, 64) * .38 + ga * .022, .53, .66) * st(-slp, -1.0, -.5) * .62 * st(-T, -6500, -2500)), al)          # scrub in the gutters
    al = np.where((kd == 2)[:, None], lin('#80685a') * (.75 + .5 * num[:, None]), al); al = np.where((kd == 1)[:, None], al * (1.04 - .14 * st(-hh, -8, 0))[:, None], al); tr = (kd == 3) | (kd == 4); lf = np.array([lin(q) for q in ('#6f7038', '#87803e', '#a8853c', '#8f8d4c', '#b9893f', '#7b7a40')])[(num * 5.99).astype(int)]; lf = np.where((kd == 4)[:, None], mx(np.broadcast_to(lin('#6f7238'), al.shape), lin('#ab9246'), num), lf); al = np.where(tr[:, None], lf * (.60 + .5 * np.clip(hh / np.where(kd == 4, 14, 4), 0, 1))[:, None], al); al = np.where((kd == 5)[:, None], mx(np.broadcast_to(lin('#e2c9a6'), al.shape), lin('#cfa684'), num), al)
    snow = st(T, 17500, 20000) * st(P[:, 2] + 700 * (f(2600, 4, 63) - .5) - 500 * st(slp, .5, 1.1), 900, 1350); al = mx(al, lin('#9a8f98'), st(T, 17500, 20000) * .8); al = mx(al, lin('#f4f1f4'), snow); L2 = (look.sun / math.pi).astype(np.float32); sl = np.where(tr, .5 * sun + .30 * sh[:, 2], sun); amb = (look.zen * .42 + look.mid * .42 + look.hor * .30) * look.power * .78; back = look.sun / math.pi * L[2] * lin('#e0b48e') * .34; c = al * (L2 * sl[:, None] * 1.10 + (amb * (.55 + .45 * N[:, 2:3]) + back * (1 - .5 * N[:, 2:3])) * op[:, None] ** 1.3)
    al2 = st(slp, .35, .9) * (T > 6200); c = mx(c, c * lin('#d8b8a8'), al2 * .4)
    # air: lilac close by, the peach of the horizon far away; mist in the hollows, bright where the sun stands behind it
    hz = air(look, D, T); v = st(T, 17500, 23500); T2 = np.where(T > 12000, 12000 + .06 * (T - 12000), T) * (1 - v) + 9000 * v; hz = mx(hz, np.broadcast_to(lin('#c3bfe0') * look.power * 1.02, hz.shape), v * .50); ex = np.exp(-np.stack([(T2 - 350).clip(0) / q for q in CLEAR], -1)); c = c * ex + hz * (1 - ex)          # the volcano stands out clearer than the air would allow
    MX, MY = grid(640, 16., 5000., 0.); M = (st(noise2(MX, MY, 800, 4, 71), .36, .62) * st(np.hypot(MX, MY), 900, 1900) * (.35 + .65 * st(-np.abs(MY - course(MX)), -700, -250))).astype(np.float32); m = 1 - np.exp(-fog(M, P, T, D, 24.) / 520.); s = np.clip(D @ look.dir.astype(np.float32), 0, 1); mc = look.hor * look.power * (1.06 + .85 * s[:, None] ** 3) * np.array([1.0, .985, .98], np.float32); c = c * (1 - m[:, None] * .86) + mc * m[:, None] * .86; print(f'painted {time.time() - t0:.0f} s', flush=True); return on, c.astype(np.float32), T


@nb.njit(parallel=True, cache=True)
def _fields(x, y, g, o):
    for k in nb.prange(len(x)):
        i0, j0 = int(math.floor(x[k] / g)), int(math.floor(y[k] / g)); a = b = 1e18
        for j in range(j0 - 1, j0 + 2):
            for i in range(i0 - 1, i0 + 2):
                cx, cy = (i + .5 + (_h2(i, j, 7) - .5) * .8) * g, (j + .5 + (_h2(i, j, 8) - .5) * .8) * g; d = abs(x[k] - cx) + abs(y[k] - cy) * 1.6
                if d < a: b = a; a = d; o[k, 0] = _h2(i, j, 9)
                elif d < b: b = d
        o[k, 1] = b - a


def main():
    a = sys.argv[1:]; dr = '--draft' in a; out = a[a.index('--out') + 1] if '--out' in a else os.path.join(ROOT, 'assets', 'sky', 'kapadokya.webp'); t = time.time(); look = Look('kapadokya'); look.hor, look.mid, look.zen = (lin(TINT[q]) for q in ('hor', 'mid', 'zen')); W, H = K.SIZE; k = 4 if dr else 1; w, h = W // k, H // k; img = K.paint(look, CLOUDS, (w, h), steps=40 if dr else 96); print(f'sky {time.time() - t:.0f} s', flush=True)
    img = np.stack([nd.gaussian_filter(img[..., c], .8 if dr else .5) for c in range(3)], -1); q = 2 if dr else 1; w2, h2 = W // q, H // q; img = nd.zoom(img, (h2 / h, w2 / w, 1), order=1, mode='nearest', grid_mode=True).astype(np.float32); y0 = row(9., h2); y1 = row(-.8, h2); d = K.directions(w2, h2).reshape(-1, 3)[:y1 * w2]; sc, sk = streaks(look, d); f = img[:y1].reshape(-1, 3); img[:y1] = (f * (1 - sk[:, None]) + sc * sk[:, None]).reshape(-1, w2, 3); on, c, T = land(look, w2, h2, y0); f = img[y0:].reshape(-1, 3).copy(); f[on] = c; img[y0:] = np.stack([nd.gaussian_filter(f.reshape(-1, w2, 3)[..., i], .5) for i in range(3)], -1); img = img.astype(np.float32); print(balloons(look, img), 'balloons', flush=True); p = tone(img, look.exposure)
    if q > 1: p = np.asarray(Image.fromarray((p * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255
    p = p + (np.random.default_rng(2).random((*p.shape[:2], 1)) - .5) / 255; os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); im = Image.fromarray((np.clip(p, 0, 1) * 255 + .5).astype(np.uint8)); im.save(out, 'WEBP', quality=84, method=5) if out.endswith('.webp') else im.save(out); print(f'{out}: {os.path.getsize(out) // 1024} KB, {time.time() - t:.0f} s', flush=True)


if __name__ == '__main__': main()
