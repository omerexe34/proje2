"""Sky picture of the mountain (assets/sky/uludag.webp): clouds of sky.py, in front of them a traced landscape: forested ridges one behind
the other (single firs on the ridge lines), a rocky summit with the last snow in its gullies, and far below on the right the wide plain.

    python tools/bake/kit_uludag_sky.py [--draft] [--out file]        (about 5 minutes)
World in metres: x = riding direction (azimuth 90), y = left of the rider, eye at (0, 0, EYE)."""
import math, os, sys, time
import numba as nb
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import sky as K
from kit_street_parts import C
from look import ROOT, Look, tone
from noise import fbm

EYE, CELL, HALF = 1700.0, 32.0, 32768.0                                         # height of the eye; heightmap: 2048 cells of 32 m
OX, OY = 14000.0, 0.0                                                           # centre of the map

# Fair weather clouds: wide and low with a flat, shaded base, many heads and torn, soft rims (tall and narrow ones with a hard skin looked like piled cubes)
WIDE = dict(size=(620., 1900.), tall=(.34, .72), lobes=(6, 12), kinds=9, n=5., near=5000., k=22., fray=1.25, soft=1.25, torn=.15)
HEAP = {'uludag': dict(WIDE), 'sarialan': dict(WIDE)}


QUALITY = 84      # of the picture file: the many single trees must not make it larger than it was


def _seg(X, Y, pts):
    """Mountain chain through pts (x, y, height, half width) → height above the plain."""
    H = np.zeros_like(X)
    for (x0, y0, h0, w0), (x1, y1, h1, w1) in zip(pts[:-1], pts[1:]): dx, dy = x1 - x0, y1 - y0; t = np.clip(((X - x0) * dx + (Y - y0) * dy) / (dx * dx + dy * dy), 0, 1); d = np.hypot(X - x0 - t * dx, Y - y0 - t * dy); h, w = h0 + (h1 - h0) * t, w0 + (w1 - w0) * t; q = d / w; H = np.maximum(H, h * (1 / (1 + (q * 1.25) ** 2) * .55 + .45 * np.clip(1 - q * .62, 0, 1)))
    return H


def terrain():
    n = 2048; c = (np.arange(n) + .5) * CELL - HALF; X, Y = np.meshgrid(c + OX, c + OY); P = np.column_stack([X.ravel(), Y.ravel(), np.zeros(n * n)]).astype(np.float32); f = lambda s, o, seed, ridged=False: fbm(P / s, 1.0, o, .5, seed, ridged=ridged).reshape(n, n) if ridged else fbm(P / s, 1.0, o, .5, seed).reshape(n, n); r = np.hypot(X, Y); w1, w2 = (f(3600, 4, 3) - .5) * 1500, (f(3600, 4, 4) - .5) * 1500; Xw, Yw = X + w1, Y + w2
    H = _seg(Xw, Yw, [(-14000, 11000, 1900, 4200), (-3000, 9000, 2080, 3600), (1500, 6600, 2230, 3200), (4300, 3300, 2260, 2600), (6000, 1250, 2500, 2100), (8600, 700, 1780, 2300), (12500, 900, 1050, 2600), (17000, 2600, 620, 2800)])
    H = np.maximum(H, _seg(Xw, Yw, [(1900, 3000, 1600, 1500), (3000, 900, 1440, 1400), (3700, -800, 1090, 1300), (4600, -2300, 640, 1500)])); H = np.maximum(H, _seg(Xw, Yw, [(5200, 1500, 1500, 1500), (6300, -500, 1010, 1400), (7200, -2100, 560, 1500)])); H = np.maximum(H, _seg(Xw, Yw, [(9500, 500, 1050, 1700), (10500, -2600, 480, 1900), (11500, -4500, 200, 2000)])); H = np.maximum(H, _seg(Xw, Yw, [(500, 2300, 1420, 1500), (1500, 1700, 1400, 1300), (2000, 500, 1210, 1300), (2400, -800, 860, 1200)]))
    H = np.maximum(H, _seg(Xw, Yw, [(30000, 9000, 700, 5000), (39000, 1000, 560, 5000), (44000, -9000, 760, 5000)]))  # hills behind the plain
    k = np.clip(H / 900, 0, 1); rd = f(2100, 7, 11, True); rd2 = f(620, 5, 12, True); H = H + k * ((rd - .5) * 620 + (rd2 - .5) * 170 + (f(5000, 4, 13) - .5) * 300) + 120; H = np.maximum(H, 118 + 26 * f(1500, 4, 14)); pk = np.exp(-(((X - 5950) / 900) ** 2 + ((Y - 1150) / 800) ** 2)); H = H + pk * 170 * f(420, 5, 15, True)
    lim = EYE - 60 - .16 * r; near = np.clip((1500 - r) / 700, 0, 1); H = np.where(r < 1500, np.minimum(H, lim * near + H * (1 - near)), H); return H.astype(np.float32)


@nb.njit(cache=True, fastmath=True)
def _bil(H, x, y):
    u = (x - OX + HALF) / CELL - .5; v = (y - OY + HALF) / CELL - .5; i = int(math.floor(u)); j = int(math.floor(v)); n = H.shape[0]
    if i < 1 or j < 1 or i > n - 3 or j > n - 3: return np.float32(120.)
    a, b = u - i, v - j; return (H[j, i] * (1 - a) + H[j, i + 1] * a) * (1 - b) + (H[j + 1, i] * (1 - a) + H[j + 1, i + 1] * a) * b


@nb.njit(cache=True, fastmath=True)
def _h2(i, j, s):
    q = (i * 374761393 + j * 668265263 + s * 1274126177) & 0xffffffff; q = ((q ^ (q >> 13)) * 1103515245) & 0xffffffff; return ((q ^ (q >> 16)) & 0xffff) / 65535.


@nb.njit(cache=True, fastmath=True)
def _tree(x, y, F):
    """Height of the firs above the ground and the number of the tree: cones on a jittered 8.5 m grid. F: how dense the forest is here."""
    g = 8.5; i0 = int(math.floor(x / g)); j0 = int(math.floor(y / g)); best = 0.; idn = 0.
    for j in range(j0 - 1, j0 + 2):
        for i in range(i0 - 1, i0 + 2):
            r = _h2(i, j, 1)
            if r > F: continue
            cx = (i + .5 + (_h2(i, j, 2) - .5) * .8) * g; cy = (j + .5 + (_h2(i, j, 3) - .5) * .8) * g; h = 10. + 10. * _h2(i, j, 4); R = 2.6 + .13 * h; d = math.hypot(x - cx, y - cy) / R
            if d < 1: z = h * (1 - d) + .8 * (_h2(int(x * 3), int(y * 3), 5) - .5); 
            else: continue
            if z > best: best = z; idn = _h2(i, j, 6)
    return best, idn


@nb.njit(parallel=True, cache=True, fastmath=True)
def trace(H, Fo, D, far):
    """First hit of every ray → distance, tree height, tree number."""
    n = len(D); o = np.zeros((n, 3), np.float32)
    for k in nb.prange(n):
        dx, dy, dz = D[k]; t = 260.; hit = False
        while t < far:
            x, y, z = dx * t, dy * t, EYE + dz * t
            if z > 2900 and dz > 0: break
            g = _bil(H, x, y); e = z - g
            if e < 22 and t < 9500:
                F = _bil(Fo, x, y); tr, q = (0., 0.) if F < .02 else _tree(x, y, F)
                if e < tr: hit = True; o[k, 1] = tr; o[k, 2] = q; break
                if e < 0: hit = True; break
                t += max(1.1, t * .0006, (e - 21) * .5)
            else:
                if e < 0: hit = True; break
                t += max(3., t * .0012, (e - 20) * .55 if t < 9500 else e * .5)
        o[k, 0] = t if hit else -1
    return o


@nb.njit(parallel=True, cache=True, fastmath=True)
def shadow(H, P, L, off):
    n = len(P); o = np.ones(n, np.float32)
    for k in nb.prange(n):
        t = 60.; m = 1.
        while t < 9000:
            z = P[k, 2] + off + L[2] * t; e = z - _bil(H, P[k, 0] + L[0] * t, P[k, 1] + L[1] * t); m = min(m, .5 + e / (t * .05 + 12))
            if m <= 0 or z > 2900: break
            t += max(24., e * .5)
        o[k] = max(0., m)
    return o


@nb.njit(parallel=True, cache=True, fastmath=True)
def under_trees(H, Fo, P, L, on):
    """Shadow that single trees and the rims of the forest throw on open ground near by: 1 = sun."""
    n = len(P); o = np.ones(n, np.float32)
    for k in nb.prange(n):
        if not on[k]: continue
        s = 1.2
        while s < 34.:
            x, y = P[k, 0] + L[0] * s, P[k, 1] + L[1] * s; F = _bil(Fo, x, y)
            if F >= .02:
                tr, q = _tree(x, y, F)
                if P[k, 2] + L[2] * s - _bil(H, x, y) < tr: o[k] = .12 if s > 2. else .7; break      # (.7: a ray that slipped between the tops on a crest: not a black pond)
            s += 1.4
    return o


@nb.njit(parallel=True, cache=True, fastmath=True)
def dots(x, y, g, seed, lx, ly, o):
    """One small round thing in some of the cells of a jittered grid → its number (0 … 1, -1 = none here), how far from its middle (0 … 1), how much it faces (lx, ly)."""
    for k in nb.prange(len(x)):
        i0, j0 = int(math.floor(x[k] / g)), int(math.floor(y[k] / g)); o[k, 0] = -1.; best = 1.
        for j in range(j0 - 1, j0 + 2):
            for i in range(i0 - 1, i0 + 2):
                dx, dy = x[k] - (i + .5 + (_h2(i, j, seed) - .5) * .9) * g, y[k] - (j + .5 + (_h2(i, j, seed + 1) - .5) * .9) * g; r = g * (.09 + .13 * _h2(i, j, seed + 2)); d = math.hypot(dx, dy) / r * (.86 + .3 * _h2(int(x[k] * 2), int(y[k] * 2), seed + 4))
                if d < best: best = d; o[k, 0] = _h2(i, j, seed + 3); o[k, 1] = d; o[k, 2] = (dx * lx + dy * ly) / r


def st(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mx(a, b, t): return a + (b - a) * t[:, None]


def landscape(look, w, h, y0, seed=1):
    """Rows y0 … h of the picture → colour, distance (-1 = sky)."""
    H = terrain(); gy, gx = np.gradient(H, CELL); sl = np.hypot(gx, gy); lap = nd.gaussian_filter(nd.laplace(nd.gaussian_filter(H, 1.2)), .8); n = 2048; c = (np.arange(n) + .5) * CELL - HALF; X, Y = np.meshgrid(c + OX, c + OY); P2 = np.column_stack([X.ravel(), Y.ravel(), np.zeros(n * n)]).astype(np.float32); nz = lambda s, o, seed: fbm(P2 / s, 1.0, o, .55, seed).reshape(n, n); glade = nz(1300, 5, 31); Fo = st(H, 260, 520) * st(-H + 230 * (glade - .5) * 2, -2010, -1860) * st(-glade, -.70, -.64) * st(-sl, -2.1, -1.5) * .97; open_ = st(H, 260, 520) * st(-H, -2060, -1890) * st(-sl, -1.9, -1.2)      # (open_: where trees could grow. Groups of them and single ones stand on the meadows too: bare, those hills looked like clay)
    Fo = np.maximum(Fo, open_ * np.maximum(.93 * st(nz(190, 4, 77), .565, .64), .030)).astype(np.float32)
    D = K.directions(w, h).reshape(h, w, 3)[y0:].reshape(-1, 3).astype(np.float32); t0 = time.time(); o = trace(H, Fo, D, 47000.); print(f'traced {time.time() - t0:.0f} s', flush=True); t, tr, tq = o.T; on = np.nonzero(t > 0)[0]; T = t[on]; P = D[on] * T[:, None] + np.array([0, 0, EYE], np.float32); u, v = (P[:, 0] - OX + HALF) / CELL - .5, (P[:, 1] - OY + HALF) / CELL - .5; S = lambda im, o_=1: nd.map_coordinates(im, [v, u], order=o_, mode='nearest').astype(np.float32); g = np.column_stack([-S(gx), -S(gy), np.ones(len(on))]); hh, slp, lp, fo = S(H), S(sl), S(lap), S(Fo); L = look.dir.astype(np.float32)
    q3 = P.astype(np.float32); f = lambda s, o_, sd: fbm(q3 / np.float32(s), 1.0, o_, .55, sd); rock = .55 * f(70, 6, 41) + .45 * f(15, 5, 46); crag = fbm(q3 * np.float32([1, 1, .45]) / np.float32(46), 1.0, 5, .55, 47, ridged=True); b1 = f(240, 5, 42); fine = f(18, 4, 43); g[:, 0] += (f(55, 5, 44) - .5) * 1.7 * st(slp, .3, .8); g[:, 1] += (f(55, 5, 45) - .5) * 1.7 * st(slp, .3, .8); [g.__setitem__((slice(None), a), g[:, a] + (f(13, 4, 48 + a) - .5) * 2.0 * st(slp, .4, .8)) for a in (0, 1)]; [g.__setitem__((slice(None), a), g[:, a] + ((f(44, 4, 85 + a) - .5) * .85 + (f(12, 3, 87 + a) - .5) * .50) * st(-T, -5200, -2600) * (1 - st(slp, .4, .8))) for a in (0, 1)]; N = g / np.linalg.norm(g, axis=1, keepdims=True); sh = shadow(H, P, L, 14.) * under_trees(H, Fo, q3, L, (T < 4200) & (tr[on] <= 0)); sun = np.clip(N @ L, 0, 1) * sh; tree = (tr[on] > 0) | ((T > 9500) & (fo > .3)); th = np.where(tr[on] > 0, tr[on] / 16, .6)
    late = bool(look.d.get('autumn')); m0, m1, m2 = ('#a08c4c', '#b89a5a', '#98894a') if late else ('#6f8a40', '#9c9a5c', '#6f8c40')      # meadows: straw in autumn
    al = mx(np.broadcast_to(C(m0), (len(on), 3)), C(m1), st(b1, .4, .7)); al = al * (.8 + .4 * fine)[:, None]; al = mx(al, C(m2), st(hh, 1900, 1500))
    # the open meadows from close by: drier and greener patches, paths of the grazing animals along the slope, juniper and rose bushes, blocks of stone
    nr = st(-T, -4200, -2300); v1, v2, v3 = f(58, 5, 81), f(6.5, 4, 82), f(150, 4, 84); al = al * (1 + ((v1 - .5) * .62 + (v2 - .5) * .75) * nr)[:, None]; al = mx(al, C('#c9ab66' if late else '#a9a866') * (.75 + .5 * v2)[:, None], st(v1 + .5 * (v2 - .5), .53, .63) * .55 * nr); al = mx(al, C('#6d6a30' if late else '#557a33') * (.75 + .5 * v2)[:, None], st(.5 * v3 + .5 * v1 + .4 * (v2 - .5), .53, .61) * .50 * nr)
    w_ = np.abs((hh * .55 + 1.7 * f(46, 3, 83)) % 1 - .5) * 2; al = al * (1 - .30 * st(w_, .66, .92) * st(slp, .10, .24) * st(-slp, -.95, -.6) * nr * (T < 1700) * st(v2, .30, .55))[:, None]; lh = L[:2] / max(1e-3, np.hypot(*L[:2])); dt = np.zeros((len(on), 3), np.float32)
    for cell, sd, few, many, cols, k_ in ((11., 91, .06, .62, ('#5b5a2a', '#8c5a26', '#4a5a2c') if late else ('#33502a', '#43632f', '#3c5a30'), 1.), (17., 101, .07, .40, ('#a8a196', '#948d82', '#b9b2a4'), 1.12)): dots(P[:, 0], P[:, 1], cell, sd, lh[0], lh[1], dt); has = (dt[:, 0] >= 0) & (dt[:, 0] < few + (many - few) * st(f(95, 4, sd + 9), .52, .66)); c1 = np.array([C(q) for q in cols])[(np.clip(dt[:, 0], 0, 1) * 97 % 3).astype(int)] * (k_ * (.78 + .50 * dt[:, 2]) * (.8 + .4 * v2))[:, None]; al = mx(al, c1, has * st(-dt[:, 1], -1., -.80) * nr); al = al * (1 - .45 * ((dt[:, 0] >= 0) & has) * st(dt[:, 1], .70, .95) * (dt[:, 2] < -.35) * nr)[:, None]
    rk = mx(np.broadcast_to(C('#6d6b68'), (len(on), 3)), C('#aaa294'), st(rock, .3, .7)); rk = rk * (.42 + .70 * rock + .45 * np.clip(crag, 0, 1))[:, None]; r_ = np.maximum(st(slp + (rock - .5) * .7 + (hh - 2050) / 900, .66, .90) * st(hh, 1700, 2000), st(slp + (rock - .5) * .8, 1.35, 1.65)); al = mx(al, rk, r_); sn = st(lp * .085 + (b1 - .5) * 1.3 + (hh - 2230) / 520 + (rock - .5) * .7, .42, .56) * st(hh, 2000, 2160); al = mx(al, C('#f4f7fb'), sn * .96)
    fields = _fields(P[:, 0], P[:, 1]); pl = st(-hh, -330, -190); al = mx(al, fields, pl); al = mx(al, C('#50723a') * (.8 + .5 * fine[:, None]), st(b1, .56, .64) * pl * .8)
    tc = mx(np.broadcast_to(C('#2a4425'), (len(on), 3)), C('#54713a'), tq[on]) * (.45 + 1.05 * np.clip(th, 0, 1.1))[:, None]; tc = mx(tc, C('#6f9a44') * np.ones(3), st(b1, .60, .70) * .45 * (tq[on] > .5))
    if late: k = tq[on] * 7.31 % 1; gold = np.where((k < .4)[:, None], C('#c98f2c'), np.where((k < .75)[:, None], C('#b8641f'), C('#d2ae42'))) * (.55 + .75 * np.clip(th, 0, 1.1))[:, None]; tc = mx(tc, gold, ((tq[on] * 3.17 % 1) < .12 + .68 * st(b1 + (f(60, 3, 71) - .5) * .5, .40, .60) * st(-hh, -1900, -1450)) * .92)
    al = np.where(tree[:, None], tc, al); sun = np.where(tree, (.35 + .65 * sun / max(.2, L[2])) * sh * L[2] * (.55 + .6 * np.clip(th, 0, 1)), sun); cs = st(fbm(np.column_stack([P[:, 0] + 900, P[:, 1], 0 * T]).astype(np.float32) / 2600, 1.0, 4, .5, 51), .50, .62); sun = sun * (1 - .62 * cs * (T > 1500)); amb = (look.zen * .5 + look.mid * .4 + look.hor * .15) * look.power * .55; c_ = al * (look.sun / math.pi * sun[:, None] + amb * (.6 + .4 * N[:, 2:3])); d_ = D[on]; ex = np.exp(-(T / np.array([[38000.], [29000.], [20500.]])).T * (.55 + .75 * st(-P[:, 2], -1700, -200))[:, None]); hz = (look.hor * .50 + look.mid * .55) * look.power * (1 + .12 * np.clip(d_ @ L, 0, 1)[:, None]); c_ = c_ * ex + hz * (1 - ex); return on, c_.astype(np.float32), T


@nb.njit(parallel=True, cache=True)
def _fcell(x, y, g, o):
    for k in nb.prange(len(x)):
        i0, j0 = int(math.floor(x[k] / g)), int(math.floor(y[k] / g)); a = b = 1e18
        for j in range(j0 - 1, j0 + 2):
            for i in range(i0 - 1, i0 + 2):
                cx, cy = (i + .5 + (_h2(i, j, 7) - .5) * .8) * g, (j + .5 + (_h2(i, j, 8) - .5) * .8) * g; d = abs(x[k] - cx) + abs(y[k] - cy) * 1.5
                if d < a: b = a; a = d; o[k, 0] = _h2(i, j, 9)
                elif d < b: b = d
        o[k, 1] = b - a


def _fields(x, y):
    """Patchwork of fields in the plain, with villages and lanes."""
    a = .5; X, Y = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a); o = np.zeros((len(x), 2), np.float32); _fcell(X, Y, 620., o); cols = np.array([C(q) for q in ('#c9b46a', '#8faa4e', '#6d9444', '#d8c98a', '#a7a558', '#5f8a42', '#b99a5c', '#94b45c')]); c = cols[(o[:, 0] * 7.99).astype(int)] * .85; e = st(-o[:, 1], -50, -20); c = mx(c, C('#4f7038'), e * .7); q = fbm(np.column_stack([x, y, 0 * x]).astype(np.float32) / 3800, 1.0, 3, .5, 61); i, j = np.floor(X / 60).astype(np.int64), np.floor(Y / 60).astype(np.int64); r = (np.abs(np.sin(i * 12.9898 + j * 78.233) * 43758.5453) % 1); vil = st(q, .60, .66) * (r > .55); return mx(c, np.where((r > .8)[:, None], C('#efe6d8'), C('#c07a58')), vil * .85)


def main():
    a = sys.argv[1:]; dr = '--draft' in a; name = a[0] if a and a[0][0] != '-' else 'uludag'; out = a[a.index('--out') + 1] if '--out' in a else os.path.join(ROOT, 'assets', 'sky', name + '.webp'); t = time.time(); look = Look(name); W, H = K.SIZE; k = 4 if dr else 1; w, h = W // k, H // k; air = K.air(look); air = {**air, 'heap': {**air['heap'], **HEAP.get(name, {})}}; img = K.paint(look, air, (w, h), steps=40 if dr else 96); print(f'sky {time.time() - t:.0f} s', flush=True); img = np.stack([nd.gaussian_filter(img[..., c], .8 if dr else .5) for c in range(3)], -1); q = 2 if dr else 1; w2, h2 = W // q, H // q; img = nd.zoom(img, (h2 / h, w2 / w, 1), order=1, mode='nearest', grid_mode=True).astype(np.float32); y0 = int((K.E1 - 17.) / (K.E1 - K.E0) * h2); on, c, T = landscape(look, w2, h2, y0); f = img[y0:].reshape(-1, 3).copy(); f[on] = c; f = f.reshape(-1, w2, 3); m = np.zeros(f.shape[:2], bool); m.reshape(-1)[on] = True; ff = np.stack([nd.gaussian_filter(f[..., i], .55) for i in range(3)], -1); img[y0:] = ff; p = tone(img, look.exposure)
    if q > 1: p = np.asarray(Image.fromarray((p * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255
    p = p + (np.random.default_rng(2).random((*p.shape[:2], 1)) - .5) / 255; os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); im = Image.fromarray((np.clip(p, 0, 1) * 255 + .5).astype(np.uint8)); im.save(out, 'WEBP', quality=QUALITY, method=6) if out.endswith('.webp') else im.save(out); print(f'{out}: {os.path.getsize(out) // 1024} KB, {time.time() - t:.0f} s', flush=True)


if __name__ == '__main__': main()
