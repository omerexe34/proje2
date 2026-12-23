"""Sky picture of the tea gardens (assets/sky/karadeniz.webp): a deep green valley that winds down to the Black Sea just after the rain. Spurs with tea,
woods and white houses come in from the left and the right by turns, mist lies between them, clouds break up above. Everything is traced: a map of the land
with single trees and houses, the shadow of hills and clouds, banks of mist that are marched ray by ray.

    python tools/bake/karadeniz_sky.py [--draft] [--mid] [--out file] [--crop az0,az1,el0,el1]        (--draft: a quarter of the size; --crop: only that window, at full size)
World in metres: x = riding direction (azimuth 90), y = left of the rider, eye at (0, 0, EYE) above the sea. The picture covers AREA (azimuth, elevation):
the same numbers are `skyArea` in src/render/biomes/karadeniz.js."""
import math, os, sys, time
import numba as nb
import numpy as np
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sky as K
from kit_street_parts import C
from look import ROOT, Look, tone
from noise import fbm

AREA = (30.0, 150.0, -24.0, 36.0); K.A0, K.A1, K.E0, K.E1 = AREA
SIZE = (4096, 2048); EYE = 640.0
CELL, NX, NY = 7.0, 2304, 2304                                                  # the land: 16 km × 16 km, cells of 7 m
X0, Y0 = -600.0, -8064.0
CLOUDS = dict(cov=.60, h=(1250, 2700), S=6000, k=.026, off=(2600, 6400), high=.45, seed=13)


def _seg(X, Y, pts, H, q0=1.25):
    """A ridge through pts (x, y, height above the sea, half width): the higher of it and H."""
    for (x0, y0, h0, w0), (x1, y1, h1, w1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0; t = np.clip(((X - x0) * dx + (Y - y0) * dy) / (dx * dx + dy * dy), 0, 1); d = np.hypot(X - x0 - t * dx, Y - y0 - t * dy); h, w = h0 + (h1 - h0) * t, w0 + (w1 - w0) * t; q = d / w; H = np.maximum(H, h - (h1 * 0 + 1) * w * .62 * (np.sqrt(q * q + .05) - .22))
    return H


def axis(x): return -20 + 150 * np.sin(x / 760 - .5) * np.clip(x / 900, 0, 1) + 420 * np.sin(x / 2900 + .2) * np.clip(x / 3500, 0, 1)
def floor(x): return np.interp(x, [-600, 0, 400, 900, 1800, 3000, 4500, 6500, 9000, 11200, 12000], [620, 560, 505, 430, 335, 245, 165, 92, 36, 4, -6])


def terrain():
    x = X0 + (np.arange(NX) + .5) * CELL; y = Y0 + (np.arange(NY) + .5) * CELL; X, Y = np.meshgrid(x, y); P = np.column_stack([X.ravel(), Y.ravel(), np.zeros(NX * NY)]).astype(np.float32); f = lambda s, o, seed, ridged=False: fbm(P / np.float32(s), 1.0, o, .5, seed, ridged=ridged).reshape(NY, NX).astype(np.float32)
    w1, w2 = (f(900, 4, 3) - .5) * 420, (f(900, 4, 4) - .5) * 420; Xw, Yw = X + w1 * np.clip(X / 1500, .15, 1), Y + w2 * np.clip(X / 1500, .15, 1); fl = floor(X).astype(np.float32); a = axis(X); H = fl + np.maximum(np.abs(Yw - a) - 26, 0) * .16
    # spurs that come in by turns, right (y < 0) and left; their noses cross the middle of the valley
    S = [[(500, -2400, 1240, 700), (800, -900, 880, 460), (985, -330, 640, 300), (1080, 20, 495, 190), (1110, 150, 452, 120)],
         [(1250, 2300, 1300, 800), (1560, 900, 930, 520), (1760, 330, 640, 360), (1850, -40, 455, 230), (1880, -200, 375, 140)],
         [(2300, -2900, 1380, 900), (2550, -1250, 1000, 620), (2750, -480, 640, 430), (2850, 60, 388, 260), (2890, 260, 300, 150)],
         [(3300, 3300, 1480, 1100), (3700, 1500, 1060, 780), (3980, 560, 620, 540), (4090, -120, 318, 330), (4130, -360, 220, 180)],
         [(4900, -3700, 1360, 1200), (5250, -1800, 960, 900), (5500, -700, 530, 620), (5630, 60, 240, 380), (5680, 360, 130, 200)],
         [(6700, 4200, 1180, 1300), (7000, 2200, 830, 1000), (7300, 850, 440, 720), (7450, -150, 165, 430), (7520, -520, 75, 220)],
         [(8800, -4600, 900, 1400), (9100, -2500, 600, 1100), (9350, -1000, 300, 800), (9500, 100, 92, 420)],
         [(10600, 5000, 560, 1500), (10900, 2700, 370, 1100), (11150, 1100, 160, 700), (11250, 250, 30, 300)],
         [(-800, 2300, 1500, 1300), (2600, 3900, 1560, 1500), (6500, 5400, 1260, 1700), (10600, 6400, 660, 1900)],
         [(-800, -2700, 1480, 1300), (2600, -4100, 1500, 1500), (6500, -5300, 1240, 1700), (10900, -6300, 640, 1900)]]
    for s in S: H = _seg(Xw, Yw, s, H)
    up = np.clip((H - fl) / 260, 0, 1); near = np.clip(X / 900, .25, 1); H = H + up * near * ((f(620, 6, 11, True) - .5) * 210 + (f(210, 5, 12, True) - .5) * 66) + up * (f(1900, 4, 13) - .5) * 200 + (f(70, 4, 14) - .5) * 9 * np.clip(up * 3, .2, 1)
    r = np.hypot(X, Y); lim = EYE - 46 - .115 * r; H = np.where(r < 900, np.minimum(H, lim + np.maximum(np.abs(Y) - .30 * np.maximum(X, 0) - 30, 0) * .55), H)       # nothing stands right in front of the eye
    H = _limit(H.astype(np.float32), (.84 + .42 * np.clip((H - fl - 330) / 380, 0, 1) + .22 * (f(300, 3, 16) - .5) * 2).astype(np.float32) * CELL)
    sea = np.clip((X - 11150 - 500 * (f(2600, 4, 15) - .5) * 2) / 700, 0, 1); H = H * (1 - sea) - 12 * sea; return np.where(H < 1, np.minimum(H, 0), H).astype(np.float32), X, Y


JIT = dict(cache=True, fastmath=True)


@nb.njit(**JIT)
def _limit(H, s):
    """Slopes that are steeper than the ground can bear slide down: no point is higher than its neighbours plus s"""
    n, m = H.shape
    for q in range(3):
        for j in range(1, n):
            for i in range(1, m): H[j, i] = min(H[j, i], H[j, i - 1] + s[j, i], H[j - 1, i] + s[j, i], H[j - 1, i - 1] + 1.41 * s[j, i])
        for j in range(n - 2, -1, -1):
            for i in range(m - 2, -1, -1): H[j, i] = min(H[j, i], H[j, i + 1] + s[j, i], H[j + 1, i] + s[j, i], H[j + 1, i + 1] + 1.41 * s[j, i])
        for j in range(1, n):
            for i in range(m - 2, -1, -1): H[j, i] = min(H[j, i], H[j - 1, i + 1] + 1.41 * s[j, i])
        for j in range(n - 2, -1, -1):
            for i in range(1, m): H[j, i] = min(H[j, i], H[j + 1, i - 1] + 1.41 * s[j, i])
    return H


@nb.njit(**JIT)
def _bil(H, x, y):
    u = (x - X0) / CELL - .5; v = (y - Y0) / CELL - .5; i = int(math.floor(u)); j = int(math.floor(v)); n, m = H.shape
    if i < 1 or j < 1 or i > m - 3 or j > n - 3: return np.float32(0.)
    a, b = u - i, v - j; return (H[j, i] * (1 - a) + H[j, i + 1] * a) * (1 - b) + (H[j + 1, i] * (1 - a) + H[j + 1, i + 1] * a) * b


@nb.njit(**JIT)
def _h2(i, j, s):
    q = (i * 374761393 + j * 668265263 + s * 1274126177) & 0xffffffff; q = ((q ^ (q >> 13)) * 1103515245) & 0xffffffff; return ((q ^ (q >> 16)) & 0xffff) / 65535.


@nb.njit(**JIT)
def _tree(x, y, F):
    """Crowns: round ones of alder, chestnut and beech, between them dark pointed spruces → height, number (0 … .8 leafy, above: spruce), place on the crown (−1 … 1 in x and y)"""
    g = 7.6; i0 = int(math.floor(x / g)); j0 = int(math.floor(y / g)); best = idn = px = py = 0.
    for j in range(j0 - 1, j0 + 2):
        for i in range(i0 - 1, i0 + 2):
            if _h2(i, j, 1) > F: continue
            cx = (i + .5 + (_h2(i, j, 2) - .5) * .85) * g; cy = (j + .5 + (_h2(i, j, 3) - .5) * .85) * g; k = _h2(i, j, 6); a = _h2(i, j, 4); w = .26 * (_h2(int(math.floor(x * 1.3)), int(math.floor(y * 1.3)), 5) - .5)
            if k > .80: R = 2.3 + 1.2 * a; h = 13. + 9 * a; d = math.hypot(x - cx, y - cy) / R + w; z = h * (1 - d) if d < 1 else 0.
            else: R = 3.7 + 2.3 * a; h = 8.5 + 6 * a; d = math.hypot(x - cx, y - cy) / R + w; z = h * (.40 + .60 * math.sqrt(max(0., 1 - d * d))) if d < 1 else 0.
            if z > best: best = z; idn = k; px = (x - cx) / R; py = (y - cy) / R
    return best, idn, px, py


@nb.njit(**JIT)
def _house(x, y, V):
    """Farmhouses of the mountains: a white or wooden box with a wide roof. → height of the roof here, number, height of the wall, place along and across (−1 … 1)"""
    g = 46.; i0 = int(math.floor(x / g)); j0 = int(math.floor(y / g))
    for j in range(j0 - 1, j0 + 2):
        for i in range(i0 - 1, i0 + 2):
            k = _h2(i, j, 21)
            if k > V: continue
            cx = (i + .5 + (_h2(i, j, 22) - .5) * .6) * g; cy = (j + .5 + (_h2(i, j, 23) - .5) * .6) * g; a = .5 * (_h2(i, j, 24) - .5) + (1.57 if _h2(i, j, 25) > .6 else 0.); dx, dy = x - cx, y - cy; u = dx * math.cos(a) + dy * math.sin(a); v = dy * math.cos(a) - dx * math.sin(a); L, W = 6. + 3 * _h2(i, j, 26), 4.6 + 1.6 * _h2(i, j, 27)
            if abs(u) > L + .9 or abs(v) > W + .9: continue
            wall = 5.6 + 2.8 * _h2(i, j, 28); return wall + 2.6 * (1 - abs(v) / (W + .9)), _h2(i, j, 29), wall, u / L, v / W
    return 0., 0., 0., 0., 0.


@nb.njit(parallel=True, **JIT)
def trace(H, Fo, Vi, D, far):
    """First hit of every ray → distance, what (0 ground, 1 tree, 2 wall, 3 roof), number, height or place on it."""
    n = len(D); o = np.zeros((n, 6), np.float32)
    for k in nb.prange(n):
        dx, dy, dz = D[k]; t = 330.; hit = False
        while t < far:
            x, y, z = dx * t, dy * t, EYE + dz * t
            if z > 1750 and dz > 0: break
            e = z - _bil(H, x, y)
            if e < 0: hit = True; break
            if e < 24 and t < 7500:
                V = _bil(Vi, x, y)
                if V > .01 and e < 12:
                    h, q, wl, u, v = _house(x, y, V)
                    if e < h: hit = True; o[k, 1] = 2 if (e < wl - .1 and (abs(u) > .93 or abs(v) > .9)) else 3; o[k, 2] = q; o[k, 3] = e; o[k, 4] = u if abs(v) > .9 else v; break
                F = _bil(Fo, x, y); tr = q = px = py = 0.
                if F > .02: tr, q, px, py = _tree(x, y, F)
                if e < tr: hit = True; o[k, 1] = 1; o[k, 2] = q; o[k, 3] = px; o[k, 4] = py; o[k, 5] = e / max(tr, 1.); break
                t += max(.45, t * .0005, (e - 23) * .5)
            else: t += max(1.5, t * .0010, (e - 22) * .5 if t < 7500 else e * .45)
        o[k, 0] = t if hit else -1
    return o


@nb.njit(parallel=True, **JIT)
def shadow(H, P, L, off):
    n = len(P); o = np.ones(n, np.float32)
    for k in nb.prange(n):
        t = 22.; m = 1.
        while t < 4200:
            z = P[k, 2] + off + L[2] * t; e = z - _bil(H, P[k, 0] + L[0] * t, P[k, 1] + L[1] * t); m = min(m, .5 + e / (t * .05 + 9))
            if m <= 0 or z > 1750: break
            t += max(12., e * .5)
        o[k] = max(0., m)
    return o


@nb.njit(**JIT)
def _tex(T, x, y, z):
    n = T.shape[0]; x = (x % 1.0) * n; y = (y % 1.0) * n; z = (z % 1.0) * n; i, j, k = int(x) % n, int(y) % n, int(z) % n; fx, fy, fz = x - int(x), y - int(y), z - int(z); a, b, c = (i + 1) % n, (j + 1) % n, (k + 1) % n
    return ((T[i, j, k] * (1 - fx) + T[a, j, k] * fx) * (1 - fy) + (T[i, b, k] * (1 - fx) + T[a, b, k] * fx) * fy) * (1 - fz) + ((T[i, j, c] * (1 - fx) + T[a, j, c] * fx) * (1 - fy) + (T[i, b, c] * (1 - fx) + T[a, b, c] * fx) * fy) * fz


@nb.njit(parallel=True, **JIT)
def mist(B, M, H, D, T, jit, steps, far):
    """Banks of mist: M = level of their tops over the land, rag of the cloud noise B. → what is left of what lies behind, light of the mist (0 … 1), share of white cloud"""
    n = len(D); o = np.zeros((n, 3), np.float32)
    for k in nb.prange(n):
        dx, dy, dz = D[k]; t1 = T[k] if T[k] > 0 else far; t0 = 340.
        if t1 <= t0 or (dz > .16): o[k, 0] = 1; continue
        t1 = min(t1, far); q = (t1 / t0) ** (1. / steps); t = t0 * q ** jit[k]; tr = 1.; li = 0.; w = 0.
        for _ in range(steps):
            if t > t1: break
            x, y, z = dx * t, dy * t, EYE + dz * t; lv = _bil(M, x, y); st = t * (q - 1)
            if (z < lv + 150 and lv > 0) or (x > 1500 and 560 < z < 860):
                n1 = _tex(B, x / 1500, y / 1500, z / 620 + .3) * .62 + _tex(B, x / 430 + .3, y / 430, z / 210) * .28 + _tex(B, x / 130, y / 130 + .4, z / 75) * .10; e = (lv + 200 * (n1 - .50) - z) / 46.; e2 = -1.
                if x > 1500: n2 = _tex(B, x / 2300 + .6, y / 1300, .3) * .6 + _tex(B, x / 520, y / 420 + .7, z / 260) * .4; e2 = (n2 - .60) * 9. - abs(z - 690. - 210. * (n1 - .5)) / 34.
                if e > 0 or e2 > 0:
                    e = max(e, 0.); d = min(1., e) * .0066 * (.35 + 1.3 * max(0., n1 - .22)) + min(1., max(0., e2)) * .0030; a = 1 - math.exp(-d * st); up = min(1., max(0., 1 - e * .30)); li += tr * a * (.45 + .55 * up); w += tr * a; tr *= 1 - a
                    if tr < .02: break
            t *= q
        o[k, 0] = tr; o[k, 1] = li / max(w, 1e-5); o[k, 2] = w
    return o


def st(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mx(a, b, t): return a + (b - a) * np.asarray(t)[:, None]


def landscape(look, w, h, y0):
    """Rows y0 … h of the picture → colour, share of sky that still shows."""
    H, X, Y = terrain(); gy, gx = np.gradient(H, CELL); sl = np.hypot(gx, gy); G = nd.gaussian_filter; conv = G(H, 9) - G(H, 26); P2 = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)]).astype(np.float32); nz = lambda s, o, seed: fbm(P2 / np.float32(s), 1.0, o, .55, seed).reshape(NY, NX).astype(np.float32); fl = floor(X).astype(np.float32); over = H - fl
    # tea on the lower, sunny, not too steep slopes; woods in the gullies, on steep ground and higher up; houses in the tea
    t_ = nz(420, 4, 31) + conv * .010 - st(over, 330, 620) * .5 - st(H, 760, 960) * .5 - st(sl, .85, 1.15) * .4; rv = np.abs(Y - axis(X) + 60 * np.sin(X / 210) + 26 * np.sin(X / 77)); river = 1 - st(rv, 7, 15); tea = (st(t_, .47, .52) * st(over, 3, 14)).astype(np.float32); Fo = np.where(tea > .5, .035, .97 * st(nz(260, 4, 32), .24, .34)); Fo = np.maximum(Fo, .8 * st(nz(120, 3, 36), .46, .60) * st(-rv, -90, -40)) * st(rv, 11, 19) * st(-H, -1460, -1330) * st(H, 3, 9); Fo = Fo.astype(np.float32); Vi = (tea * st(nz(330, 3, 33), .46, .62) * st(-sl, -.75, -.45) * .55 + .02 * tea).astype(np.float32); Vi = np.maximum(Vi, .42 * st(nz(260, 3, 37), .50, .62) * st(rv, 26, 40) * st(-over, -26, -12)); Vi *= st(-H, -900, -760); field = nz(95, 3, 34)
    low = nd.minimum_filter(H[::8, ::8], size=15); low = nd.zoom(G(low, 5), 8, order=1)[:NY, :NX]; M = low + 48 + 170 * (nz(1700, 3, 35) - .42) + 44 * st(X, 1200, 5000); M = np.where(X > 10800, -50, M).astype(np.float32)
    D = K.directions(w, h).reshape(h, w, 3)[y0:].reshape(-1, 3).astype(np.float32); t0 = time.time(); o = trace(H, Fo, Vi, D, 15200.); print(f'traced {time.time() - t0:.0f} s', flush=True)
    t, what, num, ha, hb, hc = o.T; sea_t = np.where(D[:, 2] < -.0138, EYE / np.maximum(-D[:, 2], 1e-4), -1); sea = (t <= 0) & (sea_t > 0); on = np.nonzero(t > 0)[0]; T = t[on]; P = D[on] * T[:, None] + np.array([0, 0, EYE], np.float32); u, v = (P[:, 0] - X0) / CELL - .5, (P[:, 1] - Y0) / CELL - .5; Sm = lambda im: nd.map_coordinates(im, [v, u], order=1, mode='nearest').astype(np.float32)
    g = np.column_stack([-Sm(gx), -Sm(gy), np.ones(len(on))]).astype(np.float32); hh, slp, te, cv_, fi, ov = Sm(H), Sm(sl), Sm(tea), Sm(conv), Sm(field), Sm(over); wh, nu, a3, a4, a5, riv = what[on], num[on], ha[on], hb[on], hc[on], Sm(river.astype(np.float32)); L = look.dir.astype(np.float32); q3 = P.astype(np.float32); f = lambda s, o_, sd: fbm(q3 / np.float32(s), 1.0, o_, .55, sd); fine = f(16, 4, 43); mid = f(120, 4, 42); px = T * math.radians((K.E1 - K.E0) / h)
    N = g / np.linalg.norm(g, axis=1, keepdims=True); sh = shadow(H, P, L, 5.); sun = np.clip(N @ L, 0, 1)
    # ground: meadow, tea in rows along the height lines (broken into fields), bare rock where it is steepest
    al = mx(np.broadcast_to(C('#44692a'), (len(on), 3)), C('#6b8c3e'), st(mid, .35, .7)) * (.80 + .40 * fine)[:, None]; row = np.sin(P[:, 2] * 2 * np.pi / np.clip(1.45 * slp, .35, 1.6) + 5 * fine); vis = np.exp(-(px / .55) ** 2); band = np.sin(P[:, 2] * 2 * np.pi / 7.5 + 7 * mid); lit_ = .5 + .5 * row
    tc = mx(np.broadcast_to(C('#3d6a1f'), (len(on), 3)), C('#7ea336'), st(fi, .34, .66)); tc = tc * (1 + vis * 1.05 * (np.clip(lit_ * 1.5, 0, 1) - .66) + .16 * np.exp(-(px / 3) ** 2) * band)[:, None] * (.88 + .24 * fine)[:, None]; fe = st(np.abs(np.sin(fi * 38)), .10, .02); tc = mx(tc, C('#3c5a26'), fe * .55); al = mx(al, tc, te); al = mx(al, mx(np.broadcast_to(C('#8f9089'), (len(on), 3)) * (.7 + .6 * f(9, 3, 45))[:, None], C('#a9c3c4'), st(riv, .55, .8)), st(riv, .05, .5)); rk = C('#77766c') * (.45 + .9 * f(22, 5, 44))[:, None]; al = mx(al, rk, st(slp + (mid - .5) * .8, 1.25, 1.55) * (1 - te))
    # woods
    k = nu / .8; lc = mx(np.broadcast_to(C('#264a1a'), (len(on), 3)), C('#4d752b'), st(k, .1, 1)); lc = mx(lc, C('#7f9b45'), st(k, .86, .98) * .7); sc = np.broadcast_to(C('#1a3322'), (len(on), 3)); tree = wh == 1; dd = np.clip(a3 * a3 + a4 * a4, 0, 1); farw = (T > 7500) & (te < .5) & (hh > 6)
    cn = np.column_stack([a3, a4, np.where(nu > .8, .55, np.sqrt(1 - dd) + .25)]); cn /= np.linalg.norm(cn, axis=1, keepdims=True); hf = np.clip(a5, 0, 1); wc = np.where((nu > .8)[:, None], sc, lc) * (.42 + .70 * hf ** .8)[:, None] * (.78 + .44 * fine)[:, None]; al = np.where(tree[:, None], wc, al); al = np.where(farw[:, None], mx(np.broadcast_to(C('#28451e'), (len(on), 3)), C('#46692d'), st(mid, .3, .7)) * .8, al); up = hf
    sun = np.where(tree, (.22 * sun + .78 * np.clip(cn @ L * 1.1 + .08, 0, 1) * (.35 + .65 * hf)), sun)
    # houses: walls white, ochre or dark wood over stone, roofs of red tiles or grey tin
    wall, roof = wh == 2, wh == 3; W_ = np.array([C(q) for q in ('#efe9dc', '#e9dfc8', '#6d4f34', '#d9c9a4', '#7a5b3c', '#f1ece2')]); R_ = np.array([C(q) for q in ('#a8492e', '#b4563a', '#8c8f90', '#9a4630', '#7f8a92')]); i1, i2 = (nu * 5.99).astype(int), (nu * 57 % 1 * 4.99).astype(int); wc = W_[i1]; wc = np.where((a3 < 2.2)[:, None], C('#8d897c') * np.ones(3), wc); win = (np.abs((a4 * 2.6) % 1 - .5) < .20) & (np.abs((a3 / 2.7) % 1 - .55) < .22); wc = np.where(win[:, None], C('#2c3238') * np.ones(3), wc); al = np.where(wall[:, None], wc, al); al = np.where(roof[:, None], R_[i2], al); sun = np.where(wall, .42 + .20 * np.sign(np.sin(nu * 900)), np.where(roof, .68, sun)); sun = sun * sh
    # light of a breaking sky: large spots of sun wander over the hills
    cs = fbm(np.column_stack([P[:, 0] * .9 + 700, P[:, 1] + 300, 0 * T]).astype(np.float32) / np.float32(1500), 1.0, 4, .5, 57); spot = st(cs, .40, .56); sun = sun * (.16 + .84 * spot)
    amb = (look.zen * .35 + look.mid * .45 + look.hor * .25) * look.power * .58; sky_ = (.55 + .45 * N[:, 2:3]) * np.where(tree, .45 + .6 * up, 1)[:, None]; c = al * (look.sun / math.pi * 1.12 * sun[:, None] + amb * sky_ + look.sun * .035)
    haze = (look.hor * .52 + look.mid * .50) * look.power * .98; ex = np.exp(-(np.maximum(T - 250, 0)[:, None] / np.array([[9600., 8200., 6700.]])) * (.70 + .55 * st(-P[:, 2], -900, -60))[:, None]); c = c * ex + haze * (1 - ex)
    out = np.zeros((len(D), 3), np.float32); out[on] = c; alpha = np.zeros(len(D), np.float32); alpha[on] = 1
    # the sea: a grey-blue plate with bright paths where the clouds let the sun through
    s = np.nonzero(sea)[0]
    if len(s): d = D[s]; ts = sea_t[s]; q = d * ts[:, None]; b = fbm(np.column_stack([q[:, 0] / 2600, q[:, 1] / 900, 0 * ts]).astype(np.float32), 1.0, 4, .55, 71); sc = mx(np.broadcast_to(C('#5f8ba0'), (len(s), 3)), C('#dfe9ea'), st(b, .46, .72) * .75) * look.power * .62; e = np.exp(-ts / 26000.)[:, None]; out[s] = sc * e + haze * (1 - e); alpha[s] = 1
    # banks of mist
    B, _ = K.volumes(5); rng = np.random.default_rng(3); T_ = np.where(t > 0, t, np.where(sea, np.minimum(sea_t, 14000), 14000)).astype(np.float32); m = np.zeros((len(D), 3), np.float32); m += mist(B, M, H, D, T_, rng.random(len(D)).astype(np.float32), 90, 14000.); d_ = D * np.minimum(T_, 5000)[:, None]; cs = fbm(np.column_stack([d_[:, 0] * .9 + 700, d_[:, 1] + 300, 0 * T_]).astype(np.float32) / np.float32(1500), 1.0, 4, .5, 57); white = (look.sun * .235 * (.35 + .65 * st(cs, .38, .58))[:, None] * (.35 + .65 * m[:, 1:2]) + haze * .66); far = np.exp(-T_ / 16000.)[:, None]; white = white * far + haze * (1 - far); print(f'mist {time.time() - t0:.0f} s', flush=True)
    return out, alpha, m[:, 0], white.astype(np.float32)


def main():
    a = sys.argv[1:]; dr = '--draft' in a; md = '--mid' in a; global SIZE
    if '--crop' in a: K.A0, K.A1, K.E0, K.E1 = map(float, a[a.index('--crop') + 1].split(',')); pd = SIZE[0] / (AREA[1] - AREA[0]); SIZE = (int((K.A1 - K.A0) * pd) // 8 * 8, int((K.E1 - K.E0) * pd) // 8 * 8)
    out = a[a.index('--out') + 1] if '--out' in a else os.path.join(ROOT, 'assets', 'sky', 'karadeniz.webp'); t = time.time(); look = Look('karadeniz'); W, H = SIZE; k = 4 if dr else 2; w, h = W // k, H // k; img = K.paint(look, CLOUDS, (w, h), steps=40 if dr else 90); print(f'sky {time.time() - t:.0f} s', flush=True); img = np.stack([nd.gaussian_filter(img[..., c], .8) for c in range(3)], -1); q = 4 if dr else 2 if md else 1; w2, h2 = W // q, H // q; img = nd.zoom(img, (h2 / h, w2 / w, 1), order=1, mode='nearest', grid_mode=True).astype(np.float32)
    y0 = max(0, int((K.E1 - 22.) / (K.E1 - K.E0) * h2)); c, al, tr, white = landscape(look, w2, h2, y0); f = img[y0:].reshape(-1, 3); f = np.where(al[:, None] > 0, c, f); f = f.reshape(-1, w2, 3); f = np.stack([nd.gaussian_filter(f[..., i], .5) for i in range(3)], -1); tr = nd.gaussian_filter(tr.reshape(-1, w2), 1.2 if q < 4 else .7)[..., None]; white = white.reshape(-1, w2, 3); white = np.stack([nd.gaussian_filter(white[..., i], 2) for i in range(3)], -1); img[y0:] = f * tr + white * (1 - tr); p = tone(img, look.exposure)
    if q > 1: p = np.asarray(Image.fromarray((p * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255
    p = p + (np.random.default_rng(2).random((*p.shape[:2], 1)) - .5) / 255; os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); im = Image.fromarray((np.clip(p, 0, 1) * 255 + .5).astype(np.uint8))
    if out.endswith('.webp'):
        for ql in range(88, 50, -3):
            im.save(out, 'WEBP', quality=ql, method=5)
            if os.path.getsize(out) <= 700 * 1024: break
    else: im.save(out)
    print(f'{out}: {os.path.getsize(out) // 1024} KB, {time.time() - t:.0f} s', flush=True)


if __name__ == '__main__': main()
