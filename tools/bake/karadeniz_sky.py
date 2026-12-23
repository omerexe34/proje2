"""Sky picture of the tea gardens (assets/sky/karadeniz.webp): a deep green valley that winds down to the Black Sea just after the rain. Spurs with tea,
woods and white houses come in from the left and the right by turns, lakes of mist lie between them, a pointed mountain stands on the left, clouds break up
above. Everything is traced: a land carved by running water, every single tree and house, the shadows of hills, crowns and clouds, mist marched ray by ray.

    python tools/bake/karadeniz_sky.py [--out file] [--crop az0,az1,el0,el1] [--small k] [--ss n] [--land file.npz]
--crop: only that window; --small: k times fewer pixels each way; --ss: samples per pixel (2); --land: keep the finished land there and use it again.
World in metres: x = riding direction (azimuth 90), y = left of the rider, eye at (0, 0, EYE) above the sea. The picture covers AREA (azimuth, elevation):
the same numbers are `skyArea` in src/render/biomes/karadeniz.js."""
import heapq, math, os, sys, time
import numba as nb
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.interpolate import PchipInterpolator, CubicSpline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sky as K
from kit_street_parts import C
from look import ROOT, Look, lin, tone
from noise import fbm

AREA = (40.0, 140.0, -15.0, 35.0); K.A0, K.A1, K.E0, K.E1 = AREA
SIZE = (4096, 2048); EYE = 640.0
CELL, NX, NY = 7.0, 2304, 2304                                                  # the land: 16 km × 16 km, cells of 7 m
X0, Y0 = -600.0, -8064.0
CLOUDS = dict(cov=.52, h=(1100, 3600), S=7000, k=.036, off=(7200, 1200), high=.5, seed=21)
JIT = dict(cache=True, fastmath=True)

# ------------------------------------------------------------------------------------------------ the land
AX = CubicSpline(*np.array([(-1500, -20), (-300, -20), (300, 20), (700, 130), (1090, 300), (1480, 40), (1880, -330), (2360, 20), (2890, 420), (3550, 10), (4310, -520), (5000, 40), (5720, 640), (6600, -80), (7540, -860), (8500, -200), (9510, 520), (10500, 380), (11500, 900), (16500, 1200)], np.float64).T)
FL = PchipInterpolator([-1500, 0, 400, 900, 1800, 3000, 4500, 6500, 9000, 11200, 12200, 17000], [640, 556, 508, 436, 340, 248, 166, 92, 36, 3, -8, -20])
SPURS = [[(300, -3400, 1500, 1100), (500, -2400, 1330, 800), (820, -900, 940, 470), (960, -330, 672, 300), (1060, 10, 505, 185), (1105, 185, 440, 110)],
         [(900, 3600, 1650, 1200), (1250, 2300, 1420, 850), (1570, 900, 985, 520), (1745, 330, 690, 350), (1855, -70, 448, 220), (1890, -225, 368, 130)],
         [(1900, -4200, 1700, 1300), (2300, -2900, 1520, 950), (2560, -1250, 1090, 620), (2745, -480, 720, 430), (2850, 80, 392, 260), (2890, 300, 292, 150)],
         [(6000, 4700, 1700, 1500), (5600, 2300, 1060, 900), (5200, 720, 1440, 470), (4860, 380, 900, 450), (4520, 60, 400, 360), (4310, -360, 200, 200)],         # the pointed mountain
         [(5000, -4900, 1850, 1500), (5300, -2700, 1600, 1050), (5520, -1620, 1200, 740), (5640, -820, 340, 460), (5690, -40, 124, 260), (5715, 380, 108, 160)],
         [(7000, 4800, 1500, 1500), (7100, 2500, 1210, 1050), (7300, 1500, 620, 720), (7470, 200, 150, 420), (7535, -620, 72, 200)],
         [(8800, -5000, 1420, 1500), (9050, -2700, 1040, 1100), (9300, -1500, 420, 800), (9480, -350, 90, 400), (9510, 380, 40, 220)],
         [(10500, 5400, 800, 1500), (10850, 3300, 460, 1100), (11120, 1900, 150, 700), (11250, 1300, 28, 300)],
         [(-1200, 2300, 1550, 1200), (-300, 2900, 1700, 1300)], [(-1200, -2500, 1500, 1200), (-300, -3000, 1650, 1300)]]


def _seg(X, Y, pts, H):
    """A ridge through pts (x, y, height above the sea, half width): the higher of it and H."""
    for (x0, y0, h0, w0), (x1, y1, h1, w1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0; t = np.clip(((X - x0) * dx + (Y - y0) * dy) / (dx * dx + dy * dy), 0, 1); d = np.hypot(X - x0 - t * dx, Y - y0 - t * dy); h, w = h0 + (h1 - h0) * t, w0 + (w1 - w0) * t; q = d / w; H = np.maximum(H, h - w * .66 * (np.sqrt(q * q + .04) - .20))
    return H


@nb.njit(**JIT)
def _limit(H, s):
    """Slopes that are steeper than the ground can bear slide down: no point is higher than its neighbours plus s"""
    n, m = H.shape
    for q in range(2):
        for j in range(1, n):
            for i in range(1, m): H[j, i] = min(H[j, i], H[j, i - 1] + s[j, i], H[j - 1, i] + s[j, i], H[j - 1, i - 1] + 1.41 * s[j, i])
        for j in range(n - 2, -1, -1):
            for i in range(m - 2, -1, -1): H[j, i] = min(H[j, i], H[j, i + 1] + s[j, i], H[j + 1, i] + s[j, i], H[j + 1, i + 1] + 1.41 * s[j, i])
        for j in range(1, n):
            for i in range(m - 2, -1, -1): H[j, i] = min(H[j, i], H[j - 1, i + 1] + 1.41 * s[j, i])
        for j in range(n - 2, -1, -1):
            for i in range(1, m): H[j, i] = min(H[j, i], H[j + 1, i - 1] + 1.41 * s[j, i])
    return H


@nb.njit(parallel=True, **JIT)
def _receivers(H, fix, R):
    n, m = H.shape
    for j in nb.prange(n):
        for i in range(m):
            k = j * m + i; r = k; b = 0.
            if not fix[j, i]:
                for q in range(-1, 2):
                    for p in range(-1, 2):
                        a, c = j + q, i + p
                        if (p == 0 and q == 0) or a < 0 or c < 0 or a >= n or c >= m: continue
                        s = (H[j, i] - H[a, c]) * (1. if p == 0 or q == 0 else .7071)
                        if s > b: b = s; r = a * m + c
            R[k] = r


@nb.njit(**JIT)
def _carve(H, fix, R, A, k_, e_, m):
    """Water runs down to the lowest neighbour and cuts in the deeper the more of it there is (implicit step, order from the mouth to the springs)"""
    n = H.size; h = H.ravel(); f = fix.ravel(); at = np.zeros(n + 1, np.int32)
    for k in range(n):
        if R[k] != k: at[R[k] + 1] += 1
    for k in range(n): at[k + 1] += at[k]
    don = np.empty(n, np.int32); w = at.copy()
    for k in range(n):
        r = R[k]
        if r != k: don[w[r]] = k; w[r] += 1
    order = np.empty(n, np.int32); st = np.empty(n, np.int32); p = 0
    for k in range(n):
        if R[k] != k: continue
        q = 0; st[0] = k; q = 1
        while q > 0:
            q -= 1; c = st[q]; order[p] = c; p += 1
            for d in range(at[c], at[c + 1]): st[q] = don[d]; q += 1
    for k in range(n): A[k] = CELL * CELL
    for q in range(n - 1, -1, -1):
        c = order[q]; r = R[c]
        if r != c: A[r] += A[c]
    for q in range(n):
        c = order[q]; r = R[c]
        if r == c:
            if not f[c]: h[c] += .6                                             # hollows fill up until they flow over
            continue
        d = abs(c - r); L = CELL * (1. if d == 1 or d == m else 1.414); g = k_ * A[c] ** e_ / L; v = (h[c] + g * h[r]) / (1 + g); h[c] = max(v, h[r] + 1e-3)


@nb.njit(cache=True)
def _flood(H, fix):
    """Fills every hollow up to its lowest rim (priority flood), so that all water finds its way out"""
    n, m = H.shape; done = np.zeros((n, m), np.bool_); q = [(np.float32(0), np.int32(0))]; q.pop()
    for j in range(n):
        for i in range(m):
            if fix[j, i]: done[j, i] = True; heapq.heappush(q, (H[j, i], np.int32(j * m + i)))
    while len(q) > 0:
        h, k = heapq.heappop(q); j, i = k // m, k % m
        for b in range(-1, 2):
            for a in range(-1, 2):
                y, x = j + b, i + a
                if y < 0 or x < 0 or y >= n or x >= m or done[y, x]: continue
                done[y, x] = True; H[y, x] = max(H[y, x], h + np.float32(.004)); heapq.heappush(q, (H[y, x], np.int32(y * m + x)))
    return H


def terrain(file=None):
    x = X0 + (np.arange(NX) + .5) * CELL; y = Y0 + (np.arange(NY) + .5) * CELL; X, Y = np.meshgrid(x, y); X, Y = X.astype(np.float32), Y.astype(np.float32); fl = FL(x).astype(np.float32)[None] + 0 * X; a = AX(x).astype(np.float32)[None]
    if file and os.path.exists(file): d = np.load(file); return d['H'], d['A'], X, Y, fl, a
    P = np.column_stack([X.ravel(), Y.ravel(), np.zeros(NX * NY)]).astype(np.float32); f = lambda s, o, seed, ridged=False: fbm(P / np.float32(s), 1.0, o, .5, seed, ridged=ridged).reshape(NY, NX).astype(np.float32); t = time.time()
    k = np.clip(X / 1500, .2, 1); Xw, Yw = X + (f(800, 4, 3) - .5) * 460 * k, Y + (f(800, 4, 4) - .5) * 460 * k; rv = np.abs(Y - a); H = fl + np.maximum(rv - 22, 0) * .20
    for s in SPURS: H = _seg(Xw, Yw, s, H)
    up = np.clip((H - fl) / 240, 0, 1) * np.maximum(.25 + .75 * np.clip((rv - 250) / 1300, 0, 1), np.clip((5200 - X) / 900, 0, 1)); H = H + up * ((f(520, 5, 11, True) - .5) * 170 + (f(1700, 4, 13) - .5) * 190 + (f(120, 4, 12) - .5) * 26) + np.clip(rv / 60, 0, 1) * (f(60, 3, 14) - .5) * 5
    # nothing stands right in front of the eye
    r = np.hypot(X, Y); lim = EYE - 52 - .115 * r; near = np.where(r < 1000, lim + np.maximum(np.abs(Y) - .34 * np.maximum(X, 0) - 40, 0) * .55 + np.maximum(r - 880, 0) * 2, 1e9); H = np.minimum(H, near); H = np.where(rv < 16, fl, np.maximum(H, fl + .3)).astype(np.float32)
    fix = (rv < 12) | (H <= 0); fix[0] = fix[-1] = True; fix[:, 0] = fix[:, -1] = True; R, A = np.empty(H.size, np.int32), np.empty(H.size, np.float32); lim = ((.80 + .30 * np.clip((H - fl - 260) / 420, 0, 1) + .34 * (f(330, 3, 16) - .5)) * CELL).astype(np.float32)
    for q in range(40):
        if q % 10 == 0: H = _flood(H, fix)
        _receivers(H, fix, R); _carve(H, fix, R, A, .021, .46, NX); H = H + .12 * (nd.uniform_filter(H, 3) - H)
        if q % 5 == 4: H = _limit(H, lim)
    H = np.where(rv < 12, fl, H); A = A.reshape(NY, NX); A = nd.maximum_filter(A, 3)
    sea = np.clip((X - 11250 - 600 * (f(2600, 4, 15) - .5) * 2) / 600, 0, 1); H = H * (1 - sea) - 12 * sea; H = np.where(H < 1, np.minimum(H, 0), H).astype(np.float32); print(f'land {time.time() - t:.0f} s', flush=True)
    if file: np.savez(file, H=H, A=A)
    return H, A, X, Y, fl, a


# ------------------------------------------------------------------------------------------------ rays
@nb.njit(**JIT)
def _bil(H, x, y):
    u = (x - X0) / CELL - .5; v = (y - Y0) / CELL - .5; i = int(math.floor(u)); j = int(math.floor(v)); n, m = H.shape
    if i < 1 or j < 1 or i > m - 3 or j > n - 3: return np.float32(0.)
    a, b = u - i, v - j; return (H[j, i] * (1 - a) + H[j, i + 1] * a) * (1 - b) + (H[j + 1, i] * (1 - a) + H[j + 1, i + 1] * a) * b


@nb.njit(**JIT)
def _h2(i, j, s):
    q = (i * 374761393 + j * 668265263 + s * 1274126177) & 0xffffffff; q = ((q ^ (q >> 13)) * 1103515245) & 0xffffffff; return ((q ^ (q >> 16)) & 0xffff) / 65535.


@nb.njit(**JIT)
def _tex(T, x, y, z):
    n = T.shape[0]; x = (x % 1.0) * n; y = (y % 1.0) * n; z = (z % 1.0) * n; i, j, k = int(x) % n, int(y) % n, int(z) % n; fx, fy, fz = x - int(x), y - int(y), z - int(z); a, b, c = (i + 1) % n, (j + 1) % n, (k + 1) % n
    return ((T[i, j, k] * (1 - fx) + T[a, j, k] * fx) * (1 - fy) + (T[i, b, k] * (1 - fx) + T[a, b, k] * fx) * fy) * (1 - fz) + ((T[i, j, c] * (1 - fx) + T[a, j, c] * fx) * (1 - fy) + (T[i, b, c] * (1 - fx) + T[a, b, c] * fx) * fy) * fz


G = 6.6                                                                         # one tree in every square of 6.6 m at most


@nb.njit(**JIT)
def _crown(H, Fo, T, x, y, z, fine):
    """Trees: round crowns of alder, chestnut and beech made of many lumps, between them dark pointed spruces.
    → how deep the point lies inside (> 0), number (0 … .8 leafy, above: spruce), height in the tree 0 … 1, direction from the middle of the crown (x, y, z)"""
    i0 = int(math.floor(x / G)); j0 = int(math.floor(y / G)); best = -9.; idn = hf = nx = ny = nz = 0.; lump = 0.
    if fine: lump = (_tex(T, x / 21., y / 21., z / 21.) - .5) * 1.25 + (_tex(T, x / 7.3 + .3, y / 7.3, z / 7.3) - .5) * .55
    for j in range(j0 - 1, j0 + 2):
        for i in range(i0 - 1, i0 + 2):
            cx = (i + .5 + (_h2(i, j, 2) - .5) * .9) * G; cy = (j + .5 + (_h2(i, j, 3) - .5) * .9) * G; dx, dy = x - cx, y - cy; d2 = dx * dx + dy * dy
            if d2 > 49.: continue
            if _h2(i, j, 1) > _bil(Fo, cx, cy): continue
            k = _h2(i, j, 6); a = _h2(i, j, 4); g = _bil(H, cx, cy); e = z - g; k = k if g > 470. else min(k, .79) if a > .3 else k
            if k > .80:
                h = 13. + 13. * a; R = 2.2 + 1.3 * a; q = e / h
                if q < .05 or q > 1.05: continue
                r = math.sqrt(d2) / R; b = (1.04 - q) * (1. + .16 * math.sin(e * 3.1)) - r + lump * .30
                if b > best: best = b; idn = k; hf = q; nx = dx / R; ny = dy / R; nz = .55
            else:
                h = 8. + 9. * a * a; R = 2.7 + 2.4 * _h2(i, j, 7)
                if e > h * 1.12 or e < h * .02 or d2 > 1.9 * R * R: continue
                for q in range(6 if fine else 3):                               # the crown: a heart and five lobes around it
                    if q == 0: px = py = 0.; pz = h * .60; ra = R * .74; rb = h * .36
                    else: an = 1.257 * q + 6.28 * _h2(i, j, 10 + q); ds = R * (.42 + .22 * _h2(i, j, 20 + q)); px = math.cos(an) * ds; py = math.sin(an) * ds; pz = h * (.30 + .48 * _h2(i, j, 30 + q)); ra = R * (.40 + .20 * _h2(i, j, 40 + q)); rb = ra * 1.05
                    X, Y, W = (dx - px) / ra, (dy - py) / ra, (e - pz) / rb; b = 1. - math.sqrt(X * X + Y * Y + W * W) + lump * .70
                    if b > best: best = b; idn = k; hf = min(1., max(0., e / h)); nx = .55 * X + .45 * dx / R; ny = .55 * Y + .45 * dy / R; nz = .55 * W + .45 * (e / h - .55) * 2.2
    return best, idn, hf, nx, ny, nz


@nb.njit(**JIT)
def _house(x, y, V):
    """Farmhouses of the mountains: a white or wooden box with a wide roof. → height of the roof here, number, height of the wall, place along and across (−1 … 1)"""
    g = 44.; i0 = int(math.floor(x / g)); j0 = int(math.floor(y / g))
    for j in range(j0 - 1, j0 + 2):
        for i in range(i0 - 1, i0 + 2):
            k = _h2(i, j, 21)
            if k > V: continue
            cx = (i + .5 + (_h2(i, j, 22) - .5) * .6) * g; cy = (j + .5 + (_h2(i, j, 23) - .5) * .6) * g; a = .5 * (_h2(i, j, 24) - .5) + (1.57 if _h2(i, j, 25) > .6 else 0.); dx, dy = x - cx, y - cy; u = dx * math.cos(a) + dy * math.sin(a); v = dy * math.cos(a) - dx * math.sin(a); L, W = 5.4 + 2.6 * _h2(i, j, 26), 4.2 + 1.4 * _h2(i, j, 27)
            if abs(u) > L + .9 or abs(v) > W + .9: continue
            wall = 5.2 + 3.2 * _h2(i, j, 28); return wall + 2.7 * (1 - abs(v) / (W + .9)), _h2(i, j, 29), wall, u / L, v / W
    return 0., 0., 0., 0., 0.


@nb.njit(parallel=True, **JIT)
def trace(H, Fo, Vi, T, D, far, L):
    """First hit of every ray → distance, what (0 ground, 1 tree, 2 wall, 3 roof), number, height or place on it, direction from the middle of the crown, shade of the crowns around."""
    n = len(D); o = np.zeros((n, 9), np.float32)
    for k in nb.prange(n):
        dx, dy, dz = D[k]; t = 300.; hit = False
        while t < far:
            x, y, z = dx * t, dy * t, EYE + dz * t
            if z > 1950 and dz > 0: break
            e = z - _bil(H, x, y)
            if e < 0: hit = True; break
            if e < 27 and t < 9000:
                V = _bil(Vi, x, y)
                if V > .01 and e < 12:
                    h, q, wl, u, v = _house(x, y, V)
                    if e < h: hit = True; o[k, 1] = 2 if (e < wl - .1 and (abs(u) > .93 or abs(v) > .9)) else 3; o[k, 2] = q; o[k, 3] = e; o[k, 4] = u if abs(v) > .9 else v; break
                b = -9.
                if _bil(Fo, x, y) > .004:
                    b, q, hf, p1, p2, p3 = _crown(H, Fo, T, x, y, z, t < 5200)
                    if b > 0: hit = True; o[k, 1] = 1; o[k, 2] = q; o[k, 3] = hf; o[k, 4] = p1; o[k, 5] = p2; o[k, 6] = p3; break
                t += max(.40, t * .00042, (e - 26) * .5, min(-b * 1.1, 2.4) if b > -8 else 1.6)
            else: t += max(1.5, t * .0010, (e - 25) * .5 if t < 9000 else e * .45)
        o[k, 0] = t if hit else -1; m = 1.
        if hit and t < 9000:                                                    # the crowns that stand between here and the sun
            x, y, z = dx * t, dy * t, EYE + dz * t; s = 1.6 if o[k, 1] != 1 else 1.2
            for q in range(9):
                X, Y, Z = x + L[0] * s, y + L[1] * s, z + .3 + L[2] * s
                if _bil(Fo, X, Y) > .004:
                    b = _crown(H, Fo, T, X, Y, Z, False)[0]
                    if b > 0: m *= .52 if b < .25 else .34
                    if m < .06: break
                s *= 1.42
        o[k, 7] = m
    return o


@nb.njit(parallel=True, **JIT)
def shadow(H, P, L, off):
    n = len(P); o = np.ones(n, np.float32)
    for k in nb.prange(n):
        t = 22.; m = 1.
        while t < 4200:
            z = P[k, 2] + off + L[2] * t; e = z - _bil(H, P[k, 0] + L[0] * t, P[k, 1] + L[1] * t); m = min(m, .5 + e / (t * .05 + 9))
            if m <= 0 or z > 1950: break
            t += max(12., e * .5)
        o[k] = max(0., m)
    return o


@nb.njit(parallel=True, **JIT)
def mist(B, M, H, W, D, T, jit, steps, far):
    """Lakes of mist: M = level of their tops, rag of the cloud noise B; W: where shreds rise out of the woods. → what is left of what lies behind, light of the mist (0 … 1), how much of it there is"""
    n = len(D); o = np.zeros((n, 3), np.float32)
    for k in nb.prange(n):
        dx, dy, dz = D[k]; t1 = T[k] if T[k] > 0 else far; t0 = 320.
        if t1 <= t0 or dz > .20: o[k, 0] = 1; continue
        t1 = min(t1, far); q = (t1 / t0) ** (1. / steps); t = t0 * q ** jit[k]; tr = 1.; li = 0.; w = 0.
        for _ in range(steps):
            if t > t1: break
            x, y, z = dx * t, dy * t, EYE + dz * t; lv = _bil(M, x, y); st = t * (q - 1); g = _bil(H, x, y); e = e2 = e3 = 0.; a = z - g
            if z < lv + 90 and lv > 0:
                n1 = _tex(B, x / 1150, y / 1150, z / 520 + .3) * .55 + _tex(B, x / 360 + .3, y / 360, z / 170) * .30 + _tex(B, x / 110, y / 110 + .4, z / 60) * .15; e = min(1., max(0., (lv + 150 * (n1 - .52) - z) / 30.)) * (.35 + 1.4 * max(0., n1 - .22))
            if a < 130 and t > 900:                                             # shreds that rise out of the woods
                r = _bil(W, x, y)
                if r > .02: n2 = _tex(B, x / 420 + .1, y / 420 + .6, z / 260) * .6 + _tex(B, x / 130, y / 130 + .2, z / 70) * .4; e3 = max(0., min(1., (n2 - .60 + .17 * r) * 6.)) * min(1., max(0., (125 - a) / 60.)) * min(1., max(0., a - 6) / 25.) * r
            if x > 1900 and 760 < z < 1230:                                     # torn clouds round the shoulders of the mountains
                n2 = _tex(B, x / 2600 + .6, y / 1500, .3) * .58 + _tex(B, x / 620, y / 480 + .7, z / 300) * .30 + _tex(B, x / 170, y / 170 + .1, z / 90) * .12; e2 = max(0., min(1., (n2 - .555) * 9. - abs(z - 985. - 240. * (_tex(B, x / 3300, y / 3300, .8) - .5)) / 60.))
            if e > 0 or e2 > 0 or e3 > 0:
                d = e * .0090 + e2 * .0040 + e3 * .0060; p = 1 - math.exp(-d * st); up = min(1., max(0., 1 - max(0., (lv - z) / 95.))) if e > 0 else .8; li += tr * p * (.40 + .60 * up); w += tr * p; tr *= 1 - p
                if tr < .02: break
            t *= q
        o[k, 0] = tr; o[k, 1] = li / max(w, 1e-5); o[k, 2] = w
    return o


def st(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mx(a, b, t): return a + (b - a) * np.asarray(t)[:, None]
def spots(P): return fbm(np.column_stack([P[:, 0] * .8 + 1900, P[:, 1] + 300, 0 * P[:, 0]]).astype(np.float32) / np.float32(1250), 1.0, 4, .5, 57)      # where the sun comes through the clouds


@nb.njit(**JIT)
def _dens(B, D, x, y, z, c, fine):
    h0, h1, cov, S, ox, oy = c[0], c[1], c[2], c[3], c[4], c[5]; h = (z - h0) / (h1 - h0)
    if h <= 0 or h >= 1: return 0.
    u, v = (x + ox) / S, (y + oy) / S; w = (h1 - h0) / S; k = cov + .55 * (_tex(B, u * .21 + .3, v * .21, .37) - .5); top = min(1., h / .10) * max(0., 1 - max(0., (h - .25) / .75)) ** .55; d = _tex(B, u, v, h * w + .13) * top - (1 - k)
    if d <= 0: return 0.
    if fine: e = _tex(D, u * 5.1, v * 5.1, h * w * 5.1) * .52 + _tex(D, u * 13.7 + .2, v * 13.7, h * w * 13.7) * .30 + _tex(D, u * 34 + .6, v * 34, h * w * 34 + .4) * .18; d -= (1 - e) * .42 * (1 - .30 * h) * max(0., 1 - d * 1.5)
    return max(0., d) * (.45 + .9 * h)


@nb.njit(parallel=True, **JIT)
def _march(B, D, dirs, sd, c, k_ext, steps, jit, far):
    n = len(dirs); O = np.zeros((n, 5), np.float32)
    for i in nb.prange(n):
        dx, dy, dz = dirs[i]
        if dz < .008: O[i, 3] = 1; continue
        t0 = c[0] / dz; t1 = min(c[1] / dz, t0 + 11000); T = 1.; su = am = gr = dist = w = 0.; st = (t1 - t0) / steps; t = t0 + st * jit[i]; mu = dx * sd[0] + dy * sd[1] + dz * sd[2]; ph = .62 * (1 - .55 ** 2) / (1 + .55 ** 2 - 2 * .55 * mu) ** 1.5 + .38 * (1 - .15 ** 2) / (1 + .15 ** 2 + 2 * .15 * mu) ** 1.5
        for _ in range(steps):
            if t > far: break
            x, y, z = dx * t, dy * t, dz * t; d = _dens(B, D, x, y, z, c, True)
            if d > 0:
                od = 0.; q = 50.; l = 0.
                for j in range(7): l += q; od += _dens(B, D, x + sd[0] * l, y + sd[1] * l, z + sd[2] * l, c, j < 3) * q; q *= 1.6
                od *= k_ext; a = 1 - math.exp(-d * k_ext * st); lt = math.exp(-od) * .80 + math.exp(-od * .18) * .20; pw = 1 - .55 * math.exp(-d * k_ext * 120); h = (z - c[0]) / (c[1] - c[0]); su += T * a * lt * pw * ph; am += T * a * (.35 + .65 * h); gr += T * a * (1 - h) ** 2; dist += T * a * t; w += T * a; T *= 1 - a
                if T < .01: break
            t += st
        O[i, 0], O[i, 1], O[i, 2], O[i, 3], O[i, 4] = su, am, gr, T, dist / max(w, 1e-6)
    return O


def clouds(look, d, w, h, steps, seed=1):
    f = K.directions(w, h).reshape(-1, 3); base = look.sky(np.column_stack([f[:, :2], np.maximum(f[:, 2], .004)])); L = look.dir.astype(np.float32); B, D = K.volumes(d['seed']); c = np.array([*d['h'], d['cov'], d['S'], *d['off']], np.float64); o = _march(B, D, f, L, c, d['k'], steps, np.random.default_rng(seed).random(len(f)).astype(np.float32), 42000.)
    t = 8200 / np.maximum(f[:, 2], .03); hi = K._streaks(B, f[:, 0] * t, f[:, 1] * t) * d['high'] * np.clip((f[:, 2] - .03) / .16, 0, 1); g = np.clip(f @ L, 0, 1)[:, None]; hic = look.sun * (.20 + .5 * g ** 8) + look.mid * look.power * .5; col = base * (1 - hi[:, None]) + hic * hi[:, None]
    amb = (look.mid * .50 + look.zen * .50) * look.power * .62; low = look.street * look.sun * .10 + look.hor * look.power * .26; cl = look.sun * 1.12 * o[:, 0:1] + amb * o[:, 1:2] + low * o[:, 2:3] * .5; far = np.exp(-(o[:, 4:5] / 27000) ** 1.4); haze = look.hor * look.power; a = 1 - o[:, 3:4]; col = col * o[:, 3:4] + cl * far + haze * a * (1 - far); k = np.exp(-np.maximum(f[:, 2:3], 0) / .050) * .60; return (col * (1 - k) + haze * k).reshape(h, w, 3)


class Country:
    """The land and what grows on it."""
    def __init__(s, file=None):
        s.H, s.A, X, Y, fl, a = terrain(file); H = s.H; s.gy, s.gx = np.gradient(nd.gaussian_filter(H, .7), CELL); sl = np.hypot(s.gx, s.gy); GF = nd.gaussian_filter; conv = GF(H, 7) - GF(H, 22); P2 = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)]).astype(np.float32); nz = lambda q, o, seed: fbm(P2 / np.float32(q), 1.0, o, .55, seed).reshape(NY, NX).astype(np.float32); over = H - fl; rv = np.abs(Y - a)
        # brooks: white threads in the ravines, broader and calmer in the valley
        s.run = np.maximum(st(s.A, 2.4e5, 9e5) * st(sl, .16, .40) * (nz(700, 2, 39) > .47), 1.0 * (rv < 9)).astype(np.float32); s.wet = np.maximum(st(rv, 26, 12), nd.maximum_filter(s.run, 3)).astype(np.float32)
        # tea on the lower, sunny, not too steep slopes; woods in the ravines, on steep ground and higher up; houses in the tea
        t = nz(460, 4, 31) + conv * .008 - st(over, 300, 620) * .46 - st(H, 780, 980) * .5 - st(sl, .82, 1.10) * .35 - st(s.A, 3e4, 2e5) * .3; t += .16 * np.exp(-(((X - 1650) / 420) ** 2 + ((Y - 430) / 420) ** 2)) + .20 * np.exp(-(((X - 930) / 260) ** 2 + ((Y + 420) / 330) ** 2)) + .16 * np.exp(-(((X - 2700) / 420) ** 2 + ((Y + 560) / 500) ** 2))
        s.tea = (st(t, .455, .50) * st(over, 6, 22) * st(-X, -11300, -10900)).astype(np.float32); Fo = np.where(s.tea > .5, .030, .985 * st(nz(230, 4, 32), .20, .30)); Fo = np.where((s.tea > .5) & (nz(46, 2, 38) > .66), .5, Fo); Fo = np.maximum(Fo, .8 * st(-rv, -80, -30) * st(nz(120, 3, 36), .40, .52)); s.Fo = (Fo * st(rv, 12, 19) * (s.run < .15) * st(H, 2, 8) * st(-H, -1500, -1330)).astype(np.float32)
        V = (s.tea * st(nz(330, 3, 33), .44, .60) * st(-sl, -.80, -.45) * .60 + .03 * s.tea); V = np.maximum(V, .5 * st(nz(260, 3, 37), .50, .62) * st(rv, 26, 40) * st(-over, -30, -14)); s.Vi = (V * st(-H, -960, -800) * (s.run < .02)).astype(np.float32)
        # lakes of mist between the spurs: level like water, higher where the valley turns
        k = sum(h * np.exp(-((X - c) / w) ** 2) for c, w, h in [(860, 170, 74), (1470, 250, 158), (2370, 340, 212), (3580, 480, 246), (5050, 450, 246), (6500, 600, 212), (8500, 700, 162), (10500, 700, 84)]); s.M = np.where(X > 11300, -50, FL(np.round(X / 60) * 60) - 14 + k * (.75 + .5 * nz(1300, 2, 35))).astype(np.float32); s.M = GF(s.M, 6)
        s.W = (st(s.Fo, .5, .9) * st(nz(620, 3, 40), .45, .60) * st(X, 800, 1300)).astype(np.float32); s.W = GF(s.W, 5); s.Hs = GF(H, 3.5).astype(np.float32); q, p = np.gradient(GF(H, 11), CELL); s.ss = np.hypot(p, q).astype(np.float32); s.B, s.D = K.volumes(5)


def landscape(look, w, h, y0, Z, jx=.5, jy=.5, seed=3):
    """Rows y0 … h of the picture → colour, share of sky that still shows, light of the mist."""
    H = Z.H; D = K.directions(w, h, jx, jy).reshape(h, w, 3)[y0:].reshape(-1, 3).astype(np.float32); t0 = time.time(); L = look.dir.astype(np.float32); o = trace(H, Z.Fo, Z.Vi, Z.D, D, 15200., L); print(f'traced {time.time() - t0:.0f} s', flush=True)
    t, what, num, ha, hb, hc, hd, cs_ = o[:, :8].T; sea_t = np.where(D[:, 2] < -.0138, EYE / np.maximum(-D[:, 2], 1e-4), -1); sea = (t <= 0) & (sea_t > 0); on = np.nonzero(t > 0)[0]; T = t[on]; P = D[on] * T[:, None] + np.array([0, 0, EYE], np.float32); u, v = (P[:, 0] - X0) / CELL - .5, (P[:, 1] - Y0) / CELL - .5; Sm = lambda im: nd.map_coordinates(im, [v, u], order=1, mode='nearest').astype(np.float32)
    n = len(on); g = np.column_stack([-Sm(Z.gx), -Sm(Z.gy), np.ones(n)]).astype(np.float32); hh, te, run, wetr = Sm(H), Sm(Z.tea), Sm(Z.run), Sm(Z.wet); slp = np.hypot(g[:, 0], g[:, 1]); wh, nu, a3, a4, a5, a6, sc_ = what[on], num[on], ha[on], hb[on], hc[on], hd[on], cs_[on]; q3 = P.astype(np.float32); f = lambda s, o_, sd: fbm(q3 / np.float32(s), 1.0, o_, .55, sd); fine = f(9, 4, 43); mid = f(120, 4, 42); px = T * math.radians((K.E1 - K.E0) / h); one = np.ones((n, 1), np.float32); c_ = lambda q: C(q) * one
    N = g / np.linalg.norm(g, axis=1, keepdims=True); sh = shadow(H, P, L, 5.); sun = np.clip(N @ L, 0, 1); up = np.ones(n, np.float32)
    # ground: meadow, tea in rows along the slope in many small fields, bare rock where it is steepest
    al = mx(c_('#4c7030'), C('#7b9a46'), st(mid, .35, .7)) * (.78 + .44 * fine)[:, None]
    q = np.column_stack([P[:, 0] + 62 * (f(70, 3, 46) - .5), P[:, 1] + 62 * (f(70, 3, 47) - .5)]); ci, cj = np.floor(q[:, 0] / 74), np.floor(q[:, 1] / 58); b1 = np.full(n, 9e9); b2 = np.full(n, 9e9); idn = np.zeros(n)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            i, j = ci + di, cj + dj; r1, r2, r3 = [(np.sin(i * 127.1 + j * 311.7 + s) * 43758.5453) % 1 for s in (.3, 1.7, 4.1)]; d = np.hypot((i + .15 + .7 * r1) * 74 - q[:, 0], (j + .15 + .7 * r2) * 58 - q[:, 1]); m = d < b1; b2 = np.where(m, b1, np.minimum(b2, d)); b1 = np.where(m, d, b1); idn = np.where(m, r3, idn)
    fe = np.exp(-((b2 - b1) / 2.4) ** 2) * st(f(90, 2, 55), .40, .56); ph = Sm(Z.Hs) / np.clip(Sm(Z.ss), .22, 1.2) / 1.9 + .35 * f(20, 2, 48) + idn * 9
    row = np.sin(ph * 2 * np.pi); vis = np.exp(-(px / .78) ** 2); band = np.sin(ph * 2 * np.pi / 7.0 + 2.2 * mid); tc = mx(c_('#3c6a20'), C('#7ba034'), np.clip(.18 + .42 * idn + .9 * (mid - .5) + .5 * (fine - .5), 0, 1)); tc = mx(tc, C('#93ad48'), st(idn, .84, .90) * .40); tc = tc * (1 + vis * .50 * row + .20 * np.exp(-(px / 3.4) ** 2) * band)[:, None] * (.82 + .36 * f(3.2, 3, 56))[:, None]; tc = mx(tc, C('#33521f'), fe * .60 * np.exp(-(px / 4) ** 2)); al = mx(al, tc, te)
    rk = c_('#80786a') * (.45 + .9 * f(22, 5, 44))[:, None]; al = mx(al, rk, st(slp + (mid - .5) * .6, 1.16, 1.42) * (1 - te)); wash = f(5, 3, 45); al = mx(al, c_('#8c8f88') * (.6 + .8 * wash)[:, None], st(wetr, .35, .8) * .85); w_ = st(run, .30, .62); al = mx(al, mx(c_('#7fa5a4'), C('#f2f7f6'), st(wash + .35 * st(slp, .15, .5), .38, .72)), w_)
    # woods: every crown with its own green, dark inside and below, lit where it looks at the sun
    k = nu / .8; big = f(260, 3, 49); lc = mx(c_('#24421c'), C('#47692a'), st(k, .05, .95)); lc = mx(lc, C('#6f8c3c'), st(k, .86, .96) * .6); lc = mx(lc, C('#32533a'), st(big, .52, .66) * .5); sc = c_('#16302a'); tree = wh == 1; spr = nu > .8; farw = (T > 9000) & (te < .5) & (hh > 6)
    cn = np.column_stack([a4, a5, np.where(spr, .55, a6 + .22)]); cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-3); cn = cn + (np.column_stack([f(2.6, 3, 51), f(2.6, 3, 52), f(2.6, 3, 53)]) - .5) * 1.5 * np.exp(-(px / 2.6) ** 2)[:, None]; cn /= np.linalg.norm(cn, axis=1, keepdims=True); hf = np.clip(a3, 0, 1); wc = np.where(spr[:, None], sc, lc) * (.55 + .90 * f(2.4, 4, 50))[:, None]; al = np.where(tree[:, None], wc, al); al = np.where(farw[:, None], mx(c_('#22391f'), C('#40602c'), st(f(30, 3, 54), .3, .7)) * .8, al)
    up = np.where(tree, .16 + .84 * hf ** 1.5, .55 + .45 * sc_); sun = np.where(tree, np.clip(cn @ L * 1.15 + .10, 0, 1) * sc_ * (.40 + .60 * hf) + .10 * hf, sun * (.25 + .75 * sc_))
    # houses: walls white, ochre or dark wood over stone, roofs of red tiles or grey tin
    wall, roof = wh == 2, wh == 3; W_ = np.array([C(q) for q in ('#efe9dc', '#e9dfc8', '#6d4f34', '#e2d8c0', '#7a5b3c', '#f1ece2')]); R_ = np.array([C(q) for q in ('#9c4a34', '#a65a42', '#7f8284', '#8d4636', '#737e86')]); i1, i2 = (nu * 5.99).astype(int), (nu * 57 % 1 * 4.99).astype(int); wc = W_[i1]; wc = np.where((a3 < 1.9)[:, None], C('#8d897c') * np.ones(3), wc); win = (np.abs((a4 * 2.6) % 1 - .5) < .17) & (np.abs((a3 / 2.7) % 1 - .55) < .20); wc = np.where(win[:, None], C('#2c3238') * np.ones(3), wc); al = np.where(wall[:, None], wc, al); al = np.where(roof[:, None], R_[i2] * (.85 + .3 * fine)[:, None], al); sun = np.where(wall, .42 + .20 * np.sign(np.sin(nu * 900)), np.where(roof, .68, sun)); sun = sun * sh; up = np.where(wall | roof, .9, up)
    # light of a breaking sky: large spots of sun wander over the hills
    spot = st(spots(P), .42, .55); sun = sun * (.10 + .90 * spot); amb = (look.zen * .35 + look.mid * .45 + look.hor * .25) * look.power * .50; c = al * (look.sun / math.pi * 1.45 * sun[:, None] + amb * ((.55 + .45 * N[:, 2:3]) * up[:, None]) * (.80 + .35 * spot)[:, None])
    haze = (look.hor * .46 + look.mid * .50 + look.zen * .10) * look.power * .92; low = st(-P[:, 2], -760, -120); ex = np.exp(-(np.maximum(T - 420, 0)[:, None] / np.array([[6900., 6100., 5100.]])) * (.62 + .70 * low)[:, None]); c = c * ex + haze * (1 - ex)
    out = np.zeros((len(D), 3), np.float32); out[on] = c; alpha = np.zeros(len(D), np.float32); alpha[on] = 1
    # the sea: a grey-blue plate with bright paths where the clouds let the sun through
    s = np.nonzero(sea)[0]
    if len(s): d = D[s]; ts = sea_t[s]; q = d * ts[:, None]; b = fbm(np.column_stack([q[:, 0] / 5200, q[:, 1] / 1300, 0 * ts]).astype(np.float32), 1.0, 4, .55, 71); sc = mx(np.broadcast_to(C('#5d8aa4'), (len(s), 3)), C('#f3efe0'), st(b, .47, .70) * .80) * look.power * .66; e = np.exp(-ts / 30000.)[:, None]; out[s] = sc * e + haze * 1.05 * (1 - e); alpha[s] = 1
    # mist: white where the sun reaches it
    rng = np.random.default_rng(seed); T_ = np.where(t > 0, t, np.where(sea, np.minimum(sea_t, 14000), 14000)).astype(np.float32); m = mist(Z.B, Z.M, H, Z.W, D, T_, rng.random(len(D)).astype(np.float32), 110, 14000.); d_ = D * np.minimum(T_, 5000)[:, None]; white = look.sun * .255 * (.30 + .70 * st(spots(d_), .40, .57))[:, None] * (.30 + .70 * m[:, 1:2]) + haze * .60; far = np.exp(-T_ / 15000.)[:, None]; white = white * far + haze * (1 - far); print(f'mist {time.time() - t0:.0f} s', flush=True)
    return out, alpha, m[:, 0], white.astype(np.float32)


def main():
    a = sys.argv[1:]; opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d; global SIZE
    if '--crop' in a: K.A0, K.A1, K.E0, K.E1 = map(float, opt('--crop').split(',')); pd = SIZE[0] / (AREA[1] - AREA[0]); SIZE = (int((K.A1 - K.A0) * pd) // 8 * 8, int((K.E1 - K.E0) * pd) // 8 * 8)
    out = opt('--out', os.path.join(ROOT, 'assets', 'sky', 'karadeniz.webp')); q = int(opt('--small', 1)); ss = int(opt('--ss', 2)); t = time.time(); look = Look('karadeniz'); look.zen, look.mid = lin('#4d83b6'), lin('#97bcd4'); W, H = SIZE[0] // q, SIZE[1] // q
    img = clouds(look, CLOUDS, W, H, int(opt('--steps', 110))); print(f'clouds {time.time() - t:.0f} s', flush=True); img = np.stack([nd.gaussian_filter(img[..., c], .6) for c in range(3)], -1).astype(np.float32)
    Z = Country(opt('--land')); print(f'country {time.time() - t:.0f} s', flush=True); y0 = max(0, int((K.E1 - 22.) / (K.E1 - K.E0) * H)); J = [(.5, .5)] if ss == 1 else [((i + .5) / ss, ((i * 5 + 2) % (2 * ss) + 1) / (2 * ss) % 1) for i in range(ss)]; acc = 0
    for i, (jx, jy) in enumerate(J):
        c, al, tr, white = landscape(look, W, H, y0, Z, jx, jy, 3 + i); f = img[y0:].reshape(-1, 3); f = np.where(al[:, None] > 0, c, f).reshape(-1, W, 3); tr = nd.gaussian_filter(tr.reshape(-1, W), 1.4 / q + .3)[..., None]; white = white.reshape(-1, W, 3); white = np.stack([nd.gaussian_filter(white[..., j], 3 / q + .3) for j in range(3)], -1); acc = acc + tone(f * tr + white * (1 - tr), look.exposure) / len(J)
    p = tone(img, look.exposure); p[y0:] = acc; p = p + (np.random.default_rng(2).random((*p.shape[:2], 1)) - .5) / 255; os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); im = Image.fromarray((np.clip(p, 0, 1) * 255 + .5).astype(np.uint8))
    if out.endswith('.webp'):
        for ql in range(90, 50, -3):
            im.save(out, 'WEBP', quality=ql, method=6)
            if os.path.getsize(out) <= 700 * 1024: break
    else: im.save(out, quality=90) if out.endswith('.jpg') else im.save(out)
    print(f'{out}: {im.size}, {os.path.getsize(out) // 1024} KB, {time.time() - t:.0f} s', flush=True)


if __name__ == '__main__': main()
