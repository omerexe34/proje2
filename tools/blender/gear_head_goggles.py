"""The race goggles as fields (gear_head_field.py): every part is a solid in the coordinates of its lens, s = arc along the lens (mm), y, d = height over the lens;
u = distance inwards from the outer edge of the frame. Millimetres, game axes, right half. Face foam ends on the skin of the four riders (gear_head_faces.npz, made by tmp-free
measuring of assets/models/face_*.glb from the front: nearest and farthest skin of all of them).
  yaris  rigid frame with facets, moulded lens snapped in from the front (edge, tabs), face frame behind a shadow gap, vents, outriggers on a hinge, nose guard, tear-off posts and films
  hafif  lens almost to the edge, behind it an open lattice of ribs, strap fixed at the frame itself
  retro  soft, wide, round moulding with ribs, clear lens on six pins"""
import math, os, time
import numpy as np
from gear_head_make import *
from gear_head_field import jit, rmax, rmin, smx, smn, step, tab, poly, line, curve, outline, boxed, many
from gear_head_tex import *
import gear_head_soft as soft

_f = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gear_head_faces.npz'))


def _soft(m):
    from scipy.ndimage import gaussian_filter
    k = (m > 5).astype(float); return np.ascontiguousarray(gaussian_filter(m * k, 1.5) / np.maximum(gaussian_filter(k, 1.5), 1e-3) * (gaussian_filter(k, 1.5) > .02))


FAR, NEAR = _soft(_f['far'].astype(float)), _soft(_f['near'].astype(float))


@jit
def skin(y, z, M):
    """x of the skin in front of (y, z)."""
    a = min(max(y + 75.0, 0.0), 149.999); b = min(max(z, 0.0), 94.999); i = int(a); j = int(b); u = a - i; v = b - j; return (1 - u) * ((1 - v) * M[i, j] + v * M[i, j + 1]) + u * ((1 - v) * M[i + 1, j] + v * M[i + 1, j + 1])


def sym(*pts, r=16.0, soft_=3.4):
    """Outline that is the same on both sides, given from the top centre round the right side to the nose."""
    P = [tuple(p) + (r,) if len(p) == 2 else tuple(p) for p in pts]; P = [p[:2] + (p[2] * soft_,) for p in P]; L = [(-p[0],) + p[1:] for p in P[::-1] if p[0] > 0]; return outline(P + L)          # wide corners: the sides flow into each other


# ---- places on the lens: (radius, centre x, lean, bow)
FORM = dict(goggles_yaris=(100.0, 23.0, .05, 900.0), goggles_retro=(98.0, 24.0, .03, 1e9), goggles_hafif=(96.5, 26.5, .02, 560.0), glasses_kalkan=(90.5, 28.0, 0.0, 330.0))
OUT = dict(goggles_yaris=sym((0, 47.5, 60), (42, 50.5, 60), (86, 44.5, 22), (107, 25, 20), (111, 1, 26), (104, -25, 22), (84, -45, 18), (58, -52, 20), (35, -44, 18), (17, -24, 18), (0, -17.5, 12)),
           goggles_retro=sym((0, 46, 60), (40, 48.5, 40), (80, 43, 30), (101, 25, 26), (106, 0, 30), (99, -25, 26), (79, -43, 24), (55, -50.5, 24), (34, -42, 22), (17, -23.5, 18), (0, -16.5, 12)),
           goggles_hafif=sym((0, 43.5, 60), (42, 46.5, 50), (82, 41.5, 24), (102, 25, 24), (107, 2, 30), (100, -21, 24), (82, -39.5, 22), (59, -46.5, 22), (37, -39.5, 20), (18, -22.5, 20), (0, -15.5, 14)),
           glasses_kalkan=sym((0, 27, 60), (40, 29, 50), (76, 27.5, 30), (97, 21, 14), (103, 9, 14), (99, -6, 24), (86, -22, 24), (66, -32.5, 22), (45, -33, 20), (28, -23, 18), (14.5, -9, 16), (0, -3, 10)))
EDGE = dict(goggles_yaris=5.2, goggles_retro=10.4, goggles_hafif=1.2)          # the lens begins this far inside the outer edge
PIVOT = (60.6, 91.0)


def at(nm, s, y, d):
    """Point and outward normal at a place on the lens."""
    R, c, lean, bow = FORM[nm]; a = s / R; cx = c - lean * y - y * y / bow; n = unit(np.array([math.cos(a), (lean + 2 * y / bow) * math.cos(a), math.sin(a)])); return np.array([cx + R * math.cos(a), y, R * math.sin(a)]) + n * d, n


def edge_at(nm, s, top):
    """Point of the outer edge above s (upper or lower side) and the direction inwards."""
    Q = OUT[nm][2:]; y = np.array([(Q[i] + (Q[i + 1] - Q[i]) * (s - Q[i, 0]) / (Q[i + 1, 0] - Q[i, 0]))[1] for i in range(len(Q) - 1) if (Q[i, 0] - s) * (Q[i + 1, 0] - s) <= 0 and Q[i, 0] != Q[i + 1, 0]]); yy = y.max() if top else y.min(); i = np.argmin(np.hypot(Q[:-1, 0] - s, Q[:-1, 1] - yy)); t = unit(Q[min(i + 2, len(Q) - 1)] - Q[max(i - 2, 0)]); n = np.array([-t[1], t[0]]); n = n if poly(s + n[0], yy + n[1], OUT[nm]) < 0 else -n; return np.array([s, yy]), n


def tabs(nm, L): return np.ascontiguousarray([np.r_[edge_at(nm, abs(s), y > 0)] for s, y in L]) if L else np.zeros((0, 4))


def SIDE_TAB(nm, y): Q = OUT[nm][2:]; return np.r_[max(Q[i, 0] + (Q[i + 1, 0] - Q[i, 0]) * (y - Q[i, 1]) / (Q[i + 1, 1] - Q[i, 1]) for i in range(len(Q) - 1) if (Q[i, 1] - y) * (Q[i + 1, 1] - y) <= 0 and Q[i, 1] != Q[i + 1, 1]), y, -1.0, 0.0]
CODE = '''
@jit
def sd(x, y, z): cx = CX - LEAN * y - y * y / BOW; return R0 * math.atan2(z, x - cx), (math.sqrt((x - cx) ** 2 + z * z) - R0)

@jit
def wid(s, y):
    """Width of the front face of the frame: slim over the brow, broad below and towards the outriggers."""
    t = step(14.0, -16.0, y); return (1 - t) * tab(WTOP, s) + t * tab(WLOW, s)

@jit
def foam(x, y, z):
    """Three layers from the face frame to the skin, every one with a round edge; it gets wider towards the face."""
    s, d = sd(x, y, z); v = BACK - d; u = -poly(s, y, OUTL); q = u + .16 * max(v, 0.0); g = 1.1 * math.exp(-((v - 6.0) / 1.0) ** 2) + 1.1 * math.exp(-((v - 12.6) / 1.0) ** 2)
    f = rmax(1.2 + g - q, q - 11.5 - 3.0 * step(70, 100, s) + .3 * g, 1.6); f = rmax(f, -v, .8); return max(f, skin(y, z, FAR) - 1.0 - x)

@jit
def arm(x, y, z):
    """Outrigger: from the hinge behind the edge of the frame to the bar that carries the strap."""
    a = (x - 62.0) * -.68 + (z - 98.0) * .733; f = abs(line(x, z, PLAN)) - 2.1; h = abs(y) - tab(HIGH, z); f = rmax(f, h, 1.2); slot = rmax(abs(a - 1.2) - 2.7, abs(y) - 23.4, 1.2); f = rmax(f, -slot, .7)
    if WINDOW > 0: w = rmax(rmax(abs(z - 93.6) - 1.7, abs(y) - WINDOW, 1.4), 2.2 - abs(y), .8); f = rmax(f, -w, .6)
    return f
'''
F_YARIS = CODE + '''
@jit
def rim(x, y, z):
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); W = wid(s, y); f = rmax(-u, -(d + 9.0), .4)
    f = rmax(f, (d + 1.2 - 1.3 * u) * .61, .3); f = rmax(f, d - 2.9 + .10 * (u - 3.1), .3); f = rmax(f, (d - 2.75 + .62 * (u - W + 2.6)) * .85, .3); f = rmax(f, u - W, .3)          # outer facet, land, lip that falls to the lens
    if abs(y) > 20 and s < 92 and d < 0: q = abs((s + (0.0 if y > 0 else 5.0)) % 16.0 - 8.0) - 5.9; v = rmax(rmax(q + .35 * (d + 5), abs(d + 5.4) - 1.75, 1.2), s - 90.0, .5); f = rmax(f, -max(v, 24.0 - abs(y)), .35)          # vents
    for i in range(len(TABS)):
        a, b, n, m = TABS[i, 0], TABS[i, 1], TABS[i, 2], TABS[i, 3]; e = (s - a) * n + (y - b) * m - W; t = (y - b) * n - (s - a) * m
        if abs(t) < 8 and -5 < e < 6: f = rmin(f, rmax(rmax(rmax(abs(t) - 3.3 + .2 * max(e, 0.0), e - 1.9, .9), -2.4 - e, .3), rmax(d - 1.9 + .10 * e, .1 - d, .2), .3), .3)          # small tongues of the frame hold the lens
    return f

@jit
def seat(x, y, z):
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); W = wid(s, y); f = rmax(rmax(W - 1.4 - u, u - W - 4.4, .3), rmax(d + 1.1, -(d + 11.5), .4), .4); return f

@jit
def back(x, y, z):
    """Face frame: behind a shadow gap of 1.3 mm, with notches below the vents."""
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); e = u + .5; f = rmax(-e, u - wid(s, y) - 5.0, .5); f = rmax(f, rmax(d + 10.3, -(d + 17.2), .5), .5); f = rmax(f, (d + 11.6 - 1.0 * e) * .71, .4); f = rmax(f, (-15.0 - d - 1.1 * e) * .67, .4)
    if abs(y) > 20 and s < 92: q = abs((s + (0.0 if y > 0 else 5.0)) % 16.0 - 8.0) - 3.6; f = rmax(f, -rmax(rmax(q, u - 2.2, .8), abs(d + 14.0) - 1.4, .8), .4)
    return f

@jit
def guard(x, y, z):
    """Nose guard: plugs in below the nose arch."""
    s, d = sd(x, y, z); p = poly(s, y, GUARD); e = d + 1.9 + .0030 * (y + 14.0) ** 2; f = rmax(p, abs(e) - .75, .6); f = rmin(f, rmax(abs(p + 1.0) - 1.0, abs(e) - 1.05, .6), .5)
    for i in range(3): yy = -26.5 - 5.0 * i; f = rmax(f, -rmax(abs(s - 6.4 - .4 * i) - 2.7 + .2 * i, abs(y - yy + .30 * (s - 6)) - .8, .7), .3)
    return f
'''
F_RETRO = CODE + '''
@jit
def rim(x, y, z):
    """Soft moulding: a round bead, a step down to the lens, ribs at the temples, vents through the side wall."""
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); k = tab(WID, s); t = (u - 3.6 * k) / (3.6 * k); top = 3.6 - 3.4 * abs(t) ** 2.4 if abs(t) < 1.3 else -2.8; f = rmax(-u, -(d + 9.5), .8); low = 1.7 - .10 * (u - 7.2 * k); f = rmax(f, min((d - top) * .8, d - low) if u > 3.6 * k else (d - top) * .8, .5); f = rmax(f, u - 9.8 * k, .6)
    if s > 84 and abs(y) < 27: q = abs(y % 5.4 - 2.7) - 1.0; f = rmax(f, -rmax(rmax(q, u - 6.0 * k, .8), .5 - d - 0.0 * s, .8) if d > -.4 else -9.0, .5)
    if abs(y) > 20 and s < 88 and d < 0: q = abs((s + (0.0 if y > 0 else 4.0)) % 13.0 - 6.5) - 4.5; v = rmax(rmax(q, abs(d + 5.2) - 1.9, 1.7), s - 86.0, .5); f = rmax(f, -max(v, 24.0 - abs(y)), .5)
    for i in range(len(TABS)):
        a, b, n, m = TABS[i, 0], TABS[i, 1], TABS[i, 2], TABS[i, 3]; e = (s - a) * n + (y - b) * m - 11.6 * k; t = (y - b) * n - (s - a) * m; f = rmin(f, rmax(math.sqrt(t * t + min(e, 0.0) ** 2 + max(e, 0.0) ** 2) - 3.7, abs(d - .6) - 1.1, .6), .8)          # ears round the pins
    return f

@jit
def seat(x, y, z):
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); k = tab(WID, s); return rmax(rmax(5.4 * k - u, u - 13.4 * k, .4), rmax(d + 2.6, -(d + 11.5), .5), .5)

@jit
def back(x, y, z):
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); k = tab(WID, s); e = u + .3; f = rmax(-e, u - 12.6 * k, .8); f = rmax(f, rmax(d + 10.8, -(d + 17.2), .8), 1.6); return f

'''
F_HAFIF = CODE + '''
@jit
def rim(x, y, z):
    """Thin carrier behind the lens with an open lattice of slanting ribs in its wall; below the lens the lattice comes to the front as a broad frame; closed at the temples, where the strap is fixed."""
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); W = wid(s, y); low = step(10.0, -14.0, y); f = rmax(-u, u - 4.2 + 1.8 * low, .3); f = rmax(f, rmax(d + 1.5, -(d + 13.6), .4), .4); f = rmax(f, (d + 2.6 - 1.0 * u) * .707, .3)
    a = s % 34.0 - 17.0; q = abs(abs(a) - 8.5 + (.62 if y > 0 else -.62) * (d + 8.4)) - 6.6; v = rmax(rmax(q, abs(d + 8.4) - 3.0, 1.5), s - 89.0, .8); f = rmax(f, -max(v, 17.0 - abs(y)), .45)
    h = rmax(rmax(-u, u - W + .3, .3), rmax(d - 1.9, -(d + 3.4), .4), .4); h = rmax(h, (d + .4 - 1.25 * u) * .62, .3); h = rmax(h, (d - 1.7 + .7 * (u - W + 2.2)) * .82, .3); h = rmax(h, 3.2 - W, .5)
    q = abs((s + .75 * u) % 12.5 - 6.25) - 4.5; v = rmax(rmax(q, abs(u - .5 * W) - .5 * W + 2.15, 1.0), max(19.0 - s, s - 98.0), .8); h = rmax(h, -v, .35); return rmin(f, h, .4)

@jit
def seat(x, y, z):
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); W = wid(s, y); low = step(10.0, -14.0, y); return rmax(rmax(4.6 - 1.8 * low - u, u - 7.6 - .5 * W * low, .3), rmax(d + 2.0 + 4.0 * low, -(d + 14.0), .4), .4)

@jit
def back(x, y, z):
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); e = u + .6; f = rmax(-e, u - 9.6 - .6 * wid(s, y), .5); f = rmax(f, rmax(d + 13.9, -(d + 17.2), .5), .8); return f

'''
F_KALKAN = CODE + '''
@jit
def rim(x, y, z):
    """Bar over the upper edge of the shield; at the temples it runs out into the block of the hinge."""
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); w = 4.4 + 7.5 * step(70, 98, s); f = rmax(-(u + 1.5), u - w, .5); f = rmax(f, rmax(d - 2.3, -(d + 4.6 + 3.0 * step(72, 98, s)), .5), .5); f = rmax(f, (d - .9 - .8 * (u + 1.5)) * .78, .35); f = rmax(f, 7.0 - 1.5 * step(80, 100, s) - y, 1.2)
    q = abs((s + 4.0) % 15.0 - 7.5) - 5.0; v = rmax(rmax(q, abs(u - 1.9) - .95, .8), s - 66.0, .5); f = rmax(f, -v, .35); return f


@jit
def nose(x, y, z):
    """Soft rubber: a saddle in the nose arch whose two wings lie on the nose."""
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); b = 3.0 + 13.0 * step(3.0, 17.0, s); f = rmax(rmax(-(u + 1.6), u - 2.4, 1.1), rmax(d + .9, -(d + b), .8), 1.1); f = rmax(f, s - 25.0, 2.0); f = rmax(f, y - 3.0, 1.0); return max(f, skin(y, z, FAR) - .5 - x)
'''
SET = dict(
    glasses_kalkan=dict(code=F_KALKAN, BACK=-17.0, WID=curve((0, 1.0), (50, 1.0), (103, 1.0)), TAB=[], SIDE=[], PLAN=[(60, 80), (58, 90)], HIGH=[(80, 17), (90, 17)], WINDOW=0.0, PARTS=dict(rim=(620, .6), nose=(200, .7))),
    goggles_yaris=dict(code=F_YARIS, BACK=-17.0, WTOP=curve((0, 6.4), (50, 6.6), (88, 8.6), (111, 11.5)), WLOW=curve((0, 6.4), (18, 6.8), (40, 8.6), (62, 9.2), (90, 10.0), (111, 11.5)), WID=curve((0, 1.12), (50, 1.16), (88, 1.5), (111, 1.8)), TAB=[(26, 1), (74, 1), (30, -1), (72, -1)], SIDE=[14, -12], PLAN=[(64.5, 79), (61.4, 85.5), (61.2, 91), (62.4, 95.2), (61.3, 99), (56.8, 103.2)], HIGH=[(80, 17), (90, 17.5), (93, 24), (96, 27), (104, 27)], WINDOW=13.0,
                       PARTS=dict(rim=(1290, .6), seat=(60, 1.0), back=(220, .8), foam=(320, .8), arm=(200, .7), guard=(220, .5))),
    goggles_retro=dict(code=F_RETRO, BACK=-17.0, WID=curve((0, 1.0), (50, 1.0), (86, 1.10), (106, 1.18)), TAB=[(34, 1), (46, -1)], SIDE=[2], PLAN=[(66.5, 76), (63, 83.5), (62.8, 90.5), (62.8, 95.5), (61.2, 99.2), (56.8, 103.2)], HIGH=[(80, 19), (90, 19.5), (94, 25), (97, 27), (104, 27)], WINDOW=0.0,
                       PARTS=dict(rim=(1430, .65), seat=(90, 1.0), back=(200, .9), foam=(350, .8), arm=(230, .7))),
    goggles_hafif=dict(code=F_HAFIF, BACK=-17.0, WTOP=curve((0, 1.2), (60, 1.3), (90, 2.2), (107, 5.0)), WLOW=curve((0, 5.0), (15, 5.6), (34, 8.6), (60, 9.6), (88, 9.0), (107, 6.4)), WID=curve((0, 1.0), (50, 1.0), (88, 1.1), (107, 1.2)), TAB=[], SIDE=[], PLAN=[(67, 76), (64.2, 83.5), (64, 90.5), (63, 95.8), (61.2, 99.2), (56.8, 103.2)], HIGH=[(80, 21), (90, 22.5), (95, 26), (104, 27)], WINDOW=0.0,
                       PARTS=dict(rim=(1580, .6), seat=(110, 1.0), back=(200, .9), foam=(350, .8), arm=(220, .7))))
GUARD = sym((0, -13, 8), (12, -18, 8), (17.5, -33, 9), (13, -42.5, 7), (0, -45, 30), soft_=1.0)


def fields(nm):
    D = SET[nm]; R, c, lean, bow = FORM[nm]; T = tabs(nm, D['TAB']); T = np.vstack([T] + [SIDE_TAB(nm, y) for y in D['SIDE']]) if D['SIDE'] else T; ns = dict(globals(), R0=R, CX=c, LEAN=lean, BOW=bow, OUTL=OUT[nm], TABS=np.ascontiguousarray(T.reshape(-1, 4)), WID=D['WID'], WTOP=D.get('WTOP', D['WID']), WLOW=D.get('WLOW', D['WID']), BACK=D['BACK'], PLAN=boxed(D['PLAN']), HIGH=curve(*D['HIGH'], soft=1.0), WINDOW=D['WINDOW'])
    exec(D['code'], ns); return ns


def coords(nm, P): R, c, lean, bow = FORM[nm]; q = P[:, 0] - (c - lean * P[:, 1] - P[:, 1] ** 2 / bow); return R * np.arctan2(np.abs(P[:, 2]), q), P[:, 1], np.hypot(q, P[:, 2]) - R
def depth_in(nm, s, y): f = _many2(poly, OUT[nm]); return -f(np.ascontiguousarray(s, float), np.ascontiguousarray(y, float))


def _many2(f, Q):
    import numba as nb
    @nb.njit(fastmath=True, error_model='numpy')
    def run(a, b):
        o = np.empty(len(a))
        for i in range(len(a)): o[i] = f(a[i], b[i], Q)
        return o
    return run


def arc(nm, s, y):
    """Way along the outer edge from the top centre (mm)."""
    Q = OUT[nm][2:]; Q = Q[Q[:, 0] >= -1e-6]; k = int(np.argmax(np.linalg.norm(np.diff(Q, axis=0), axis=1))) if np.linalg.norm(np.diff(Q, axis=0), axis=1).max() > 20 and Q[0, 1] < 0 else -1; Q = np.vstack([Q[k + 1:], Q[:k + 1]]) if k >= 0 else Q; f = np.linspace(0, 1, 900); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; W = np.stack([np.interp(f * L[-1], L, Q[:, i]) for i in (0, 1)], 1); from_top = f * L[-1] if W[0, 1] > W[-1, 1] else (1 - f) * L[-1]; return from_top[cKDTree(W).query(np.stack([s, y], 1))[1]]


def width(nm, s): W = SET[nm]['WID']; return np.interp(s, W[0] + np.arange(len(W) - 2), W[2:])
def wide(nm, s, y):
    """Width of the front face (`wid` for arrays)."""
    D = SET[nm]; f = lambda W: np.interp(s, W[0] + np.arange(len(W) - 2), W[2:]); t = np.clip((14.0 - y) / 30.0, 0, 1); t = t * t * t * (t * (6 * t - 15) + 10); return (1 - t) * f(D['WTOP']) + t * f(D['WLOW'])
def lens_in(nm, s, y): return depth_in(nm, s, y) - (wide(nm, s, y) + (.45 if nm == 'goggles_yaris' else -.1) if 'WTOP' in SET[nm] else 9.2 * width(nm, s) if nm == 'goggles_retro' else 0.0)          # distance inside the edge of the lens


def art(nm, s, y):
    """Colours of a frame over the lens: red = second colour, green = accent (0 … 1)."""
    u = depth_in(nm, s, y); k = width(nm, s); ln = lambda v, lo, hi: np.clip(np.minimum(v - lo, hi - v) * 4 + .5, 0, 1); Z = np.zeros(len(s))
    if nm == 'goggles_yaris':
        e = s + .30 * y; R = np.maximum(ln(e, 97.5, 400), ln(u - wide(nm, s, y), -3.72, -2.88)); G = ln(e, 94.3, 96.2) * ln(u, -20, 60)          # dark temples and a dark groove round the lens, one slash of the accent
        return R, G
    if nm == 'goggles_retro': return ln(np.abs(y), -9, 27.0) * ln(s, 84, 400) * ln(u, -90, 6.4 * k), ln(u, 7.4 * k - .55, 7.4 * k + .55)
    return Z, Z


def place(nm, s, y, d=0.0):
    """Points and normals at places on the lens (arrays)."""
    R, c, lean, bow = FORM[nm]; s, y, d = np.broadcast_arrays(np.asarray(s, float), np.asarray(y, float), np.asarray(d, float)); a = s / R; cx = c - lean * y - y * y / bow; n = unit(np.stack([np.cos(a), (lean + 2 * y / bow) * np.cos(a), np.sin(a)], -1)); return np.stack([cx + R * np.cos(a), y, R * np.sin(a)], -1) + n * d[..., None], n


def lens(nm, m, top=.9, side=False):
    """Moulded lens: a net over the outline with exact normals and round it the bright cut edge."""
    from scipy.spatial import Delaunay
    from skimage.measure import find_contours
    h = .5; S, Y = np.arange(0, 118, h), np.arange(-60, 60, h); A, B = np.meshgrid(S, Y, indexing='ij'); f = lambda a, b: lens_in(nm, np.ravel(a), np.ravel(b)).reshape(np.shape(a)); C = max(find_contours(f(A, B), 0.0), key=len) * h + [0, -60]; C = C[::-1] if C[0, 1] < C[-1, 1] else C; C = C[np.r_[True, np.linalg.norm(np.diff(C, axis=0), axis=1) > .05]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; t = np.gradient(C, axis=0); from_ = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
    from scipy.ndimage import gaussian_filter1d
    bend = np.minimum(np.abs(np.gradient(gaussian_filter1d(from_, 8), L)), .15); need = np.r_[0, np.cumsum((np.diff(L)) * (.085 + 1.9 * bend[1:]))]; n = int(math.ceil(need[-1])); q = np.stack([np.interp(np.linspace(0, need[-1], n + 1), need, C[:, i]) for i in (0, 1)], 1); q[[0, -1], 0] = 0; e = .4; G = np.stack([(f(q[:, 0] + e, q[:, 1]) - f(q[:, 0] - e, q[:, 1])), (f(q[:, 0], q[:, 1] + e) - f(q[:, 0], q[:, 1] - e))], 1); G[[0, -1], 0] = 0; G = unit(G); p = q + G * 1.0; p[[0, -1], 0] = 0
    a, b = np.meshgrid(np.arange(0, 112, 13.0), np.arange(-52, 52, 17.0), indexing='ij'); b = b + (np.arange(a.shape[0])[:, None] % 2) * 8.5; I = np.stack([a.ravel(), b.ravel()], 1); I = I[f(I[:, 0], I[:, 1]) > 6.5]; V = np.vstack([p, I]); T = Delaunay(V).simplices; c = V[T].mean(1); T = T[(f(c[:, 0], c[:, 1]) > 1.0)]; e1, e2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]; T = T[np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > .05]
    uv = lambda v: np.stack([256 - v[:, 0] * 2.3, soft.LENS_Y[nm] + 110 - v[:, 1] * 2.3], 1) / [512, 1024]; P, N = place(nm, V[:, 0], V[:, 1], top); g = Mesh(); g.add(P, N, T, 'LENS', uv(V), None, 'lens'); X = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); bad = np.sum(X * N[T[:, 0]], 1) < 0; g.F[bad] = g.F[bad][:, ::-1]
    loops = []; k = len(p)
    for w, d, ang in (((q, top - 1.0, 48), (p, top, 40)) if not side else ((q, top - 2.2, 90), (q, top - .9, 80), None, (q, top - .9, 50), (p, top, 38))) if not side else ((q, top - 2.2, 88), (q, top - .8, 62), (p, top, 34)):
        P, N = place(nm, w[:, 0], w[:, 1], d); O = place(nm, w[:, 0] - G[:, 0], w[:, 1] - G[:, 1], d)[0] - P; O[[0, -1], 2] = 0; O = unit(O - N * np.sum(O * N, 1, keepdims=True)); nn = unit(N * math.cos(ang * RAD) + O * math.sin(ang * RAD)); u = uv(w); loops.append((P, nn, u, u[0]))
    strips(g, loops, 'LENS', False, 'lens'); m.merge(g.orient() if False else g)


def side_foam():
    """Soft filling between the frame of a goggle and the cheek pads of a full-face helmet: no skin shows beside the goggle. Belongs to the strap of these helmets."""
    R, c, lean, bow = FORM['goggles_hafif']; ns = dict(globals(), HOUT=OUT['goggles_hafif'], R0=R, CX=c, LEAN=lean, BOW=bow); exec('''
@jit
def block(x, y, z):
    f = rmax(rmax(x - 57.0 + .28 * (z - 68.0), 34.0 - x, 5.0), abs(y) - 41.0, 7.0); f = rmax(f, abs(z - 83.0) - 16.0, 5.0); s = R0 * math.atan2(z, x - CX + LEAN * y + y * y / BOW)
    p = rmax(rmax(x - skin(y, z, NEAR) - 6.0, 50.0 - z, 4.0), rmax(abs(y) - 43.0, z - 98.0, 5.0), 5.0); p = rmax(p, -(poly(s, y, HOUT) + 5.0), 2.0)          # a soft edge on cheek and temple, outside the goggle
    f = rmin(f, p, 4.0); return max(f, skin(y, z, FAR) - 1.0 - x)
''', ns); P, N, F = fl.dense(many(ns['block']), 1.3, lo=(20, -50), hi=(70, 50), wide=108.0); keep = ~((P[:, 0] < _skin(P) - 3) | (P[:, 0] < 36.0))[F].all(1); u, v = np.unique(F[keep], return_inverse=True); (p, n, f), = fl.light([dict(P=P[u], N=N[u], F=v.reshape(-1, 3), tris=210, nw=.35, err=9.0)]); m = Mesh(); m.add(p, n, f, 'BLACK', bk('foam', p[:, 1] + 60, 1 + np.abs(p[:, 2] - 68) * .19), np.ones((len(p), 3)) * .8); return m


def solids(nm, quick=False):
    """Dense and light meshes of all parts. -> {part: (P, N, F)}"""
    ns = fields(nm); D = SET[nm]['PARTS']; hi = {}
    for n, (tris, h) in D.items(): t = time.time(); hi[n] = fl.dense(many(ns[n]), h * (1.5 if quick else 1.0), lo=(0, -62), hi=(140, 62), wide=112.0); print('   ', nm, n, len(hi[n][2]), '%.1f s' % (time.time() - t), flush=True)
    jobs = []; H, T = head(); see = Rays([(P, F) for P, _, F in hi.values()] + [(H, T)])
    for n, (P, N, F) in hi.items():
        v = Helmet.sky(see, P, N, 40) > .004; v[F[v[F].any(1)].ravel()] = True; v |= P[:, 2] < 3.5; k = v[F].any(1); u, v = np.unique(F[k], return_inverse=True); P, N, F = P[u], N[u], v.reshape(-1, 3)          # what nobody can see goes first, but never at the seam in the middle: its edge would slip aside there and leave a notch
        s, y, d = coords(nm, P); w = np.ones(len(P))
        if n == 'foam': k = (P[:, 0] < _skin(P) - 3.0) & (P[:, 2] > 3.5); keep = ~k[F].all(1); u, v = np.unique(F[keep], return_inverse=True); P, N, F, w = P[u], N[u], v.reshape(-1, 3), w[u]          # what lies in the head
        if n == 'rim': w = np.where(d < -8.5, .5, 1.0)
        jobs.append(dict(P=P, N=N, F=F, W=w, tris=int(D[n][0] * (.6 if quick else 1)), nw=.6 if n in ('rim', 'arm', 'guard', 'nose') else .4, err=9.0))
    lo = dict(zip(hi, fl.light(jobs))); return {n: crisp(many(ns[n]), p, f) for n, (p, _, f) in lo.items()}, hi


def crisp(f, P, F, turn=30.0):
    """Normals for every corner of a light triangle, read from the field a little inside the triangle, so that a facet keeps its own light up to its edge. Corners of a point that agree share one vertex. -> P, N, F"""
    c = P[F]; mid = c.mean(1, keepdims=True); q = (c * .80 + mid * .20).reshape(-1, 3); G = unit(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])); g3 = np.repeat(G, 3, 0); _, N = fl.drop(f, q, 3, reach=.8); d = np.sum(N * g3, 1); N = np.where((d < .5)[:, None], unit(N * .15 + g3), N); N[np.abs(c.reshape(-1, 3)[:, 2]) < 1e-6, 2] *= 1.0
    v = F.ravel(); order = np.argsort(v, kind='stable'); lim = math.cos(turn * RAD); out_p, out_n, new = [], [], np.empty(len(v), int); i = 0
    while i < len(order):
        j = i
        while j < len(order) and v[order[j]] == v[order[i]]: j += 1
        groups = []
        for k in order[i:j]:
            for gr in groups:
                if gr[0] @ N[k] / (np.linalg.norm(gr[0]) + 1e-9) > lim: gr[0] = gr[0] + N[k]; gr[1].append(k); break
            else: groups.append([N[k].copy(), [k]])
        for s_, ks in groups:
            n = s_.copy()
            if abs(P[v[ks[0]], 2]) < 1e-6 and abs(n[2]) < .7 * np.linalg.norm(n): n[2] = 0
            new[ks] = len(out_p); out_p.append(P[v[ks[0]]]); out_n.append(n / (np.linalg.norm(n) + 1e-9))
        i = j
    return np.array(out_p), np.array(out_n), new.reshape(-1, 3)


def _skin(P): f = _many2(skin, NEAR); return f(np.ascontiguousarray(P[:, 1]), np.ascontiguousarray(np.abs(P[:, 2])))


def head():
    """The skin as a grid: shades the inside of the goggle."""
    y, z = np.arange(-74, 75, 4.0), np.arange(-92, 93, 4.0); Y, Z = np.meshgrid(y, z, indexing='ij'); P = np.stack([0 * Y, Y, Z], -1).reshape(-1, 3); P[:, 0] = _skin(P); return P, grid_faces(len(y), len(z))


def make(nm, quick=False):
    lo, hi = solids(nm, quick); m = Mesh(); CH = soft.CHART[nm]; uvf = lambda P: (lambda s, y, d: np.stack([CH[0] + s * 2.6, CH[1] - y * 2.6], 1) / soft.A_)(*coords(nm, P))
    for n, (P, N, F) in lo.items():
        if n == 'rim': m.add(P, N, F, 'GOG', uvf(P))
        elif n == 'arm': X = soft.ARMS[nm]; m.add(P, N, F, 'GOG', np.stack([X[0] + (P[:, 2] - 80) * 1.5 * 2.6, X[1] - P[:, 1] * 2.6], 1) / soft.A_, None, 'arm')
        else:
            s, y, d = coords(nm, P); r = arc(nm, s, y); u = depth_in(nm, s, y); C = np.ones((len(P), 3)) * dict(foam=1.0, seat=.8, back=1.0, guard=1.25, nose=1.3)[n]          # the pictures of foam and plastic run along the frame
            if n == 'foam': v = SET[nm]['BACK'] - d; U = bk('foam', r, np.where(v < 6, .6 + v * 1.15, np.where(v < 12.6, 8.9 + (v - 6) * 1.08, np.minimum(17.3 + (v - 12.6) * .7, 24.3)))); C[v > 12.6] *= [1.9, 1.86, 1.8]          # fleece on the skin
            else: U = bk('rubber' if n in ('guard', 'nose') else 'grain', r, (2 + (u - d) * .28) if n in ('guard', 'nose') else 3 + np.clip(u - d, 0, 30) * .5)
            m.add(P, N, F, 'BLACK', U, C)
    lens(nm, m, {'goggles_retro': -.5, 'goggles_yaris': .65}.get(nm, .9), nm in ('goggles_hafif', 'glasses_kalkan'))
    sw = soft.sw
    def stud(s, y, d, prof, col=0, segs=10): p, n = at(nm, s, y, d); lathe(m, p, n, prof, segs, 'GOG' if col is not None else 'BLACK', (lambda P, a, d_: sw(col, len(P))) if col is not None else (lambda P, a, d_: bk('metal', a * 2.5, np.full(len(a), 1 + d_ % 5))))
    barrel = lambda r, h, col=1: lathe(m, np.array([PIVOT[0], -h / 2, PIVOT[1]]), (0, 1, 0), [(.01, 0, -90), (r - .9, 0, -80), (r, .9, 0), (r, h * .28, 0), (r - .7, h * .30, 0), (r - .7, h * .36, 0), (r, h * .38, 0), (r, h * .62, 0), (r - .7, h * .64, 0), (r - .7, h * .70, 0), (r, h * .72, 0), (r, h - .9, 0), (r - .9, h, 80), (.01, h, 90)], 10, 'GOG', lambda P, a, d_: sw(col, len(P)), up=(1, 0, 0))
    pin = [(2.1, -.6, 0), (2.0, 1.3, 0), (3.1, 1.7, -10), (3.1, 2.4, 30), (2.4, 3.0, 70), (.01, 3.1, 90)]
    if nm == 'goggles_yaris': barrel(4.0, 33.0); stud(90.0, 2.0, 1.0, pin, None)
    if nm == 'goggles_retro':
        T = fields(nm)['TABS']
        for a, b, n_, m_ in T: k = tab(SET[nm]['WID'], float(a)); stud(a + n_ * 11.6 * k, b + m_ * 11.6 * k, 1.6, [(2.3, -.4, 0), (2.3, .7, 20), (1.7, 1.2, 60), (.01, 1.3, 90)], None, 10)
    flip = {'lens': (0.0, 1.0)}
    if nm == 'glasses_kalkan': g = soft.g_kalkan(arms=True); m.merge(g.m); flip['arm'] = g.flip
    m = m.clean().orient(); l = m.mirrored(flip)
    if nm == 'glasses_kalkan': i = np.unique(l.F[np.array(l.T) == 'arm']); l.UV[i, 1] += 40 / soft.A_
    full = Mesh().merge(m).merge(l)
    if nm == 'goggles_yaris':                                 # films on his left post: three sheets that end in a tab
        for i in range(3):
            q = round_poly([(-7, -6, 4), (13 + 2.2 * i, -7 - .8 * i, 4), (13 + 2.2 * i, 7 + .8 * i, 5), (-7, 6, 4)], 4); X = np.array([at(nm, 90.0 + a, 2.0 + b + .06 * a * i, 1.35 + .28 * i + .0045 * max(a, 0) ** 2 * (1.2 + .5 * i))[0] for a, b in q]) * [1, 1, -1]; nn = np.array([at(nm, 90.0 + a, 2.0 + b, 0)[1] for a, b in q]) * [1, 1, -1]; c = X.mean(0); P = np.vstack([X, c[None]]); N = np.vstack([nn, unit(nn.mean(0))[None]]); T = np.array([(j, (j + 1) % len(q), len(q)) for j in range(len(q))]); g = Mesh(); g.add(P, N, T, 'GOG', sw(3, len(P)), np.ones((len(P), 3)) * (.9 - .12 * i)); full.merge(g.orient())
    full = full.clean()
    if not quick: H, T = head(); a = Rays([(full.P, full.F), (H, T)], mirror=False).ao(full.P, full.N, 72, 34.0, .5); k = np.zeros(len(full.P), bool); k[np.unique(full.F[np.array(full.M) == 'LENS'])] = True; full.C = full.C * np.where(k, 1, .12 + .88 * np.clip(a * 1.15, 0, 1))[:, None]
    print('   ', nm, 'tris', full.tris, flush=True); return full, lo, hi
