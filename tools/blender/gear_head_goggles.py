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


def sym(*pts, r=16.0):
    """Outline that is the same on both sides, given from the top centre round the right side to the nose."""
    P = [tuple(p) + (r,) if len(p) == 2 else tuple(p) for p in pts]; L = [(-p[0],) + p[1:] for p in P[::-1] if p[0] > 0]; return outline(P + L)


# ---- places on the lens: (radius, centre x, lean, bow)
FORM = dict(goggles_yaris=(100.0, 23.0, .05, 900.0), goggles_retro=(98.0, 24.0, .03, 1e9), goggles_hafif=(96.5, 26.5, .02, 560.0))
OUT = dict(goggles_yaris=sym((0, 47.5, 60), (42, 50.5, 60), (86, 44.5, 22), (107, 25, 20), (111, 1, 26), (104, -25, 22), (84, -45, 18), (58, -52, 20), (35, -44, 18), (17, -24, 18), (0, -17.5, 12)),
           goggles_retro=sym((0, 46, 60), (40, 48.5, 40), (80, 43, 30), (101, 25, 26), (106, 0, 30), (99, -25, 26), (79, -43, 24), (55, -50.5, 24), (34, -42, 22), (17, -23.5, 18), (0, -16.5, 12)),
           goggles_hafif=sym((0, 43.5, 60), (42, 46.5, 50), (82, 41.5, 24), (102, 25, 24), (107, 2, 30), (100, -21, 24), (82, -39.5, 22), (59, -46.5, 22), (37, -39.5, 20), (18, -22.5, 20), (0, -15.5, 14)))
EDGE = dict(goggles_yaris=5.2, goggles_retro=10.4, goggles_hafif=1.2)          # the lens begins this far inside the outer edge
PIVOT = (60.4, 90.4)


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
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); k = tab(WID, s); f = rmax(-u, -(d + 9.0), .4)
    f = rmax(f, (d + 1.6 - 1.25 * u / k) * .62, .3); f = rmax(f, d - 2.9 + .22 * (u - 2.6), .3); f = rmax(f, u - 4.4 * k, .3)          # outer facet, land, wall round the lens
    if abs(y) > 20 and s < 92 and d < 0: q = abs((s + (0.0 if y > 0 else 5.0)) % 16.0 - 8.0) - 5.9; v = rmax(rmax(q + .35 * (d + 5), abs(d + 5.4) - 1.75, 1.2), s - 90.0, .5); f = rmax(f, -max(v, 24.0 - abs(y)), .35)          # vents
    for i in range(len(TABS)):
        a, b, n, m = TABS[i, 0], TABS[i, 1], TABS[i, 2], TABS[i, 3]; e = (s - a) * n + (y - b) * m; t = (y - b) * n - (s - a) * m
        if abs(t) < 9 and -3 < e < 14: c = rmax(rmax(abs(t) - 5.2 + .25 * max(e - 5, 0.0), 1.2 - e, .8), e - 4.4 * k - 3.4, .9); c = rmax(rmax(c, d - 3.3 + .16 * max(e - 4, 0.0), .5), -(d - .2), .2); f = rmin(f, c, .5)
    return f

@jit
def seat(x, y, z):
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); k = tab(WID, s); f = rmax(rmax(3.6 * k - u, u - 4.4 * k - 4.6, .3), rmax(d + 1.4, -(d + 11.5), .4), .4); return f

@jit
def back(x, y, z):
    """Face frame: behind a shadow gap of 1.3 mm, with notches below the vents."""
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); k = tab(WID, s); e = u + .5; f = rmax(-e, u - 9.0 - 2.0 * k, .5); f = rmax(f, rmax(d + 10.3, -(d + 17.2), .5), .5); f = rmax(f, (d + 11.6 - 1.0 * e) * .71, .4); f = rmax(f, (-15.0 - d - 1.1 * e) * .67, .4)
    if abs(y) > 20 and s < 92: q = abs((s + (0.0 if y > 0 else 5.0)) % 16.0 - 8.0) - 3.6; f = rmax(f, -rmax(rmax(q, u - 2.2, .8), abs(d + 14.0) - 1.4, .8), .4)
    return f

@jit
def glass_(x, y, z):
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); k = tab(WID, s); f = rmax(5.0 * k - u, abs(d + .1) - 1.1, .15); return rmax(f, (d - .1 + 1.0 * (5.9 * k - u)) * .707, .15)

@jit
def guard(x, y, z):
    """Nose guard: plugs in below the nose arch."""
    s, d = sd(x, y, z); p = poly(s, y, GUARD); e = d + 1.0 + .0045 * (y + 14.0) ** 2; f = rmax(p, abs(e) - .9, .7); f = rmin(f, rmax(abs(p + 1.5) - 1.5, abs(e) - 1.6, .9), .6)
    for i in range(3): yy = -26.5 - 6.4 * i; f = rmax(f, -rmax(abs(s - 8.6 - .6 * i) - 4.2 + .3 * i, abs(y - yy + .35 * (s - 8)) - 1.25, 1.1), .4)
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

@jit
def glass_(x, y, z):
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); k = tab(WID, s); f = rmax(9.2 * k - u, abs(d + 1.4) - .9, .15); return f
'''
F_HAFIF = CODE + '''
@jit
def rim(x, y, z):
    """Thin carrier behind the lens and an open lattice of slanting ribs at top and bottom; closed at the temples, where the strap is fixed."""
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); k = tab(WID, s); f = rmax(-u, u - 4.0 * k, .3); f = rmax(f, rmax(d + 1.5, -(d + 13.6), .4), .4); f = rmax(f, (d + 2.6 - 1.0 * u) * .707, .3)
    a = s % 34.0 - 17.0; q = abs(abs(a) - 8.5 + (.62 if y > 0 else -.62) * (d + 8.4)) - 6.6; q = max(q, 1.7 - abs(a) if False else q); v = rmax(rmax(q, abs(d + 8.4) - 3.0, 1.5), s - 89.0, .8); f = rmax(f, -max(v, 17.0 - abs(y)), .45); return f

@jit
def seat(x, y, z):
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); k = tab(WID, s); return rmax(rmax(4.6 * k - u, u - 7.4 * k, .3), rmax(d + 2.0, -(d + 14.0), .4), .4)

@jit
def back(x, y, z):
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); k = tab(WID, s); e = u + .6; f = rmax(-e, u - 9.4 * k, .5); f = rmax(f, rmax(d + 13.9, -(d + 17.2), .5), .8); return f

@jit
def glass_(x, y, z):
    s, d = sd(x, y, z); u = -poly(s, y, OUTL); f = rmax(1.0 - u, abs(d + .4) - 1.1, .15); return rmax(f, (d - .3 + 1.0 * (2.0 - u)) * .707, .15)
'''
SET = dict(
    goggles_yaris=dict(code=F_YARIS, BACK=-17.0, WID=curve((0, 1.12), (50, 1.16), (88, 1.5), (111, 1.8)), TAB=[(26, 1), (74, 1), (30, -1), (72, -1)], SIDE=[14, -12], PLAN=[(57.5, 84), (60.5, 90.4), (62.6, 94.5), (61.5, 98.6), (56.8, 103.2)], HIGH=[(80, 17), (90, 17.5), (93, 24), (96, 27), (104, 27)], WINDOW=13.0,
                       PARTS=dict(rim=(1350, .65), seat=(120, 1.0), back=(330, .8), foam=(260, 1.1), glass_=(130, .8), arm=(220, .7), guard=(150, .7))),
    goggles_retro=dict(code=F_RETRO, BACK=-17.0, WID=curve((0, 1.0), (50, 1.0), (86, 1.10), (106, 1.18)), TAB=[(34, 1), (46, -1)], SIDE=[2], PLAN=[(57.5, 82), (61, 89), (63, 94.5), (61.5, 98.8), (56.8, 103.2)], HIGH=[(80, 19), (90, 19.5), (94, 25), (97, 27), (104, 27)], WINDOW=0.0,
                       PARTS=dict(rim=(1450, .65), seat=(120, 1.0), back=(230, .9), foam=(270, 1.1), glass_=(120, .8), arm=(230, .7))),
    goggles_hafif=dict(code=F_HAFIF, BACK=-17.0, WID=curve((0, 1.0), (50, 1.0), (88, 1.1), (107, 1.2)), TAB=[], SIDE=[], PLAN=[(59.5, 82), (62.5, 88), (64.2, 93.5), (62, 98.6), (56.8, 103.2)], HIGH=[(80, 21), (90, 22.5), (95, 26), (104, 27)], WINDOW=0.0,
                       PARTS=dict(rim=(1450, .6), seat=(130, 1.0), back=(230, .9), foam=(270, 1.1), glass_=(140, .8), arm=(230, .7))))
GUARD = sym((0, -13, 8), (15, -18, 8), (25, -37, 9), (19, -47, 8), (0, -50, 30))


def fields(nm):
    D = SET[nm]; R, c, lean, bow = FORM[nm]; T = tabs(nm, D['TAB']); T = np.vstack([T] + [SIDE_TAB(nm, y) for y in D['SIDE']]) if D['SIDE'] else T; ns = dict(globals(), R0=R, CX=c, LEAN=lean, BOW=bow, OUTL=OUT[nm], TABS=np.ascontiguousarray(T.reshape(-1, 4)), WID=D['WID'], BACK=D['BACK'], PLAN=boxed(D['PLAN']), HIGH=curve(*D['HIGH'], soft=1.0), WINDOW=D['WINDOW'])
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


def width(nm, s): W = SET[nm]['WID']; return np.interp(s, W[0] + np.arange(len(W) - 2), W[2:])
def lens_in(nm, s, y): return depth_in(nm, s, y) - (dict(goggles_yaris=5.0, goggles_retro=9.2).get(nm, 0) * width(nm, s) if nm != 'goggles_hafif' else 1.0)          # distance inside the edge of the lens


def art(nm, s, y):
    """Colours of a frame over the lens: red = second colour, green = accent (0 … 1)."""
    u = depth_in(nm, s, y); k = width(nm, s); ln = lambda v, lo, hi: np.clip(np.minimum(v - lo, hi - v) * 4 + .5, 0, 1); Z = np.zeros(len(s))
    if nm == 'goggles_yaris':
        e = s + .30 * y; R = ln(e, 97.5, 400); G = ln(e, 94.3, 96.2)
        for a, b, n, m in fields(nm)['TABS']: p = (s - a) * n + (y - b) * m; t = (y - b) * n - (s - a) * m; R = np.maximum(R, ln(np.abs(t), -9, 5.6) * ln(p, 1.6, 20)); G = G * (1 - ln(np.abs(t), -9, 5.6))
        return R, G
    if nm == 'goggles_retro': return ln(np.abs(y), -9, 27.0) * ln(s, 84, 400) * ln(u, -90, 6.4 * k), ln(u, 7.4 * k - .55, 7.4 * k + .55)
    return Z, ln(u, 2.9, 40) * 0


def solids(nm, quick=False):
    """Dense and light meshes of all parts. -> {part: (P, N, F)}"""
    ns = fields(nm); D = SET[nm]['PARTS']; hi = {}
    for n, (tris, h) in D.items(): t = time.time(); hi[n] = fl.dense(many(ns[n]), h * (1.5 if quick else 1.0), lo=(0, -62), hi=(140, 62), wide=112.0); print('   ', nm, n, len(hi[n][2]), '%.1f s' % (time.time() - t), flush=True)
    jobs = []; H, T = head(); see = Rays([(P, F) for n, (P, _, F) in hi.items() if n != 'glass_'] + [(H, T)])
    for n, (P, N, F) in hi.items():
        if n != 'glass_': v = Helmet.sky(see, P, N, 40) > .004; v[F[v[F].any(1)].ravel()] = True; k = v[F].any(1); u, v = np.unique(F[k], return_inverse=True); P, N, F = P[u], N[u], v.reshape(-1, 3)          # what nobody can see goes first
        s, y, d = coords(nm, P); w = np.ones(len(P))
        if n == 'foam': k = P[:, 0] < _skin(P) - 3.0; keep = ~k[F].all(1); u, v = np.unique(F[keep], return_inverse=True); P, N, F, w = P[u], N[u], v.reshape(-1, 3), w[u]          # what lies in the head
        if n == 'glass_': g = many(ns['glass_']); c = P[F].mean(1); fn = unit(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])); s, y, d = coords(nm, c); out = np.stack([np.cos(s / 98), 0 * s, np.sin(s / 98)], 1); keep = np.sum(fn * out, 1) > -.5; u, v = np.unique(F[keep], return_inverse=True); P, N, F, w = P[u], N[u], v.reshape(-1, 3), w[u]
        if n == 'rim': w = np.where(d < -8.5, .5, 1.0)
        jobs.append(dict(P=P, N=N, F=F, W=w, tris=int(D[n][0] * (.6 if quick else 1)), nw=.6 if n in ('rim', 'arm', 'guard') else .4, err=9.0))
    return dict(zip(hi, fl.light(jobs))), hi


def _skin(P): f = _many2(skin, NEAR); return f(np.ascontiguousarray(P[:, 1]), np.ascontiguousarray(np.abs(P[:, 2])))


def head():
    """The skin as a grid: shades the inside of the goggle."""
    y, z = np.arange(-74, 75, 4.0), np.arange(-92, 93, 4.0); Y, Z = np.meshgrid(y, z, indexing='ij'); P = np.stack([0 * Y, Y, Z], -1).reshape(-1, 3); P[:, 0] = _skin(P); return P, grid_faces(len(y), len(z))


def make(nm, quick=False):
    lo, hi = solids(nm, quick); m = Mesh(); CH = soft.CHART[nm]; uvf = lambda P: (lambda s, y, d: np.stack([CH[0] + s * 2.6, CH[1] - y * 2.6], 1) / soft.A_)(*coords(nm, P))
    for n, (P, N, F) in lo.items():
        if n == 'rim': m.add(P, N, F, 'GOG', uvf(P))
        elif n == 'arm': X = soft.ARMS[nm]; m.add(P, N, F, 'GOG', np.stack([X[0] + (P[:, 2] - 80) * 1.5 * 2.6, X[1] - P[:, 1] * 2.6], 1) / soft.A_, None, 'arm')
        elif n == 'glass_': s, y, d = coords(nm, P); m.add(P, N, F, 'LENS', np.stack([256 - s * 2.3, soft.LENS_Y[nm] + 110 - y * 2.3], 1) / [512, 1024], None, 'lens')
        else:
            st = {'foam': 'foam', 'guard': 'rubber', 'back': 'grain', 'seat': 'foam'}[n]; q, _, U, G = tile(P, None, F, st); C = np.ones((len(q), 3)) * dict(foam=1.0, seat=.5, back=1.0, guard=1.25)[n]
            if n == 'foam': k = np.repeat((lambda c: c[:, 0] < _skin(c) + 4.2)(P[F].mean(1)), 3); C[k] *= [2.6, 2.55, 2.45]          # fleece on the skin
            m.add(q, N[F].reshape(-1, 3), G, 'BLACK', U, C)
    sw = soft.sw
    def stud(s, y, d, prof, col=0, segs=10): p, n = at(nm, s, y, d); lathe(m, p, n, prof, segs, 'GOG' if col is not None else 'BLACK', (lambda P, a, d_: sw(col, len(P))) if col is not None else (lambda P, a, d_: bk('metal', a * 2.5, np.full(len(a), 1 + d_ % 5))))
    barrel = lambda r, h, col=1: lathe(m, np.array([PIVOT[0], -h / 2, PIVOT[1]]), (0, 1, 0), [(.01, 0, -90), (r - .9, 0, -80), (r, .9, 0), (r, h * .28, 0), (r - .7, h * .30, 0), (r - .7, h * .36, 0), (r, h * .38, 0), (r, h * .62, 0), (r - .7, h * .64, 0), (r - .7, h * .70, 0), (r, h * .72, 0), (r, h - .9, 0), (r - .9, h, 80), (.01, h, 90)], 10, 'GOG', lambda P, a, d_: sw(col, len(P)), up=(1, 0, 0))
    pin = [(2.1, -.6, 0), (2.0, 1.3, 0), (3.1, 1.7, -10), (3.1, 2.4, 30), (2.4, 3.0, 70), (.01, 3.1, 90)]
    if nm == 'goggles_yaris': barrel(4.0, 33.0); stud(90.0, 2.0, 1.0, pin, None)
    if nm == 'goggles_retro':
        T = fields(nm)['TABS']
        for a, b, n_, m_ in T: k = tab(SET[nm]['WID'], float(a)); stud(a + n_ * 11.6 * k, b + m_ * 11.6 * k, 1.6, [(2.3, -.4, 0), (2.3, .7, 20), (1.7, 1.2, 60), (.01, 1.3, 90)], None, 10)
    m = m.clean().orient(); l = m.mirrored({'lens': (0.0, 1.0)}); full = Mesh().merge(m).merge(l)
    if nm == 'goggles_yaris':                                 # films on his left post: three sheets that end in a tab
        for i in range(3):
            q = round_poly([(-7, -6, 4), (13 + 2.2 * i, -7 - .8 * i, 4), (13 + 2.2 * i, 7 + .8 * i, 5), (-7, 6, 4)], 4); X = np.array([at(nm, 90.0 + a, 2.0 + b + .06 * a * i, 1.35 + .28 * i + .0045 * max(a, 0) ** 2 * (1.2 + .5 * i))[0] for a, b in q]) * [1, 1, -1]; nn = np.array([at(nm, 90.0 + a, 2.0 + b, 0)[1] for a, b in q]) * [1, 1, -1]; c = X.mean(0); P = np.vstack([X, c[None]]); N = np.vstack([nn, unit(nn.mean(0))[None]]); T = np.array([(j, (j + 1) % len(q), len(q)) for j in range(len(q))]); g = Mesh(); g.add(P, N, T, 'GOG', sw(3, len(P)), np.ones((len(P), 3)) * (.9 - .12 * i)); full.merge(g.orient())
    full = full.clean()
    if not quick: H, T = head(); a = Rays([(full.P, full.F), (H, T)], mirror=False).ao(full.P, full.N, 72, 34.0, .5); k = np.zeros(len(full.P), bool); k[np.unique(full.F[np.array(full.M) == 'LENS'])] = True; full.C = full.C * np.where(k, 1, .12 + .88 * np.clip(a * 1.15, 0, 1))[:, None]
    print('   ', nm, 'tris', full.tris, flush=True); return full, lo, hi
