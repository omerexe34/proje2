"""The far world of a map, painted into its sky picture: water, far banks, hills full of houses, landmarks. Everything is real geometry traced
with the light of the map, so it fits the street in front of it.

    python tools/bake/far.py balat [--draft] [--look 80,105,-24,2] [--out x.png]       → assets/sky/<look>.webp (sky + far world)
Same directions as sky.py: azimuth A0…A1 (0 = side view, 90 = straight down the street), elevation E0…E1. Builder axes: x along the street, y left, z up."""
import math, os, sys, time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sky as SKY  # noqa: E402
from look import ROOT, Look, lin, tone  # noqa: E402
from noise import cells, fbm, rand, step  # noqa: E402
from trace import Scene, light  # noqa: E402

import farkit as F  # noqa: E402
import far_stone as STONES  # noqa: E402
from farkit import WALL, ROOF, LAND, LEAF, STONE, METAL, FLAT, GLOW, PLAIN, GLASS  # noqa: E402,F401
ROOFS = ['#b9593a', '#c46a45', '#a84f38', '#bf7a55', '#9c5a46']


class Geo:
    """Triangles with kind, colour, a random number and the position on the face (metres, for windows)."""
    def __init__(s): s.v, s.c, s.k, s.r, s.q = [], [], [], [], []
    def tri(s, T, col, kind, rnd=0., q=None):
        T = np.asarray(T, np.float32).reshape(-1, 3, 3); n = len(T); s.v.append(T); s.c.append(np.broadcast_to(lin(col) if isinstance(col, str) else np.asarray(col, np.float32), (n, 3))); s.k.append(np.full(n, kind, np.int8)); s.r.append(np.broadcast_to(np.float32(rnd), (n,))); s.q.append(np.zeros((n, 3, 3), np.float32) if q is None else np.asarray(q, np.float32))
    def quad(s, a, b, c, d, col, kind, rnd=0., size=None):
        q = None
        if size: w, h = size; q = [[(0, 0, h), (w, 0, h), (w, h, h)], [(0, 0, h), (w, h, h), (0, h, h)]]
        s.tri([[a, b, c], [a, c, d]], col, kind, rnd, q)
    def box(s, x, y, z, w, d, h, a, wall, roof=None, pitch=.42, kind=WALL, rnd=0., eave=.45, base=6.):
        """w along the street front, d deep, turned by a; roof: colour of a hipped roof, None = flat with a parapet."""
        ca, sa = math.cos(a), math.sin(a); P = lambda u, v, t: (x + u * ca - v * sa, y + u * sa + v * ca, z + t); X, Y = w / 2, d / 2; c = [(-X, -Y), (X, -Y), (X, Y), (-X, Y)]
        for i in range(4): p, q = c[i], c[(i + 1) % 4]; s.quad(P(*p, -base), P(*q, -base), P(*q, h), P(*p, h), wall, kind, rnd + i * .137, (math.dist(p, q), h + base))
        if roof is None: s.quad(*(P(*p, h) for p in c), '#8d8a84', FLAT, rnd); return
        e = eave; R = [(-X - e, -Y - e), (X + e, -Y - e), (X + e, Y + e), (-X - e, Y + e)]; m = min(X, Y) + e; t = h + m * pitch; r0, r1 = ((-X - e + m, 0), (X + e - m, 0)) if X >= Y else ((0, -Y - e + m), (0, Y + e - m)); lo = h - .12; E = [P(*p, lo) for p in R]; A, B = P(*r0, t), P(*r1, t)
        F = [[E[0], E[1], B], [E[0], B, A], [E[1], E[2], B], [E[2], E[3], A], [E[2], A, B], [E[3], E[0], A]] if X >= Y else [[E[0], E[1], A], [E[1], E[2], B], [E[1], B, A], [E[2], E[3], B], [E[3], E[0], A], [E[3], A, B]]; s.tri(F, roof, ROOF, rnd)
    def lathe(s, x, y, z, prof, col, kind=STONE, n=24, rnd=0.):
        """A round thing: prof = [(radius, height), …]."""
        a = np.arange(n + 1) / n * 2 * math.pi; ca, sa = np.cos(a), np.sin(a)
        for (r0, h0), (r1, h1) in zip(prof[:-1], prof[1:]):
            A = np.column_stack([x + r0 * ca, y + r0 * sa, np.full(n + 1, z + h0)]); B = np.column_stack([x + r1 * ca, y + r1 * sa, np.full(n + 1, z + h1)]); w = 2 * math.pi * max(r0, r1) / n; i = np.arange(n); H = max(.01, h1 - h0)
            s.tri(np.stack([A[i], A[i + 1], B[i + 1]], 1), col, kind, rnd, np.stack([np.column_stack([i * w, i * 0 + h0, i * 0]), np.column_stack([(i + 1) * w, i * 0 + h0, i * 0]), np.column_stack([(i + 1) * w, i * 0 + h0 + H, i * 0])], 1)); s.tri(np.stack([A[i], B[i + 1], B[i]], 1), col, kind, rnd, np.stack([np.column_stack([i * w, i * 0 + h0, i * 0]), np.column_stack([(i + 1) * w, i * 0 + h0 + H, i * 0]), np.column_stack([i * w, i * 0 + h0 + H, i * 0])], 1))
    def land(s, h, x0, x1, y0, y1, step_=12., col='#7f8a5a'):
        X = np.arange(x0, x1 + step_, step_); Y = np.arange(y0, y1 + step_, step_); gx, gy = np.meshgrid(X, Y); Z = h(gx.ravel(), gy.ravel()).reshape(gx.shape); P = np.stack([gx, gy, Z], -1).astype(np.float32); a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]; T = np.concatenate([np.stack([a, b, c], 2).reshape(-1, 3, 3), np.stack([a, c, d], 2).reshape(-1, 3, 3)]); T = T[T[..., 2].max(1) > -1.5]; s.tri(T, col, LAND)
    def trees(s, P, size, col, seed=1, tall=1.15):
        """Crowns: round, bumpy, about 40 triangles each."""
        if not len(P): return
        V, F = ICO; n = len(P); r = np.random.default_rng(seed); w = np.asarray(size)[:, None, None]; j = 1 + (r.random((n, len(V), 1)) - .5) * .5; K = V[None] * j * w * np.array((1, 1, tall)); K = K + P[:, None] + np.array((0, 0, .62)) * w * tall; T = K[:, F].reshape(-1, 3, 3); C = lin(col)[None] * (1 + (r.random((n, 1)) - .5) * .7) * (1 + (r.random((n, 3)) - .5) * .22); s.v.append(T.astype(np.float32)); m = len(T); s.c.append(np.repeat(C, len(F), 0).astype(np.float32)); s.k.append(np.full(m, LEAF, np.int8)); s.r.append(np.repeat(r.random(n), len(F)).astype(np.float32)); s.q.append(np.zeros((m, 3, 3), np.float32))
    def done(s): return [np.concatenate(a) for a in (s.v, s.c, s.k, s.r, s.q)]


def _ico():
    t = (1 + 5 ** .5) / 2; V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float); V /= np.linalg.norm(V[0]); F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]; V = list(map(tuple, V)); mid = {}; G = []
    def m(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid: p = np.array(V[a]) + np.array(V[b]); V.append(tuple(p / np.linalg.norm(p))); mid[k] = len(V) - 1
        return mid[k]
    for a, b, c in F: x, y, z = m(a, b), m(b, c), m(c, a); G += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
    return np.array(V), np.array(G)


ICO = _ico()


def rooftop(g, x, y, z, w, d, h, a, tiled, wall, r, pitch=.42, e=.45):
    """What stands on the roofs of the near quarter: chimneys and dormers on tiles; a low wall, a stair house, water tanks and solar panels on a terrace. Without them a town of boxes looks like a toy."""
    ca, sa = math.cos(a), math.sin(a); X, Y = w / 2, d / 2; at = lambda u, v: (x + u * ca - v * sa, y + u * sa + v * ca); m = min(X, Y) + e; up = lambda u, v: h - .12 + (m * pitch + .12) * max(0., min(X + e - abs(u), Y + e - abs(v))) / m
    if tiled:
        for k in range(1 + (r.random() < .55)):
            u, v = r.uniform(-.62, .62) * X, r.uniform(-.5, .5) * Y; t = up(u, v); q = (.62, .5) if r.random() < .6 else (1.1, .55); c = lin('#a8705a' if r.random() < .45 else '#cdbfae') * r.uniform(.7, 1.05); H = r.uniform(1.1, 1.9); g.box(*at(u, v), z + t - .3, *q, H, a, c, None, kind=METAL, base=0.); g.box(*at(u, v), z + t - .3 + H, q[0] + .22, q[1] + .22, .14, a, c * .55, None, kind=METAL, base=0.)
        if r.random() < .24: s = r.choice((-1, 1)); u, v = r.uniform(-.3, .3) * X, s * .52 * Y; t = up(u, v); g.box(*at(u, v), z + t - .6, 1.7, 2.1, 1.75, a, wall, lin(ROOFS[1]) * r.uniform(.7, 1.), .5, WALL, float(r.random()), .16, 0.)
        return
    for u, v, p, q in ((0, Y - .1, w, .2), (0, -Y + .1, w, .2), (X - .1, 0, .2, d - .4), (-X + .1, 0, .2, d - .4)): g.box(*at(u, v), z + h, p, q, .75, a, wall, None, kind=METAL, base=0.)
    if r.random() < .5: g.box(*at(r.uniform(-.4, .4) * X, r.uniform(-.4, .4) * Y), z + h, 2.6, 2.8, 2.3, a, wall * .94, None, kind=METAL, base=0.)
    if r.random() < .5: u, v = r.uniform(-.6, .6) * X, .55 * Y; [g.lathe(*at(u + k * 1.3, v), z + h, [(.5, .5), (.52, .55), (.52, 1.5), (.2, 1.7), (0, 1.72)], '#c9ccce' if r.random() < .6 else '#3f6f98', METAL, 9) for k in range(int(r.integers(1, 3)))]
    if r.random() < .3: u, v = r.uniform(-.5, .5) * X, -.4 * Y; A, B, C_, D = (at(u + p, v + q) for p, q in ((-1, -.6), (1, -.6), (1, .6), (-1, .6))); g.quad((*A, z + h + .4), (*B, z + h + .4), (*C_, z + h + 1.3), (*D, z + h + 1.3), '#2c3a4c', METAL)


def town(g, h, area, walls, seed=1, pitch=13., keep=.93, tall=(6.5, 13), roofs=.86, green=.16, where=None, angle=None, wood=1., tiles=ROOFS, fine=0.):
    """Houses on the land h(x, y) along winding lanes. area = (x0, x1, y0, y1); where(x, y) → 0..1 density; fine: as far as this from the street the roofs carry chimneys and the like."""
    r = np.random.default_rng(seed); x0, x1, y0, y1 = area; X, Y = np.meshgrid(np.arange(x0, x1, pitch), np.arange(y0, y1, pitch * .86)); X = X.ravel() + r.uniform(-.22, .22, X.size) * pitch; Y = Y.ravel() + r.uniform(-.2, .2, Y.size) * pitch; Z = h(X, Y); P = np.column_stack([X, Y]).astype(np.float32); den = np.ones(len(X)) if where is None else where(X, Y); park = fbm(P, 1 / 190, 3, seed=seed + 3); ok = (Z > 2.2) & (r.random(len(X)) < keep * den) & (park < .5 + .5 * (1 - green)); ang = (fbm(P, 1 / 260, 2, seed=seed + 5) - .5) * 2.4 if angle is None else np.full(len(X), angle); hh = r.uniform(*tall, len(X)) * (.8 + .5 * fbm(P, 1 / 150, 2, seed=seed + 8)); w = r.uniform(.66, .98, len(X)) * pitch; d = r.uniform(.62, .9, len(X)) * pitch; C = np.stack([lin(c) for c in walls]); R = [lin(c) for c in tiles]; rf = np.random.default_rng(seed + 1000)
    for i in np.nonzero(ok)[0]:
        a = ang[i] + (r.random() < .5) * math.pi / 2; c = C[r.integers(len(C))] * r.uniform(.82, 1.08); t = R[r.integers(len(R))] * r.uniform(.8, 1.15) if r.random() < roofs else None; g.box(X[i], Y[i], Z[i], w[i], d[i], hh[i], a, c, t, rnd=float(r.random()))
        if X[i] > -20 and math.hypot(X[i], Y[i]) < fine: rooftop(g, X[i], Y[i], Z[i], w[i], d[i], hh[i], a, t is not None, c, rf)
    no = np.nonzero(~ok & (Z > 1.5))[0]; no = no if wood == 1 else no[r.random(len(no)) < wood]; k = np.concatenate([no, no, r.choice(np.nonzero(Z > 1.5)[0], int((Z > 1.5).sum() * .34 * wood))]); Q = np.column_stack([X[k] + r.uniform(-.5, .5, len(k)) * pitch, Y[k] + r.uniform(-.5, .5, len(k)) * pitch]); Q = Q[np.hypot(Q[:, 0], Q[:, 1]) > 110]; k = k[:len(Q)]; size = r.uniform(2.6, 5.4, len(k)); T = np.column_stack([Q, h(Q[:, 0], Q[:, 1])]); near = (np.hypot(Q[:, 0], Q[:, 1]) < fine * .75) & (Q[:, 0] > -20); g.trees(T[~near], size[~near], '#5d7a3c', seed)
    if near.any():                                                   # (a single crown is a green stone when it stands close: near ones are made of nine smaller ones)
        n = int(near.sum()); T, size = np.repeat(T[near], 9, 0), np.repeat(size[near], 9); a, q, u = rf.uniform(0, 6.3, 9 * n), rf.uniform(.1, .62, 9 * n), rf.uniform(0, 1, 9 * n); g.trees(T + np.column_stack([np.cos(a) * q, np.sin(a) * q, .25 + .75 * u * (1 - q)]) * size[:, None], size * rf.uniform(.34, .52, 9 * n), '#5d7a3c', seed + 1)


def ferry(g, x, y, a, L=42.):
    """A passenger ferry of our own design: white decks, green stripe, one funnel."""
    ca, sa = math.cos(a), math.sin(a); f = lambda u: (x + u * ca, y + u * sa); g.box(x, y, 0, L, 9, 2.6, a, '#f1efe8', None, kind=METAL, base=1); g.box(x, y, 2.6, L * .985, 9.1, .5, a, '#1d6b52', None, kind=METAL, base=0); g.box(*f(-L * .02), 3.1, L * .78, 8, 2.7, a, '#f5f3ec', None, kind=WALL, rnd=.3, base=0); g.box(*f(-L * .02), 5.8, L * .6, 7, 2.5, a, '#f5f3ec', None, kind=WALL, rnd=.6, base=0); g.box(*f(L * .2), 8.3, 5, 5, 2.4, a, '#f5f3ec', None, kind=WALL, rnd=.2, base=0); g.lathe(*f(-L * .06), 8.3, [(1.5, 0), (1.35, 4.6), (0, 4.6)], '#e8b23a', METAL, 12)


def mosque(g, x, y, z, s=1., a=0.):
    """A quiet silhouette on the skyline: a dome, half domes, two slim towers."""
    c = '#cfc8b8'; ld = '#8b949b'; g.box(x, y, z, 34 * s, 34 * s, 14 * s, a, c, None, kind=WALL, rnd=.4); dome = lambda r, q: [(r * math.cos(t), q + r * .86 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 9)]; g.lathe(x, y, z, [(13.4 * s, 14 * s), (13.4 * s, 18 * s)] + dome(13.2 * s, 18 * s), ld, METAL, 28, .05); g.lathe(x, y, z + 29 * s, [(.5 * s, 0), (.2 * s, 4 * s), (0, 4.4 * s)], '#c9a44a', METAL, 6)
    for i in range(4): b = a + i * math.pi / 2; g.lathe(x + 13 * s * math.cos(b), y + 13 * s * math.sin(b), z, [(7 * s, 12 * s)] + dome(7 * s, 14 * s), ld, METAL, 20, .05); b += math.pi / 4; g.lathe(x + 21 * s * math.cos(b), y + 21 * s * math.sin(b), z, dome(3.6 * s, 13.5 * s), ld, METAL, 14)
    for i in (0, 1): b = a + math.pi / 4 + i * math.pi / 2; g.lathe(x + 25 * s * math.cos(b), y + 25 * s * math.sin(b), z - 4, [(2.1 * s, 0), (1.7 * s, 12 * s), (1.5 * s, 34 * s), (2.3 * s, 35 * s), (2.3 * s, 36.2 * s), (1.35 * s, 36.4 * s), (1.3 * s, 47 * s), (1.6 * s, 47.4 * s), (0, 60 * s)], c, STONE, 14, .05)


def tower(g, x, y, z, s=1.):
    """A round stone tower with a gallery and a pointed roof."""
    g.lathe(x, y, z - 6, [(8.6 * s, 0), (8.2 * s, 10 * s), (8.0 * s, 44 * s), (8.8 * s, 45 * s), (8.8 * s, 46.5 * s), (7.4 * s, 47 * s), (7.4 * s, 54 * s), (8.4 * s, 54.5 * s)], '#c9b48f', STONE, 36, .2); g.lathe(x, y, z - 6, [(8.4 * s, 54.5 * s), (5.4 * s, 60 * s), (1.0 * s, 72 * s), (0, 75 * s)], '#6e7f86', METAL, 36)


def bridge(g, x0, y0, x1, y1, z=9., w=13., n=13):
    """A low stone bridge with round arches."""
    a = math.atan2(y1 - y0, x1 - x0); L = math.dist((x0, y0), (x1, y1)); ca, sa = math.cos(a), math.sin(a); P = lambda u, v, t: (x0 + u * ca - v * sa, y0 + u * sa + v * ca, t); b = L / n; col = '#c4b596'
    for i in range(n):
        u0 = i * b; pier = b * .13; r = (b - 2 * pier) / 2; m = u0 + b / 2; t = np.linspace(math.pi, 0, 11); A = [(m + r * math.cos(q), (z - 2.4) * math.sin(q) ** .8) for q in t]
        for v in (-w / 2, w / 2):
            g.quad(P(u0, v, -2), P(u0 + pier, v, -2), P(u0 + pier, v, z), P(u0, v, z), col, STONE, 0, (pier, z)); g.quad(P(u0 + b - pier, v, -2), P(u0 + b, v, -2), P(u0 + b, v, z), P(u0 + b - pier, v, z), col, STONE, 0, (pier, z))
            for (p, q), (p2, q2) in zip(A[:-1], A[1:]): g.quad(P(p, v, q), P(p2, v, q2), P(p2, v, z), P(p, v, z), col, STONE, 0, (abs(p2 - p), z - q))
        for (p, q), (p2, q2) in zip(A[:-1], A[1:]): g.quad(P(p, -w / 2, q), P(p, w / 2, q), P(p2, w / 2, q2), P(p2, -w / 2, q2), col, STONE)
    g.quad(P(0, -w / 2, z), P(L, -w / 2, z), P(L, w / 2, z), P(0, w / 2, z), '#8f8d88', FLAT); [g.box(*P(L / 2, v, z), L, .5, 1.1, a, col, None, kind=STONE, base=0) for v in (-w / 2, w / 2)]


def beam(g, a, b, w, col='#e2702c', kind=METAL):
    """A square bar from a to b."""
    a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d); d /= L; u = np.cross(d, (0, 0, 1.)); u = np.array((1., 0, 0)) if np.linalg.norm(u) < .1 else u / np.linalg.norm(u); v = np.cross(u, d); C = [(-1, -1), (1, -1), (1, 1), (-1, 1)]; A = [a + (u * p + v * q) * w / 2 for p, q in C]; B = [b + (u * p + v * q) * w / 2 for p, q in C]; [g.quad(A[i], A[(i + 1) % 4], B[(i + 1) % 4], B[i], col, kind) for i in range(4)]


def needles(g, x0, y0, x1, y1, z=14., tall=68., w=9., col='#e9e6de'):
    """A slim bridge that hangs from two masts by straight ropes."""
    P = lambda f, h: (x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, h); L = math.dist((x0, y0), (x1, y1)); a = math.atan2(y1 - y0, x1 - x0); g.box(*P(.5, z - 1.4)[:2], z - 1.4, L, w, 1.4, a, col, None, kind=METAL, base=0)
    for m in (.32, .68): beam(g, P(m, -3), P(m, tall), 4.0, col); [beam(g, P(m, tall - 3 - 3.4 * k), P(m + s * (.045 + .038 * k), z), .7, col) for s in (-1, 1) for k in range(7)]
    for f in np.arange(.06, .96, .11): beam(g, P(f, -3), P(f, z - 1), 2.2, '#b9b6ae')


def suspension(g, x0, y0, x1, y1, z=52., tall=132., w=24., col='#c9c4bd', lights=True):
    """A great bridge on two towers; at night a string of lights hangs in its cables."""
    P = lambda f, h, v=0.: (x0 + (x1 - x0) * f - math.sin(a) * v, y0 + (y1 - y0) * f + math.cos(a) * v, h); L = math.dist((x0, y0), (x1, y1)); a = math.atan2(y1 - y0, x1 - x0); g.box(*P(.5, 0)[:2], z - 3, L, w, 3, a, col, None, kind=METAL, base=0); A, B = .22, .78; sag = lambda f: tall - (tall - z - 6) * (1 - ((f - .5) / (.5 - A)) ** 2) if A <= f <= B else tall - (tall - z) * (abs(f - (A if f < A else B)) / A)
    for m in (A, B): [beam(g, P(m, -3, v), P(m, tall, v), 5.0, col) for v in (-w / 2, w / 2)]; [beam(g, P(m, h, -w / 2), P(m, h, w / 2), 4., col) for h in (z + 26, tall - 4)]
    F = np.linspace(0, 1, 61)
    for v in (-w / 2, w / 2):
        for p, q in zip(F[:-1], F[1:]): beam(g, P(p, sag(p), v), P(q, sag(q), v), 1.1, col)
        for f in F[1:-1]: beam(g, P(f, z, v), P(f, sag(f), v), .32, col)
        if lights:
            for f in np.linspace(0, 1, 91): g.box(*P(f, 0, v)[:2], sag(f), .9, .9, .9, a, lin('#dfe9ff') * 2.6, None, kind=GLOW, base=0); g.box(*P(f, 0, v)[:2], z + 4, .9, .9, .9, a, lin('#ffb566') * 2.6, None, kind=GLOW, base=0)


def lamps(g, P, col='#ffb566', k=2.4, w=.8):
    """Street lamps as small bright points."""
    for x, y, z in P: g.box(x, y, z, w, w, w, 0, lin(col) * k, None, kind=GLOW, base=0)


def smin(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)


# ---------------------------------------------------------------------------------------------------- the maps
def mardin(g):
    """The stone town on its hillside, and below it the endless plain: a patchwork of fields to the horizon."""
    xy = lambda x, y: np.column_stack([np.asarray(x, np.float32), np.asarray(y, np.float32)])
    hill = lambda x, y: 176 + .10 * y - .34 * np.clip(x, -300, 900) - .16 * np.clip(-y, 0, 900) + (fbm(xy(x, y), 1 / 200, 4, seed=2) - .5) * 60
    land = lambda x, y: np.maximum(hill(x, y), 2 + 7 * fbm(xy(x, y), 1 / 900, 3, seed=4) + 230 * step(np.hypot(x - 9500, y + 500) , 5200, 2600) * fbm(xy(x, y), 1 / 1500, 4, seed=5) ** 2)
    g.land(land, -500, 1100, -1300, 1300, 16, '#a8976a'); g.plain = lambda P: land(P[:, 0], P[:, 1]) < 11
    X = np.concatenate([np.arange(1100, 3000, 60), np.arange(3000, 14000, 300)]); Y = np.arange(-9000, 9001, 300); gx, gy = np.meshgrid(X, Y); Z = land(gx.ravel(), gy.ravel()).reshape(gx.shape); P = np.stack([gx, gy, Z], -1).astype(np.float32); a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]; g.tri(np.concatenate([np.stack([a, b, c], 2).reshape(-1, 3, 3), np.stack([a, c, d], 2).reshape(-1, 3, 3)]), '#a8976a', LAND)
    pal = ['#e0c193', '#d8b684', '#e7cda4', '#cfa873', '#dcbd90', '#e9d3ae', '#c99f6c']; STONES.slope(g, land, (-300, 430, -700, 700), pal, 3, where=lambda x, y: ((np.hypot(x, y) > 150) & (land(x, y) > 16)) * 1.)
    r = np.random.default_rng(3); T = np.column_stack([r.uniform(200, 3200, 5200), r.uniform(-2600, 1800, 5200)]); T = T[fbm(T, 1 / 240, 3, seed=9) > .55]; g.trees(np.column_stack([T, land(T[:, 0], T[:, 1])]), r.uniform(2.2, 4.6, len(T)), '#6f7a45', 4)
    V = [(1560, -372, 135), (2350, 330, 120), (2850, -1050, 130), (4300, 260, 150), (3600, 1350, 140)]; S = [STONES.village(g, land, x, y, R, 20 + i) for i, (x, y, R) in enumerate(V)]; roads = [STONES.grid(q, x - R * 1.5, x + R * 1.5, y - R * 1.5, y + R * 1.5, 3.) for q, (x, y, R) in zip(S, V)]
    W = [[(520, 60), (900, -150), (1300, -250), (1470, -340)], [(520, 60), (1050, 120), (1700, 330), (2250, 330)], [(1640, -330), (2050, -60), (2290, 250)], [(1650, -440), (2100, -700), (2720, -1010)], [(2450, 340), (3300, 250), (4180, 250)], [(2430, 400), (2900, 850), (3480, 1300)], [(1100, 700), (1700, 330)], [(900, -150), (1200, -800), (2100, -1500)]]; tracks = [STONES.grid([STONES.line(w, 3.) for w in W], 450, 4400, -1700, 1700, 4.)]
    for x, y, s_ in ((250, 120, .62), (330, -260, .55)): z = float(land(np.array([x]), np.array([y]))[0]); g.lathe(x, y, z, [(3.2 * s_, 0), (3 * s_, 26 * s_), (3.8 * s_, 27 * s_), (3.8 * s_, 29 * s_), (2.3 * s_, 29.4 * s_), (2.2 * s_, 40 * s_), (2.6 * s_, 40.4 * s_), (1.6 * s_, 47 * s_), (0, 50 * s_)], '#dcbf92', STONE, 18, .2)
    return dict(eye=(0, 0, 196), haze=8200., ground=STONES.fields(V, roads, tracks))


def liman(g, yard=False):
    """The bay beyond the harbour: ships at anchor, the town and a second port on the other side. Everything nearer than 1.4 km is real (kit_port.py)."""
    xy = lambda x, y: np.column_stack([np.asarray(x, np.float32), np.asarray(y, np.float32)]); r = np.random.default_rng(6); COL = ['#c4452f', '#2f6ea3', '#e0a32e', '#3f8a5f', '#d9d6cc', '#7b3f36', '#3b4f63', '#d2743a', '#6fa3b8']
    def quay(x0, x1, y0, y1, h=2.6): g.box((x0 + x1) / 2, (y0 + y1) / 2, 0, x1 - x0, y1 - y0, h, 0, '#9c9a93', None, kind=FLAT, base=4)
    def stacks(x0, x1, y0, y1, a=0, high=5, keep=.8):
        for x in np.arange(x0 + 8, x1 - 8, 13.4):
            for y in np.arange(y0 + 4, y1 - 4, 2.9 if (int(x) // 40) % 2 else 3.0):
                if (int((y - y0) / 21) % 2 and (y - y0) % 21 < 7) or r.random() > keep: continue
                n = int(np.clip(1 + high * fbm(np.array([[x, y]], np.float32), 1 / 46, 2, seed=3)[0] * 1.5 - .5, 1, high)); [g.box(x, y, 2.6 + k * 2.6, 12.2, 2.44, 2.55, 0, COL[r.integers(len(COL))], None, kind=METAL, base=0) for k in range(n)]
    def beam(a, b, w, col='#e2702c'):
        a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d); d /= L; u = np.cross(d, (0, 0, 1.)); u = np.array((1., 0, 0)) if np.linalg.norm(u) < .1 else u / np.linalg.norm(u); v = np.cross(u, d); C = [(-1, -1), (1, -1), (1, 1), (-1, 1)]; A = [a + (u * p + v * q) * w / 2 for p, q in C]; B = [b + (u * p + v * q) * w / 2 for p, q in C]; [g.quad(A[i], A[(i + 1) % 4], B[(i + 1) % 4], B[i], col, METAL) for i in range(4)]
    def ship(x, y, a, L=190., hull='#27435a', load=True):
        ca, sa = math.cos(a), math.sin(a); f = lambda u, v, z: (x + u * ca - v * sa, y + u * sa + v * ca, z); B = L * .15; S_ = [(-L / 2, .82), (-L * .44, 1), (L * .30, 1), (L * .42, .62), (L * .5, .04)]; H = L * .075
        for (u0, w0), (u1, w1) in zip(S_[:-1], S_[1:]):
            r0, r1 = (H * (1 + .35 * max(0, u / L - .28) * 5) for u in (u0, u1))
            for q in (-1, 1): g.quad(f(u0, q * B / 2 * w0 * .94, -1), f(u1, q * B / 2 * w1 * .8, -1), f(u1 + (u1 == L / 2) * 5, q * B / 2 * w1, r1), f(u0, q * B / 2 * w0, r0), hull, METAL); g.quad(f(u0, q * B / 2 * w0 * .945, -.5), f(u1, q * B / 2 * w1 * .81, -.5), f(u1, q * B / 2 * w1 * .85, H * .22), f(u0, q * B / 2 * w0 * .955, H * .22), '#a8402f', METAL)
            g.quad(f(u0, -B / 2 * w0, r0), f(u1, -B / 2 * w1, r1), f(u1, B / 2 * w1, r1), f(u0, B / 2 * w0, r0), '#8a5a48', FLAT)
        g.quad(f(-L / 2, -B / 2 * .77, -1), f(-L / 2, B / 2 * .77, -1), f(-L / 2, B / 2 * .82, H), f(-L / 2, -B / 2 * .82, H), hull, METAL); g.box(*f(-L * .40, 0, H), L * .07, B * .92, L * .115, a, '#f4f2ea', None, kind=WALL, rnd=.37, base=0); g.box(*f(-L * .45, 0, H), L * .035, B * .3, L * .14, a, '#d9582e', None, kind=METAL, base=0)
        if load:
            for u in np.arange(-L * .33, L * .36, 13):
                for v in np.arange(-B * .44, B * .44, 2.55): [g.box(*f(u, v, H + k * 2.6), 12.2, 2.44, 2.55, a, COL[r.integers(len(COL))], None, kind=METAL, base=0) for k in range(int(r.integers(2, 5)))]
    hill = lambda x, y: np.where(y > 420, 2.7 + 40 * step(y, 520, 1300) * fbm(xy(x, y), 1 / 330, 4, seed=4) * 1.8, -4); g.land(hill, -500, 1300, 380, 1900, 24, '#7a8456')
    quay(1900, 2350, -330, 500); quay(1880, 2300, 700, 1250); stacks(1935, 2300, -310, 480, high=6, keep=.75); stacks(1915, 2280, 720, 1230, high=6, keep=.7)
    for i, y in enumerate((-270, -180, -90, 60, 130, 290, 380, 760, 850, 1010, 1100)): x = 1900 if y < 600 else 1880; X = lambda u, v, z, x=x, y=y: (x + v * 1.15, y + u * 1.15, 2.6 + z * 1.15); c = ['#d2703a', '#3f77a6', '#c99a35'][i % 3]; [beam(X(u, v, 0), X(u, v, 40), 2.0, c) for u in (-9, 9) for v in (3, 28)]; [beam(X(u, 3, 40), X(0, 5, 64), 1.4, c) for u in (-8, 8)]; [beam(X(u, -44, 41), X(u, 44, 41), 2.0, c) for u in (-3, 3)]; beam(X(0, 5, 64), X(0, -40, 42), .8, c); beam(X(0, 5, 64), X(0, 40, 42), .8, c); g.box(*X(0, 34, 42), 9, 9, 6, 0, '#f0ede4', None, kind=METAL, base=0)
    if yard:                                                         # the shipyard: a hull without load in its dock, ships that wait for good weather
        ship(1080, 60, .35, 170, '#7c2f2b', False); ship(1330, -260, 2.9, 210, '#33597d'); ship(1290, 330, 1.2, 160, '#8b3a30', False); ship(1700, -560, .4, 200, '#3d5a48'); ferry(g, 960, -150, 1.8, 46); q = lambda u, v, z: (1080 + u * .939 - v * .343, 60 + u * .343 + v * .939, z); [g.box(*q(0, v, 0), 150, 6, 21, .35, '#5d6b74', None, kind=METAL, base=1) for v in (-19, 19)]
        for u in (-52, 40): [beam(q(u, v, 0), q(u, v, 62), 3.0, '#d2703a') for v in (-34, 34)]; beam(q(u, -44, 62), q(u, 44, 62), 5.2, '#d2703a'); beam(q(u - 7, 0, 60), q(u + 7, 0, 60), 7, '#f0ede4')
    else: ship(1862, 90, 1.571, 230, '#7c2f2b'); ship(1845, 930, 1.571, 210, '#27435a'); ship(1500, -420, 2.6, 180, '#3d5a48'); ship(1450, -1000, .5, 150, '#39464f', False); ship(1640, -40, 1.2, 200, '#27435a'); ferry(g, 1480, 120, 2.0, 46); ferry(g, 1080, -340, .5, 40)
    shore = lambda x, y: x * .93 - y * .36 - 2350 - 160 * np.sin(y / 700); far = lambda x, y: np.clip(shore(x, y) / 14, -4, 3) + 260 * step(shore(x, y), 40, 1500) * fbm(xy(x, y), 1 / 900, 4, seed=8) * 1.3; g.land(far, 1500, 5200, -3600, 2600, 40, '#73805a'); pal = ['#efe6d6', '#e6dccb', '#f4efe4', '#dccfc0', '#e9d5c4', '#d6dbdc']; town(g, far, (1700, 3900, -3000, 1900), pal, 7, 24, keep=.9, tall=(10, 32), roofs=.45, green=.4); town(g, hill, (-200, 1300, 440, 1500), pal, 9, 17, tall=(8, 20), roofs=.6, green=.3)
    for _ in range(14): u, v = r.uniform(900, 1900), r.uniform(-1200, -60); L = r.uniform(8, 16); a = r.uniform(0, 6.3); g.box(u, v, 0, L, L * .3, 1.2, a, ['#f4f2ec', '#c8432c', '#2d6f86'][r.integers(3)], None, kind=METAL, base=.4); g.box(u, v, 1.2, L * .4, L * .22, 1.6, a, '#f4f2ec', None, kind=METAL, base=0)
    return dict(eye=(0, 0, 32), water='#3d555f' if yard else '#235f73', haze=1500. if yard else 5200.)


# Second trails: another place in the same region, in another light
def cupola(g, x, y, z, R, lead='#a9b3b0', stone='#ecd9b4', ribs=12):
    """A dome of lead with raised ribs on a light drum with windows, a lantern and a gilded ball on top."""
    g.lathe(x, y, z, [(R, 0), (R, R * .42)], stone, WALL, 24, .23); g.lathe(x, y, z + R * .42, [(R, 0), (R * 1.09, .3), (R * 1.09, .9), (R * .98, 1.1)], stone, STONE, 24); z0 = z + R * .42 + 1.; n = ribs * 8; t = np.arange(n + 1) / n * 2 * math.pi; k = 1 + .055 * np.clip(np.abs(np.cos(t * ribs / 2)) * 6 - 5, 0, 1); last = None
    for i, q in enumerate(np.linspace(0, math.pi / 2 * .93, 13)):
        r = R * .98 * math.cos(q) * k; P = np.column_stack([x + r * np.cos(t), y + r * np.sin(t), np.full(n + 1, z0 + R * 1.02 * math.sin(q))]).astype(np.float32); C = lin(lead)[None] * (np.where(k[:-1] > 1.01, 1.35, .86 + .10 * (np.arange(n) // 8 % 2))[:, None])
        if last is not None: g.tri(np.stack([last[:-1], last[1:], P[1:]], 1), C, STONE); g.tri(np.stack([last[:-1], P[1:], P[:-1]], 1), C, STONE)
        last = P
    zt = z0 + R * 1.0; g.lathe(x, y, zt, [(R * .17, 0), (R * .17, R * .26), (R * .21, R * .28), (R * .21, R * .32)], stone, STONE, 12); g.lathe(x, y, zt + R * .32, [(R * .18, 0), (R * .13, R * .14), (R * .03, R * .24), (R * .03, R * .40), (.01, R * .46)], '#c9a24a', METAL, 12)


def midyat(g):
    """A second town of stone on the hill across the valley, terraces of vines, and morning mist that still lies in the plain."""
    xy = lambda x, y: np.column_stack([np.asarray(x, np.float32), np.asarray(y, np.float32)])
    own = lambda x, y: 150 + .06 * y - .40 * np.clip(x, -300, 700) + (fbm(xy(x, y), 1 / 180, 4, seed=72) - .5) * 52
    bump = lambda x, y, u, v, h, w, l: h * np.exp(-((x - u) / w) ** 2 - ((y - v) / l) ** 2)
    ridge = lambda x, y: bump(x, y, 1150, 210, 176, 330, 420) + bump(x, y, 1500, -420, 118, 420, 380) + bump(x, y, 2300, 900, 210, 700, 800) + bump(x, y, 2700, -1300, 190, 800, 700) + (fbm(xy(x, y), 1 / 240, 4, seed=73) - .5) * 58 * np.clip(bump(x, y, 1300, 0, 1, 900, 1400), 0, 1)
    land = lambda x, y: np.maximum(np.maximum(own(x, y), ridge(x, y)), 2 + 8 * fbm(xy(x, y), 1 / 800, 3, seed=74) + 320 * step(np.hypot(x - 11000, y - 900), 6600, 2200) * fbm(xy(x, y), 1 / 1700, 4, seed=75) ** 2)
    terr = lambda x, y: np.where((x > 420) & (land(x, y) > 14), land(x, y) - ((land(x, y) / 7.) % 1 - .5) * 4.2 * (fbm(xy(x, y), 1 / 260, 2, seed=76) > .47), land(x, y))
    g.land(terr, -500, 3000, -1700, 1700, 15, '#a3946a')
    X = np.concatenate([np.arange(3000, 6000, 150), np.arange(6000, 16000, 350)]); Y = np.arange(-9000, 9001, 300); gx, gy = np.meshgrid(X, Y); Z = land(gx.ravel(), gy.ravel()).reshape(gx.shape); P = np.stack([gx, gy, Z], -1).astype(np.float32); a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]; g.tri(np.concatenate([np.stack([a, b, c], 2).reshape(-1, 3, 3), np.stack([a, c, d], 2).reshape(-1, 3, 3)]), '#a8976a', LAND)
    pal = ['#e5cba3', '#dcbf94', '#ead6b4', '#d3b081', '#e0c59c', '#eddcbd', '#cda878']; STONES.slope(g, land, (-300, 430, -700, 700), pal, 73, where=lambda x, y: ((np.hypot(x, y) > 150) & (land(x, y) > 16)) * 1.)
    STONES.hill(g, land, (760, 1900), (-760, 700), 66, 300, pal, 77); up = lambda x, y: float(land(np.array([x]), np.array([y]))[0]); STONES.medrese(g, 1010, 268, up(1010, 268) + 1, -math.pi / 2 + .12); STONES.medrese(g, 1062, 40, up(1062, 40) + 1, -math.pi / 2 - .10, '#e6cfa6', .8)
    r = np.random.default_rng(74); T = np.column_stack([r.uniform(200, 3400, 7600), r.uniform(-2400, 2000, 7600)]); T = T[fbm(T, 1 / 240, 3, seed=78) > .53]; g.trees(np.column_stack([T, land(T[:, 0], T[:, 1])]), r.uniform(2.2, 4.6, len(T)), '#76804c', 14)
    for x, y, s_ in ((1120, 190, 1.25), (1210, 60, .9), (980, 330, .8), (290, -120, .5)): z = float(land(np.array([x]), np.array([y]))[0]); g.lathe(x, y, z, [(3.2 * s_, 0), (3 * s_, 26 * s_), (3.8 * s_, 27 * s_), (3.8 * s_, 29 * s_), (2.3 * s_, 29.4 * s_), (2.2 * s_, 40 * s_), (2.6 * s_, 40.4 * s_), (1.6 * s_, 47 * s_), (0, 50 * s_)], '#dfc598', STONE, 18, .2)
    return dict(eye=(0, 0, 172), haze=5600., fields=True, mist=(150., 27., '#ead2d0'), tint=(1.06, 1., .94))


def tersane(g): return liman(g, True)


import far_towns as TOWNS  # noqa: E402
MAPS = {'balat': TOWNS.balat, 'mardin': mardin, 'liman': liman, 'istanbul': TOWNS.istanbul, 'fener': TOWNS.fener, 'midyat': midyat, 'tersane': tersane, 'karakoy': TOWNS.karakoy}


# ---------------------------------------------------------------------------------------------------- shading
def lanes_at(cfg, P):
    """Metres to the middle of the nearest lane (99: none is known there)."""
    D = np.full(len(P), 99., np.float32)
    for x0, y0, cell, G in cfg.get('roads', []):
        u, v = (P[:, 0] - x0) / cell, (P[:, 1] - y0) / cell; j = np.nonzero((u >= 0) & (v >= 0) & (u < G.shape[1] - 1.01) & (v < G.shape[0] - 1.01))[0]; u, v = u[j], v[j]; a, b = u.astype(int), v.astype(int); u, v = u - a, v - b; D[j] = np.minimum(D[j], (G[b, a] * (1 - u) + G[b, a + 1] * u) * (1 - v) + (G[b + 1, a] * (1 - u) + G[b + 1, a + 1] * u) * v)
    return D


def surface(look, S, P, N, t, bary, cfg={}, px=None):
    """Colour and own light of the points. px: size of a point of the picture there, in metres (what is smaller melts into its mean, so nothing flickers)."""
    V, C, K, R, QQ = S; c = C[t].copy(); k = K[t]; q = np.einsum('ij,ijk->ik', bary, QQ[t]); glow = np.zeros_like(c); n = fbm(P, .8, 3, seed=2)[:, None]; px = np.full(len(P), .3, np.float32) if px is None else px; keep = lambda i, size: np.clip(1.7 - px[i] / size, 0, 1)[:, None]
    w = np.nonzero(k == WALL)[0]
    if len(w):
        u, v, H = q[w, 0], q[w, 1], q[w, 2]; r = R[t[w]]; top = H - v; fl = np.floor(top / 3.0); fv = top / 3.0 - fl; pit = 1.95 + .85 * ((r * 7.3) % 1); cu = u / pit; iu = np.floor(cu); fu = np.abs(cu - iu - .5); wide = .20 + .07 * ((r * 3.1) % 1); on_ = (fl >= 0) & (iu >= 0); win = (fu < wide) & (fv > .22) & (fv < .74) & on_; frame = (fu < wide + .075) & (fv > .17) & (fv < .82) & ~win & on_; no = rand((iu + 50).astype(int), (fl + 9).astype(int), (r * 9999).astype(int)); shut = win & (no > .78); blank = (r * 13.7) % 1 > .86; f = keep(w, .85)
        z = c[w] * (.87 + .26 * n[w]) * (1 - .14 * step(v, 2.6, .2) * step(fbm(P[w], 1 / 2.3, 2, seed=3), .35, .65))[:, None]; base = z.copy(); fr = frame & ~blank; z[fr] = z[fr] * .35 + .42; g = win & ~shut & ~blank; z[g] = lin('#2b3841') * (.45 + 1.1 * no[g][:, None]); cur = g & (no < .22); z[cur] = z[cur] * .4 + lin('#a9a59b') * .45; s = shut & ~blank; z[s] = z[s] * .5; sill = (fu < wide + .10) & (fv > .82) & (fv < .87) & on_ & ~blank; z[sill] *= .72; mean = np.where(blank[:, None], base, base * .84 + lin('#2b3841') * .13); c[w] = mean * (1 - f) + z * f
        if look.lit:
            warm = np.stack([lin(a) for a in ('#ffab52', '#ffbf72', '#ffd9a0', '#ff9a48', '#cfe2ff')])[np.minimum((no * 977 % 1 * 5.2).astype(int), 4)]; j = win & ~blank & (no < look.lit); amt = (.45 + 1.3 * (no * 331 % 1) ** 2)[:, None] * .80; glow[w] += np.where(j[:, None], warm * amt, 0) * f + np.where(blank, 0, .24 * look.lit * .75)[:, None] * lin('#ffb566') * (1 - f)
    w = np.nonzero(k == STONES.HOUSE)[0]
    if len(w): c[w] = STONES.shade(c[w], q[w], R[t[w]], n[w], px[w], P[w])
    w = np.nonzero(k == STONES.TERRACE)[0]
    if len(w): c[w] *= .78 + .44 * n[w]
    w = np.nonzero(k == GLOW)[0]; glow[w] = c[w] * 1.6
    w = np.nonzero(k == ROOF)[0]
    if len(w):
        u, v = q[w, 0], q[w, 1]; tile = (np.abs(u) + np.abs(v) > 1e-6); row = np.floor(v / .37); fv = v / .37 - row; col = np.floor(u / .25); a = rand((col + 900).astype(int), (row + 90).astype(int), (R[t[w]] * 9999).astype(int)); m = (.80 + .40 * a) * np.where(fv < .2, .66, 1.) * (.88 + .20 * np.cos(u / .25 * 2 * math.pi)); f = keep(w, .22)[:, 0] * tile; streak = fbm(np.column_stack([u, v * .22, R[t[w]] * 90]).astype(np.float32), .8, 3, seed=4); old = step(fbm(P[w], 1 / 3.1, 3, seed=6), .50, .72); c[w] *= ((m * f + (1 - f) * .97) * (.74 + .52 * streak))[:, None]; c[w] = c[w] * (1 - .30 * old[:, None]) + lin('#6f6a55') * .30 * old[:, None]
    w = np.nonzero(k == LAND)[0]
    if len(w):
        D = lanes_at(cfg, P[w]); a = fbm(P[w, :2], 1 / 26, 3, seed=5)[:, None]; green = c[w] * (.62 + .66 * n[w]) * (.8 + .4 * fbm(P[w, :2], 1 / 7, 3, seed=8)[:, None]); soil = lin('#a08f74') * (.75 + .5 * n[w]); g = np.clip(a * 3 - .55, 0, 1) if not cfg.get('meadow') else 1 - .25 * np.clip(a * 3 - 1.4, 0, 1); c[w] = green * g + soil * (1 - g); yard = (D < 15)[:, None] & (rand(np.floor(P[w, 0] / 9).astype(int), np.floor(P[w, 1] / 9).astype(int)) > .45)[:, None]; c[w] = np.where(yard, lin('#a99c86') * (.7 + .6 * n[w]), c[w]); pave = step(D, 3.6, 2.9)[:, None]; c[w] = c[w] * (1 - pave) + lin(cfg.get('pave', '#8f8a82')) * (.72 + .5 * n[w]) * pave; side = (np.abs(D - 3.3) < .35)[:, None]; c[w] = np.where(side, lin('#c2b8a6') * (.8 + .3 * n[w]), c[w])
        if 'ground' in cfg: c[w] = cfg['ground'](P[w], c[w], N[w], px[w])
        elif cfg.get('fields'):
            low = np.clip((14 - P[w, 2]) / 5, 0, 1)[:, None]; an = .5; X = P[w, 0] * math.cos(an) - P[w, 1] * math.sin(an); Y = P[w, 0] * math.sin(an) + P[w, 1] * math.cos(an); d1, e1, id1, _ = cells(np.column_stack([X / 1.7, Y]), 105, .75, 5); pal = np.stack([lin(q) for q in ('#c9ad6a', '#b99a5a', '#8f9a52', '#a98a5c', '#7d8c4a', '#d3bb7e', '#9b7f55', '#b7a566')]); f = pal[(id1 * 7.99).astype(int)] * (.82 + .36 * fbm(P[w, :2], 1 / 14, 3, seed=6)[:, None]) * (1 - .35 * np.clip(1 - e1 / 3.5, 0, 1))[:, None]; c[w] = c[w] * (1 - low) + f * low
    w = np.nonzero(k == LEAF)[0]
    if len(w): f = keep(w, .7); c[w] *= (.42 + 1.16 * fbm(P[w], 1.15, 3, seed=7)[:, None]) * f + (1 - f) * (.62 + .76 * fbm(P[w], .35, 2, seed=7)[:, None])
    w = np.nonzero(k == STONE)[0]
    if len(w): v = q[w, 1]; f = keep(w, .5)[:, 0]; j = (v % 1.1 < .14); hole = (np.abs((q[w, 0] / 5.6) % 1 - .5) < .1) & ((v / 9) % 1 > .5) & ((v / 9) % 1 < .75) & (R[t[w]] > .1); c[w] = c[w] * (.74 + .5 * n[w]) * (1 - .2 * j * f)[:, None]; c[w[hole]] = lin('#33302c')
    w = np.nonzero(k == GLASS)[0]
    if len(w): u, v, r = q[w, 0], q[w, 1], R[t[w]]; no = rand(np.floor(u / 3).astype(int), np.floor(v / 3.2).astype(int), (r * 9999).astype(int)); f = keep(w, 1.6); bar = ((v / 3.2) % 1 < .22) | ((u / 1.5) % 1 < .10); z = np.where(bar[:, None], c[w] * .55 + .10, lin('#6f8796') * (.55 + .8 * no[:, None])); c[w] = z * f + (1 - f) * (c[w] * .3 + lin('#7f94a2') * .6); glow[w] += (no < look.lit * .8)[:, None] * lin('#ffd9a0') * .55 * (~bar)[:, None] if look.lit else 0
    w = np.nonzero((k == FLAT) | (k == PLAIN))[0]; c[w] *= .84 + .32 * n[w]
    return np.clip(c, .004, .85), glow, np.ones(len(P), np.float32)


def haze(cfg, look, D, d):
    """Share and colour of the air along rays of the length D. haze: metres, or (clear zone, metres, power); blue: colour of the air in the middle distance."""
    h = cfg['haze']; near, far, p = h if isinstance(h, tuple) else (0., h, 1.25); f = 1 - np.exp(-(np.maximum(D - near, 0) / far) ** p); hz = np.asarray((lin(cfg['air']) if 'air' in cfg else look.hor) * look.power, np.float32); g = np.clip(d @ look.dir.astype(np.float32), 0, 1)[:, None] ** 3
    if 'blue' in cfg: s = step(D, cfg.get('mid', 1200.), cfg.get('deep', 9000.))[:, None]; hz = lin(cfg['blue']) * look.power * (1 - s) + hz * s
    return f[:, None], hz * (1 + cfg.get('gleam', .25) * look.glow * g) * .96


def water(cfg, look, S, sc, o, d, D, solid, seed):
    """The surface of the sea: waves that melt with the distance, streets of wind, the sky and the banks in it, the glitter of the sun, the wakes of ships."""
    L = look.dir.astype(np.float32); P = o + d * D[:, None]; X = P[:, :2]; m = len(D); px = D * cfg['point']; am = np.clip(1.5 / np.maximum(px, .05), .06, 1) ** .7
    wind = fbm(np.column_stack([X[:, 0] * .35 + X[:, 1], X[:, 1] * .2 - X[:, 0]]).astype(np.float32), (1 / 60, 1 / 420, 1), 4, seed=21); calm = step(wind, .46, .60); e = .7; s = lambda X: fbm(X, (1 / 7, 1 / 4, 1), 3, seed=3) * 1.0 + fbm(X, (1 / 34, 1 / 22, 1), 2, seed=4) * 2.6; h0 = s(X); nx = (s(X + np.array((e, 0), np.float32)) - h0) / e; ny = (s(X + np.array((0, e), np.float32)) - h0) / e; k = am * .60 * (1.05 - .62 * calm); N = np.column_stack([-nx * k, -ny * k, np.ones(m)]); N /= np.linalg.norm(N, axis=1, keepdims=True); N = N.astype(np.float32)
    R = d - 2 * (d * N).sum(1)[:, None] * N; R[:, 2] = np.abs(R[:, 2]) + .004; R /= np.linalg.norm(R, axis=1, keepdims=True); U = R.copy(); U[:, 2] += cfg.get('lift', .20) * (1 - .55 * calm); U /= np.linalg.norm(U, axis=1, keepdims=True); cs = np.clip(-(d * N).sum(1), 0, 1); fr = .02 + .98 * (1 - np.clip(cs + .07, 0, 1)) ** 5; fr = np.clip(fr, 0, .80)[:, None]; ref = look.sky(U.astype(np.float32))
    p, far = sc.hit(P + np.array((0, 0, .05), np.float32), R.astype(np.float32)); j = np.nonzero(p >= 0)[0]
    if len(j): f, a = haze(cfg, look, D[j] + far[j], d[j]); b = np.exp(-far[j] / 420)[:, None] * .62 + .14; ref[j] = ref[j] * (1 - b) + (solid(j, P[j], R[j].astype(np.float32), p[j], far[j], seed + 1) * (1 - f) + a * f) * b
    body = lin(cfg['water']) * (look.sun * max(.1, L[2]) / math.pi * .75 + look.mid * look.power * .5) * (.72 + .7 * fbm(X, 1 / 210, 3, seed=12))[:, None]; c = body * (1 - fr) + ref * fr
    h = L - d; h /= np.linalg.norm(h, axis=1, keepdims=True); tan2 = (h[:, 0] ** 2 + h[:, 1] ** 2) / np.maximum(h[:, 2], .05) ** 2; s2 = cfg.get('rough', .030) * (1.1 - .5 * calm); F = .02 + .98 * (1 - np.clip((h * L).sum(1), 0, 1)) ** 5; g = F * np.exp(-tan2 / s2) / (math.pi * s2) / (4 * np.maximum(-d[:, 2], .06) * np.maximum(h[:, 2], .3) ** 4); f = np.clip(1.6 - px / 1.1, 0, 1); spark = fbm(X, (1 / 2.6, 1 / 1.7, 1), 3, seed=31); g = g * ((1 - f) * (.6 + .8 * fbm(X, (1 / 40, 1 / 13, 1), 3, seed=32)) + f * np.clip((spark - .52) * 9, 0, 3.2)); c = c + look.sun * np.minimum(g * cfg.get('glitter', 1.), 2.6)[:, None]
    foam = np.zeros(m, np.float32)
    for x, y, a, l in cfg.get('ships', []):                                        # behind every ship a street of foam and two long arms
        u = -((X[:, 0] - x) * math.cos(a) + (X[:, 1] - y) * math.sin(a)) - l * .42; v = np.abs(-(X[:, 0] - x) * math.sin(a) + (X[:, 1] - y) * math.cos(a)); i = np.nonzero((u > -l) & (u < 520) & (v < 150))[0]
        if len(i): U_, V_ = np.maximum(u[i], 0), v[i]; ns = fbm(X[i], 1 / 3.2, 3, seed=33); arm = np.abs(V_ - l * .07 - .21 * (u[i] + l * .8)); foam[i] = np.maximum(foam[i], np.maximum(np.exp(-(V_ / (l * .07 + .02 * U_)) ** 2) * np.exp(-U_ / 210) * (u[i] > 0) * .95, np.exp(-(arm / (1.1 + .016 * U_)) ** 2) * np.exp(-U_ / 240) * .55) * np.clip(ns * 2.6 - .55, 0, 1.15))
    c = c * (1 - foam[:, None] * .75) + (look.sun * max(.15, L[2]) / math.pi + look.mid * look.power * .55) * .85 * foam[:, None] * .75; return c


def lamp_light(cfg, P, N, kind):
    """Night: what the street lamp nearest to a point and the lights at the feet of the landmarks give it."""
    A = cfg['lamps']; e, i = cfg['tree'].query(P, distance_upper_bound=34., workers=2); E = np.zeros((len(P), 3), np.float32); j = np.nonzero(np.isfinite(e))[0]; v = A[i[j], :3] - P[j]; e = np.maximum(e[j], .5); cs = np.clip((v * N[j]).sum(1) / e, 0, 1) * .85 + .15; E[j] = A[i[j], 3:6] * (cs / (e * e + 3.) * 10.)[:, None]
    for x, y, z, r, col, k in cfg.get('flood', []):
        u, w = P[:, 0] - x, P[:, 1] - y; q = np.sqrt(u * u + w * w); j = np.nonzero((q < r) & (P[:, 2] > z) & (kind != LAND) & (kind != LEAF))[0]
        if len(j): up = P[j, 2] - z; side = np.clip(1 - np.abs(N[j, 2]) * .55, .35, 1); E[j] += lin(col) * (k * (.30 + .85 * np.exp(-up / 16.)) * side * np.clip((r - q[j]) / (.18 * r), 0, 1) * (.75 + .5 * fbm(P[j], 1 / 6, 2, seed=44)))[:, None]
    return E


def night(p, dep, y0, cfg, look, sc, w, h):
    """The lights themselves: every lamp a small bright point with its halo, and below those at the water their broken columns in the waves. p: the picture in display colours."""
    from scipy import ndimage as nd
    from look import untone
    A = cfg['lamps']; eye = np.array(cfg['eye'], np.float32); v = A[:, :3] - eye; D = np.linalg.norm(v, axis=1); d = (v / D[:, None]).astype(np.float32); t, far = sc.hit(np.tile(eye, (len(d), 1)), d); see = (t < 0) | (far > D - 2.5); u, r = SKY.spot(d, w, h); u, r = u - .5, r - .5; dens = (SKY.place(80., SKY.A0, SKY.A1, SKY.AM) - SKY.place(79., SKY.A0, SKY.A1, SKY.AM)) * w / 45; E = np.zeros((h, w, 3), np.float32); ok = see & (u > 1) & (u < w - 2) & (r > 1) & (r < h - 2); f, _ = haze(cfg, look, D, d); B = A[:, 3:6] * A[:, 6:7] * (np.clip((800. / D) ** 1.15, .10, 3.2) * (1 - f[:, 0]))[:, None]
    i, j = u[ok].astype(int), r[ok].astype(int); a, b = (u[ok] - i)[:, None], (r[ok] - j)[:, None]; [np.add.at(E, (j + dj, i + di), B[ok] * (a if di else 1 - a) * (b if dj else 1 - b)) for di in (0, 1) for dj in (0, 1)]
    k = max(.35, dens); X = np.zeros_like(E); R = np.zeros_like(E); H = nd.binary_dilation(dep < 0, iterations=1)
    for m in np.nonzero((A[:, 7] > 0) & (u > 3) & (u < w - 4))[0]:                                 # a column of light: where the slope of a wave throws the lamp to the eye
        c = int(round(float(u[m]))); z = dep[:, c]; q = np.nonzero(z < 0)[0]
        if not len(q): continue
        Dh = math.hypot(v[m, 0], v[m, 1]); el = np.arcsin(np.clip(eye[2] / -z[q], 0, 1)); xw = -z[q] * np.cos(el); near = xw < Dh - 1; q, el, xw = q[near], el[near], xw[near]
        if not len(q): continue
        al = np.arctan2(A[m, 2], Dh - xw); s = np.tan((al - el) / 2); W = np.exp(-s * s / (2 * .115 ** 2)) * (.04 + .96 * (1 - np.clip(np.sin((al + el) / 2) + .10, 0, 1)) ** 5) / np.maximum((Dh - xw) / 60 + 1, 1) ** .35; R[q + y0, c] += (B[m] * A[m, 7])[None] * W[:, None]
    for sg, g in ((.80, 4.2), (3.2, 4.5), (11., 7.)): X += np.stack([nd.gaussian_filter(E[..., c], (sg * k, sg * k), truncate=3.) for c in range(3)], -1) * g
    q = np.nonzero(dep < 0); dd = SKY.directions(w, h)[y0:][q] if False else None; e = SKY.angle(1 - (np.arange(h) + .5) / h, SKY.E0, SKY.E1, SKY.EM); az = SKY.angle((np.arange(w) + .5) / w, SKY.A0, SKY.A1, SKY.AM); wave = np.zeros(dep.shape, np.float32); zz = -dep[q]; wave[q] = np.clip((fbm(np.column_stack([zz / 9., np.radians(az[q[1]]) * zz / 5.]).astype(np.float32), 1., 3, seed=51) - .47) * 5.2, .03, 2.1); R = np.stack([nd.gaussian_filter(R[..., c], (.8 * k, 1.9 * k)) + .55 * nd.gaussian_filter(R[..., c], (2. * k, 5.5 * k)) for c in range(3)], -1) * 5.; R[y0:] *= wave[..., None]; L_ = untone(np.clip(p, 0, .995), look.exposure); print(f'{int(ok.sum())} lamps seen of {len(A)}', flush=True); return tone(L_ + (X + R) * cfg.get('shine', 1.), look.exposure)


def trace(look, S, sc, o, d, cfg, seed, ns=3, na=7):
    """Radiance and share of open sky along rays: (n, 3), (n,), the distance (0: sky, negative: water)."""
    n = len(d); out = np.zeros((n, 3), np.float32); sky = np.ones(n, np.float32); dep = np.zeros(n, np.float32); L = look.dir.astype(np.float32); tint = np.asarray(cfg.get('tint', (1., 1., 1.)), np.float32); fill = cfg.get('fill', 1.)
    t, far = sc.hit(o, d); tw = np.where((d[:, 2] < -1e-4) & (cfg.get('water') is not None), -o[:, 2] / np.minimum(d[:, 2], -1e-4), 1e9); hit = (t >= 0) & (far < tw); wat = ~hit & (tw < 9e4)
    def solid(i, o, d, t, dist, seed):
        P = o + d * dist[:, None]; G = sc.N[t].copy(); fl = (G * d).sum(1) > 0; G[fl] *= -1; T = S[0][t]; e1, e2, q = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], P - T[:, 0]; a, b, c = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1); f, g = (q * e1).sum(1), (q * e2).sum(1); D = a * c - b * b + 1e-12; u, v = (c * f - b * g) / D, (a * g - b * f) / D; bary = np.column_stack([1 - u - v, u, v]); c, glow, m = surface(look, S, P, G, t, bary, cfg, (dist * cfg['point']).astype(np.float32)); leaf = S[2][t] == LEAF; N = G
        j = np.nonzero(leaf)[0]
        if len(j): q = np.einsum('ij,ijk->ik', bary[j], S[4][t[j]]); l = np.linalg.norm(q, axis=1); y = l > .2; N = G.copy(); N[j[y]] = (q[y] / l[y][:, None]).astype(np.float32)
        if 'tree' in cfg: glow = glow + c * lamp_light(cfg, P, N, S[2][t])
        r = light(sc, look, P, N, G, ns, na, np.full(len(P), .3, np.float32), 2.5, seed); cs = np.clip((N * L).sum(1), 0, 1); cs = np.where(leaf, cs * .72 + .20, cs); vis = np.where(leaf, r[0] * .8 + .2 * np.clip((N * L).sum(1), 0, 1), r[0]); return c * tint * (look.sun / math.pi * (cs * vis)[:, None] + r[1] * fill * (1 - .35 * r[2])[:, None]) + glow
    k = np.nonzero(hit)[0]
    if len(k):
        out[k] = solid(k, o[k], d[k], t[k], far[k], seed); f, a = haze(cfg, look, far[k], d[k]); dep[k] = far[k]
        if 'mist' in cfg:
            D, H = cfg['mist'][:2]; z = o[k, 2] + d[k, 2] * far[k]; e = o[k, 2] - z; e = np.where(np.abs(e) < 1, np.where(e < 0, -1., 1.), e); m = 1 - np.exp(-(far[k] / D) * (H / e) * (np.exp(-np.maximum(z, 0) / H) - np.exp(-o[k, 2] / H)) * (.45 + 1.1 * fbm(np.column_stack([o[k, :2] + d[k, :2] * far[k][:, None], 0 * z]).astype(np.float32), 1 / 520, 3, seed=9)))[:, None]
            if len(cfg['mist']) > 2: out[k] = out[k] * (1 - m) + lin(cfg['mist'][2]) * look.power * m
            else: f = 1 - (1 - f) * (1 - m)
        out[k] = out[k] * (1 - f) + a * f; sky[k] = 0
    k = np.nonzero(wat)[0]
    if len(k): f, a = haze(cfg, look, tw[k], d[k]); out[k] = water(cfg, look, S, sc, o[k], d[k], tw[k], solid, seed) * (1 - f) + a * f; sky[k] = 0; dep[k] = -tw[k]
    return out, sky, dep


def main():
    """far.py <look> [--draft] [--sky] [--win] [--out file]. --win: only what a ride sees, straight angles: tools/bake/plate.py puts it into pictures of a ride."""
    a = sys.argv[1:]; name = a[0]; draft = '--draft' in a; win = '--win' in a; t0 = time.time(); look = Look(name); g = Geo(); cfg = (MAPS.get(name) or MAPS[look.base])(g); S = g.done(); print(f'{len(S[0])} triangles, {time.time() - t0:.0f} s', flush=True); sc = Scene(S[0].reshape(-1, 3), np.arange(len(S[0]) * 3).reshape(-1, 3), S[1]); print(f'scene {time.time() - t0:.0f} s', flush=True)
    if cfg.get('round'): SKY.A0, SKY.A1 = -130., 230.; SKY.AM, SKY.EM = SKY.ROUND
    if win: SKY.A0, SKY.A1, SKY.E0, SKY.E1 = 68., 112., -20., 18.; SKY.AM, SKY.EM = [], []; SKY.SIZE = (1232, 1064)
    if cfg.get('lamps') is not None: from scipy.spatial import cKDTree; cfg['lamps'] = np.concatenate(cfg['lamps']).astype(np.float32); cfg['tree'] = cKDTree(cfg['lamps'][:, :3]); look.lamps = None; print(len(cfg['lamps']), 'lamps', flush=True)
    W, H = SKY.SIZE; k = 4 if draft and not win else 1; w, h = W // k, H // k; e_top = 18. if win else 16.; y0 = int((1 - SKY.place(e_top, SKY.E0, SKY.E1, SKY.EM)) * h); aa = 1 if draft or win else 2; acc = np.zeros((h - y0, w, 3), np.float32); free = np.zeros((h - y0, w), np.float32); cfg['point'] = math.radians(40 / ((SKY.place(110., SKY.A0, SKY.A1, SKY.AM) - SKY.place(70., SKY.A0, SKY.A1, SKY.AM)) * w)); dep = np.zeros((h - y0, w), np.float32)
    for i in range(aa * aa):
        jx, jy = ((i % aa) + .5) / aa, ((i // aa) + .5) / aa; d = SKY.directions(w, h, jx, jy)[y0:].reshape(-1, 3); o = np.tile(np.array(cfg['eye'], np.float32), (len(d), 1)); N = 400000
        for j in range(0, len(d), N): c, s, z = trace(look, S, sc, o[j:j + N], d[j:j + N], cfg, 7 + i * 100 + j // N, 1 if draft else 2, 4 if draft else 6 if win else 5); acc.reshape(-1, 3)[j:j + N] += tone(c, look.exposure) * (1 - s[:, None]); free.reshape(-1)[j:j + N] += s; dep.reshape(-1)[j:j + N] = z
        print(f'pass {i + 1}/{aa * aa} {time.time() - t0:.0f} s', flush=True)
    acc /= aa * aa; free /= aa * aa; q = os.path.join(ROOT, 'tmp', 'sky_' + name + ('_win' if win else '') + '.png')
    if '--sky' in a or not os.path.exists(q): SKY.main_(name, draft, q)
    im = Image.open(q).convert('RGB').resize((w, h), Image.LANCZOS); p = np.asarray(im, np.float32).copy() / 255; p[y0:] = p[y0:] * free[..., None] + acc
    if cfg.get('lamps') is not None: p = night(p, dep, y0, cfg, look, sc, w, h)
    im = Image.fromarray((np.clip(p, 0, 1) * 255 + .5).astype(np.uint8)); out = a[a.index('--out') + 1] if '--out' in a else os.path.join(ROOT, 'tmp', 'made', 'far_' + name + '.png') if win else os.path.join(ROOT, 'assets', 'sky', name + '.webp'); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if out.endswith('.webp'): im.save(out, 'WEBP', quality=85, method=5)
    else: im.save(out)
    print(f'{out}: {os.path.getsize(out) // 1024} KB, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__': sys.modules['far'] = sys.modules['__main__']; main()
