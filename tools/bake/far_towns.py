"""The far worlds of the trails by the water (far.py): grown quarters with lanes, gardens and squares, landmarks of our own, bridges, ships, hills one behind the other.
Axes as in far.py: x ahead (azimuth 90), y left (azimuth 0), z up; the azimuth of a place is atan2(x, y). A ride sees azimuth 76 … 105."""
import math

import numpy as np
from scipy import ndimage as nd

import farkit as K
from farkit import FLAT, GLASS, GLOW, METAL, O, PLAIN, STONE
from look import lin
from noise import fbm, step

ROOFS = ['#b5573a', '#a64c35', '#c27a58', '#8f4a3a', '#b98a6c', '#7d5646', '#c86f4a', '#9a9186', '#a8604a', '#c9a58a', '#b0654b', '#8a6a58']
GREEN = ['#5f7c3e', '#6f8a45', '#4d6b3a', '#7c8f4e', '#57753f']


def xy(x, y): return np.column_stack([np.asarray(x, np.float32).ravel(), np.asarray(y, np.float32).ravel()])
def one(h, x, y): return float(h(np.array([float(x)]), np.array([float(y)]))[0])
def at(az, dist): a = math.radians(az); return dist * math.sin(a), dist * math.cos(a)


def coast(line):
    """Signed distance to a coast line (land on the left of its direction): metres, positive on land."""
    L = np.asarray(line, np.float64); A, B = L[:-1], L[1:]
    def f(x, y):
        x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel(); best = np.full(len(x), 1e18); sg = np.zeros(len(x))
        for a, b in zip(A, B):
            d = b - a; t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / (d @ d), 0, 1); u, v = x - a[0] - t * d[0], y - a[1] - t * d[1]; q = u * u + v * v; s = d[0] * v - d[1] * u; j = q < best - 1e-6; best[j] = q[j]; sg[j] = np.sign(s[j]); e = (np.abs(q - best) <= 1e-6) & ~j; sg[e] = np.where(sg[e] * np.sign(s[e]) < 0, np.sign(d[0] * v[e] - d[1] * u[e]), sg[e])
        return (np.sqrt(best) * np.where(sg == 0, 1, sg)).astype(np.float32)
    return f


def smooth(line, n=6):
    """Rounds the corners of a line (Chaikin)."""
    L = np.asarray(line, float)
    for _ in range(3): a, b = L[:-1], L[1:]; L = np.vstack([L[:1], np.stack([a * .75 + b * .25, a * .25 + b * .75], 1).reshape(-1, 2), L[-1:]])
    return L


def car(r):
    m = K.M(); c = ['#e9e8e4', '#b9bec2', '#3b4146', '#a83428', '#2f5d86', '#e6b12e', '#d9d6cd', '#6f7a80'][r.integers(8)]; m.box(-2.1, 2.1, -.88, .88, .28, .95, METAL, O, c); m.box(-1.25, .95, -.76, .76, .95, 1.48, METAL, O, '#20272c'); m.quad((-1.15, -.72, 1.49), (.8, -.72, 1.49), (.8, .72, 1.49), (-1.15, .72, 1.49), METAL, O, c); return m


def quarter(g, cfg, h, area, lib, walls, roofs=ROOFS, sep=34., seed=1, where=None, green=.30, fine=1, cell=2., trees=1., spare=(), turn=0., size=(2.2, 4.4), low=2.4, cars=0., smoothness=5., deep=13.5, tall=None, garden=.12):
    """A grown quarter: lanes along the slope, houses side by side along them, gardens behind the houses, parks, trees, parked cars. spare: places that stay free, (x, y, radius)."""
    x0, x1, y0, y1 = area; park = lambda x, y: fbm(xy(x, y), 1 / 170, 3, seed=seed + 3) > 1 - green
    def free(x, y):
        o = np.ones(np.size(x), bool)
        for a, b, r_ in spare: o &= (np.ravel(x) - a) ** 2 + (np.ravel(y) - b) ** 2 > r_ * r_
        return o if where is None else o & np.asarray(where(np.ravel(x), np.ravel(y)), bool)
    ok = lambda x, y: (h(np.ravel(x), np.ravel(y)) > low) & ~park(x, y) & free(x, y); L = K.streets(h, area, sep, ok, seed, turn, smooth=smoothness); gaps = K.rows(g, h, L, lib, walls, roofs, seed, where=ok, tall=tall, garden=garden)
    M = np.ones((int((y1 - y0) / cell) + 2, int((x1 - x0) / cell) + 2), bool)
    for l in L: d = np.r_[0, np.cumsum(np.hypot(*np.diff(l, axis=0).T))]; s = np.arange(0, d[-1], cell * .5); M[((np.interp(s, d, l[:, 1]) - y0) / cell + .5).astype(int).clip(0, M.shape[0] - 1), ((np.interp(s, d, l[:, 0]) - x0) / cell + .5).astype(int).clip(0, M.shape[1] - 1)] = False
    D = (nd.distance_transform_edt(M) * cell).astype(np.float32) if len(L) else np.full(M.shape, 99., np.float32); cfg.setdefault('roads', []).append((x0, y0, cell, D)); r = np.random.default_rng(seed + 70); n = int((x1 - x0) * (y1 - y0) / 46 * trees); Q = np.column_stack([r.uniform(x0, x1, n), r.uniform(y0, y1, n)]); z = h(Q[:, 0], Q[:, 1]); d = D[((Q[:, 1] - y0) / cell).astype(int), ((Q[:, 0] - x0) / cell).astype(int)]; u = r.random(n); p = park(Q[:, 0], Q[:, 1]); keep = (z > low - .6) & free(Q[:, 0], Q[:, 1]) & (((d > deep) & (d < deep + 9) & (u < .50)) | (p & (d > 5) & (u < .62)) | (~p & (d >= deep + 9) & (u < .5))) & (np.hypot(Q[:, 0], Q[:, 1]) > 70); Q = np.vstack([Q[keep], gaps]) if len(gaps) else Q[keep]
    kind = r.random(len(Q)); A = K.on(h, Q); s = r.uniform(*size, len(Q)); col = r.integers(len(GREEN), size=len(Q))
    for i, c in enumerate(GREEN): j = (col == i) & (kind < .64); K.trees(g, A[j], s[j], c, 'round', seed + i, fine)
    j = (kind >= .64) & (kind < .76); K.trees(g, A[j], s[j] * 1.25, '#66843f', 'plane', seed + 8, fine); j = (kind >= .76) & (kind < .86); K.trees(g, A[j], s[j] * 1.1, '#4b6b3c', 'pine', seed + 9, fine); j = kind >= .86; K.trees(g, A[j], s[j] * 1.25, '#38553a', 'cypress', seed + 10, fine)
    if cars:
        C = [car(r) for _ in range(8)]; B = [[] for _ in C]
        for l in L:
            T = np.hypot(*np.diff(l, axis=0).T).sum(); s = 5.
            while s < T - 5:
                if r.random() < cars: a, b, tx, ty = (float(e[0]) for e in K._along(l, np.array([s]))); o = 1.9 * r.choice((-1, 1)); q = (a - ty * o, b + tx * o); B[r.integers(8)].append((*q, one(h, *q) + .02, math.atan2(ty, tx) + (r.random() < .5) * math.pi))
                s += r.uniform(5, 10)
        for m, b in zip(C, B):
            if b: b = np.array(b); K.put(g, m, b[:, 0], b[:, 1], b[:, 2], b[:, 3])
    print(f'  quarter {seed}: {len(Q)} trees, {sum(map(len, g.v))} triangles', flush=True); return L


def wood(g, h, area, n, seed=1, where=None, size=(4., 8.), share=.5, scale=1 / 260, col=GREEN):
    """Woods and single trees of a far hill."""
    x0, x1, y0, y1 = area; r = np.random.default_rng(seed); Q = np.column_stack([r.uniform(x0, x1, n), r.uniform(y0, y1, n)]); k = (h(Q[:, 0], Q[:, 1]) > 3) & (fbm(xy(*Q.T), scale, 3, seed=seed) > 1 - share)
    if where is not None: k &= np.asarray(where(Q[:, 0], Q[:, 1]), bool)
    Q = Q[k]; A = K.on(h, Q); i = r.integers(len(col), size=len(Q)); s = r.uniform(*size, len(Q)); [K.trees(g, A[i == j], s[i == j], c, 'round', seed + j, 0) for j, c in enumerate(col)]


def towers(g, h, P, seed=1, glass=.5, walls=('#d9dcdc', '#c9ccd0', '#e4dfd6', '#b9c2c9'), floors=(14, 34), k=1.):
    """High houses of the new town, far behind: P = [(x, y), …]."""
    r = np.random.default_rng(seed); [K.put(g, K.slab_tower(r, int(r.integers(*floors)), r.random() < glass), x, y, one(h, x, y), r.uniform(0, 3.1), walls[r.integers(len(walls))], sx=k, sy=k, sz=k, rnd=r.random()) for x, y in P]


def far_land(g, h, r0, r1, a0, a1, n=90, m=260, col='#74805a'):
    """Land in rings around the eye, coarser with the distance: azimuth a0 … a1, distance r0 … r1."""
    from far import LAND
    R = np.geomspace(r0, r1, n); A = np.radians(np.linspace(a0, a1, m)); R, A = np.meshgrid(R, A, indexing='ij'); X, Y = R * np.sin(A), R * np.cos(A); Z = h(X.ravel(), Y.ravel()).reshape(X.shape); P = np.stack([X, Y, Z], -1).astype(np.float32); a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]; T = np.concatenate([np.stack([a, c, b], 2).reshape(-1, 3, 3), np.stack([a, d, c], 2).reshape(-1, 3, 3)]); g.tri(T[T[..., 2].max(1) > -1.5], col, LAND)


def ships(g, cfg, L, big=1.):
    """Ferries under way: (azimuth, distance, course in degrees, length)."""
    for i, (az, dist, a, l) in enumerate(L): x, y = at(az, dist); a = math.radians(a); K.put(g, K.ferry(l), x, y, 0, a, rnd=.13 + .17 * i); cfg.setdefault('ships', []).append((x, y, a, l))


def boats(g, P, seed=1, kinds=(0, 0, 1, 2, 3), k=1.):
    """Small boats: P = [(x, y, course), …]."""
    r = np.random.default_rng(seed); M = [K.boat(kinds[i % len(kinds)], seed + i) for i in range(10)]; P = np.asarray(P, float); i = r.integers(len(M), size=len(P)); [K.put(g, M[j], P[i == j, 0], P[i == j, 1], 0., P[i == j, 2], sx=k, sy=k, sz=k, rnd=.4) for j in range(len(M)) if (i == j).any()]


def moored(g, line, n, seed=1, off=7., k=1.):
    """Boats that lie side by side along the wall of a harbour (water on the right of the line)."""
    r = np.random.default_rng(seed); L = np.asarray(line, float); T = np.hypot(*np.diff(L, axis=0).T).sum(); s = np.sort(r.uniform(0, T, n)); s = s[np.r_[True, np.diff(s) > 4.2]]; x, y, tx, ty = K._along(L, s); boats(g, np.column_stack([x + ty * off, y - tx * off, np.arctan2(-tx, ty) + r.uniform(-.12, .12, len(s))]), seed, (0, 0, 1, 0, 3), k)


OLD = K.library(K.old_house, 34, 3); FLATS = K.library(K.block, 16, 5); YALI = K.library(K.yali, 8, 7); HALLS = K.library(K.hall, 8, 9)
PASTEL = ['#f2dcc0', '#e9b9a0', '#f1dfae', '#cfe0d4', '#b9d2de', '#efe9dc', '#e2c9d2', '#d9dfb4', '#f0c79a', '#f7f3ea', '#d8cdbb', '#e6ded0', '#c8876c', '#a8bfae']


def balat(g):
    """The inlet below the old quarter: a broad low bridge to the bank with the round tower, on the right the old town with its domes on the ridge, and between the two the strait with the great
    bridge, islands and mountains in the blue."""
    cfg = dict(eye=(0, 0, 84), water='#17607a', haze=(150., 4300., 1.0), blue='#9fc0e6', round=True, fill=1.12)
    near_l = smooth([(5200, -2300), (3300, -1250), (2700, -560), (2150, -330), (1500, -262), (1050, -285), (740, -215), (560, -95), (455, -10), (452, 160), (470, 420), (520, 900), (430, 1500), (300, 2600)]); far_l = smooth([(700, 2800), (860, 1500), (1010, 900), (960, 420), (965, 180), (985, 40), (1120, -70), (1400, -100), (1900, -60), (2600, 60), (3300, 60), (3900, -40), (4300, 300), (5600, 900)][::-1])
    a, b = coast(near_l), coast(far_l)
    def near(x, y):
        d = a(x, y); n = fbm(xy(x, y), 1 / 170, 3, seed=2) - .5; own = np.interp(x, (-1800, -900, -300, 0, 160, 330, 455), (150, 122, 76, 48, 27, 12, 2.7)) + n * 26 * np.clip((450 - x) / 200, .1, 1) + np.clip(y / 500, 0, 1) * 30 * np.clip((620 - x) / 300, 0, 1); hill = 2.7 + 108 * step(d, 8, 230) * (.42 + 1.05 * fbm(xy(x, y), 1 / 520, 3, seed=12)); w = step(x, 420, 800) * step(y, -60, -210); return np.where(d < 0, -4., 2.7 + (own * (1 - w) + hill * w - 2.7) * step(d, 5, 70)).astype(np.float32)
    def far(x, y): d = b(x, y); return np.where(d < 0, -4., 2.7 + (118 * step(d, 12, 420) * (.50 + .95 * fbm(xy(x, y), 1 / 480, 3, seed=8)) + (fbm(xy(x, y), 1 / 150, 3, seed=9) - .5) * 26 * step(d, 40, 200)) * step(d, 5, 60)).astype(np.float32)
    beyond = lambda x, y: (300 * step(np.hypot(x - 6400, y + 1900), 2500, 500) * (.45 + 1.0 * fbm(xy(x, y), 1 / 1300, 4, seed=15)) + 150 * step(np.hypot(x - 11200, y + 900), 1000, 150) + 120 * step(np.hypot(x - 12600, y + 1650), 900, 100) + 90 * step(np.hypot(x - 10400, y + 320), 620, 60) - 6).astype(np.float32); peaks = lambda x, y: (900 * step(np.hypot(x, y), 21000, 30000) * (.25 + .9 * fbm(xy(x, y), 1 / 7000, 5, seed=16)) - 30).astype(np.float32)
    g.land(near, -1700, 2950, -1700, 2100, 12, '#77805a'); g.land(far, 640, 4200, -120, 2600, 16, '#7c865c'); far_land(g, beyond, 3800, 14000, 88, 128, 70, 260, '#77865f'); far_land(g, peaks, 20000, 32000, -130, 230, 20, 700, '#8a95a0')
    X = lambda az, dist: at(az, dist); T1 = X(91.3, 1300); M1 = X(102.6, 1760); M2 = X(106.6, 1330); M3 = X(85.6, 1120); D1 = (330., -62.); see = lambda x, y: (np.degrees(np.arctan2(x, y)) > 44) & (np.degrees(np.arctan2(x, y)) < 128); spare = [(*T1, 26), (*M1, 74), (*M2, 60), (*M3, 24), (*D1, 20), (0, 0, 52)]
    quarter(g, cfg, near, (-70, 452, -620, 560), OLD, PASTEL, sep=33., seed=3, where=lambda x, y: np.hypot(x, y) > 52, spare=spare, cars=.32, green=.36)
    lib = lambda x, y, r: YALI if b(x, y)[0] < 34 and r.random() < .5 else FLATS if r.random() < .10 + .5 * step(np.array([one(far, x, y)]), 60, 110)[0] else OLD
    quarter(g, cfg, far, (950, 2050, -130, 1150), lib, PASTEL, sep=36., seed=7, where=lambda x, y: see(x, y) & (b(x, y) > 16), spare=spare, fine=0, cell=3., green=.34, size=(2.8, 5.2), smoothness=7.); quarter(g, cfg, near, (640, 2450, -900, -215), lambda x, y, r: OLD if r.random() < .8 else FLATS, PASTEL[:6] + PASTEL[9:], sep=36., seed=21, where=lambda x, y: see(x, y) & (a(x, y) > 14) & (np.degrees(np.arctan2(x, y)) < 121), spare=spare, fine=0, cell=3., green=.40, size=(2.8, 5.2), smoothness=7.)
    from far import town
    town(g, far, (2050, 3900, -100, 1500), PASTEL[-6:], 11, 30, tall=(12, 34), roofs=.35, green=.35); town(g, far, (700, 2050, 1150, 2400), PASTEL, 12, 24, tall=(8, 16), green=.4); town(g, near, (-1500, -70, -1500, 1900), PASTEL, 13, 21, tall=(7, 14), green=.4); town(g, near, (-70, 440, 560, 2000), PASTEL, 14, 19, tall=(7, 13), green=.4); town(g, near, (-70, 1500, -1500, -620), PASTEL, 15, 21, tall=(7, 14), green=.4, where=lambda x, y: (~((x > 640) & (y > -900))) * 1.); town(g, beyond, (4500, 6600, -2900, -500), PASTEL[-6:], 16, 60, tall=(14, 40), roofs=.3, green=.6)
    r = np.random.default_rng(5); towers(g, far, [(x, y) for x, y in ((2900, 330), (2980, 420), (3060, 250), (3200, 380), (3260, 520), (2820, 520), (3400, 300), (3480, 470), (3100, 640), (3350, 700), (3000, 780))], 3, .6, k=1.15); towers(g, beyond, [(5300 + r.uniform(-300, 500), -1500 + r.uniform(-500, 300)) for _ in range(9)], 4, .4)
    K.put(g, K.tower(), *T1, one(far, *T1), .3, sx=1.3, sy=1.3, sz=1.3, rnd=.2); K.put(g, K.mosque(seed=1), *M1, one(near, *M1) + 2, 1.9, sx=1.4, sy=1.4, sz=1.4, rnd=.3); K.put(g, K.mosque(towers=2, court=False), *M2, one(near, *M2) + 2, 2.2, rnd=.5); K.put(g, K.small_mosque(), *M3, one(far, *M3), 1.2, sx=1.15, sy=1.15, sz=1.15, rnd=.6); K.put(g, K.small_mosque(), *D1, one(near, *D1), -1.2, rnd=.4)
    p, q = (478., -120.), (968., 96.); L = math.dist(p, q); K.put(g, K.low_bridge(L, 30.), *p, 0, math.atan2(q[1] - p[1], q[0] - p[0]), rnd=.21); K.put(g, K.hanging(1160, 62, 172), 3880, -40, 0, math.atan2(-.80, .60)); K.put(g, K.tv_tower(), *X(98.7, 6100), one(beyond, *X(98.7, 6100)), 0, rnd=.5)
    K.quay_wall(g, near_l[(near_l[:, 0] < 2300) & (near_l[:, 1] < 1500)]); K.quay_wall(g, far_l[(far_l[:, 0] < 2300) & (far_l[:, 1] < 1500)]); moored(g, near_l[(near_l[:, 0] < 1300) & (near_l[:, 1] < 700)], 150, 6); moored(g, far_l[(far_l[:, 0] < 1700) & (far_l[:, 1] < 700)], 120, 7)
    ships(g, cfg, [(98.0, 640, 118, 52), (102.3, 905, -28, 48), (95.6, 1330, 200, 46), (90.2, 700, 60, 44), (97.2, 2300, 15, 60), (84, 640, 75, 42), (71, 760, 250, 46)])
    boats(g, [(*X(az, d), r.uniform(0, 6.3)) for az, d in zip(r.uniform(93, 101.5, 26), r.uniform(760, 2900, 26))], 8, (2, 2, 1, 2, 0), 1.35); boats(g, [(*X(az, d), r.uniform(0, 6.3)) for az, d in zip(r.uniform(55, 104, 26), r.uniform(560, 900, 26))], 9, (0, 1, 3, 0, 2)); x, y = X(95.2, 3300); K.put(g, K.cargo(180, '#8b3a30'), x, y, 0, 1.0)
    return cfg


def fener(g):
    """Further up the inlet in the last sun: a school of red brick on the slope below, the slim bridge on two masts, a golden river, and the ridge of the old town with its domes against the light."""
    cfg = dict(eye=(0, 0, 80), water='#2c5a72', haze=(120., 3500., 1.0), blue='#a78fb2', air='#ffb287', mid=700., deep=4200., tint=(.95, .84, .92), round=True, fill=1.15, gleam=.5, glitter=1.1, rough=.040)
    near_l = smooth([(2300, -2300), (1500, -1250), (980, -760), (640, -470), (500, -250), (436, -60), (428, 160), (450, 480), (480, 900), (420, 1500), (300, 2600)]); far_l = smooth([(640, 2800), (770, 1500), (820, 800), (770, 420), (770, 180), (815, 10), (930, -120), (1180, -245), (1600, -370), (2100, -640), (2700, -1150), (3600, -2300)][::-1])
    a, b = coast(near_l), coast(far_l)
    def near(x, y): d = a(x, y); n = fbm(xy(x, y), 1 / 160, 3, seed=52) - .5; own = np.interp(x, (-1800, -900, -300, 0, 150, 300, 430), (150, 124, 78, 50, 29, 13, 2.7)) + n * 26 * np.clip((430 - x) / 200, .1, 1) + np.clip(y / 420, 0, 1) * 34 * np.clip((600 - x) / 300, 0, 1) + 40 * step(-y, 420, 1100) * step(d, 60, 400); return np.where(d < 0, -4., 2.7 + (own - 2.7) * step(d, 5, 70)).astype(np.float32)
    def far(x, y): d = b(x, y); return np.where(d < 0, -4., 2.7 + (142 * step(d, 12, 430) * (.50 + .95 * fbm(xy(x, y), 1 / 460, 3, seed=58)) + (fbm(xy(x, y), 1 / 150, 3, seed=59) - .5) * 28 * step(d, 40, 200)) * step(d, 5, 60)).astype(np.float32)
    ridge = lambda x, y: (330 * step(np.hypot(x, y), 3300, 5600) * (.30 + 1.0 * fbm(xy(x, y), 1 / 1500, 4, seed=60)) - 10).astype(np.float32); peaks = lambda x, y: (1000 * step(np.hypot(x, y), 21000, 30000) * (.25 + .9 * fbm(xy(x, y), 1 / 7000, 5, seed=62)) - 30).astype(np.float32)
    g.land(near, -1700, 2300, -2100, 2100, 12, '#77805a'); g.land(far, 620, 3700, -2100, 2500, 16, '#7c865c'); far_land(g, ridge, 3500, 8000, -130, 230, 40, 800, '#77805f'); far_land(g, peaks, 20000, 32000, -130, 230, 20, 700, '#8a95a0')
    X = at; M1 = X(96.2, 1240); M2 = X(88.3, 1420); M3 = X(103.0, 1690); T1 = X(91.6, 980); S1 = X(100.2, 338); see = lambda x, y: (np.degrees(np.arctan2(x, y)) > 44) & (np.degrees(np.arctan2(x, y)) < 128); spare = [(*M1, 70), (*M2, 46), (*M3, 56), (*T1, 20), (*S1, 44), (0, 0, 52)]; walls = ['#e7b08c', '#e58f73', '#efcf94', '#b9cfc0', '#a9c4cf', '#efe3d2', '#dbb3bd', '#e9b274', '#f4e9da', '#cfb9a2', '#d9785f', '#e6d3c2', '#8fa9b0']
    quarter(g, cfg, near, (-70, 436, -640, 560), OLD, walls, sep=33., seed=53, where=lambda x, y: np.hypot(x, y) > 52, spare=spare, cars=.32, green=.38)
    lib = lambda x, y, r: YALI if b(x, y)[0] < 34 and r.random() < .35 else HALLS if b(x, y)[0] < 60 and r.random() < .3 else FLATS if r.random() < .10 + .45 * step(np.array([one(far, x, y)]), 75, 130)[0] else OLD
    quarter(g, cfg, far, (760, 2250, -900, 1100), lib, walls, sep=36., seed=57, where=lambda x, y: see(x, y) & (b(x, y) > 16), spare=spare, fine=0, cell=3., green=.36, size=(2.8, 5.2), smoothness=7.)
    from far import town
    town(g, far, (2250, 3300, -1700, 1500), walls[-7:], 61, 30, tall=(12, 32), roofs=.35, green=.4); town(g, far, (640, 2250, 1100, 2400), walls, 62, 24, tall=(8, 16), green=.4); town(g, near, (-1500, -70, -1500, 1900), walls, 63, 21, tall=(7, 14), green=.4); town(g, near, (-70, 430, 560, 2000), walls, 64, 19, tall=(7, 13), green=.4); town(g, near, (-70, 1300, -2000, -640), walls, 65, 21, tall=(7, 14), green=.45); r = np.random.default_rng(55); towers(g, ridge, [X(az, d) for az, d in zip(r.uniform(77, 93, 16), r.uniform(4300, 5300, 16))], 5, .4, k=1.25)
    K.put(g, K.mosque(seed=2), *M1, one(far, *M1) + 2, 1.75, sx=1.35, sy=1.35, sz=1.35, rnd=.3); K.put(g, K.mosque(towers=2, court=False), *M2, one(far, *M2) + 2, 1.3, sx=1.1, sy=1.1, sz=1.1, rnd=.5); K.put(g, K.mosque(towers=2), *M3, one(far, *M3) + 2, 2.1, sx=1.2, sy=1.2, sz=1.2, rnd=.7); K.put(g, K.tower('#c9a98a'), *T1, one(far, *T1), .3, sx=.8, sy=.8, sz=.8, rnd=.2); K.put(g, K.school(), *S1, one(near, *S1) + 1, -math.pi / 2 - .42, rnd=.31)
    p, q = (482., -205.), (850., -50.); L = math.dist(p, q); K.put(g, K.cables(L, 17, 92, 13), *p, 0, math.atan2(q[1] - p[1], q[0] - p[0])); K.quay_wall(g, near_l[(near_l[:, 0] < 1700) & (near_l[:, 1] < 1500)]); K.quay_wall(g, far_l[(far_l[:, 0] < 2500) & (far_l[:, 1] < 1500)]); moored(g, near_l[(near_l[:, 0] < 900) & (near_l[:, 1] < 700)], 130, 56); moored(g, far_l[(far_l[:, 0] < 1900) & (far_l[:, 1] < 700)], 130, 57)
    ships(g, cfg, [(95.2, 610, 118, 48), (104.0, 905, 160, 50), (89.0, 640, 250, 44), (100.6, 1010, -30, 44), (82, 600, 80, 42)]); boats(g, [(*X(az, d), r.uniform(0, 6.3)) for az, d in zip(r.uniform(60, 108, 34), r.uniform(500, 760, 34))], 58, (0, 1, 3, 2, 2), 1.15)
    return cfg
