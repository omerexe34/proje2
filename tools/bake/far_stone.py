"""The stone towns and villages in the far world of Mardin and Midyat (far.py): houses of honey coloured stone in rows along the slope, six kinds of them, with arches, domes, terraces and lanes between them;
villages in the plain with streets, gardens and a minaret; fields with tracks. Only these two looks use it. Builder axes: x along the street, y left, z up."""
import math
import numpy as np
from look import lin
from noise import cells, fbm, rand, step

HOUSE, TERRACE = 30, 31      # kinds of their own: a facade (see `shade`) and a flat roof
PIT = (2.4, 3.1); FLOOR = 3.7


def block(g, x, y, z, a, u0, u1, v0, v1, h, col, front=1, side=0, base=5., roof='#cdb992', rnd=0., pit=2.7, t0=0.):
    """A box with facades: u along the front, v into the slope; front, side: how they look (see `shade`)."""
    ca, sa = math.cos(a), math.sin(a); P = lambda u, v, t: (x + u * ca - v * sa, y + u * sa + v * ca, z + t); c = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    for i in range(4):
        p, q = c[i], c[(i + 1) % 4]; L = math.dist(p, q); n = max(1, round(L / pit)); R = (front if i == 0 else side) * 1000 + int(min(49, L / n) * 20) + (rnd + i * .137) % 1 * .98; A, B, C, D = P(*p, t0 - base), P(*q, t0 - base), P(*q, t0 + h), P(*p, t0 + h)
        g.tri([[A, B, C], [A, C, D]], col, HOUSE, R, [[(0, -base, h), (n, -base, h), (n, h, h)], [(0, -base, h), (n, h, h), (0, h, h)]])
    A, B, C, D = (P(*p, t0 + h) for p in c); g.tri([[A, B, C], [A, C, D]], roof, TERRACE, rnd)
    return P


def dome(g, x, y, z, R, col, up=.92, drum=.5):
    g.lathe(x, y, z, [(R * 1.06, 0), (R * 1.06, drum)] + [(R * math.cos(t), drum + R * up * math.sin(t)) for t in np.linspace(0, math.pi / 2, 7)] + [(.12, drum + R * up + .5)], col, 5, 14)


def house(g, r, x, y, z, a, wall, big=1., kind=None):
    """One house of a kind: cube, domed, arcade, stepped, tower, court. → its width"""
    k = kind if kind is not None else r.choice(6, p=(.25, .11, .19, .20, .10, .15)); q = float(r.random()); col = lin(wall) * r.uniform(.86, 1.08); rf = lin('#d2c09c') * r.uniform(.85, 1.1); pit = float(r.uniform(*PIT)); at = lambda u, v: (x + u * math.cos(a) - v * math.sin(a), y + u * math.sin(a) + v * math.cos(a))
    if k == 0:
        w, d, h = r.uniform(7, 11) * big, r.uniform(8, 10), r.uniform(4.2, 7.9); block(g, x, y, z, a, -w / 2, w / 2, 0, d, h, col, 1, 0, 6, rf, q, pit)
        if r.random() < .4: s = r.choice((-1, 1)); block(g, x, y, z, a, s * w * .22 - 1.6, s * w * .22 + 1.6, d * .45, d * .45 + 3, 2.6, col * .97, 6, 0, .2, rf, q, 3., h)
    elif k == 1: w, d, h = r.uniform(8, 10.5) * big, r.uniform(8, 10), r.uniform(4.2, 5.4); block(g, x, y, z, a, -w / 2, w / 2, 0, d, h, col, 1, 0, 6, rf, q, pit); dome(g, *at(0, d * .5), z + h, min(w, d) * r.uniform(.33, .40), lin('#d9c7a2') * r.uniform(.85, 1.05))
    elif k == 2:
        w, d, h = r.uniform(13, 20) * big, r.uniform(8, 10), r.uniform(7.6, 8.8); block(g, x, y, z, a, -w / 2, w / 2, 0, d, h, col, 2, 0, 6, rf, q, 3.4)
        if r.random() < .3: s = r.choice((-1, 1)); dome(g, *at(s * w * .3, d * .5), z + h, 2.3, lin('#d9c7a2') * r.uniform(.85, 1.05))
    elif k == 3:
        w, h0, h1, o = r.uniform(9, 14) * big, r.uniform(3.6, 4.4), r.uniform(7.2, 8.4), r.uniform(4, 5.5); s = r.uniform(.62, 1.) * w / 2; m = r.uniform(-1, 1) * (w / 2 - s); block(g, x, y, z, a, -w / 2, w / 2, 0, o + .2, h0, col, int(r.choice((1, 2))), 0, 6, rf * 1.04, q, 3.); block(g, x, y, z, a, m - s, m + s, o, o + 6.5, h1, col * 1.02, 4, 0, 6, rf, q, 2.5)
    elif k == 4: w, d, h = r.uniform(5.8, 7.6) * big, r.uniform(7, 9), r.uniform(9.8, 12.6); block(g, x, y, z, a, -w / 2, w / 2, 0, d, h, col, 1, 0, 6, rf, q, pit)
    else:
        w, d = r.uniform(14, 19) * big, r.uniform(9.5, 11); s = w * r.uniform(.28, .36); h0, h1, h2 = r.uniform(5.6, 7.8), r.uniform(4, 6.5), r.uniform(6.6, 8.6); block(g, x, y, z, a, -w / 2, -w / 2 + s, 0, d, h0, col, 1, 0, 6, rf, q, pit); block(g, x, y, z, a, w / 2 - s, w / 2, 0, d, h1, col * .97, 1, 0, 6, rf, q, pit); block(g, x, y, z, a, -w / 2 + s, w / 2 - s, d - 4.5, d, h2, col * 1.03, 4, 0, 6, rf, q, 2.5); block(g, x, y, z, a, -w / 2 + s, w / 2 - s, 0, .5, 2.7, col * .95, 3, 0, 6, rf, q, 99.)
    return w


def minaret(g, x, y, z, s, col='#dfc598'): g.lathe(x, y, z, [(3.2 * s, 0), (3 * s, 26 * s), (3.8 * s, 27 * s), (3.8 * s, 29 * s), (2.3 * s, 29.4 * s), (2.2 * s, 40 * s), (2.6 * s, 40.4 * s), (1.6 * s, 47 * s), (0, 50 * s)], col, 4, 18, .2)


def medrese(g, x, y, z, a, col='#dfc598', s=1.):
    """A great old school: a long front with arcades, a tall gate in the middle, two ribbed domes."""
    c = lin(col); at = lambda u, v: (x + u * math.cos(a) - v * math.sin(a), y + u * math.sin(a) + v * math.cos(a)); block(g, x, y, z, a, -19 * s, 19 * s, 0, 17 * s, 9.5 * s, c, 2, 0, 9, '#d2c09c', .31, 3.8); block(g, x, y, z, a, -4.4 * s, 4.4 * s, -1.2, 6 * s, 15.5 * s, c * 1.06, 7, 0, 9, '#d2c09c', .52, 99.)
    for u in (-12.5, 12.5): dome(g, *at(u * s, 8.5 * s), z + 9.5 * s, 4.9 * s, lin('#cbb893'), 1.12, 1.8)


def hill(g, land, X, Y, low, top, pal, seed, rise=6.3, keep=.93, trees='#6d7a45', walls=True):
    """A town on the side of a hill that looks at the rider: rows of houses along the slope from the height `low` to `top`, stair lanes down through them, gardens, and walls below the lowest row."""
    r = np.random.default_rng(seed); xs, ys = np.arange(*X, 2.), np.arange(*Y, 2.); gx, gy = np.meshgrid(xs, ys); Z = land(gx.ravel(), gy.ravel()).reshape(gx.shape); lanes = [(y0 + r.uniform(-14, 14), r.uniform(6, 20), r.uniform(0, 6.3)) for y0 in np.arange(Y[0], Y[1], 62.)]; T, n = [], 0
    def cross(L):
        up = Z >= L; i = up.argmax(1); ok = up.any(1) & (i > 0); return np.where(ok, xs[i], np.nan)
    for k, L0 in enumerate(np.arange(low, top, rise)):
        W = L0 + 3.2 * (fbm(np.column_stack([ys / 85, ys * 0 + k * .13]).astype(np.float32), 1., 2, seed=seed + 1) - .5) * 2; up = Z >= W[:, None]; i = up.argmax(1); x = np.where(up.any(1) & (i > 0), xs[i], np.nan); y = Y[0] + r.uniform(0, 12)
        while y < Y[1] - 22:
            kind = int(r.choice(6, p=(.25, .11, .19, .20, .10, .15))); w = (10, 10, 17, 12, 7.5, 17)[kind]; c = y + w / 2; j = int((c - Y[0]) / 2); y += w * .97 + (r.uniform(.2, 1.4) if r.random() < .5 else 0)
            if j < 5 or j > len(ys) - 6 or not np.isfinite(x[j - 4:j + 5]).all(): continue
            m = (x[j + 4] - x[j - 4]) / 16; a = math.atan2(-1, -m) + r.uniform(-.07, .07); X0 = float(x[j]); L = float(W[j]); den = np.clip((L - low + 9) / 22, .30, 1) * keep
            if any(abs(c - (y0 + A * math.sin(L / 26 + f))) < 2.4 + w * .32 and w < 12 for y0, A, f in lanes): T.append((X0 + 4, c, L, 2.2, .35)); continue
            if fbm(np.array([[X0, c]], np.float32), 1 / 62, 3, seed=seed + 7)[0] > .635 or r.random() > den:
                for _ in range(int(r.integers(2, 5))): T.append((X0 + r.uniform(1, 9), c + r.uniform(-.5, .5) * w, L, r.uniform(1.9, 3.8), 1.))
                if walls and r.random() < .75: block(g, X0, c, L, a, -w * .7, w * .7, -.4, 1.2, r.uniform(.6, 1.6), lin(pal[int(r.integers(len(pal)))]) * .82, 5, 5, 6, '#a98f62', float(r.random()), 6.)
                continue
            house(g, r, X0, c, L, a, pal[int(r.integers(len(pal)))], w / (9, 9.2, 16.5, 11.5, 6.7, 16.5)[kind], kind); n += 1
    T = np.array([t for t in T if r.random() < t[4]]); g.trees(np.column_stack([T[:, 0], T[:, 1], land(T[:, 0], T[:, 1])]), T[:, 3], trees, seed, 1.25); print(n, 'houses on the hill', flush=True)


def slope(g, land, area, pal, seed, pitch=13.5, where=None, trees='#6d7a45'):
    """The part of the town on the rider's own side, seen from above: every house looks down the slope."""
    r = np.random.default_rng(seed); X, Y = np.meshgrid(np.arange(area[0], area[1], pitch), np.arange(area[2], area[3], pitch)); X = X.ravel() + r.uniform(-.13, .13, X.size) * pitch; Y = Y.ravel() + r.uniform(-.13, .13, Y.size) * pitch; Z = land(X, Y); e = 5.; dx, dy = (land(X + e, Y) - land(X - e, Y)), (land(X, Y + e) - land(X, Y - e)); ok = where(X, Y) > 0; park = fbm(np.column_stack([X, Y]).astype(np.float32), 1 / 70, 3, seed=seed + 3) > .62; T = []
    for i in np.nonzero(ok)[0]:
        if park[i] or r.random() < .08: T += [(X[i] + r.uniform(-5, 5), Y[i] + r.uniform(-5, 5), Z[i], r.uniform(1.9, 3.6)) for _ in range(3)]; continue
        kind = int(r.choice(5, p=(.42, .20, .0, .24, .14))); house(g, r, X[i], Y[i], Z[i] - .6, math.atan2(-dx[i], dy[i]) + r.uniform(-.1, .1), pal[int(r.integers(len(pal)))], 1.06, kind)
    if T: T = np.array(T); g.trees(T[:, :3], T[:, 3], trees, seed, 1.2)


# ---------------------------------------------------------------------------------------------------- the plain
def line(P, n=9.):
    """A smooth way through the points, a point every n metres."""
    P = np.array(P, float); t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); s = np.arange(0, t[-1], n); Q = np.column_stack([np.interp(s, t, P[:, 0]), np.interp(s, t, P[:, 1])]); k = np.hanning(9)[1:-1]; k /= k.sum()
    if len(Q) > 9: E = np.pad(Q, ((3, 3), (0, 0)), 'edge'); Q = np.column_stack([np.convolve(E[:, i], k, 'valid') for i in (0, 1)])
    return Q


def village(g, land, cx, cy, R, seed):
    """Houses along a few streets, thinning out into gardens and orchards; a small mosque in the middle. → the streets"""
    r = np.random.default_rng(seed); th = r.uniform(.5, 1.1) * r.choice((-1, 1)); S = []; u = np.array((math.cos(th), math.sin(th))); v = np.array((-u[1], u[0])); c = np.array((cx, cy), float)
    S.append(line([c - u * R * 1.25 + v * R * .12, c - u * R * .5, c, c + u * R * .55 + v * R * .10, c + u * R * 1.3 - v * R * .15], 3.)); S.append(line([c - v * R * 1.1 + u * R * .16, c - v * R * .4, c + u * 4, c + v * R * .6 + u * R * .10, c + v * R * 1.15], 3.))
    for s in (-1, 1): m = c + u * s * R * .52; S.append(line([m - v * R * .72 + u * s * 12, m, m + v * R * .72 - u * s * 10], 3.)); m = c + v * s * R * .48; S.append(line([m - u * R * .66, m + v * 9 * s, m + u * R * .62], 3.))
    A = np.concatenate(S); put = [(cx, cy, 13.)]; T = []; pal = ['#f1e6d0', '#ead9b8', '#f6efe1', '#e6cfa4', '#e0d2bd', '#efe0c8']; tiles = ['#b9593a', '#c46a45', '#a84f38', '#bf7a55']; from scipy.spatial import cKDTree; tree = cKDTree(A)
    def free(x, y, q): return all((x - a) ** 2 + (y - b) ** 2 > (q + d) ** 2 for a, b, d in put)
    for P in S:
        D = np.gradient(P, axis=0); D /= np.linalg.norm(D, axis=1)[:, None] + 1e-9; i = 2
        while i < len(P) - 2:
            size = int(r.choice(4, p=(.40, .34, .16, .10))); w, d, h = ((8, 7, 3.3), (11.5, 8.5, 3.8), (15, 10, 6.6), (22, 9.5, 4.6))[size]; w *= r.uniform(.9, 1.15); i += int((w + r.uniform(2, 9)) / 6 * 1.0) + 1
            if i >= len(P): break
            for s in (-1, 1):
                for row in (0, 1):
                    n = np.array((-D[i, 1], D[i, 0])) * s; q = P[i] + n * (5.2 + d / 2 + row * (d + r.uniform(9, 15))) + D[i] * r.uniform(-2, 2); rho = math.hypot(*(q - c)) / R
                    if r.random() > np.clip(1.32 - rho, .06, .95) * (1 if row == 0 else .62) or tree.query(q)[0] < d / 2 + 2.6 or not free(*q, max(w, d) * .52): continue
                    put.append((q[0], q[1], max(w, d) * .50)); a = math.atan2(-D[i, 1] * s, -D[i, 0] * s) + r.uniform(-.05, .05); z = float(land(q[:1], q[1:])[0]); col = lin(pal[int(r.integers(len(pal)))]) * r.uniform(.88, 1.06)
                    if r.random() < (.42 if size < 3 else .8): g.box(q[0], q[1], z, w, d, h, a, col, lin(tiles[int(r.integers(4))]) * r.uniform(.85, 1.12), .40, HOUSE, 6000 + 60 + float(r.random()) * .9, .5, 1.5)
                    else: block(g, *q, z, a, -w / 2, w / 2, -d / 2, d / 2, h, col, 6, 6, 1.5, lin('#d8c9aa') * r.uniform(.85, 1.1), float(r.random()), 3.2)
                    if r.random() < .7: e = r.uniform(0, 6.3); T.append((q[0] + math.cos(e) * w * .8, q[1] + math.sin(e) * w * .8, r.uniform(1.6, 3.2)))
    z = float(land(np.array([cx]), np.array([cy]))[0]); a = th + .3; block(g, cx, cy, z, a, -7.5, 7.5, -7.5, 7.5, 7.4, lin('#efe2c6'), 6, 6, 1., '#d8c9aa', .4, 3.6); dome(g, cx, cy, z + 7.4, 6.2, lin('#a9aaa2'), .9, 1.4); minaret(g, cx + 11.5 * math.cos(a), cy + 11.5 * math.sin(a), z, .66, '#efe2c6')
    for _ in range(int(R * .30)):                                                  # orchards round it, fewer and fewer further out
        e = r.uniform(0, 6.3); q = c + np.array((math.cos(e), math.sin(e))) * R * (.80 + .85 * r.random() ** 1.7); n0, n1, b = r.integers(2, 6), r.integers(2, 5), r.uniform(0, 3.1); s = r.uniform(6, 8.5)
        for i in range(n0):
            for j in range(n1):
                p = q + s * np.array((i * math.cos(b) - j * math.sin(b), i * math.sin(b) + j * math.cos(b)))
                if r.random() < .82 and free(*p, 1.5) and tree.query(p)[0] > 4: T.append((*p, r.uniform(1.5, 2.5)))
    T = np.array(T); g.trees(np.column_stack([T[:, :2], land(T[:, 0], T[:, 1])]), T[:, 2], '#647a3d', seed + 9, 1.15)
    q = c + (u * .75 + v * .55) * R; P = line([q, q + u * R * .30 + v * R * .12, q + u * R * .62], 8.); g.trees(np.column_stack([P, land(P[:, 0], P[:, 1])]), np.full(len(P), 1.7), '#5c7440', seed + 10, 3.4)      # (poplars along a ditch)
    return S


def grid(S, x0, x1, y0, y1, cell):
    """The ways as a net of distances, for far.lanes_at."""
    from scipy.spatial import cKDTree
    X, Y = np.arange(x0, x1 + cell, cell), np.arange(y0, y1 + cell, cell); gx, gy = np.meshgrid(X, Y); return x0, y0, cell, cKDTree(np.concatenate(S)).query(np.column_stack([gx.ravel(), gy.ravel()]))[0].reshape(gx.shape).astype(np.float32)


def fields(places, roads, tracks):
    """The ground of the plain: a patchwork of fields, some with furrows, dusty tracks between them, bare earth and streets where the villages stand."""
    import far
    pal = ['#cdb274', '#bd9f60', '#939e58', '#ae9063', '#828f50', '#d6c087', '#a1865c', '#bcab6c', '#c8a86e']
    def ground(P, c, N, px):
        low = np.clip((14 - P[:, 2]) / 5, 0, 1)[:, None]; an = .5; X = P[:, 0] * math.cos(an) - P[:, 1] * math.sin(an); Y = P[:, 0] * math.sin(an) + P[:, 1] * math.cos(an); d1, e1, id1, _ = cells(np.column_stack([X / 1.7, Y]).astype(np.float32), 105, .75, 5); C = np.stack([lin(q) for q in pal]); b = (id1 * 8.99).astype(int); t = id1 * 37 % 3.14; row = np.sin((X * np.cos(t) + Y * np.sin(t)) * 2 * math.pi / 7.) * np.clip(1.6 - px / 2.6, 0, 1) * ((id1 * 91) % 1 > .45)
        f = C[b] * (.84 + .32 * fbm(P[:, :2], 1 / 14, 3, seed=6)[:, None]) * (1 + .09 * row)[:, None] * (1 - .30 * np.clip(1 - e1 / 3.2, 0, 1))[:, None]
        for x, y, R in places: q = np.hypot(P[:, 0] - x, P[:, 1] - y) / R; m = np.clip((1.28 - q + .5 * (fbm(P[:, :2], 1 / 45, 3, seed=11) - .5)) / .42, 0, 1)[:, None]; f = f * (1 - m) + (lin('#c9ae80') * (.78 + .5 * fbm(P[:, :2], 1 / 9, 3, seed=12))[:, None]) * m
        w = np.clip((np.maximum(px * .8, 3.0) - far.lanes_at(dict(roads=roads), P)) / np.maximum(px * .6, 1.), 0, 1)[:, None]; f = f * (1 - .85 * w) + lin('#e2d3b2') * .85 * w; w = np.clip((np.maximum(px * .6, 4.2) - far.lanes_at(dict(roads=tracks), P)) / np.maximum(px * .7, 2.2), 0, 1)[:, None] * .7; f = f * (1 - w) + lin('#dfcca4') * w
        return c * (1 - low) + f * low
    return ground


# ---------------------------------------------------------------------------------------------------- the valley of Midyat
LEVEL = 5.2          # height of one terrace on the slopes


def plots(P):
    """Small fields of the valley: distance to the border (m), a random number per field, direction and phase of its rows (m across them)."""
    an = .35; P = np.asarray(P, np.float32); w = 26 * np.column_stack([fbm(P[:, :2], 1 / 170, 2, seed=81), fbm(P[:, :2], 1 / 170, 2, seed=82)]) - 13; x, y = P[:, 0] + w[:, 0], P[:, 1] + w[:, 1]; X, Y = x * math.cos(an) - y * math.sin(an), x * math.sin(an) + y * math.cos(an); _, e, i, _ = cells(np.column_stack([X / 1.45, Y]).astype(np.float32), 58, .62, 83); t = i * 37 % 1 * .5 + (i * 71 % 1 > .5) * 1.57; return e, i, X * np.cos(t) + Y * np.sin(t), Y * np.cos(t) - X * np.sin(t)


def kind_of(i): return np.searchsorted((.30, .52, .74), i * 53 % 1)          # 0 olives, 1 vines, 2 ploughed or stubble, 3 green or fallow


def grove(g, land, P, size, col, seed=1, lobes=3):
    """Trees that are near enough to show it: a trunk, and on it a crown of a few round lobes with light and shade between; the ground below stays free."""
    if not len(P): return
    r = np.random.default_rng(seed); s = np.asarray(size, float); n = len(s); P = np.column_stack([P[:, 0], P[:, 1], land(P[:, 0], P[:, 1])]); tone = lin(col)[None] * r.uniform(.72, 1.25, (n, 1))
    for k in range(lobes):
        a = r.uniform(0, 6.3, n) + k * 2.1; d = s * r.uniform(.30, .48, n) * (k > 0 or lobes < 2); q = s * r.uniform(.56, .72, n) * (1.08 if k == 0 else 1.); g.trees(P + np.column_stack([np.cos(a) * d, np.sin(a) * d, s * (.52 + .26 * (k == 0) + .12 * r.random(n))]), q, col, seed + k, .88)
    b = .085 * s + .05; h = s * .95; a = np.arange(4) * math.pi / 2; C = np.stack([np.column_stack([P[:, 0] + b * math.cos(t), P[:, 1] + b * math.sin(t), P[:, 2] - .4]) for t in a], 1); D = C + np.stack([h * 0, h * 0, h], 1)[:, None]
    for i in range(4): j = (i + 1) % 4; g.tri(np.concatenate([np.stack([C[:, i], C[:, j], D[:, j]], 1), np.stack([C[:, i], D[:, j], D[:, i]], 1)]), '#6a5846', 8)
    del tone


def orchards(g, land, X, Y, seed, free=None):
    """Olives in rows on the fields of that kind, single trees and bushes along the walls."""
    r = np.random.default_rng(seed); s = 8.2; gx, gy = np.meshgrid(np.arange(*X, s * .5), np.arange(*Y, s * .5)); Q = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32); z = land(Q[:, 0], Q[:, 1]); e, i, u, v = plots(Q); ok = (kind_of(i) == 0) & (e > 4.2) & (z < 62)
    # the point of the row lattice next to each sample, once
    ku, kv = np.round(u / s), np.round(v / s); near = np.hypot(u - ku * s, v - kv * s); key = np.column_stack([np.round(i * 1e4), ku, kv]).astype(np.int64)[ok]; o = np.argsort(near[ok]); _, first = np.unique(key[o], axis=0, return_index=True); T = Q[ok][o][first]; T = T[r.random(len(T)) < .93]; W = Q[(e < 1.6) & (z < 70)]; W = W[(r.random(len(W)) < .055) & (fbm(W, 1 / 60, 2, seed=84) > .44)]
    if free: T, W = T[free(T)], W[free(W)]
    grove(g, land, T + r.normal(0, .35, T.shape), r.uniform(2.3, 3.1, len(T)), '#7f8a5c', seed); grove(g, land, W, r.uniform(1.7, 3.6, len(W)), '#66753f', seed + 5, 2); print(len(T), 'olive trees,', len(W), 'along the walls', flush=True)


def vale(land, roads):
    """The ground there: small fields between dry stone walls, some with vines in rows, some ploughed; higher up terraces, each held by a wall that follows the slope as one clean line; a white road."""
    import far
    pal = [lin(q) for q in ('#b89a68', '#a98a5a', '#d2b67a', '#8f9c54', '#a8a765', '#c4a56c', '#96a05a', '#d8c084')]

    def ground(P, c, N, px):
        e, i, u, v = plots(P); z = land(P[:, 0], P[:, 1]); up = step(z, 15, 21) * (1 - step(z, 118, 140)) * step(fbm(P[:, :2], 1 / 210, 2, seed=76), .36, .44); fine = lambda m: np.clip(1.7 - px / m, 0, 1); k = kind_of(i); n1, n2 = fbm(P[:, :2], 1 / 11, 3, seed=6), fbm(P[:, :2], 1 / 2.4, 3, seed=12); b = (i * 997 % 1 * 1.99).astype(int); C = np.stack(pal)[np.array([[0, 5], [1, 0], [2, 7], [3, 6]])[k, b]]
        row = np.cos(u * 2 * math.pi / 2.7); vine = np.clip((row - .05) * 2.6, 0, 1) * (.72 + .5 * n2) * fine(1.1); vine = np.where(k == 1, np.where(px > 1.8, .42, vine), 0)[:, None]; plough = np.where(k == 2, .10 * np.cos(u * 2 * math.pi / 3.6) * fine(1.5), 0); f = C * (.80 + .26 * n1 + .16 * n2)[:, None] * (1 + plough)[:, None]; f = f * (1 - vine) + lin('#66803a') * (.8 + .5 * n2)[:, None] * vine
        # a dry wall round every field: its sunny crown, the shadow at its foot
        w = np.maximum(.75, px * .62); f = f * (1 - .42 * np.clip(1 - np.abs(e - 2.0 * w) / (1.3 * w), 0, 1) * np.clip(1.6 / w, .3, 1))[:, None]; m = (np.clip((w - e) / (.5 * w), 0, 1) * np.clip(1.5 / w, .35, 1))[:, None]; f = f * (1 - m) + lin('#ddcba4') * (.74 + .5 * n2)[:, None] * m
        # terraces: the wall takes the last part of each step
        t = (z / LEVEL) % 1; g_ = np.maximum(np.sqrt(np.maximum(1 - N[:, 2] ** 2, 1e-4)) / np.maximum(N[:, 2], .2), .05) * px * 1.6 / LEVEL; a = np.clip(.17, g_ * .8, .5); wall = np.clip((t - (1 - a)) / np.maximum(g_ * .5, .02), 0, 1) * np.clip(.34 / np.maximum(g_, .02), 0, 1); foot = np.clip(1 - t / np.maximum(.16, g_ * .6), 0, 1) * np.clip(.4 / np.maximum(g_, .02), 0, 1); q = np.cos(z * 2 * math.pi / 2.1) * fine(1.0) * .10; s = np.where((i * 53 % 1 < .62)[:, None], lin('#8f9a56') * .55 + lin('#b39a66') * .45, lin('#c2a872')) * (.78 + .3 * n1 + .2 * n2 + q)[:, None]; s = s * (1 - .45 * foot)[:, None]; s = s * (1 - wall[:, None]) + lin('#e0cda6') * (.70 + .55 * n2)[:, None] * wall[:, None]
        wild = c * (.92 + .2 * n1)[:, None]; wild = wild * (1 - .5 * step(n2, .56, .70))[:, None] + lin('#d6c7a4') * .5 * step(n2, .56, .70)[:, None]; low = (1 - step(z, 13, 19))[:, None]; h = up[:, None]; out = f * low + (s * h + wild * (1 - h)) * (1 - low)
        d = far.lanes_at(dict(roads=roads), P); rw = np.maximum(px * .55, 2.3); edge = np.clip(1 - np.abs(d - rw * 1.5) / (rw * .6), 0, 1)[:, None] * .22; out = out * (1 - edge); r = np.clip((rw - d) / np.maximum(px * .5, .6), 0, 1)[:, None] * .9; return out * (1 - r) + lin('#eadcbc') * (.86 + .25 * n2)[:, None] * r
    return ground


def valley(g, land):
    """What stands in it: olive groves, trees along walls, farms, a road from the lower town over the plain up to the other town. → the look of the ground"""
    r = np.random.default_rng(85); W = [[(330, -30), (400, -40), (470, -10), (540, -45), (610, -30), (690, 20), (760, 10), (830, 60), (900, 50)], [(540, -45), (560, -150), (620, -260), (700, -330), (800, -470), (930, -620), (1100, -760)], [(470, -10), (520, 90), (600, 190), (640, 330), (720, 470)], [(620, -260), (520, -400), (500, -560), (560, -760)]]; S = [line(w, 3.) for w in W]; roads = [grid(S, 300, 1200, -900, 600, 3.)]
    pal = ['#efe0c2', '#e6cfa4', '#ead9b8']; F = [(588, -262, 2.2, 1), (650, -302, 2.4, 3), (505, -70, 2.9, 1), (668, -12, 3.0, 2), (566, 168, 3.4, 1), (540, -418, 1.2, 3), (770, -455, 2.2, 1), (480, -585, 1.6, 1), (735, 38, 2.8, 3), (640, 250, 3.3, 0)]
    for k, (x, y, a, kind) in enumerate(F):
        a = -math.pi / 2 + (a - 2.4) * .5; house(g, r, x, y, float(land(np.array([x]), np.array([y]))[0]), a, pal[k % 3], 1., kind); block(g, x + 14 * math.cos(a), y + 14 * math.sin(a), float(land(np.array([x]), np.array([y]))[0]), a, -3.5, 3.5, 1, 6, 3., lin(pal[k % 3]) * .9, 1, 0, 3, '#cdb992', float(r.random())); q = r.uniform(-1, 1, (7, 2)) * (17, 17) + (x, y); q = q[np.hypot(q[:, 0] - x, q[:, 1] - y) > 11]; grove(g, land, q, r.uniform(2.6, 4.2, len(q)), '#5f7a3c', 90 + k)
    A = np.array([f[:2] for f in F]); free = lambda Q: (lanes(roads, Q) > 4.5) & (((Q[:, None] - A[None]) ** 2).sum(2).min(1) > 15 ** 2); orchards(g, land, (380, 1120), (-1000, 620), 86, free)
    B = line([(452, 420), (470, 250), (440, 120), (452, 0), (440, -140), (468, -300), (445, -470), (470, -700)], 7.); B = B + r.normal(0, 1.8, B.shape); B = B[r.random(len(B)) < .72]; B = B[free(B)]; grove(g, land, B, r.uniform(2.2, 4.4, len(B)), '#6d8a45', 120, 2)      # (willows and poplars along the dry brook)
    return vale(land, roads)


def lanes(roads, Q):
    import far
    return far.lanes_at(dict(roads=roads), np.asarray(Q, np.float32))


# ---------------------------------------------------------------------------------------------------- how the stone looks
def shade(c, q, r, n, px, P):
    """Facades. c: colour of the stone, q: (bays from the left edge, height above the foot, height of the wall), r: style × 1000 + width of a bay × 20 + a random number.
    Styles: 0 back and sides, 1 windows, 2 arcade below and windows above, 3 wall with a gate, 4 gallery of small arches, 5 terrace wall, 6 village house, 7 great gate."""
    st = np.floor(r / 1000).astype(int); pit = (np.floor(r) % 1000) / 20; rr = r % 1; b, v, H = q[:, 0], q[:, 1], q[:, 2]; ib = np.floor(b); du = np.abs(b - ib - .5) * pit; fl = np.floor(np.maximum(v, 0) / FLOOR); fv = v - fl * FLOOR; last = fl >= np.floor(H / FLOOR + .2) - 1; no = rand((ib + 50).astype(int), (fl + 9).astype(int), (rr * 9999).astype(int)); f = np.clip(1.8 - px / 1.0, 0, 1)
    arch = lambda half, foot, spring, over=1.25: (du < half) & (fv > foot) & ((fv < spring) | ((du / half) ** 2 + (np.maximum(fv - spring, 0) / (half * over)) ** 2 < 1)) & (v > 0) & (v < H - .5)
    up = fl > 0; win = arch(.62, .95, 2.25); hole = np.zeros(len(c), bool); s = st == 0; hole |= s & win & (no < .22); s = st == 1; hole |= s & win & (no < np.where(up | (H < 5), .74, .24)); hole |= s & ~up & arch(.95, 0, 1.9) & (no > .86); s = st == 2; hole |= s & ~up & arch(np.maximum(pit * .36, .5), .0, 2.0, 1.2); hole |= s & up & win & (no < .82); s = st == 3; mid = np.abs(b - .5) * pit; hole |= s & (mid < 1.25) & (v > 0) & (v < 2.2); s = st == 4; hole |= s & last & arch(np.maximum(pit * .33, .5), .7, 1.9, 1.2); hole |= s & ~last & win & (no < .4); s = st == 6; hole |= s & (du < .55) & (fv > .9) & (fv < 2.1) & (v > 0) & (no < .62); hole |= s & ~up & (du < .55) & (v > 0) & (v < 2.1) & (no > .86); s = st == 7; hole |= s & (mid < 2.5) & (v > 0) & ((v < 8.2) | ((mid / 2.5) ** 2 + ((v - 8.2) / 3.4) ** 2 < 1))
    z = c * (.80 + .40 * n) * (1 - .20 * step(fbm(P, 1 / 4.5, 3, seed=13), .50, .74))[:, None]; line_ = (st != 5) & (st != 6) & (v > 0) & (((fv < .30) & up) | (v > H - .45)); z = z * np.where(line_, 1.13, 1.)[:, None]; under = (st != 5) & (v > H - .95) & (v <= H - .45); z = z * np.where(under, .78, 1.)[:, None]; foot = v < .1; z = z * np.where(foot | (st == 5), .80 + .22 * fbm(P, 1 / 1.3, 2, seed=14), 1.)[:, None]
    dark = lin('#5a4634')[None] * (.55 + .9 * no)[:, None]; door = hole & (no > .86); dark = np.where(door[:, None], np.stack([lin(a) for a in ('#4f6f86', '#6c7a4e', '#7b4a34')])[(rr * 97 % 1 * 2.99).astype(int)], dark); k = np.where(hole, .35 + .65 * f, 0)[:, None]; return z * (1 - k) + dark * k
