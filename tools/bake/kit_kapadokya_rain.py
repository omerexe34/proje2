"""Rain on soft rock. Cones and walls are laid out as heights on a fine grid, and then it rains on them: water gathers in channels, the channels cut in, ribs
stay between them (stream power law, solved backwards in time after Braun and Willett; slopes creep a little). The rock of the kit takes its shape from this
land, and its paint takes channels, pale crests, small shadows and dark hollows from it too, much finer than the triangles are.

    L = Land(-1, 9, -1, 9); L.cone(4, 4, 9, 3.6, .5, seed=1, cap=.6); L.rain(2.0); L.finish(sun)
    L.first(...)  how far the rock reaches from an axis        L.pull(P)  the points of the true surface next to points of the simplified one"""
from contextlib import contextmanager
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from noise import fbm, step
import numba as nb


@nb.njit(cache=True)
def _down(h, px, py, base, rec, dis):
    """Each point drains to the lowest of its eight neighbours along the steepest way."""
    n, m = h.shape
    for i in range(n):
        for j in range(m):
            k = i * m + j; rec[k] = k; dis[k] = 1.0
            if base[i, j]: continue
            best = 1e-9; z = h[i, j]
            for a in range(max(0, i - 1), min(n, i + 2)):
                for c in range(max(0, j - 1), min(m, j + 2)):
                    if a == i and c == j: continue
                    d = np.sqrt((px[a, c] - px[i, j]) ** 2 + (py[a, c] - py[i, j]) ** 2); s = (z - h[a, c]) / d
                    if s > best: best = s; rec[k] = a * m + c; dis[k] = d


@nb.njit(cache=True)
def _cut(h, K, area, rec, dis, order, f, m):
    """Area that drains through each point, then the rock wears down from the bottom upwards."""
    n = len(order); A = area.copy()
    for q in range(n - 1, -1, -1):
        i = order[q]
        if rec[i] != i: A[rec[i]] += A[i]
    for q in range(n):
        i = order[q]; r = rec[i]
        if r != i: F = K[i] * f * A[i] ** m / dis[i]; h[i] = (h[i] + F * h[r]) / (1 + F)
    return A


@nb.njit(cache=True)
def _z(h, fx, fy):
    n, m = h.shape
    if fx < 0 or fy < 0 or fx >= m - 1.001 or fy >= n - 1.001: return -99.0
    j = int(fx); i = int(fy); a = fx - j; c = fy - i; return (h[i, j] * (1 - a) + h[i, j + 1] * a) * (1 - c) + (h[i + 1, j] * (1 - a) + h[i + 1, j + 1] * a) * c


@nb.njit(cache=True)
def _first(h, x0, y0, d, ox, oy, dx, dy, z, far, start):
    """Distance from an axis at which the rock ends for the first time, at the height z."""
    o = np.empty(len(z)); s = d * .5
    for q in range(len(z)):
        prev = 1e9; r = start; hit = far[q]
        while r < far[q]:
            v = _z(h, (ox[q] + dx[q] * r - x0) / d, (oy[q] + dy[q] * r - y0) / d)
            if v < z[q]: hit = r if prev > 1e8 else r - s * (z[q] - v) / max(prev - v, 1e-6); break
            prev = v; r += s
        o[q] = max(hit, 0.0)
    return o


@nb.njit(cache=True)
def _sun(h, d, Lx, Ly, Lz, soft, reach):
    """Sunlight on the land: 1 = free, 0 = behind a rib; soft: tangent of half the width of the sun."""
    n, m = h.shape; o = np.ones((n, m), np.float32); L = np.sqrt(Lx * Lx + Ly * Ly); ux, uy, t = Lx / L, Ly / L, Lz / L
    for i in range(n):
        for j in range(m):
            z = h[i, j]; k = 1.0; r = 1.6
            while r * d < reach:
                v = _z(h, j + ux * r, i + uy * r)
                if v < -90: break
                q = (v - z) / (r * d)                                              # height of the rib as seen from here, as a slope
                k = min(k, (t + soft - q) / (2 * soft))
                if k <= 0: k = 0.0; break
                r *= 1.18
            o[i, j] = max(k, 0.0)
    return o


@nb.njit(cache=True)
def _sky(h, d, reach):
    """Share of the sky that the rock around leaves open, for a surface that leans as this one does."""
    n, m = h.shape; o = np.ones((n, m), np.float32); C = np.cos(np.arange(12) * np.pi / 6 + .2); S = np.sin(np.arange(12) * np.pi / 6 + .2)
    for i in range(1, n - 1):
        for j in range(1, m - 1):
            gx = (h[i, j + 1] - h[i, j - 1]) / (2 * d); gy = (h[i + 1, j] - h[i - 1, j]) / (2 * d); g2 = np.sqrt(1 + gx * gx + gy * gy); s = 0.0
            for a in range(12):
                own = gx * C[a] + gy * S[a]; top = own; r = 1.7                  # slope of the surface itself in this direction
                while r * d < reach:
                    v = _z(h, j + C[a] * r, i + S[a] * r)
                    if v < -90: break
                    q = (v - h[i, j]) / (r * d) / (1 + r * d / reach * .6)
                    if q > top: top = q
                    r *= 1.5
                s += (np.arctan(top) - np.arctan(own))
            o[i, j] = np.exp(-s / 12 * 1.9)
    return o


def smax(a, b, k):
    """Union of two bodies whose joint is filled up a little."""
    h = np.clip(.5 + .5 * (a - b) / k, 0, 1); return b * (1 - h) + a * h + k * h * (1 - h)


class Land:
    """A piece of land x0 … x1, y0 … y1 with one point every d metres; floor: where it ends below."""
    def __init__(s, x0, x1, y0, y1, d=.055, floor=-2.4, seed=0):
        s.d, s.x0, s.y0, s.floor, s.seed = d, x0, y0, floor, seed; s._grid(int(round((x1 - x0) / d)) + 1, int(round((y1 - y0) / d)) + 1); s.h = np.full((s.ny, s.nx), float(floor)); s.caps = []; s.calm = []

    def _grid(s, nx, ny):
        s.nx, s.ny = nx, ny; r = np.random.default_rng(s.seed + 5); X, Y = np.meshgrid(s.x0 + np.arange(nx) * s.d, s.y0 + np.arange(ny) * s.d); j = np.zeros((2, ny, nx)); j[:, 1:-1, 1:-1] = r.uniform(-.36, .36, (2, ny - 2, nx - 2)) * s.d; s.px, s.py = X + j[0], Y + j[1]      # off the grid lines: the water finds its way in every direction

    def n(s, f, o=3, sd=0, ridged=False, stretch=None):
        """Noise −.5 … .5 over the land; f: how often per metre."""
        return fbm(np.column_stack([s.px.ravel(), s.py.ravel(), np.zeros(s.px.size)]).astype(np.float32), f, o, .55, s.seed * 31 + sd, ridged=ridged).reshape(s.px.shape) - .5

    def polar(s, x, y, sq=(1, 1), rot=0.0): a = np.radians(rot); dx, dy = s.px - x, s.py - y; u, v = (dx * np.cos(a) + dy * np.sin(a)) / sq[0], (-dx * np.sin(a) + dy * np.cos(a)) / sq[1]; return np.hypot(u, v), np.arctan2(v, u) + a
    def around(s, a, seed, sd, f, o=2): return fbm(np.column_stack([np.cos(a).ravel() * f + sd * 3.7, np.sin(a).ravel() * f, np.full(a.size, seed * 1.31)]).astype(np.float32), 1, o, .5, seed * 7 + sd).reshape(a.shape) - .5
    def add(s, z, k=.35): s.h = smax(s.h, z, k) if k else np.maximum(s.h, z); return s

    def cone(s, x, y, H, R, neck, seed=0, curve=1.10, sq=(1, 1), rot=0.0, lobes=.30, k=.35, cap=None, z0=0.0, low=2.0, facet=0.0):
        """Cone with the radius R at the height z0 and `neck` at H, hollow flanks (curve > 1), uneven outline (lobes); cap: radius kept dry by a slab of basalt; low: slope below z0.
        facet: 0 round … 1 broken into upright faces along the joints of the rock, every storey of beds with faces of its own."""
        r, a = s.polar(x, y, sq, rot); w = 1 + 2.0 * lobes * s.around(a, seed, 1, .9) + 1.4 * lobes * s.around(a, seed, 2, 1.9)
        def form(w): t = (r - neck) / np.maximum(R * w - neck, .2); return t, z0 + (H - z0) * (1 - np.clip(t, 0, 1) ** (1 / curve))
        t, z = form(w)
        if facet:
            q = np.random.default_rng(seed * 7 + 3); at = [z0 - 9]
            while at[-1] < H: at.append((z0 if len(at) == 1 else at[-1]) + float(q.uniform(1.1, 2.6)))
            i = np.searchsorted(np.array(at), z + .28 * s.around(a, seed, 5, 2.2), 'right') - 1; f = np.ones_like(w)
            for j in range(len(at)):
                m = i == j
                if m.any(): n = int(q.integers(5, 8)); g = (np.arange(n) + q.uniform(-.28, .28, n)) / n * 2 * np.pi + q.uniform(0, 6); e = q.uniform(.90, 1.10, n); u = np.min([b / np.maximum(np.cos(a[m] - c), .30) for b, c in zip(e, g)], 0); f[m] = u / 1.06
            t, z = form(w * (1 + facet * (f - 1)))
        s.add(np.where(t > 1, z0 - (t - 1) * (R - neck) * low, z), k)
        if cap: s.caps.append((x, y, cap))
        return s

    def ridge(s, pts, seed=0, curve=1.15, lobes=.35, crest=.22, k=.4, low=2.2, top=.35):
        """Long wall: pts (x, y, height, half its width at z = 0) along its crest, hollow slopes on both sides; crest: how uneven it is."""
        A = np.array(pts, float); best = np.full(s.px.shape, 1e9); H, W = np.zeros(s.px.shape), np.ones(s.px.shape)
        for a, c in zip(A, A[1:]): d = c[:2] - a[:2]; t = np.clip(((s.px - a[0]) * d[0] + (s.py - a[1]) * d[1]) / (d @ d), 0, 1); r = np.hypot(s.px - a[0] - t * d[0], s.py - a[1] - t * d[1]); m = r < best; best = np.where(m, r, best); H = np.where(m, a[2] + (c[2] - a[2]) * t, H); W = np.where(m, a[3] + (c[3] - a[3]) * t, W)
        W = W * (1 + 2 * lobes * s.n(.30, 2, 21 + seed) + 1.2 * lobes * s.n(.75, 2, 22 + seed)); H = H * (1 + 2 * crest * s.n(.28, 2, 23 + seed) + crest * s.n(.8, 2, 24 + seed)); t = (best - top) / np.maximum(W - top, .3); return s.add(np.where(t > 1, -(t - 1) * (W - top) * low, H * (1 - np.clip(t, 0, 1) ** (1 / curve))), k)

    def block(s, x0, x1, y0, y1, z, wall, r=.7, batter=.05, k=.3, lobes=.10, seed=0):
        """Upright body on a rectangle with rounded corners: `wall` metres high above z, on top a flat shoulder (peaks are set on it afterwards)."""
        u, v = np.abs(s.px - (x0 + x1) / 2) - (x1 - x0) / 2 + r, np.abs(s.py - (y0 + y1) / 2) - (y1 - y0) / 2 + r; e = r - np.hypot(np.maximum(u, 0), np.maximum(v, 0)) - np.minimum(np.maximum(u, v), 0) - 2 * lobes * (s.n(.6, 2, 31 + seed) + .5); return s.add(np.where(e > 0, z + wall * np.clip(e / (batter * wall), 0, 1) + .06 * np.clip(e, 0, 1), z + e * 12), k)

    def rain(s, time=2.0, steps=60, creep=.0006, m=.5, hard=.5, rough=.12, wild=.5, guard=3.2, mask=None, seed=0):
        """time: how deep it has cut; creep: larger → rounder ribs, fewer channels; hard: how much the beds differ; rough: unevenness at the start (metres); wild: how much the
        rock differs from place to place; guard: so many cap radii around a cap are cut less (the neck stays stout); mask(x, y, z) → 0 … 1 how much a place gets."""
        from kit_kapadokya_rock import BEDS, bent
        d = s.d; h = s.h + rough * 2 * (s.n(1.4, 3, 11 + seed) + .6 * s.n(5.5, 2, 12 + seed)) + .012 * np.random.default_rng(seed + 9).normal(0, 1, s.h.shape); base = h <= s.floor + .02; base[0] = base[-1] = True; base[:, 0] = base[:, -1] = True; h = np.maximum(h, s.floor); keep = np.zeros(h.shape, bool); dry = np.ones(h.shape)
        for x, y, r in s.caps: q = np.hypot(s.px - x, s.py - y); keep |= q < r; dry = np.minimum(dry, .10 + .90 * step(q, r, r * guard))
        side = (1 + wild * 2 * s.n(.7, 3, 13 + seed)) * dry; area = np.full(h.size, d * d); rec = np.zeros(h.size, np.int64); dis = np.zeros(h.size); P = np.column_stack([s.px.ravel(), s.py.ravel(), h.ravel()]).astype(np.float32); off = (bent(P) - P[:, 2]).reshape(h.shape)
        for it in range(steps):
            q = BEDS.ledge(h + off, .16) if hard else .5; K = side * np.maximum(1 + hard * (1.0 - 2.0 * q), .05); K = K * mask(s.px, s.py, h) if mask else K; K[base | keep] = 0; _down(h, s.px, s.py, base, rec, dis); f = h.ravel().copy(); A = _cut(f, K.ravel(), area, rec, dis, np.argsort(f, kind='stable'), time / steps, m); h = f.reshape(h.shape)
            if creep: g = min(creep * time / steps / (d * d) * 60, .20); L = np.zeros_like(h); L[1:-1, 1:-1] = h[1:-1, :-2] + h[1:-1, 2:] + h[:-2, 1:-1] + h[2:, 1:-1] - 4 * h[1:-1, 1:-1]; h = h + g * L * ~keep * ~base
            pit = (rec == np.arange(h.size)).reshape(h.shape) & ~base & ~keep
            if pit.any(): I, J = np.nonzero(pit); ok = (I > 0) & (J > 0) & (I < s.ny - 1) & (J < s.nx - 1); I, J = I[ok], J[ok]; N = np.stack([h[I + a, J + c] for a in (-1, 0, 1) for c in (-1, 0, 1) if a or c]); h[I, J] = np.maximum(h[I, J], N.min(0) + .002)
        s.h = h; s.A = A.reshape(h.shape); return s

    def finer(s, k=2):
        """The same land with k times as many points along each side."""
        h = zoom(gaussian_filter(s.h, .5), ((s.ny * k - k + 1) / s.ny, (s.nx * k - k + 1) / s.nx), order=1, grid_mode=False, mode='nearest'); s.d /= k; s._grid(h.shape[1], h.shape[0]); s.h = h; return s

    def benches(s, a=.16, soft=.22):
        """Hard beds stand out as worn steps, soft ones lie back, here more and there less; a: metres of height that a bed is pushed up or down (on a slope of 2 that is half as much sideways)."""
        from kit_kapadokya_rock import BEDS, bent
        P = np.column_stack([s.px.ravel(), s.py.ravel(), s.h.ravel()]).astype(np.float32); off = bent(P) - P[:, 2]; z = np.linspace(s.floor - 2, float(s.h.max()) + 3, 4000); q = BEDS.ledge(z, soft) - .4; g = np.abs(np.gradient(s.h, s.d)).max(0); k = step(g, .5, 1.3) * np.clip(.25 + 3.2 * fbm(P * (1, 1, .9), .55, 3, .55, s.seed + 71).reshape(s.h.shape) - 1.0, 0, 1.3); s.h = s.h + a * 2 * np.interp(P[:, 2] + off, z, q).reshape(s.h.shape) * k; return s

    def scree(s, top=.62, seed=0, over=.18, n=1.0, free=()):
        """What has come down lies round the foot: a heap of sand and stones that leans on the rock up to about `top` metres, stones from a hand to half a metre stick out of it. free: (x, y, radius) in
        front of doors nothing lies."""
        from scipy.ndimage import distance_transform_edt
        r = np.random.default_rng(s.seed * 13 + seed + 4); on = s.h > over; out = distance_transform_edt(~on) * s.d; T = top * (1 + 1.5 * s.n(.42, 2, 41 + seed) + .7 * s.n(1.5, 2, 42 + seed)); keep = np.ones(s.h.shape)
        for x, y, q in free: keep = np.minimum(keep, step(np.hypot(s.px - x, s.py - y), q * .75, q * 1.35))
        T = T * keep - .24 * (1 - keep); z = T - .60 * np.minimum(out, 1.5) - 1.5 * np.maximum(out - 1.5, 0) + .07 * s.n(2.6, 3, 43 + seed); peb = np.zeros(s.h.shape); h0 = s.h
        I, J = np.nonzero((z > h0 - .05) & (out < 1.9) & (keep > .5)); m = int(n * len(I) * s.d ** 2 * 5.0)
        for k in (r.choice(len(I), min(m, len(I)), replace=False) if len(I) else ()):
            i, j = I[k], J[k]; e = .055 + .30 * r.random() ** 3.2; w = int(np.ceil(e * 1.3 / s.d)) + 1; a, b, c, d = max(0, i - w), min(s.ny, i + w + 1), max(0, j - w), min(s.nx, j + w + 1); X, Y = s.px[a:b, c:d] - s.px[i, j], s.py[a:b, c:d] - s.py[i, j]; t = r.uniform(0, 6.3); u, v = X * np.cos(t) + Y * np.sin(t), (-X * np.sin(t) + Y * np.cos(t)) * r.uniform(1.1, 1.7); g = np.arange(6) * np.pi / 3 + r.uniform(-.35, .35, 6)
            q = np.max([(u * np.cos(x) + v * np.sin(x)) / (e * f) for x, f in zip(g, r.uniform(.72, 1.05, 6))], 0); lid = (z[i, j] - .25 * e) + e * r.uniform(.75, 1.15) * np.minimum(1.0, (1.12 - q) * 2.6) + (u * r.uniform(-.3, .3) + v * r.uniform(-.3, .3)); hit = (lid > z[a:b, c:d]) & (q < 1.05); z[a:b, c:d] = np.where(hit, lid, z[a:b, c:d]); peb[a:b, c:d] = np.where(hit, .04 + .96 * r.random(), peb[a:b, c:d])
        s.h = np.maximum(h0, z); s.tal = gaussian_filter(np.clip((z - h0) / .10 + .5, 0, 1), .5); s.peb = np.where(z > h0, peb, 0); return s

    def finish(s, sun, form=.10, soft=.05):
        """What the model and its paint need. sun: direction of the light; form: rounding of what becomes triangles (metres)."""
        s.g = gaussian_filter(s.h, .45); s.form = gaussian_filter(s.h, form / s.d); f = np.clip((np.log10(np.maximum(s.A, s.d ** 2)) - np.log10(s.d ** 2) - .6) / 2.6, 0, 1); s.flow = gaussian_filter(f, .6); s.dent = gaussian_filter(s.g, .11 / s.d) - s.g; s.hollow = gaussian_filter(s.g, .45 / s.d) - s.g; s.gx, s.gy = np.gradient(s.g, s.d)[::-1]; s.lit = gaussian_filter(_sun(s.g, s.d, float(sun[0]), float(sun[1]), float(sun[2]), soft, 2.4), .5); s.sky = gaussian_filter(_sky(s.g, s.d, .9), .5); return s

    def weather(s, sun, time=1.6, fine=.35, benches=.16, **kw):
        """Everything in one go: the great channels, twice as many points, the small ones, the beds (edge: how worn their steps are), the scree at the foot (foot: see scree())."""
        foot, edge = kw.pop('foot', None), kw.pop('edge', .22); s.rain(time, **kw); s.finer(2); s.rain(fine, 25, .0002, rough=.03, wild=.3, seed=1, guard=kw.get('guard', 3.2), mask=kw.get('mask')); s.benches(benches, edge) if benches else None; s.scree(**foot) if foot else None; return s.finish(sun)

    def pick(s, name, x, y): i, j = np.clip(np.round((np.asarray(y) - s.y0) / s.d).astype(int), 0, s.ny - 1), np.clip(np.round((np.asarray(x) - s.x0) / s.d).astype(int), 0, s.nx - 1); return getattr(s, name)[i, j]
    def at(s, name, x, y):
        """Value of a field ('g' height, 'form' height without the finest relief, 'flow', 'dent' …) at points or at one place."""
        x, y = np.asarray(x, float), np.asarray(y, float); r = map_coordinates(getattr(s, name), [(np.atleast_1d(y) - s.y0) / s.d, (np.atleast_1d(x) - s.x0) / s.d], order=1, mode='nearest'); return r if x.ndim or y.ndim else float(r[0])
    def first(s, o, e, z, far, start=0.0): return _first(s.form, s.x0, s.y0, s.d, o[:, 0].astype(float), o[:, 1].astype(float), e[:, 0].astype(float), e[:, 1].astype(float), np.asarray(z, float), np.broadcast_to(np.asarray(far, float), len(o)).copy(), float(start))

    def pull(s, P, reach=.30):
        """Points of the true surface next to P (for the simplified one lies a few centimetres before or behind it) → x, y, slopes gx, gy."""
        x, y, z = (P[:, i].astype(float) for i in range(3)); x, y = x.copy(), y.copy()
        for _ in range(4): gx, gy = s.at('gx', x, y), s.at('gy', x, y); F = z - s.at('g', x, y); q = 1 + gx * gx + gy * gy; k = np.clip(F / q, -.12 / np.sqrt(q), .12 / np.sqrt(q)); x += k * gx; y += k * gy; dx, dy = x - P[:, 0], y - P[:, 1]; t = np.minimum(1, reach / np.maximum(np.hypot(dx, dy), 1e-6)); x, y = P[:, 0] + dx * t, P[:, 1] + dy * t
        return x, y, s.at('gx', x, y), s.at('gy', x, y)


@contextmanager
def true_rock(BK, m):
    """While a model is baked: rock that was simplified gets the slopes and the small shadows of the land it was taken from (materials with .land)."""
    lands = {i: x.land for i, x in enumerate(m.mats) if getattr(x, 'land', None) is not None}
    if not lands: yield; return
    T0, L0 = BK.Texels, BK.light; now = {}

    class Fine(T0):
        def __init__(s, d, *a, **k):
            super().__init__(d, *a, **k); s.NF = s.N.copy(); s.lit = np.ones(len(s.P), np.float32); now['q'] = s
            for i, L in lands.items():
                k = np.nonzero(s.mat == i)[0]
                if not len(k): continue
                x, y, gx, gy = L.pull(s.P[k]); q = np.sqrt(1 + gx * gx + gy * gy); n = np.column_stack([-gx / q, -gy / q, 1 / q]); off = np.abs(s.P[k, 2] - L.at('g', x, y)) / q; w = step(off, .22, .08) * step((n * s.N[k]).sum(1), .1, .45); n = s.N[k] * (1 - w)[:, None] + n * w[:, None]; s.NF[k] = (n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)).astype(np.float32); s.lit[k] = 1 - w * (1 - L.at('lit', x, y))

        def bump(s, h, strength=1.0):
            N = s.N; s.N = s.NF
            try: return super().bump(h, strength)
            finally: s.N = N

    def light(sc, look, P, *a, **k):
        r = list(L0(sc, look, P, *a, **k)); q = now.get('q')
        if q is not None and len(P) == len(q.P): r[0] = r[0] * q.lit
        return r
    BK.Texels, BK.light = Fine, light
    try: yield
    finally: BK.Texels, BK.light = T0, L0
