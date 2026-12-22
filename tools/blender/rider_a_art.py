"""Rider generator A, part 13: kit graphics. Own block letterforms (drawn here as strokes, no font files), a mountain-goat
mark, and the paint masks. Masks are functions of garment coordinates, so prints follow the cloth wherever it folds.

A design returns four coverage layers applied in order: base c0, then c1 (red), c2 (green), c3 (blue).
"""
import math
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

# ---- letterforms: strokes on a grid 7 units high; (points, closed). Corners are mitred, ends are cut square -----------------------
W_ = 1.62                                                        # stroke weight
G = {
    'D': (4.6, [([(.8, .8), (.8, 6.2), (2.9, 6.2), (3.8, 5.3), (3.8, 1.7), (2.9, .8)], True)]),
    'I': (1.6, [([(.8, 0), (.8, 7)], False)]),
    'İ': (1.6, [([(.8, 0), (.8, 7)], False), ([(.8, 7.75), (.8, 9.1)], False)]),
    'K': (4.7, [([(.8, 0), (.8, 7)], False), ([(4.35, 7), (2.05, 3.9), (.8, 3.05)], False), ([(1.95, 3.7), (4.45, 0)], False)]),
    'N': (4.8, [([(.8, 0), (.8, 7)], False), ([(4.0, 0), (4.0, 7)], False), ([(.8, 6.6), (4.0, .4)], False)]),
    'Ş': (4.5, [([(4.3, 6.2), (1.7, 6.2), (.8, 5.4), (.8, 4.4), (1.6, 3.6), (2.9, 3.4), (3.7, 2.7), (3.7, 1.6), (2.8, .8), (.2, .8)], False), ([(2.25, .2), (2.25, -.8), (1.5, -1.6)], False)]),
    'S': (4.5, [([(4.3, 6.2), (1.7, 6.2), (.8, 5.4), (.8, 4.4), (1.6, 3.6), (2.9, 3.4), (3.7, 2.7), (3.7, 1.6), (2.8, .8), (.2, .8)], False)]),
    'E': (4.0, [([(4.0, .8), (.8, .8), (.8, 6.2), (4.0, 6.2)], False), ([(.8, 3.5), (3.6, 3.5)], False)]),
    'F': (3.9, [([(3.9, 6.2), (.8, 6.2), (.8, 0)], False), ([(.8, 3.4), (3.4, 3.4)], False)]),
    'B': (4.6, [([(.8, .8), (.8, 6.2), (2.8, 6.2), (3.6, 5.5), (3.6, 4.3), (2.9, 3.6), (.8, 3.6)], False), ([(2.8, 3.6), (3.8, 2.8), (3.8, 1.6), (2.9, .8), (.8, .8)], False)]),
    'Z': (4.4, [([(.2, 6.2), (3.9, 6.2), (.5, .8), (4.3, .8)], False)]),
    'Ğ': (4.6, [([(3.7, 5.2), (3.7, 5.5), (2.9, 6.2), (1.7, 6.2), (.8, 5.3), (.8, 1.7), (1.7, .8), (3.8, .8), (3.8, 3.4), (2.4, 3.4)], False), ([(1.2, 8.7), (1.7, 7.9), (2.7, 7.9), (3.2, 8.7)], False)]),
    'Ç': (4.4, [([(3.6, 4.9), (3.6, 5.6), (3.0, 6.2), (1.7, 6.2), (.8, 5.3), (.8, 1.7), (1.7, .8), (3.0, .8), (3.6, 1.4), (3.6, 2.1)], False), ([(2.5, .2), (2.5, -.8), (1.75, -1.6)], False)]),
    'A': (4.9, [([(.55, 0), (2.05, 6.3), (2.85, 6.3), (4.35, 0)], False), ([(1.1, 1.75), (3.8, 1.75)], False)]),
    'U': (4.6, [([(.8, 7), (.8, 1.7), (1.7, .8), (2.9, .8), (3.8, 1.7), (3.8, 7)], False)]),
    'R': (4.6, [([(.8, 0), (.8, 6.2), (2.9, 6.2), (3.8, 5.4), (3.8, 3.9), (2.9, 3.1), (.8, 3.1)], False), ([(2.2, 3.0), (4.0, 0)], False)]),
    'T': (4.4, [([(0, 6.2), (4.4, 6.2)], False), ([(2.2, 6.2), (2.2, 0)], False)]),
    'L': (3.9, [([(.8, 7), (.8, .8), (3.9, .8)], False)]),
    'M': (5.8, [([(.8, 0), (.8, 6.4), (2.9, 2.6), (5.0, 6.4), (5.0, 0)], False)]),
    '0': (4.6, [([(.8, 1.7), (.8, 5.3), (1.7, 6.2), (2.9, 6.2), (3.8, 5.3), (3.8, 1.7), (2.9, .8), (1.7, .8)], True)]),
    '1': (2.6, [([(0, 5.6), (1.8, 6.6), (1.8, 0)], False)]),
    '2': (4.5, [([(.3, 6.2), (2.9, 6.2), (3.7, 5.4), (3.7, 4.2), (.9, 1.5), (.9, .8), (4.4, .8)], False)]),
    '3': (4.4, [([(.3, 6.2), (2.8, 6.2), (3.6, 5.5), (3.6, 4.3), (2.9, 3.6), (1.4, 3.6)], False), ([(2.8, 3.6), (3.7, 2.8), (3.7, 1.6), (2.8, .8), (.2, .8)], False)]),
    '4': (4.8, [([(2.6, 7), (.7, 2.2), (4.8, 2.2)], False), ([(3.6, 4.4), (3.6, 0)], False)]),
    '5': (4.4, [([(4.1, 6.2), (.9, 6.2), (.9, 3.9), (2.9, 3.9), (3.7, 3.1), (3.7, 1.7), (2.8, .8), (.2, .8)], False)]),
    '6': (4.6, [([(4.0, 6.2), (1.7, 6.2), (.8, 5.3), (.8, 1.7), (1.7, .8), (2.9, .8), (3.8, 1.7), (3.8, 2.9), (2.9, 3.7), (.8, 3.7)], False)]),
    '7': (4.4, [([(0, 6.2), (3.7, 6.2), (3.7, 5.4), (1.6, 0)], False)]),
    '8': (4.6, [([(1.7, 3.6), (.9, 4.4), (.9, 5.4), (1.7, 6.2), (2.9, 6.2), (3.7, 5.4), (3.7, 4.4), (2.9, 3.6), (3.8, 2.7), (3.8, 1.7), (2.9, .8), (1.7, .8), (.8, 1.7), (.8, 2.7)], True), ([(1.7, 3.6), (2.9, 3.6)], False)]),
    '9': (4.6, [([(.6, .8), (2.9, .8), (3.8, 1.7), (3.8, 5.3), (2.9, 6.2), (1.7, 6.2), (.8, 5.3), (.8, 4.1), (1.7, 3.3), (3.8, 3.3)], False)]),
}


def _quads(pts, closed, w):
    P = np.array(pts, float); n = len(P); out = []; m = n if closed else n - 1; D = [(P[(i + 1) % n] - P[i]) / np.linalg.norm(P[(i + 1) % n] - P[i]) for i in range(m)]
    def ext(a, b): c = np.clip(a @ b, -.95, 1); return w / 2 * math.sqrt((1 - c) / (1 + c))
    for i in range(m):
        e0 = ext(D[i - 1], D[i]) if (closed or i > 0) else 0; e1 = ext(D[i], D[(i + 1) % m]) if (closed or i < m - 1) else 0; d = D[i]; q = np.array([-d[1], d[0]]) * w / 2; a, b = P[i] - d * e0, P[(i + 1) % n] + d * e1; out.append([a + q, b + q, b - q, a - q])
    return out


def _clip(p, y, sg):
    """Cuts a polygon at a horizontal line, keeping the side sg * (py - y) >= 0."""
    o = []
    for a, b in zip(p, list(p[1:]) + [p[0]]):
        ia, ib = sg * (a[1] - y) >= 0, sg * (b[1] - y) >= 0
        if ia: o.append(a)
        if ia != ib: t = (y - a[1]) / (b[1] - a[1]); o.append(np.array([a[0] + (b[0] - a[0]) * t, y]))
    return o


class Stamp:
    """A shape in its own coordinates (height 1 = cap height, x from 0 to .width) that can be sampled as a signed distance."""
    def __init__(self, polys, box, res=300, holes=()):
        x0, y0, x1, y1 = box; pad = .35; self.o = (x0 - pad, y0 - pad); W, H = int((x1 - x0 + 2 * pad) * res), int((y1 - y0 + 2 * pad) * res); im = Image.new('L', (W, H), 0); d = ImageDraw.Draw(im)
        for col, S in ((255, polys), (0, holes)):
            for p in S: d.polygon([((x - self.o[0]) * res, (y - self.o[1]) * res) for x, y in p], fill=col)
        a = np.asarray(im) > 127; self.d = gaussian_filter((distance_transform_edt(~a) - distance_transform_edt(a)) / res, 1.5).astype(np.float32); self.res = res; self.width, self.height = x1 - x0, y1 - y0

    def sdf(self, x, y):
        X, Y = (np.asarray(x) - self.o[0]) * self.res - .5, (np.asarray(y) - self.o[1]) * self.res - .5; out = np.full(np.shape(X), 1.0, np.float32); m = (X > 0) & (Y > 0) & (X < self.d.shape[1] - 1) & (Y < self.d.shape[0] - 1)
        out[m] = map_coordinates(self.d, [Y[m], X[m]], order=1); return out


@lru_cache(None)
def text(s, slant=.22, gap=.95, weight=W_, space=2.6):
    x = 0; polys = []
    for c in s:
        if c == ' ': x += space; continue
        w, strokes = G[c]
        for pts, cl in strokes:
            ys = [p_[1] for p_ in pts]; keep = min(ys) >= 0 and max(ys) <= 7
            for q in _quads(pts, cl, weight):
                q = _clip(_clip(q, 0, 1), 7, -1) if keep else q
                if len(q) > 2: polys.append([((px + x + slant * py) / 7, py / 7) for px, py in q])
        x += w + gap
    return Stamp(polys, (0, -.25, (x - gap) / 7, 1.32))


@lru_cache(None)
def goat():
    """The Keçi mark: a goat's head seen from the front, drawn from two swept-back horns, ears and a long face."""
    def horn(m):
        a = np.linspace(0, 1, 26); cx, cy = .16, .50; ang = np.radians(118 - 215 * a); R = .30 + .17 * a; ox, oy = cx + .16 + R * np.cos(ang), cy + .16 + R * np.sin(ang) * .98; w = .105 * (1 - a) ** .75 + .004
        C = np.stack([.055 + .60 * a ** .85 - .16 * a ** 3, .52 + .62 * np.sin(np.pi * .72 * a) - .46 * a ** 2.2], 1); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); N = np.stack([-T[:, 1], T[:, 0]], 1); P = np.vstack([C + N * w[:, None], (C - N * w[:, None])[::-1]]); return [(m * x, y) for x, y in P]
    face = [(-.155, .50), (.155, .50), (.185, .36), (.125, .10), (.075, -.09), (.0, -.13), (-.075, -.09), (-.125, .10), (-.185, .36)]
    ear = lambda m: [(m * .17, .44), (m * .44, .38), (m * .33, .27), (m * .185, .34)]
    beard = [(-.05, -.12), (.05, -.12), (.0, -.33)]
    eye = lambda m: [(m * .055, .27), (m * .135, .33), (m * .115, .24)]
    return Stamp([horn(1), horn(-1), face, ear(1), ear(-1), beard], (-.7, -.35, .7, 1.2), 300, [eye(1), eye(-1)])


def cov(d, aa): return np.clip(.5 - d / aa, 0, 1)                 # signed distance (negative inside) → coverage, aa = width of the soft edge
def band(x, a, b, aa): return np.clip((x - a) / aa + .5, 0, 1) * np.clip((b - x) / aa + .5, 0, 1)


class Layers:
    """Ordered paint: colour index per layer, later layers cover earlier ones."""
    def __init__(self, n): self.w = np.zeros((n, 4), np.float32); self.w[:, 0] = 1
    def put(self, c, a): a = np.asarray(a, np.float32); self.w *= (1 - a)[:, None]; self.w[:, c] += a; return self
    def mask(self):
        """RGB for paint.js, which mixes c0→c1 by R, then →c2 by G, then →c3 by B. NaN = covered by a later layer, so any value will do."""
        w = self.w; b = np.clip(w[:, 3], 0, 1); k = 1 - b; g = np.where(k > .02, w[:, 2] / np.maximum(k, .02), np.nan); q = w[:, 0] + w[:, 1]; r = np.where(q > .02, w[:, 1] / np.maximum(q, .02), np.nan); return np.clip(np.stack([r, g, b], 1), 0, 1)
