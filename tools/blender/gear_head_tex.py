"""Textures of the headgear kit: vector painter for the recolourable masks, the small bolt mark, shared tileable sheets.
Everything is drawn by code (numpy + PIL), nothing is loaded from files."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi

RAD = math.pi / 180


def srgb(v):
    v = np.clip(np.asarray(v, float), 0, 1)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


BOLT = np.array([(-.62, .95), (.38, .95), (.10, .22), (.66, .22), (-.42, -.95), (-.12, -.12), (-.66, -.12)])          # the only mark: a steep line down a stair


# ------------------------------------------------------------------------------------------------------------------ painter
class Paint:
    """Mask atlas: channels R, G, B (colour 1, 2, 3; later channels win), rough, metal and height, drawn with 4x supersampling.
    tf maps design coordinates to atlas pixels."""
    def __init__(self, size=1024, ss=4, rough=0.3, metal=0.0):
        self.size, self.ss = size, ss; n = size * ss
        self.ch = {k: Image.new('L', (n, n), 0) for k in 'RGB'}; self.ch['rough'] = Image.new('L', (n, n), int(rough * 255)); self.ch['metal'] = Image.new('L', (n, n), int(metal * 255))
        self.h = np.zeros((size, size), np.float32); self.clip = None; self.weave = None

    def poly(self, chan, pts, val=255, tf=None):
        p = np.asarray(pts, float); p = tf(p) if tf else p
        ImageDraw.Draw(self.ch[chan]).polygon([tuple(x) for x in (p * self.ss)], fill=int(val if val > 1 or isinstance(val, int) else val * 255))

    def stroke(self, chan, pts, width, val=255, tf=None, closed=False):
        """Line of constant width (design units are pixels after tf)."""
        p = np.asarray(pts, float); p = tf(p) if tf else p; q = p * self.ss
        if closed: q = np.vstack([q, q[:2]])
        ImageDraw.Draw(self.ch[chan]).line([tuple(x) for x in q], fill=int(val), width=max(1, int(round(width * self.ss))), joint='curve')

    def field(self, chan, arr, box=None):
        """Blends an array (0..1, full atlas size or supersampled) by maximum."""
        n = self.size * self.ss; im = Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8))
        if im.size != (n, n): im = im.resize((n, n), Image.BICUBIC)
        self.ch[chan] = Image.fromarray(np.maximum(np.asarray(self.ch[chan]), np.asarray(im)))

    def mark(self, chan, c, size, ang=0.0, tf=None, squash=1.0, under=0, half=False, over=''):
        """Stepped bolt, centre c, half height `size`. over: channel of a higher colour that the mark is knocked out of."""
        fill, cut = [BOLT], []
        if half: fill, cut = ([np.c_[np.maximum(p[:, 0], 0), p[:, 1]] for p in ps if p[:, 0].max() > 1e-6] for ps in (fill, cut))
        a = ang * RAD; R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); f = lambda p: (np.asarray(p) * [squash, 1] * size) @ R.T + np.asarray(c, float)
        for ch, ink, gap in [(chan, 255, under)] + [(o, 0, 255) for o in over]:
            for p in fill: self.poly(ch, f(p), ink, tf)
            for p in cut: self.poly(ch, f(p), gap, tf)

    def cut(self, chan, other):
        """chan &= not other."""
        a, b = np.asarray(self.ch[chan], np.int16), np.asarray(self.ch[other], np.int16); self.ch[chan] = Image.fromarray(np.clip(a - b, 0, 255).astype(np.uint8))

    def down(self, k, soft=0.0):
        im = self.ch[k].filter(ImageFilter.GaussianBlur(soft * self.ss)) if soft else self.ch[k]
        return np.asarray(im.resize((self.size, self.size), Image.BOX), np.float32) / 255

    def mask(self):
        """Colour mask (half a texel of blur: edges stay straight when magnified); with visible weave as RGBA, alpha = 1 - share of the bright tows (headgear.js)."""
        m = np.stack([self.down(k, 0.5) for k in 'RGB'], -1); return m if self.weave is None else np.concatenate([m, 1 - .6 * self.weave[..., None]], -1)

    def carbon(self, mask, tow=6, depth=.07, gloss=(.16, .30)):
        """Bare 2x2 twill under clear coat inside mask (atlas array 0..1): every tow is shaded across its width, warp and weft differ in tone and gloss."""
        self.twill(mask, tow, depth, gloss); n = self.size; y, x = np.mgrid[0:n, 0:n] + 0.5; u, v = x / tow, y / tow; i, j = np.floor(u).astype(int), np.floor(v).astype(int); warp = ((i + j) % 4) < 2; t = np.where(warp, u - i - .5, v - j - .5); f = np.where(warp, ((v + i) % 4) / 2, (((u + j) % 4) - 2) / 2)
        a = np.where(warp, .55 + .45 * np.sin(np.pi * np.clip(f, 0, 1)), .16 * np.sin(np.pi * np.clip(f, 0, 1))) * (1 - np.abs(2 * t) ** 4 * .8); a = np.round(a * 12) / 12; self.weave = np.maximum(0 if self.weave is None else self.weave, (a * np.clip(mask, 0, 1)).astype(np.float32))

    def twill(self, mask, tow, depth=0.09, gloss=(0.20, 0.34), seed=3):
        """Clear-coated 2x2 carbon twill inside mask (atlas array 0..1): tow width in px, relief in mm, gloss of warp and weft. Works on every paint colour."""
        n = self.size; y, x = np.mgrid[0:n, 0:n] + 0.5; u, v = x / tow, y / tow; i, j = np.floor(u).astype(int), np.floor(v).astype(int); warp = ((i + j) % 4) < 2
        t = np.where(warp, u - i - .5, v - j - .5); f = np.where(warp, ((v + i) % 4) / 2, (((u + j) % 4) - 2) / 2); fib = np.random.default_rng(seed).normal(size=(n, n)); fib = np.where(warp, ndi.gaussian_filter1d(fib, 5, axis=0), ndi.gaussian_filter1d(fib, 5, axis=1)); fib /= fib.std()
        bulge = 1 - np.abs(2 * t) ** 2.2; m = np.clip(mask, 0, 1); self.h += (m * depth * bulge * (0.7 + 0.3 * np.sin(np.pi * np.clip(f, 0, 1)))).astype(np.float32)
        r = np.asarray(self.ch['rough'].resize((n, n), Image.BOX), np.float32) / 255; r = r + (np.where(warp, *gloss) + 0.02 * fib - r) * m; self.ch['rough'] = Image.fromarray(np.clip(r * 255, 0, 255).astype(np.uint8)).resize((n * self.ss, n * self.ss), Image.NEAREST); self.occ = 1 - m * 0.30 * np.abs(2 * t) ** 3

    def orm(self, ao=None):
        r = self.down('rough'); o = np.ones_like(r) if ao is None else ao; return np.stack([o * getattr(self, 'occ', 1.0), r, self.down('metal')], -1)

    def normal(self, mm_per_px, strength=1.0):
        return normal_map(self.h, mm_per_px, strength, wrap=False)


def hexdist(a, b, p):
    """Distance to the walls of a honeycomb (0 on a wall, p / 2 in the middle of a cell); p = cell width across flats."""
    r = np.array([1.0, math.sqrt(3)]) * p; h = r / 2; q = np.stack([a, b], -1); u = (q % r) - h; v = ((q - h) % r) - h; g = np.where((np.sum(u * u, -1) < np.sum(v * v, -1))[..., None], u, v); g = np.abs(g)
    return p / 2 - np.maximum(g[..., 0], g[..., 0] * 0.5 + g[..., 1] * math.sqrt(3) / 2)


def preview_colours(mask, cols):
    """The mask as the engine would colour it (for checking atlases)."""
    c = [np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]) for h in cols]; o = np.broadcast_to(c[0], mask.shape).copy()
    for i in range(3): o = o + (c[i + 1] - o) * mask[..., i:i + 1]
    return o


def normal_map(h, mm_per_px, strength=1.0, wrap=True):
    """Height field in mm -> tangent-space normal map (OpenGL / glTF convention)."""
    m = 'wrap' if wrap else 'edge'; p = np.pad(h, 1, mode=m); gx = (p[1:-1, 2:] - p[1:-1, :-2]) / (2 * mm_per_px); gy = (p[2:, 1:-1] - p[:-2, 1:-1]) / (2 * mm_per_px)
    n = np.stack([-gx * strength, gy * strength, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def noise(shape, sigma, seed, wrap='wrap'):
    n = ndi.gaussian_filter(np.random.default_rng(seed).normal(size=shape), sigma, mode=wrap); return n / n.std()


def cells(w, h, pitch, seed, jitter=0.45):
    """Tileable jittered-hexagon Voronoi: distance to the border (px) and cell id. w, h, pitch in px."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed); nx = max(2, int(round(w / pitch))); ny = max(2, int(round(h / (pitch * 0.866) / 2)) * 2); P = []
    for j in range(ny):
        for i in range(nx): P.append(((i + 0.5 * (j % 2) + 0.25 + rng.uniform(-1, 1) * jitter * .5) * w / nx, (j + 0.5 + rng.uniform(-1, 1) * jitter * .5) * h / ny))
    P = np.array(P); n = len(P); Q = np.concatenate([P + [a * w, b * h] for a in (-1, 0, 1) for b in (-1, 0, 1)]); ids = np.tile(np.arange(n), 9)
    y, x = np.mgrid[0:h, 0:w]; d, k = cKDTree(Q).query(np.stack([x.ravel() + .5, y.ravel() + .5], 1), k=2)
    a, b = Q[k[:, 0]], Q[k[:, 1]]; m = (a + b) / 2; nrm = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True); q = np.stack([x.ravel() + .5, y.ravel() + .5], 1)
    return np.sum((m - q) * nrm, 1).reshape(h, w), ids[k[:, 0]].reshape(h, w)


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# ------------------------------------------------------------------------------------------------------------ shared sheets
def black_sheet(n=1024):
    """Trim sheet of all black / metal / soft small parts, 100 x 200 mm: colour, normal, ORM (see gear_head_parts.SHEET)."""
    k = n / 100.0; m = 2 * n; H = np.zeros((m, n)); col = np.zeros((m, n, 3)); ro = np.zeros((m, n)); me = np.zeros((m, n)); ao = np.ones((m, n)); y, x = np.mgrid[0:m, 0:n]; X, Y = (x + .5) / k, (y + .5) / k
    row = lambda a, b: (slice(int(round(a * k)), int(round(b * k))), slice(None))
    g = lambda v: np.array([v, v * 1.01, v * 1.04]) / 255
    # fine VDI-like grain
    r = row(0, 20); d, _ = cells(n, r[0].stop - r[0].start, 0.55 * k, 3, 0.9); H[r] = 0.030 * np.clip(d / (0.2 * k), 0, 1); col[r] = g(38); ro[r] = 0.50 + 0.05 * noise(H[r].shape, 5, 1) * 0.3
    r = row(20, 30); col[r] = g(27); ro[r] = 0.62; H[r] = 0.004 * noise(H[r].shape, 2.2, 2)
    # hexagonal vent mesh, about 4.2 mm pitch with domed struts, deep dark holes behind
    r = row(30, 66); d, _ = cells(n, r[0].stop - r[0].start, 4.17 * k, 5, 0.0); s = d / k; strut = 1 - sm(0.42, 0.62, s)
    H[r] = np.where(s < 0.55, 0.9 * np.sqrt(np.clip(1 - (s / 0.62) ** 2, 0, 1)), 0) ; col[r] = (g(7)[None, None] + (g(62) - g(7)) * strut[..., None]); ro[r] = 0.95 - 0.5 * strut; ao[r] = 0.2 + 0.8 * strut
    # woven webbing: chevron twill, 20 mm wide with rolled edges
    r = row(66, 86); yy = Y[r] - 66; xx = X[r]; edge = np.minimum(yy, 20 - yy); tw = (xx + np.abs(yy - 10) * 0.9) / (100 / 64.0); f = np.abs((tw % 1) - 0.5) * 2
    rib = np.sqrt(np.clip(1 - f ** 2.0, 0, 1)); yarn = 0.5 + 0.5 * np.cos(2 * np.pi * yy / 1.25); w = rib * (0.72 + 0.28 * yarn)
    H[r] = 0.28 * w * sm(0, 1.0, edge) + 0.25 * np.exp(-((edge - 1.2) / 0.6) ** 2); col[r] = g(24)[None, None] + (g(58) - g(24)) * (w ** 1.5)[..., None]; ro[r] = 0.86; ao[r] = 0.55 + 0.45 * w
    st = (np.abs(yy - 3.0) < 0.35) | (np.abs(yy - 17.0) < 0.35); on = ((xx / 2.5) % 1) < 0.66; col[r] = np.where((st & on)[..., None], g(150), col[r]); H[r] = np.where(st & on, H[r] + 0.12, H[r])
    # brushed steel
    r = row(86, 94); b = ndi.gaussian_filter1d(np.random.default_rng(9).normal(size=(r[0].stop - r[0].start, n)), 26, axis=1, mode='wrap'); b /= b.std(); col[r] = (g(182)[None, None] * (1 + 0.02 * b[..., None])); me[r] = 1; ro[r] = 0.30 + 0.02 * b; H[r] = 0.0006 * b
    r = row(94, 100); col[r] = g(11); ro[r] = 0.96
    # triple foam of the goggles: firm dark layer, lighter soft layer, fleece that lies on the skin
    r = row(100, 125); yy = Y[r] - 100; sh = yy.shape; d, _ = cells(n, sh[0], 1.0 * k, 21, 0.8); d2, _ = cells(n, sh[0], 0.55 * k, 22, 0.9); a, b = np.clip(d / k / 0.30, 0, 1), np.clip(d2 / k / 0.18, 0, 1); pore = np.maximum(a ** 1.5, 0.55 * b ** 1.5); fz = noise(sh, (1.6, .8), 5); l2, l3 = sm(8.0, 8.4, yy), sm(16.6, 17.0, yy); groove = np.exp(-((yy - 8.2) / .5) ** 2) + np.exp(-((yy - 16.8) / .5) ** 2)
    v = (46 - 22 * pore) * (1 - l2) + (104 - 46 * pore) * l2 * (1 - l3) + (38 + 5 * fz) * l3; col[r] = v[..., None] * np.array([1, 1.0, 1.02]) / 255 * (1 - .5 * groove[..., None]); H[r] = (-0.16 * pore * (1 - l3) + .05 * fz * l3) - .5 * groove; ro[r] = .95; ao[r] = (1 - .5 * pore * (1 - l3)) * (1 - .6 * groove)
    # moulded EPS: fused beads
    r = row(125, 137); d, _ = cells(n, r[0].stop - r[0].start, 2.6 * k, 31, .75); s = np.clip(d / k / .8, 0, 1); H[r] = .16 * np.sqrt(np.clip(1 - (1 - s) ** 2, 0, 1)); col[r] = (g(58)[None, None] * (.72 + .28 * s[..., None])); ro[r] = .72; ao[r] = .7 + .3 * s
    r = row(137, 138); col[r] = g(58)
    # padding: quilted sandwich mesh with a stitched diamond every 20 mm
    r = row(138, 198); xx, yy = X[r], Y[r] - 138; sh = xx.shape; q1, q2 = np.abs(((xx + yy) / 20) % 1 - .5) * 20 / 2 ** .5, np.abs(((xx - yy) / 20) % 1 - .5) * 20 / 2 ** .5; q1, q2 = 7.07 - q1, 7.07 - q2; e = np.minimum(q1, q2); puff = ndi.gaussian_filter(1 - np.exp(-(e / 2.8) ** 1.2), 5, mode='wrap'); d, _ = cells(n, sh[0], 1.35 * k, 11, 0.0); hole = sm(0.30, 0.50, d / k); sew = np.exp(-(e / .45) ** 2); along = np.where(q1 < q2, xx - yy, xx + yy); th = sew * ((along / 2.8 % 1) < .62)
    H[r] = 1.8 * puff - .16 * hole * puff + .10 * th + .02 * noise(sh, .9, 4); v = 66 + 14 * puff - 34 * hole * puff + 3 * noise(sh, 1.2, 7); v = v * (1 - .45 * sew) + 74 * th; col[r] = np.stack([v, v * 1.02, v * 1.07], -1) / 255; ro[r] = .92; ao[r] = (.62 + .38 * puff) * (1 - .4 * hole * puff)
    r = row(198, 200); col[r] = g(62); ro[r] = .92
    return np.clip(col, 0, 1), normal_map(H, 1 / k), np.stack([ao, np.clip(ro, 0, 1), me], -1)


def carbon_sheet(n=256):
    """2x2 twill, 16 x 16 mm tile (8 tows of 2 mm)."""
    k = n / 16.0; y, x = np.mgrid[0:n, 0:n]; u, v = (x + .5) / k / 2, (y + .5) / k / 2; i, j = np.floor(u).astype(int), np.floor(v).astype(int); warp = ((i + j) % 4) < 2
    fu, fv = u - i, v - j; cu, cv = fu - .5, fv - .5; t = np.where(warp, cu, cv); H = 0.16 * (1 - (2 * np.abs(t)) ** 2.2)
    fib = ndi.gaussian_filter1d(np.random.default_rng(2).normal(size=(n, n)), 7, axis=0, mode='wrap'); fib2 = ndi.gaussian_filter1d(np.random.default_rng(3).normal(size=(n, n)), 7, axis=1, mode='wrap'); fb = np.where(warp, fib / fib.std(), fib2 / fib2.std())
    c = np.where(warp, 47, 30) + 3.0 * fb - 14 * (2 * np.abs(t)) ** 4; col = np.stack([c, c * 1.02, c * 1.06], -1) / 255
    return col, normal_map(ndi.gaussian_filter(H, 0.8, mode='wrap'), 1 / k), np.stack([np.ones_like(H), 0.42 + 0.05 * warp, 0 * H], -1)
