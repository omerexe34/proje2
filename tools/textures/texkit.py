"""texkit: numpy toolkit for the seamless PBR texture set (see build.py for how to run the generators).

Conventions
* A `Canvas` is an n×n grid of samples over size×size metres. Array row 0 is the TOP of the image; `x` grows to the
  right (= texture U), `y` grows upwards (= texture V). Everything wraps around in both directions.
* Heights are metres, colours are linear RGB float32, `rough` is 0..1 *relative to LIB[name].rough* (the engine multiplies).
* `finish()` turns (height, colour, rough, optional normal / ao) into <name>_{c,n,r}.webp.
"""
import math, os, time
import numpy as np
from scipy import fft as sfft, ndimage as ndi
from scipy.spatial import cKDTree
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.environ.get('TEX_OUT', os.path.join(ROOT, 'assets', 'textures'))         # TEX_OUT=<dir>: write drafts somewhere else
SCRATCH = os.environ.get('TEX_SCRATCH', '/tmp/claude-0/s/937855865124/scratchpad/textures')
WORKERS = int(os.environ.get('TEX_THREADS', '2'))
F = np.float32

# Tile sizes in metres and base roughness: must match LIB in src/render/materials.js
LIB = dict(soil=(2.0, 1.0), forestfloor=(2.5, 1.0), grass=(2.5, 1.0), tuffsoil=(3.0, 1.0), tuffrock=(4.0, 1.0), rock=(4.0, .95),
           gravel=(2.5, 1.0), snow=(3.0, .75), ice=(3.0, .25), cobble=(2.0, .85), stonewall=(2.0, .95), planks=(2.0, .85),
           bark=(1.0, 1.0), rooftile=(2.0, .85), plaster=(2.0, .95), metal=(1.0, .45))

# WebP quality of the colour, normal and AO/roughness/height maps, and a low-pass (sigma in pixels) for the normals; chosen so that
# the whole set stays under 9 MB. Grain at the size of one pixel only costs bytes (WebP halves the chroma anyway) and shimmers in motion.
Q = dict(default=(85, 85, 80, .45), soil=(84, 85, 80, .50), stonewall=(84, 82, 80, .50), bark=(85, 84, 80, .50), gravel=(83, 83, 80, .50),
         forestfloor=(82, 86, 80, .35), grass=(82, 86, 80, .35), snow=(90, 91, 88, .30), ice=(88, 90, 86, .30), metal=(90, 92, 88, .25),
         plaster=(88, 84, 86, .45), rooftile=(85, 84, 80, .45), cobble=(85, 87, 80, .40), planks=(89, 89, 84, .35), tuffrock=(85, 85, 90, .45))


# ---------------------------------------------------------------- small maths
def lin(c):
    """'#rrggbb' or sRGB array 0..1 -> linear RGB float32."""
    if isinstance(c, str):
        c = c.lstrip('#'); c = [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = np.asarray(c, F)
    return np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4).astype(F)


def srgb(c):
    c = np.clip(np.asarray(c, F), 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055).astype(F)


def sat(x): return np.clip(x, 0, 1)
def smooth(a, b, x):
    """smoothstep, also for a > b (falling edge)."""
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mix(a, b, t):
    t = np.asarray(t, F)
    if np.ndim(a) == 3 or np.ndim(b) == 3 or np.shape(a) == (3,) or np.shape(b) == (3,):
        if t.ndim == 2: t = t[..., None]
    return a + (b - a) * t
def lum(c): return c[..., 0] * .2126 + c[..., 1] * .7152 + c[..., 2] * .0722
def norm01(x, lo=0.5, hi=99.5):
    a, b = np.percentile(x[::4, ::4], [lo, hi]); return np.clip((x - a) / max(b - a, 1e-9), 0, 1).astype(F)
def ustd(x): return ((x - x.mean()) / (x.std() + 1e-9)).astype(F)
def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)
def smax(a, b, k): return -smin(-a, -b, k)
def ramp(x, stops):
    """Colour ramp in linear space: stops = [(pos, '#rrggbb' | rgb), ...]."""
    p = [s[0] for s in stops]; c = np.array([lin(s[1]) if isinstance(s[1], str) else s[1] for s in stops], F)
    return np.stack([np.interp(x, p, c[:, i]) for i in range(3)], -1).astype(F)


# ---------------------------------------------------------------- canvas and noise
class Canvas:
    def __init__(s, n, size, seed=1):
        s.n, s.size, s.seed, s.px = n, float(size), seed, size / n
        c = (np.arange(n, dtype=F) + .5) / n
        s.u = np.repeat(c[None, :], n, 0); s.v = np.repeat((1 - c)[:, None], n, 1)
        s._k = 0

    @property
    def x(s): return s.u * s.size
    @property
    def y(s): return s.v * s.size

    def sd(s, seed=None):
        if seed is None: s._k += 1; seed = 1000 + s._k
        return s.seed * 7919 + seed

    # -- noise. Frequencies are in cycles per tile; all results have about unit standard deviation unless noted.
    def spectral(s, seed, slope=2.2, lo=2, hi=1e9, ax=1.0, ay=1.0, rot=0.0):
        """Periodic Gaussian noise with amplitude ~ k^(-slope/2) for lo <= k <= hi. ax, ay > 1 stretch the features along x / y."""
        n = s.n; rng = np.random.default_rng(s.sd(seed)); M = 1024; m = min(n, M)          # same noise at every resolution, up to 512 cycles
        kx = sfft.rfftfreq(m, 1 / m).astype(F)[None, :]; ky = (-sfft.fftfreq(m, 1 / m)).astype(F)[:, None]
        c, d = math.cos(rot), math.sin(rot)
        k = np.hypot((kx * c + ky * d) * ax, (-kx * d + ky * c) * ay)
        with np.errstate(divide='ignore'): a = np.where(k > 0, k ** (-slope / 2), 0)
        a *= 1 / (1 + (lo / np.maximum(k, lo * 1e-2)) ** 8) / (1 + np.minimum(k / hi, 1e2) ** 8)
        g = (rng.standard_normal((M, M // 2 + 1)) + 1j * rng.standard_normal((M, M // 2 + 1))).astype(np.complex64)
        r = np.r_[0:m // 2, M - m // 2:M]; S = a * g[r][:, :m // 2 + 1]; S[m // 2] = 0; S[:, -1] = 0
        if n > m: Z = np.zeros((n, n // 2 + 1), np.complex64); Z[:m // 2, :m // 2 + 1] = S[:m // 2]; Z[-(m // 2):, :m // 2 + 1] = S[m // 2:]; S = Z
        out = sfft.irfft2(S, s=(n, n), workers=WORKERS)
        return ustd(out)

    def waves(s, seed, wl, angle=0.0, spread=.22, bw=.14):
        """Natural ripples with forks: phase (rad) and envelope (mean 1) of narrow-band noise with wavelength wl (m).
        angle: direction the waves travel in, 0 = along x (crests vertical); spread (rad) and bw (relative) loosen the pattern."""
        M = 512; rng = np.random.default_rng(s.sd(seed)); k = np.fft.fftfreq(M, 1 / M); kx, ky = np.meshgrid(k, -k); r = np.hypot(kx, ky); k0 = s.size / wl
        th = np.angle(np.exp(1j * (np.arctan2(ky, kx) - angle))); a = np.exp(-((r - k0) / (k0 * bw)) ** 2 / 2 - (th / spread) ** 2 / 2)
        S = a * (rng.standard_normal((M, M)) + 1j * rng.standard_normal((M, M))); n = s.n; Z = np.zeros((n, n), complex); h = min(M, n) // 2
        Z[:h, :h], Z[:h, -h:], Z[-h:, :h], Z[-h:, -h:] = S[:h, :h], S[:h, -h:], S[-h:, :h], S[-h:, -h:]
        z = sfft.ifft2(Z, workers=WORKERS); e = np.abs(z); return np.angle(z).astype(F), (e / e.mean()).astype(F)

    def band(s, seed, wl, width=1.6, **kw):
        """Noise with features of about `wl` metres (band-limited)."""
        k = s.size / wl; return s.spectral(seed, 0.5, k / width, k * width, **kw)

    def perlin(s, fx, fy, seed, u=None, v=None):
        """Periodic gradient noise (about -0.7..0.7), optional warped coordinates u, v in tile units."""
        rng = np.random.default_rng(s.sd(seed)); a = rng.random((fy, fx)) * 2 * np.pi
        gx, gy = np.cos(a).astype(F), np.sin(a).astype(F); o = rng.random(2)
        x = ((s.u if u is None else u) + F(o[0])) * fx; y = ((s.v if v is None else v) + F(o[1])) * fy
        x0 = np.floor(x); y0 = np.floor(y); xf = x - x0; yf = y - y0
        ix = x0.astype(np.int32) % fx; iy = y0.astype(np.int32) % fy; ix1 = (ix + 1) % fx; iy1 = (iy + 1) % fy
        w = lambda t: t * t * t * (t * (t * 6 - 15) + 10)
        a00 = gx[iy, ix] * xf + gy[iy, ix] * yf; a10 = gx[iy, ix1] * (xf - 1) + gy[iy, ix1] * yf
        a01 = gx[iy1, ix] * xf + gy[iy1, ix] * (yf - 1); a11 = gx[iy1, ix1] * (xf - 1) + gy[iy1, ix1] * (yf - 1)
        p, q = w(xf), w(yf); a = a00 + (a10 - a00) * p; b = a01 + (a11 - a01) * p
        return (a + (b - a) * q).astype(F)

    def fbm(s, f, octaves, seed, gain=.5, u=None, v=None, ridged=False, fy=None):
        out = 0; amp = 1; tot = 0
        for i in range(octaves):
            p = s.perlin(f << i, (fy or f) << i, seed * 31 + i, u, v)
            if ridged: p = 1 - np.abs(p) * 2.6
            out = out + p * amp; tot += amp; amp *= gain
        return (out / tot * (1 if ridged else 1.6)).astype(F)

    def warp(s, amp, wl, seed, octaves=3):
        """Warped (u, v): moves samples by about `amp` metres with features of `wl` metres."""
        k = s.size / wl
        a = s.spectral(seed, 2.6, k * .7, k * 2 ** octaves); b = s.spectral(seed + 500, 2.6, k * .7, k * 2 ** octaves)
        return s.u + a * F(amp / s.size), s.v + b * F(amp / s.size)

    def at(s, img, u, v, order=1):
        """Samples an image of this canvas (any resolution) at tile coordinates u, v."""
        n = img.shape[0]; c = [(1 - v) * n - .5, u * n - .5]
        if img.ndim == 2: return ndi.map_coordinates(img, c, order=order, mode='grid-wrap').astype(F)
        return np.stack([ndi.map_coordinates(img[..., i], c, order=order, mode='grid-wrap') for i in range(img.shape[2])], -1).astype(F)

    def blur(s, img, r):
        """Gaussian blur, r = sigma in metres."""
        sg = r / s.px
        if sg < .3: return img
        if sg > 12:                                            # wide blur: FFT
            n = s.n; kx = sfft.rfftfreq(n).astype(F)[None, :]; ky = sfft.fftfreq(n).astype(F)[:, None]
            g = np.exp(-2 * (np.pi * sg) ** 2 * (kx * kx + ky * ky))
            f = lambda a: sfft.irfft2(sfft.rfft2(a, workers=WORKERS) * g, s=(n, n), workers=WORKERS).astype(F)
        else: f = lambda a: ndi.gaussian_filter(a, sg, mode='wrap', truncate=3.0).astype(F)
        return f(img) if img.ndim == 2 else np.stack([f(img[..., i]) for i in range(img.shape[2])], -1)

    # -- cellular
    def cells(s, pts, u=None, v=None, k=3, ax=1.0, ay=1.0, rot=0.0):
        """k nearest of the periodic points pts (m,2; tile units). Returns (d, idx, dx, dy), each (h,w,k): metric distance in
        metres, point index, and the vector from the point to the sample (metres, tile axes). ax, ay > 1 stretch the cells
        along the axes, which are turned by rot."""
        u = s.u if u is None else u; v = s.v if v is None else v; c, d = math.cos(rot), math.sin(rot)
        A = np.array([[c / ax, d / ax], [-d / ay, c / ay]]) * s.size * math.sqrt(ax * ay); m = len(pts)
        pad = min(1.0, 3.2 * max(ax, ay) / math.sqrt(m)); o = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], float)
        Q = ((pts % 1)[None] + o[:, None]).reshape(-1, 2); ids = np.tile(np.arange(m), 9); ok = ((Q > -pad) & (Q < 1 + pad)).all(1); Q, ids = Q[ok], ids[ok]
        q = np.stack([(u % 1).ravel(), (v % 1).ravel()], 1).astype(np.float64); D, i = cKDTree(Q @ A.T).query(q @ A.T, k=k, workers=WORKERS)
        r = (q[:, None] - Q[i]) * s.size; sh = u.shape + (k,)
        return D.reshape(sh).astype(F), ids[i].reshape(sh), r[..., 0].reshape(sh).astype(F), r[..., 1].reshape(sh).astype(F)

    def worley(s, pts, u=None, v=None, k=3, ax=1.0, ay=1.0, rot=0.0):
        """Returns d1 (metres to the nearest point), edge (metres to the cell border), id."""
        D, i, dx, dy = s.cells(pts, u, v, k, ax, ay, rot); e = np.full(D.shape[:2], 1e9, F); c, d = math.cos(rot), math.sin(rot); f = math.sqrt(ax * ay)
        X, Y = (dx * c + dy * d) * (f / ax), (-dx * d + dy * c) * (f / ay)
        for j in range(1, k):                                  # distance to the bisector of the nearest and the j-th point
            tx, ty = X[..., 0] - X[..., j], Y[..., 0] - Y[..., j]
            e = np.minimum(e, (D[..., j] ** 2 - D[..., 0] ** 2) / (2 * np.hypot(tx, ty) + 1e-9))
        return D[..., 0], e, i[..., 0]

    def facets(s, pts, tilt, offset, soft, seed, u=None, v=None, k=4, ax=1.0, ay=1.0, rot=0.0, lean=(0, 0)):
        """Broken-stone relief: every cell is its own tilted plane (slope ~ tilt, height ~ offset m); borders blend over ~soft m.
        Returns (height, edge distance, id of the nearest cell)."""
        rng = np.random.default_rng(s.sd(seed)); m = len(pts); P = np.column_stack([np.clip(rng.normal(size=(m, 2)), -1.4, 1.4) * tilt + np.array(lean), rng.normal(size=m) * offset]).astype(F)
        D, i, dx, dy = s.cells(pts, u, v, k, ax, ay, rot); w = np.exp(-(D - D[..., :1]) / F(soft)); w /= w.sum(-1, keepdims=True)
        h = ((P[i, 0] * dx + P[i, 1] * dy + P[i, 2]) * w).sum(-1); return h.astype(F), (D[..., 1] - D[..., 0]) * .5, i[..., 0]

    def jitter_points(s, fx, fy, seed, jitter=.9, brick=False):
        rng = np.random.default_rng(s.sd(seed)); g = np.stack(np.meshgrid(np.arange(fx), np.arange(fy)), -1).reshape(-1, 2).astype(float)
        if brick: g[:, 0] += (g[:, 1] % 2) * .5
        return ((g + .5 + (rng.random(g.shape) - .5) * jitter) / [fx, fy]) % 1

    # -- derivatives, occlusion
    def grad(s, h):
        """dh/dx, dh/dy (y up), wrapped Scharr-like central differences."""
        l, r = np.roll(h, 1, 1), np.roll(h, -1, 1); up, dn = np.roll(h, 1, 0), np.roll(h, -1, 0)
        gx, gy = (r - l) / (2 * s.px), (up - dn) / (2 * s.px)
        gx = gx * .625 + (np.roll(gx, 1, 0) + np.roll(gx, -1, 0)) * .1875; gy = gy * .625 + (np.roll(gy, 1, 1) + np.roll(gy, -1, 1)) * .1875
        return gx.astype(F), gy.astype(F)

    def normal(s, h, strength=1.0):
        gx, gy = s.grad(h); return nrm(np.stack([-gx * strength, -gy * strength, np.ones_like(gx)], -1))

    def ao(s, h, radius, dirs=12, steps=8, res=1024, bias=.03):
        """Horizon-based ambient occlusion (0..1, 1 = open) for features up to `radius` metres."""
        n = min(res, s.n); H = resize(h, n) if n != s.n else h
        px = s.size / n; occ = np.zeros((n, n), F); R = radius / px
        rs = np.unique(np.maximum(1, np.round(R * (np.arange(1, steps + 1) / steps) ** 1.7)).astype(int))
        for i in range(dirs):
            a = (i + .5) * 2 * np.pi / dirs; best = np.zeros((n, n), F)
            for r in rs:
                dx, dy = int(round(math.cos(a) * r)), int(round(math.sin(a) * r)); d = math.hypot(dx, dy) * px
                if d == 0: continue
                t = (np.roll(H, (-dy, -dx), (0, 1)) - H) / d - bias
                w = 1 - (d / radius) ** 2 * .85
                np.maximum(best, t * w, out=best)
            occ += best / np.sqrt(1 + best * best)             # sin of the horizon angle
        ao = 1 - occ / dirs
        return ao if n == s.n else resize(ao, s.n)

    def cavity(s, h, r):
        """Height relative to its surroundings, unit std: > 0 on bumps, < 0 in dents of about r metres."""
        return ustd(h - s.blur(h, r))

    # -- stamping small things with wrap-around
    def stamp(s, cx, cy, half):
        """Index arrays and local metric coordinates of a square window around (cx, cy) metres: (ix, X, Y)."""
        r = int(math.ceil(half / s.px)) + 1
        c = int(math.floor(cx / s.px)); d = int(math.floor((s.size - cy) / s.px))
        jx = np.arange(c - r, c + r + 1); jy = np.arange(d - r, d + r + 1)
        X = ((jx + .5) * s.px - cx).astype(F); Y = (s.size - (jy + .5) * s.px - cy).astype(F)
        return np.ix_(jy % s.n, jx % s.n), np.repeat(X[None, :], len(jy), 0), np.repeat(Y[:, None], len(jx), 1)

    def chisel(s, H, chips, warp=None, ids=None, start=1):
        """Breaks flakes off a height field, one after the other: every chip is a notch bounded by planes (a floor that runs out to the
        surface, a steep riser and two steep ends), so facets are flat and edges stay crisp, as in fractured stone.
        chips: dict of arrays (k,): x, y (m), dir (rad, downhill side of the riser), w (length of the floor, m), l (length of the riser, m),
        d (depth, m), tilt (sideways slope of the floor), steep (slope of the riser), side (slope of the ends), skew (lean of the ends).
        warp: optional pair of images (m) that make the broken edges uneven. ids: int image that receives start + chip number.
        Changes H (and ids) in place."""
        k = len(chips['x']); C = [np.asarray(chips[q], float) for q in ('x', 'y', 'dir', 'w', 'l', 'd', 'tilt', 'steep', 'side', 'skew')]
        for i in range(k):
            cx, cy, th, w, l, d, tilt, steep, side, skew = (float(c[i]) for c in C); half = min(max(w * .75, l * .6) + s.px * 3, s.size * .49); c, q = math.cos(th), math.sin(th); z = None
            while True:                                          # grow the window until the notch closes inside it
                ix, X, Y = s.stamp(cx, cy, half); W = H[ix]; m = W.shape[0] // 2
                if z is None: r = max(1, int(min(w, l) * .25 / s.px)); z = float(np.median(W[max(0, m - r):m + r + 1, max(0, m - r):m + r + 1])) - d
                if warp is not None: X = X + warp[0][ix]; Y = Y + warp[1][ix]
                x = X * F(c) + Y * F(q) + F(w * .35); y = Y * F(c) - X * F(q)          # the middle of the notch lies on the given point
                e = np.abs(y - F(skew) * x) - F(l * .5); far = np.maximum(np.maximum(x - F(w), -x), e)
                N = F(z) + np.maximum(np.maximum(F(d / w) * x + F(tilt) * y, F(-steep) * x), F(side) * e + F(d * .15)) + np.maximum(far, 0) ** 2 * F(4 / w)
                hit = N < W
                if half >= s.size * .489 or not (hit[0].any() or hit[-1].any() or hit[:, 0].any() or hit[:, -1].any()): break
                half = min(half * 1.5, s.size * .49)
            H[ix] = np.where(hit, N, W)
            if ids is not None: ids[ix] = np.where(hit, start + i, ids[ix])
        return H

    def erode(s, H, seed, wl, amp, steps=10, width=1.4, soft=.004, keep=.2):
        """Weathering (a slope blur): drags the height field amp metres along the slope of a noise with features of wl metres and keeps
        the lowest value met on the way. Edges crumble into chips of about that size, flat areas stay flat. A share `keep` of a
        slightly blurred copy (soft, m) takes away the hard rims."""
        n = s.band(seed, wl, width); gx, gy = s.grad(n); r = np.sqrt(gx * gx + gy * gy) + 1e-9; g = np.minimum(r / F(np.sqrt((r * r).mean())), 1.6) / r; m = s.band(seed + 700, wl * 1.7, width)
        gx, gy = gx * g, gy * g; gx, gy = gx + gy * m * F(.35), gy - gx * m * F(.35); out = H          # a little swirl, or single points of the rim would be drilled out
        for i in range(1, steps + 1): a = F(amp * i / steps / s.size); out = np.minimum(out, s.at(H, s.u + gx * a, s.v + gy * a))
        return out * F(1 - keep) + s.blur(out, soft) * F(keep)

    def polylines(s, lines, width_max):
        """Distance (m) to a set of polylines, each (k,2) or (k,3 = x, y, w) in metres (may leave the tile, wraps).
        Returns (dist, w): distance clipped to width_max and the interpolated third column of the nearest segment."""
        D = np.full((s.n, s.n), width_max, F); W = np.zeros((s.n, s.n), F)
        for L in lines:
            L = np.asarray(L, float)
            if L.shape[1] == 2: L = np.concatenate([L, np.ones((len(L), 1))], 1)
            for a, b in zip(L[:-1], L[1:]):
                mid = (a + b) / 2; ab = b[:2] - a[:2]; ln = math.hypot(*ab)
                ix, X, Y = s.stamp(mid[0], mid[1], ln / 2 + width_max)
                px, py = X + F(mid[0] - a[0]), Y + F(mid[1] - a[1])
                t = np.clip((px * F(ab[0]) + py * F(ab[1])) / F(max(ln * ln, 1e-12)), 0, 1)
                d = np.hypot(px - t * F(ab[0]), py - t * F(ab[1])); cur = D[ix]; m = d < cur
                D[ix] = np.where(m, d, cur); W[ix] = np.where(m, a[2] + (b[2] - a[2]) * t, W[ix])
        return D, W


def nrm(v): return (v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)).astype(F)


def blend_normals(a, b):
    """Reoriented normal mapping: detail b on top of base a (both unit, z up)."""
    t = a + np.array([0, 0, 1], F); u = b * np.array([-1, -1, 1], F)
    return nrm(t * (np.sum(t * u, -1, keepdims=True) / t[..., 2:3]) - u)


def flatten(nm, k):
    """Scales the slope of a normal map."""
    v = nm.copy(); v[..., :2] *= k; return nrm(v)


def resize(a, n):
    """Area-average downscale by an integer factor, or smooth resample otherwise (wrap-safe)."""
    m = a.shape[0]
    if m == n: return a
    if m % n == 0:
        k = m // n; return a.reshape(n, k, n, k, *a.shape[2:]).mean((1, 3)).astype(F)
    c = (np.arange(n) + .5) * m / n - .5
    if n < m: a = ndi.gaussian_filter(a, [.42 * m / n] * 2 + [0] * (a.ndim - 2), mode='wrap')
    g = np.meshgrid(c, c, indexing='ij')
    if a.ndim == 2: return ndi.map_coordinates(a, g, order=1, mode='grid-wrap').astype(F)
    return np.stack([ndi.map_coordinates(a[..., i], g, order=1, mode='grid-wrap') for i in range(a.shape[2])], -1).astype(F)


# ---------------------------------------------------------------- output
def to8(a, dither_seed=None):
    a = np.clip(a, 0, 1) * 255
    if dither_seed is not None: a = a + np.random.default_rng(dither_seed).random(a.shape) - .5
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def even(cv, color, r, amount):
    """Evens out blotches larger than about r metres (brightness only), so that repeats do not show from far away."""
    l = lum(color); b = cv.blur(l, r); return color * ((b.mean() / b) ** amount)[..., None]


def finish(name, cv, height, color, rough, normal=None, ao=None, nstrength=1.0, ao_radius=.12, cavity=.35, sharpen=0.0,
           evenness=(.05, .7), hlo=.5, hhi=99.5, hgamma=1.0, dither=None):
    """Packs and saves the three maps. cavity: how much of the AO goes into the albedo (0..1); evenness: (radius as a fraction
    of the tile, amount for the brightness[, amount for the slope of the normals]) of the large-scale levelling."""
    t0 = time.time()
    if ao is None: ao = cv.ao(height, ao_radius)
    nm = cv.normal(height, nstrength) if normal is None else normal
    col = color * (1 - cavity * (1 - ao))[..., None]
    if evenness:
        col = even(cv, col, evenness[0] * cv.size, evenness[1])
        w = cv.blur(nm[..., :2], evenness[0] * cv.size); nm = nrm(np.concatenate([nm[..., :2] - w * evenness[-1], nm[..., 2:]], -1))
    C, N, A = resize(col, 1024), nrm(resize(nm, 1024)), ao
    c = srgb(C)
    if sharpen: c = c + (c - ndi.gaussian_filter(c, (1, 1, 0), mode='wrap')) * sharpen
    h = norm01(resize(height, 512), hlo, hhi) ** hgamma
    r = np.stack([resize(A, 512), resize(np.clip(rough, 0, 1), 512), h], -1)
    ims = dict(c=to8(c, dither), n=to8(N * .5 + .5), r=to8(r))
    os.makedirs(os.path.join(SCRATCH, 'final'), exist_ok=True)
    for k, im in ims.items(): Image.fromarray(im).save(os.path.join(SCRATCH, 'final', f'{name}_{k}.png'), compress_level=1)
    sizes = pack(name)
    m = c.reshape(-1, 3); a = np.round(m.mean(0) * 255).astype(int)
    print(f'{name}: {sizes} KB  mean sRGB {tuple(int(v) for v in a)}  p1 {np.round(np.percentile(m, 1, 0) * 255).astype(int).tolist()}'
          f'  p99 {np.round(np.percentile(m, 99, 0) * 255).astype(int).tolist()}  rough {float(np.mean(rough)):.2f}'
          f'  ao {float(A.mean()):.2f}  nz {float(N[..., 2].mean()):.2f}  height span {float(np.ptp(np.percentile(height, [.5, 99.5]))) * 1000:.0f} mm  ({time.time() - t0:.1f}s)', flush=True)


def pack(name, q=None):
    """Lossless maps in <scratch>/final -> assets/textures/<name>_{c,n,r}.webp. Returns the sizes in KB."""
    os.makedirs(OUT, exist_ok=True); sizes = []
    q = q or Q.get(name, Q['default'])
    for k, qq in zip('cnr', q):
        p = os.path.join(OUT, f'{name}_{k}.webp'); im = Image.open(os.path.join(SCRATCH, 'final', f'{name}_{k}.png'))
        if k == 'n': im = Image.fromarray(to8(nrm(ndi.gaussian_filter(np.asarray(im, F) / 127.5 - 1, (q[3], q[3], 0), mode='wrap')) * .5 + .5))
        im.save(p, quality=qq, method=6, use_sharp_yuv=True); sizes.append(os.path.getsize(p) // 1024)
    return sizes


def load(name):
    """(albedo linear, normal, ao, rough, height) as saved, each at 1024²."""
    g = lambda k: np.asarray(Image.open(os.path.join(OUT, f'{name}_{k}.webp')).convert('RGB'), F) / 255
    r = np.asarray(Image.open(os.path.join(OUT, f'{name}_r.webp')).convert('RGB').resize((1024, 1024), Image.BILINEAR), F) / 255
    return lin(g('c')), nrm(g('n') * 2 - 1), r[..., 0], r[..., 1], r[..., 2]


SUNS = {'day': ((-.55, .55, .62), '#fff1dc', 3.4, (.42, .55, .75)), 'low': ((.88, .30, .30), '#ffb070', 3.6, (.45, .42, .55)),
        'graze': ((-.92, .1, .24), '#fff1dc', 3.4, (.35, .45, .6))}


def shade(albedo, N, ao, rough, light='day', view=(0, 0, 1), metal=0.0):
    """Quick approximation of the engine's look: sun (GGX + Lambert) + sky ambient + ACES. Light is in tangent space (x, y, z)."""
    d, sc, si, sky = SUNS[light]; L = np.array(d, F); L /= np.linalg.norm(L); V = np.array(view, F); V /= np.linalg.norm(V)
    H = L + V; H /= np.linalg.norm(H); sc = lin(sc) * si
    nl = np.clip(N @ L, 0, 1); nh = np.clip(N @ H, 0, 1); nv = np.clip(N @ V, .05, 1); a = np.clip(rough, .04, 1) ** 2; a2 = a * a
    D = a2 / (np.pi * (nh * nh * (a2 - 1) + 1) ** 2 + 1e-6); k = a / 2; G = 1 / ((nl * (1 - k) + k) * (nv * (1 - k) + k) * 4)
    f0 = .04 * (1 - metal) + albedo * metal if metal else .04
    spec = (D * G * nl)[..., None] * f0
    amb = np.array(sky, F) * (.65 + .35 * N[..., 2:3]) * ao[..., None]
    col = albedo * (1 - metal) / np.pi * nl[..., None] * sc * np.pi * .318 * np.pi / np.pi + spec * sc + albedo * amb * .55
    return aces(col)


def aces(x):
    x = x * 1.0 / .6
    m1 = np.array([[.59719, .35458, .04823], [.076, .90834, .01566], [.0284, .13383, .83777]], F)
    m2 = np.array([[1.60475, -.53108, -.07367], [-.10208, 1.10813, -.00605], [-.00327, -.07276, 1.07602]], F)
    x = x @ m1.T; x = (x * (x + .0245786) - .000090537) / (x * (.983729 * x + .4329510) + .238081)
    return srgb(np.clip(x @ m2.T, 0, 1))


def sheet(name, path=None, rough_mul=None):
    """Contact sheet: albedo, normal, AO/rough/height, lit (day), lit (grazing), 4×4 tiled lit at 1024 px."""
    al, N, ao, ro, h = load(name); rm = LIB[name][1] if rough_mul is None else rough_mul; ro = ro * rm
    S = 700; f = lambda a: Image.fromarray(to8(a)).resize((S, S), Image.LANCZOS)
    tiles = [f(srgb(al)), f(N * .5 + .5), f(np.stack([ao, ro, h], -1)), f(shade(al, N, ao, ro, 'day')), f(shade(al, N, ao, ro, 'graze'))]
    l = shade(al, N, ao, ro, 'day'); t = np.tile(resize(l, 256), (4, 4, 1)); tiles.append(f(t))
    im = Image.new('RGB', (S * 3 + 8, S * 2 + 4))
    for i, t in enumerate(tiles): im.paste(t, ((i % 3) * (S + 4), (i // 3) * (S + 4)))
    path = path or os.path.join(SCRATCH, f'{name}_sheet.png'); os.makedirs(os.path.dirname(path), exist_ok=True); im.save(path); return path


def tiled(name, path=None, k=4, px=1024, light=None):
    """k×k tiled sheet: left the raw albedo, right lit by a grazing sun (or both lit when `light` is given)."""
    al, N, ao, ro, h = load(name); ro = ro * LIB[name][1]; m = px // k
    a = np.tile(resize(srgb(al), m), (k, k, 1)); b = np.tile(resize(shade(al, N, ao, ro, light or 'low'), m), (k, k, 1))
    path = path or os.path.join(SCRATCH, f'{name}_tiled.png'); Image.fromarray(to8(np.concatenate([a, b], 1))).save(path); return path
