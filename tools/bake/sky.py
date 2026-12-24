"""Skies of the maps: colour gradient of the look plus real 3D clouds (a cloud layer marched ray by ray, with its own shadow), as one picture.

    python tools/bake/sky.py balat [--draft] [--out x.png]       → assets/sky/<look>.webp, display colours
The picture covers azimuth A0…A1 (0 = straight into the picture, + = to the right) and elevation E0…E1 in degrees (same numbers in src/render/biomes/*.js: skyArea)."""
import math, os, sys, time
import numpy as np
import numba as nb
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from look import ROOT, Look, lin, tone  # noqa: E402

A0, A1, E0, E1 = -36.0, 124.0, -28.0, 52.0
SIZE = (4096, 2048)


@nb.njit(cache=True)
def _hash(x, y, z, s):
    h = (x * 374761393 + y * 668265263 + z * 2147483647 + s * 1274126177) & 0xffffffff; h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff; h = ((h ^ (h >> 16)) * 2246822519) & 0xffffffff; return (h ^ (h >> 13)) & 0xffffffff


@nb.njit(parallel=True, cache=True)
def _worley(n, k, seed):
    """Periodic cell noise: 1 in the middle of a cell, 0 at its border. n³ values, k cells along each side."""
    o = np.zeros((n, n, n), np.float32)
    for a in nb.prange(n):
        for b in range(n):
            for c in range(n):
                x, y, z = a / n * k, b / n * k, c / n * k; ix, iy, iz = int(x), int(y), int(z); m = 9.0
                for i in range(-1, 2):
                    for j in range(-1, 2):
                        for l in range(-1, 2):
                            q = _hash((ix + i) % k, (iy + j) % k, (iz + l) % k, seed); dx = ix + i + (q & 1023) / 1023 - x; dy = iy + j + ((q >> 10) & 1023) / 1023 - y; dz = iz + l + ((q >> 20) & 1023) / 1023 - z; m = min(m, dx * dx + dy * dy + dz * dz)
                o[a, b, c] = 1 - min(1.0, math.sqrt(m))
    return o


@nb.njit(cache=True)
def _g(q, x, y, z):
    h = q & 15; u = x if h < 8 else y; v = y if h < 4 else (x if h == 12 or h == 14 else z); return (u if h & 1 == 0 else -u) + (v if h & 2 == 0 else -v)


@nb.njit(parallel=True, cache=True)
def _perlin(n, k, seed):
    o = np.zeros((n, n, n), np.float32)
    for a in nb.prange(n):
        for b in range(n):
            for c in range(n):
                x, y, z = a / n * k, b / n * k, c / n * k; i, j, l = int(x), int(y), int(z); fx, fy, fz = x - i, y - j, z - l; u, v, w = fx * fx * fx * (fx * (fx * 6 - 15) + 10), fy * fy * fy * (fy * (fy * 6 - 15) + 10), fz * fz * fz * (fz * (fz * 6 - 15) + 10); r = 0.0
                for p in range(2):
                    for q in range(2):
                        for s in range(2): r += (u if p else 1 - u) * (v if q else 1 - v) * (w if s else 1 - w) * _g(_hash((i + p) % k, (j + q) % k, (l + s) % k, seed), fx - p, fy - q, fz - s)
                o[a, b, c] = r
    return o


def volumes(seed=3, n=128):
    p = sum(_perlin(n, 4 * 2 ** i, seed + i) * .55 ** i for i in range(4)); p = np.clip(p / 1.1 * .5 + .5, 0, 1); w = _worley(n, 4, seed + 9) * .62 + _worley(n, 8, seed + 10) * .25 + _worley(n, 16, seed + 11) * .13; base = np.clip((p - (1 - w)) / (1 - (1 - w) + 1e-3) * .55 + w * .45, 0, 1); base = (base - base.min()) / (np.percentile(base, 99.8) - base.min()); m = 64; d = _worley(m, 6, seed + 20) * .6 + _worley(m, 12, seed + 21) * .27 + _worley(m, 24, seed + 22) * .13; return np.clip(base, 0, 1).astype(np.float32), d.astype(np.float32)


@nb.njit(cache=True)
def _tex(T, x, y, z):
    n = T.shape[0]; x = (x % 1.0) * n; y = (y % 1.0) * n; z = (z % 1.0) * n; i, j, k = int(x) % n, int(y) % n, int(z) % n; fx, fy, fz = x - int(x), y - int(y), z - int(z); a, b, c = (i + 1) % n, (j + 1) % n, (k + 1) % n
    return ((T[i, j, k] * (1 - fx) + T[a, j, k] * fx) * (1 - fy) + (T[i, b, k] * (1 - fx) + T[a, b, k] * fx) * fy) * (1 - fz) + ((T[i, j, c] * (1 - fx) + T[a, j, c] * fx) * (1 - fy) + (T[i, b, c] * (1 - fx) + T[a, b, c] * fx) * fy) * fz


@nb.njit(cache=True)
def _dens(B, D, x, y, z, h0, h1, cov, S, ox, oy, fine):
    h = (z - h0) / (h1 - h0)
    if h <= 0 or h >= 1: return 0.0
    u, v = (x + ox) / S, (y + oy) / S; c = cov + .55 * (_tex(B, u * .21 + .3, v * .21, .37) - .5); top = min(1.0, h / .10) * max(0.0, 1 - max(0.0, (h - .25) / .75)) ** .55; b = _tex(B, u, v, h * (h1 - h0) / S + .13); d = b * top - (1 - c)
    if d <= 0: return 0.0
    if fine: e = _tex(D, u * 5.1, v * 5.1, h * (h1 - h0) / S * 5.1); e = e * .7 + .3 * _tex(D, u * 13.7 + .2, v * 13.7, h * (h1 - h0) / S * 13.7); d -= (1 - e) * .34 * (1 - .35 * h) * max(0.0, 1 - d * 1.7)
    return max(0.0, d) * (.45 + .9 * h)


@nb.njit(parallel=True, cache=True)
def march(B, D, dirs, sd, h0, h1, cov, S, ox, oy, k_ext, steps, jit, far):
    """→ (n, 4): sun light caught, light from above, light from below, transparency; and the mean distance."""
    n = len(dirs); O = np.zeros((n, 5), np.float32)
    for i in nb.prange(n):
        dx, dy, dz = dirs[i]
        if dz < .008: O[i, 3] = 1; continue
        t0, t1 = h0 / dz, min(h1 / dz, h0 / dz + 9000); T = 1.0; su = am = gr = 0.0; dist = 0.0; w = 0.0; N = steps; st = (t1 - t0) / N; t = t0 + st * jit[i]; mu = dx * sd[0] + dy * sd[1] + dz * sd[2]; ph = .62 * (1 - .55 ** 2) / (1 + .55 ** 2 - 2 * .55 * mu) ** 1.5 + .38 * (1 - .15 ** 2) / (1 + .15 ** 2 + 2 * .15 * mu) ** 1.5
        for _ in range(N):
            if t > far: break
            x, y, z = dx * t, dy * t, dz * t; d = _dens(B, D, x, y, z, h0, h1, cov, S, ox, oy, True)
            if d > 0:
                od = 0.0; q = 60.0; l = 0.0
                for j in range(6): l += q; od += _dens(B, D, x + sd[0] * l, y + sd[1] * l, z + sd[2] * l, h0, h1, cov, S, ox, oy, j < 2) * q; q *= 1.7
                od *= k_ext; e = d * k_ext * st; a = 1 - math.exp(-e); lt = math.exp(-od) * .80 + math.exp(-od * .18) * .20; pw = 1 - .55 * math.exp(-d * k_ext * 120); h = (z - h0) / (h1 - h0); su += T * a * lt * pw * ph; am += T * a * (.35 + .65 * h); gr += T * a * (1 - h) ** 2; dist += T * a * t; w += T * a; T *= 1 - a
                if T < .01: break
            t += st
        O[i, 0], O[i, 1], O[i, 2], O[i, 3], O[i, 4] = su, am, gr, T, dist / max(w, 1e-6)
    return O


# A picture can keep more of its pixels for the part a trail looks at: [(angle, share of the picture up to there), …] for azimuth and elevation (from below), the same numbers as in skyArea.
# On a ride the sky is seen between azimuth 74 and 106 and between -18 and +15 degrees (measured on all trails), a phone shows about 35 points per degree there.
AM, EM = [], []
ROUND = [(-50., .078), (-20., .10), (30., .198), (70., .374), (110., .813), (150., .95)], [(-20., .04), (15., .69)]      # maps painted all around: skyArea [-130, 230, -28, 52, …]. The picture meets its own beginning behind the rider's right shoulder


def place(v, a, b, m): return np.interp(v, [a, *[q for q, _ in m], b], [0, *[t for _, t in m], 1])
def angle(t, a, b, m): return np.interp(t, [0, *[t for _, t in m], 1], [a, *[q for q, _ in m], b])
def spot(d, w, h):
    """Directions (n, 3) → place in the picture, in points (x, y)."""
    a = np.degrees(np.arctan2(d[:, 0], d[:, 1])); a = np.where(a < -90, a + 360, a); e = np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1))); return place(a, A0, A1, AM) * w, (1 - place(e, E0, E1, EM)) * h


def directions(w, h, jx=.5, jy=.5):
    a = np.radians(angle((np.arange(w) + jx) / w, A0, A1, AM)); e = np.radians(angle(1 - (np.arange(h) + jy) / h, E0, E1, EM)); a, e = np.meshgrid(a, e); return np.stack([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)], -1).astype(np.float32)


# the air of every look. heap: clouds with a shape (see `heaps`); without it a layer of noise clouds: height, thickness, cover, size, density. high: thin high clouds (fire: their own light, colour and strength)
SKY = {
    'balat': dict(heap=dict(seed=3, spot=3, n=8., size=(420., 1300.), base=1150., tall=(.55, 1.1), kinds=9), high=.4, seed=3), 'mardin': dict(heap=dict(seed=7, spot=376, n=5., size=(560., 1700.), base=1350., tall=(.45, .85), kinds=9, near=4600., lit=(170., 52.), k=22.), high=.75, seed=5),
    'liman': dict(heap=dict(seed=7, spot=4, n=9., size=(480., 1500.), base=1050., tall=(.55, 1.05), kinds=9), high=.4, seed=4, cov=.52, h=(1000, 2600), S=6600, k=.032, off=(3000, 9000)), 'uludag': dict(heap=dict(seed=9, spot=7, n=7., size=(380., 1200.), base=1400., tall=(.55, 1.1), kinds=9), high=.6, seed=7),
    'istanbul': dict(heap=dict(seed=11, spot=5, n=5., size=(900., 2600.), base=1500., tall=(.22, .40), kinds=9, near=7000., k=20.), high=.35, seed=5),
}


# (Midyat's own clouds were small and lit from behind: like those of Mardin now, in other places, whatever looks.json says)
MINE = {'midyat': dict(heap=dict(seed=7, spot=183, n=4., size=(800., 2100.), base=1500., tall=(.36, .70), kinds=9, near=5200., lit=(160., 48.), k=22.))}


def air(look, name=''): return {**SKY[look.base], **look.d.get('air', {}), **MINE.get(name, {})}


def heaps(c, f, L, rng):
    """Cumulus clouds with a shape (cumulus.py). c: seed (shapes), spot (another number: the same clouds in other places), n (clouds in 100 km²), size (half width from…to), base (height), tall and lobes of the shapes, lit (azimuth and height of their light if it is not the sun's)."""
    import cumulus as C
    if 'lit' in c: a, e = np.radians(c['lit']); L = np.array((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)), np.float32)
    n = 128; T = _worley(n, 8, c['seed'] + 40) * .56 + _worley(n, 16, c['seed'] + 41) * .28 + _worley(n, 32, c['seed'] + 42) * .16; r = np.random.default_rng(c['seed']); kinds = [(c['tall'][0] + (c['tall'][1] - c['tall'][0]) * r.random(), int(r.integers(*c.get('lobes', (4, 10))))) for _ in range(c.get('kinds', 10))]
    G = C.shapes(T, L, c['seed'], kinds, torn=c.get('torn', .10)); r = np.random.default_rng(c.get('spot', c['seed'])); I = C.place(r, c['n'], c['size'], c['base'], kinds, near=c.get('near', 2600.), far=c.get('far', 42000.), **(dict(a0=-130., a1=230.) if A1 - A0 > 359 else {})); return C.walk(G, T, I, f, L.astype(np.float64), rng.random(len(f)).astype(np.float64), c.get('k', 34.), c.get('fray', 1.), c.get('soft', 1.))


def paint(look, d, size, seed=1, steps=56):
    """Radiance of the sky picture (h, w, 3)."""
    w, h = size; rng = np.random.default_rng(seed); dirs = directions(w, h); f = dirs.reshape(-1, 3).copy(); base = look.sky(np.column_stack([f[:, :2], np.maximum(f[:, 2], .004)])); L = look.dir.astype(np.float32); B, D = volumes(d['seed'])
    if d.get('heap'): o = heaps(d['heap'], f, L, rng)
    else: o = march(B, D, f, L, *map(float, d['h']), d['cov'], float(d['S']), float(d['off'][0]), float(d['off'][1]), d['k'], steps, rng.random(len(f)).astype(np.float32), 42000.0)
    if 'cloud' in look.d['sky']: tint = lin(look.d['sky']['cloud'])
    else: tint = np.ones(3, np.float32)
    # thin high clouds: streaks drawn out by the wind
    t = 8200 / np.maximum(f[:, 2], .03); u, v = f[:, 0] * t, f[:, 1] * t; hi = _streaks(u, v, 60 + d['seed']) * d['high'] * np.clip((f[:, 2] - .03) / .16, 0, 1); g = np.clip(f @ L, 0, 1)[:, None]; hic = lin(d['fire'][0]) * d['fire'][1] if d.get('fire') else (look.sun * (.20 + .5 * g ** 8) + look.mid * look.power * .5) * tint; c = base * (1 - hi[:, None]) + hic * hi[:, None]
    sun = look.sun * tint * .92; amb = (look.mid * .55 + look.zen * .45) * look.power * .72; low = look.street * look.sun * max(.1, look.dir[2]) / math.pi * .55 + look.hor * look.power * .30; cl = sun * o[:, 0:1] + amb * o[:, 1:2] + low * o[:, 2:3] * .42; far = np.exp(-(o[:, 4:5] / 26000) ** 1.4); haze = look.hor * look.power * (1 + .25 * look.glow * g ** 3); a = 1 - o[:, 3:4]; c = c * o[:, 3:4] + (cl * far + haze * a * (1 - far))
    # haze towards the horizon, and what lies below it
    k = np.exp(-np.maximum(f[:, 2:3], 0) / .055) * .75; c = c * (1 - k) + haze * k; return c.reshape(h, w, 3)


@nb.njit(cache=True)
def _soft(x, y, s):
    """Smooth noise of the plane, about -.7 … .7."""
    i, j = math.floor(x), math.floor(y); fx, fy = x - i, y - j; u, v = fx * fx * fx * (fx * (fx * 6 - 15) + 10), fy * fy * fy * (fy * (fy * 6 - 15) + 10); r = 0.0
    for p in range(2):
        for q in range(2): h = _hash(int(i) + p, int(j) + q, 7, s) / 4294967295.0 * 6.2831853; r += (u if p else 1 - u) * (v if q else 1 - v) * (math.cos(h) * (fx - p) + math.sin(h) * (fy - q))
    return r


@nb.njit(parallel=True, cache=True)
def _streaks(u, v, seed):
    """Cirrus: combed fibres in patches, a little bent. u, v: metres in the plane of the ice clouds."""
    o = np.zeros(len(u), np.float32)
    for i in nb.prange(len(u)):
        x, y = u[i] / 1000, v[i] / 1000; a, b = x * .90 + y * .44, -x * .44 + y * .90; b += 2.6 * _soft(a / 17, b / 23, seed) + .7 * _soft(a / 6, b / 9, seed + 1) + .45 * _soft(a / 2.6, b / 3.1, seed + 8); m = _soft(a / 21 + 3.1, b / 9.5, seed + 2) + .5 * _soft(a / 9, b / 4.6 + 1.7, seed + 3) + .06
        if m <= 0: continue
        f = _soft(a / 11, b / 1.5, seed + 4) + .62 * _soft(a / 6.3, b / .62, seed + 5) + .26 * _soft(a / 3.6, b / .34, seed + 6) + .12 * _soft(a / 1.9, b / .2, seed + 7) + .22 * _soft(a / 1.3, b / .9, seed + 9); o[i] = min(1.0, m * 2.6) ** 1.3 * max(0.0, min(1.0, .46 + f * .80)) ** 1.5
    return o


def stars(look, img, size):
    """Night: a few hundred faint stars and the moon's glow."""
    w, h = size; rng = np.random.default_rng(4); n = int(900 * (A1 - A0) / 160); e = np.arcsin(rng.random(n)) * 180 / math.pi; a = rng.uniform(A0, A1, n); x = (place(a, A0, A1, AM) * w).astype(int); y = ((1 - place(e, E0, E1, EM)) * h).astype(int); k = (y >= 0) & (y < h - 1) & (x < w - 1) & (e > 7); m = rng.random(n) ** 5 * .5 + .03
    for i in np.nonzero(k)[0]: img[y[i], x[i]] += m[i] * np.array((.85, .92, 1.0)) * min(1, (e[i] - 7) / 14)
    return img


def main():
    a = sys.argv[1:]; name = a[0]; main_(name, '--draft' in a, a[a.index('--out') + 1] if '--out' in a else os.path.join(ROOT, 'assets', 'sky', name + '.webp'))


def main_(name, draft, o):
    t = time.time(); look = Look(name); d = air(look, name); k = 4 if draft else 1 if d.get('heap') else 2; w, h = SIZE[0] // k, SIZE[1] // k; img = paint(look, d, (w, h), steps=40 if draft else 96); print(f'{time.time() - t:.0f} s', flush=True)
    from scipy import ndimage as nd
    s = .8 if k > 1 else .5; img = np.stack([nd.gaussian_filter(img[..., c], s) for c in range(3)], -1); im = Image.fromarray((tone(img, look.exposure) * 255 + .5).astype(np.uint8))
    im = im.resize(SIZE, Image.BICUBIC); p = np.asarray(im, np.float32) / 255
    if look.lamps: p = stars(look, p.copy(), SIZE)
    p = p + (np.random.default_rng(2).random((*p.shape[:2], 1)) - .5) / 255; im = Image.fromarray((np.clip(p, 0, 1) * 255 + .5).astype(np.uint8)); os.makedirs(os.path.dirname(os.path.abspath(o)), exist_ok=True)
    if o.endswith('.webp'): im.save(o, 'WEBP', quality=86, method=5)
    else: im.save(o)
    print(f'{o}: {os.path.getsize(o) // 1024} KB, {time.time() - t:.0f} s', flush=True)


if __name__ == '__main__': main()
