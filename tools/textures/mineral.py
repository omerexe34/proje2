"""Rock, snow and ice: tuffrock, rock, snow, ice. Pure numpy: warped strata, broken facets, stamped pits, lichen, cracks."""
import math
import numpy as np
import texkit as tk
from texkit import Canvas, F, lin, mix, smooth, sat, norm01, ramp, smin, smax, ustd


def prof1d(n, seed, lo, hi, slope=1.6):
    """Periodic 1D noise, unit std, features between 1/lo and 1/hi of the period."""
    rng = np.random.default_rng(seed); k = np.arange(n // 2 + 1); a = np.where((k >= lo) & (k <= hi), np.maximum(k, 1.0) ** (-slope / 2), 0)
    y = np.fft.irfft(a * np.exp(2j * np.pi * rng.random(len(k))) * rng.standard_normal(len(k)), n); return (y / y.std()).astype(F)


def ustd1(y): return ((y - y.mean()) / y.std()).astype(F)


def look(prof, t):
    """Samples a periodic 1D profile at tile coordinate t."""
    n = len(prof); x = (t % 1) * n; i = np.floor(x).astype(np.int32); f = (x - i).astype(F); return prof[i % n] * (1 - f) + prof[(i + 1) % n] * f


def cells_random(ids, seed, m):
    return np.random.default_rng(seed).random(m).astype(F)[ids]


def layers1d(n, seed, count, soft=.15):
    """Periodic 1D profile of `count` beds of uneven thickness; each has its own level (-1..1), with rounded steps between."""
    rng = np.random.default_rng(seed); w = rng.random(count) ** 1.6 + .18; b = np.cumsum(w) / w.sum(); lv = rng.uniform(-1, 1, count); lv[1::2] = np.abs(lv[1::2]); lv[::2] = -np.abs(lv[::2]) * .8
    x = (np.arange(n) + .5) / n; i = np.searchsorted(b, x) % count; y = lv[i] + rng.normal(size=count)[i] * .25 * (x - b[i]) * count
    s = soft * n / count; f = np.fft.rfft(y) * np.exp(-2 * (np.pi * np.arange(n // 2 + 1) / n * s) ** 2); return np.fft.irfft(f, n).astype(F)


# ---------------------------------------------------------------- tuffrock: Cappadocian tuff, V up
def scatter_discs(cv, k, r0, r1, power, seed, density=None):
    """k random spots: x, y (m) and radius, small ones much more frequent; density: image, relative frequency."""
    g = np.random.default_rng(seed); q = np.zeros((0, 2)); top = None if density is None else float(np.percentile(density, 99.5))
    while len(q) < k:
        c = g.random((k * 4, 2))
        if density is not None: n = density.shape[0]; c = c[density[((1 - c[:, 1]) * n).astype(int) % n, (c[:, 0] * n).astype(int) % n] > g.random(len(c)) * top]
        q = np.concatenate([q, c])
    return q[:k] * cv.size, r0 + (r1 - r0) * g.random(k) ** power, g


def tuffrock(draft=False, compose=False):
    size = tk.LIB['tuffrock'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 61); pn = 2 * math.pi
    # massive, soft rock: rounded lumps, a few weak beds that come and go (V up), shallow run-off grooves
    bend = cv.spectral(1, 2.6, 1, 6, ax=1.7) * .11 + cv.spectral(2, 2.2, 5, 24, ax=2.2) * .020; t = cv.v + bend / size; fade = .15 + .85 * smooth(-.6, 1.3, cv.spectral(15, 2.2, 1, 6, ax=1.4))
    bed = look(ustd1(layers1d(4096, 3, 13, .40)), t) * fade; ru, rv = cv.warp(.05, .7, 30, 2); rill = cv.at(cv.spectral(6, 2.0, 6, 40, ay=4.0), ru, rv) * (.4 + .6 * smooth(-1, 1, cv.spectral(5, 2.4, 1, 6)))
    H = cv.spectral(7, 3.0, 2, 9) * .020 + bed * .0065 + rill * .0024 + cv.spectral(8, 2.3, 8, 70) * .0046
    # the hardened skin flakes off in thin sheets and shows the fresh, paler rock below
    a = cv.band(31, .62, 2.6) * .75 + cv.spectral(32, 1.7, 8, 200) * .55 + bed * .30; b = cv.band(33, .30, 2.4) * .8 + cv.spectral(34, 1.6, 14, 240) * .5
    skin = lambda w: smooth(-.10, -.10 + w, a); s1, s2 = skin(.07), smooth(.75, .83, b) * skin(.07); H = H + s1 * .0055 + s2 * .0030; H = cv.at(H, *cv.warp(.0045, .08, 35, 2)); H = cv.erode(H, 36, .09, .014, 9, soft=.005, keep=.45)
    # pits: rounded bowls where pumice and stones fell out, steep above and open below, gathered in clusters; a few hand-sized ones
    w1, w2 = cv.band(16, .10, 1.8), cv.band(17, .10, 1.8); pit = np.zeros((N, N), F); dens = np.exp(1.5 * cv.spectral(9, 2.2, 2, 16) - .9 * bed - .5 * s1)
    q, R, g = scatter_discs(cv, 1500, .0035, .058, 5.0, 62, dens)
    for (x0, y0), r in zip(q, R):
        ix, X, Y = cv.stamp(x0, y0, r * 2.2); e = g.uniform(1.0, 1.7); x, y = X + w1[ix] * r * .22, Y + w2[ix] * r * .22; d = np.hypot(x / e, np.where(y > 0, y * 1.25, y * .85)) / r
        pit[ix] = np.maximum(pit[ix], np.maximum(1 - d * d, 0) ** .8 * r * g.uniform(.35, .62))
    # clasts: angular bits of dark lava and pale pumice, flush with the surface or standing out a little
    clast = np.zeros((N, N), F); cid = np.zeros((N, N), np.int32); q, R, g = scatter_discs(cv, 1100, .0035, .026, 4.0, 63)
    for i, ((x0, y0), r) in enumerate(zip(q, R)):
        ix, X, Y = cv.stamp(x0, y0, r * 1.7); th = g.random() * pn; e = g.uniform(1.0, 1.7); x = X * math.cos(th) + Y * math.sin(th); y = Y * math.cos(th) - X * math.sin(th); an = np.arctan2(y, x)
        d = np.hypot(x / e, y) * math.sqrt(e) / (r * (1 + .13 * np.sin(3 * an + i) + .09 * np.sin(5 * an + i * 2.3))); c = np.sqrt(np.maximum(1 - d ** 4, 0)) * r * g.uniform(.10, .55); m = c > clast[ix]; clast[ix] = np.where(m, c, clast[ix]); cid[ix] = np.where(m, i + 1, cid[ix])
    clast *= pit < .002; cm = smooth(0, .0008, clast)
    # a few thin joints, mostly steep, that fade out
    u, v = cv.warp(.045, .9, 10, 2); _, e1, _ = cv.worley(cv.jitter_points(5, 3, 11, .95), u, v, ax=1, ay=1.9); crack = (1 - smooth(.0005, .0060, e1 * np.clip(1 + .6 * cv.band(12, .08), .4, 3))) * smooth(.45, 1.5, cv.spectral(13, 2.4, 2, 9))
    grain = cv.spectral(14, 1.0, 120, 460); H = H - pit + clast - crack * .008 + grain * .00034 + cv.spectral(18, 1.6, 50, 300) * .00070
    ao = cv.ao(H, .14, 14, 10) * .5 + cv.ao(H, .035, 10, 6) * .5; cav = np.clip(cv.cavity(H, .03), -3, 3); edge = np.clip(cv.cavity(H, .007), -3, 3)
    # colour: fresh rock cream to ivory, the old skin grey-beige; faint warm and yellow clouds, no stripes
    tone = cv.spectral(21, 2.0, 2, 120) * .62 + bed * .28 + cv.spectral(24, 1.4, 24, 300) * .42 + edge * .30 + cav * .20
    fresh = ramp(tone, [(-2.6, '#c3a684'), (-1.2, '#d3ba9a'), (0, '#e0cbae'), (1.2, '#eadbc3'), (2.6, '#f3e8d6')]); old = ramp(tone + cv.spectral(25, 1.8, 6, 60) * .35, [(-2.6, '#a48c71'), (-1.2, '#b9a287'), (0, '#cbb69b'), (1.2, '#d8c6ae'), (2.6, '#e4d6c2')])
    c = mix(fresh, old, smooth(-.10, .30, a) * (.62 + .38 * s2)); hue = cv.spectral(28, 2.2, 2, 30); c = mix(c, c * (lin('#dbb094') / lin('#d8c2a6')), smooth(.2, 2.0, hue) * .55); c = mix(c, c * (lin('#dcbf8a') / lin('#d8c5a4')), smooth(.2, 2.0, -hue) * .50)
    # run-off: thin grey-brown streaks that start at ledges and pits
    src = sat(pit / .016) + smooth(-.6, -2.4, cav) * .5; m = 512; d = tk.resize(src, m); acc = np.zeros(m); D = np.zeros((m, m), F)
    for _ in range(2):
        for r in range(m): acc = np.maximum(acc * .982, d[r]); D[r] = acc
    drip = cv.at(D, cv.u + cv.band(26, .06) * F(.0016), cv.v) * smooth(.2, 1.8, cv.spectral(27, 1.1, 40, 260, ay=8) * .8 + cv.spectral(29, 1.6, 6, 40, ay=3) * .6); c = mix(c, c * lin('#9c8a78') / lin('#cdbca6'), sat(cv.blur(drip, .004)) * .55)
    pal = np.array([lin(h) for h in ('#efe4d0', '#e9dcc4', '#d8bfa4', '#8d776a', '#6f625a', '#a5786a', '#b89c86')]); kind = np.random.default_rng(64).choice(7, len(R) + 1, p=(.24, .18, .20, .12, .08, .07, .11))[cid]; c = mix(c, pal[kind] * np.exp(cv.spectral(37, 1, 60, 400) * .10)[..., None], cm * .85)
    c = mix(c, c * np.array([.80, .69, .60], F), smooth(.0015, .020, pit) * .50); c = mix(c, lin('#8a6c55'), crack * .55); c = c * np.exp(grain * .035)[..., None]
    rough = sat(.97 - .10 * cm); tk.finish('tuffrock', cv, H, c, rough, ao=ao, cavity=.60, sharpen=.2, evenness=(.12, .55))


# ---------------------------------------------------------------- rock: grey mountain rock, broken along two joint directions
def flakes(cv, k, w, l, slope, seed, rot, gate=None, steep=(.35, 1.0), tilt=.12, side=(.35, 1.4), dirs=(.50, .70, .85)):
    """Random chips for Canvas.chisel(): floors w (m) long, risers l (m) wide, floor slope from `slope`. Risers face along or across the
    bedding, which is turned by rot; dirs: cumulative shares of the four directions (down, up, right, left). gate: image 0..1, where chips may start."""
    g = np.random.default_rng(seed); q = np.zeros((0, 2))
    while len(q) < k:
        c = g.random((k * 3, 2))
        if gate is not None: n = gate.shape[0]; c = c[gate[((1 - c[:, 1]) * n).astype(int) % n, (c[:, 0] * n).astype(int) % n] > g.random(len(c))]
        q = np.concatenate([q, c])
    q = q[:k] * cv.size; t = g.random(k); base = np.where(t < dirs[0], -math.pi / 2, np.where(t < dirs[1], math.pi / 2, np.where(t < dirs[2], 0, math.pi)))
    f = g.random(k) ** 1.6; ww = w[0] + (w[1] - w[0]) * f
    return dict(x=q[:, 0], y=q[:, 1], dir=base + rot + g.normal(size=k) * .30, w=ww, l=l[0] + (l[1] - l[0]) * g.random(k) ** 1.4, d=ww * g.uniform(*slope, k),
                tilt=g.normal(size=k) * tilt, steep=g.uniform(*steep, k), side=g.uniform(*side, k), skew=g.normal(size=k) * .5)


def edgy(cv, H, r):
    """0..1: how broken the relief is within about r metres."""
    return norm01(cv.blur(np.hypot(*cv.grad(H)), r), 5, 97)


def crust(cv, seed, wl, cover, fine=.35):
    """Lichen-like cover: patches of about wl metres with a crumbly rim. Returns (mask 0..1, density inside the patches)."""
    a = cv.band(seed, wl, 2.2) * .8 + cv.spectral(seed + 1, 1.5, cv.size / wl * 1.5, cv.size / wl * 30) * .55 + cv.spectral(seed + 2, .7, cv.size / .03, cv.size / .006) * fine
    t = np.quantile(a[::4, ::4], 1 - cover); return smooth(t - .04, t + .16, a), smooth(t - .1, t + 1.3, a)


def wander(g, x, y, th, L, w, step, kink):
    """A crack as a polyline (x, y, width factor): runs L metres in direction th with small kinks and some sharp ones, tapered at both ends."""
    n = max(4, int(L / step)); P = [(x, y, w * .25)]; t0 = th
    for i in range(n): th = t0 + (th - t0) * .5 + g.normal() * (kink * 3.2 if g.random() < .22 else kink); x += math.cos(th) * L / n; y += math.sin(th) * L / n; f = (i + 1) / n; P.append((x, y, w * min(1, 5 * f + .2) * (1 - f) ** .5 * g.uniform(.55, 1.25)))
    return np.array(P)


def rock(draft=False, compose=False):
    size = tk.LIB['rock'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 71); rot = -.30
    # big tilted blocks, flakes broken off them (large to small), then weathering: the edges crumble
    zone = smooth(-1, 1.2, cv.spectral(8, 2.2, 3, 12)); ids = np.zeros((N, N), np.int32); n0 = 1
    u, v = cv.warp(.045, 1.2, 1, 2); H, _, _ = cv.facets(cv.jitter_points(5, 8, 4, .95), .16, .045, .012, 4, u, v, 4, 1.7, 1.0, rot)
    W1 = (cv.band(2, .30) * F(.0080), cv.band(3, .30) * F(.0080)); W2 = (cv.band(2, .12) * F(.0024), cv.band(3, .12) * F(.0024))
    for k, w, l, sl, sd, W in ((22, (.50, 1.2), (.7, 1.9), (.06, .13), 11, W1), (110, (.18, .55), (.25, 1.1), (.07, .17), 12, W1), (300, (.06, .20), (.10, .50), (.07, .18), 13, W2)):
        gate = None if k < 200 else .20 + .80 * edgy(cv, H, .03) * (.4 + .6 * zone); cv.chisel(H, flakes(cv, k, w, l, sl, sd, rot, gate), W, ids, n0); n0 += k
    H = ((H - cv.blur(H, .35) * .65) * .70).astype(F)
    u, v = cv.warp(.007, .12, 22, 2); h3, _, i3 = cv.facets(cv.jitter_points(48, 70, 6, .95), .14, .0030, .002, 6, u, v, 4, 1.5, 1.0, rot)
    H = cv.at(H, *cv.warp(.0060, .10, 35, 2)); H = cv.erode(H, 31, .13, .026, 14, soft=.006, keep=.3); H = cv.at(H + h3 * (.2 + .7 * zone), *cv.warp(.0022, .035, 36, 2)); H = cv.erode(H, 32, .045, .0065, 8, soft=.004, keep=.5)
    # joints: a few long cracks along the two directions, many short hairlines
    g = np.random.default_rng(72); turn = lambda p, spread_: (rot if g.random() < p else rot + math.pi / 2 * .92) + g.normal() * spread_ + math.pi * (g.random() < .5)
    long_ = [wander(g, *(g.random(2) * size), turn(.6, .16), g.uniform(.6, 1.9), g.uniform(.5, 1), .05, .13) for _ in range(12)]; hair = [wander(g, *(g.random(2) * size), turn(.5, .40), g.uniform(.10, .55), g.uniform(.3, 1), .025, .16) for _ in range(90)]
    D1, w1 = cv.polylines(long_, .022); D2, w2 = cv.polylines(hair, .008); n1 = cv.band(15, .02) * F(.0012)
    c1 = (1 - smooth(.0010, .0078, (D1 + n1) / np.maximum(w1, .1))) * smooth(0, .15, w1); c2 = (1 - smooth(.0004, .0030, (D2 + n1 * .4) / np.maximum(w2, .15))) * smooth(0, .2, w2); H = H - c1 * .020 - c2 * .0040
    # grain and pits of the stone
    grain = cv.spectral(16, 1.0, 110, 480); pits = np.clip(-cv.spectral(17, 1.2, 60, 330) - 1.6, 0, 2); H = H + cv.spectral(18, 1.9, 20, 300) * .00075 + grain * .00022 - pits * .0016
    ao = cv.ao(H, .20, 14, 10) * .5 + cv.ao(H, .040, 10, 6) * .5; cav = np.clip(cv.cavity(H, .035), -3, 3); edge = np.clip(cv.cavity(H, .007), -3, 3); r1 = np.random.default_rng(19).random(n0 + 1).astype(F)[ids]
    # colour: grey stone in lighter and darker, warmer and cooler areas; ridges are rubbed pale, dust and rust sit in the hollows
    area = ustd(cv.spectral(21, 2.2, 3, 200) + (r1 - .5) * 1.1); tone = area * .80 + edge * .30 + cav * .34 + cv.spectral(22, 1.2, 40, 420) * .30 + grain * .12
    c = ramp(tone, [(-2.6, '#58554f'), (-1.2, '#75716a'), (0, '#918d85'), (1.2, '#aba69c'), (2.6, '#c6c0b4')]); hue = ustd(cv.spectral(23, 2.0, 3, 60) + (cells_random(i3, 20, 48 * 70) - .5) * .8)
    c = mix(c, c * (lin('#a98d6b') / lin('#918d85')), smooth(.2, 2.0, hue) * .50); c = mix(c, c * (lin('#868d92') / lin('#918d85')), smooth(.1, 1.8, -hue) * .60)
    c = mix(c, c * (lin('#7a6046') / lin('#9a948a')), smooth(-.2, -2.0, cav + cv.band(24, .05) * .35) * .60); c = mix(c, lin('#39332d'), sat(c1 * .9 + c2 * .5) * .75); c = mix(c, c * .72, sat(pits) * .6)
    # lichen: thin crusts in a few colonies, on open stone only
    op = smooth(.50, .82, ao); L1, k1 = crust(cv, 30, .30, .13); L2, k2 = crust(cv, 34, .16, .060); L3, k3 = crust(cv, 38, .22, .030); L1, L2, L3 = L1 * op, L2 * op, L3 * op
    c = mix(c, ramp(k1 + cv.band(42, .012) * .10, [(0, '#949b86'), (.6, '#b6bba6'), (1, '#cbceba')]), L1 * .72); c = mix(c, ramp(k2, [(0, '#55564e'), (1, '#66665c')]), L2 * .55); c = mix(c, ramp(k3, [(0, '#9a7b3c'), (1, '#b7974e')]), L3 * .55)
    H = H + (L1 * k1 + L3 * k3) * .0007; rough = sat(.90 + .08 * L1 + .06 * (1 - ao) - .10 * smooth(.6, 2, edge)); tk.finish('rock', cv, H, c, rough, ao=ao, cavity=.62, sharpen=.2, evenness=(.14, .55, .6))


# ---------------------------------------------------------------- snow: wind-packed, with sastrugi; wind blows along +U
def snow(draft=False, compose=False):
    size = tk.LIB['snow'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 81); rng = np.random.default_rng(81)

    def slab(seed, lo, hi, ax, t0, tail, A):
        """Wind-packed layer: the noise above the threshold, with a rim that is crisp in some places and melts into the snow in others, and a soft tail downwind (+x)."""
        soft = .34 + 1.6 * smooth(-1.2, 1.1, cv.spectral(seed + 70, 2.4, 3, 12)); n = cv.spectral(seed, 2.3, lo, hi, ax=ax) + cv.spectral(seed + 50, 1.7, hi, hi * 6, ax=ax) * .15; m = smooth(0, 1, (n - t0) / soft); y = m[:, -1].copy(); T = np.zeros_like(m); f = F(np.exp(-size / N / tail))
        for x in range(2 * N): i = x % N; y = np.maximum(m[:, i], y * f); T[:, i] = y
        return np.maximum(m, cv.blur(T, .016) * .85) * A
    lay = slab(11, 3, 12, 1.5, .25, .30, .0115) + slab(12, 6, 26, 1.7, .55, .14, .0065) + slab(13, 14, 60, 1.7, .95, .05, .0026)
    lay = cv.erode(lay, 14, .040, .0010, steps=6, width=1.2, soft=.005, keep=.45)
    # loose snow between the slabs: faint wind ripples in some places, soft lumps and grain everywhere
    ph = cv.u * 34 * 2 * math.pi + cv.band(21, .45) * F(1.7) + cv.band(22, .16) * F(.60); r = (np.sin(ph) + .28 * np.sin(2 * ph + .9)) * smooth(.1, 1.7, cv.spectral(23, 2.2, 2, 10)) * smooth(.010, .002, lay)
    lump = cv.spectral(7, 1.7, 22, 170, ax=1.5); g1 = cv.spectral(9, .5, 110, 340)
    H = cv.spectral(8, 3.0, 2, 8, ax=1.3) * .0085 + lay + cv.blur(r, .004) * .0010 + lump * .00060 + g1 * .00030
    k = 420; q = rng.random((k * 8, 2)); gx, _ = cv.grad(cv.blur(lay, .008)); w = np.maximum(gx, 0); w = w / np.percentile(w, 99); sel = w[((1 - q[:, 1]) * N).astype(int) % N, (q[:, 0] * N).astype(int) % N] + .03 > rng.random(len(q)); q = q[sel][:k]
    for (a, b), r_ in zip(q * size, .0025 + .0080 * rng.random(len(q)) ** 3): ix, X, Y = cv.stamp(a - r_ * 2.5, b, r_ * 1.6); d = np.hypot(X, Y * 1.15) / r_; H[ix] += (1 - smooth(.35, 1.15, d)) * r_ * .55     # crumbs broken off the steps
    ao = cv.ao(H, .16, 14, 10) * .5 + cv.ao(H, .03, 10, 6) * .5; cav = np.clip(cv.cavity(H, .035), -3, 3); hh = tk.ustd(lay)
    t = cav * .34 + hh * .20 + lump * .08 + g1 * .15 + cv.spectral(10, 1.8, 10, 90, ax=2) * .16; c = ramp(t, [(-2.4, '#d2deec'), (-1.0, '#dfe7f0'), (.2, '#e8edf2'), (1.2, '#eef0f2'), (2.4, '#f3f3f2')]); c = mix(c, c * lin('#d2dff0') / lin('#eaeef2'), sat((1 - ao) * 1.6) * .70)
    # roughness: hard wind crust shines a little, loose snow does not, single crystals glint
    spark = np.kron(np.random.default_rng(5).random((512, 512)) > .985, np.ones((N // 512,) * 2)).astype(F)
    rough = sat(.98 - .13 * smooth(-.2, 1.4, hh) - .05 * smooth(0, 2, lump) - spark * .34); tk.finish('snow', cv, H, c, rough, ao=ao, cavity=.30, sharpen=.15, evenness=(.08, .6), nstrength=.80)


# ---------------------------------------------------------------- ice: old glacier ice, cracks at several depths
def ice(draft=False, compose=False):
    size = tk.LIB['ice'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 91); g = np.random.default_rng(92); pi2 = 2 * math.pi
    # cracks: a few long ones with branches, shorter ones between, many hairlines
    big, mid, hair = [], [], []
    for _ in range(9):
        P = wander(g, *(g.random(2) * size), g.random() * pi2, g.uniform(1.0, 2.8), 1.0, .07, .09); big.append(P)
        for j in g.integers(2, len(P) - 2, g.integers(1, 5)): th = math.atan2(*(P[j + 1] - P[j])[1::-1]) + g.choice((-1, 1)) * g.uniform(.35, 1.1); mid.append(wander(g, P[j, 0], P[j, 1], th, g.uniform(.15, .8), .8, .04, .12))
    for _ in range(26): mid.append(wander(g, *(g.random(2) * size), g.random() * pi2, g.uniform(.15, .7), g.uniform(.4, .9), .04, .14))
    for _ in range(210): hair.append(wander(g, *(g.random(2) * size), g.random() * pi2, g.uniform(.04, .26), g.uniform(.3, 1), .02, .18))
    n1 = cv.band(5, .012) * F(.0004); line = lambda L, w: (lambda D, W: (1 - smooth(w * .35, w * 1.25, (D + n1) / np.maximum(W, .1))) * smooth(0, .15, W))(*cv.polylines(L, w * 4))
    l1, l2, l3 = line(big, .0042), line(mid, .0028), line(hair, .0016)
    # a crack is a sheet that goes down into the ice: seen from above it shows as a pale curtain beside the line
    def curtain(l, deep, dx, dy, seed):
        out = np.zeros_like(l); n = int(deep / size * N / 1.5); tear = smooth(-.9, 1.3, cv.spectral(seed, 1.8, 8, 160)); m = cv.blur(l, .0010)
        for i in range(1, n + 1): f = i / n; out = np.maximum(out, np.roll(m, (int(round(-dy * i * 1.5)), int(round(dx * i * 1.5))), (0, 1)) * (1 - f) ** 1.3)
        return out * tear
    veil = np.maximum(curtain(l1, .120, .80, .60, 11), curtain(l2, .060, .80, .60, 12) * .75)
    # large pieces of ice of different clarity, bounded by old healed fractures
    u, v = cv.warp(.013, .5, 13, 2); p1 = cv.jitter_points(8, 8, 14, .98); _, e1, i1 = cv.worley(p1, u, v, 3, 1.6, 1.0, .5); block = cells_random(i1, 94, 64) - .5; heal = (1 - smooth(.001, .010, e1)) * smooth(-.6, 1.2, cv.spectral(17, 2.0, 3, 20))
    # bubbles in milky clusters, clear dark windows in between
    clear = cv.spectral(15, 2.2, 2, 24); bub, k = np.zeros((N, N), F), 2600; dens = np.exp(1.6 * cv.spectral(16, 2.0, 3, 30)); q, R, g2 = scatter_discs(cv, k, .0018, .0130, 3.6, 93, dens)
    for (x0, y0), r in zip(q, R): ix, X, Y = cv.stamp(x0, y0, r * 1.6); d = np.hypot(X, Y) / r; bub[ix] = np.maximum(bub[ix], (1 - smooth(.72, 1.05, d)) * (.45 + .55 * smooth(.25, .95, d)) * g2.uniform(.25, .9))
    # wind-blown snow that has frozen on, thin at the rim
    a = cv.band(21, .60, 2.4, ax=1.8) * .6 + cv.spectral(22, 1.5, 6, 220, ax=2.2) * .75; dust = smooth(.90, 1.9, a + cv.spectral(23, .9, 60, 400) * .24); film = smooth(-.7, 1.6, a + cv.spectral(24, 1.4, 20, 300) * .3)
    H = cv.spectral(1, 3.0, 2, 7) * .0050 + cv.spectral(2, 2.6, 7, 40) * .0009 + cv.spectral(3, 1.8, 30, 300) * .00012 - l1 * .0011 - l2 * .0005 + dust * (.0030 + cv.spectral(25, 1.6, 16, 200) * .0006)
    ao = cv.ao(H, .08, 12, 8); tone = clear * .34 + block * 1.25 + cv.spectral(26, 1.5, 8, 260, ax=2.0) * .46
    c = ramp(tone, [(-2.4, '#5d8ea6'), (-1.1, '#7dabc0'), (0, '#99c1d1'), (1.1, '#b2d1dd'), (2.4, '#cbe1e9')]); c = mix(c, c * (lin('#9dcbc9') / lin('#a6c9d6')), smooth(.2, 1.8, cv.spectral(27, 2.2, 2, 12)) * .45)
    white = lin('#e9f2f6'); c = mix(c, white, film * .16 + heal * .34); c = mix(c, white, veil * .85); c = mix(c, white, bub * .60); c = mix(c, white, sat(l1 * .95 + l2 * .85 + l3 * .60)); c = mix(c, lin('#e6eef4') * np.exp(cv.spectral(28, 1.2, 20, 300) * .025)[..., None], dust * .92)
    rough = sat(.46 + .10 * film + .42 * dust + .16 * sat(l1 + l2 + l3) + cv.spectral(29, 1.5, 12, 200) * .035); tk.finish('ice', cv, H, c, rough, ao=ao, cavity=.25, sharpen=.15, evenness=(.12, .5))
