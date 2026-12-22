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
    g = np.random.default_rng(72); long_, hair = [], []
    def run(a, b, th, L, w, step, kink, out):
        n = max(4, int(L / step)); P = [(a, b, w * .25)]; t0 = th
        for i in range(n): th = t0 + (th - t0) * .5 + g.normal() * (kink * 3.2 if g.random() < .22 else kink); a += math.cos(th) * L / n; b += math.sin(th) * L / n; f = (i + 1) / n; P.append((a, b, w * min(1, 5 * f + .2) * (1 - f) ** .5 * g.uniform(.55, 1.25)))
        out.append(np.array(P))
    for i in range(12): run(*(g.random(2) * size), (rot if g.random() < .6 else rot + math.pi / 2 * .92) + g.normal() * .16 + math.pi * (g.random() < .5), g.uniform(.6, 1.9), g.uniform(.5, 1), .05, .13, long_)
    for i in range(90): run(*(g.random(2) * size), (rot if g.random() < .5 else rot + math.pi / 2 * .92) + g.normal() * .4 + math.pi * (g.random() < .5), g.uniform(.10, .55), g.uniform(.3, 1), .025, .16, hair)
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
    wx, wy = cv.band(1, .34, 2.0) * F(.024) + cv.band(2, .11) * F(.0040), cv.band(3, .34, 2.0) * F(.014) + cv.band(4, .11) * F(.0028)

    def tongues(fx, fy, w, L, A, nose, seed, lo=.35):
        """Sastrugi: overlapping tongues of hard snow with a crisp rounded nose against the wind and a long tail that melts away downwind."""
        g = np.random.default_rng(seed); out = np.zeros((N, N), F); P = cv.jitter_points(fx, fy, seed, 1.0, brick=True) * size
        for (a, b), k in zip(P, g.random((len(P), 5))):
            ww, ll, aa = w * (.55 + .95 * k[0]), L * (.55 + .9 * k[1]), A * (lo + (1.25 - lo) * k[2] ** 1.5); th = (k[3] - .5) * .34; R = min(ll * 2.6, size * .49); ix, X, Y = cv.stamp(a + ll * 1.1, b, R)
            X = X + F(ll * 1.1) + wx[ix]; Y = Y + wy[ix]; x, y = X * math.cos(th) + Y * math.sin(th), -X * math.sin(th) + Y * math.cos(th); q = y / ww; s_ = x - np.abs(q) ** 2.0 * ww * (1.7 + 1.7 * k[4])
            h = aa * smooth(0, nose * (.6 + .8 * k[4]), s_) * np.exp(-np.maximum(s_, 0) / ll - (q * .60) ** 2); e = sat(np.minimum(R - np.abs(X - F(ll * 1.1)), R - np.abs(Y)) / (R * .25)); out[ix] = np.maximum(out[ix], h * e)
        return out
    zone = smooth(-1.0, .8, cv.spectral(6, 2.2, 3, 9, ax=1.5)); big = cv.blur(tongues(5, 11, .150, .56, .025, .105, 11, .50), .009) * (.35 + .65 * zone); mid = cv.blur(tongues(12, 25, .058, .24, .0080, .044, 12), .0045); fine = tongues(30, 56, .023, .075, .0024, .013, 13)
    gate = smooth(-1.1, .9, cv.spectral(5, 2.4, 3, 14, ax=1.8)); streak = cv.spectral(7, 1.9, 9, 130, ax=5); g1 = cv.spectral(9, .6, 110, 330)
    H = big + mid * (.35 + .75 * gate) + fine * (.25 + .85 * (1 - gate) + .3 * gate) + streak * .0007 + g1 * .00032 + cv.spectral(8, 3.0, 2, 8) * .008
    k = 900; q = rng.random((k * 6, 2)); gx, _ = cv.grad(cv.blur(big + mid, .006)); w = np.maximum(gx, 0); w = w / np.percentile(w, 99); sel = w[((1 - q[:, 1]) * N).astype(int) % N, (q[:, 0] * N).astype(int) % N] + .04 > rng.random(len(q)); q = q[sel][:k]
    for (a, b), r in zip(q * size, .0022 + .0075 * rng.random(len(q)) ** 3): ix, X, Y = cv.stamp(a - r * 1.5, b, r * 1.5); d = np.hypot(X, Y * 1.15) / r; H[ix] += np.sqrt(np.maximum(1 - d * d, 0)) * r * .7   # crumbs broken off the noses
    ao = cv.ao(H, .16, 14, 10) * .5 + cv.ao(H, .03, 10, 6) * .5; cav = np.clip(cv.cavity(H, .035), -3, 3); hh = tk.ustd(big + mid)
    t = cav * .42 + hh * .16 + streak * .10 + g1 * .15 + cv.spectral(10, 1.8, 12, 90) * .14; c = ramp(t, [(-2.4, '#d0ddec'), (-1.0, '#dee6f0'), (.2, '#e7ecf2'), (1.2, '#eef0f2'), (2.4, '#f3f3f2')]); c = mix(c, c * lin('#d2dff0') / lin('#eaeef2'), sat((1 - ao) * 1.6) * .75)
    # roughness: hard wind crust shines a little, loose snow does not, single crystals glint
    spark = np.kron(np.random.default_rng(5).random((512, 512)) > .985, np.ones((N // 512,) * 2)).astype(F)
    rough = sat(.98 - .13 * smooth(-.2, 1.4, hh) - .05 * smooth(0, 2, streak) - spark * .60); tk.finish('snow', cv, H, c, rough, ao=ao, cavity=.30, sharpen=.15, evenness=(.08, .6), nstrength=.80)


# ---------------------------------------------------------------- ice: old glacier ice, cracks at several depths
def ice(draft=False, compose=False):
    size = tk.LIB['ice'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 91); rng = np.random.default_rng(91)

    def cracks(cells, seed, amp, sheet, thick, keep, ax=1.0, rot=0.0):
        """Crack planes seen through the ice: a bright line plus a feathered veil on the side the plane leans to."""
        u, v = cv.warp(amp, .8, seed, 1); u = u + cv.band(seed + 1, .07) * F(.0020 / size); v = v + cv.band(seed + 3, .07) * F(.0020 / size); pts = cv.jitter_points(*cells, seed + 2, .98); D, i, dx, dy = cv.cells(pts, u, v, 3, ax, 1.0, rot)
        e = (D[..., 1] - D[..., 0]) * .5; r = np.random.default_rng(seed).random(len(pts)).astype(F); a, b = r[i[..., 0]], r[i[..., 1]]; key = np.random.default_rng(seed + 9).random((97, 97)).astype(F); on = key[(np.minimum(a, b) * 96.9).astype(int), (np.maximum(a, b) * 96.9).astype(int)]
        vis = smooth(1 - keep, 1.12 - keep, on); hackle = .55 + .45 * np.tanh(cv.spectral(seed + 4, 1.3, 20, 260) * .9); width = sheet * (.3 + 1.5 * (on * 7 % 1)); third = smooth(0, sheet * .5, D[..., 2] - D[..., 1])
        veil = np.where((a > b) ^ ((on * 13 % 1) > .5), np.exp(-(e / width) ** 1.2), 0) * vis * hackle * third; w = thick * (.45 + 1.1 * (on * 5 % 1)) * np.clip(1 + .45 * cv.band(seed + 5, .15), .3, 2); return (1 - smooth(w * .35, w, e)) * vis, veil
    l1, v1 = cracks((4, 5), 10, .035, .085, .0092, .80, 1.35, .5); l2, v2 = cracks((9, 10), 20, .025, .055, .0046, .62, 1.3, -.5); l3, v3 = cracks((17, 19), 30, .018, .034, .0040, .5, 1.2, .2)
    mid = cv.blur(np.maximum(l2 * .85, v2 * .8), .0014); deep = cv.blur(np.maximum(l3 * .8, v3 * .7), .0040)
    cloud = tk.ustd(cv.fbm(4, 5, 41, .56, *cv.warp(.10, .8, 42))); fold = tk.ustd(np.sin(cv.spectral(43, 2.4, 3, 12, ax=2.6, rot=.5) * 3.0) + .5 * cv.spectral(44, 1.8, 9, 90, ax=5, rot=.5))
    bub = np.zeros((N, N), F); field = tk.resize(cloud * .5 + cv.spectral(45, 2, 4, 20), 256)
    for a, b, r in zip(rng.random(9000) * size, rng.random(9000) * size, .0016 + .0060 * rng.random(9000) ** 4):
        if field[int((1 - b / size) * 256) % 256, int(a / size * 256) % 256] < rng.normal() * .5 + .5: continue
        ix, X, Y = cv.stamp(a, b, r * 1.6); d = np.hypot(X, Y) / r; bub[ix] = np.maximum(bub[ix], (1 - smooth(.55, 1.05, d)) * (.45 + .55 * smooth(.2, .8, d)))
    # surface: melt scallops, open cracks, wind scratches, a dusting of frost in the hollows and along the cracks
    _, es, _ = cv.worley(cv.jitter_points(17, 17, 46, 1.0), *cv.warp(.02, .3, 47, 2)); scal = tk.ustd(cv.blur(np.sqrt(np.maximum(es, 0)), .010)); H = cv.spectral(48, 3, 2, 10) * .007 - scal * .0026 + cv.spectral(49, 2.2, 14, 90) * .0005; lines = []
    for _ in range(210): a, b = rng.random(2) * size; th = .35 + rng.normal() * .35; L = rng.uniform(.05, .35); x = np.linspace(-.5, .5, 5) * L; lines.append(np.column_stack([a + x * math.cos(th) + rng.normal() * .004, b + x * math.sin(th) + x * x * rng.normal() * .4, np.sin(np.linspace(.15, 3.0, 5))]))
    ds, ws = cv.polylines(lines, .004); scr = (1 - smooth(.0003, .0020, ds)) * ws; H = H - scr * .0005 - l1 * .0040 - cv.blur(l1, .004) * .003 - l2 * .0008
    grain = cv.spectral(51, 1.7, 14, 260); hollow = tk.ustd(cv.blur(H, .006)); frost = smooth(.3, 2.9, grain * .62 - hollow * .75 + 4.4 * cv.blur(l1, .012) + cv.spectral(50, 1.6, 5, 24) * .50); H = H + frost * .0014 * (1 + .25 * cv.spectral(53, 1.0, 80, 400)); ao = cv.ao(H, .06, 12, 8)
    t = cloud * .44 + fold * .42; c = ramp(t, [(-2.2, '#4a8bb1'), (-1.0, '#6da9c8'), (0, '#93c2d9'), (1.1, '#b5d7e5'), (2.3, '#d3e7ee')]); c = mix(c, lin('#a4d0e1'), sat(deep) * .55); c = mix(c, lin('#c9e2ec'), sat(mid) * .72); c = mix(c, lin('#d6e8ee'), bub * .6)
    c = mix(c, lin('#e6f0f4'), sat(v1) * .72); c = mix(c, lin('#eef4f6'), l1 * .92); c = mix(c, lin('#e9f0f3'), frost * .72); c = mix(c, lin('#c4deea'), scr * .35)
    rough = sat(.40 + .10 * smooth(-1, 1, cloud) + .50 * frost + .30 * scr + .30 * l1 + .05 * cv.spectral(52, 1.6, 10, 200)); tk.finish('ice', cv, H, c, rough, ao=ao, cavity=.25, sharpen=.15, evenness=(.09, .5))
