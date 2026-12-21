"""Rock, snow and ice: tuffrock, rock, snow, ice. Pure numpy: warped strata, broken facets, stamped pits, lichen, cracks."""
import math
import numpy as np
import texkit as tk
from texkit import Canvas, F, lin, mix, smooth, sat, norm01, ramp, smin, smax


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
def tuffrock(draft=False, compose=False):
    size = tk.LIB['tuffrock'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 61); rng = np.random.default_rng(61)
    # strata: the vertical coordinate is bent by slow waves; hard beds stand out, soft ones are washed back
    bend = cv.spectral(1, 2.8, 1, 5, ax=1.5) * .070 + cv.spectral(2, 2.4, 4, 16, ax=2.2) * .014; t = cv.v + bend / size; fade = lambda i: .55 + .45 * np.tanh(cv.spectral(i, 2.4, 1, 5, ax=1.2) * 1.2)
    bed = look(ustd1(layers1d(4096, 3, 17, .22)), t); soft = smooth(.3, -1.1, bed); fineb = look(ustd1(layers1d(4096, 4, 74, .22)), t + cv.spectral(5, 2, 6, 40) * F(.0016)) * fade(15)
    ru, rv = cv.warp(.05, .7, 30, 2); rill = cv.at(cv.spectral(6, 2.0, 6, 40, ay=3.6), ru, rv); lump = cv.spectral(7, 3.0, 3, 16); H = lump * .012 + bed * .0125 + fineb * .0030 + rill * .0022 * (.4 + .8 * soft) + cv.spectral(8, 2.1, 16, 130) * .0018
    # erosion pits: rounded bowls, steep on top and open below, gathered in the soft beds; clasts: little stones left standing
    pit = np.zeros((N, N), F); k = 620; q = rng.random((k * 16, 2)); jr, jc = ((1 - q[:, 1]) * N).astype(int) % N, (q[:, 0] * N).astype(int) % N
    dens = np.exp(1.7 * soft + 1.1 * cv.spectral(9, 2.4, 3, 12) - 1.2); q = q[dens[jr, jc] > rng.random(len(q)) * 10][:k]; wx, wy = cv.band(16, .12, 1.5), cv.band(17, .12, 1.5)
    for (a, b), r in zip(q * size, .008 + .060 * rng.random(len(q)) ** 3.6):
        ix, X, Y = cv.stamp(a, b, r * 2.2); e = rng.uniform(1.0, 1.7); x, y = X + wx[ix] * r * .13, Y + wy[ix] * r * .13; d = np.hypot(x / e, np.where(y > 0, y * 1.3, y * .78)) / r
        pit[ix] = np.maximum(pit[ix], np.maximum(1 - d * d, 0) ** .9 * r * rng.uniform(.34, .55))
    clast = np.zeros((N, N), F); cid = np.zeros((N, N), F); k = 760
    for a, b, r in zip(rng.random(k) * size, rng.random(k) * size, .005 + .024 * rng.random(k) ** 3.0):
        ix, X, Y = cv.stamp(a, b, r * 1.7); th = rng.random() * 3.14; e = rng.uniform(1.0, 1.6); x = X * math.cos(th) + Y * math.sin(th); y = -X * math.sin(th) + Y * math.cos(th); an = np.arctan2(y, x)
        d = np.hypot(x / e, y) * math.sqrt(e) / (r * (1 + .10 * np.sin(3 * an + a * 50) + .07 * np.sin(4 * an + b * 70))); c = np.sqrt(np.maximum(1 - d ** 3, 0)) * r * .50; m = c > clast[ix]; clast[ix] = np.where(m, c, clast[ix]); cid[ix] = np.where(m, rng.uniform(.0, 1), cid[ix])
    clast *= pit < .003; cm = smooth(0, .0016, clast)
    # a few thin joints, mostly steep
    u, v = cv.warp(.035, .9, 10, 1); _, e1, _ = cv.worley(cv.jitter_points(6, 4, 11, .9), u + cv.band(18, .05) * F(.0012 / size), v, ax=1, ay=1.8); crack = (1 - smooth(.0004, .0050, e1 * np.clip(1 + .6 * cv.band(12, .08), .4, 3))) * smooth(.3, 1.2, cv.spectral(13, 2.6, 2, 9))
    grain = cv.spectral(14, 1.0, 120, 460); H = H - pit + clast - crack * .007 + grain * .00042; ao = cv.ao(H, .14, 14, 10) * .6 + cv.ao(H, .035, 10, 6) * .4; cav = np.clip(cv.cavity(H, .03), -3, 3)
    # colour: cream, ivory, rose and ochre beds with soft borders that come and go along the wall, run-off stains below pits
    tone = look(prof1d(2048, 21, 4, 18, .8), t + cv.spectral(22, 2, 10, 60) * F(.0016)) * fade(19) + .35 * bed; hue = look(prof1d(2048, 23, 3, 12, .6), t) * fade(20) + .35 * cv.spectral(28, 2.2, 2, 8)
    c = ramp(tone, [(-2.2, '#cfab8f'), (-1.1, '#dabb9b'), (-.1, '#e2caaa'), (.9, '#ead8bc'), (2.2, '#efe2cd')]); c = mix(c, c * (lin('#dcae96') / lin('#dcc6a6')), smooth(.1, 1.9, hue) * .72); c = mix(c, c * (lin('#dcbd88') / lin('#dccaa8')), smooth(.3, 1.9, -hue) * .5)
    c = mix(c, c * (lin('#cba382') / lin('#dcc6a6')), soft * .35); c = c * np.exp(fineb * .040 + cav * .05 + cv.spectral(24, 1.5, 24, 300) * .045 + grain * .03 - .05 * smooth(.3, 1.6, rill))[..., None]
    src = sat(pit / .02) + smooth(.4, 1.6, bed) * .10; m = 512; d = tk.resize(src, m); acc = np.zeros(m); D = np.zeros((m, m), F)
    for _ in range(2):
        for r in range(m): acc = np.maximum(acc * .985, d[r]); D[r] = acc
    drip = cv.at(D, cv.u + cv.band(25, .05) * F(.0016), cv.v) * smooth(.1, 1.7, cv.spectral(26, 1.1, 40, 260, ay=9) * .8 + cv.spectral(29, 1.6, 6, 40, ay=3) * .6); c = mix(c, c * lin('#b89c86') / lin('#d8c2a8'), sat(cv.blur(drip, .004)) * .6)
    pal = np.array([lin(h) for h in ('#efe0c8', '#d9b9a0', '#c4a18c', '#a5938a', '#b79a82', '#e6d2b6')]); c = mix(c, pal[np.minimum((cid * 6).astype(int), 5)] * np.exp(cv.spectral(27, 1, 60, 400) * .08)[..., None], cm * .8)
    c = mix(c, c * np.array([.88, .80, .73], F), smooth(.002, .030, pit) * .45); c = mix(c, lin('#9a7a62'), crack * .5)
    rough = sat(.97 - .10 * cm); tk.finish('tuffrock', cv, H, c, rough, ao=ao, cavity=.55, sharpen=.2, evenness=(.09, .45))


# ---------------------------------------------------------------- rock: grey alpine limestone
def rock(draft=False, compose=False):
    size = tk.LIB['rock'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 71); rng = np.random.default_rng(71); rot = -.32
    u, v = cv.warp(.030, 1.0, 1, 1); wx, wy = cv.band(2, .16) * F(.0035 / size), cv.band(3, .16) * F(.0035 / size); u1, v1 = u + wx, v + wy
    # blocks > slabs > chips: tilted planes at three scales with straight broken edges, longer along the bedding (rot)
    p1 = cv.jitter_points(5, 8, 4, .9); h1, e1, i1 = cv.facets(p1, .15, .034, .006, 4, u1, v1, 4, 1.7, 1.0, rot); r1 = cells_random(i1, 31, len(p1))
    p2 = cv.jitter_points(13, 22, 5, 1.0); h2, e2, i2 = cv.facets(p2, .27, .0110, .0030, 6, u1, v1, 4, 1.9, 1.0, rot + .1); r2 = cells_random(i2, 32, len(p2))
    p3 = cv.jitter_points(38, 60, 7, 1.0); h3, e3, i3 = cv.facets(p3, .26, .0034, .0016, 8, u1, v1, 4, 1.6, 1.0, rot - .15); r3 = cells_random(i3, 33, len(p3))
    # bedding: thin ledges running through each block (integer slope 1:3 keeps them periodic), shifted from block to block
    t = 3 * cv.v + cv.u + r1 * .37 + cv.spectral(9, 2.6, 2, 9) * F(.012); beds = look(ustd1(layers1d(4096, 9, 19, .06)), t); bm = smooth(-.2, .9, cv.spectral(10, 2.2, 3, 14) + (r1 - .5) * 2)
    chip = smooth(-.7, .8, cv.spectral(11, 2.2, 4, 18) + (r2 - .5) * 1.5); chip2 = smooth(-.2, 1.1, cv.spectral(12, 2.0, 6, 30) + (r3 - .5) * 1.2)
    H = h1 + beds * .0075 * bm + h2 * (.25 + .75 * chip) + h3 * chip2 + cv.spectral(13, 1.7, 30, 300) * .00085
    # fractures follow some block borders, thinner cracks some slab borders
    wide = np.clip(1 + .8 * cv.band(14, .16), .25, 3); f1 = (1 - smooth(.001, .0105, e1 / wide)) * smooth(-.6, .5, cv.spectral(15, 2.4, 3, 9)); f2 = (1 - smooth(.0005, .0042, e2 / wide)) * smooth(.3, 1.2, cv.spectral(16, 2.2, 4, 16)); H = H - f1 * .040 - f2 * .011
    for r in (.0025, .004, .0025): B = cv.blur(H, r); H = np.where(H > B, H * .5 + B * .5, H)      # weathering rounds the edges, not the cracks
    pits = np.clip(-cv.spectral(17, 1.2, 60, 330) - 1.6, 0, 2); H = H - pits * .0020 + cv.spectral(18, 1.0, 130, 480) * .00032
    ao = cv.ao(H, .16, 14, 10) * .55 + cv.ao(H, .035, 10, 6) * .45; cav = np.clip(cv.cavity(H, .02), -3, 3); edge = np.clip(cv.cavity(H, .006), -3, 3); st = cv.spectral(35, 2.0, 3, 22)
    tone = (r1 - .5) * .8 + (r2 - .5) * 1.25 * chip + (r3 - .5) * .8 * chip2 + beds * .22 * bm + cv.spectral(34, 1.8, 10, 260) * .34 + edge * .24 + cav * .10
    c = ramp(tone, [(-2.2, '#62605d'), (-1.0, '#777570'), (0, '#8f8c85'), (1.0, '#a8a49b'), (2.2, '#c2bdb2')]); c = mix(c, c * (lin('#a08c74') / lin('#8c8982')), smooth(.2, 1.9, st + (r2 - .5) * 1.8) * .42); c = mix(c, c * (lin('#848889') / lin('#8c8982')), smooth(.2, 1.9, -st + (r1 - .5) * 1.5) * .5)
    c = mix(c, lin('#4b453e'), sat(f1 + f2 * .7) * .7); c = mix(c, c * .75, sat(pits) * .5)
    _, ev, _ = cv.worley(cv.jitter_points(5, 6, 36, 1), u1, v1, ax=2.6, ay=1, rot=1.15); vein = (1 - smooth(.0006, .0048, ev / np.clip(1 + .8 * cv.band(37, .2), .3, 3))) * smooth(.2, 1.2, cv.spectral(38, 2.4, 3, 12)); c = mix(c, lin('#d2cdc1'), vein * .6)
    # lichen: crusty round spots in colonies, avoiding fresh fractures
    L = np.zeros((N, N), F); K = np.zeros((N, N), np.int32); col = np.array([lin(h) for h in ('#a9ae93', '#bcbea9', '#8f9679', '#b8923f', '#565750', '#c9cbbb')]); k = 1100; field = tk.resize(cv.spectral(39, 2.0, 3, 14), 256); wob = cv.band(40, .018); fine = cv.band(41, .006)
    for a, b, r, ty in zip(rng.random(k) * size, rng.random(k) * size, .010 + .058 * rng.random(k) ** 3.0, rng.choice(6, k, p=[.30, .24, .20, .08, .08, .10])):
        if field[int((1 - b / size) * 256) % 256, int(a / size * 256) % 256] + rng.normal() * .5 < .35: continue
        ix, X, Y = cv.stamp(a, b, r * 1.7); d = np.hypot(X, Y) / r + wob[ix] * .20 + fine[ix] * .09; m = (1 - smooth(.80, 1.0, d)) * (.45 + .55 * smooth(.15, .8, d)); m = m * smooth(-1.6, .2, fine[ix] + .9); n = m > L[ix]; L[ix] = np.where(n, m, L[ix]); K[ix] = np.where(n, ty, K[ix])
    L = L * smooth(.45, .75, ao); c = mix(c, col[K] * np.exp(fine * .10)[..., None], L * .80); H = H + L * .0009; c = mix(c, lin('#665947'), smooth(.55, .30, ao) * smooth(-.4, .8, cv.spectral(42, 1.8, 8, 60)) * .45)
    rough = sat(.90 + .08 * L + .06 * (1 - ao) - .10 * smooth(.6, 2, edge)); tk.finish('rock', cv, H, c, rough, ao=ao, cavity=.62, sharpen=.2, evenness=(.09, .5), nstrength=.84)


# ---------------------------------------------------------------- snow: wind-packed, with sastrugi; wind blows along +U
def snow(draft=False, compose=False):
    size = tk.LIB['snow'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 81); rng = np.random.default_rng(81)
    wx, wy = cv.band(1, .34, 2.0) * F(.024) + cv.band(2, .11) * F(.0040), cv.band(3, .34, 2.0) * F(.014) + cv.band(4, .11) * F(.0028)

    def tongues(fx, fy, w, L, A, nose, seed):
        """Sastrugi: overlapping tongues of hard snow with a crisp rounded nose against the wind and a long tail that melts away downwind."""
        g = np.random.default_rng(seed); out = np.zeros((N, N), F); P = cv.jitter_points(fx, fy, seed, 1.0, brick=True) * size
        for (a, b), k in zip(P, g.random((len(P), 5))):
            ww, ll, aa = w * (.55 + .95 * k[0]), L * (.55 + .9 * k[1]), A * (.35 + .9 * k[2] ** 1.5); th = (k[3] - .5) * .34; R = min(ll * 2.6, size * .49); ix, X, Y = cv.stamp(a + ll * 1.1, b, R)
            X = X + F(ll * 1.1) + wx[ix]; Y = Y + wy[ix]; x, y = X * math.cos(th) + Y * math.sin(th), -X * math.sin(th) + Y * math.cos(th); q = y / ww; s_ = x - np.abs(q) ** 2.0 * ww * (1.7 + 1.7 * k[4])
            h = aa * smooth(0, nose * (.6 + .8 * k[4]), s_) * np.exp(-np.maximum(s_, 0) / ll - (q * .60) ** 2); e = sat(np.minimum(R - np.abs(X - F(ll * 1.1)), R - np.abs(Y)) / (R * .25)); out[ix] = np.maximum(out[ix], h * e)
        return out
    zone = smooth(-1.0, .8, cv.spectral(6, 2.2, 3, 9, ax=1.5)); big = cv.blur(tongues(5, 11, .135, .52, .030, .060, 11), .006) * (.30 + .70 * zone); mid = cv.blur(tongues(12, 25, .055, .22, .0095, .026, 12), .003); fine = tongues(30, 56, .023, .075, .0026, .011, 13)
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
