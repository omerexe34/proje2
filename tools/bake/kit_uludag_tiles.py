"""Ground and rock surfaces of the mountain look (uludag) for tiles.py: trail, trailedge, forestfloor, meadow, earthwall.
The basic structure comes from our own textures in assets/textures, laid twice (one copy turned by 90 degrees) and mixed along a noise so that
no repeat shows; on top stones, needles, leaves, flowers, tyre tracks and roots are drawn one by one."""
import math
import numpy as np
from PIL import Image, ImageDraw
import texkit as tk
from texkit import Canvas, F, lin, mix, ramp, sat, smooth, ustd
from floors import Ground
from relief import at, grain, points, strew

N, FINE = 2048, 4096          # walls, and ground seen from close up


def src(cv, name, seed, k=None, warp=.02):
    """Texture `name` over the whole canvas without a visible repeat → colour, height (unit deviation)."""
    c, n, ao, ro, h = tk.load(name); k = k or max(1, round(cv.size / tk.LIB[name][0])); u, v = cv.warp(warp, 1.6, seed, 1); a = cv.at(c, u * k, v * k), cv.at(ustd(h), u * k, v * k); b = cv.at(c, v * k + .37, -u * k + .61), cv.at(ustd(h), v * k + .37, -u * k + .61); d = cv.at(c, -u * k + .13, -v * k + .29), cv.at(ustd(h), -u * k + .13, -v * k + .29); m = smooth(-.35, .35, cv.band(seed + 1, .9) + .35 * (b[1] - a[1])); q = smooth(.25, .85, cv.band(seed + 2, 1.1) + .35 * (d[1] - a[1])); f = lambda i, w: mix(mix(a[i], b[i], m[..., None] if w else m), d[i], q[..., None] if w else q); return f(0, True), f(1, False)


def tint(c, target, keep=.6):
    """Moves the mean colour of c to the target; keep: how much of the colour variation stays."""
    t = lin(target); m = c.reshape(-1, 3).mean(0); l = tk.lum(c)[..., None] / max(1e-4, float(tk.lum(m[None])[0])); return mix(l * t, c * (t / np.maximum(m, 1e-3)), keep).astype(F)


class Draw:
    """Many small flat shapes with wrap-around: colour, mask, height."""
    def __init__(s, cv): s.cv = cv; s.n = cv.n; s.i = [Image.new('RGB', (s.n, s.n)), Image.new('L', (s.n, s.n)), Image.new('L', (s.n, s.n))]; s.d = [ImageDraw.Draw(q) for q in s.i]

    def poly(s, P, c, z=128):
        q = np.array([(x / s.cv.px, s.n - y / s.cv.px) for x, y in P]); c = tuple(int(255 * max(0, min(1, v)) ** (1 / 2.2)) for v in c)
        for ox in (-s.n, 0, s.n):
            for oy in (-s.n, 0, s.n):
                w = q + (ox, oy)
                if w[:, 0].max() < 0 or w[:, 1].max() < 0 or w[:, 0].min() > s.n or w[:, 1].min() > s.n: continue
                w = [tuple(p) for p in w]; s.d[0].polygon(w, fill=c); s.d[1].polygon(w, fill=255); s.d[2].polygon(w, fill=int(z))

    def needle(s, x, y, a, L, w, c, z=128): d, u = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]); p = np.array([x, y]); b = u * L * .06; s.poly([p - u * w, p + d * L * .5 + b - u * w, p + d * L, p + d * L * .5 + b + u * w, p + u * w], c, z)

    def leaf(s, x, y, a, L, w, c, z=150):
        d, u = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]); p = np.array([x, y]); pr = [(0, 0), (.25, .8), (.5, 1), (.78, .62), (1, 0)]; s.poly([p + d * L * t + u * w * q for t, q in pr] + [p], np.asarray(c) * 1.08, z); s.poly([p + d * L * t - u * w * q for t, q in pr] + [p], np.asarray(c) * .86, z - 12)

    def put(s, H, c, hz, soft=.6):
        """Lays everything drawn on the ground → height, colour (with a small shadow edge)."""
        n = s.n; m = s.cv.blur(np.asarray(s.i[1], F) / 255, soft * s.cv.px); col = (np.asarray(s.i[0], F) / 255) ** 2.2; z = np.asarray(s.i[2], F) / 255; sh = s.cv.blur(np.asarray(s.i[1], F) / 255, 2.2 * s.cv.px); return H + m * (hz * (.35 + z)), mix(c * (1 - .35 * sat(sh * 1.6))[..., None], col, m[..., None])


def stones(cv, H, c, n, r0, r1, pal, seed, sink=.45, where=None, moss=0.):
    """Single stones: rounded, faceted, half sunk in the ground."""
    r = np.random.default_rng(seed); g = cv.band(seed + 3, .012); big = cv.band(seed + 4, .05); H = H.copy(); c = c.copy()
    for i in range(n):
        x, y = r.random(2) * cv.size; R = r0 * (r1 / r0) ** (r.random() ** 2.2)
        if where is not None and r.random() > where[int((1 - y / cv.size) * cv.n) % cv.n, int(x / cv.px) % cv.n]: continue
        ix, X, Y = cv.stamp(x, y, R * 1.5); a = r.uniform(0, 6.28); e = r.uniform(.62, 1.); X, Y = X * math.cos(a) + Y * math.sin(a), (Y * math.cos(a) - X * math.sin(a)) / e; k = r.integers(5, 8); an = np.sort(r.uniform(0, 6.28, k)) + r.uniform(0, 1); d = np.max([(X * math.cos(q) + Y * math.sin(q)) / r.uniform(.74, 1.0) for q in an], 0); rr = np.hypot(X, Y); q = np.maximum(d * .8 + rr * .2, rr * .82) / R; q = np.maximum(0, q + .05 * big[ix]); z = np.sqrt(np.clip(1 - q ** 2.6, 0, 1)); m = smooth(1.0, .90, q); h = H[ix].mean() + R * e * .62 * (z - sink) + R * .10 * (X * math.cos(a * 3) + Y * math.sin(a * 3)) / R; col = lin(pal[r.integers(len(pal))]) * r.uniform(.75, 1.15); w = m * (h > H[ix] - .001); cs = col * (1 + .10 * g[ix] + .10 * big[ix])[..., None] * (.72 + .28 * z)[..., None]
        if moss: cs = mix(cs, lin('#7c9440') * (1 + .2 * g[ix])[..., None], (smooth(-.2, .5, big[ix] + moss - .5) * .9)[..., None])
        rim = smooth(1.35, 1.0, q) * (1 - w); c[ix] = mix(c[ix] * (1 - .38 * rim)[..., None], cs, w[..., None]); H[ix] = mix(H[ix], np.maximum(h, H[ix]), w)
    return H, c


GREY = ('#9a958b', '#aaa498', '#837f78', '#b8b0a0', '#8f8574', '#a08a70')
STONE = ('#93826a', '#a39074', '#7d6e5b', '#b09c7e', '#8a765c', '#9c8364', '#75675a', '#c2b092', '#cdbd9f', '#665a4c')          # warm: they carry the dust of the soil


def needles(cv, dr, n, seed, cols, L=(.018, .034), w=.0011, where=None, pairs=True):
    r = np.random.default_rng(seed); cl = [lin(q) for q in cols]
    for i in range(n):
        x, y = r.random(2) * cv.size
        if where is not None and r.random() > where[int((1 - y / cv.size) * cv.n) % cv.n, int(x / cv.px) % cv.n]: continue
        a = r.uniform(0, 6.28); c = cl[r.integers(len(cl))] * r.uniform(.7, 1.25); l = r.uniform(*L); dr.needle(x, y, a, l, w, c, r.integers(80, 200))


def dirt(cv, seed, loose, hard=0.0, gravel=1.0, base=0.0, tone_='#8c6a4a'):
    """Trodden mountain soil → height, colour: sand and clods that lie loose where nobody rides (loose 0..1, picture), angular gravel sunk into it.
    hard: picture 0..1, pressed smooth by tyres; base: height below everything (their tracks)."""
    g = np.random.default_rng(seed); c, h = src(cv, 'soil', 11); c = tint(c, tone_, .5); a = grain(cv, seed + 1, .003, .010); b = grain(cv, seed + 2, .0020, .0042); soft = 1 - hard; big = cv.band(seed + 4, .5); size = cv.size
    H = (h * soft * F(.0026) + big * F(.005) + cv.band(seed + 5, .10) * F(.0014) * soft + a * F(.00045) * (.4 + .6 * soft) + b * F(.00022) + base).astype(F); c = c * np.exp(a * F(.05) + b * F(.07) + cv.band(seed + 6, .35) * F(.05) + big * F(.05))[..., None]; c = mix(c, tint(c, '#a5855f', .4), smooth(.2, 1.6, big + .3 * cv.band(seed + 7, .06)) * F(.35))
    W = np.zeros((cv.n, cv.n), np.int32); where = sat(loose * soft)
    for n, lo, hi, up in ((300000, .0016, .0034, .5), (60000, .0030, .0070, .55), (6500, .0065, .0150, .6)):                                              # clods in the colour of the soil
        n = int(n * max(.05, float(where.mean())) * 1.6); x, y = points(g, size, n, where, cv); r = lo + (hi - lo) * g.random(n) ** 2; T = np.zeros_like(W); strew(cv, H, T, x, y, at(cv, H, x, y) - r * (1 - up), r, seed + n, sides=7, steep=1.7, tilt=.8, flat=.62); q = np.concatenate([[1.0], np.exp(g.normal(size=n) * .16 - .02)]).astype(F); c = c * q[T][..., None]
    pal = np.array([lin(v) for v in STONE])
    for n, lo, hi, sink in ((30000, .0016, .0040, .52), (9000, .0040, .0100, .50), (1000, .0100, .0230, .60), (90, .022, .042, .70)):                      # stones
        n = int(n * gravel); x, y = points(g, size, n, np.maximum(.30 * soft + .25, where), cv); r = lo + (hi - lo) * g.random(n) ** 1.8; T = np.zeros_like(W); strew(cv, H, T, x, y, at(cv, H, x, y) - r * sink, r, seed + n + 1, sides=4, steep=2.2, tilt=.9, flat=.85, oval=(.58, 1), rag=.55); on = T > 0; q = np.concatenate([[[1, 1, 1]], pal[g.integers(len(pal), size=n)] * np.exp(g.normal(size=(n, 1)) * .15)]).astype(F); c = np.where(on[..., None], q[T] * np.exp(a * F(.05) + b * F(.06))[..., None], c); H = H + on * (a * F(.00020) + cv.band(seed + 8, .012) * F(.0004))
    return H, c


def rocks(cv, H, c, n, r0, r1, seed, where, sink=.55):
    """Stones that have always lain there, some with moss on them → height, colour"""
    g = np.random.default_rng(seed); x, y = points(g, cv.size, n, where, cv); q = r0 + (r1 - r0) * g.random(n) ** 1.6; W = np.zeros((cv.n, cv.n), np.int32); strew(cv, H, W, x, y, at(cv, H, x, y) - q * sink, q, seed + 1, sides=5, steep=1.7, tilt=.8, flat=.85, rag=.42)
    k = np.concatenate([[[1, 1, 1]], np.array([lin(v) for v in STONE])[g.integers(len(STONE), size=n)]]).astype(F); a = grain(cv, seed + 2, .003, .010); b = grain(cv, seed + 3, .0020, .0042); on = W > 0; tuft = smooth(.3, .9, cv.band(seed + 4, .03) + .8 * cv.band(seed + 5, .3))
    cs = mix(k[W] * np.exp(a * F(.07) + b * F(.08) + cv.band(seed + 6, .02) * F(.08))[..., None], lin('#5f7234') * np.exp(b * F(.2) + a * F(.12))[..., None], tuft * F(.9)); return H + on * (a * F(.0004) + tuft * F(.0022)), np.where(on[..., None], cs, c)


def prints(cv, seed, depth=.0036):
    """Tyre tracks along u: a few nearly straight bands that run on from picture to picture → (how hard pressed 0..1, prints of the knobs 0..1, height). A flat groove with soft
    shoulders (a steep edge would only show as a dark line) and the knobs of the tread: two in the middle, two at the sides, row by row."""
    r = np.random.default_rng(seed); y = cv.y; u = cv.u; wear = smooth(-1.0, .7, cv.band(seed + 5, .45, ax=2.5) + .25 * cv.band(seed + 6, .06)); M = np.zeros_like(u); K = np.zeros_like(u); H = np.zeros_like(u); rag = cv.band(seed + 7, .008) * F(.018) + cv.band(seed + 8, .040) * F(.05); crisp = smooth(-1.1, .5, cv.band(seed + 9, .16) + .3 * cv.band(seed + 10, .015)); box = lambda v, w, e: smooth(w + e, w - e, np.abs(v))
    for y0 in (.62, 1.18, 1.60, 1.86, 2.13, 2.52, 3.16):
        yc = y0 + r.uniform(.015, .035) * np.sin(2 * np.pi * u + r.uniform(0, 6.28)) + .004 * np.sin(2 * np.pi * 5 * u + r.uniform(0, 6.28)); w = r.uniform(.025, .030); d = (y - yc) / F(w) + rag; k = r.uniform(.5, 1.) * wear; e = np.abs(d); m = smooth(1.55, .45, e) * k; n = int(r.integers(140, 160)); f = u * n + rag * F(1.2); a, b = (f % 1) - F(.5), ((f + F(.5)) % 1) - F(.5)
        knob = np.maximum(box(e - F(.28), .15, .05) * box(a, .20, .06), box(e - F(.80), .15, .05) * box(b, .24, .06)) * crisp * k; M = np.maximum(M, m); K = np.maximum(K, knob); H = H - m * F(depth) - knob * F(.0052) + np.exp(-((e - 1.7) / .45) ** 2) * k * F(depth * .12)
    return M.astype(F), K.astype(F), H.astype(F)


def pressed(cv, seed, depth=.0036): M, _, H = prints(cv, seed, depth); return M, H          # the tracks without their prints apart


def litter(cv, H, c, dr, lift=.003):
    """Lays needles, leaves and twigs on the ground, a little above it so that they throw shadows."""
    m = np.asarray(dr.i[1], F) / 255; col = (np.asarray(dr.i[0], F) / 255) ** 2.2; z = np.asarray(dr.i[2], F) / 255; m = cv.blur(m, .35 * cv.px); return H + m * (F(lift) * (.35 + z)), mix(c, col, m[..., None])


def trail(seed=901):
    cv = Canvas(FINE, 4.0, seed); M, P, T = prints(cv, 31); big = cv.band(21, 1.3); packed = smooth(1.9, .5, np.abs(cv.y - 2.0) + .12 * big); loose = sat(.18 + .85 * (1 - packed) + .35 * smooth(.3, 1.6, cv.band(22, .35) + .5 * cv.band(23, .08))); H, c = dirt(cv, 41, loose, M * .9, .8, T); c = mix(c, c.reshape(-1, 3).mean(0) * F(1.12), (M * F(.55))[..., None]) * (1 - F(.42) * sat(P * F(1.5)))[..., None]
    dr = Draw(cv); needles(cv, dr, 3600, 51, ('#a8743c', '#8a5a2e', '#c0955a', '#6f7a3a'), (.016, .032), .0009, where=.25 + .75 * (1 - packed)); r = np.random.default_rng(52); [dr.leaf(*(r.random(2) * 4), r.uniform(0, 6.28), r.uniform(.022, .038), .009, lin(('#b98a45', '#8f7a3a', '#9c5f30')[r.integers(3)])) for _ in range(40)]; H, c = litter(cv, H, c, dr); return Ground(cv, H, c, reach=.04)


def moss(cv, H, c, m, seed, lift=.016):
    """A cushion of moss where m (0..1): thousands of small tufts."""
    g = np.random.default_rng(seed); f = cv.band(seed + 1, .012); f2 = cv.band(seed + 2, .035); H = (H + m * (F(lift) + F(.0030) * f2 + F(.0016) * f)).astype(F); n = int(float((m > .3).mean()) * cv.size ** 2 / 7e-6); x, y = points(g, cv.size, n, smooth(.15, .6, m), cv); r = g.uniform(.0014, .0034, n); W = np.zeros((cv.n, cv.n), np.int32); strew(cv, H, W, x, y, at(cv, H, x, y) - r * .3, r, seed, sides=7, steep=1.4, tilt=1.1, flat=.8, rag=.5)
    q = np.concatenate([[.5], sat(.5 + .20 * g.normal(size=n) + .16 * at(cv, f2, x, y))]); t = np.stack([np.interp(q, (0, .5, 1), k) for k in np.array([lin(v) for v in ('#3f5120', '#65783a', '#9aa558')]).T], -1).astype(F); on = W > 0; return H, np.where(on[..., None], t[W], c)


def forestfloor(seed=911):
    cv = Canvas(FINE, 4.0, seed); r = np.random.default_rng(52); c, h = src(cv, 'forestfloor', 11, 2); c = tint(c, '#7a5f3c', .55); big = cv.band(21, 1.1); mid = cv.band(22, .28); a = grain(cv, 1, .003, .010); b = grain(cv, 2, .0020, .0042); H = (h * F(.0045) + big * F(.012) + mid * F(.003) + a * F(.0005) + b * F(.0002)).astype(F); c = c * np.exp(F(.10) * mid + a * F(.06) + b * F(.07))[..., None]
    m = smooth(.35, .95, big * .8 + mid * .35 + .25 * cv.band(24, .06)); cols = ('#a87440', '#8c5a30', '#c39a60', '#74502c', '#9a8a48', '#b88a58')
    for i in range(3): dr = Draw(cv); needles(cv, dr, 9000, 51 + i * 10, cols, (.016, .034), .0009, 1 - .75 * m); H, c = litter(cv, H, c, dr, .0026)                    # needles in layers, each throws its shadow on the one below
    H, c = moss(cv, H, c, m, 61); dr = Draw(cv); needles(cv, dr, 5200, 91, cols, (.016, .032), .0009)
    for _ in range(330): dr.leaf(*(r.random(2) * 4), r.uniform(0, 6.28), r.uniform(.022, .044), r.uniform(.007, .012), lin(('#b98a45', '#8f7a3a', '#a5683a', '#7d9a40', '#8fae4c')[r.integers(5)]) * r.uniform(.8, 1.15))
    H, c = litter(cv, H, c, dr, .004); dr = Draw(cv)
    for _ in range(26):                                                          # fallen twigs
        x, y = r.random(2) * 4; a_ = r.uniform(0, 6.28); L = r.uniform(.12, .34); q = lin('#7d6a55') * r.uniform(.8, 1.2); dr.needle(x, y, a_, L, .0030, q, 220); [dr.needle(x + math.cos(a_) * L * t, y + math.sin(a_) * L * t, a_ + s * .7, L * .3, .0018, q, 200) for t, s in ((.35, 1), (.6, -1))]
    for _ in range(300):                                                         # clover and seedlings
        x, y = r.random(2) * 4; q = lin(('#6b8a3c', '#7d9a48', '#5c7c36')[r.integers(3)]) * r.uniform(.8, 1.1); a0 = r.uniform(0, 6.28)
        if m[int((1 - y / 4) * cv.n) % cv.n, int(x / cv.px) % cv.n] > .35: [dr.leaf(x, y, a0 + k * 2.09, .017, .008, q, 190) for k in range(3)]
    H, c = litter(cv, H, c, dr, .006); H, c = rocks(cv, H, c, 70, .012, .048, 42, 1 - .6 * m); return Ground(cv, H, c, reach=.05, thin=m * F(.25))


def turf(cv, seed, dens=1.0, where=None):
    """Short alpine grass blade by blade, the lower ones darker → Draw."""
    dr = Draw(cv); r = np.random.default_rng(seed); f = cv.band(seed + 1, .5); lay = cv.band(seed + 2, .7); n = int(62000 * dens); P = r.random((n, 2)) * cv.size; j0 = np.floor((1 - P[:, 1] / cv.size) * cv.n).astype(int) % cv.n; j1 = np.floor(P[:, 0] / cv.px).astype(int) % cv.n; ok = np.ones(n, bool) if where is None else r.random(n) < where[j0, j1]
    pal = [lin(q) for q in ('#58722f', '#6f8a3a', '#86a046', '#a0ad55', '#c4bd76')]; G = f[j0, j1]; A = 1.2 + .9 * lay[j0, j1] + r.normal(0, .95, n); L = r.uniform(.026, .058, n); W = r.uniform(.0010, .0019, n); K = np.clip(r.normal(1.7 + .7 * G, .95), 0, 4).astype(int); V = r.uniform(.85, 1.15, n)
    for i in np.flatnonzero(ok): t = i / n; dr.needle(*P[i], A[i], L[i], W[i], pal[K[i]] * ((.60 + .64 * t) * V[i]), 50 + 190 * t)
    return dr


def flowers_on(cv, dr, n, seed, where=None):
    r = np.random.default_rng(seed); K = [('#f6f2e6', '#f0b428', 6, .010), ('#f4ca28', '#d98f18', 5, .008), ('#9a6fd0', '#f0e0a0', 5, .008), ('#f3a6bd', '#f4e08a', 5, .007)]; C0 = r.random((9, 2)) * cv.size; kc = r.integers(4, size=9)
    for i in range(n):
        if r.random() < .75: q = r.integers(9); x, y = C0[q] + r.normal(0, .22, 2); k = K[kc[q]]
        else: x, y = r.random(2) * cv.size; k = K[r.choice(4, p=(.4, .3, .2, .1))]
        x, y = x % cv.size, y % cv.size
        if where is not None and r.random() > where[int((1 - y / cv.size) * cv.n) % cv.n, int(x / cv.px) % cv.n]: continue
        a0 = r.uniform(0, 6.28); R = k[3] * r.uniform(.8, 1.25); c = lin(k[0]) * r.uniform(.88, 1.0); [dr.leaf(x, y, a0 + 6.283 * j / k[2], R, R * .42, c, 250) for j in range(k[2])]; dr.poly([(x + R * .30 * math.cos(t), y + R * .30 * math.sin(t)) for t in np.arange(6) * 1.047], lin(k[1]), 255)


def meadow(seed=921):
    cv = Canvas(FINE, 4.0, seed); c, h = src(cv, 'grass', 11, 2); c = tint(c, '#5f7434', .5); big = cv.band(21, 1.2); H = (h * F(.004) + big * F(.012)).astype(F); H, c = litter(cv, H, c, turf(cv, 51), .008); dr = Draw(cv); r = np.random.default_rng(53)
    for _ in range(420): x, y = r.random(2) * 4; q = lin(('#5f8c3a', '#7ba648')[r.integers(2)]) * r.uniform(.85, 1.15); a0 = r.uniform(0, 6.28); [dr.leaf(x, y, a0 + k * 2.09, .014, .0066, q, 200) for k in range(3)]
    flowers_on(cv, dr, 760, 54); H, c = litter(cv, H, c, dr, .011); c = c * (1 + F(.09) * big)[..., None]; return Ground(cv, H, c, reach=.03, thin=F(.45))


def earthwall(seed=941):
    """Cut bank beside the trail: forest soil in soft layers, angular stones from the rock below that stick out of it, in some layers more of them; roots, and grass that hangs over."""
    from tiles import done
    cv = Canvas(N, 3.0, seed); c, h = src(cv, 'soil', 11, 2, .02); lay = cv.band(20, .42, ax=3.0); mid = cv.band(21, .18); f = cv.band(22, .015); big = cv.band(23, .9); c = tint(c, '#6d543d', .5); c = mix(c, tint(c, '#8b6e4d', .4), (smooth(-.1, 1.2, lay) * .65)[..., None]); c = mix(c, tint(c, '#4a3a2b', .4), (smooth(.1, 1.3, -lay) * .65)[..., None]); c = c * (1 + .07 * mid + .06 * f + .05 * big)[..., None]; H = h * .007 + mid * .015 + lay * .014 + f * .0014; g = smooth(.95, 1.55, cv.band(44, .5) + .5 * cv.band(45, .06)); bed = np.clip(.18 + smooth(.1, 1.1, lay) + .3 * big, .05, 1).astype(F)
    H, c = rocks(cv, H, c, 520, .008, .024, 41, bed, .45); H, c = rocks(cv, H, c, 60, .032, .105, 42, bed * (1 - g), .50); r = np.random.default_rng(43); dr = Draw(cv)
    for i in range(24):                                                          # roots: main strand and hairs
        x, y = r.random(2) * 3; a = -math.pi / 2 + r.normal(0, .8); L = r.uniform(.3, 1.0); w = r.uniform(.004, .012); q = lin(('#8d7052', '#755a41', '#9c8060')[r.integers(3)]); n = 14; P = [np.array([x, y])]
        for j in range(n): a += r.normal(0, .26) + .05 * (-math.pi / 2 - a); P.append(P[-1] + L / n * np.array([math.cos(a), math.sin(a)]))
        for j in range(n):
            d = P[j + 1] - P[j]; u = np.array([-d[1], d[0]]) / np.linalg.norm(d); w0, w1 = w * (1 - j / n) + .0010, w * (1 - (j + 1) / n) + .0010; e = d * .08; dr.poly([P[j] - u * w0 - e, P[j + 1] - u * w1 + e, P[j + 1], P[j]], q * .66, 200); dr.poly([P[j] - e, P[j + 1] + e, P[j + 1] + u * w1, P[j] + u * w0], q * 1.0, 240)
            for _ in range(2):
                if r.random() < .6: dr.needle(*P[j], a + r.choice([-1, 1]) * r.uniform(.4, 1.3), r.uniform(.04, .15), .0011, q * .9, 200)
    H, c = dr.put(H, c, .010, 1.0); c = mix(c, lin('#4c5c2a') * (1 + .15 * f)[..., None], (g * .8)[..., None]); H = H + g * .006; dr = Draw(cv); r = np.random.default_rng(52); pal = [lin(v) for v in ('#58722f', '#6f8a3a', '#86a046', '#a0ad55', '#b9b26c')]; n = 26000; P = r.random((n, 2)) * cv.size; j0 = np.floor((1 - P[:, 1] / cv.size) * cv.n).astype(int) % cv.n; j1 = np.floor(P[:, 0] / cv.px).astype(int) % cv.n; ok = r.random(n) < g[j0, j1]
    for i in np.flatnonzero(ok): dr.needle(*P[i], -math.pi / 2 + r.normal(0, .55), r.uniform(.03, .10), r.uniform(.0012, .0021), pal[min(4, int(r.beta(2, 2.4) * 5))] * ((.55 + .62 * i / n) * r.uniform(.85, 1.15)), 60 + 180 * i / n)      # grass that hangs down
    H, c = litter(cv, H, c, dr, .010); return done(cv, H, c, ao=cv.ao(H, .10, 12, 7), cavity=.6, even=(.2, .35))


def trailedge(seed=961):
    """Both borders of the trail in one picture. The game lays tiles by v = -z / 4 m: the left lane (z -3.6 … -4.62) shows v 0.90 … 1.155, the
    right one (z 1.2 … 2.12) v 0.70 … 0.47. So: trail for v 0.66 … 0.92, ragged borders at 0.60 and 0.98, short grass for the rest."""
    cv = Canvas(FINE, 4.0, seed); mid = cv.band(22, .35); w = cv.band(23, .7) * F(.012) + cv.band(24, .16) * F(.014) + cv.band(25, .05) * F(.007); vv = (cv.v - F(.3)) % 1 + F(.3); t = F(.5) + F(2.4) * (np.maximum(F(.605) - vv, vv - F(.975)) + w); g = smooth(.38, .60, t); H, c = dirt(cv, 41, sat(.25 + .9 * smooth(.05, .4, t)) * (1 - g), 0.0, .9); c = mix(c, tint(c, '#6a5236', .4), smooth(.15, .45, t) * F(.6)); H = H + mid * F(.003) + smooth(.25, .6, t) * F(.032)
    H, c = rocks(cv, H, c, 80, .020, .050, 42, np.exp(-((t - .42) / .10) ** 2), .74); dr = Draw(cv); needles(cv, dr, 3600, 51, ('#a8743c', '#8a5a2e', '#c0955a', '#6f7a3a'), (.016, .032), .0009, where=(1 - g) * (.3 + .7 * smooth(.05, .35, t))); H, c = litter(cv, H, c, dr); un = lin('#5f7434') * (1 + F(.15) * cv.band(26, .03))[..., None]; c = mix(c, un, smooth(.50, .64, t) * F(.9))
    H, c = litter(cv, H, c, turf(cv, 52, 1.0, g), .008); dr = Draw(cv); flowers_on(cv, dr, 260, 54, smooth(.6, .8, t)); H, c = litter(cv, H, c, dr, .011); c = mix(c, c * np.array([.83, .80, .95], F), smooth(.44, .60, t)); return Ground(cv, H, c, reach=.04, thin=smooth(.44, .60, t) * F(.45))


def seam(a, b):
    """The two pictures meet at v 0.70 and 0.90 (z 1.2 and -3.6): between these lines the border picture (b) becomes the trail itself (a), and within
    0.25 m outside of them it changes over along a ragged line, so colour and shade agree. → the finished border"""
    n = a.shape[0]; cv = Canvas(n, 4.0, 977); v = (1 - (np.arange(n, dtype=F) + .5) / n)[:, None]; d = np.maximum(.70 - v, v - .90) * 4; k = 1 - smooth(.0, .24, d + smooth(0, .05, d) * (cv.band(1, .12) * .05 + cv.band(2, .035) * .035)); k = np.where(d <= 0, 1, k)[..., None]; return (a * k + b * (1 - k)).astype(F)


MAKE = {f.__name__: f for f in (trail, trailedge, forestfloor, meadow, earthwall)}
