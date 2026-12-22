"""Ground and rock surfaces of the mountain look (uludag) for tiles.py: trail, forestfloor, meadow, rockface, earthwall, planks, trailedge.
The basic structure comes from our own textures in assets/textures, laid twice (one copy turned by 90 degrees) and mixed along a noise so that
no repeat shows; on top stones, needles, leaves, flowers, tyre tracks and roots are drawn one by one."""
import math, os
import numpy as np
from PIL import Image, ImageDraw
import texkit as tk
from texkit import Canvas, F, lin, mix, ramp, sat, smooth, ustd

N = 2048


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


def tracks(cv, H, c, seed, depth=.006):
    """Tyre tracks along u: a few nearly straight, nearly even lines that run on from tile to tile; pressed smooth, knobs only faint."""
    r = np.random.default_rng(seed); y = cv.y; u = cv.u; wear = smooth(-2.2, .6, cv.band(seed + 5, .5, ax=3.0))
    for i, y0 in enumerate((.62, 1.18, 1.60, 1.86, 2.13, 2.52, 3.16)):
        yc = y0 + r.uniform(.015, .035) * np.sin(2 * np.pi * u + r.uniform(0, 6.28)); d = (y - yc) / r.uniform(.024, .034); m = np.exp(-d ** 4) * wear * r.uniform(.45, 1.); rim = np.exp(-((np.abs(d) - 1.5) / .45) ** 2) * wear; k = (np.floor(u * 88) + np.floor((d + 5) * 1.5)) % 2; H = H - m * (depth * (.7 + .3 * k)) + rim * depth * .35; c = c * (1 - .13 * m * (.7 + .6 * k) + .04 * rim)[..., None]
    return H, c


def needles(cv, dr, n, seed, cols, L=(.018, .034), w=.0011, where=None, pairs=True):
    r = np.random.default_rng(seed); cl = [lin(q) for q in cols]
    for i in range(n):
        x, y = r.random(2) * cv.size
        if where is not None and r.random() > where[int((1 - y / cv.size) * cv.n) % cv.n, int(x / cv.px) % cv.n]: continue
        a = r.uniform(0, 6.28); c = cl[r.integers(len(cl))] * r.uniform(.7, 1.25); l = r.uniform(*L); dr.needle(x, y, a, l, w, c, r.integers(80, 200))


def trail(seed=901):
    from tiles import done
    cv = Canvas(N, 4.0, seed); c, h = src(cv, 'soil', 11); c = tint(c, '#8c6a4a', .5); big = cv.band(21, 1.3); mid = cv.band(22, .35); c = c * (1 + .05 * big + .06 * mid)[..., None]; c = mix(c, tint(c, '#9c7c58', .4), (smooth(.2, 1.5, big) * .35)[..., None]); H = h * .0035 + cv.band(23, .5) * .006 + cv.band(24, .02) * .0009; H, c = tracks(cv, H, c, 31); packed = smooth(1.9, .5, np.abs(cv.y - 2.0) + .12 * big); H, c = stones(cv, H, c, 900, .008, .030, GREY, 41, .5); H, c = stones(cv, H, c, 70, .028, .062, GREY, 42, .58, 1 - .75 * packed); dr = Draw(cv); needles(cv, dr, 4200, 51, ('#a8743c', '#8a5a2e', '#c0955a', '#6f7a3a'), where=.30 + .7 * (1 - packed)); r = np.random.default_rng(52); [dr.leaf(*(r.random(2) * 4), r.uniform(0, 6.28), r.uniform(.025, .042), .010, lin(('#b98a45', '#8f7a3a', '#9c5f30')[r.integers(3)])) for _ in range(46)]; H, c = dr.put(H, c, .003); return done(cv, H, c, even=(.16, .35))


def forestfloor(seed=911):
    from tiles import done
    cv = Canvas(N, 4.0, seed); c, h = src(cv, 'forestfloor', 11, 2); c = tint(c, '#7a5f3c', .55); big = cv.band(21, 1.1); mid = cv.band(22, .28); H = h * .006 + big * .012 + mid * .003; c = c * (1 + .10 * mid)[..., None]; dr = Draw(cv); needles(cv, dr, 16000, 51, ('#a87440', '#8c5a30', '#c39a60', '#74502c', '#9a8a48'), (.018, .034), .0012); H, c = dr.put(H, c, .003); m = smooth(.35, .95, big * .8 + mid * .35 + .25 * cv.band(24, .06)); f = cv.band(25, .012); f2 = cv.band(26, .03); mc = ramp(.5 + .22 * f + .16 * f2, [(0, '#465824'), (.5, '#6c7e38'), (1, '#98a254')]); c = mix(c, mc, (m * .92)[..., None]); H = H + m * (.018 + .003 * f + .003 * f2); dr = Draw(cv); r = np.random.default_rng(52)
    for _ in range(330): dr.leaf(*(r.random(2) * 4), r.uniform(0, 6.28), r.uniform(.026, .050), r.uniform(.008, .014), lin(('#b98a45', '#8f7a3a', '#a5683a', '#7d9a40', '#8fae4c')[r.integers(5)]) * r.uniform(.8, 1.15))
    for _ in range(26):                                                          # fallen twigs, cones
        x, y = r.random(2) * 4; a = r.uniform(0, 6.28); L = r.uniform(.12, .34); q = lin('#7d6a55') * r.uniform(.8, 1.2); dr.needle(x, y, a, L, .0035, q, 220); [dr.needle(x + math.cos(a) * L * t, y + math.sin(a) * L * t, a + s * .7, L * .3, .0022, q, 200) for t, s in ((.35, 1), (.6, -1))]
    for _ in range(300):                                                         # clover and seedlings
        x, y = r.random(2) * 4; q = lin(('#6f9a3a', '#86b048', '#5c8a34')[r.integers(3)]) * r.uniform(.85, 1.15); a0 = r.uniform(0, 6.28)
        if m[int((1 - y / 4) * N) % N, int(x / cv.px) % N] > .35: [dr.leaf(x, y, a0 + k * 2.09, .017, .008, q, 190) for k in range(3)]
    H, c = dr.put(H, c, .006); H, c = stones(cv, H, c, 60, .02, .06, GREY, 42, .55, None, .7); return done(cv, H, c, even=(.16, .35))


def turf(cv, seed, dens=1.0, where=None):
    """Short alpine grass blade by blade → Draw."""
    dr = Draw(cv); r = np.random.default_rng(seed); f = cv.band(seed + 1, .5); lay = cv.band(seed + 2, .7)
    P = r.random((int(34000 * dens), 2)) * cv.size
    for i, (x, y) in enumerate(P):
        j = int((1 - y / cv.size) * cv.n) % cv.n, int(x / cv.px) % cv.n
        if where is not None and r.random() > where[j]: continue
        t = i / len(P); g = f[j]; c = lin(('#627c36', '#778f40', '#8ba04a', '#a3ae58', '#c2bc74')[min(4, max(0, int(r.normal(1.7 + .7 * g, .9))))]) * (.72 + .52 * t) * r.uniform(.85, 1.15); a = 1.2 + .9 * lay[j] + r.normal(0, .9); dr.needle(x, y, a, r.uniform(.028, .058), r.uniform(.0014, .0024), c, 60 + 180 * t)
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
    from tiles import done
    cv = Canvas(N, 4.0, seed); c, h = src(cv, 'grass', 11, 2); c = tint(c, '#74883f', .5); big = cv.band(21, 1.2); H = h * .004 + big * .012; dr = turf(cv, 51); H, c = dr.put(H, c, .012); dr = Draw(cv); r = np.random.default_rng(53)
    for _ in range(420): x, y = r.random(2) * 4; q = lin(('#5f8c3a', '#7ba648')[r.integers(2)]) * r.uniform(.85, 1.15); a0 = r.uniform(0, 6.28); [dr.leaf(x, y, a0 + k * 2.09, .014, .0066, q, 200) for k in range(3)]
    flowers_on(cv, dr, 760, 54); H, c = dr.put(H, c, .012); c = c * (1 + .09 * big)[..., None]; return done(cv, H, c, even=(.16, .30))


def rockface(seed=931):
    from tiles import done
    cv = Canvas(N, 3.0, seed); c0, h = src(cv, 'rock', 11, 1, .02); u, v = cv.warp(.02, .5, 12, 2); H1, e1, i1 = cv.facets(cv.jitter_points(5, 6, 1), .22, .035, .030, 2, u, v, 4, 1.35, .8); H2, e2, i2 = cv.facets(cv.jitter_points(15, 18, 3), .20, .010, .010, 4, u, v, 4, 1.3, .8); g = cv.band(5, .008); f = cv.band(6, .03); big = cv.band(7, .7); mid = cv.band(8, .16); crk = smooth(.010, .001, e1) * smooth(-.6, .5, cv.band(9, .4)); H = H1 + H2 * .8 + h * .003 + f * .0015 + g * .0008 - crk * .03; r1 = np.random.default_rng(4).random(400)[i1 % 400]; r2 = np.random.default_rng(5).random(4000)[i2 % 4000]; c = ramp(.5 + .16 * mid + .30 * (r1 - .5) + .16 * (r2 - .5), [(0, '#74787a'), (.5, '#94968f'), (1, '#b3b0a4')]) * (1 + .09 * f + .10 * g)[..., None]; c = mix(c, tint(c0, '#92938d', .3), .35); c = mix(c, lin('#a5835c') * (1 + .1 * f)[..., None], (smooth(.7, 1.9, big + .4 * mid) * .40)[..., None]); c = c * (1 - .55 * crk)[..., None]; li = smooth(.95, 1.25, cv.band(31, .10) + .35 * cv.band(32, .02)); c = mix(c, lin('#ccd0ba') * (1 + .08 * g)[..., None], (li * .7)[..., None]); oc = smooth(1.5, 1.8, cv.band(33, .07) + .4 * cv.band(34, .015)); c = mix(c, lin('#c1953c'), (oc * .7)[..., None]); led = cv.cavity(H, .08); mo = smooth(.55, 1.2, .8 * cv.band(35, .35) + .5 * cv.band(36, .04) - .35 * led); c = mix(c, ramp(.5 + .25 * f + .2 * g, [(0, '#4a6428'), (1, '#8fa648')]), (mo * .85)[..., None]); H = H + mo * (.006 + .002 * g); return done(cv, H, c, ao=cv.ao(H, .12, 12, 7), cavity=.7, even=(.2, .45))


def earthwall(seed=941):
    from tiles import done
    cv = Canvas(N, 3.0, seed); c, h = src(cv, 'soil', 11, 2, .02); lay = cv.band(20, .5, ax=3.0); mid = cv.band(21, .18); f = cv.band(22, .015); c = tint(c, '#7b5a3c', .5); c = mix(c, tint(c, '#9a7448', .4), (smooth(-.2, 1.2, lay) * .7)[..., None]); c = mix(c, tint(c, '#4f3a28', .4), (smooth(.2, 1.4, -lay) * .6)[..., None]); c = c * (1 + .08 * mid + .06 * f)[..., None]; H = h * .008 + mid * .014 + lay * .016 + f * .0015; H, c = stones(cv, H, c, 420, .012, .045, GREY, 41, .40); H, c = stones(cv, H, c, 60, .05, .15, GREY, 42, .38, None, .25); r = np.random.default_rng(43); dr = Draw(cv)
    for i in range(30):                                                          # roots: main strand and hairs
        x, y = r.random(2) * 3; a = -math.pi / 2 + r.normal(0, .7); L = r.uniform(.3, 1.1); w = r.uniform(.005, .016); q = lin(('#a58562', '#8a6a4a', '#b89a74')[r.integers(3)]); n = 14; P = [np.array([x, y])]
        for j in range(n): a += r.normal(0, .22) + .05 * (-math.pi / 2 - a); P.append(P[-1] + L / n * np.array([math.cos(a), math.sin(a)]))
        for j in range(n):
            d = P[j + 1] - P[j]; u = np.array([-d[1], d[0]]) / np.linalg.norm(d); w0, w1 = w * (1 - j / n) + .0012, w * (1 - (j + 1) / n) + .0012; e = d * .08; dr.poly([P[j] - u * w0 - e, P[j + 1] - u * w1 + e, P[j + 1], P[j]], q * .72, 200); dr.poly([P[j] - e, P[j + 1] + e, P[j + 1] + u * w1, P[j] + u * w0], q * 1.05, 240)
            if r.random() < .5: dr.needle(*P[j], a + r.choice([-1, 1]) * r.uniform(.4, 1.3), r.uniform(.05, .16), .0014, q * .95, 200)
    H, c = dr.put(H, c, .014, 1.0); m = smooth(1.0, 1.7, cv.band(44, .5) + .5 * cv.band(45, .05)); c = mix(c, ramp(.5 + .3 * f, [(0, '#4a6428'), (1, '#8fa648')]), (m * .85)[..., None]); H = H + m * .008; return done(cv, H, c, ao=cv.ao(H, .10, 12, 7), cavity=.7, even=(.2, .35))


def planks(seed=951):
    from tiles import done
    cv = Canvas(N, 2.0, seed); r = np.random.default_rng(3); nb = 11; k = np.floor(cv.v * nb).astype(int); fy = cv.v * nb - k; rn = r.random((nb, 6)); q = rn[k]; j = np.floor(cv.u + q[..., 0]).astype(int); fx = (cv.u + q[..., 0]) % 1; id_ = k * 2; g = np.zeros_like(cv.u); w = cv.band(5, .5, ax=3.0); yy = cv.v + .012 * w * np.sin(np.pi * fy); g = cv.at(cv.spectral(6, 1.3, 8, 400, ax=.06, ay=1.0) if False else cv.spectral(6, 1.4, 30, 900, ax=22.0), cv.u + q[..., 1], yy + q[..., 2]); g2 = cv.at(cv.spectral(7, 1.4, 6, 200, ax=14.0), cv.u + q[..., 3], yy + q[..., 4]); gap = np.maximum(smooth(.045, .015, np.minimum(fy, 1 - fy)), smooth(.0030, .0012, np.minimum(fx, 1 - fx))); crk = smooth(1.75, 2.2, cv.at(cv.spectral(8, 1.2, 20, 500, ax=30.0), cv.u + q[..., 4], yy + q[..., 0]) + .4 * w); c = ramp(.5 + .20 * g + .20 * g2 + .55 * (q[..., 5] - .5), [(0, '#6f5a45'), (.35, '#957a5c'), (.7, '#b19472'), (1, '#c8b396')]); c = mix(c, tint(c, '#a39c90', .3), (smooth(-.2, 1.2, cv.band(9, .5) + 1.5 * (q[..., 3] - .5)) * .55)[..., None]); H = .0012 * g + .0015 * g2 + .004 * (q[..., 1] - .5) - .012 * gap - .004 * crk - .003 * (2 * fy - 1) ** 6; c = c * (1 - .80 * gap)[..., None] * (1 - .55 * crk)[..., None]; dr = Draw(cv)
    for i in range(26):                                                          # knots
        b_ = r.integers(nb); x, y = r.random() * 2, (b_ + r.uniform(.3, .7)) / nb * 2; R = r.uniform(.008, .017); [dr.poly([(x + R * s * 1.5 * math.cos(t), y + R * s * math.sin(t)) for t in np.arange(12) * .5236], lin(c_), 120) for s, c_ in ((1.25, '#8a6a4a'), (1., '#5f422c'), (.6, '#7a5838'), (.25, '#4a3020'))]
    H, c = dr.put(H, c, .0005); dr = Draw(cv)
    for i in range(nb):
        for x in ((1 - rn[i, 0]) % 1 * 2 + .06, (1 - rn[i, 0]) % 1 * 2 - .06, ((1 - rn[i, 0]) % 1 * 2 + 1.0)): [dr.poly([(x + .0052 * math.cos(t), (i + s) / nb * 2 + .0052 * math.sin(t)) for t in np.arange(10) * .6283], lin('#4a4440'), 200) for s in (.25, .75)]
    needles(cv, dr, 260, 51, ('#a8743c', '#8a5a2e', '#c0955a')); H, c = dr.put(H, c, .002); m = smooth(1.2, 1.9, cv.band(44, .3) + .5 * cv.band(45, .03)); c = mix(c, lin('#7f9444') * (1 + .2 * cv.band(46, .012))[..., None], (m * .6)[..., None]); return done(cv, H, c, even=(.16, .3))


def trailedge(seed=961):
    """Both borders of the trail in one picture. The game lays tiles by v = -z / 4 m: the left lane (z -3.6 … -4.62) shows v 0.90 … 1.155, the
    right one (z 1.2 … 2.12) v 0.70 … 0.47. So: trail for v 0.66 … 0.92, ragged borders at 0.60 and 0.98, short grass for the rest."""
    from tiles import done
    cv = Canvas(N, 4.0, seed); c, h = src(cv, 'soil', 11); c = tint(c, '#8c6a4a', .5); mid = cv.band(22, .35); w = cv.band(23, .7) * .012 + cv.band(24, .16) * .014 + cv.band(25, .05) * .007; vv = (cv.v - .3) % 1 + .3; t = .5 + 2.4 * (np.maximum(.605 - vv, vv - .975) + w); g = smooth(.38, .60, t); c = c * (1 + .08 * mid)[..., None]; c = mix(c, tint(c, '#6a5236', .4), (smooth(.15, .45, t) * .6)[..., None]); H = h * .004 + mid * .004 + smooth(.25, .6, t) * .05; H, c = stones(cv, H, c, 520, .010, .040, GREY, 41, .5, 1 - smooth(.45, .6, t)); H, c = stones(cv, H, c, 110, .035, .085, GREY, 42, .5, np.exp(-((t - .42) / .10) ** 2), .35); dr = Draw(cv); needles(cv, dr, 3600, 51, ('#a8743c', '#8a5a2e', '#c0955a', '#6f7a3a'), where=(1 - g) * (.3 + .7 * smooth(.05, .35, t))); H, c = dr.put(H, c, .003); un = lin('#74883f') * (1 + .15 * cv.band(26, .03))[..., None]; c = mix(c, un, (smooth(.50, .64, t) * .9)[..., None]); dr = turf(cv, 52, 1.0, g); flowers_on(cv, dr, 260, 54, smooth(.6, .8, t)); H, c = dr.put(H, c, .012); return done(cv, H, c, even=(.16, .2))


def seam(folder):
    """The two pictures meet at v 0.70 and 0.90 (z 1.2 and -3.6): between these lines the border picture becomes the trail itself, and within
    0.25 m outside of them it changes over along a ragged line. Works on the finished files, so colour and shade agree to the last digit."""
    a, b = [np.asarray(Image.open(os.path.join(folder, n + '.webp')).convert('RGBA'), F) for n in ('trail', 'trailedge')]; n = a.shape[0]; cv = Canvas(n, 4.0, 977); v = (1 - (np.arange(n, dtype=F) + .5) / n)[:, None]; d = np.maximum(.70 - v, v - .90) * 4
    k = 1 - smooth(.0, .24, d + smooth(0, .05, d) * (cv.band(1, .12) * .05 + cv.band(2, .035) * .035)); k = np.where(d <= 0, 1, k)[..., None]; im = Image.fromarray(np.clip(a * k + b * (1 - k) + .5, 0, 255).astype(np.uint8), 'RGBA'); p = os.path.join(folder, 'trailedge.webp'); im.save(p, 'WEBP', quality=80, method=5, alpha_quality=60); print(f'uludag/trailedge: joined to trail, {os.path.getsize(p) // 1024} KB', flush=True)


MAKE = {f.__name__: f for f in (trail, forestfloor, meadow, rockface, earthwall, planks, trailedge)}
