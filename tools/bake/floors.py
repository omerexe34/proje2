"""Ground seen from close up: setts, slabs, stairs, kerbs, asphalt and concrete, each as a height field with its single stones, grains, chips and cracks
(relief.py), lit by the sun of the map with cast shadows. tiles.py writes the pictures."""
import math
import numpy as np
import texkit as tk
from texkit import Canvas, F, lin, mix, sat, smooth
from built import Pieces, dome, rows
from relief import at, bite, crack, crystals, grain, points, sky, spread, strew, sun

N = 4096                    # computed at twice the size of the picture


class Ground:
    """H: height (m), c: colour (linear), gloss 0..1 (picture or number), reach: how far the relief shades (m), dim: light that things outside the picture
    take away (picture or number), turned: the picture lies across the street (stairs: u = across, v = ahead), thin: light that passes through (grass, moss)"""
    def __init__(s, cv, H, c, gloss=0.0, reach=.05, dim=1.0, turned=False, thin=0.0): s.cv, s.H, s.c, s.gloss, s.reach, s.dim, s.turned, s.thin, s.size = cv, H, c.astype(F), gloss, reach, dim, turned, thin, cv.size


# ---------------------------------------------------------------- stone
def granite(cv, seed, k=1.0, dark=.10, fine=.0016):
    """Speckled stone: → (factor on the colour, small relief in m). Feldspar, quartz and a little black mica."""
    W, n = crystals(cv, seed, fine, fine * 2.4); g = np.random.default_rng(seed + 5); t = g.random(n); f = np.where(t < dark, g.uniform(.25, .55, n), np.where(t < .42, g.uniform(.72, .95, n), g.uniform(.95, 1.35, n))).astype(F); f /= f.mean(); tint = np.where((t > .42) & (t < .55), 1.0, 0.0).astype(F)
    m = (1 + (f - 1) * F(k))[W][..., None] * (1 + tint[W][..., None] * np.array([.05, 0, -.05], F)); return m, (g.random(n).astype(F)[W] - F(.5)) * F(.00016)


def fossils(cv, seed, n=900):
    """Light and dark flecks of shell in limestone: short bent strokes and small rings → (light 0..1, dark 0..1)."""
    g = np.random.default_rng(seed); A = np.zeros((cv.n, cv.n), F); B = np.zeros((cv.n, cv.n), F)
    for i in range(n):
        r = g.uniform(.0025, .010) if g.random() < .85 else g.uniform(.010, .022); ix, X, Y = cv.stamp(*(g.random(2) * cv.size), r * 1.6); th = g.random() * 6.283; e = g.uniform(1, 2.4); x = X * math.cos(th) + Y * math.sin(th); y = (Y * math.cos(th) - X * math.sin(th)) * e; q = np.hypot(x, y) / r; arc = smooth(g.uniform(-.9, .6), 1, np.cos(np.arctan2(y, x)))
        ring = np.exp(-((q - .8) / g.uniform(.10, .22)) ** 2) * arc * g.uniform(.3, 1); D = A if g.random() < .7 else B; D[ix] = np.maximum(D[ix], ring)
    return A, B


def pocks(cv, seed, n, r0, r1, deep=.5, where=None, power=2.5):
    """Small broken holes → their depth (m)."""
    g = np.random.default_rng(seed); x, y = points(g, cv.size, n, where, cv); D = np.zeros((cv.n, cv.n), F); W = np.zeros((cv.n, cv.n), np.int32); strew(cv, D, W, x, y, np.zeros(n), r0 + (r1 - r0) * g.random(n) ** power, seed, sides=7, steep=1.0, tilt=.6, flat=deep); return D


def joints(cv, H, c, d, seed, joint, level=-.0045, moss=.3, grit=1.0, wmoss=None):
    """Fills the gaps between stones (d: distance to their outline, < 0 outside) with sand, grit and moss. Changes H and c."""
    g = np.random.default_rng(seed); n = cv.n; low = cv.band(seed + 1, .05) * F(.0010) + cv.band(seed + 2, .3) * F(.0012); b = grain(cv, seed + 3, .001, .004); sand = level + low + b * F(.00022) + smooth(-.008, .001, d) * F(.0018); at_joint = ((H < sand) & (d < .012)) | (d < 0); deep = at_joint.astype(F)
    H[...] = np.where(at_joint, sand, H); W = np.zeros((n, n), np.int32); col = lin(joint); cs = col * np.exp(b * .16 + cv.band(seed + 4, .02) * .16 + cv.band(seed + 14, .4) * .12)[..., None]; near = smooth(.004, -.001, d); k = int(near.mean() * cv.size ** 2 / 7e-6 * grit)
    x, y = points(g, cv.size, k, near, cv); r = .0007 + .0020 * g.random(k) ** 3; strew(cv, H, W, x, y, at(cv, H, x, y) - r * .5, r, seed + 5, sides=6, steep=2.2, tilt=.6, flat=.8); pal = np.array([col * q for q in (.62, .8, 1.0, 1.25, 1.6, 2.0)]) * np.array([[1, 1, 1], [1.05, 1, .92], [1, 1, 1], [.95, 1, 1.05], [1, 1, 1], [1, .98, .95]], F)
    f = (pal[g.choice(6, k + 1, p=(.16, .22, .26, .2, .11, .05))] * np.exp(g.normal(size=(k + 1, 1)) * .12)).astype(F)[W]; m = (W > 0)[..., None]; c[...] = np.where(m, f, np.where(deep[..., None] > 0, cs, c))
    if moss > 0:
        w = smooth(.55 - moss, 1.5 - moss, cv.band(seed + 6, .22, 2.2) + .35 * cv.band(seed + 7, .03)) * smooth(.0025, -.003, d)
        if wmoss is not None: w = w * wmoss
        k = int(w.mean() * cv.size ** 2 / 3.2e-6)
        if k > 50:
            x, y = points(g, cv.size, k, w, cv); r = g.uniform(.0010, .0026, k); W[...] = 0; strew(cv, H, W, x, y, at(cv, H, x, y) - r * .2 + at(cv, w, x, y) * .0016, r, seed + 8, sides=7, steep=1.5, tilt=1.0, flat=.7); q = g.random(k + 1); f = np.stack([np.interp(q, (0, .5, 1), v) for v in np.array([lin(h) for h in ('#30341d', '#4b5230', '#6b6f41')]).T], -1) * np.exp(g.normal(size=(k + 1, 1)) * .15); c[...] = np.where((W > 0)[..., None], f.astype(F)[W], c)
    return deep


def lines(g, size, n, L, w, rough=.34, fork=.5):
    """n cracks across a picture as polylines."""
    o = []
    for _ in range(n): o += crack(g, *(g.random(2) * size), g.random() * 6.283, g.uniform(*L), g.uniform(*w), rough, fork)
    return o


def face(cv, seed, kind, worn, a, b, dense=1.0):
    """The surface of a hewn stone: → (colour factor, height in m, depth of the holes in m). worn 0..1: polished by feet. a, b: fine grain."""
    g = np.random.default_rng(seed + 9); area = cv.size ** 2
    if kind != 'lime':
        f, micro = granite(cv, seed + 2, .62); hole = pocks(cv, seed + 3, int(1000 * area * dense), .0010, .0050, .55, power=3); return f, micro * (1.6 - worn) + a * F(.00016) * (1.5 - worn) + b * F(.00007), hole
    # dense limestone: cloudy bands, a net of fine seams, grain, shell, pores that rain has opened, and the scratches of centuries
    hole = np.maximum(pocks(cv, seed + 3, int(700 * area), .0010, .0060, .6, smooth(-1.6, 1.2, cv.band(30, .22)), 4), pocks(cv, seed + 4, int(8500 * area), .0008, .0022, .75, smooth(-.4, 1.6, cv.band(35, .13)) + .08)); A, B = fossils(cv, seed + 7, int(260 * area))
    u, v = grain(cv, 6, .006, .022, .6), grain(cv, 7, .010, .040, .6); seam_ = np.exp(-(u / .16) ** 2) * smooth(.0, 1.3, cv.band(36, .10)); vein = np.exp(-(v / .07) ** 2) * smooth(.5, 1.6, cv.band(31, .16)); D, w = cv.polylines(lines(g, cv.size, int(5 * area), (.04, .30), (.0003, .0006), .10, 0), .006); scratch = smooth(.0010, 0, D - w) * smooth(-.5, 1, cv.band(37, .05))
    f = np.exp(cv.spectral(33, 2.0, 6, 200, ay=2.4, rot=.5) * F(.055) + a * F(.044) + b * F(.072) + u * F(.030))[..., None]; light = lin('#f1e2c4') / lin('#cdb48c'); f = f * mix(np.ones(3, F), light, sat(vein * .52 + A * .50 + scratch * .36)); f = f * mix(np.ones(3, F), np.array([.74, .62, .48], F), sat(seam_ * .46 + B * .6 + smooth(.9, 2.2, cv.spectral(32, 1.8, 4, 160)) * .32))
    return f, a * F(.00014) + b * F(.00010) - seam_ * F(.00026) - scratch * F(.00012) + cv.band(38, .03) * F(.00016), hole


def paving(seed, size=3.0, heights=(.42, .36, .46, .40, .38, .52, .46), wmin=.45, wmax=.95, palette=('#a8a294', '#b3ac9c', '#9c978b', '#bdb5a4', '#a39a89', '#aea899'), gap=.009, jitter=.004, moss=.35, joint='#5d5446', kind='granite', polish=.4, soft=.0045, chips=9, cracks=5):
    """Slabs of worn stone in courses along the street. kind: granite (speckled, rough) or lime (dense, polished by feet, with veins and shell)."""
    cv = Canvas(N, size, seed); g = np.random.default_rng(seed); h = np.array(heights); quads = rows(g, size, h / h.sum() * size, wmin, wmax, gap, jitter, .01); a = grain(cv, 1, .003, .009); b = grain(cv, 2, .0014, .0035)
    P = Pieces(cv, quads, .010, cv.band(2, .07) * F(.0012) + cv.band(3, .018) * F(.0006) + a * F(.0003) - F(.0055), .03); d = P.d; r = lambda k, lo=0., hi=1.: P.rand(k, lo, hi); R = r(4, soft * .7, soft * 1.5); bow = cv.band(7, .34) * F(.0011) + cv.band(8, .11) * F(.0005); worn = smooth(-.9, 1.1, cv.band(24, .5) + .5 * r(25, -1, 1))
    f, micro, hole = face(cv, seed, kind, worn, a, b)
    if kind == 'lime':                                                          # where feet have not worn them away: the strokes of the chisel, in another direction on every stone
        w = r(41, -.8, .8) + (r(42) > .5) * F(1.57); q = (P.lx * np.cos(w) + P.ly * np.sin(w)) * F(2 * math.pi / .013) + cv.band(43, .05) * F(1.3); w = smooth(-.1, .95, np.sin(q)) * smooth(.66, .20, worn + F(.22) * cv.band(44, .08)) * smooth(-.9, .7, cv.band(45, .025)); micro = micro - w * F(.00042); f = f * np.exp(-w * F(.06))[..., None]
    top = (dome(d, R) - 1) * R * .8 + (P.lx * r(10, -1, 1) + P.ly * r(11, -1, 1)) * F(.006) + r(12, -.0022, .0022) + bow + micro; H = top.astype(F); bite(cv, H, quads, seed + 1, chips, (.003, .026)); chip = sat((top - H) / .0012); H -= hole
    D, w = cv.polylines(lines(g, size, cracks, (.18, .7), (.0008, .0018), .4), .02); cr = smooth(cv.px, -cv.px * .5, D + a * F(.0005) + b * F(.0004) - w * smooth(-1.2, .8, cv.band(34, .08))) * (d > .002); H -= cr * F(.003); c = P.color(20, palette, .05) * f * np.exp(cv.spectral(22, 1.6, 5, 120) * F(.055) + cv.band(23, .30) * F(.03) + a * F(.02))[..., None]
    c = mix(c, c * 1.12, chip * .5); c = mix(c, c * np.array([.55, .50, .43], F), sat(sat(hole / .0012) * .7 + cr * .8)); c = c * (.93 + .14 * worn)[..., None]; dirt = smooth(.030, .002, d + a * F(.0016) + cv.band(26, .05) * F(.006)) * .55 + smooth(.5, 2.2, cv.spectral(27, 2.0, 3, 90)) * .40; c = mix(c, c * mix(np.ones(3, F), lin(joint) / lin(joint).max(), .55) * .66, sat(dirt) * .75)
    for _ in range(int(9 * size)): q = g.uniform(.006, .014); ix, X, Y = cv.stamp(*(g.random(2) * size), q * 1.7); e = smooth(1.1, .85, np.hypot(X, Y) / q + cv.band(29, .012)[ix] * .16); c[ix] = mix(c[ix], np.array([.055, .052, .05], F) * g.uniform(1.0, 2.6), e * .42)          # trodden chewing gum
    joints(cv, H, c, d, seed + 60, joint, -.0040, moss); return Ground(cv, H, c, np.where(d > 0, worn * polish, 0).astype(F), .04)


def setts(seed=501, size=3.0, n=23, palette=('#89857c', '#928b80', '#7f7f7c', '#93897c', '#837c74', '#8d8073', '#777672', '#9a9489', '#85796b', '#8b8983', '#7e7b74', '#8e887e'), joint='#50493f', moss=.12, gap=.009):
    """Hewn granite setts of about 12 cm, tops rounded by wheels, in sandy joints with grit and moss."""
    cv = Canvas(N, size, seed); g = np.random.default_rng(seed); h = g.uniform(.110, .152, n); h = h / h.sum() * size; quads = rows(g, size, h, .092, .182, gap, .0075, .07); wav = cv.spectral(1, 2.8, 1, 5)[::8, ::8] * .009; m = len(wav); quads = [[(x, y + float(wav[int((1 - y / size) * m) % m, int(x / size * m) % m])) for x, y in q] for q in quads]
    a = grain(cv, 1, .003, .010); b = grain(cv, 2, .0014, .0035); P = Pieces(cv, quads, .020, cv.band(2, .055) * F(.0022) + cv.band(3, .018) * F(.0009) + a * F(.0004) - F(.0058), .03); d = P.d; r = lambda k, lo=0., hi=1.: P.rand(k, lo, hi); R = r(4, .009, .019)
    top = np.full(d.shape, 1e3, F)                                              # every top is made of a few flat breaks that have worn into each other
    for i in range(4): top = tk.smin(top, P.lx * r(40 + i, -.11, .11) + P.ly * r(50 + i, -.11, .11) + r(60 + i, .0, .0045), F(.0016)) if i else P.lx * r(40, -.05, .05) + P.ly * r(50, -.05, .05)
    worn = smooth(.25, 1.0, dome(d, R * 1.8)) * smooth(-1.3, .9, cv.band(24, .06) + .6 * r(25, -1, 1)); f, micro, hole = face(cv, seed, 'granite', worn, a, b, .8); top = top + (dome(d, R) - 1) * R * .62 + r(12, -.0040, .0040) + cv.band(10, .05) * F(.0009) + cv.band(11, .02) * F(.0004) + micro * (1.5 - .9 * worn); H = top.astype(F)
    bite(cv, H, quads, seed + 1, 13, (.004, .024), out=.007); chip = sat((top - H) / .0012); H -= hole * r(13, .3, 1.3); c = P.color(20, palette, .06) * (1 + (f - 1) * r(14, .7, 1.5)[..., None]) * np.exp(cv.spectral(22, 1.6, 8, 160) * F(.05) + cv.band(23, .05) * F(.03) + a * F(.03))[..., None]
    c = mix(c, c * (lin('#8f7f6e') / lin('#827c74')), smooth(.4, 2.2, cv.spectral(37, 1.8, 8, 90)) * .5); c = mix(c, c * 1.14, chip * .5); c = mix(c, c * np.array([.52, .48, .43], F), sat(hole / .0012) * .65); c = c * (.80 + .27 * worn)[..., None]; dirt = smooth(.016, .001, d + a * F(.0016) + cv.band(26, .04) * F(.004)); c = mix(c, c * np.array([.62, .55, .46], F), dirt * .7)
    joints(cv, H, c, d, seed + 60, joint, -.0095, moss, 1.3); return Ground(cv, H, c, (worn * (d > 0) * .35).astype(F), .05)


def treads(seed=521, palette=('#b2ab9b', '#a59e8f', '#bdb6a5', '#aaa292'), size=4.0, kind='granite', joint='#5b5242', moss=.25, worn=1.0):
    """One row of long stair stones: v runs over the DEPTH of a tread (0 at the riser behind it, 1 at the nose). The picture holds eight different treads
    next to each other in v."""
    K = 8; cv = Canvas(N, size, seed); g = np.random.default_rng(seed); t = (cv.v * K) % 1; quads = []; h = size / K
    for k in range(K):
        x = g.random() * size
        for w in (lambda q: q / q.sum() * size)(g.uniform(.8, 1.6, g.integers(3, 5))): quads.append([(x + .003, k * h - .02), (x + w - .003, k * h - .02), (x + w - .003, (k + 1) * h - .004), (x + .003, (k + 1) * h - .004)]); x += w
    a = grain(cv, 1, .003, .009); b = grain(cv, 2, .0022, .0045); wob = cv.band(2, .07) * F(.0014) + cv.band(3, .018) * F(.0006) + a * F(.0003); P = Pieces(cv, quads[::-1], .006, wob - F(.0033), .03); d = P.d; r = lambda k, lo=0., hi=1.: P.rand(k, lo, hi)
    run = np.exp(-((((cv.x + size * .1) % size) / size - .5) / .22) ** 2) * worn; nose = smooth(.80, .97, t); use = sat(.35 + .35 * nose + .3 * run + cv.band(24, .3) * F(.12)); f, micro, hole = face(cv, seed, kind, use, a, b, .8); R = F(.0075) * r(4, .7, 1.5)
    top = (dome(d, R) - 1) * R * .8 + r(12, -.0016, .0016) + cv.band(7, .25) * F(.0010) + cv.band(8, .09) * F(.0005) - run * nose * F(.004) + micro; H = top.astype(F); bite(cv, H, quads, seed + 1, 16, (.003, .030), keep=lambda x, y, mx, my: np.where(my < -.5, 1.0, np.where(my > .5, 0, .35)), out=.004); chip = sat((top - H) / .0012); H -= hole
    D, w = cv.polylines(lines(g, size, 5, (.12, .4), (.0008, .0018), .4), .02); cr = smooth(cv.px, -cv.px * .5, D + a * F(.0005) - w) * (d > .002); H -= cr * F(.003); c = P.color(20, palette, .05) * f * np.exp(cv.spectral(22, 1.6, 5, 120) * F(.06) + a * F(.02))[..., None]; c = mix(c, c * 1.12, chip * .5); c = mix(c, c * np.array([.55, .50, .43], F), sat(sat(hole / .0012) * .7 + cr * .8)); c = c * (.90 + .22 * nose * (1 - chip) + .10 * run * smooth(.2, .8, t))[..., None]
    back = np.exp(-t / .13) * smooth(-1.4, .8, cv.spectral(25, 1.8, 6, 90)); c = mix(c, lin(joint), sat(back * .75)); joints(cv, H, c, d, seed + 60, joint, -.0050 - .05 * smooth(.88, .92, t), moss)
    # what the wind sweeps into the corner under the next step: grit, crumbs and moss
    W = np.zeros((N, N), np.int32); near = np.exp(-(t / .055) ** 1.4) * smooth(-1.6, .6, cv.band(26, .12)) + .010; k = int(near.mean() * size ** 2 / 2.6e-5); x, y = points(g, size, k, near, cv); q = .0011 + .0045 * g.random(k) ** 4; strew(cv, H, W, x, y, at(cv, H, x, y) - q * .3, q, seed + 9, steep=2.0, tilt=.7, flat=.8)
    col = np.array([lin(joint) * v for v in (.6, .9, 1.2, 1.6)] + [lin(v) for v in palette[:2]]); c = np.where((W > 0)[..., None], (col[g.integers(0, 6, k + 1)] * np.exp(g.normal(size=(k + 1, 1)) * .12)).astype(F)[W], c)
    if moss: w = np.exp(-t / .07) * smooth(.8 - moss, 1.6 - moss, cv.band(27, .16, 2.2)); k = int(w.mean() * size ** 2 / 5e-6); W[...] = 0; x, y = points(g, size, k, w, cv); strew(cv, H, W, x, y, at(cv, H, x, y), g.uniform(.0014, .0032, k), seed + 10, sides=7, steep=1.5, tilt=1, flat=.7); c = np.where((W > 0)[..., None], (np.array([lin(v) for v in ('#30341d', '#4b5230', '#6b6f41')])[g.integers(0, 3, k + 1)]).astype(F)[W], c)
    inner = 1 - .62 * np.exp(-t / .16) - .16 * np.exp(-t / .45); return Ground(cv, H, c, (use * .3).astype(F) if kind == 'lime' else 0.0, .04, inner.astype(F), True)


def kerbs(seed=531, palette=('#b9b3a6', '#aaa497', '#c3bdaf', '#b1aa9b'), size=4.0, h=.5, kind='granite', joint='#62594b', shift=.31):
    """Long hewn stones, eight courses of 0.5 m. shift: moves the joints between the courses away from the strips that the street uses (style.lanes)."""
    cv = Canvas(N, size, seed); g = np.random.default_rng(seed); quads = []
    for k in range(8):
        x = g.random() * size; y = k * h + shift
        for w in (lambda q: q / q.sum() * size)(g.uniform(.7, 1.3, 4)): quads.append([(x + .003, y + .003), (x + w - .003, y + .003), (x + w - .003, y + h - .003), (x + .003, y + h - .003)]); x += w
    a = grain(cv, 1, .003, .009); b = grain(cv, 2, .0022, .0045); P = Pieces(cv, quads, .010, cv.band(2, .06) * F(.0012) + cv.band(3, .02) * F(.0006) + a * F(.0003) - F(.0055), .03); d = P.d; r = lambda k, lo=0., hi=1.: P.rand(k, lo, hi); R = r(4, .004, .009); worn = smooth(-1.2, 1.0, cv.band(24, .3)); f, micro, hole = face(cv, seed, kind, worn, a, b)
    mark = np.sin((cv.x * .8 + cv.y) * F(260) + cv.band(4, .06) * F(1.7)) * smooth(.2, 1.4, cv.spectral(10, 2, 5, 24)) * (1 - .6 * worn); top = (dome(d, R) - 1) * R * .8 + cv.band(7, .2) * F(.0010) + mark * F(.00035) + r(12, -.0025, .0025) + micro; H = top.astype(F); bite(cv, H, quads, seed + 1, 12, (.003, .028)); chip = sat((top - H) / .0012); H -= hole
    c = P.color(20, palette, .05) * f * np.exp(cv.spectral(22, 1.8, 6, 120) * F(.06) + a * F(.02) + mark * F(.02))[..., None]; c = mix(c, c * 1.12, chip * .5); c = mix(c, c * np.array([.55, .50, .43], F), sat(hole / .0012) * .7); st = smooth(.7, 2.2, cv.spectral(27, 2.0, 3, 60, ax=2)); c = mix(c, c * np.array([.72, .68, .60], F), sat(st * .5 + smooth(.02, .001, d) * .35)); joints(cv, H, c, d, seed + 60, joint, -.0050, .1); return Ground(cv, H, c, (worn * .3).astype(F) if kind == 'lime' else 0.0, .04)


def asphalt(seed=301, size=4.0, stone=('#8d8981', '#9a958b', '#7a7772', '#a9a397', '#6b6965', '#b9b1a1', '#857d72'), binder='#5d5a54', dust='#a39a8a'):
    """Old tarmac: graded stones from 2 to 17 mm in a dark binder that has worn off their tops, dust in the pores, two fine cracks."""
    cv = Canvas(N, size, seed); g = np.random.default_rng(seed); px = cv.px; wear = smooth(-1.5, 1.5, cv.band(1, 1.1) + .5 * cv.band(2, .30) + .3 * cv.band(3, .10)); a = grain(cv, 1, .0022, .007); b = grain(cv, 2, .0020, .0040); H = (-.0014 - .0007 * wear + a * F(.0004) + b * F(.00015)).astype(F); W = np.zeros((N, N), np.int32)
    for n, r0, r1 in ((46000, .0050, .0088), (170000, .0030, .0052), (420000, .0014, .0030)): x, y = spread(g, size, n); q = g.uniform(r0, r1, n); strew(cv, H, W, x, y, g.normal(-.0002, .0003, n) - q * .9, q, n + seed, flat=.9, steep=3.2, tilt=.13, oval=(.6, 1.0), start=1 + int(W.max()))
    m = int(W.max()) + 1; pal = np.array([lin(q) for q in stone]); k = g.choice(len(stone), m, p=np.array([5, 4, 4, 2.0, 3, .6, 1.4]) / 20); cs = (pal[k] * np.exp(g.normal(size=(m, 1)) * .11)).astype(F)[W]; on = (W > 0).astype(F)
    L = crack(g, .3, 1.1, .25, 3.4, .0019, .34, .9) + crack(g, 2.6, 3.0, 2.0, 1.7, .0014, .4, .6) + crack(g, 1.2, 2.7, -.6, .8, .0012, .4, .4); D, w = cv.polylines(L, .03); D = D + a * F(.0007) + cv.band(8, .012) * F(.0007); cr = smooth(px * .8, -px * .8, D - w); rim = smooth(.012, .001, D - w) * smooth(-.4, 1.0, cv.band(9, .035)); H = H + cv.band(4, .8) * F(.0016) + cv.band(5, .16) * F(.0004) - cr * F(.0055) - rim * F(.0012)
    film = smooth(1.0, -.1, wear + F(.12) * a) * F(.36); c = lin(binder) * np.exp(a * F(.09) + b * F(.07))[..., None]; c = mix(c, lin(dust) * np.exp(b * F(.1))[..., None], smooth(-.1, 1.2, wear + F(.2) * cv.band(10, .06)) * F(.34)); c = mix(c, cs * np.exp(b * F(.05) + a * F(.03))[..., None], on * (1 - film))
    c = c * np.exp(cv.band(11, .9) * F(.03) + cv.band(12, .22) * F(.03))[..., None]; c = mix(c, lin(dust), smooth(.6, 2.4, cv.spectral(13, 2.0, 2, 60)) * F(.24) * (1 - F(.5) * on)); oil = np.zeros((N, N), F)
    for _ in range(9): R = g.uniform(.015, .06); ix, X, Y = cv.stamp(*(g.random(2) * size), R * 1.8); q = np.hypot(X, Y) / R + cv.band(14, .05)[ix] * F(.2); oil[ix] = np.maximum(oil[ix], smooth(1.3, .4, q) * g.uniform(.15, .5))
    c = c * (1 - F(.42) * oil)[..., None]; c = mix(c, lin('#3f3c37'), cr * F(.7)); c = c * (1 - F(.16) * rim)[..., None]; return Ground(cv, H, c, 0.0, .02)


def concrete(seed=311, size=4.0, tone_='#a5a199', joint='#5f594f'):
    """Yard concrete: plates of 2 m with sawn joints, broom marks, pores, worn spots where the pebbles show, hair cracks and the rims of dried puddles."""
    cv = Canvas(N, size, seed); g = np.random.default_rng(seed); px = cv.px; a = grain(cv, 1, .0025, .008); b = grain(cv, 2, .0020, .0040); half = size / 2; jx = np.abs((cv.x + half / 2) % half - half / 2); jy = np.abs((cv.y + half / 2) % half - half / 2); d = np.minimum(jx, jy) - F(.0026) + cv.band(3, .012) * F(.0003); pid = ((cv.x // half).astype(int) % 2) * 2 + (cv.y // half).astype(int) % 2
    # the smooth skin of cement has scaled off in patches with a sharp rim; below it lies sand with pebbles
    q = cv.band(24, .55, 2.0) + .55 * cv.band(25, .11) + .30 * cv.band(26, .035) + .10 * a; worn = smooth(.84, .98, q); part = smooth(.1, .9, q); broom = grain(cv, 5, .0024, .0060, ax=26, rot=.02) * smooth(-1.6, .8, cv.band(36, .5)) * (1 - worn)
    H = (cv.band(4, .6) * F(.0011) + broom * F(.00024) + a * (F(.00012) + worn * F(.00030)) + b * (F(.00008) + worn * F(.00016)) - worn * F(.0011)).astype(F); W = np.zeros((N, N), np.int32)
    for k, lo, hi, up in ((260000, .0014, .0032, .0002), (52000, .0030, .0090, .0004)): x, y = spread(g, size, k); q = lo + (hi - lo) * g.random(k) ** 2; w = at(cv, worn, x, y); strew(cv, H, W, x, y, at(cv, H, x, y) - q * .9 + np.where(w > .5, up, -.0006 + .0005 * at(cv, part, x, y)), q, seed + k, sides=7, flat=.9, steep=3, tilt=.12, oval=(.6, 1), start=1 + int(W.max()))
    quads = [[(i * half + .0026, j * half + .0026), ((i + 1) * half - .0026, j * half + .0026), ((i + 1) * half - .0026, (j + 1) * half - .0026), (i * half + .0026, (j + 1) * half - .0026)] for i in (0, 1) for j in (0, 1)]; T = H.copy(); bite(cv, H, quads, seed + 1, 7, (.002, .030), out=.003); chip = sat((T - H) / .0012) * (d > 0)
    hole = np.maximum(pocks(cv, seed + 4, 26000, .0009, .0042, .8, power=5), pocks(cv, seed + 5, 30000, .0008, .0022, .9, smooth(.5, 1.6, cv.band(27, .3)))); H -= hole; L = crack(g, .25, 1.55, .5, 1.9, .0011, .26, .35) + crack(g, 3.75, 2.6, 2.3, 1.3, .0009, .30, .3) + crack(g, 2.3, .55, -.3, .9, .0008, .34, .3); D, w = cv.polylines(L, .02); cr = np.maximum(smooth(px, -px * .5, D + a * F(.0005) + b * F(.0003) - w), smooth(px * 1.4, px * .2, D) * (w > .0003) * F(.6)); H -= cr * F(.003)          # (never thinner than the picture can show, or it falls apart into dots)
    pal = np.array([lin(v) for v in ('#8f8a80', '#a89f90', '#7b7873', '#b8b1a3', '#94826f', '#a19a8d')]); m = int(W.max()) + 1; c = lin(tone_) * np.exp(cv.spectral(7, 1.8, 3, 160) * F(.055) + a * F(.035) + b * F(.045) + broom * F(.040) + g.normal(size=4).astype(F)[pid] * F(.045))[..., None]; c = mix(c, lin('#969086') * np.exp(a * F(.09) + b * F(.12))[..., None], worn * F(.70)); c = mix(c, (pal[g.integers(0, 6, m)] * np.exp(g.normal(size=(m, 1)) * .1)).astype(F)[W], (W > 0) * (F(.35) + F(.45) * worn))
    # dried puddles: a slightly darker floor with a pale and a dark line where the water stood last
    q = cv.band(8, .75, 1.8) + .16 * cv.band(9, .10); tide = np.exp(-((q - 1.02) / .035) ** 2) + .6 * np.exp(-((q - 1.22) / .03) ** 2); c = c * (1 - F(.055) * smooth(1.0, 1.08, q) - F(.07) * tide + F(.05) * np.exp(-((q - .93) / .05) ** 2))[..., None]; st = smooth(.9, 2.3, cv.spectral(10, 2.3, 2, 24)); c = mix(c, c * np.array([.74, .68, .60], F), st * F(.42)); rust = smooth(2.0, 3.2, cv.spectral(28, 1.7, 5, 220)); c = mix(c, c * np.array([.80, .60, .44], F), rust * F(.55))
    for _ in range(3):                                                          # a wheel that turned on the spot
        R = g.uniform(.25, .7); x0, y0 = g.random(2) * size; t0 = g.random() * 6.28; ix, X, Y = cv.stamp(x0, y0, R * 1.2); q = np.exp(-((np.hypot(X, Y) - R) / g.uniform(.012, .022)) ** 2) * smooth(math.cos(g.uniform(.5, 1.1)), 1, np.cos(np.arctan2(Y, X) - t0)); c[ix] = c[ix] * (1 - F(.26) * q * smooth(-1.2, .8, cv.band(29, .01)[ix] + broom[ix] * F(.5)))[..., None]
    c = mix(c, c * 1.1, chip * .6); c = mix(c, c * np.array([.50, .47, .42], F), sat(sat(hole / .0012) * .75 + cr * .8)); c = mix(c, c * np.array([.80, .77, .71], F), smooth(.03, .002, d + a * F(.002)) * F(.6)); joints(cv, H, c, d, seed + 60, joint, -.0050, .08); return Ground(cv, H, c, 0.0, .03)


# ---------------------------------------------------------------- light
def shade_of(look):
    """Light in an open street in the shade: sky, and sunshine thrown back by street and houses (the same in src/render/look.js and level.py)"""
    return ((look.mid * .5 + look.hor * .3 + look.zen * .2) * look.power * .72 + look.sun * (max(.15, look.dir[2]) / math.pi) * (.12 * look.wall + .10 * look.street)).astype(F)


def daylight(t, look):
    """→ (light of sun and sky, light of the sky alone, how open every point is 0..1): linear colours."""
    cv, H = t.cv, t.H; d = look.dir; d = (np.array([-d[1], d[0], d[2]]) if t.turned else d).astype(F); n = cv.normal(H); E = sky(cv, H, t.reach); S = sun(cv, H, d); S = S + (1 - S) * t.thin; E = E + (1 - E) * t.thin * F(.6); c = t.c * (t.dim[..., None] if np.ndim(t.dim) else t.dim); sunny = (look.sun / math.pi).astype(F); amb = shade_of(look); alb = c.mean(-1)
    e = S * (np.clip(n @ d, 0, 1) * (1 - t.thin * F(.6)) + F(.6 * d[2]) * t.thin); back = cv.blur(e * alb, .006) * (1 - E) * 1.5; tint = c.mean((0, 1), dtype=float).astype(F); tint /= tint.mean()          # what the lit flanks throw into the gaps, in their colour
    a = c * (amb * (E / (1 - .65 * alb * (1 - E)))[..., None]); lit = c * (sunny * (e[..., None] + back[..., None] * tint)) + a
    if np.ndim(t.gloss) or t.gloss: h = d + (np.array([0, -.80, .52], F) if t.turned else np.array([-.80, 0, .52], F)); h /= np.linalg.norm(h); lit = lit + (look.sun * .05).astype(F) * (np.clip(n @ h, 0, 1) ** 60 * S * t.gloss)[..., None]
    return lit, a, E


def rainlight(t, look, bump=1.5):
    """Rain on stone at night: dark cool granite under a film of water. The picture is neutral and bright (the strip of the map brings colour and darkness), and it
    glitters where the bumps of the stones face the lamps further down the street. Same result as daylight()."""
    cv, H = t.cv, t.H; n = cv.normal(H); E = sky(cv, H, t.reach); c = t.c * (t.dim[..., None] if np.ndim(t.dim) else t.dim); g = c @ np.array([.3, .59, .11], F); c = mix(np.repeat(g[..., None], 3, 2), c, .5) * np.array([.95, 1.0, 1.07], F); m = float(g.mean()); c = c * ((g / m) ** .3)[..., None]
    f = cv.normal(cv.blur(H, .0040) * F(.62) + cv.blur(H, .0013) * F(.30) + H * F(.08), bump); up = n[..., 2]; hollow = sat((cv.blur(E, .002) - .45) / .45); s = np.zeros(g.shape, F)
    for x, y, k, w in ((-.16, .04, 30, .60), (-.34, .12, 22, .50), (-.48, -.08, 70, 1.1), (.10, .16, 60, .30)):
        if t.turned: x, y = -y, x
        h = np.array([x, y, 1.0], F); h /= np.linalg.norm(h); s += w * np.clip(f @ h, 0, 1) ** k
    a = c / m * .060 * (E * (.45 + .55 * up) * (.5 + .5 * hollow))[..., None]; b = look.d['wet'].get('bright', 1.0); return (a + (s * (.03 + .97 * hollow) * (g / m) ** .5 * .105)[..., None] * np.array([.97, 1.0, 1.04], F)) * b, a, E
