"""Ground of the tea gardens after the rain (look karadeniz): wet dark earth with stones and roots, mossy steps and paving, lush banks, the floor of the
misty wood, dripping rock, dry stone walls, planks and the canopy of the tea itself. The way of working is that of kit_uludag_tiles.py and floors.py.

    python tools/bake/karadeniz_tiles.py [names …] [--draft] [--out folder] [--quality 74]      → assets/tiles/karadeniz/<name>.webp"""
import math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'textures'))
import texkit as tk
from texkit import Canvas, F, lin, mix, ramp, sat, smooth
from PIL import Image
import floors as G
from floors import Ground
from relief import at, bite, grain, points, spread, strew
import kit_uludag_tiles as U
from kit_uludag_tiles import Draw, litter, pressed, seam, src, tint
from look import Look, ROOT

DRAFT = '--draft' in sys.argv
FINE = 1024 if DRAFT else 4096
RIVER = ('#7f8279', '#6d716a', '#8f9187', '#5d615c', '#9c9b8e', '#777268', '#686d72', '#85806f')                                     # rounded stones of the stream, wet: grey, green, blue
FIELD = ('#93795c', '#7f6a52', '#a58b6c', '#6b5a48', '#b09a7c', '#877057', '#77644f', '#9a8670')                                     # stones that lie in the soil of the trail: grey-brown (the grey of the stream turned sky-blue on the red earth, like confetti)
SOIL = '#83583a'                                                                # the red-brown clay of Rize


def many(cv, n): return int(n * (.30 if DRAFT else 1))                         # a draft cannot show the finest grains anyway


def pebbles(cv, H, c, n, r0, r1, seed, where, sink=.55, pal=RIVER, mossy=.0, round_=True, power=1.7):
    """Stones from the river, sunk into the ground, some with moss on their backs → height, colour"""
    g = np.random.default_rng(seed); x, y = points(g, cv.size, n, where, cv); q = r0 + (r1 - r0) * g.random(n) ** power; W = np.zeros((cv.n, cv.n), np.int32); strew(cv, H, W, x, y, at(cv, H, x, y) - q * sink, q, seed + 1, sides=9 if round_ else 6, steep=1.25 if round_ else 1.7, tilt=.45, flat=.80, rag=.16 if round_ else .4, oval=(.62, 1))
    on = W > 0; k = np.concatenate([[[1, 1, 1]], np.array([lin(v) for v in pal])[g.integers(len(pal), size=n)] * np.exp(g.normal(size=(n, 1)) * .16)]).astype(F); a = grain(cv, seed + 2, .003, .010); b = grain(cv, seed + 3, .0020, .0042); vein = np.exp(-(cv.band(seed + 6, .05) / .10) ** 2) * smooth(.4, 1.4, cv.band(seed + 7, .3))
    cs = k[W] * np.exp(a * F(.07) + b * F(.09) + cv.band(seed + 5, .02) * F(.07))[..., None]; cs = mix(cs, cs * 1.35, vein * F(.6)); H = H + on * (a * F(.00025) + b * F(.0001))
    if mossy: m = smooth(1.15 - mossy, 1.75 - mossy, cv.band(seed + 4, .035) + .9 * cv.band(seed + 8, .35)) * on; cs = mix(cs, green(cv, seed + 9), m * F(.92)); H = H + m * F(.0024)
    return H, np.where(on[..., None], cs, c)


def green(cv, seed, dark='#2c3f16', mid='#5a7a2a', light='#a2b64c'):
    """The colour of moss: tufts, light on the tips."""
    t = .5 + .17 * cv.band(seed, .010) + .14 * grain(cv, seed + 1, .0025, .006) + .16 * cv.band(seed + 2, .10); return ramp(t, [(0, dark), (.5, mid), (1, light)])


def earth(cv, seed, loose, hard=0.0, gravel=1.0, base=0.0, tone_=SOIL, stones=RIVER):
    """Wet mountain soil: smooth where wheels and feet have kneaded it, crumbs and small gravel beside that. → height, colour"""
    g = np.random.default_rng(seed); c, h = src(cv, 'soil', 11); c = tint(c, tone_, .42); a = grain(cv, seed + 1, .003, .010); b = grain(cv, seed + 2, .0020, .0042); soft = 1 - hard; big = cv.band(seed + 4, .55); size = cv.size; W = np.zeros((cv.n, cv.n), np.int32)
    H = (h * soft * F(.0021) + big * F(.007) + cv.band(seed + 5, .10) * F(.0018) * soft + a * F(.00035) * (.3 + .7 * soft) + b * F(.00015) + base).astype(F); c = c * np.exp(a * F(.05) + b * F(.06) + cv.band(seed + 6, .35) * F(.06) - big * F(.05))[..., None]; c = mix(c, tint(c, '#a5744a', .4), smooth(.3, 1.7, big + .4 * cv.band(seed + 7, .06)) * F(.42)); where = sat(loose * soft)
    for n, lo, hi, up in ((200000, .0016, .0034, .5), (42000, .0030, .0075, .5), (4600, .0065, .0160, .55)):                                    # crumbs of soil
        n = many(cv, int(n * max(.05, float(where.mean())) * 1.6)); x, y = points(g, size, n, where, cv); r = lo + (hi - lo) * g.random(n) ** 2; T = np.zeros_like(W); strew(cv, H, T, x, y, at(cv, H, x, y) - r * (1 - up), r, seed + n, sides=8, steep=1.5, tilt=.8, flat=.62); q = np.concatenate([[1.0], np.exp(g.normal(size=n) * .15 - .03)]).astype(F); c = c * q[T][..., None]
    pal = np.array([lin(v) for v in stones])
    for n, lo, hi, sink in ((15000, .0018, .0044, .62), (4300, .0040, .0110, .60), (760, .0110, .0240, .62)):                                   # gravel, washed clean by the rain
        n = many(cv, int(n * gravel)); x, y = points(g, size, n, np.maximum(.26 * soft + .20, where), cv); r = lo + (hi - lo) * g.random(n) ** 1.8; T = np.zeros_like(W); strew(cv, H, T, x, y, at(cv, H, x, y) - r * sink, r, seed + n + 1, sides=7, steep=1.5, tilt=.6, flat=.8, oval=(.6, 1), rag=.3); on = T > 0; q = np.concatenate([[[1, 1, 1]], pal[g.integers(len(pal), size=n)] * np.exp(g.normal(size=(n, 1)) * .17)]).astype(F); c = np.where(on[..., None], q[T] * np.exp(a * F(.05) + b * F(.06))[..., None], c)
    return H, c


LEAF = ('#8a5f2c', '#a97c36', '#6d4a26', '#b59645', '#5a3f22', '#7d6a2e', '#93a03e')                                                    # alder, hazel and chestnut, brown and yellow, wet


def leaves(cv, dr, n, seed, L=(.030, .060), where=None, pal=LEAF, wide=.36):
    r = np.random.default_rng(seed)
    for _ in range(n):
        x, y = r.random(2) * cv.size
        if where is not None and r.random() > where[int((1 - y / cv.size) * cv.n) % cv.n, int(x / cv.px) % cv.n]: continue
        l = r.uniform(*L); dr.leaf(x, y, r.uniform(0, 6.28), l, l * wide * r.uniform(.8, 1.2), lin(pal[r.integers(len(pal))]) * r.uniform(.75, 1.15), r.integers(110, 210))


def twigs(cv, dr, n, seed, L=(.10, .30)):
    r = np.random.default_rng(seed)
    for _ in range(n): x, y = r.random(2) * cv.size; a = r.uniform(0, 6.28); l = r.uniform(*L); q = lin('#5d4a36') * r.uniform(.7, 1.2); dr.needle(x, y, a, l, .0028, q, 220); [dr.needle(x + math.cos(a) * l * t, y + math.sin(a) * l * t, a + s * .7, l * .3, .0017, q, 200) for t, s in ((.35, 1), (.6, -1))]


def roots(cv, H, c, lines, seed, bury=0.0):
    """Roots across the ground: polylines [(x, y) …] with a width that runs out; bark, light worn backs. → height, colour, mask"""
    M = np.zeros((cv.n, cv.n), F); Z = np.zeros((cv.n, cv.n), F)
    for P, w0, w1 in lines:
        n = len(P) - 1
        for i in range(n):
            (xa, ya), (xb, yb) = P[i], P[i + 1]; wa, wb = w0 + (w1 - w0) * i / n, w0 + (w1 - w0) * (i + 1) / n; L = math.hypot(xb - xa, yb - ya); ix, X, Y = cv.stamp((xa + xb) / 2, (ya + yb) / 2, L / 2 + max(wa, wb) * 2.4); ux, uy = (xb - xa) / L, (yb - ya) / L; s = np.clip((X * ux + Y * uy) / L + .5, 0, 1); d = np.hypot(X - (s - .5) * L * ux, Y - (s - .5) * L * uy); w = wa + (wb - wa) * s; q = np.clip(d / w, 0, 1.6); z = np.sqrt(np.clip(1 - (q / 1.05) ** 2, 0, 1)) * w * 1.15; Z[ix] = np.maximum(Z[ix], z); M[ix] = np.maximum(M[ix], smooth(1.06, .92, q))
    if bury: Z = np.maximum(Z - (F(bury) + F(.55 * bury) * cv.band(seed + 5, .22)) * F(.022) * smooth(0, .03, Z), 0); M = M * smooth(.0004, .0035, Z)      # they dive into the ground and come up again
    f = cv.band(seed, .012, ax=1.0) * F(.10) + grain(cv, seed + 1, .0024, .007) * F(.10); cs = mix(lin('#3f2e20'), lin('#8d6f4e'), smooth(.25, 1.0, Z / (Z.max() * .60 + 1e-6)) * F(.8)) * np.exp(f)[..., None]; dark = smooth(0, 1, cv.blur(M, .016)) * (1 - M); c = c * (1 - F(.45) * dark)[..., None]
    return H + Z + M * F(.0008) * f, mix(c, cs, M), M


def path(r, x, y, a, L, n=16, bend=.22, pull=None):
    P = [(x, y)]
    for _ in range(n): a += r.normal(0, bend) + (0 if pull is None else .10 * (pull - a)); x += L / n * math.cos(a); y += L / n * math.sin(a); P.append((x, y))
    return P


# ---------------------------------------------------------------------------------------------------------------- the ground
def lane(cv): return np.abs((cv.y - F(1.2) + 2) % 4 - 2)                      # distance to the middle of the lane (z = -1.2: the game lays v = -z / 4)


def tyres(cv, tracks, depth, seed, worn=(-1.5, .6)):
    """Tracks of knobbly tyres along the lane, each with its own way: (y, sway, phase, half width, how deep) → height, how hard pressed 0..1. Blocks of rubber leave their print, the soil swells at both sides."""
    H = np.zeros((cv.n, cv.n), F); M = np.zeros((cv.n, cv.n), F); rag = cv.band(seed, .011) * F(.10) + cv.band(seed + 1, .034) * F(.14); wear = smooth(*worn, cv.band(seed + 2, .7, ax=2.5) + .3 * cv.band(seed + 3, .07)); w2 = 2 * np.pi * cv.u
    for i, (y0, sway, ph, w, k) in enumerate(tracks):
        d = (cv.y - F(y0) - F(sway) * np.sin(w2 + ph) - F(sway * .35) * np.sin(2 * w2 + 2.1 * ph)); d = (d + 2) % 4 - 2; q = d / F(w) + rag; on = smooth(1.18, .72, np.abs(q)) * wear * F(k); lug = cv.u * 76 + np.abs(q) * F(.42) * (1 if i % 2 else -1); mid = smooth(.30, .20, np.abs((lug % 1) - .5)) * smooth(.52, .44, np.abs(q)); side = smooth(.32, .22, np.abs(((lug + .5) % 1) - .5)) * smooth(.50, .60, np.abs(q)) * smooth(1.02, .94, np.abs(q)); rim = np.exp(-((np.abs(q) - 1.45) / .32) ** 2) * wear * F(k)
        H = H - on * F(depth) * (F(.42) + F(.58) * np.maximum(mid, side)) + rim * F(depth * .42); M = np.maximum(M, on)
    return H, M


def trail(seed=1901):
    """The lane: black earth kneaded by the rain, small stones of the stream in it, prints of tyres, a few leaves. Nothing in it is large enough to be known again: the picture comes back every 4 m, and
    the roots and big stones it once had lay under the wheel at the same place again and again."""
    cv = Canvas(FINE, 4.0, seed); T, M = tyres(cv, ((2.15, .035, .3, .032, .9), (1.27, .030, 4.1, .031, .8), (.86, .040, 1.2, .029, .6), (3.62, .035, 3.3, .030, .7), (2.62, .025, .9, .028, .5)), .0075, 131, (-5.5, 1.5)); big = cv.band(21, 1.3); packed = smooth(1.95, .7, lane(cv) + .16 * big); loose = sat(.16 + .72 * (1 - packed) + .40 * smooth(.2, 1.5, cv.band(22, .35) + .5 * cv.band(23, .08))) * (1 - .6 * M); r = np.random.default_rng(71)
    H, c = earth(cv, 41, loose, sat(M * .9 + .25 * packed), .42, T + cv.band(24, .30) * F(.0050), stones=FIELD); hol = smooth(.2, -1.4, cv.band(24, .30) + .35 * big); c = c * (1 - F(.13) * M - F(.17) * hol)[..., None]                   # hollows hold the water: darker
    H = H - F(.004); H, c = pebbles(cv, H, c, 900, .008, .020, 45, .30 + .7 * (1 - packed), .50, FIELD, power=1.6); H, c = pebbles(cv, H, c, 420, .018, .034, 49, .30 + .7 * (1 - packed), .56, FIELD, power=1.8)
    dr = Draw(cv); leaves(cv, dr, 90, 52, (.022, .038), where=.25 + .75 * (1 - packed)); twigs(cv, dr, 26, 53, (.05, .11)); U.needles(cv, dr, many(cv, 700), 51, ('#7d5a30', '#6b4a28', '#9a7a45'), (.014, .030), .0009, where=.25 + .75 * (1 - packed)); H, c = litter(cv, H, c, dr); wetgloss = sat(.15 + .55 * packed + .4 * M).astype(F)
    return Ground(cv, H, c, wetgloss * F(.9), .04)


def lush(cv, seed, dens=1.0, where=None, pal=('#1f3d12', '#2f5a1b', '#447a28', '#62993a', '#8dbb50'), L=(.034, .078)):
    """Grass of a rainy country: long, soft, deep green, light on the tips → Draw"""
    dr = Draw(cv); r = np.random.default_rng(seed); f = cv.band(seed + 1, .45); lay = cv.band(seed + 2, .6); n = many(cv, int(56000 * dens)); P = r.random((n, 2)) * cv.size; j0 = np.floor((1 - P[:, 1] / cv.size) * cv.n).astype(int) % cv.n; j1 = np.floor(P[:, 0] / cv.px).astype(int) % cv.n; ok = np.ones(n, bool) if where is None else r.random(n) < where[j0, j1]
    pal = [lin(q) for q in pal]; g = f[j0, j1]; A = 1.2 + .9 * lay[j0, j1] + r.normal(0, 1.0, n); l = r.uniform(*L, n); W = r.uniform(.0012, .0026, n) * (1.5 if DRAFT else 1); K = np.clip(r.normal(1.9 + .7 * g, 1.0), 0, 4).astype(int); V = r.uniform(.85, 1.15, n)
    for i in np.flatnonzero(ok): t = i / n; dr.needle(*P[i], A[i], l[i], W[i], pal[K[i]] * ((.52 + .72 * t) * V[i]), 50 + 190 * t)
    return dr


def herbs(cv, dr, n, seed, where=None, broad=1.0):
    """Clover, plantain, small ferns and the white and blue stars between the grass."""
    r = np.random.default_rng(seed); ok = lambda x, y: where is None or r.random() < where[int((1 - y / cv.size) * cv.n) % cv.n, int(x / cv.px) % cv.n]
    for _ in range(int(n // 11 * broad)):                                      # broad leaves in a rosette, low between the grass
        x, y = r.random(2) * cv.size; q = lin(('#2f5c1e', '#3f7529', '#28501a')[r.integers(3)]); a0 = r.uniform(0, 6.28); k = r.integers(5, 8); l = r.uniform(.045, .080)
        if ok(x, y): [dr.leaf(x, y, a0 + 6.283 * i / k + r.normal(0, .16), l * r.uniform(.7, 1.1), l * .27, q * r.uniform(.8, 1.15), 150) for i in range(k)]
    for _ in range(n):                                                         # clover
        x, y = r.random(2) * cv.size; q = lin(('#3f7a2a', '#4f8a32', '#336622')[r.integers(3)]) * r.uniform(.8, 1.15); a0 = r.uniform(0, 6.28)
        if ok(x, y): [dr.leaf(x, y, a0 + k * 2.09, .019, .0090, q, 185) for k in range(3)]
    for _ in range(n // 8):                                                    # fronds of fern
        x, y = r.random(2) * cv.size; a0 = r.uniform(0, 6.28); L = r.uniform(.11, .22); q = lin(('#4a8430', '#5c983a', '#376b26')[r.integers(3)])
        if ok(x, y): [dr.leaf(x + math.cos(a0) * L * t, y + math.sin(a0) * L * t, a0 + s * 1.15, L * .30 * (1 - t) + .008, .0040, q * r.uniform(.85, 1.15), 225) for t in np.linspace(.08, .95, 12) for s in (-1, 1)]
    for _ in range(n // 6):                                                    # stars
        x, y = r.random(2) * cv.size; R = r.uniform(.006, .010); a0 = r.uniform(0, 6.28); q = lin(('#f4f3ea', '#f4f3ea', '#8f9ee0', '#f2dc58', '#e9a8c4')[r.integers(5)])
        if ok(x, y): [dr.leaf(x, y, a0 + 1.2566 * j, R, R * .42, q, 250) for j in range(5)]; dr.poly([(x + R * .28 * math.cos(t), y + R * .28 * math.sin(t)) for t in np.arange(6) * 1.047], lin('#e8c030'), 255)


def trailedge(seed=1961):
    """Both borders of the lane (see kit_uludag_tiles.trailedge for the place of the seam): wet earth, a ragged step, moss, then lush grass."""
    cv = Canvas(FINE, 4.0, seed); mid = cv.band(22, .35); w = cv.band(23, .7) * F(.016) + cv.band(24, .16) * F(.018) + cv.band(25, .05) * F(.009); vv = (cv.v - F(.3)) % 1 + F(.3); t = F(.5) + F(2.4) * (np.maximum(F(.612) - vv, vv - F(.968)) + w); g = smooth(.38, .60, t); H, c = earth(cv, 41, sat(.25 + .8 * smooth(.05, .4, t)) * (1 - g), .0, .45, stones=FIELD); c = mix(c, c * .72, smooth(.12, .46, t) * F(.8)); H = H + mid * F(.003) + smooth(.25, .6, t) * F(.040)
    H, c = pebbles(cv, H, c, 90, .018, .058, 42, np.exp(-((t - .36) / .12) ** 2), .66, FIELD, mossy=.55); m = smooth(.38, .52, t + .10 * cv.band(28, .09)) ; H = H + m * F(.012); c = mix(c, green(cv, 81), m); H, c = pebbles(cv, H, c, 26, .03, .085, 43, np.exp(-((t - .52) / .08) ** 2), .60, FIELD, mossy=.8)
    dr = Draw(cv); leaves(cv, dr, 190, 51, where=(1 - g) * (.3 + .7 * smooth(.05, .35, t))); twigs(cv, dr, 6, 57); H, c = litter(cv, H, c, dr); H, c = litter(cv, H, c, lush(cv, 52, 1.05, smooth(.44, .66, t)), .010); dr = Draw(cv); herbs(cv, dr, 420, 54, smooth(.5, .72, t)); H, c = litter(cv, H, c, dr, .013); c = mix(c, c * np.array([.86, .80, .92], F), smooth(.44, .60, t)); return Ground(cv, H, c, (.35 * (1 - g)).astype(F), .04, thin=smooth(.44, .60, t) * F(.45))


def meadow(seed=1921):
    """The banks: long wet grass in tufts, light and dark, clover, plantain and fern, no spot of bare soil."""
    cv = Canvas(FINE, 4.0, seed); c, h = src(cv, 'grass', 11, 2); c = tint(c, '#2a4a18', .45); big = cv.band(21, 1.1); mid = cv.band(22, .32); tuft = cv.band(23, .11); H = (h * F(.004) + big * F(.022) + mid * F(.012) + tuft * F(.007)).astype(F); H, c = litter(cv, H, c, lush(cv, 51, .8), .010); H, c = litter(cv, H, c, lush(cv, 57, .5, smooth(-.6, 1.0, tuft + .6 * mid), ('#2b5718', '#437a26', '#5f9636', '#7fb048', '#a2c862'), (.05, .10)), .016); dr = Draw(cv); herbs(cv, dr, 1300, 53, sat(.5 + .5 * cv.band(27, .5))); H, c = litter(cv, H, c, dr, .012)
    c = c * np.exp(F(.17) * big + F(.13) * mid + F(.08) * tuft)[..., None]; c = mix(c, c * np.array([1.16, 1.02, .78], F), smooth(-.2, 1.5, cv.band(28, .8)) * F(.7)); return Ground(cv, H, c, 0.0, .045, thin=F(.42))


def forestfloor(seed=1911):
    """Below the alders and chestnuts: black humus, wet leaves in layers, deep cushions of moss, roots like snakes, small fern."""
    cv = Canvas(FINE, 4.0, seed); c, h = src(cv, 'forestfloor', 11, 2); c = tint(c, '#3b2b1c', .6); big = cv.band(21, 1.1); mid = cv.band(22, .28); a = grain(cv, 1, .003, .010); b = grain(cv, 2, .0020, .0042); H = (h * F(.0045) + big * F(.022) + mid * F(.007) + a * F(.0005) + b * F(.0002)).astype(F); c = c * np.exp(F(.10) * mid + a * F(.06) + b * F(.07))[..., None]; m = smooth(-.10, .50, big * .75 + mid * .55 + .30 * cv.band(24, .07) + .16 * cv.band(25, .025) - .12)
    r = np.random.default_rng(71); L = []
    for x, y, a0, l, w in ((.3, 3.6, -1.0, 2.4, .050), (2.2, 2.2, .5, 2.2, .040), (3.4, .4, 2.5, 2.0, .046), (1.2, .7, -.6, 1.4, .028), (3.0, 3.3, 3.6, 1.6, .034)):
        P = path(r, x, y, a0, l, 20, bend=.2); L.append((P, w, .008)); [L.append((path(r, *P[k], a0 + s * r.uniform(.5, .9), l * r.uniform(.3, .55), 12, bend=.22), w * .55, .004)) for k, s in ((5, -1), (9, 1), (14, -1))]
    pal = ('#6e4a26', '#855a2c', '#4f3620', '#8f6d34', '#3f2b1a', '#5f4a26', '#a07a3c')
    for i in range(2): dr = Draw(cv); leaves(cv, dr, 1150, 51 + i * 10, (.040, .085), 1 - .85 * m, pal, .40); H, c = litter(cv, H, c, dr, .0045)
    H, c, rt = roots(cv, H, c, L, 75, bury=.35); dr = Draw(cv); leaves(cv, dr, 620, 81, (.040, .080), (1 - .8 * m) * (1 - .7 * rt), pal, .42); H, c = litter(cv, H, c, dr, .005)
    cu = cv.band(26, .16) + .5 * cv.band(27, .06); H = H + m * (F(.030) + F(.010) * cu); H, c = U.moss(cv, H, c, sat(m * (1 - .55 * rt)), 61); mg = green(cv, 83, '#1f3010', '#4c6e20', '#97b045') * np.exp(F(.16) * cu)[..., None]; c = mix(c, mg, m * F(.62)); dr = Draw(cv); leaves(cv, dr, 150, 91, (.034, .062), None, LEAF); twigs(cv, dr, 40, 92); herbs(cv, dr, 620, 54, sat(m * .9 + .10), .4); H, c = litter(cv, H, c, dr, .010); H, c = pebbles(cv, H, c, 70, .015, .075, 42, 1 - .5 * m, .55, mossy=.9); return Ground(cv, H, c, 0.0, .06, thin=m * F(.22))


def cobble(seed=1931, size=3.0):
    """Paving of the village and of the old bridge: round stones of the stream set close to each other, moss and grass in the joints."""
    cv = Canvas(FINE, size, seed); g = np.random.default_rng(seed); a = grain(cv, 1, .003, .010); b = grain(cv, 2, .0020, .0042); H = (cv.band(3, .5) * F(.004) + a * F(.0005) + b * F(.0002) - F(.018)).astype(F); c = lin('#43382a') * np.exp(a * F(.10) + b * F(.10) + cv.band(4, .2) * F(.12))[..., None]; m = smooth(-.7, .8, cv.band(5, .5) + .4 * cv.band(6, .06)); c = mix(c, green(cv, 83, '#233612', '#4d6d26', '#8ea446'), m * F(.9)); H = H + m * F(.006); W = np.zeros((cv.n, cv.n), np.int32); on = np.zeros((cv.n, cv.n), bool); pal = np.array([lin(v) for v in ('#8f9188', '#7c8079', '#a3a296', '#6d726e', '#96907f', '#85898c')])
    # rows that run across the street, stones of different width, like the old caravan roads of the mountains
    y = 0.0; X, Y, R, E = [], [], [], []
    rows = g.uniform(.125, .185, 24); rows = rows[:max(1, int(np.argmin(np.abs(np.cumsum(rows) - size))) + 1)]; rows = rows / rows.sum() * size
    for h in rows:
        x = g.random() * .1; k = []
        while sum(k) < size - .08: k.append(g.uniform(.10, .22))
        k = np.array(k) / sum(k) * size
        for w in k: X.append(x + w / 2); Y.append(y + h / 2); R.append((w, h)); x += w
        y += h
    X, Y, R = np.array(X), np.array(Y), np.array(R); n = len(X); X, Y = X + g.normal(0, .006, n), Y + g.normal(0, .006, n); col = pal[g.integers(len(pal), size=n)] * np.exp(g.normal(size=(n, 1)) * .13); wob = cv.band(9, .05); wob2 = cv.band(10, .018)
    for i in range(n):
        w, h = R[i] / 2 - .003; ix, dx, dy = cv.stamp(X[i], Y[i], max(w, h) * 1.35); t = g.normal(0, .10); dx, dy = dx * math.cos(t) + dy * math.sin(t), dy * math.cos(t) - dx * math.sin(t); q = (np.abs(dx / w) ** 3.0 + np.abs(dy / h) ** 3.0) ** (1 / 3.0) + wob[ix] * F(.035) + wob2[ix] * F(.012); q = np.maximum(q, 0); z = np.sqrt(np.clip(1 - q ** 2.4, 0, 1)) * F(.030) + F(g.uniform(-.006, .004)) - F(.006) + (dx * g.normal(0, .04) + dy * g.normal(0, .04)); hi = (q < 1) & (z > H[ix]); H[ix] = np.where(hi, z, H[ix]); on[ix] |= hi; shade = (.62 + .38 * np.sqrt(np.clip(1 - q ** 3, 0, 1)))[..., None]; c[ix] = np.where(hi[..., None], col[i] * shade, c[ix])
    vein = np.exp(-(cv.band(12, .06) / .09) ** 2) * smooth(.3, 1.4, cv.band(13, .3)); c = np.where(on[..., None], c * np.exp(a * F(.07) + b * F(.10) + cv.band(11, .025) * F(.08) + vein * F(.22))[..., None], c); H = H + on * (a * F(.0003) + b * F(.00014)); mo = on * smooth(1.0, 1.7, cv.band(14, .45) + .5 * cv.band(15, .04)); c = mix(c, green(cv, 85), mo * F(.8)); H = H + mo * F(.002)
    dr = lush(cv, 52, .16, sat((~on) * m)); H, c = litter(cv, H, c, dr, .012); dr = Draw(cv); leaves(cv, dr, 46, 55); H, c = litter(cv, H, c, dr); return Ground(cv, H, c, (on * F(.75)).astype(F), .05)


def step(seed=1941):
    """Eight treads of old steps: hewn grey stone, hollow from many feet, wet, moss in the corners and where nobody treads."""
    old = G.N; G.N = FINE
    try: t = G.treads(seed, ('#696c63', '#5d6159', '#787a70', '#565b56', '#706c5d'), joint='#33291d', moss=.62)
    finally: G.N = old
    cv = t.cv; tt = (cv.v * 8) % 1; rag = .45 * cv.band(92, .07) + .30 * cv.band(94, .022); m = smooth(.62, .92, cv.band(91, .6) * .55 + rag + 1.25 * np.exp(-tt / .10) + .35 * smooth(.90, .99, tt) - .12); a = grain(cv, 97, .003, .010); t.c = (t.c * np.exp(a * F(.05) + cv.band(96, .12) * F(.08))[..., None]).astype(F); H, c = U.moss(cv, t.H, t.c, m, 61, .008); c = mix(c, green(cv, 93, '#26380f', '#587a28', '#a2b852'), m * F(.55)); lic = smooth(1.5, 1.7, cv.band(98, .05) + .5 * cv.band(99, .4)) * (1 - m); c = mix(c, lin('#a5a88e'), lic * F(.55)); dr = Draw(cv); leaves(cv, dr, 110, 95, (.030, .058), where=.25 + .75 * np.exp(-tt / .3)); H, c = litter(cv, H, c, dr); t.H, t.c = H.astype(F), c.astype(F); t.gloss = (F(.8) * (1 - m)).astype(F); return t


def rolled(cv, H, c, n, r0, r1, seed, pal, sink=.42, flat=.62, power=1.8, mossy=0.0, oval=(.62, .96)):
    """Stones that the water has rolled round: low domes with a smooth outline and light backs, each a little sunk into the sand → height, colour, where they are"""
    g = np.random.default_rng(seed); x, y = g.random(n) * cv.size, g.random(n) * cv.size; q = np.sort(r0 + (r1 - r0) * g.random(n) ** power); W = np.zeros((cv.n, cv.n), np.int32); R = np.zeros((cv.n, cv.n), F); z0 = at(cv, H, x, y)
    for i in range(n):
        ix, X, Y = cv.stamp(x[i], y[i], q[i] * 1.12); t = g.uniform(0, math.pi); u, v = (X * math.cos(t) + Y * math.sin(t)) / q[i], (Y * math.cos(t) - X * math.sin(t)) / (q[i] * g.uniform(*oval)); w = np.arctan2(v, u); d = np.hypot(u, v) / (1 + g.uniform(.02, .09) * np.cos(2 * w + g.uniform(0, 6.3)) + g.uniform(.02, .07) * np.cos(3 * w + g.uniform(0, 6.3)))
        h = q[i] * flat * (np.sqrt(np.clip(1 - d ** 2.4, 0, 1)) - sink * .5 + (u * g.normal(0, .10) + v * g.normal(0, .10))) + z0[i]; o = (d < 1) & (h > H[ix]); H[ix] = np.where(o, h, H[ix]); W[ix] = np.where(o, i + 1, W[ix]); R[ix] = np.where(o, d, R[ix])
    on = W > 0; k = np.concatenate([[[1, 1, 1]], np.array([lin(v) for v in pal])[g.integers(len(pal), size=n)] * np.exp(g.normal(size=(n, 1)) * .13)]).astype(F); a = grain(cv, seed + 2, .003, .010); b = grain(cv, seed + 3, .0020, .0042); vein = np.exp(-(cv.band(seed + 6, .05) / .10) ** 2) * smooth(.4, 1.4, cv.band(seed + 7, .3))
    cs = k[W] * (np.exp(a * F(.05) + b * F(.06) + cv.band(seed + 5, .02) * F(.05)) * (1.10 - F(.26) * smooth(.45, 1.0, R)))[..., None]; cs = mix(cs, cs * 1.3, vein * F(.5)); H = H + on * (a * F(.00015) + b * F(.00006))      # (fine sand has settled round the foot of every stone: darker there, light on its back)
    if mossy: m = smooth(1.15 - mossy, 1.75 - mossy, cv.band(seed + 4, .035) + .9 * cv.band(seed + 8, .35)) * on; cs = mix(cs, green(cv, seed + 9, '#3a4524', '#5c6a3a', '#7f8a55'), m * F(.55)); H = H + m * F(.0008)
    return H, np.where(on[..., None], cs, c)


def bed(seed=1937, size=2.0):
    """The bed of the stream: stones of every size, rolled round by the water, wet sand and fine gravel between them, algae on the big ones. The stones are lighter than the sand: broken ones with
    faces of their own were one black hole beside the other in the sun, and the sand between them a yellow sponge."""
    cv = Canvas(FINE, size, seed); a = grain(cv, 1, .003, .010); b = grain(cv, 2, .0020, .0042); big = cv.band(3, .5); H = (big * F(.008) + cv.band(4, .14) * F(.003) + a * F(.0004) + b * F(.0002)).astype(F); c = mix(lin('#696150'), lin('#857b66'), smooth(-1, 1, big + .5 * cv.band(5, .05))) * np.exp(a * F(.09) + b * F(.10))[..., None]
    pal = ('#8f9086', '#7f827a', '#9e9c8e', '#747872', '#a69f8c', '#8b8274', '#7b8480', '#969080', '#b0ac9d')
    for i, (n, r0, r1, sink, moss, flat) in enumerate(((9000, .004, .010, .5, 0, .70), (3600, .009, .021, .5, 0, .62), (1000, .020, .042, .55, 0, .52), (170, .042, .072, .62, .10, .44), (16, .076, .110, .72, .22, .38))): H, c = rolled(cv, H, c, many(cv, n) if n > 2000 else n, r0, r1, 41 + i, pal, sink, flat, 1.5, moss)
    dr = Draw(cv); leaves(cv, dr, 26, 55, (.030, .055)); H, c = litter(cv, H, c, dr); return Ground(cv, H, c, F(.5), .05)


def boards(seed=1951, size=4.0, wide=.20):
    """Planks of alder laid across the way, dark with rain, algae along the gaps, nails."""
    cv = Canvas(FINE, size, seed); g = np.random.default_rng(seed); n = int(round(size / wide)); x = cv.x / wide + F(.05) * np.sin(cv.v * 2 * np.pi); k = np.floor(x).astype(int) % n; f = x - np.floor(x); r = lambda lo, hi, s: np.random.default_rng(seed + s).uniform(lo, hi, n).astype(F)[k]; d = np.minimum(f, 1 - f) * wide - r(.003, .008, 1); a = grain(cv, 1, .0022, .006, ay=14); b = grain(cv, 2, .004, .016, ay=22); ring = np.sin((cv.x + .012 * cv.band(5, .5, ay=5) + .02 * cv.band(6, 1.2, ay=3)) * F(330) + r(0, 6, 2)); on = smooth(0, .0022, d)
    H = (on * F(.030) - F(.030) + on * (r(-.004, .004, 3) + (f - .5) * r(-.006, .006, 4) - F(.004) * np.exp(-d / .006) + a * F(.0005) + b * F(.0004) + ring * F(.0003))).astype(F); pal = np.array([lin(v) for v in ('#5f4e3b', '#524535', '#6d5b43', '#483d31', '#776247', '#40372d')], F); c = pal[np.random.default_rng(seed + 5).integers(0, 6, n)][k] * np.exp(a * F(.11) + b * F(.10) + ring * F(.07) + cv.band(8, .6, ay=2) * F(.09))[..., None]
    for i in range(int(size * size * 5)):                                       # knots
        ix, X, Y = cv.stamp(*(g.random(2) * size), .05); q = np.hypot(X / .010, Y / .016) * g.uniform(.6, 1.3); w = np.exp(-q ** 2) * on[ix]; c[ix] = mix(c[ix], lin('#3a2c1e'), w * F(.8))
    alg = smooth(.25, .95, np.exp(-d / .022) * 1.25 + .5 * cv.band(9, .28) + .34 * cv.band(10, .035) - .35) * on; H, c = U.moss(cv, H, c, smooth(.55, 1.0, alg), 61, .004); c = mix(c, green(cv, 87, '#26330f', '#4e6a26', '#8a9e48'), alg * F(.70)); c = np.where((on < .5)[..., None], lin('#15120d'), c)
    for i in range(n):
        for zy in (-.35, -2.05, -3.45): ix, X, Y = cv.stamp((i + .5) * wide + g.normal(0, .02), (zy + g.normal(0, .02)) % size, .02); q = np.hypot(X, Y) / .0065; c[ix] = mix(c[ix], lin('#6b4a34'), smooth(1.1, .8, q)); c[ix] = c[ix] * (1 - F(.4) * np.exp(-((q - 1.4) / .5) ** 2))[..., None]
    dr = Draw(cv); leaves(cv, dr, 60, 55); H, c = litter(cv, H, c, dr); return Ground(cv, H, c, (on * F(.9) * (1 - alg)).astype(F), .04)


def tea(seed=1971, size=2.4):
    """The canopy of the tea, seen from above: old dark leaves below, thousands of fresh light shoots (two leaves and a bud) on top."""
    cv = Canvas(FINE, size, seed); r = np.random.default_rng(seed); big = cv.band(1, .55); mid = cv.band(2, .16); H = (big * F(.016) + mid * F(.012) - F(.05)).astype(F); c = np.broadcast_to(lin('#0c1a08'), (cv.n, cv.n, 3)).astype(F).copy()
    old = [lin(v) for v in ('#23491a', '#2f5e24', '#1c3d12', '#3a6f2c', '#467a30')]; new = [lin(v) for v in ('#6fa336', '#80b240', '#8fbe4a', '#5e9230', '#9cc856')]
    def layer(n, pal, L, wide, lift, bright):
        dr = Draw(cv)
        for i in range(many(cv, n) if DRAFT else n): x, y = r.random(2) * size; l = r.uniform(*L); dr.leaf(x, y, r.uniform(0, 6.28), l, l * wide, pal[r.integers(len(pal))] * r.uniform(*bright), r.integers(90, 250))
        return litter(cv, H, c, dr, lift)
    H, c = layer(5200, old, (.055, .095), .21, .022, (.55, .85)); H, c = layer(4300, old, (.050, .085), .21, .022, (.8, 1.2)); H, c = layer(3000, old[2:] + new[3:4], (.045, .075), .20, .018, (.9, 1.3))
    dr = Draw(cv); w = sat(.60 + .42 * big + .30 * mid)
    for i in range(many(cv, 5600)):                                            # shoots
        x, y = r.random(2) * size
        if r.random() > w[int((1 - y / size) * cv.n) % cv.n, int(x / cv.px) % cv.n]: continue
        a0 = r.uniform(0, 6.28); q = new[r.integers(5)] * r.uniform(.70, 1.08); l = r.uniform(.026, .046); [dr.leaf(x, y, a0 + s * r.uniform(.75, 1.25), l, l * .22, q * k, 235) for s, k in ((-1, .86), (1, 1.02))]; dr.leaf(x, y, a0, l * .62, l * .10, q * 1.16, 254)
    H, c = litter(cv, H, c, dr, .020); return Ground(cv, H, c, F(.25), .045, thin=F(.30))


# ---------------------------------------------------------------------------------------------------------------- upright: rock, earth, dry stone walls
def broken(cv, seed, n, tilt, off, soft, ax=1.0, ay=1.0, rot=0.0):
    """Broken rock: n cells, each its own tilted plane → height, distance to the edge (m), number of the cell"""
    r = np.random.default_rng(seed); w = cv.band(seed + 3, cv.size / math.sqrt(n) * .5) * F(cv.size / math.sqrt(n) * .05) / cv.size; return cv.facets(r.random((n, 2)), tilt, off, soft, seed + 1, cv.u + w, cv.v - w, 4, ax, ay, rot)


def rockface(seed=1981, size=3.0):
    """Dark basalt that drips: broken faces with sharp edges, ledges that lean back, cushions of moss and small fern on everything that faces up, black streaks of water."""
    n = 1024 if DRAFT else 2048; cv = Canvas(n, size, seed); h1, e1, i1 = broken(cv, 5, 26, .34, .055, .012, 1.5, .8, .18); h2, e2, i2 = broken(cv, 15, 150, .30, .020, .005, 1.25, .85, .1); h3, e3, i3 = broken(cv, 25, 900, .24, .006, .003); big = cv.band(5, .9); H = (big * F(.045) + h1 + h2 + h3 + cv.band(9, .02) * F(.0010) + cv.spectral(10, 1.8, 60, 500) * F(.0006)).astype(F); H = cv.erode(H, 31, .05, .010, 6); cr = smooth(.010, .002, e1 + .004 * cv.band(8, .04)) + .55 * smooth(.006, .001, e2 + .002 * cv.band(18, .03)); H = H - cr * F(.018)
    up = -(np.roll(H, 3, 0) - np.roll(H, -3, 0)) / (6 * cv.px); up = cv.blur(up, .012); g = np.random.default_rng(3); t1 = g.normal(size=26)[i1]; t2 = g.normal(size=150)[i2]; c = ramp(.46 + .10 * t1 + .10 * t2 + .10 * cv.band(11, .4) + .08 * cv.band(12, .03) + .08 * cv.spectral(13, 1.2, 80, 500), [(0, '#2b2e2a'), (.5, '#555950'), (1, '#8c8d80')]); c = mix(c, c * np.array([1.10, .86, .60], F), smooth(.5, 1.6, cv.band(14, .5) + .3 * t2) * F(.65)); c = c * (1 - F(.60) * sat(cr))[..., None]; lic = smooth(1.35, 1.6, cv.band(21, .05) + .5 * cv.band(22, .4)); c = mix(c, lin('#8f9478'), lic * F(.5))
    wet = smooth(.35, 1.3, cv.band(15, .16, ay=12) + .5 * cv.band(16, .05, ay=16)); c = c * (1 - F(.60) * wet)[..., None]; m = smooth(.16, .42, up * .9 + .10 * cv.band(18, .08) + .05 * cv.band(28, .02) + .22 * cv.band(19, .7) + .10 * smooth(.02, .0, e1)); tuft = cv.band(20, .014); H = H + m * (F(.020) + F(.006) * cv.band(23, .05) + F(.003) * tuft); H, c = U.moss(cv, H, c, m, 61, .004); c = mix(c, green(cv, 83, '#1c2d0c', '#4f7424', '#a2ba4a'), m * F(.80)); dr = Draw(cv); r = np.random.default_rng(55)
    for _ in range(460):                                                       # small fern and grass that hangs from the ledges
        x, y = r.random(2) * size
        if m[int((1 - y / size) * n) % n, int(x / cv.px) % n] < .5: continue
        a0 = -math.pi / 2 + r.normal(0, .8); q = lin(('#4f8a34', '#74ac48', '#3a6e26', '#8fbc52')[r.integers(4)]); L = r.uniform(.07, .18)
        if r.random() < .6: [dr.leaf(x + math.cos(a0) * L * t, y + math.sin(a0) * L * t, a0 + s * 1.1, L * .32 * (1 - t) + .008, .0050, q * r.uniform(.85, 1.15), 235) for t in np.linspace(.05, .95, 10) for s in (-1, 1)]
        else: [dr.needle(x, y, a0 + r.normal(0, .5), L * r.uniform(.7, 1.2), .0024, q * r.uniform(.8, 1.15), 220) for _ in range(9)]
    H, c = litter(cv, H, c, dr, .014); from_ = __import__('tiles'); return from_.done(cv, H, c, ao=cv.ao(H, .14, 12, 7), cavity=.75, even=(.22, .35), gloss=(sat(.25 + wet) * (1 - m) * F(.9)).astype(F))


def earthwall(seed=1985, size=3.0):
    """Where the way is cut into the hill: black soil, stones, roots that hang out, a mane of moss."""
    n = 1024 if DRAFT else 2048; cv = Canvas(n, size, seed); c, h = src(cv, 'soil', 11, 2, .02); lay = cv.band(20, .5, ax=3.0); mid = cv.band(21, .18); f = cv.band(22, .015); c = tint(c, '#76502f', .45); c = mix(c, tint(c, '#9c6c42', .4), (smooth(-.2, 1.2, lay) * .6)[..., None]); c = c * (1 + .08 * mid + .06 * f)[..., None]; H = (h * .008 + mid * .016 + lay * .018 + f * .0015).astype(F); H, c = pebbles(cv, H, c, 520, .012, .045, 41, np.ones((n, n), F), .45); H, c = pebbles(cv, H, c, 46, .06, .16, 42, np.ones((n, n), F), .42, mossy=.75, power=1.0); r = np.random.default_rng(43); L = []
    for i in range(24): x, y = r.random(2) * size; P = path(r, x, y, -math.pi / 2 + r.normal(0, .7), r.uniform(.3, 1.1), 14, .24, -math.pi / 2); L.append((P, r.uniform(.005, .014), .0014))
    H, c, _ = roots(cv, H, c, L, 75); m = smooth(.35, 1.25, cv.band(44, .5) + .5 * cv.band(45, .05)); H = H + m * F(.012) + m * f * F(.002); c = mix(c, green(cv, 83), m * F(.95)); dr = Draw(cv); herbs(cv, dr, 260, 54, sat(m)); H, c = litter(cv, H, c, dr, .012); from_ = __import__('tiles'); return from_.done(cv, H, c, ao=cv.ao(H, .10, 12, 7), cavity=.7, even=(.2, .35))


def stonewall(seed=1987, size=2.0):
    """Dry walls of the terraces: split field stones without mortar, dark gaps, moss on the heads, ferns out of the joints."""
    n = 1024 if DRAFT else 2048; cv = Canvas(n, size, seed); g = np.random.default_rng(seed); H = (cv.band(3, .3) * F(.006) - F(.09)).astype(F); c = lin('#15120d') * np.exp(cv.band(4, .05) * F(.2))[..., None]; hs = g.uniform(.11, .24, 24); hs = hs[:max(1, int(np.argmin(np.abs(np.cumsum(hs) - size))) + 1)]; hs = hs / hs.sum() * size; y = 0.0; pal = np.array([lin(v) for v in ('#6c7067', '#595d56', '#818276', '#4c504a', '#776f5d', '#626a6b', '#8f8c77')]); w1, w2, w3 = cv.band(9, .09), cv.band(10, .03), cv.band(11, .3); up = np.zeros((n, n), F); fa, fe, fi = broken(cv, 45, 420, .16, .0045, .003); fb, _, _ = broken(cv, 55, 2600, .12, .0014, .002)
    for h in hs:
        x = g.random() * .2; k = []
        while sum(k) < size - .10: k.append(g.uniform(.13, .38) * (1.0 if g.random() < .75 else .55))
        k = np.array(k) / sum(k) * size
        for w in k:
            parts = [(x + w / 2, y + h / 2, w, h)] if h < .15 or g.random() < .72 else [(x + w / 2, y + h * .27, w, h * .54), (x + w / 2, y + h * .77, w, h * .46)]
            for cx, cy, ww, hh in parts:
                a, b = ww / 2 - .003, hh / 2 - .003; ix, dx, dy = cv.stamp(cx, cy, max(a, b) * 1.3); t = g.normal(0, .07); dx, dy = dx * math.cos(t) + dy * math.sin(t), dy * math.cos(t) - dx * math.sin(t); s1, s2 = g.normal(0, .14, 2); q = np.maximum(np.abs(dx / a + s1 * dy / b), np.abs(dy / b + s2 * dx / a)) * F(.72) + (np.abs(dx / a) ** 3 + np.abs(dy / b) ** 3) ** (1 / 3) * F(.28) + w1[ix] * F(.05) + w2[ix] * F(.022); z = (1 - np.clip(q, 0, 1) ** 7) * F(.045) + F(g.uniform(-.024, .018)) - F(.042) + dx * g.normal(0, .12) + dy * g.normal(-.08, .12) + fa[ix] + fb[ix]; hi = (q < 1) & (z > H[ix]); H[ix] = np.where(hi, z, H[ix]); c[ix] = np.where(hi[..., None], pal[g.integers(7)] * np.exp(g.normal(0, .15)), c[ix]); up[ix] = np.where(hi, smooth(.35, .95, dy / b), up[ix])
            x += w
        y += h
    body = H > -.075; r = np.random.default_rng(5); tn = r.normal(size=420)[fi]; c = np.where(body[..., None], c * np.exp(tn * F(.09) + cv.band(12, .010) * F(.05) + w3 * F(.08) + cv.spectral(13, 1.2, 100, 500) * F(.05) - F(.30) * smooth(.003, .0006, fe))[..., None], c); H = H + body * cv.spectral(15, 1.6, 100, 500) * F(.0004); lic = body * smooth(1.35, 1.6, cv.band(21, .04) + .5 * cv.band(22, .3)); c = mix(c, lin('#a2a68c'), lic * F(.55)); m = smooth(.62, .98, up * .75 + .34 * cv.band(16, .06) + .18 * cv.band(26, .02) + .50 * cv.band(17, .5)); H, c = U.moss(cv, H, c, m, 61, .010); c = mix(c, green(cv, 83, '#22340f', '#557a26', '#a6bd4c'), m * F(.70)); dr = Draw(cv); r = np.random.default_rng(55)
    for _ in range(110):
        x, y = r.random(2) * size; a0 = -math.pi / 2 + r.normal(0, .7); L = r.uniform(.06, .16); q = lin(('#4f8a34', '#74ac48', '#3a6e26')[r.integers(3)])
        if H[int((1 - y / size) * n) % n, int(x / cv.px) % n] > -.06: continue
        for _ in range(r.integers(2, 5)): a1 = a0 + r.normal(0, .6); [dr.leaf(x + math.cos(a1) * L * t, y + math.sin(a1) * L * t, a1 + s * 1.1, L * .32 * (1 - t) + .007, .0045, q * r.uniform(.8, 1.15), 250) for t in np.linspace(.05, .95, 9) for s in (-1, 1)]
    H, c = litter(cv, H, c, dr, .03); from_ = __import__('tiles'); return from_.done(cv, H, c, ao=cv.ao(H, .08, 12, 7), cavity=.8, even=(.2, .3), gloss=(body * (1 - m) * F(.5)).astype(F))


MAKE = {f.__name__: f for f in (trail, trailedge, meadow, forestfloor, cobble, step, bed, tea, rockface, earthwall, stonewall)}
WALLS = {'rockface', 'earthwall', 'stonewall'}
# mean display colour in the sun, size of the picture. The light strip of the map is made for these (level.py): bake it again after a change
MEAN = {'trail': (.565, .425, .305), 'trailedge': (.385, .425, .205), 'meadow': (.325, .445, .165), 'forestfloor': (.335, .315, .180), 'cobble': (.500, .490, .425), 'step': (.490, .490, .410), 'bed': (.470, .465, .415), 'boards': (.375, .320, .245), 'tea': (.300, .455, .140)}
SIZE = {'trail': 2048, 'trailedge': 2048}
KB = {'trail': 760, 'trailedge': 560, 'meadow': 340, 'forestfloor': 360, 'cobble': 300, 'step': 270, 'bed': 230, 'tea': 330, 'rockface': 360, 'earthwall': 280, 'stonewall': 280}      # what a picture may weigh, together 4 MB


def put(p, n, q, save):
    """Saves the picture, a little coarser until it weighs what it may"""
    for k in range(q, 40, -3):
        save(k)
        if os.path.getsize(p) <= KB.get(n, 300) * 1024: return


def main():
    import tiles as T
    a = sys.argv[1:]; look = Look('karadeniz'); out = a.pop(a.index('--out') + 1) if '--out' in a else os.path.join(ROOT, 'assets', 'tiles', 'karadeniz'); q = int(a.pop(a.index('--quality') + 1)) if '--quality' in a else 74; names = [v for v in a if not v.startswith('--')] or list(MAKE); os.makedirs(out, exist_ok=True); last = None
    if 'trailedge' in names: names = ['trail', 'trailedge'] + [n for n in names if not n.startswith('trail')]                            # the border takes light and seam from the trail
    for n in names:
        t0 = time.time(); t = MAKE[n](); p = os.path.join(out, n + '.webp'); S = 512 if DRAFT else SIZE.get(n, 1024)
        if n in WALLS: sun, shade = T.light(t, look); r = shade.mean(-1) / np.maximum(sun.mean(-1), .02); im = np.dstack([sun, np.clip(.5 * r / r.mean(), .12, 1)]); im = tk.resize(im.astype(F), S) if im.shape[0] != S else im; put(p, n, q, lambda k: Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(p, 'WEBP', quality=k, method=5, alpha_quality=50)); g = 1
        else:
            T.OUT = min(FINE, 2048); im, g = T.expose(t, look, MEAN[n], last[1] if n == 'trailedge' else None, 1.1); im = seam(last[0], im) if n == 'trailedge' else im
            if n == 'trail': last = im, g
            if im.shape[0] > S: im = tk.resize(im, S)
            put(p, n, q, lambda k: T.save(im, p, k))
        print(f'{n}: {t.size} m, {im.shape[0]} px, mean {np.round(im[..., :3].mean((0, 1), dtype=float), 3)}, gain {np.round(g, 2)}, {os.path.getsize(p) // 1024} KB, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__': main()
