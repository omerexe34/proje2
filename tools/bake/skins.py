"""The fine structure that src/render/skin.js lays over all scenery near the camera: one small tiling picture for every class of tools/bake/skin.py (plaster, cut stone, boards …).

    python tools/bake/skins.py [class …] [--sheet out.jpg]      → assets/tiles/skin.webp (all layers one below the other, SIZE points each)

Every layer is a height field of 1.28 m (400 points per metre) with its own small colours, lit from the upper right like everything else here (relief.py), and kept only as the difference from its
own surroundings: 0.5 = nothing. So it changes neither the colour nor the light of the baked pictures, and disappears by itself in the smaller steps of the mipmap. The game turns
the picture over so that its light comes from the side of the real sun. u runs along the grain (boards, bark, brush strokes)."""
import math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path[:0] = [HERE, os.path.join(ROOT, 'tools', 'textures')]
from texkit import Canvas, F, mix, sat, smooth, ustd
from relief import at, bite, crack, crystals, grain, points, sky, spread, strew, sun
from floors import fossils, granite, lines, pocks

SIZE, M = 512, 1.28                                                          # points of a layer, metres
N = 1024                                                                     # computed at twice the size
OUT = os.path.join(ROOT, 'assets', 'tiles', 'skin.webp')
SUN = np.array([.56, .56, .61], F)                                           # upper right


def canvas(seed): return Canvas(N, M, seed)


def light(cv, H, c, reach=.03, amb=.42):
    """Height and colour factor → brightness compared with an even surface."""
    n = cv.normal(H); S = sun(cv, H, SUN / np.linalg.norm(SUN)); E = sky(cv, H, reach); d = SUN / np.linalg.norm(SUN); lit = np.clip(n @ d, 0, None) / d[2] * S
    return c * ((1 - amb) * lit + amb * E)


def even(cv, x, wide=.045, limit=.8):
    """Only what is finer than about `wide` metres, as a difference from its surroundings."""
    x = np.log(np.maximum(x, .05)); x = x - cv.blur(x, wide); return x


def scratch(cv, seed, n, L, w, bend=.06, angle=None, spread_=3.14):
    """n thin lines → mask 0..1"""
    g = np.random.default_rng(seed); o = []
    for _ in range(n):
        x, y = g.random(2) * cv.size; a = (0 if angle is None else angle) + g.uniform(-spread_, spread_); l = g.uniform(*L); q = g.uniform(*w); t = np.linspace(0, 1, 9); s = bend * l * np.sin(t * math.pi) * g.normal(); o.append(np.column_stack([x + t * l * math.cos(a) - s * math.sin(a), y + t * l * math.sin(a) + s * math.cos(a), q * np.sin(np.clip(t * .9 + .05, 0, 1) * math.pi) ** .5]))
    D, W = cv.polylines(o, .006); return smooth(cv.px * .9, -cv.px * .3, D - W)


def strokes(cv, seed, n, L, w, angle, wobble, group=1, gap=.006):
    """Marks of a tool: grooves with a round floor, several beside each other → depth 0..1"""
    g = np.random.default_rng(seed); D = np.zeros((cv.n, cv.n), F)
    for _ in range(n):
        cx, cy = g.random(2) * cv.size; th = angle + g.normal() * wobble; l = g.uniform(*L); c, s = math.cos(th), math.sin(th); q = g.uniform(.55, 1)
        for j in range(group):
            r = g.uniform(*w); o = (j - (group - 1) / 2) * gap + g.normal() * gap * .08; ix, X, Y = cv.stamp(cx - s * o, cy + c * o, l * .55 + r); u = (X * c + Y * s) / (l * .5); v = (Y * c - X * s) / r; k = np.clip(1 - v * v, 0, 1) * smooth(1.0, .55, np.abs(u)) * (.65 + .35 * u) * q; D[ix] = np.maximum(D[ix], k)
    return D


# ---------------------------------------------------------------- the layers: → (height in metres, colour factor)
def plaster(cv):
    """Lime render: sand in the skin, flat strokes of the trowel with an edge here and there, pinholes, a few hair cracks."""
    g = np.random.default_rng(1); a, b = grain(cv, 1, .003, .010), grain(cv, 2, .0024, .005); area = M * M
    h1, e, _ = cv.facets(cv.jitter_points(9, 13, 3, .95), .022, .0012, .008, 4, *cv.warp(.012, .10, 5), ax=1.7); h2, _, _ = cv.facets(cv.jitter_points(17, 15, 6, .95), .030, .0008, .005, 7, *cv.warp(.008, .06, 8), ax=.7)
    rough = smooth(-.7, 1.3, cv.band(9, .09)); H = h1 + h2 + cv.band(14, .022) * F(.00022) + a * F(.00016) * (.6 + rough) + b * F(.00007); W = np.zeros((N, N), np.int32); k = 52000; x, y = spread(g, M, k); r = g.uniform(.0011, .0024, k); H = H.astype(F); strew(cv, H, W, x, y, at(cv, H, x, y) - r * np.where(at(cv, rough, x, y) > g.random(k) * .9, .62, 1.05), r, 11, sides=6, flat=.95, steep=2.4, tilt=.3, oval=(.7, 1))
    H -= pocks(cv, 12, int(900 * area), .0012, .0042, .8, power=3); D, w = cv.polylines(lines(g, M, 7, (.03, .09), (.0003, .0006), .24, .3), .01); cr = smooth(cv.px, -cv.px * .4, D - w); H -= cr * F(.0016)
    tone = np.exp(g.normal(size=int(W.max()) + 1).astype(F) * .10)[W]; c = np.where(W > 0, tone, 1) * np.exp(cv.band(13, .03) * F(.035) + b * F(.03)); return H, c * (1 - F(.42) * cr)


def cut(cv):
    """Limestone from the chisel: slanting tooth marks in patches, pores that the rain has opened, shell, fine grain."""
    g = np.random.default_rng(2); area = M * M; a, b = grain(cv, 1, .003, .009), grain(cv, 2, .0024, .0046); patch = smooth(-.5, .9, cv.band(3, .16)); m = strokes(cv, 4, 900, (.026, .060), (.0024, .0036), 1.02, .13, 3, .0074) * (.25 + .75 * patch); m2 = strokes(cv, 5, 700, (.012, .035), (.0020, .0036), 1.9, .40, 1) * (1 - patch)
    hole = np.maximum(pocks(cv, 6, int(520 * area), .0012, .0085, .42, smooth(-.6, 1.6, cv.band(7, .12)), 3.0), pocks(cv, 8, int(5200 * area), .0010, .0019, .5, smooth(-.4, 1.5, cv.band(9, .07)) + .10)); A, B = fossils(cv, 10, int(170 * area)); q = cv.band(11, .035); H = q * F(.00060) + cv.band(13, .016) * F(.00022) + a * F(.00018) + b * F(.00009) - m * F(.00115) - m2 * F(.00085) - hole
    D, w = cv.polylines(lines(g, M, 6, (.03, .08), (.0003, .0006), .30, .3), .01); cr = smooth(cv.px, -cv.px * .4, D - w); H -= cr * F(.0016)
    c = np.exp(a * F(.045) + b * F(.055) + cv.band(12, .022) * F(.045)) * (1 + A * F(.16)) * (1 - B * F(.22)) * (1 - F(.14) * sat(hole / .0014)) * (1 - F(.30) * cr); return H, c


def rubble(cv):
    """Broken field stone: small faces that meet in edges, crystals, open cracks, crusts of lichen."""
    g = np.random.default_rng(3); a, b = grain(cv, 1, .003, .010), grain(cv, 2, .0024, .005); u, v = cv.warp(.014, .08, 3); h1, e1, _ = cv.facets(cv.jitter_points(19, 19, 4, .98), .30, .0040, .0028, 5, u, v); h2, _, _ = cv.facets(cv.jitter_points(42, 42, 6, .98), .24, .0009, .0014, 7, *cv.warp(.006, .03, 8)); f, micro = granite(cv, 9, .34)
    H = h1 * F(.85) + h2 * F(.8) + cv.band(10, .05) * F(.0009) + a * F(.00026) + b * F(.00010) + micro; H -= pocks(cv, 11, 1500, .0012, .0060, .55, power=3); D, w = cv.polylines(lines(g, M, 16, (.05, .22), (.0005, .0014), .34, .7), .012); cr = smooth(cv.px, -cv.px * .5, D - w); H -= cr * F(.0036)
    li = np.zeros((N, N), F); k = 130; x, y = g.random(k) * M, g.random(k) * M
    for i in range(k): r = g.uniform(.004, .019); ix, X, Y = cv.stamp(x[i], y[i], r * 1.6); q = np.hypot(X, Y) / r + cv.band(12, .012)[ix] * F(.22); li[ix] = np.maximum(li[ix], smooth(1.12, .86, q) * (F(.45) + F(.55) * smooth(.3, .95, q)) * g.uniform(.4, 1))
    c = f.mean(-1) * np.exp(a * F(.05)) * (1 + li * F(.20)) * (1 - F(.45) * cr); return H + li * F(.0003), c


def tuff(cv):
    """Soft ash stone: sandy, full of round holes, with grains of pale pumice and dark lava standing in it."""
    g = np.random.default_rng(4); area = M * M; a, b = grain(cv, 1, .003, .012), grain(cv, 2, .0024, .006); H = cv.band(3, .05) * F(.0015) + cv.band(4, .022) * F(.0008) + a * F(.00030) + b * F(.00010); H = H.astype(F); W = np.zeros((N, N), np.int32); k = 1900; x, y = spread(g, M, k); r = .0016 + .0085 * g.random(k) ** 2.6; strew(cv, H, W, x, y, at(cv, H, x, y) - r * .55, r, 5, sides=7, flat=.85, steep=1.7, tilt=.5, oval=(.6, 1))
    tone = np.where(g.random(int(W.max()) + 1) < .62, g.uniform(1.06, 1.24, int(W.max()) + 1), g.uniform(.58, .84, int(W.max()) + 1)).astype(F)[W]; st = (W > 0).astype(F)
    hole = np.zeros((N, N), F); k = 1500; x, y = points(g, M, k, smooth(-1.1, 1.3, cv.band(6, .14)), cv); r = .0014 + .0110 * g.random(k) ** 4; bn = cv.band(7, .008)
    for i in range(k): ix, X, Y = cv.stamp(x[i], y[i], r[i] * 1.5); q = np.hypot(X, Y * g.uniform(1, 1.5)) / r[i] + bn[ix] * F(.13); hole[ix] = np.maximum(hole[ix], smooth(1.10, .25, q) * F(r[i] * .60))
    H = H - hole; m = strokes(cv, 8, 90, (.05, .12), (.0035, .0060), 1.15, .22, 1) * smooth(.1, 1.1, cv.band(9, .20)); H -= m * F(.0011); c = np.where(st > 0, tone, 1) * np.exp(a * F(.05) + b * F(.05)) * (1 - F(.16) * sat(hole / .004)); return H, c


def brick(cv):
    """Fired clay: sand on the skin, drag marks along the piece, small pits, burnt spots."""
    g = np.random.default_rng(5); area = M * M; a, b = grain(cv, 1, .003, .009), grain(cv, 2, .0024, .005); dr = grain(cv, 3, .0024, .0075, ax=11); H = (dr * F(.00020) * (.5 + smooth(-1, 1, cv.band(4, .06))) + a * F(.00024) + b * F(.00011) + cv.band(5, .03) * F(.0005)).astype(F); W = np.zeros((N, N), np.int32); k = 21000; x, y = spread(g, M, k); r = .0010 + .0022 * g.random(k) ** 3; strew(cv, H, W, x, y, at(cv, H, x, y) - r * .62, r, 6, sides=6, flat=.9, steep=2.4, tilt=.4)
    hole = pocks(cv, 7, int(1900 * area), .0012, .0062, .55, smooth(-.9, 1.4, cv.band(8, .09)) + .06, 3.2); H -= hole; D, w = cv.polylines(lines(g, M, 22, (.02, .09), (.0004, .0010), .35, .5), .01); cr = smooth(cv.px, -cv.px * .4, D - w); H -= cr * F(.0016)
    tone = np.exp(g.normal(size=int(W.max()) + 1).astype(F) * .17)[W]; burnt = smooth(1.1, 2.2, cv.band(9, .02)); c = np.where(W > 0, tone, 1) * np.exp(a * F(.05) + b * F(.05) + dr * F(.03)) * (1 - F(.28) * burnt) * (1 - F(.18) * sat(hole / .0014)) * (1 - F(.30) * cr); return H, c


def _fibres(cv, seed, rings=.0095, wild=.0065):
    """Growth lines of a sawn board, running along u, with a knot now and then: → value of the line −1..1 (late wood 1), phase"""
    n = max(1, round(M / rings)); w = cv.spectral(seed, 2.4, 1, 26, ax=9) * F(wild) + cv.spectral(seed + 1, 1.8, 8, 90, ax=14) * F(wild * .22); g = np.random.default_rng(seed); X, Y = cv.x, cv.y; d = np.zeros((N, N), F)
    for _ in range(4):
        cx, cy = g.random(2) * M; r = g.uniform(.010, .017); dx = (X - cx + M / 2) % M - M / 2; dy = (Y - cy + M / 2) % M - M / 2; q = np.sqrt((dx / 2.6) ** 2 + dy * dy); d += np.sign(dy) * r * 1.5 * np.exp(-(q / (r * 1.5)) ** 2)
    p = (cv.v + (w + d) / M) * n; s = p % 1; return (smooth(0, .72, s) - smooth(.80, 1, s)).astype(F), p


def wood(cv):
    """Weathered timber: hard lines of the late wood stand out, soft wood washed away, long cracks, pores."""
    g = np.random.default_rng(6); r, p = _fibres(cv, 1); fi = grain(cv, 3, .0024, .0050, ax=34); f2 = grain(cv, 4, .0030, .0100, ax=20); k = np.floor(p).astype(int) % 97; own = g.uniform(.4, 1.25, 97).astype(F)[k]
    H = r * own * F(.00080) + fi * F(.00024) + f2 * F(.00032); o = []
    for _ in range(84):
        x, y = g.random(2) * M; l = g.uniform(.04, .34) * (g.random() < .4) + g.uniform(.02, .09); m = 14; t = np.linspace(0, 1, m); o.append(np.column_stack([x + t * l, y + np.cumsum(g.normal(size=m)) * .00045, g.uniform(.0004, .0015) * np.sin(np.clip(t * .94 + .03, 0, 1) * math.pi) ** .6]))
    D, w = cv.polylines(o, .006); cr = smooth(cv.px * .9, -cv.px * .4, D - w); H = H - cr * F(.0030); pore = smooth(1.3, 2.2, grain(cv, 5, .0024, .0042, ax=9)); H = H - pore * F(.00030)
    c = np.exp(-r * own * F(.10) + fi * F(.075) + f2 * F(.060)) * (1 - F(.42) * cr) * (1 - F(.20) * pore); return H, c


def paintwood(cv):
    """Paint on wood: strokes of the brush, the grain just showing through, fine cracks along it, scales that have come off with a crisp edge."""
    g = np.random.default_rng(7); r, p = _fibres(cv, 1, .013); br = grain(cv, 2, .0026, .0060, ax=26, rot=.015); fi = grain(cv, 3, .0024, .0050, ax=34); lay = cv.spectral(4, 1.6, 10, 120, ax=7) + .5 * grain(cv, 5, .004, .018, ax=5); off = smooth(2.02, 2.14, lay); H = br * F(.00026) + r * F(.00026) + fi * F(.00008); H = mix(H, H * .3 + r * F(.00035) + fi * F(.0002) - F(.0006), off); o = []
    for _ in range(90): x, y = g.random(2) * M; l = g.uniform(.015, .11); m = 9; t = np.linspace(0, 1, m); o.append(np.column_stack([x + t * l, y + np.cumsum(g.normal(size=m)) * .0005, g.uniform(.0003, .0008) * np.sin(np.clip(t * .94 + .03, 0, 1) * math.pi) ** .6]))
    D, w = cv.polylines(o, .006); cr = smooth(cv.px * .9, -cv.px * .4, D - w); H = H - cr * F(.0011); c = np.exp(br * F(.030) + cv.band(6, .03) * F(.016)); c = mix(c, .90 * np.exp(fi * F(.12) - r * F(.08)), off) * (1 - F(.30) * cr); return H, c


def paint(cv):
    """Painted sheet metal: orange skin, runs, fine scratches, a few chips with a dark rim, dust."""
    g = np.random.default_rng(8); o = cv.band(1, .0085, 1.35); H = o * F(.000055) + cv.band(2, .035) * F(.00009); s = scratch(cv, 3, 230, (.02, .16), (.0002, .0005), .05); s2 = scratch(cv, 4, 150, (.01, .05), (.0002, .0006), .05, .2, .25); chip = np.zeros((N, N), F); n2 = cv.band(5, .006)
    for _ in range(150): r = .0012 + .0052 * g.random() ** 3; ix, X, Y = cv.stamp(*(g.random(2) * M), r * 1.8); q = np.hypot(X, Y * g.uniform(1, 1.8)) / r + n2[ix] * F(.25); chip[ix] = np.maximum(chip[ix], smooth(1.08, .88, q))
    dust = smooth(1.7, 2.8, grain(cv, 6, .0024, .0040)); H = H - chip * F(.00055) - s * F(.00010); c = np.exp(cv.band(7, .02) * F(.012)) * (1 + F(.13) * s - F(.12) * s2) * (1 - F(.40) * chip) * (1 + F(.07) * dust); return H, c


def rust(cv):
    """Rusty iron: scales with torn edges, pits, orange dust between dark crusts."""
    g = np.random.default_rng(9); a, b = grain(cv, 1, .0030, .010), grain(cv, 2, .0024, .0050); u, v = cv.warp(.010, .05, 3); n = cv.fbm(20, 5, 4, .62, u, v); s1, s2, s3 = smooth(.06, .11, n), smooth(-.14, -.10, n), smooth(.26, .30, n); H = (s1 * F(.00055) + s2 * F(.00045) + s3 * F(.0005) + a * F(.00020) + b * F(.00012)); hole = pocks(cv, 5, 5200, .0011, .0042, .55, power=2.6); H = H - hole
    c = np.exp(a * F(.085) + b * F(.085) + (s1 - .4) * F(.10) - (s3 - .15) * F(.20) - (1 - s2) * F(.10)) * (1 - F(.30) * sat(hole / .0010)); return H, c


def concrete(cv):
    """Concrete: skin of cement with sand below it, pores of air, small pebbles where it has worn, hair cracks."""
    g = np.random.default_rng(10); area = M * M; a, b = grain(cv, 1, .003, .010), grain(cv, 2, .0024, .005); worn = smooth(.55, .95, cv.band(3, .07) + .45 * cv.band(4, .02)); H = (cv.band(5, .05) * F(.00065) + cv.band(12, .018) * F(.00020) + a * F(.00014) + b * F(.00007) - worn * F(.0008)).astype(F); W = np.zeros((N, N), np.int32); k = 30000; x, y = spread(g, M, k); r = .0011 + .0036 * g.random(k) ** 2.6; strew(cv, H, W, x, y, at(cv, H, x, y) - r * np.where(at(cv, worn, x, y) > .5, .55, .93), r, 6, sides=7, flat=.9, steep=2.6, tilt=.2, oval=(.65, 1))
    hole = np.maximum(pocks(cv, 7, int(800 * area), .0011, .0060, .6, smooth(-1, 1.3, cv.band(8, .15)), 3.4), pocks(cv, 9, int(3600 * area), .0010, .0018, .6)); H -= hole; D, w = cv.polylines(lines(g, M, 6, (.04, .12), (.0003, .0007), .26, .4), .01); cr = smooth(cv.px, -cv.px * .4, D - w); H -= cr * F(.0020)
    tone = np.exp(g.normal(size=int(W.max()) + 1).astype(F) * .16)[W]; c = np.where(W > 0, tone, 1) * np.exp(a * F(.032) + b * F(.040) + cv.band(11, .025) * F(.03)) * (1 - F(.20) * sat(hole / .0012)) * (1 - F(.35) * cr); return H, c


def cloth(cv):
    """Canvas: uneven threads in both directions, slubs, soft creases."""
    a, b = grain(cv, 1, .0024, .0052, ax=26), grain(cv, 2, .0024, .0052, ay=26); f = smooth(1.4, 2.6, grain(cv, 3, .0026, .0060, ax=9)) + smooth(1.4, 2.6, grain(cv, 4, .0026, .0060, ay=9)); w = cv.spectral(5, 1.2, 12, 60, ax=2.2); H = (np.maximum(a, b) + .4 * (a + b)) * F(.00016) + f * F(.0002) + w * F(.00042); c = np.exp((a + b) * F(.036)) * (1 + F(.07) * f); return H, c


def bark(cv):
    """Bark: long ridges with deep furrows between them (along u), cross cracks, scales."""
    u, v = cv.warp(.010, .10, 1); q = cv.perlin(5, 34, 2, u, v) + .5 * cv.perlin(12, 70, 3, u, v); r = smooth(.02, .30, np.abs(q)); x = cv.perlin(30, 40, 4, u, v); cx = smooth(.05, .0, np.abs(x)) * smooth(-.6, 1.2, cv.band(5, .05)) * r; a, b = grain(cv, 6, .003, .012, ax=2.4), grain(cv, 7, .0024, .0055); h, _, _ = cv.facets(cv.jitter_points(26, 60, 8, .95), .10, .0010, .0020, 9, u, v, ax=1.8)
    H = r * F(.0060) + h * r - cx * F(.0018) + a * F(.00045) + b * F(.00018); c = np.exp(a * F(.09) + b * F(.07) + (r - .7) * F(.35)) * (1 - F(.25) * cx); li = smooth(1.0, 1.7, cv.band(10, .018)) * r; return H, c * (1 + F(.22) * li)


def earth(cv):
    """Dry soil: crumbs, small stones, sand."""
    g = np.random.default_rng(13); a, b = grain(cv, 1, .003, .012), grain(cv, 2, .0024, .005); H = (cv.band(3, .04) * F(.0014) + cv.band(4, .014) * F(.0006) + a * F(.00030) + b * F(.00014)).astype(F); W = np.zeros((N, N), np.int32); s = 1
    for k, lo, hi, up in ((36000, .0010, .0026, .55), (5200, .0024, .0062, .5), (420, .006, .0125, .55)): x, y = spread(g, M, k); r = lo + (hi - lo) * g.random(k) ** 2; strew(cv, H, W, x, y, at(cv, H, x, y) - r * up, r, 5 + s, sides=7, flat=.75, steep=1.9, tilt=.6, start=s); s = int(W.max()) + 1
    tone = np.exp(g.normal(size=s).astype(F) * .22)[W]; return H, np.where(W > 0, tone, .95) * np.exp(a * F(.06) + b * F(.05))


def leaf(cv):
    """Foliage: leaf upon leaf, each with its own tilt, a rib and one half in the shade."""
    g = np.random.default_rng(14); H = np.zeros((N, N), F) - F(.02); c = np.full((N, N), .62, F)
    for i in range(3400):
        l = g.uniform(.020, .042); w = l * g.uniform(.38, .56); ix, X, Y = cv.stamp(*(g.random(2) * M), l * .55); th = g.uniform(0, 6.283); a, b = math.cos(th), math.sin(th); u = (X * a + Y * b) / l; v = (Y * a - X * b) / w; half = .5 * np.sqrt(np.clip(1 - np.abs(2 * u) ** 2.2, 0, 1)) * (1 - .35 * u); on = np.abs(v) < half
        z = F(i * 5e-6) + X * F(g.normal() * .22) + Y * F(g.normal() * .22) + np.abs(v) * w * F(g.uniform(.15, .55)); k = np.exp(g.normal() * .17) * (1 + .16 * (np.abs(v) < .035)) * (1 - .10 * (np.abs(np.sin((u * 1.0 - np.abs(v) * .8) * 26)) > .93)); H[ix] = np.where(on, z, H[ix]); c[ix] = np.where(on, F(k) * F(.80 + .20 * i / 3400), c[ix])
    return H, c


# class → (function, spread of the finished layer, how far around it is levelled in m, strength of the ambient light)
LAYERS = dict(plaster=(plaster, .155, .06), cut=(cut, .165, .06), rubble=(rubble, .23, .08), tuff=(tuff, .20, .07), brick=(brick, .18, .05), wood=(wood, .20, .04), paintwood=(paintwood, .145, .04), paint=(paint, .080, .04), rust=(rust, .20, .05), concrete=(concrete, .165, .06), cloth=(cloth, .12, .035), bark=(bark, .27, .07), earth=(earth, .22, .06), leaf=(leaf, .24, .05))
RANGE = .75                                                                  # value 0 … 255 means −RANGE … +RANGE


def layer(name):
    f, dev, wide, *_ = LAYERS[name]; cv = canvas(100 + list(LAYERS).index(name)); H, c = f(cv); x = even(cv, light(cv, H.astype(F), c.astype(F)), wide); x = x.reshape(SIZE, 2, SIZE, 2).mean((1, 3)); x = x - x.mean(); x = x * (dev / x.std()); x = np.exp(x) - 1; x = np.tanh(x / RANGE * 1.05) / 1.05; return np.clip(x - x.mean(), -1, 1)          # (exp − 1: how much brighter or darker, limited softly)


def main():
    from PIL import Image
    a = sys.argv[1:]; sheet = a.pop(a.index('--sheet') + 1) if '--sheet' in a else ''; a = [q for q in a if q != '--sheet']; names = list(LAYERS); L = []; old = np.asarray(Image.open(OUT).convert('L')) if os.path.exists(OUT) else None
    if old is not None and old.shape[0] != SIZE * len(names): old = None
    for i, n in enumerate(names):
        t = time.time(); p = (layer(n) * 127.5 + 127.5) if not a or n in a or old is None else old[i * SIZE:(i + 1) * SIZE].astype(F); L.append(np.clip(np.round(p), 0, 255).astype(np.uint8))
        if not a or n in a: print(f'{n}: {time.time() - t:.1f} s, deviation {L[-1].std() / 127.5 * RANGE:.3f}, mean {L[-1].mean():.1f}', flush=True)
    Image.fromarray(np.concatenate(L)).save(OUT, 'WEBP', quality=84, method=6); print(f'{OUT}: {os.path.getsize(OUT) / 1024:.0f} KB')
    if sheet: c = 5; r = -(-len(L) // c); im = Image.new('L', (c * SIZE, r * SIZE)); [im.paste(Image.fromarray(l), (i % c * SIZE, i // c * SIZE)) for i, l in enumerate(L)]; im.save(sheet, quality=90)


if __name__ == '__main__': main()
