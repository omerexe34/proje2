"""Ground and rock of Kapadokya in the light of its sunrise: assets/tiles/kapadokya/<name>.webp

    python tools/bake/kapadokya_tiles.py                 # all of them
    python tools/bake/kapadokya_tiles.py trail step --draft --out /tmp/x

Everything is volcanic ash that has become soft stone: cream, rose and ochre layers, white pumice and a few dark crumbs of basalt in it, fine
gravel on top of it. trail: the lane, bare rock polished by hooves and tyres between drifts of gravel. trailedge: its two borders with dry
grass. forestfloor: dry earth with tufts and thistles. meadow: bare slopes of tuff. earthwall: the cut rock with the marks of the pick.
step: steps carved out of the rock. planks: weathered boards. The names are those of tiles.py because the size of a picture belongs to the name
(TILE in src/render/street.js); the colours that the light strip counts on stand in MEAN."""
import math, os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'textures'))
import texkit as tk
from texkit import Canvas, F, lin, mix, ramp, sat, smooth
import tiles as T
from floors import Ground, lines, pocks
from look import Look, ROOT
from relief import at, bite, grain, points, strew
from kit_uludag_tiles import Draw, litter, seam, src, tint

DRAFT = '--draft' in sys.argv; N, FINE = (1024, 2048) if DRAFT else (2048, 4096)
LAYERS = [(0, '#e9d5b2'), (.14, '#f0e2c6'), (.25, '#dcae88'), (.36, '#e6cda8'), (.50, '#d9b27a'), (.62, '#efdcba'), (.74, '#d79c7c'), (.86, '#e4c9a2'), (1, '#e9d5b2')]          # the ash of many eruptions
PUMICE = ('#f1e6d2', '#e3cfae', '#d3ab86', '#c08f6d', '#f6efe2', '#c4a583', '#a97c5e'); BASALT = ('#5d544d', '#776b60', '#4a433e', '#8a7a6c'); STRAW = ('#d9bf7c', '#c4a35c', '#e6d49a', '#a98b4e', '#b9a672')
MEAN = {'trail': (.790, .660, .522), 'rockfloor': (.812, .690, .566), 'slab': (.800, .684, .560), 'forestfloor': (.742, .628, .478), 'meadow': (.822, .702, .572), 'step': (.836, .716, .588), 'planks': (.720, .612, .492)}


def layers(q):
    """The colour of the rock at height q (one unit = one set of layers)."""
    return ramp(np.mod(q, 1.0), LAYERS)


def bed(cv, seed, scale=1.0, worn=.6, relief=1.0, flat=.18, slope=0):
    """Bare tuff seen from above: the layers lie almost level, so they come out as wide bent bands with low rims; pumice sits in it and has fallen
    out of it → (height, colour)."""
    g = np.random.default_rng(seed); a = grain(cv, seed + 1, .003, .010); b = grain(cv, seed + 2, .0020, .0042); lay = cv.band(seed + 3, 2.6) * F(.40) + cv.band(seed + 4, .80) * F(.075) + cv.band(seed + 5, .20) * F(.018) + cv.band(seed + 6, .05) * F(.005)
    q = (lay * F(scale) + F(.2)) if not slope else cv.v * slope + cv.band(seed + 3, 1.6, ax=2.8) * F(.085) + cv.band(seed + 4, .42, ax=2.0) * F(.035) + cv.band(seed + 5, .10) * F(.010) + cv.band(seed + 6, .035) * F(.004); s = np.mod(q * 4, 1.0); c = layers(q); c = mix(c, c.mean((0, 1)), F(flat)) * np.exp(a * F(.034) + b * F(.040) + cv.band(seed + 7, .30) * F(.045) + cv.spectral(seed + 8, 1.8, 8, 200) * F(.030))[..., None]
    cx, wx = cv.polylines(lines(g, cv.size, int(2.2 * cv.size), (.10, .55), (.0007, .0018), .32), .02); cr = smooth(cv.px, -cv.px * .5, cx + a * F(.0005) - wx); H = (q * F(.010 * relief) - cr * F(.0030) + (smooth(.0, .30, s) - s) * F(.0042) * (1 - F(.5 * worn)) + a * F(.00020) + b * F(.00011) + cv.band(seed + 9, .06) * F(.0006) + cv.band(seed + 19, .22) * F(.0012)).astype(F); rim = smooth(.10, .0, s); c = c * (1 - F(.10) * rim)[..., None]; c = mix(c, c * np.array([.50, .43, .36], F), cr * F(.7))
    hole = np.maximum(pocks(cv, seed + 10, int(260 * cv.size ** 2), .0016, .0080, .5, power=4), pocks(cv, seed + 11, int(1100 * cv.size ** 2), .0010, .0030, .6, smooth(-.3, 1.5, cv.band(seed + 12, .25)))); H = H - hole; c = mix(c, c * np.array([.66, .58, .50], F), sat(hole / .0018) * F(.6))
    W = np.zeros((cv.n, cv.n), np.int32); n = int(260 * cv.size ** 2); x, y = points(g, cv.size, n, smooth(-1.2, 1.0, cv.band(seed + 13, .5)), cv); r = .0018 + .0075 * g.random(n) ** 3; strew(cv, H, W, x, y, at(cv, H, x, y) - r * .82, r, seed + 14, sides=6, steep=2.2, tilt=.2, flat=.9, oval=(.6, 1), rag=.3)
    pal = np.array([lin(v) for v in PUMICE[:1] + PUMICE[4:5] + PUMICE[2:4] + BASALT[:2]]); k = np.concatenate([[[1, 1, 1]], pal[g.choice(6, n, p=(.34, .24, .14, .12, .09, .07))] * np.exp(g.normal(size=(n, 1)) * .10)]).astype(F); on = W > 0; c = np.where(on[..., None], k[W] * np.exp(b * F(.05))[..., None], c)
    return H.astype(F), c.astype(F)


def ash(cv, seed, loose, hard=0.0, gravel=1.0, base=0.0, bare=None, tone_='#d5b892'):
    """Trodden ash and gravel → height, colour. loose 0..1 (picture): where crumbs and gravel gather; hard: pressed by tyres; bare: where the rock looks out."""
    g = np.random.default_rng(seed); c, h = src(cv, 'tuffsoil', 11); c = tint(c, tone_, .5); a = grain(cv, seed + 1, .003, .010); b = grain(cv, seed + 2, .0020, .0042); soft = 1 - hard; big = cv.band(seed + 4, .55); size = cv.size; k2 = (size / 4) ** 2
    H = (h * soft * F(.0016) + big * F(.0050) + cv.band(seed + 5, .11) * F(.0016) * soft + a * F(.00036) * (.4 + .6 * soft) + b * F(.00018) + base).astype(F); c = c * np.exp(a * F(.035) + b * F(.050) + cv.band(seed + 6, .35) * F(.045) + big * F(.035))[..., None]; c = mix(c, tint(c, '#e6d0ae', .4), smooth(.1, 1.6, big + .3 * cv.band(seed + 7, .06)) * F(.5)); c = mix(c, tint(c, '#cf9f7c', .4), smooth(.5, 1.9, cv.band(seed + 17, .9) + .3 * cv.band(seed + 18, .08)) * F(.45))
    if bare is not None: hr, cr = bed(cv, seed + 100, relief=.0, flat=.55); m = smooth(.22, .78, bare + F(.07) * a + F(.05) * cv.band(seed + 19, .03)); H = mix(H, hr + big * F(.0050) - F(.0012) + base * F(.35), m).astype(F); c = mix(c, cr, m); soft = soft * (1 - F(.80) * m)
    W = np.zeros((cv.n, cv.n), np.int32); where = sat(loose * soft)
    for n, lo, hi, up in ((130000, .0015, .0030, .45), (24000, .0028, .0060, .5), (2600, .0060, .0120, .5)):          # crumbs of ash
        n = int(n * k2 * max(.05, float(where.mean())) * 1.6); x, y = points(g, size, n, where, cv); r = lo + (hi - lo) * g.random(n) ** 2; Q = np.zeros_like(W); strew(cv, H, Q, x, y, at(cv, H, x, y) - r * (1 - up), r, seed + n, sides=7, steep=1.7, tilt=.8, flat=.62); q = np.concatenate([[1.0], np.exp(g.normal(size=n) * .13 + .02)]).astype(F); c = c * q[Q][..., None]
    pal = np.array([lin(v) for v in PUMICE + BASALT]); p = np.array([1.2, 1.3, 1.2, .9, .9, 1.1, .6, .16, .16, .10, .20]); p /= p.sum()
    for n, lo, hi, sink in ((44000, .0016, .0040, .42), (17000, .0036, .0085, .42), (2700, .0085, .0170, .48), (170, .017, .032, .60)):          # gravel: pumice, tuff, a little basalt
        n = int(n * gravel * k2); x, y = points(g, size, n, np.maximum(.26 * soft + .16, where), cv); r = lo + (hi - lo) * g.random(n) ** 1.9; Q = np.zeros_like(W); strew(cv, H, Q, x, y, at(cv, H, x, y) - r * sink, r, seed + n + 1, sides=6, steep=1.8, tilt=.7, flat=.85, oval=(.6, 1), rag=.36); on = Q > 0; q = np.concatenate([[[1, 1, 1]], pal[g.choice(len(pal), n, p=p)] * np.exp(g.normal(size=(n, 1)) * .10)]).astype(F); c = np.where(on[..., None], q[Q] * np.exp(a * F(.04) + b * F(.05))[..., None], c); H = H + on * (a * F(.00018) + cv.band(seed + 8, .012) * F(.0003))
    return H.astype(F), c.astype(F)


def tracks(cv, seed, depth=.0062, free=1.0):
    """Tyre tracks along u, more and longer ones than in wet soil, blurred by the wind → (how hard pressed 0..1, height). free: how much is seen of those that run outside the two ruts: thin and dark they
    came back every four metres and made dotted lines as far as one could see."""
    r = np.random.default_rng(seed); y, u = cv.y, cv.u; wear = smooth(-1.7, .9, cv.band(seed + 5, .6, ax=3.0) + .25 * cv.band(seed + 6, .06)); M = np.zeros_like(u); H = np.zeros_like(u); rag = cv.band(seed + 7, .009) * F(.10) + cv.band(seed + 8, .030) * F(.15); crisp = sat(.45 + .5 * cv.band(seed + 9, .07))
    for i, y0 in enumerate((.02, .10, .52, .95, 1.44, 1.57, 1.96, 2.42, 3.02, 3.62)):
        yc = y0 + r.uniform(.02, .06) * np.sin(2 * np.pi * u + r.uniform(0, 6.28)) + r.uniform(.0, .018) * np.sin(4 * np.pi * u + r.uniform(0, 6.28)); w = r.uniform(.022, .031); d = ((y - yc + 2) % 4 - 2) / F(w) + rag; k = (r.uniform(.45, 1.) if i % 3 != 1 else r.uniform(.15, .4)) * wear * F(1 if y0 in (.02, .10, 1.44, 1.57) else free); m = smooth(1.42, .72, np.abs(d)) * k; rim = np.exp(-((np.abs(d) - 1.45) / .30) ** 2) * k; row = np.floor(d * 2.2 + 8); knob = smooth(.16, .30, np.abs(((u * 100 + row * .5) % 1) - .5)) * smooth(.10, .22, np.abs(((d * 2.2) % 1) - .5) * -1 + .5)
        M = np.maximum(M, m); H = H - m * F(depth) * (F(.62) + F(.38) * (knob * crisp + (1 - crisp) * F(.7))) + rim * F(depth * .40)
    return M.astype(F), H.astype(F)


def straws(cv, dr, n, seed, where=None, L=(.03, .09)):
    """Dry blades that the wind has laid on the ground."""
    r = np.random.default_rng(seed); cl = [lin(q) for q in STRAW]
    for _ in range(n):
        x, y = r.random(2) * cv.size
        if where is not None and r.random() > where[int((1 - y / cv.size) * cv.n) % cv.n, int(x / cv.px) % cv.n]: continue
        dr.needle(x, y, r.uniform(0, 6.28), r.uniform(*L), r.uniform(.0006, .0011), cl[r.integers(len(cl))] * r.uniform(.75, 1.15), r.integers(60, 200))


def tufts(cv, n, seed, where=None, R=(.05, .13), per=(70, 160), green=.10):
    """Tufts of dry steppe grass seen from above: blades that fan out from their middle, dark at the root → Draw."""
    dr = Draw(cv); r = np.random.default_rng(seed); cl = [lin(q) for q in STRAW]; gr = [lin(q) for q in ('#8f9455', '#a3a068', '#7d8548')]
    for _ in range(n):
        x, y = r.random(2) * cv.size
        if where is not None and r.random() > where[int((1 - y / cv.size) * cv.n) % cv.n, int(x / cv.px) % cv.n]: continue
        q = r.uniform(*R); k = int(r.uniform(*per) * (q / R[1]) ** .8); a0 = r.uniform(0, 6.28); lean = r.uniform(.0, .55); fresh = r.random() < green * 2
        for i in range(k):
            t = i / k; a = r.uniform(0, 6.28); a = a + lean * math.sin(a0 - a); s = q * r.uniform(.45, 1.1); b = q * .16 * r.random(); c = gr[r.integers(3)] if fresh and r.random() < .5 else cl[r.integers(len(cl))]; dr.needle(x + b * math.cos(a), y + b * math.sin(a), a, s, r.uniform(.0009, .0017), c * (.42 + .75 * t) * r.uniform(.85, 1.12), 40 + 200 * t)
    return dr


def mats(cv, n, seed, where, L=(.022, .075), wind=.5, green=.12):
    """Dry steppe grass as it lies under the wind: thousands of short blades, dense in the middle of a mat, single ones at its ragged border → Draw."""
    dr = Draw(cv); r = np.random.default_rng(seed); cl = np.array([lin(q) for q in STRAW]); gr = np.array([lin(q) for q in ('#8f9455', '#a3a068', '#8a8a55')]); x, y = points(r, cv.size, n, where, cv); w = at(cv, where, x, y); old = at(cv, cv.band(seed + 1, .35), x, y); fresh = at(cv, cv.band(seed + 2, .5), x, y); a = np.where(r.random(n) < .62, wind + r.normal(0, .55, n), r.uniform(0, 6.28, n)); s = r.uniform(*L, n) * (.55 + .6 * w); k = np.sort(r.random(n))
    for i in range(n): c = gr[r.integers(3)] if fresh[i] > 1.0 and r.random() < green * 4 else cl[r.integers(len(cl))]; dr.needle(x[i], y[i], a[i], s[i], .0009 + .0009 * r.random(), c * (.34 + .74 * k[i]) * (1 - .10 * old[i]) * r.uniform(.86, 1.12), 30 + 210 * k[i])
    return dr


def ruts(cv, seed):
    """Two shallow ruts that carts and tyres have polished into the lane: on the riding line (z 0) and 1.5 m left of it → 0..1. y = -z (mod 4 m)."""
    r = np.random.default_rng(seed); m = 0
    for y0, w in ((.03, .155), (1.53, .150)):
        yc = y0 + .022 * np.sin(2 * np.pi * cv.u + r.uniform(0, 6)) + .012 * np.sin(6 * np.pi * cv.u + r.uniform(0, 6)); d = np.abs((cv.y - yc + 2) % 4 - 2) + cv.band(seed + 1, .16) * F(.012) + cv.band(seed + 2, .045) * F(.006); m = np.maximum(m, smooth(1.75, .55, d / F(w)) * (F(.86) + F(.14) * smooth(-1.4, .6, cv.band(seed + 3, .8, ax=2))))
    return m


def stubs(cv, H, c, n, r0, r1, seed, where=None, sink=.45, dark=.16, power=2.0):
    """Single stones that stick in the ground, from the size of a nut to that of a fist: tuff, pumice, a little basalt, dust in their pores. Changes H, returns c."""
    g = np.random.default_rng(seed); x, y = points(g, cv.size, n, where, cv); r = r0 + (r1 - r0) * g.random(n) ** power; W = np.zeros((cv.n, cv.n), np.int32); strew(cv, H, W, x, y, at(cv, H, x, y) - r * sink, r, seed + 1, sides=6, steep=1.9, tilt=.65, flat=.8, oval=(.55, 1), rag=.42)
    pal = np.array([lin(v) for v in PUMICE + BASALT]); q = np.array([1.3, 1.2, 1.0, .8, 1.0, 1.0, .7] + [dark * 1.6, dark * 1.4, dark, dark * 1.6]); k = np.concatenate([[[1, 1, 1]], pal[g.choice(len(pal), n, p=q / q.sum())] * np.exp(g.normal(size=(n, 1)) * .12)]).astype(F); on = W > 0; a = grain(cv, 5, .003, .010); b = grain(cv, 6, .0020, .0042); H += on * (a * F(.0004) + b * F(.0002)); return np.where(on[..., None], k[W] * np.exp(a * F(.07) + b * F(.07) + cv.band(7, .02) * F(.05))[..., None], c).astype(F)


def cracks(cv, H, c, n, L, w, seed, deep=.006, tone_=.55, mask=1.0, fork=.25):
    """Cracks in crust or rock, wide enough to be seen from the saddle. Changes H, returns c."""
    D, q = cv.polylines(lines(np.random.default_rng(seed), cv.size, n, L, w, .26, fork), .03); m = smooth(cv.px, -cv.px * .5, D + grain(cv, 5, .003, .010) * F(.0008) - q) * mask; H -= m * F(deep); return mix(c, c * np.array([.46, .47, .48], F), sat(m * F(tone_ * 1.2)))


def trail(seed=1901):
    """The lane: two ruts that wheels have pressed into the ash, each of them one long, uneven hollow a little darker than what lies beside it, gravel between and beside them, stones that nobody has
    cleared away. The rock looks out only beside the ruts: in them its patches came back every four metres and made two dashed lines as far as one could see."""
    cv = Canvas(FINE, 4.0, seed); M, tr = tracks(cv, 31, .0060, .14); R = ruts(cv, 71); big = cv.band(21, 1.2); near = lambda y0, w: np.exp(-((np.abs((cv.y - F(y0) + 2) % 4 - 2)) / F(w)) ** 2); drift = smooth(.1, 1.5, cv.band(22, .55, ax=1.6) + .4 * cv.band(23, .12)); mid = near(.78, .30); side = np.maximum(near(2.25, .42), near(3.35, .42))          # where the wheels do not roll
    loose = sat(.30 + .50 * mid + .36 * side + .34 * drift) * (1 - F(.90) * R); bare = sat(.24 * cv.band(24, .75, ax=1.7) + .10 * cv.band(25, .15) - .24 * drift - .20 * mid) * (1 - smooth(.0, .22, R)); drag = cv.spectral(28, 1.4, 6, 260, ax=26) * R          # streaks that dragged gravel leaves in the ruts
    H, c = ash(cv, 41, loose, np.maximum(M * F(.9), R * F(.70)), 1.35, tr - R * F(.0210) + smooth(.02, .4, R) * smooth(.75, .4, R) * F(.0060) + cv.band(26, .20) * F(.0030) * (1 - R), bare); H = (H + drag * F(.0009)).astype(F); c = cracks(cv, H, c, 11, (.20, .70), (.0014, .0034), 81, .0050, .4, 1 - F(.6) * mid)
    c = stubs(cv, H, c, 1500, .006, .017, 61, sat(.10 + .9 * loose), .42); c = stubs(cv, H, c, 210, .014, .040, 62, sat(.03 + .7 * mid + .9 * side + .25 * drift) * (1 - F(.93) * R), .55, .12, 2.6); c = c * (1 - F(.060) * M - F(.075) * R * (1 - F(.5) * M) - F(.050) * mid - F(.035) * side + drag * F(.022))[..., None]
    dr = Draw(cv); straws(cv, dr, 1500, 51, sat(.10 + .9 * mid + .5 * side)); H, c = litter(cv, H, c, dr, .003); return Ground(cv, H, c, reach=.05)


def rockfloor(seed=1981):
    """The living rock as a floor (crest, canyon, tunnel): polished and hollowed in the middle, the edges of its layers run over it like the lines of a map, holes where the pumice
    has fallen out, sand in the hollows. Its two borders are the lane itself, so it fits between the same `trailedge`."""
    cv = Canvas(FINE, 4.0, seed); g = np.random.default_rng(seed); a = grain(cv, 1, .003, .010); b = grain(cv, 2, .0020, .0042); run = np.exp(-((np.abs((cv.y - F(1.05) + 2) % 4 - 2)) / F(.95)) ** 2)
    lay = cv.band(3, 2.2, ax=1.7) * F(.62) + cv.band(4, .75, ax=1.3) * F(.17) + cv.band(5, .22) * F(.040) + cv.band(6, .06) * F(.012) - run * F(.30); q = lay * F(2.7) + 3; k = np.floor(q); s = q - k; edge = smooth(.0, .085, s) * (1 - smooth(.90, 1.0, s) * F(.35)); r = np.random.default_rng(7); hard = r.uniform(.25, 1.0, 64).astype(F)[(k.astype(int) + 32) % 64]          # height goes down in small steps, every layer with a ragged rim
    c = layers(lay * F(.55) + F(.22)); c = mix(c, mix(c.mean((0, 1)), lin('#ead8bb'), F(.5)), F(.36)) * np.exp(a * F(.040) + b * F(.045) + cv.band(8, .30) * F(.050) + cv.spectral(9, 1.8, 8, 200) * F(.040) + (hard - F(.6)) * F(.16))[..., None]
    H = (q * F(.0110) - (1 - edge) * hard * F(.0090) + cv.band(10, .45) * F(.0055) + cv.band(11, .11) * F(.0017) + a * F(.00026) + b * F(.00014)).astype(F); c = mix(c, c * np.array([.70, .60, .50], F), (1 - edge) * hard * F(.42)); c = c * (1 + F(.08) * smooth(.3, .02, np.abs(s - F(.16))) * hard)[..., None]
    hole = np.maximum(pocks(cv, 12, 5200, .0022, .0120, .55, power=4), pocks(cv, 13, 15000, .0012, .0034, .6, smooth(-.3, 1.4, cv.band(14, .3)))); big = pocks(cv, 15, 130, .012, .040, .45, smooth(-.2, 1.2, cv.band(16, .8)), 3); H = H - hole - big; c = mix(c, c * np.array([.62, .53, .44], F), sat(hole / .0020 + big / .010) * F(.62))
    c = cracks(cv, H, c, 9, (.6, 2.2), (.0018, .0052), 82, .010, .70, 1.0, .12); sand = smooth(.15, 1.0, cv.band(17, .6) + F(.55) * cv.band(18, .14) + smooth(.004, .016, big) * F(1.6) - run * F(.85) + smooth(.12, .0, s) * F(.30)); hs, cs = ash(cv, 41, sat(.4 + .5 * sand), 0.0, .9, 0.0, None, '#dcc19a'); low = cv.blur(H, .05); H = np.where(sand > 0, H * (1 - sand) + np.maximum(H - .002, low + hs * F(.55) - F(.001)) * sand, H).astype(F); c = mix(c, cs, sand * F(.92))
    c = stubs(cv, H, c, 900, .005, .016, 63, sat(.05 + sand), .45); c = stubs(cv, H, c, 70, .014, .034, 64, sat(.02 + sand), .5, .2, 2.4); c = c * (1 + F(.050) * run)[..., None]; dr = Draw(cv); straws(cv, dr, 500, 52, sat(sand)); H, c = litter(cv, H, c, dr, .003)
    return Ground(cv, H, c, reach=.06)


def slab(seed=1991):
    """The lanes of the village: slabs of sawn tuff in courses, cream and rose; worn round, the wind has filled the joints and lays drifts of dust over them."""
    from floors import paving
    t = paving(seed, 3.0, (.44, .36, .50, .40, .34, .52, .44), .42, .92, ('#e4d1b0', '#dcc7a2', '#e9dabd', '#dcc0a0', '#d6bd94', '#e2cbaa', '#cbb9a0', '#dfc3a6', '#e6d5b6'), .020, .013, 0.0, '#c9a77c', 'lime', .10, .0085, 16, 7); cv, H, c = t.cv, t.H, t.c; dust = smooth(.35, 1.5, cv.band(81, .75) + F(.5) * cv.band(82, .16) + F(.2) * cv.band(83, .04)); h, q = ash(cv, 84, sat(.3 + .5 * dust), 0.0, .7, 0.0, None, '#d6ba90')
    H = np.where(dust > 0, H * (1 - dust * F(.9)) + (h * F(.6) - F(.0015)) * dust * F(.9), H).astype(F); c = mix(c, q, dust * F(.88)); c = stubs(cv, H, c, 420, .004, .013, 85, sat(.08 + dust), .45); dr = Draw(cv); straws(cv, dr, 420, 86, sat(.1 + dust)); H, c = litter(cv, H, c, dr, .003); return Ground(cv, H, c, 0.0, .04)


def calm(im, size, keep=.62, across=.48, lo=.04, hi=.26, stone=2.4):
    """The low sun draws every bump between 4 and 25 cm as a bright and a dark stroke; seen flat along the trail that is more than the soil itself. Here this relief keeps `keep` of its contrast, what
    lies across the trail `across` of it. Grain, single stones (`stone`: so many times higher than the rest) and patches of more than half a metre stay as they are. im: display colours and shade, periodic."""
    n = im.shape[0]; fy, fx = np.fft.fftfreq(n, size / n)[:, None], np.fft.rfftfreq(n, size / n)[None]; r = np.hypot(fx, fy) + 1e-9; L = -np.log(r); st = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - np.log(a)) / (np.log(b) - np.log(a)), 0, 1))
    band = st(lo * .62, lo * 1.25, L) * (1 - st(hi * .9, hi * 2.0, L)); lies = band * (fx / r) ** 2; out = im.copy()
    for k in range(im.shape[2]):
        g = np.log(np.maximum(im[..., k], .02)); G = np.fft.rfft2(g); B, A = np.fft.irfft2(G * band, g.shape), np.fft.irfft2(G * lies, g.shape); big = smooth(stone * .7, stone * 1.6, np.abs(B) / B.std()); q = np.exp(g - (1 - big) * ((1 - keep) * B + (keep - across) * A)); out[..., k] = q * (im[..., k].mean() / q.mean())
    return np.clip(out, 0, 1).astype(F)


def trailedge(seed=1961):
    """Both borders in one picture; which part of it the lane shows is told in kit_uludag_tiles.trailedge: the lane itself for v 0.66 … 0.92, ragged borders at
    0.60 and 0.98, steppe for the rest."""
    cv = Canvas(FINE, 4.0, seed); w = cv.band(23, .7) * F(.020) + cv.band(24, .16) * F(.016) + cv.band(25, .05) * F(.006); vv = (cv.v - F(.3)) % 1 + F(.3); t = F(.5) + F(2.4) * (np.maximum(F(.605) - vv, vv - F(.975)) + w); g = smooth(.40, .66, t); heap = np.exp(-((t - .33) / .13) ** 2)          # the gravel that wheels throw to the side
    H, c = ash(cv, 41, sat(.45 + .8 * heap + .2 * g), 0.0, 1.6, 0.0, None); c = mix(c, tint(c, '#bf9d70', .5), g * F(.55)); H = (H + heap * F(.014) + smooth(.3, .62, t) * F(.022) + cv.band(27, .22) * F(.0045)).astype(F); c = stubs(cv, H, c, 900, .006, .020, 60, sat(.10 + heap + .3 * g), .42); c = stubs(cv, H, c, 230, .018, .062, 43, sat(.03 + np.exp(-((t - .46) / .12) ** 2) + .22 * g), .52, .10, 2.0)
    m = smooth(.48, .80, t) * smooth(-1.0, 1.7, cv.band(26, .55) + F(.70) * cv.band(28, .15) + F(.50) * cv.band(29, .045)); c = mix(c, tint(c, '#a5854f', .5), smooth(.15, .8, m) * F(.5)); dr = Draw(cv); straws(cv, dr, 2600, 51, sat(.12 + g)); H, c = litter(cv, H, c, dr, .003); H, c = litter(cv, H, c, mats(cv, 19000, 52, sat(m ** 1.5 + F(.012))), .014); H, c = litter(cv, H, c, tufts(cv, 60, 54, smooth(.56, .76, t) * smooth(.1, 1.2, cv.band(26, .55)), (.05, .15)), .030); return Ground(cv, H, c, reach=.05, thin=g * F(.18))


def forestfloor(seed=1911):
    """Dry earth of the steppe: ash and gravel, thin mats of yellow grass that thicken here and there, single tufts, cushions of thyme and milk vetch, thistles that have dried out."""
    cv = Canvas(FINE, 4.0, seed); big = cv.band(21, 1.1); H, c = ash(cv, 41, sat(.45 + .35 * cv.band(22, .4)), 0.0, 1.5, 0.0, sat(.10 + .34 * cv.band(23, .8) + .12 * cv.band(24, .1)), '#b7966b'); H = (H + big * F(.010) + cv.band(20, .25) * F(.0060)).astype(F); c = stubs(cv, H, c, 1100, .006, .022, 60, sat(.4 + .4 * cv.band(18, .5)), .45); c = stubs(cv, H, c, 150, .020, .075, 61, sat(.25 + .5 * cv.band(17, .8)), .55, .14, 2.4); dr = Draw(cv); straws(cv, dr, 5200, 51); H, c = litter(cv, H, c, dr, .003)
    q = cv.band(25, .70) + F(.75) * cv.band(26, .20) + F(.60) * cv.band(27, .06); m = smooth(-1.1, 2.3, q); c = mix(c, tint(c, '#a5854f', .5), smooth(.15, .8, m) * F(.55)); H, c = litter(cv, H, c, mats(cv, 34000, 52, sat(m ** 1.7 + F(.05)), (.020, .070)), .016); H, c = litter(cv, H, c, tufts(cv, 150, 53, sat(.1 + smooth(.1, 1.6, q)), (.04, .15), green=.16), .030); dr = Draw(cv); r = np.random.default_rng(54)
    for _ in range(26):                                                          # cushions: many small leaves, grey green, darker below
        x, y = r.random(2) * 4; R = r.uniform(.03, .10); col = lin(('#8d8f6c', '#7f8560', '#a29a74', '#948a63')[r.integers(4)])
        for j in range(int(260 * (R / .1) ** 1.5)): e = R * math.sqrt(r.random()); f = r.uniform(0, 6.28); z = 1 - (e / R) ** 2; dr.leaf(x + e * math.cos(f), y + e * .8 * math.sin(f), r.uniform(0, 6.28), r.uniform(.006, .013), .0024, col * (.62 + .55 * z) * r.uniform(.8, 1.15), 40 + 190 * z)
    for _ in range(40):                                                          # rosettes of thistles
        x, y = r.random(2) * 4; k = r.integers(7, 12); e = r.uniform(.025, .060); a0 = r.uniform(0, 6.28); col = lin(('#9a9c78', '#8a9068', '#b0a884')[r.integers(3)]) * r.uniform(.8, 1.1)
        for j in range(k): dr.leaf(x, y, a0 + 6.283 * j / k + r.normal(0, .15), e * r.uniform(.75, 1.1), e * .20, col * r.uniform(.8, 1.1), 200)
    H, c = litter(cv, H, c, dr, .016); return Ground(cv, H, c, reach=.05, thin=m * F(.20))


def meadow(seed=1921):
    """Bare slopes of tuff: the edges of the layers as soft steps, gutters that the rain has washed out (along v: downhill) with gravel in them, a tuft of grass here and there."""
    cv = Canvas(FINE, 4.0, seed); g = np.random.default_rng(seed); a = grain(cv, 5, .003, .010); b = grain(cv, 6, .0020, .0042); ph, env = cv.waves(31, .62, 0.0, .30, .22); gut = np.exp(-((np.abs(ph) / np.pi + F(.05) * cv.band(29, .12)) / .20) ** 2) * sat(env * .8 + F(.25) * cv.band(30, .3))
    lay = cv.v * 2 + cv.band(3, 1.6, ax=2.8) * F(.10) + cv.band(4, .42, ax=2.0) * F(.040) + cv.band(5, .10) * F(.012) + cv.band(8, .035) * F(.004); q = lay * 4; k = np.floor(q); s = q - k; hard = g.uniform(.15, 1.0, 64).astype(F)[(k.astype(int) + 32) % 64]; rim = smooth(.0, .10, s) * (1 - smooth(.88, 1.0, s) * F(.3)); c = layers(lay * F(.5) + F(.05)); c = mix(c, c.mean((0, 1)), F(.34)) * np.exp(a * F(.040) + b * F(.045) + cv.band(9, .30) * F(.050) + cv.spectral(10, 1.8, 6, 200) * F(.045) + (hard - F(.55)) * F(.14))[..., None]
    H = ((1 - s) * hard * F(.0070) - (1 - rim) * hard * F(.0105) - gut * F(.030) + cv.band(21, .9) * F(.013) + cv.band(22, .24, ay=2.2) * F(.0042) + a * F(.00024) + b * F(.00013)).astype(F); c = mix(c, c * np.array([.72, .62, .52], F), (1 - rim) * hard * F(.7)); hole = pocks(cv, 12, 4200, .0022, .011, .55, power=4); H = H - hole; c = mix(c, c * np.array([.62, .53, .44], F), sat(hole / .0020) * F(.55)); c = cracks(cv, H, c, 9, (.4, 1.6), (.0016, .0048), 83, .009, .6, 1.0, .15)
    m = smooth(.30, .82, gut + F(.20) * cv.band(23, .10) + F(.10) * cv.band(28, .03)); c = mix(c, lin('#dbbf98') * np.exp(a * F(.05) + b * F(.07) + cv.band(24, .3) * F(.05))[..., None], m * F(.62)); H = (H + m * (a * F(.0004) + b * F(.0002))).astype(F)
    c = stubs(cv, H, c, 26000, .0016, .0050, 62, sat(.05 + m), .45); c = stubs(cv, H, c, 2300, .0048, .0140, 63, sat(.05 + m), .45); c = stubs(cv, H, c, 190, .012, .048, 64, sat(.08 + m), .5, .2, 2.4)
    H, c = litter(cv, H, c, mats(cv, 1500, 52, sat(smooth(1.0, 2.4, cv.band(25, .5) + F(.4) * cv.band(26, .12) + m * F(.8)))), .009); H, c = litter(cv, H, c, tufts(cv, 30, 53, smooth(.5, 1.5, cv.band(25, .5)) * (.2 + .8 * m), (.04, .13)), .022); return Ground(cv, H, c, reach=.06)


def picks(cv, seed, n, L=(.10, .26), every=.020, where=None):
    """Marks of the pick on hewn tuff: bundles of parallel strokes → depth (m)."""
    r = np.random.default_rng(seed); D = np.zeros((cv.n, cv.n), F)
    for _ in range(n):
        x, y = r.random(2) * cv.size; R = r.uniform(.10, .24); ix, X, Y = cv.stamp(x, y, R * 1.3); a = r.choice([.9, 1.2, 2.0, 2.3]) + r.normal(0, .12); u = X * math.cos(a) + Y * math.sin(a); v = Y * math.cos(a) - X * math.sin(a); e = every * r.uniform(.8, 1.4); s = np.mod(v / e + .12 * np.sin(u * 40 + r.uniform(0, 6)), 1.0); m = smooth(1.0, .55, np.hypot(u / R, v / (R * r.uniform(.5, .9)))); k = np.floor(v / e); q = np.exp(-((s - .5) / .20) ** 2) * (.55 + .45 * np.sin(k * 12.9898 + r.uniform(0, 6)) ** 2) * m; D[ix] = np.maximum(D[ix], q * r.uniform(.0022, .0050))
    return D


def earthwall(seed=1941):
    """Rock cut by hand for the lane: level layers with harder and softer ones, pick marks, rust and rain, crumbs broken out."""
    cv = Canvas(N, 3.0, seed); a = grain(cv, 1, .004, .012); b = grain(cv, 2, .003, .006); lay = cv.v * 2 + cv.band(20, 1.1, ax=2.6) * F(.045) + cv.band(21, .28, ax=2.0) * F(.016) + cv.band(22, .07) * F(.004); hard = np.interp(np.mod(lay * 1.0, 1.0), np.linspace(0, 1, 13), np.array([.2, .9, .5, -.4, .3, 1., -.7, .1, .7, -.2, .6, -.5, .2])).astype(F); c = layers(lay) * np.exp(a * F(.05) + b * F(.05) + cv.band(23, .4) * F(.07) + cv.band(24, .1) * F(.05))[..., None]; D = picks(cv, 31, 520 if not DRAFT else 260); hole = pocks(cv, 32, 1700, .0022, .011, .5, power=5)
    H = (hard * F(.0026) + cv.band(25, .5) * F(.0065) + cv.band(26, .14) * F(.0012) + a * F(.0006) + b * F(.0003) - D * F(.34) - hole * F(.7)).astype(F); brk = smooth(1.15, 2.1, cv.band(27, .55) + .45 * cv.band(28, .12) + .12 * cv.band(29, .035)); H = H - brk * F(.0042); c = mix(c, c * np.array([.86, .78, .70], F), brk * F(.55)); c = mix(c, c * np.array([.62, .54, .46], F), sat(hole / .003) * F(.6)); L, w = cv.polylines(lines(np.random.default_rng(33), 3.0, 6, (.25, 1.0), (.0010, .0024), .30), .03); cr = smooth(cv.px, -cv.px * .5, L + a * F(.0006) - w); H = H - cr * F(.006); c = mix(c, c * np.array([.50, .43, .36], F), cr * F(.8))
    rain = smooth(.5, 2.0, cv.spectral(34, 2.2, 3, 40, ay=5)); c = mix(c, c * np.array([.80, .72, .64], F), rain * F(.45)); W = np.zeros((cv.n, cv.n), np.int32); g = np.random.default_rng(35); n = 900; x, y = points(g, 3.0, n, None, cv); r = .003 + .014 * g.random(n) ** 2.5; strew(cv, H, W, x, y, at(cv, H, x, y) - r * .66, r, 36, sides=6, steep=2.0, tilt=.5, flat=.9); pal = np.array([lin(v) for v in PUMICE + BASALT]); c = np.where((W > 0)[..., None], (np.concatenate([[[1, 1, 1]], pal[g.integers(len(pal), size=n)]])).astype(F)[W], c); return T.done(cv, H, c, ao=cv.ao(H, .10, 12, 7), cavity=.24, even=(.62, .25))


def step(seed=1531):
    """Steps carved out of the living rock, eight in a picture: v runs over the depth of a tread (0 at the riser behind it, 1 at the nose), hollowed in the middle
    by feet, the layers of the rock run through all of them."""
    K = 8; cv = Canvas(FINE, 4.0, seed); g = np.random.default_rng(seed); t = (cv.v * K) % 1; k = np.floor(cv.v * K).astype(int) % K; h = 4.0 / K; a = grain(cv, 1, .003, .010); b = grain(cv, 2, .0020, .0042); off = g.uniform(0, 1, K).astype(F)[k]; lay = off + cv.band(3, 1.5, ax=2.4) * F(.16) + cv.band(4, .34, ax=1.6) * F(.05) + cv.band(5, .08) * F(.014) + t * F(.05); c = layers(lay) * np.exp(a * F(.030) + b * F(.045) + cv.band(6, .3) * F(.05) + g.normal(size=K).astype(F)[k] * F(.05))[..., None]
    run = np.exp(-((((cv.x + .4) % 4) / 4 - .5) / .20) ** 2); nose = smooth(.72, 1.0, t); ragged = cv.band(7, .30) * F(.010) + cv.band(8, .07) * F(.004) + cv.band(9, .02) * F(.0014); lip = (1 - t) * h + ragged; D = picks(cv, 31, 620 if not DRAFT else 320, (.08, .2), .017) * (1 - F(.75) * run) * (1 - F(.5) * nose); H = (cv.band(10, .25) * F(.0022) + cv.band(11, .09) * F(.0008) + a * F(.00022) + b * F(.00012) - D * F(.62) - run * nose * F(.010) - smooth(.030, .0, lip) ** 2 * F(.014)).astype(F)
    hole = np.maximum(pocks(cv, 32, 6400, .0014, .0070, .6, power=4), pocks(cv, 33, 16000, .0010, .0026, .7)); H = H - hole; c = mix(c, c * np.array([.60, .52, .44], F), sat(hole / .0014) * F(.65)); quads = [[(-.1, q * h - .02), (4.1, q * h - .02), (4.1, (q + 1) * h - .003), (-.1, (q + 1) * h - .003)] for q in range(K)]; Z = H.copy(); bite(cv, H, quads, 34, 13, (.004, .040), keep=lambda x, y, mx, my: np.where(my < -.5, 1.0, 0), out=.004); chip = sat((Z - H) / .0016); c = mix(c, c * 1.10, chip * F(.55)); c = c * (F(.93) + F(.10) * run * smooth(.2, .8, t) + F(.07) * nose)[..., None]
    back = np.exp(-t / .16) * smooth(-1.5, .7, cv.spectral(25, 1.8, 5, 70)); c = mix(c, lin('#c9a981') * np.exp(b * F(.08))[..., None], sat(back * F(.8))); W = np.zeros((cv.n, cv.n), np.int32); pal = np.array([lin(v) for v in PUMICE + BASALT[:2]])          # what the wind sweeps into the corner
    for n, lo, hi in ((52000, .0011, .0030), (5200, .0028, .0080), (240, .008, .018)):
        x, y = points(g, 4.0, n, sat(np.exp(-(t / .10) ** 1.3) * smooth(-1.5, .6, cv.band(26, .16)) + .018), cv); r = lo + (hi - lo) * g.random(n) ** 2.4; Q = np.zeros_like(W); strew(cv, H, Q, x, y, at(cv, H, x, y) - r * .5, r, 200 + n, sides=6, steep=1.9, tilt=.7, flat=.85, rag=.34); q = np.concatenate([[[1, 1, 1]], pal[g.integers(len(pal), size=n)] * np.exp(g.normal(size=(n, 1)) * .10)]).astype(F); c = np.where((Q > 0)[..., None], q[Q], c)
    inner = 1 - .55 * np.exp(-t / .15) - .14 * np.exp(-t / .45); return Ground(cv, H, c, 0.0, .04, inner.astype(F), True)


def planks(seed=1571):
    """Weathered boards of poplar wood, silver grey and honey, laid across the ride (along v), nails, dust of the rock in the gaps."""
    cv = Canvas(N if DRAFT else 2048, 2.0, seed); r = np.random.default_rng(seed); K = 11; w = 2.0 / K; q = cv.u * K; k = np.floor(q).astype(int) % K; t = (q % 1 - .5) * w; a = grain(cv, 1, .003, .010); ph = r.uniform(0, 50, K).astype(F)[k]; tone_ = r.normal(0, 1, K).astype(F)[k]; warm = r.random(K).astype(F)[k]
    long = cv.band(3, .30, ay=9.0) * F(.0060) + cv.band(4, .06, ay=6.0) * F(.0010); ring = (t + r.uniform(-.06, .06, K).astype(F)[k] + long) / F(.0105); lines_ = .5 + .5 * np.sin(ring * F(6.283) + F(1.6) * np.sin(ring * F(1.7) + ph)); fibre = cv.spectral(5, 1.5, 30, 420, ay=14); c = mix(mix(np.broadcast_to(lin('#a99c8c'), (*cv.u.shape, 3)).astype(F), lin('#b98f5f'), warm * F(.75)), lin('#d8c4a4'), smooth(-.2, 1.8, cv.band(6, .5)) * F(.45)); c = c * np.exp(-lines_ * F(.20) + fibre * F(.085) + tone_ * F(.075) + a * F(.02))[..., None]
    knots = np.zeros_like(cv.u); 
    for _ in range(9): x, y = r.random(2) * 2; d = np.hypot((cv.x - x + 1) % 2 - 1, ((cv.y - y + 1) % 2 - 1) * .55); s = r.uniform(.008, .016); knots = np.maximum(knots, smooth(1.6, .5, d / s))
    c = mix(c, lin('#5b3f28') * np.exp(fibre * F(.1))[..., None], knots * F(.62)); gap = smooth(w * .5 - .0040, w * .5 - .0008, np.abs(t) + cv.band(7, .12, ay=4) * F(.0008)); crack = smooth(.80, 1.0, lines_) * smooth(.7, 1.9, cv.band(8, .12, ay=8)); H = (-gap * F(.016) + (1 - (np.abs(t) / F(w * .5)) ** 6) * F(.0018) - lines_ * F(.00060) + fibre * F(.00022) - crack * F(.0022) + tone_ * F(.0010)).astype(F); c = mix(c, c * F(.42), sat(crack) * F(.8))
    dust = smooth(.2, 1.7, cv.band(9, .35) + .5 * cv.band(10, .08)) * F(.38) + smooth(w * .5 - .016, w * .5 - .003, np.abs(t)) * F(.35); c = mix(c, lin('#d9bf98') * np.exp(a * F(.05))[..., None], sat(dust)); c = mix(c, lin('#4a3a2c'), gap * F(.85))
    for i in range(K):
        for y0 in (.06, .97, 1.03, 1.94):
            for e in (-.30, .30): x = (i + .5 + e) * w + r.normal(0, .003); y = y0 + r.normal(0, .004); d = np.hypot((cv.x - x + 1) % 2 - 1, (cv.y - y + 1) % 2 - 1); m = smooth(.0052, .0040, d); H = H - m * F(.0009); c = mix(c, lin('#5e544b'), m); c = mix(c, c * np.array([.72, .58, .46], F), smooth(.020, .004, d) * F(.45))
    return Ground(cv, H, c, 0.0, .03)


MAKE = {f.__name__: f for f in (trail, trailedge, rockfloor, slab, forestfloor, meadow, earthwall, step, planks)}
QUALITY = {'trail': 48, 'rockfloor': 50, 'slab': 50, 'trailedge': 43, 'forestfloor': 58, 'meadow': 60, 'step': 62, 'earthwall': 60, 'planks': 58}
SMALL = ('forestfloor', 'meadow', 'step', 'planks')          # beside the lane 1024 pixels are enough


def main():
    a = sys.argv[1:]; out = a.pop(a.index('--out') + 1) if '--out' in a else os.path.join(ROOT, 'assets', 'tiles', 'kapadokya'); a = [v for v in a if not v.startswith('--')]; look = Look('kapadokya'); os.makedirs(out, exist_ok=True); names = a or list(MAKE); last = None
    if 'trailedge' in names: names = ['trail', 'trailedge'] + [n for n in names if not n.startswith('trail')]          # the border takes light and seam from the lane
    for n in names:
        T.OUT = 1024 if DRAFT or n in SMALL else 2048; t = MAKE[n](); p = os.path.join(out, n + '.webp')
        if n == 'earthwall': sun, shade = T.light(t, look); r = shade.mean(-1) / np.maximum(sun.mean(-1), .02); im = np.dstack([sun, np.clip(.5 * r / r.mean(), .12, 1)]); g = 1; Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(p, 'WEBP', quality=QUALITY[n], method=5, alpha_quality=40)
        else:
            im, g = T.expose(t, look, MEAN.get(n, MEAN['trail']), last[1] if n == 'trailedge' else None, 1.1); im = calm(im, t.size) if n in ('trail', 'trailedge') else im; im = seam(last[0], im) if n == 'trailedge' else im; T.save(im, p, QUALITY[n])
            if n == 'trail': last = im, g
        if '--keep' in sys.argv: Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(os.path.join(out, n + '.png'), compress_level=1)          # to try other qualities without painting again
        print(f'{n}: {t.size} m, {im.shape[0]} px, mean {np.round(im[..., :3].mean((0, 1), dtype=float), 3)}, gain {np.round(g, 2)}, {os.path.getsize(p) // 1024} KB', flush=True)


if __name__ == '__main__': main()
