"""Floors of the roof terraces in the old town as one sees them under the wheels. The game repeats these pictures over the soft light of the baked roof (biome: pave; kits.js: PAVE), so a
floor stays sharp right below the camera and the picture of the model has room for walls, kerbs and edges.

    python tools/bake/roof_tiles.py [terracotta tomettes felt] [--draft] [--out dir] [--quality n]      → assets/tiles/istanbul/<name>.webp

terracotta: square hand-made clay tiles of 30 cm. tomettes: six-sided red clay tiles, polished by feet, as in the houses of 1900. felt: roofing felt with slate grit in strips of one metre,
laid over each other and sealed with tar. Every picture covers 3 x 3 m (the game takes world metres / 3) and repeats on all sides; u runs along the way, v into the picture. No alpha: the
shader of the kits does not ask for it."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'textures'))
import texkit as tk
from texkit import Canvas, F, lin, mix, sat, smooth
from built import Pieces, dome
from relief import at, bite, grain, sky, sun
from floors import Ground, joints, lines, pocks
from look import Look, ROOT, tone
from PIL import Image

N, SIZE = 4096, 3.0                                                                      # points of the calculation (a power of two: relief.py counts on it); metres
OUT = {'terracotta': 1280, 'tomettes': 1280, 'felt': 1280}                               # 427 pixels per metre: as many as the screen shows 5 m away
MEAN = {'terracotta': (0.600, 0.452, 0.386), 'tomettes': (0.560, 0.388, 0.322), 'felt': (0.470, 0.476, 0.476)}      # mean display colour: only the differences to it are seen, the colour of the roof itself comes from the model


def clay(seed, quads, pal, corner, round_, tilt, stroke_, chips, cracked, lime, moss, joint, level, gloss, dirt=.6, bow=.0014):
    """Fired clay, piece by piece: hand-struck faces that lie a little unevenly, paler where the fire was hottest, greasy at the rims, polished where people walk; chips, cracks, lime."""
    cv = Canvas(N, SIZE, seed); g = np.random.default_rng(seed); a = grain(cv, 1, .003, .009); b = grain(cv, 2, .0014, .0035)
    P = Pieces(cv, quads, corner, cv.band(2, .05) * F(.0009) + cv.band(3, .016) * F(.0005) + a * F(.00022) - F(corner * .5), .03); d = P.d; r = lambda k, lo=0., hi=1.: P.rand(k, lo, hi); q = np.hypot(P.lx, P.ly)
    worn = smooth(-1.1, 1.0, cv.band(24, .42) + .7 * r(25, -1, 1) + .25 * cv.band(26, .06)); R = r(4, round_ * .7, round_ * 1.7); w = r(41, 0, 3.1416); s = (P.lx * np.cos(w) + P.ly * np.sin(w)) * F(2 * math.pi / .0105) + cv.band(43, .07) * F(1.4)
    stroke = smooth(.0, 1, np.sin(s)) * smooth(-.6, 1.1, cv.band(45, .05) + r(46, -.8, .8)) * (1 - .75 * worn)                                                                               # of the board that struck the clay off
    top = (dome(d, R) - 1) * R * .8 + (P.lx * r(10, -1, 1) + P.ly * r(11, -1, 1)) * F(tilt) + r(12, -.0011, .0011) + (q / F(.12)) ** 2 * r(13, -.35, 1) * F(bow) + cv.band(7, .06) * F(.0005) + a * F(.00010) + b * F(.00006) - stroke * F(stroke_)
    H = top.astype(F); bite(cv, H, quads, seed + 1, chips, (.003, .019)); chip = sat((top - H) / .0012) * (d > 0); hole = np.maximum(pocks(cv, seed + 3, 5200, .0009, .0046, .7, power=4), pocks(cv, seed + 4, 26000, .0007, .0016, .9)); H -= hole
    D, W = cv.polylines(lines(g, SIZE, cracked, (.10, .34), (.0006, .0013), .30), .02); one = r(47) < .30; cr = smooth(cv.px, -cv.px * .5, D + a * F(.0004) + b * F(.0003) - W) * (d > .001) * one; H -= cr * F(.0026)
    c = P.color(20, pal, .07); fire = np.exp(-(q / r(14, .05, .13)) ** 2) * r(15, -.6, 1.0); c = c * mix(np.ones(3, F), np.array([1.16, 1.07, .98], F), fire * .75); c = c * np.exp(cv.spectral(22, 1.7, 4, 140) * F(.060) + cv.band(23, .035) * F(.035) + a * F(.040) + b * F(.045) - stroke * F(.085))[..., None]
    fl = smooth(1.2, 2.4, cv.band(33, .0085)); c = mix(c, c * np.array([.44, .40, .40], F), fl * .8); fl = smooth(1.5, 2.5, cv.band(34, .0070)); c = mix(c, lin('#d9bb9c'), fl * .55)                                       # iron and lime that were in the clay
    c = c * (.90 + .19 * worn)[..., None]; c = mix(c, c * 1.22, chip * .6); bl = smooth(.35, 2.5, cv.band(31, .30) + .35 * cv.band(32, .06) + .12 * a) * smooth(-.002, .035, d) * lime + smooth(.020, .003, d + cv.band(35, .03) * F(.007)) * smooth(-.2, 1.4, cv.band(36, .5)) * lime; c = mix(c, lin('#d6c5b2'), sat(bl) * .55)
    edge = smooth(.026, .001, d + a * F(.0014) + cv.band(27, .04) * F(.006)); c = mix(c, c * np.array([.62, .55, .50], F), sat(edge * dirt + smooth(.7, 2.2, cv.spectral(28, 2.0, 3, 80)) * .45 * dirt)); c = mix(c, c * np.array([.40, .35, .32], F), sat(sat(hole / .0012) * .65 + cr * .85))
    joints(cv, H, c, d, seed + 60, joint, level, moss, .8); return Ground(cv, H, c, (worn * (d > 0) * gloss).astype(F), .030)


def terracotta(seed=711, n=10):
    g = np.random.default_rng(seed); s = SIZE / n; j = lambda v=.0032: g.uniform(-v, v); Q = []
    for i in range(n):
        for k in range(n): t = g.normal() * .010; e = s / 2 - .0052; cx, cy = (i + .5) * s + j(), (k + .5) * s + j(); Q.append([(cx + (x * math.cos(t) - y * math.sin(t)) * e + j(.0018), cy + (x * math.sin(t) + y * math.cos(t)) * e + j(.0018)) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return clay(seed, Q, ('#b9694c', '#aa5c42', '#c57d5c', '#a05640', '#cd9070', '#b87354', '#af6850', '#c08163', '#b46247'), .007, .0050, .010, .00034, 7, 26, .50, .22, '#a4947e', -.0034, .30)


def tomettes(seed=731, nx=14, ny=16):
    """nx columns of 21 cm (flat side to flat side), ny rows: every second row lies half a tile further."""
    g = np.random.default_rng(seed); w, h = SIZE / nx, SIZE / ny; e = w / 2 - .0026; R = h / 1.5 - .0030; j = lambda v=.0016: g.uniform(-v, v); Q = []
    for k in range(ny):
        for i in range(nx): t = g.normal() * .012; cx, cy = (i + .5 * (k % 2) + .25) * w + j(), (k + .5) * h + j(); Q.append([(cx + (x * math.cos(t) - y * math.sin(t)) + j(.0009), cy + (x * math.sin(t) + y * math.cos(t)) + j(.0009)) for x, y in ((0, -R), (e, -R / 2), (e, R / 2), (0, R), (-e, R / 2), (-e, -R / 2))])
    return clay(seed, Q, ('#a9553c', '#9a4a35', '#b56548', '#8f4431', '#bd7355', '#a65a42', '#9f5039', '#b0694c', '#874334'), .006, .0036, .009, .00016, 5, 30, .34, .10, '#9d9180', -.0020, .55, .5, .0009)


def felt(seed=751):
    """Strips along v, one metre wide; the edge of each lies on the next, tar has run out from under it."""
    cv = Canvas(N, SIZE, seed); g = np.random.default_rng(seed); a = grain(cv, 1, .0022, .0060); b = grain(cv, 2, .0012, .0026); wav = cv.band(3, .30, 1.0) * F(.0045) + cv.band(4, .07) * F(.0014); X = (cv.x + wav + F(.36)) % SIZE; k = np.floor(X).astype(int) % 3; u = X - np.floor(X)                    # u: 0 at the edge that lies on top
    ends = g.uniform(.2, 2.8, 3).astype(F)[k]; Y = (cv.y + cv.band(5, .25) * F(.004) - ends) % SIZE                                                                                    # Y: 0 at the end of a roll
    lap = smooth(.0, .0022, u); step_ = np.maximum(1 - smooth(.0, .10, u), 0) * lap; en = smooth(0, .0022, Y); est = (1 - smooth(0, .10, Y)) * en; tarw = F(.014) + F(.011) * cv.band(6, .09) + F(.005) * cv.band(7, .025); near = np.minimum(np.minimum(u, 1 - u), F(9)); gap = np.minimum(Y, SIZE - Y)
    out = np.minimum(np.where(u > .5, 1 - u, u * F(1.6)), np.where(Y > 1.5, SIZE - Y, Y * F(1.6))); tar = smooth(.0025, -.0015, out - np.maximum(tarw, F(.003)) + a * F(.0006))           # more of it on the lower strip, in front of the edge
    wr = np.exp(-((((u - g.uniform(.3, .7, 3).astype(F)[k] + cv.band(8, .6) * F(.05)) / F(.020))) ** 2)) * smooth(.3, 1.5, cv.band(9, .55)); bl = smooth(1.35, 2.3, cv.band(10, .11)) * smooth(.06, .16, near)          # wrinkles and blisters
    bald = smooth(1.25, 2.6, cv.band(11, .34) + .30 * cv.band(12, .035) + .45 * bl + .60 * wr + .10 * a) * F(.8); H = step_ * F(.0034) + est * F(.0030) + wr * F(.0032) + bl * F(.0042) + cv.band(13, .5) * F(.0018) + tar * F(.0014) + (a * F(.00030) + b * F(.00026)) * (1 - .8 * np.maximum(tar, bald)) - bald * F(.0009)
    pal = np.array([lin(q) for q in ('#6d7371', '#7a7f7b', '#5e6466', '#8a8b84', '#6a6660', '#777f83')]); n = 210000; r0 = g.uniform(.0007, .0017, n); from_ = np.zeros((N, N), np.int32); from relief import strew
    x, y = g.random(n) * SIZE, g.random(n) * SIZE; keep = np.maximum(at(cv, tar, x, y), at(cv, bald, x, y)) < g.uniform(.15, .75, n); x, y, r0 = x[keep], y[keep], r0[keep]; H = H.astype(F); strew(cv, H, from_, x, y, at(cv, H, x, y) - r0 * .35, r0, seed + 5, sides=5, steep=2.4, tilt=.7, flat=.55)
    m = len(x) + 1; grit = (pal[g.integers(0, 6, m)] * np.exp(g.normal(size=(m, 1)) * .26)).astype(F)[from_]; base = lin('#4b4d4d') * np.exp(a * F(.10) + b * F(.14))[..., None]; c = np.where((from_ > 0)[..., None], grit, base) * np.exp(cv.spectral(22, 1.9, 2, 60) * F(.085) + g.normal(size=3).astype(F)[k] * F(.10))[..., None]
    black = np.maximum(tar, bald * F(.75)); c = mix(c, lin('#232222') * np.exp(cv.band(14, .03) * F(.16) + b * F(.10))[..., None], black * F(.92)); silt = smooth(-.2, 2.6, cv.band(15, .55) + .10 * cv.band(16, .05)) * (1 - tar) * F(.75) + smooth(.09, .0, u - F(.004)) * lap * smooth(-.6, 1.4, cv.band(17, .3)) * (1 - tar); c = mix(c, lin('#9a9486') * np.exp(a * F(.06))[..., None], sat(silt) * F(.34))
    ms = smooth(1.1, 2.6, cv.band(18, .10) * F(.55) + .45 * cv.band(19, .022) + smooth(.045, .0, near) * F(1.5)); c = mix(c, lin('#4f5a32') * np.exp(a * F(.18) + b * F(.12))[..., None], ms * (1 - .6 * tar) * F(.50)); H += ms * F(.0012) * (1 + a * F(.4)); return Ground(cv, H, c, sat(tar * F(.9) + bald * F(.45)).astype(F), .035)


MAKE = {'terracotta': terracotta, 'tomettes': tomettes, 'felt': felt}


def light(t, look, bump=1.0):
    """Evening on a roof: soft light of the sky, a string of lamps from the front left, a damp film that catches them where the surface is polished. → linear light"""
    cv, H = t.cv, t.H; n = cv.normal(H, bump); E = sky(cv, H, t.reach); up = n[..., 2]; hollow = sat((cv.blur(E, .0016) - .42) / .45); d = np.array([-.52, .30, .80], F); d /= np.linalg.norm(d); sh = sun(cv, H, d, 7.0, .05); lit = t.c * (E * (.40 + .60 * up) * .62 + sh * np.clip(n @ d, 0, 1) * (.45 + .55 * hollow) * .62)[..., None]
    f = cv.normal(cv.blur(H, .0035) * F(.60) + cv.blur(H, .0011) * F(.32) + H * F(.08), bump); s = np.zeros(E.shape, F)
    for x, y, k, w in ((-.16, .04, 34, .55), (-.34, .12, 24, .50), (-.48, -.08, 60, .8)): h = np.array([x, y, 1.0], F); h /= np.linalg.norm(h); s += w * np.clip(f @ h, 0, 1) ** k
    return lit + (s * (.05 + .95 * hollow) * (.20 + t.gloss) * float(t.c.mean()) * .42)[..., None] * np.array([1.0, .97, .90], F)


def main():
    global N
    a = sys.argv[1:]; out = a.pop(a.index('--out') + 1) if '--out' in a else os.path.join(ROOT, 'assets', 'tiles', 'istanbul'); q = int(a.pop(a.index('--quality') + 1)) if '--quality' in a else 80; draft = '--draft' in a; names = [v for v in a if not v.startswith('--')] or list(MAKE); os.makedirs(out, exist_ok=True); look = Look('istanbul')
    if draft: N = 2048
    for n in names:
        t = MAKE[n](); L = tk.resize(light(t, look), N // 2 if draft else OUT[n]); g = np.ones(3, F); T = np.asarray(MEAN[n], F)
        for _ in range(16): g = g * (T / tone(L[::3, ::3] * g, 1.0).mean((0, 1), dtype=float).astype(F)) ** 1.6
        im = tone(L * g, 1.0); p = os.path.join(out, n + '.webp'); Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)).save(p, 'WEBP', quality=q, method=6); print(f'{n}: {im.shape[0]} px, mean {np.round(im.mean((0, 1), dtype=float), 3)}, spread {np.round(im.std((0, 1), dtype=float), 3)}, {os.path.getsize(p) // 1024} KB', flush=True)


if __name__ == '__main__': main()
