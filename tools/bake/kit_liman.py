"""Working harbour and shipyard on the Bosphorus: containers, ramps, barge, cranes, ship, boats, halls, quay. Light of the level 'liman'.

    python tools/bake/kit_liman.py --parts DIR            all models at full quality → assets/models/kit_liman.glb (about 40 minutes)
    python tools/bake/kit_liman.py tug --parts DIR        bakes the set of the tug again, takes the other sets from DIR
    … --draft (half size, few rays), --only (no GLB), --join (only writes the GLB from DIR), --out file.glb
Models in one line of SETS share a picture and are always baked together.

Rideable things have extras: top = [[x, z], …] (riding line at y = 0, left to right), surf = kind of ground; wall_ride_12 has wall = [x0, x1, z0, z1].
All of them stand on z = 0, centre at x = 0. The bike uses y = -0.4 … 0.4; nothing is higher than the line between y = -1.3 and 0.9.
"""
import argparse, math, os, pickle, sys, time
from contextlib import contextmanager
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw
from bake import ROOT, Look, bake, bake_many, lin, save_kit, show
from shape import B, Mesh, arch_pts
from surf import C, Mat, mix, sample, sat, sc, weather
from noise import cells, fbm, rand, step, courses
import houses as H, surf as S, lettering as T

RUST = ('#3a1c0f', '#693419', '#99582b')
WHITE = '#efeae0'                                                       # paint that the level re-colours


class B(B):
    """The builder of all kits; boxes with chamfered edges are closed at the back as well (the upper edge there was open as high as the chamfer)."""
    def bevbox(s, x0, x1, y0, y1, z0, z1, mat, c, skip=''):
        super().bevbox(x0, x1, y0, y1, z0, z1, mat, c, skip); c = min(c, (x1 - x0) * .45, (y1 - y0) * .45, (z1 - z0) * .45)
        if 'b' not in skip and 't' not in skip: s.quad((x1, y1, z1 - c), (x0, y1, z1 - c), (x0 + c, y1, z1), (x1 - c, y1, z1), mat, .5)


@contextmanager
def own(b, seed):
    """For parts that were added later (backs, far sides): they draw their random numbers from a generator of their own, so that everything around them stays as it was."""
    r, b.r = b.r, np.random.default_rng(seed)
    try: yield b
    finally: b.r = r


# ==================================================================================================== materials
def runs(q, a, A, seed=0):
    """Streaks that run down from points A = [(a, z, length, width, strength), …]; a: position along the wall per sample. → streak, spot at the source"""
    o = np.zeros(q.n, np.float32); src = np.zeros(q.n, np.float32)
    if not len(A): return o, src
    wob = q.fbm((3, 3, 1.3), 2, .5, seed) - .5; n = q.fbm((30, 30, 1.1), 3, .6, seed + 1)
    for x, z, L, w, k in A:
        i = np.nonzero((np.abs(a - x) < w * 2.4) & (q.z < z + w * 2) & (q.z > z - L))[0]
        if len(i): src[i] = np.maximum(src[i], k * np.exp(-((a[i] - x) / w) ** 2 - ((q.z[i] - z) / w) ** 2)); i = i[q.z[i] < z]
        if len(i): t = (z - q.z[i]) / L; d = np.abs(a[i] - x + wob[i] * w * 2 * t) / (w * (.30 + .70 * t ** .5)); o[i] = np.maximum(o[i], k * (1 - t) ** 1.2 * step(d, 1, .15) * np.clip(.25 + 1.4 * (n[i] - .1), 0, 1.2))
    return np.clip(o, 0, 1), src


SIDES = {'f': (lambda q: q.NG[:, 1] < -.3, lambda q: q.x), 'b': (lambda q: q.NG[:, 1] > .3, lambda q: -q.x), 'l': (lambda q: q.NG[:, 0] < -.3, lambda q: -q.y), 'r': (lambda q: q.NG[:, 0] > .3, lambda q: q.y), 't': (lambda q: q.NG[:, 2] > .5, lambda q: q.x)}


def decals(q, marks, org=0.0):
    """Pictures painted on flat areas: marks = [(linear RGBA, side, a0, a1, z0, z1[, lod]), …]; side f, l, r (seen from that side), b (from behind, a = −x) or t (from above, z = y). → colour, cover"""
    c = np.zeros((q.n, 3), np.float32); a = np.zeros(q.n, np.float32)
    for m in marks:
        im, sd, a0, a1, z0, z1 = m[:6]; w, pos = SIDES[sd]; u = (pos(q) - (org if sd in 'ftb' else 0) - a0) / (a1 - a0); v = ((q.y if sd == 't' else q.z) - z0) / (z1 - z0); i = np.nonzero(w(q) & (u > 0) & (u < 1) & (v > 0) & (v < 1))[0]
        if len(i): t = sample(im, u[i], v[i], False, m[6] if len(m) > 6 else 1.6); k = t[:, 3]; c[i] = c[i] * (1 - k[:, None]) + t[:, :3] * k[:, None]; a[i] = a[i] + (1 - a[i]) * k
    return c, a


def rusty(q, t, c, h, rust, fi, halo=.7):
    """Chips and blisters where t (noise, mean 0.5, deviation 0.07, plus wear) is high: bare rust with a stained rim.
    rust 0.4: about 1.5 % of an open wall, 1: 6 %, 2: a third, 3: nearly everything. → colour, relief, cover"""
    t0 = .68 - .075 * rust; k = step(t, t0, t0 + .008); rim = step(t, t0 - .045, t0); n = q.fbm(24, 4, .62, 77); rc = mix(mix(C(RUST[0]), C(RUST[1]), step(n, .34, .56)), C(RUST[2]), step(n + .3 * (fi - .5), .60, .80)); c = mix(c, c * C('#c8926a') * 1.25, rim * halo); return mix(c, rc, k), h - .0009 * k + k * fi * .0012, k


def field(q, s, k=1.0): return .50 * q.fbm(6 * k, 6, .66, s) + .28 * q.fbm(3.3 * k, 4, .6, s + 1) + .22 * q.fbm(22 * k ** .5, 4, .62, s + 5)


def paint(name, color=WHITE, rust=.4, seed=0, tint=1.0, marks=(), dents=(), drops=(), side='f', gloss=.48, age=.5, scr=.5, patch=(), plates=0.0, low=0.5, stain='#8a5a36', dirt='#6b5f50', groove=None, org=0.0, grain=1.0, wear=1.0):
    """Painted steel that has worked for years: chalky paint, chips and rust on edges, streaks below `drops`, scratches along the wall, dents.
    patch: [(a0, a1, z0, z1, colour or None)] repainted areas · plates: size of welded plates (seams) · low: dirt near the ground ·
    groove: (y of the outer flats, depth) of a corrugated wall, for the grime in the inner flats · org: x of the model part that a = 0 means ·
    grain: below 1 for large objects (bigger rust patches) · wear: 0 keeps the marks whole (a board that has to be read)."""
    base = C(color)

    def f(q):
        s = seed * 31 + 7; a = SIDES[side][1](q) - org if side != 'u' else q.u; wall = 1 - np.abs(q.NG[:, 2]); big = q.fbm(.55, 3, .6, s); mid = q.fbm(3.3, 4, .6, s + 1); fi = q.fbm(60, 2, .5, s + 2); t = field(q, s + 3, grain); st = q.fbm((7 * grain ** .5, 7 * grain ** .5, .32), 4, .6, s + 4); h = fi * .0002 + (q.fbm(1.7, 2, .5, s + 9) - .5) * .014
        c = sc(mix(sat(base, 1.0, .84), sat(base, .97, 1.04), step(big, .3, .7)), .94 + .10 * mid + .04 * (fi - .5)); pnt = np.full(q.n, tint, np.float32)
        for (a0, a1, z0, z1, col) in patch:
            k = step(np.minimum(np.minimum(a - a0, a1 - a), np.minimum(q.z - z0, z1 - q.z)) + (q.fbm(9, 2, .5, s + 12) - .5) * .02, -.003, .006)
            if col is None: c = mix(c, c * .86, k)
            else: c = mix(c, sc(C(col), .8 + .4 * mid), k); pnt = pnt * (1 - k)
        if marks: mc, ma = decals(q, marks, org); fade = ma * (1 - .75 * wear * step(.6 * t + .4 * mid, .54, .60)); t = t - .12 * (1 - wear) * ma; c = mix(c, sc(mc, .88 + .16 * big), fade); pnt = pnt * (1 - fade)
        if plates:
            e, r, _, _ = courses(a, q.z, plates * 2.6, plates, .004, .25, None, s); w = step(np.abs(e + .001), .012, .002); c = sc(c, (.94 + .12 * r) * (1 - .16 * w)); h = h + w * .003
        dn = np.zeros(q.n, np.float32)
        for (x, z, rx, rz, d) in dents:
            r2 = ((a - x) / rx) ** 2 + ((q.z - z) / rz) ** 2; i = np.nonzero(r2 < 7)[0]
            if len(i): g = np.exp(-r2[i]) * (.8 + .5 * (mid[i] - .3)); h[i] -= d * g; dn[i] = np.maximum(dn[i], g * min(1, d / .03))
        line = q.fbm((.7, .7, 42), 3, .5, s + 5); cut = step(line, .66, .72) * step(q.fbm(.8, 3, .6, s + 6) + .10 * dn, .52, .64) * scr; ground = step(q.z + (big - .5) * .35 + (st - .5) * .3, low, .0) * wall; under = np.exp(-np.minimum(q.up, 9) / .22) * wall
        c = sc(c, 1 - .12 * dn); c = mix(c, c * 1.10, cut * .5)
        if groove: g = np.clip((q.y - groove[0]) / groove[1], 0, 1); c = sc(c, 1 - .15 * g * (.5 + mid)); under = under + .25 * g
        w = np.clip(step(st, .50, .80) * wall * (.22 + .9 * under) * age + step(q.ao, .25, .95) * .45 * (.4 + age) + ground * (.30 + .5 * age), 0, .85); c = mix(c, C(dirt) * (1.1 + .5 * big[:, None]), w * .62); pnt = pnt * (1 - .62 * w)                     # rain streaks, corners, splashes
        k, src = runs(q, a, drops, s + 7); c = mix(c, c * C(stain) * 1.9, k * .8); c = mix(c, C('#7e4726') * (.75 + .6 * mid[:, None]), k * .60); pnt = pnt * (1 - .75 * k)
        c, h, ru = rusty(q, t - .046 + (q.fbm(.85 * grain, 3, .6, s + 13) - .5) * .30 + q.edge * .085 + q.ao * .035 + ground * .055 + step(q.up, .12, .02) * .04 + cut * .05 + dn * .03 + src * .13, c, h, rust, fi)
        return dict(c=c, h=h, paint=pnt * (1 - ru), rough=mix(np.full(q.n, gloss, np.float32), .95, np.clip(ru + w * .6 + k * .5, 0, 1)))
    return Mat(name, f, avg=base * .85, rough=gloss, spec=.45)


def roofsheet(name, color=WHITE, L=6.06, seed=0, rust=.4, tint=1.0, pitch=.209, marks=(), tyres=1.0, org=0.0):
    """Container roof: pressed troughs across, dust lying in them, tyre marks along the riding line."""
    base = C(color); e0 = L / 2 - .42

    def f(q):
        s = seed * 41 + 3; x, y = q.x - org, q.y; big = q.fbm(.7, 3, .6, s); mid = q.fbm(3.3, 5, .62, s + 1); fi = q.fbm(60, 2, .5, s + 2); fr = (x + e0) / pitch; k = fr - np.floor(fr); inside = step(np.abs(x), e0 + .02, e0 - .02) * step(np.abs(y), 1.09, 1.03); tr = step(np.abs(k - .5) * pitch, .074, .042) * inside; h = -.020 * tr + fi * .0003 + (q.fbm(1.3, 3, .5, s + 5) - .5) * .03
        c = sc(mix(base * .80, base * .98, step(big, .3, .7)), .93 + .14 * mid); c = sc(c, 1 - .16 * tr); pnt = np.full(q.n, tint, np.float32); w = np.clip(tr * (.30 + .55 * step(big, .35, .70)) + .55 * step(.5 * mid + .5 * big, .50, .66), 0, .9); c = mix(c, C('#8f8371') * (.8 + .5 * mid[:, None]), w * .55); pnt = pnt * (1 - .55 * w)
        if marks: mc, ma = decals(q, marks, org); ma = ma * (.92 - .6 * step(mid, .52, .7)); c = mix(c, mc, ma); pnt = pnt * (1 - ma)
        c, h, ru = rusty(q, field(q, s + 3) - .026 + (q.fbm(.6, 3, .6, s + 13) - .5) * .28 + q.edge * .07 + tr * .012, c, h, rust, fi); ty = tyremarks(q, s) * tyres; c = sc(c, 1 - .62 * ty); return dict(c=c, h=h, paint=pnt * (1 - ru), rough=mix(np.full(q.n, .55, np.float32), .95, np.clip(ru + w, 0, 1)))
    return Mat(name, f, avg=base * .8, rough=.6, spec=.4)


def tyremarks(q, seed=0, width=.05, along='x'):
    """Rubber left by the bikes along the riding line (metres along the ride: q.x, across: q.y)."""
    return treads(q.x if along == 'x' else q.v, q.y, seed, 5, .62, width)


def treads(x, y, seed=0, n=5, spread=.7, width=.05):
    """Prints of knobbly tyres: a few long, calm lines that come and go, two rows of side knobs and a centre row, never crossing like cracks. → 0 … 1"""
    o = np.zeros(len(x), np.float32); P = lambda k: np.column_stack([x * k, np.zeros(len(x)), np.zeros(len(x))]).astype(np.float32); soft = .55 + .45 * step(fbm(np.column_stack([x, y]).astype(np.float32), 5, 3, .6, seed + 70), .32, .52)
    for i in range(n):
        c = (i - (n - 1) / 2) * spread / n + (fbm(P(.10), 1, 1, .5, seed + 50 + i) - .5) * .5; d = (y - c) / (width * .5); a = np.abs(d); side = np.abs(((x / .040 + .5 * (d > 0)) % 1) - .5); mid = np.abs(((x / .040 + .25) % 1) - .5)
        kn = np.maximum(step(np.abs(a - .74), .26, .16) * step(side, .36, .27), step(a, .40, .28) * step(mid, .34, .26)); fade = step(fbm(P(.45), 1, 2, .5, seed + 60 + i), .46, .60) * (1 - .45 * rand(np.full(1, i), seed=seed + 3)[0]); o = np.maximum(o, (.30 * step(a, 1.15, .8) + .70 * kn) * fade)
    return np.clip(o * soft + .16 * np.exp(-(y / (.55 * spread)) ** 2), 0, 1)


def casting(name, color=WHITE, tint=1.0, seed=0):
    """Corner casting: heavy cast steel with an oval hole on every face (uv 0..1)."""
    base = C(color)

    def f(q):
        u, v = np.abs(q.uv[:, 0] - .5), np.abs(q.uv[:, 1] - .5); d = np.hypot(np.maximum(u - .10, 0), np.maximum(v - .06, 0)); hole = step(d, .165, .145); rim = step(d, .215, .18) * (1 - hole); mid = q.fbm(8, 5, .65, seed + 1); fi = q.fbm(60, 2, .5, seed); c = sc(base, .72 + .4 * mid); c = c * mix(np.ones(3, np.float32), C('#7a6a55') * 1.4, .4 + .4 * q.ao); c, h, k = rusty(q, .8 * mid + .2 * fi + q.edge * .16 + rim * .10, c, fi * .001, .55, fi); c = mix(c, C('#15130f'), hole); return dict(c=c, h=h - .02 * hole, paint=tint * (1 - hole) * (1 - k), rough=.8)
    return Mat(name, f, avg=base * .6, rough=.8)


def iron(name, color='#8f9496', rust=.35, seed=0, gloss=.45, zinc=False): return S.metal(name, color, rust, seed, gloss=gloss, bare=zinc)


def strand(name, color):
    """Twisted rope on B.tube (uv 0..1 per facet; pieces about 0.15 m long)."""
    A = C(color)
    def f(q): u, v = q.uv[:, 0], q.uv[:, 1]; k = np.abs(((u * .5 + v * 3) % 1) - .5) * 2; n = q.fbm(9, 4, .62, 3); n2 = q.fbm(1.7, 3, .6, 4); return dict(c=sc(np.broadcast_to(A, (q.n, 3)), (.62 + .42 * step(k, .05, .75)) * (.78 + .30 * n + .22 * n2)), h=.006 * step(k, .0, .7), paint=0.0, rough=.92)
    return Mat(name, f, avg=A * .85, rough=.92)


def sm(P, n=5):
    """Smooth line through 3D points."""
    P = [np.array(p, float) for p in P]; o = []
    for i in range(len(P) - 1):
        a, b_, c, d = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, len(P) - 1)]
        for k in range(n): t = k / n; o.append(tuple(.5 * (2 * b_ + (c - a) * t + (2 * a - 5 * b_ + 4 * c - d) * t * t + (3 * b_ - a - 3 * c + d) * t ** 3)))
    return o + [tuple(P[-1])]


def fine(m, along='u', k=.34, dull=.90):
    """Sawn timber for things seen from close up: fine fibres, dark pores and small knots over the soft grain of S.wood."""
    def f(q):
        r = m.f(q); a, b_ = (q.u, q.v) if along == 'u' else (q.v, q.u); o = q.rnd * 41; P = lambda i, j: np.column_stack([a * i, b_ * j, o]).astype(np.float32); fi = fbm(P(2.4, 60), 1, 3, .68, 61); po = step(fbm(P(8, 130), 1, 2, .6, 62), .60, .74); f1, _, r_, _ = cells(np.column_stack([a * 1.0 + o, b_ * 3.2]).astype(np.float32), .55, .9, 63); kn = step(f1, .055, .015) * (r_ > .55); c = np.array(r['c'], np.float32)
        r['c'] = sat(mix(sc(c, (1 - k / 2 + k * fi) * (1 - .25 * po)), C('#4a2f1c') * .9, kn * .75), dull, 1.0); return r
    return Mat(m.name, f, avg=m.avg, rough=m.rough, metal=m.metal, spec=m.spec, coat=m.coat, soft=m.soft, bump=m.bump)


class M:
    """Materials that many models share (same name = same material)."""
    gal = S.metal('l_gal', '#a3a9ab', .22, 3, gloss=.42, bare=True); steel = S.metal('l_steel', '#7d8286', .42, 4, gloss=.42); dark = S.flat('l_dark', '#1b1b1c', .8, dirt=0); black = S.flat('l_black', '#2a2a2b', .7, vary=.12); rubber = S.flat('l_rubber', '#2f2e2d', .85, vary=.2, dirt=.5)
    yellow = paint('l_yellow', '#eab21e', .38, 5, 0, side='u', gloss=.45); red = paint('l_red', '#c5372b', .36, 6, 0, side='u', gloss=.45); blue = paint('l_blue', '#2c62a4', .36, 7, 0, side='u', gloss=.45); green = paint('l_green', '#2f7a57', .36, 8, 0, side='u', gloss=.45); white = paint('l_white', '#e9e6de', .26, 9, 0, side='u', gloss=.45); orange = paint('l_orange', '#e2701f', .34, 10, 0, side='u', gloss=.45); grey = paint('l_grey', '#8a9094', .34, 11, 0, side='u', gloss=.45); rust = paint('l_rust', '#7c4324', 1.0, 12, 0, side='u', gloss=.9)
    plank = fine(S.wood('l_plank', '#a18262', 'u', 0, .5, 1, vary=.34)); plank_v = fine(S.wood('l_plank_v', '#a18262', 'v', 0, .5, 2, vary=.34), 'v'); pine = fine(S.wood('l_pine', '#c09a6c', 'u', 0, .28, 3, vary=.28)); pine_v = fine(S.wood('l_pine_v', '#c09a6c', 'v', 0, .28, 4, vary=.28), 'v'); rope = strand('l_rope', '#b99c68'); rope_b = strand('l_rope_b', '#4676a8'); glass = S.glass('l_glass', seed=5); lamp = S.flat('l_lamp', '#f3efdf', .3, dirt=0); brass = S.flat('l_brass', '#c79a45', .35, spec=.9)


# ==================================================================================================== pictures (signs, line names, murals)
class Art:
    """A picture in own units (y up), drawn three times too big and scaled down."""
    def __init__(s, w, h, px, bg=None, ss=3): s.w, s.h, s.k, s.ss = w, h, px * ss, ss; s.im = Image.new('RGBA', (round(w * s.k), round(h * s.k)), (255, 255, 255, 0) if bg is None else bg); s.d = ImageDraw.Draw(s.im)
    def p(s, x, y): return x * s.k, (s.h - y) * s.k
    def poly(s, pts, c): s.d.polygon([s.p(*q) for q in pts], fill=c)
    def line(s, pts, w, c):
        q = [s.p(*v) for v in pts]; r = w * s.k / 2; s.d.line(q, fill=c, width=max(1, round(2 * r)), joint='curve')
        for v in (q[0], q[-1]): s.d.ellipse((v[0] - r, v[1] - r, v[0] + r, v[1] + r), fill=c)
    def disc(s, x, y, r, c, r2=None): a, b = s.p(x, y); k = r * s.k; j = (r2 or r) * s.k; s.d.ellipse((a - k, b - j, a + k, b + j), fill=c)
    def ring(s, x, y, r, w, c): a, b = s.p(x, y); k = r * s.k; s.d.ellipse((a - k, b - k, a + k, b + k), outline=c, width=round(w * s.k))
    def rect(s, x0, y0, x1, y1, c, r=0): a, b = s.p(x0, y1); e, f = s.p(x1, y0); s.d.rounded_rectangle((a, b, e, f), r * s.k, fill=c)
    def text(s, t, x, y, size, c, font='BarlowCondensed-700', anchor='mm', spacing=0, max_width=None): T.write(s.im, t, s.p(x, y), round(size * s.k), c, font, anchor, spacing * s.k, max_width * s.k if max_width else None); s.d = ImageDraw.Draw(s.im)
    def done(s): return s.im.resize((round(s.w * s.k / s.ss), round(s.h * s.k / s.ss)), Image.LANCZOS)
    def flip(s): return T.art(s.done().transpose(Image.FLIP_LEFT_RIGHT))
    def shear(s, k): return T.art(s.done().transform((round(s.w * s.k / s.ss), round(s.h * s.k / s.ss)), Image.AFFINE, (1, 0, 0, k, 1, -k * s.w * s.k / s.ss / 2), Image.BICUBIC))   # text along a rising line
    def lin(s): return T.art(s.done())


def curve(P, n=10, closed=False):
    """Catmull-Rom curve through points."""
    P = [np.array(p, float) for p in P]; m = len(P); o = []
    for i in range(m if closed else m - 1):
        a, b, c, d = (P[(i - 1) % m], P[i], P[(i + 1) % m], P[(i + 2) % m]) if closed else (P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, m - 1)])
        for t in np.arange(n) / n: o.append(tuple(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - 3 * c + d - a) * t ** 3)))
    return o if closed else o + [tuple(P[-1])]


def emblem(a, kind, x, y, r, c='#ffffff', bg=None):
    """Invented signs of the shipping lines."""
    if kind == 'dalga':                                                       # three waves in a ring
        a.ring(x, y, r, r * .13, c)
        for i, w in ((-1, .52), (0, .66), (1, .52)): yy = y - i * r * .36; a.line([(x + t * r * w, yy + r * .13 * math.sin(t * 6.4 + 1.2)) for t in np.linspace(-1, 1, 40)], r * .15, c)
    elif kind == 'yakamoz':                                                   # moon and its path on the water
        q = [(x + r * math.cos(t), y + r * .30 + r * math.sin(t) * .98) for t in np.linspace(0, math.pi, 40)]; a.poly(q, c)
        for i in range(4): w = r * (.92 - .20 * i); yy = y + r * (.10 - .24 * i); a.rect(x - w, yy - r * .06, x + w, yy + r * .06, c, r * .06)
    elif kind == 'marti':                                                     # gull
        a.poly(curve([(x - r * 1.25, y + r * .42), (x - r * .62, y + r * .62), (x - r * .12, y + r * .06), (x, y - r * .10)], 12) + curve([(x, y - r * .10), (x + r * .12, y + r * .06), (x + r * .62, y + r * .62), (x + r * 1.25, y + r * .42)], 12) + curve([(x + r * 1.25, y + r * .42), (x + r * .66, y + r * .36), (x + r * .22, y - r * .18), (x, y - r * .62)], 12) + curve([(x, y - r * .62), (x - r * .22, y - r * .18), (x - r * .66, y + r * .36), (x - r * 1.25, y + r * .42)], 12), c)
    elif kind == 'kirlangic':                                                 # swallow
        a.poly(curve([(x + r * 1.1, y + r * .30), (x + r * .55, y + r * .34), (x + r * .15, y + r * .22), (x - r * .30, y + r * .80), (x - r * 1.0, y + r * 1.0), (x - r * .62, y + r * .45), (x - r * .35, y + r * .02), (x - r * .75, y - r * .28), (x - r * 1.2, y - r * .85), (x - r * .55, y - r * .52), (x - r * .20, y - r * .30), (x + r * .08, y - r * .95), (x + r * .30, y - r * 1.1), (x + r * .38, y - r * .45), (x + r * .62, y + r * .02)], 9, True), c)
    elif kind == 'yunus':                                                     # dolphin
        a.poly(curve([(x - r * 1.1, y - r * .55), (x - r * .75, y - r * .05), (x - r * .15, y + r * .42), (x + r * .10, y + r * .86), (x + r * .28, y + r * .48), (x + r * .75, y + r * .20), (x + r * 1.15, y - r * .28), (x + r * .72, y - r * .16), (x + r * .30, y - r * .05), (x + r * .12, y - r * .42), (x + r * .02, y - r * .06), (x - r * .45, y - r * .25), (x - r * .82, y - r * .70), (x - r * .78, y - r * 1.05), (x - r * .98, y - r * .80), (x - r * 1.35, y - r * .92)], 9, True), c)


def side_art(L, name, kind, code, size='22G1', style=0, c='#f6f3ea', H=2.59, px=170):
    """Long side of a container: line name and sign, owner's number in the corner, handling notes. Transparent = paint of the box."""
    a = Art(L, H, px); r = L - .32
    a.text(code, r, 2.20, .20, c, 'BarlowCondensed-600', 'rm'); a.text(size, r, 1.98, .17, c, 'BarlowCondensed-600', 'rm')
    if style == 0:                                                            # sign on the left, big name
        emblem(a, kind, 1.02, 1.36, .55, c); a.text(name, 1.86, 1.42, .92, c, 'BarlowCondensed-800i', 'lm', .02, max_width=L - 2.9); a.text('DENİZ YOLLARI', 1.90, .86, .23, c, 'BarlowCondensed-600', 'lm', .10)
    elif style == 1:                                                          # wide-spaced letters over the whole length
        n = len(name); x0, x1 = 2.35, L - 1.75
        for i, ch in enumerate(name): a.text(ch, x0 + (x1 - x0) * (i + .5) / n, 1.28, 1.42, c, 'BarlowCondensed-700')
        emblem(a, kind, 1.25, 1.26, .62, c)
    elif style == 2:                                                          # old box: only a small sign
        emblem(a, kind, .95, 1.72, .30, c); a.text(name, 1.36, 1.72, .36, c, 'BarlowCondensed-700', 'lm', .02)
    elif style == 3:                                                          # white band with the name left open
        a.rect(.0, .98, L, 1.62, c); a.d = ImageDraw.Draw(a.im); T.write(a.im, name, a.p(L * .5, 1.30), round(.62 * a.k), (255, 255, 255, 0), 'BarlowCondensed-700', 'mm', .30 * a.k); emblem(a, kind, 1.0, 2.05, .27, c)
    for i, (y, t) in enumerate(((.62, 'AZAMİ YÜK 28.250 kg'), (.50, 'DARA 2.230 kg'))): a.text(t, r, y, .10, c, 'BarlowCondensed-600', 'rm')
    return a.lin()


def door_art(code, size='22G1', kind='dalga', c='#f6f3ea', px=210, extra=''):
    """Door end (2.44 × 2.59 m): numbers on the right leaf, warning labels on the left one."""
    a = Art(2.44, 2.59, px); x = 1.36; a.text(code, x, 2.17, .145, c, 'BarlowCondensed-600', 'lm'); a.text(size, x + .52, 2.01, .13, c, 'BarlowCondensed-600', 'lm')
    for i, (p, q) in enumerate((('AZAMİ BRÜT', '30.480 kg'), ('', '67.200 lb'), ('DARA', '2.230 kg'), ('', '4.920 lb'), ('NET YÜK', '28.250 kg'), ('HACİM', '33,2 m³'))): y = 1.80 - i * .092; a.text(p, x, y, .075, c, 'BarlowCondensed-600', 'lm'); a.text(q, x + .84, y, .075, c, 'BarlowCondensed-600', 'rm')
    emblem(a, kind, .62, 1.98, .22, c); a.rect(.42, .55, .66, .72, '#e9c22b', .01); a.text('DİKKAT', .54, .66, .05, '#222222', 'BarlowCondensed-700'); a.text('EL SIKIŞIR', .54, .60, .04, '#222222', 'BarlowCondensed-600'); a.rect(1.55, .52, 1.80, .70, '#e8e6df', .01); a.rect(1.57, .60, 1.78, .68, '#2f6fae'); a.text(extra or 'SEFER 07', 1.675, .56, .045, '#333333', 'BarlowCondensed-600')
    return a.lin()


# ==================================================================================================== shapes used by several models
def corr(b, x0, x1, y, z0, z1, m, pitch=.278, flat=.072, inner=.070, d=.036, margin=.0):
    """Trapezoidal steel sheet between x0 and x1, facing the street; outer flats lie in the plane y, inner ones d behind it."""
    n = int((x1 - x0 - 2 * margin - flat) / pitch); sl = (pitch - flat - inner) / 2; w = n * pitch + flat; a = (x0 + x1 - w) / 2; p = [(x0, y)] if a > x0 + 1e-6 else []
    for i in range(n): c = a + i * pitch; p += [(c, y), (c + flat, y), (c + flat + sl, y + d), (c + flat + sl + inner, y + d)]
    p += [(a + w - flat, y), (a + w, y)] + ([(x1, y)] if a + w < x1 - 1e-6 else []); p = [q for i, q in enumerate(p) if i == 0 or abs(q[0] - p[i - 1][0]) > 1e-6]; o = []
    for i, q in enumerate(p):                                                 # one long flat instead of several short ones
        if 0 < i < len(p) - 1 and p[i - 1][1] == q[1] == p[i + 1][1]: continue
        o.append(q)
    for (xa, ya), (xb, yb) in zip(o, o[1:]): b.quad((xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1), m, .5)


def plate(b, pts, y0, y1, t, m, edge=None, under=None, front=True):
    """Bent sheet along the polyline pts (x, z) from left to right (its upper side), from y0 to y1, t thick. uv = metres along the sheet, y."""
    e = edge or m; n = [(-(q[1] - p[1]), q[0] - p[0]) for p, q in zip(pts, pts[1:])]; n = [(a / math.hypot(a, c), c / math.hypot(a, c)) for a, c in n]; low = []; sid = b._sid(); run = [0.0]
    for p, q in zip(pts, pts[1:]): run.append(run[-1] + math.hypot(q[0] - p[0], q[1] - p[1]))
    for i, p in enumerate(pts): u = n[max(0, i - 1)]; v = n[min(i, len(n) - 1)]; k = 1 + u[0] * v[0] + u[1] * v[1]; low.append((p[0] - t * (u[0] + v[0]) / k, p[1] - t * (u[1] + v[1]) / k))
    for i in range(len(pts) - 1):
        (xa, za), (xb, zb) = pts[i], pts[i + 1]; (ua, wa), (ub, wb) = low[i], low[i + 1]; b.face([(xa, y0, za), (xb, y0, zb), (xb, y1, zb), (xa, y1, za)], m, [(run[i], y0), (run[i + 1], y0), (run[i + 1], y1), (run[i], y1)], .5, False, sid)
        if front: b.quad((ua, y0, wa), (ub, y0, wb), (xb, y0, zb), (xa, y0, za), e, .5)
        b.quad((ub, y1, wb), (ua, y1, wa), (xa, y1, za), (xb, y1, zb), e, .5); b.quad((ua, y1, wa), (ub, y1, wb), (ub, y0, wb), (ua, y0, wa), under or e, .5)
    p, l = pts[0], low[0]; b.quad((l[0], y1, l[1]), (l[0], y0, l[1]), (p[0], y0, p[1]), (p[0], y1, p[1]), e, .5); p, l = pts[-1], low[-1]; b.quad((l[0], y0, l[1]), (l[0], y1, l[1]), (p[0], y1, p[1]), (p[0], y0, p[1]), e, .5); return low


def beam(b, p, q, w, h, m, up=(0, 0, 1), caps=True):
    """Straight bar of the section w × h between two points (h along `up`)."""
    p, q = np.array(p, float), np.array(q, float); t = q - p; L = np.linalg.norm(t); t /= L; u = np.array(up, float); s = np.cross(t, u)
    if np.linalg.norm(s) < 1e-3: s = np.cross(t, (1.0, 0, 0))
    s /= np.linalg.norm(s); u = np.cross(s, t); k = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]; A = [p + s * a + u * c for a, c in k]; D = [q + s * a + u * c for a, c in k]
    for i in range(4): j = (i + 1) % 4; b.quad(A[j], A[i], D[i], D[j], m)
    if caps: b.quad(A[0], A[1], A[2], A[3], m); b.quad(D[3], D[2], D[1], D[0], m)


def ibeam(b, p, q, h, w, m, up=(0, 0, 1), tf=.014, tw=.010):
    """Rolled steel beam (H section) between two points."""
    p, q = np.array(p, float), np.array(q, float); u = np.array(up, float); beam(b, p + u * (h / 2 - tf / 2), q + u * (h / 2 - tf / 2), w, tf, m, up); beam(b, p - u * (h / 2 - tf / 2), q - u * (h / 2 - tf / 2), w, tf, m, up); beam(b, p, q, tw, h - 2 * tf, m, up, False)


def bolts(b, pts, m, r=.016, t=.012, axis='y'):
    for p in pts:
        with b.at(*p, rx=90 if axis == 'y' else 0, ry=0): b.lathe([(r, 0), (r, t), (0, t)], m, 6)


def rail(b, x0, x1, y, z, m, h=1.05, step_=1.4, r=.022, toe=True, ends=(True, True), mid=2):
    """Safety railing along x with posts, hand rail and knee rails."""
    n = max(1, round((x1 - x0) / step_))
    for i in range(n + 1): x = x0 + (x1 - x0) * i / n; b.tube([(x, y, z), (x, y, z + h)], r, m, 5)
    for k in range(mid + 1): zz = z + h * (1 - k / (mid + 1)) if k else z + h; b.tube([(x0, y, zz), (x1, y, zz)], r if not k else r * .75, m, 6 if not k else 5, caps=True)
    if toe: b.box(x0, x1, y - .008, y + .004, z, z + .10, m, 'u')


def ladder(b, x, y, z0, z1, m, w=.42, cage=False, off=.12, dx=0.0):
    """Vertical ladder on a wall that faces the street (plane y)."""
    for s in (-1, 1):
        b.tube([(x + s * w / 2, y - off, z0), (x + s * w / 2 + dx, y - off, z1)], .022, m, 5)
        for z in np.arange(z0 + .4, z1, 1.6): b.tube([(x + s * w / 2, y - off, z), (x + s * w / 2, y + .02, z)], .016, m, 4)
    for z in np.arange(z0 + .15, z1 - .05, .29): b.tube([(x - w / 2, y - off, z), (x + w / 2, y - off, z)], .013, m, 4)


def ringof(b, x, y, z, R, r, m, n=14, k=7, rx=0.0, rot=0.0, squash=1.0):
    """Torus, axis along z before tilting."""
    with b.at(x, y, z, rot=rot, rx=rx): b.tube([(R * math.cos(t), R * math.sin(t) * squash, 0) for t in np.arange(n) * 2 * math.pi / n], r, m, k, closed=True)


def treadrubber():
    """Running surface of a tyre: two rows of blocks per facet of the lathe (uv 0..1 per facet)."""
    A, B2 = C('#35332f'), C('#1a1918')
    def f(q): u, v = q.uv[:, 0], q.uv[:, 1]; w = u * 2 + .5 * np.abs(v - .5); g = np.maximum(step(np.abs(w % 1 - .5), .36, .42), step(np.abs(np.abs(v - .5) - .18), .045, .025)); n = q.fbm(9, 4, .6, 3); return dict(c=sc(mix(sc(A, .75 + .5 * n), B2, g * .85), 1 + .3 * q.edge), h=-.014 * g, paint=0.0, rough=.85)
    return once('treadrubber', lambda: Mat('l_treadrubber', f, avg='#2f2e2d', rough=.85))


def tyre(b, x, y, z, R, w, m, rx=90, rot=0, n=16, hub=None, inner=None, plain=False):
    """Tyre with rounded shoulders, axis along its local z (rx=90: rolls along x). plain: cheap one behind others."""
    q = inner or R * .56
    with b.at(x, y, z, rot=rot, rx=rx):
        if plain: b.lathe([(R * .86, -w * .5), (R, -w * .32), (R, w * .32), (R * .86, w * .5), (q, w * .34), (0, w * .25)], m, n); return
        b.lathe([(q, -w * .34), (R * .80, -w * .5), (R * .93, -w * .46)], m, n); b.lathe([(R * .93, -w * .46), (R, -w * .32), (R, w * .32), (R * .93, w * .46)], treadrubber(), n); b.lathe([(R * .93, w * .46), (R * .80, w * .5), (q, w * .34)], m, n)
        if hub: b.lathe([(q, w * .34), (q * .96, w * .10), (q * .50, w * .06), (q * .46, w * .22), (q * .22, w * .24), (0, w * .24)], hub, n)
        else: b.lathe([(q, w * .34), (q * .98, 0), (q, -w * .34)], M.black, n)


def tyreback(b, x, y, z, R, w, m, hub, n=12, inner=None):
    """Closes the far side of a plain tyre (rx = 90): rim with hub, flank of the rubber."""
    q = inner or R * .56
    with own(b, 82), b.at(x, y, z, rx=90): b.lathe([(0, -w * .30), (q * .42, -w * .30), (q * .48, -w * .12), (q, -w * .34)], hub, n); b.lathe([(q, -w * .34), (R * .80, -w * .5), (R * .86, -w * .5)], m, n)


# ==================================================================================================== containers
HW, CH, C20, C40 = 1.22, 2.59, 6.06, 12.19                              # half width, height, lengths


class Box:
    """The materials of one container."""
    def __init__(k, n, L, seed, name, kind, code, size='22G1', style=0, rust=.4, dents=None, patch=(), graffiti=None, color=WHITE, org=0.0):
        r = np.random.default_rng(seed); hl = L / 2; marks = [(side_art(L, name, kind, code, size, style), 'f', -hl, hl, 0, CH)] + list(graffiti or [])
        drops = [(x, CH - .06, .35 + .9 * r.random(), .018 + .03 * r.random(), .5 + .5 * r.random()) for x in r.uniform(-hl + .2, hl - .2, int(L * 2.2))] + [(x, z, .25 + .6 * r.random(), .012 + .018 * r.random(), .6 + .4 * r.random()) for x, z in zip(r.uniform(-hl + .2, hl - .2, int(L * 2)), r.uniform(.5, 2.3, int(L * 2)))] + [(s * (hl - .09), CH - .10, 1.1, .05, .8) for s in (-1, 1)]
        dents = dents or [(r.uniform(-hl + .5, hl - .5), r.uniform(.4, 2.0), r.uniform(.12, .34), r.uniform(.10, .40), r.uniform(.02, .07)) for _ in range(int(L * .9))]
        k.side = paint(n + 's', color, rust, seed, 1.0, marks, dents, drops, 'f', patch=patch, groove=(-HW + .012, .036), org=org); ed = [(x, CH - .16, .3 + 1.2 * r.random(), .02 + .03 * r.random(), .5 + .5 * r.random()) for x in r.uniform(-1.1, 1.1, 14)] + [(x, z, .3 + .4 * r.random(), .02, .8) for x in (-.88, -.32, .30, .88) for z in (2.42, .62)]
        k.door = paint(n + 'd', color, rust, seed + 1, 1.0, [(door_art(code, size, kind), 'l', -HW, HW, 0, CH)], [(-.6, .8, .25, .2, .02), (.7, 1.1, .3, .25, .02)], ed, 'l'); k.end = paint(n + 'e', color, rust, seed + 2, 1.0, (), [(-.4, 1.2, .3, .4, .04), (.5, .7, .4, .3, .03)], ed[:10], 'r'); k.p = paint(n + 'p', color, rust * 1.15, seed + 3, 1.0, side='u'); k.roof = roofsheet(n + 'r', color, L, seed, rust * .9, org=org); k.cast = casting(n + 'c', color, 1.0, seed); k.L = L
        # the long side at the back and the underside
        q = np.random.default_rng(seed + 900); pk = Art(L, .2, 90); [pk.rect(hl + x, .045, hl + x + .36, .158, '#17181a', .01) for x in (-1.205, .845)]
        k.back = paint(n + 'b', color, rust, seed + 5, 1.0, [(side_art(L, name, kind, code, size, style), 'b', -hl, hl, 0, CH), (pk.lin(), 'b', -hl, hl, 0, .2)], [(q.uniform(-hl + .5, hl - .5), q.uniform(.4, 2.0), q.uniform(.12, .34), q.uniform(.10, .40), q.uniform(.02, .06)) for _ in range(int(L * .7))], [(x, CH - .06, .35 + .9 * q.random(), .018 + .03 * q.random(), .5 + .5 * q.random()) for x in q.uniform(-hl + .2, hl - .2, int(L * 2))], 'b', groove=(HW - .012, -.036), org=-org)
        k.under = clad(paint(n + 'u', '#6a5647', 1.5, seed + 6, 0, side='u', age=.9, low=0), n + 'u2', .30, .08, 'x')


def door_leaf(b, x0, x1, k, hinge, z0=.17, z1=2.42, gear=True, inside=False):
    """One door leaf seen from outside (plane y = 0, street side out). hinge: 0 left, 1 right."""
    p = k.door; f = .075; b.box(x0, x0 + f, 0, .05, z0, z1, p, 'b'); b.box(x1 - f, x1, 0, .05, z0, z1, p, 'b'); b.box(x0 + f, x1 - f, 0, .05, z1 - .09, z1, p, 'blr'); b.box(x0 + f, x1 - f, 0, .05, z0, z0 + .12, p, 'blr'); a, c = x0 + f, x1 - f; w = c - a; q = [(a, .016), (a + .06, .016), (a + .10, .044), (a + w * .40, .044), (a + w * .40 + .04, .016), (c - w * .40 - .04, .016), (c - w * .40, .044), (c - .10, .044), (c - .06, .016), (c, .016)]
    for (xa, ya), (xb, yb) in zip(q, q[1:]): b.quad((xa, ya, z0 + .12), (xb, yb, z0 + .12), (xb, yb, z1 - .09), (xa, ya, z1 - .09), p, .5)
    hx = x0 if not hinge else x1
    for z in (.34, 1.0, 1.62, 2.24): b.box(hx - .045, hx + .055, -.012, .02, z - .05, z + .05, p, 'b'); b.tube([(hx, -.018, z - .06), (hx, -.018, z + .06)], .013, M.gal, 6, caps=True)
    if gear:
        for i, t in enumerate((.24, .74)):
            x = x0 + (x1 - x0) * t; b.tube([(x, -.034, .085), (x, -.034, CH - .085)], .017, M.gal, 7)
            for z in (.115, CH - .125): b.bevbox(x - .034, x + .034, -.05, .0, z - .03, z + .04, M.gal, .008)
            for z in (.42, 1.45, 2.18): b.box(x - .045, x + .045, -.028, .0, z - .022, z + .022, p, 'b'); b.box(x - .022, x + .022, -.056, -.02, z - .028, z + .028, M.gal, 'b')
            zh = 1.02 + .10 * i; d = 1 if (i == 0) else -1; b.box(min(x, x + d * .40), max(x, x + d * .40), -.052, -.040, zh - .018, zh + .018, M.gal); b.box(x - .03, x + .03, -.058, -.012, zh - .045, zh + .045, M.gal, 'b'); hx2 = x + d * .33; b.box(hx2 - .05, hx2 + .05, -.036, .0, zh - .05, zh + .035, p, 'b')


def door_end(b, k, leaves=True):
    """Frame, two leaves, gaskets, hinges, locking bars. Local axes: x from the back (0) to the street (2.44), outside y < 0."""
    p = k.door; W = 2 * HW; b.bevbox(.004, .112, .004, .20, .118, CH - .118, p, .012, 'b'); b.bevbox(W - .112, W - .004, .004, .20, .118, CH - .118, p, .012, 'b'); b.box(.162, W - .162, .004, .16, .01, .155, p, 'b'); b.box(.162, W - .162, .004, .30, CH - .150, CH - .0, p, 'bt')
    if leaves:
        b.quad((.112, .135, .155), (W - .112, .135, .155), (W - .112, .135, CH - .15), (.112, .135, CH - .15), M.black)
        with b.at(y=.062): door_leaf(b, .124, W / 2 - .006, k, 0); door_leaf(b, W / 2 + .006, W - .124, k, 1)


def container(b, k, L, pockets=True, front=True, left='doors'):
    """Steel box, centre at the origin, standing on z = 0. The top is flat at z = 2.59 from edge to edge."""
    h = L / 2; cx, cy, cz = .178, .162, .118; p = k.p; n0 = h - .17; y0 = -HW
    for sx in (-1, 1):
        for sy in (-1, 1):
            for z in (0, CH - cz): xa, xb = sorted((sx * h, sx * (h - cx))); ya, yb = sorted((sy * HW, sy * (HW - cy))); b.box(xa, xb, ya, yb, z, z + cz, k.cast, 'u' if z else '')
    # roof: rails, end headers and the pressed sheet, all in one plane
    for x in (-h, h - cx): b.quad((x, -HW + cy, CH), (x + cx, -HW + cy, CH), (x + cx, HW - cy, CH), (x, HW - cy, CH), k.roof, .5)
    b.quad((-h + cx, -HW, CH), (h - cx, -HW, CH), (h - cx, -HW + .06, CH), (-h + cx, -HW + .06, CH), p, .5); b.quad((-h + cx, HW - .06, CH), (h - cx, HW - .06, CH), (h - cx, HW, CH), (-h + cx, HW, CH), p, .5); b.quad((-h + cx, -HW + .06, CH), (h - cx, -HW + .06, CH), (h - cx, HW - .06, CH), (-h + cx, HW - .06, CH), k.roof, .5)
    b.r.random()                                                              # (the back was one flat sheet; its random number stays taken)
    # street side
    for s in (-1, 1): xa, xb = sorted((s * (h - .004), s * n0)); b.bevbox(xa, xb, y0 + .005, y0 + .20, cz, CH - cz, k.side if front else p, .012, 'b')
    if front:
        b.box(-h + cx, h - cx, y0 + .003, y0 + .06, CH - .062, CH, k.side, 'bt'); holes = [(-1.205, -.845, .035, .148), (.845, 1.205, .035, .148)] if pockets else []; b.wall(-h + cx, h - cx, .015, .160, y0 + .008, holes, k.side, .30, p); b.quad((-h + cx, y0 + .008, .16), (h - cx, y0 + .008, .16), (h - cx, y0 + .05, .172), (-h + cx, y0 + .05, .172), k.side)
        for hh in holes: b.quad((hh[0], y0 + .305, hh[2]), (hh[1], y0 + .305, hh[2]), (hh[1], y0 + .305, hh[3]), (hh[0], y0 + .305, hh[3]), M.dark)
        corr(b, -n0, n0, y0 + .012, .16, CH - .062, k.side)
        for x in (-h + .62, h - .62): b.bevbox(x - .10, x + .10, y0 - .001, y0 + .02, CH - .30, CH - .18, k.side, .012, 'b')                                 # ventilators
    # right end
    with b.at(x=h, y=-HW, rot=90): W = 2 * HW; b.box(.162, W - .162, .004, .10, CH - .15, CH, k.end, 'bt'); b.box(.162, W - .162, .004, .10, .012, .16, k.end, 'b'); corr(b, .10, W - .10, .008, .16, CH - .15, k.end, .25, .11, .104, .045)
    with b.at(x=-h, y=HW, rot=-90):
        if left: door_end(b, k, left == 'doors')
    with own(b, 77), b.at(rot=180):                                           # long side at the back: posts, rails, the same sheet; underside with its cross members
        for s in (-1, 1): xa, xb = sorted((s * (h - .004), s * n0)); b.box(xa, xb, y0 + .005, y0 + .20, cz, CH - cz, k.back, 'btu')
        b.box(-h + cx, h - cx, y0 + .003, y0 + .06, CH - .062, CH, k.back, 'btlr'); b.quad((-h + cx, y0 + .008, .015), (h - cx, y0 + .008, .015), (h - cx, y0 + .008, .16), (-h + cx, y0 + .008, .16), k.back); b.quad((-h + cx, y0 + .008, .16), (h - cx, y0 + .008, .16), (h - cx, y0 + .05, .172), (-h + cx, y0 + .05, .172), k.back)
        corr(b, -n0, n0, y0 + .012, .16, CH - .062, k.back); b.quad((-h + .01, -y0 - .01, .03), (h - .01, -y0 - .01, .03), (h - .01, y0 + .01, .03), (-h + .01, y0 + .01, .03), k.under)


def ride(b, top, surf, kind='ride', **kw): b.extras.update(dict(kind=kind, top=[[round(float(x), 4), round(float(z), 4)] for x, z in top], surf=surf, **kw)); return b


def container_20():
    b = B('container_20', 201); k = Box('c20', C20, 21, 'DALGA', 'dalga', 'DLĞU 418205 7', '22G1', 0, .42, patch=[(1.55, 2.2, .42, .95, None)]); container(b, k, C20); return ride(b, [(-C20 / 2, CH), (C20 / 2, CH)], 'metal')


def container_20b():
    b = B('container_20b', 202); k = Box('c2b', C20, 26, 'YUNUS', 'yunus', 'YNÜS 630771 2', '22G1', 2, .72, patch=[(-1.9, -1.15, 1.0, 1.75, None), (.4, .9, .3, .75, '#8f3a22')]); container(b, k, C20); return ride(b, [(-C20 / 2, CH), (C20 / 2, CH)], 'metal')


def container_40():
    b = B('container_40', 203); k = Box('c40', C40, 23, 'YAKAMOZ', 'yakamoz', 'YKMÜ 730914 2', '42G1', 1, .36, patch=[(3.6, 4.35, .3, .9, None)]); container(b, k, C40, False); return ride(b, [(-C40 / 2, CH), (C40 / 2, CH)], 'metal')


# ---------------------------------------------------------------------------------------------------- goods
_art = {}
def once(key, f):
    """Pictures are drawn once and reused."""
    if key not in _art: _art[key] = f()
    return _art[key]


def carton_art(kind):
    a = Art(.6, .45, 420, '#b88c5e'); d = '#5d3d22'; r = np.random.default_rng(len(kind) * 7)
    for _ in range(26): y = r.uniform(0, .45); a.line([(0, y), (.6, y)], .0012, '#ad8154')
    a.rect(.268, 0, .332, .45, '#c9a677'); a.line([(.3, 0), (.3, .45)], .003, '#8d6841')
    for i in range(3): x = .455 + i * .048; a.poly([(x, .055), (x + .034, .055), (x + .034, .075), (x, .075)], d); a.poly([(x + .017, .115), (x + .036, .085), (x - .002, .085)], d)
    a.text(kind, .045, .35, .075, d, 'BarlowCondensed-700', 'lm', max_width=.21); a.text('KIRILACAK EŞYA', .045, .285, .028, d, 'BarlowCondensed-600', 'lm'); a.rect(.40, .28, .55, .39, '#e9e6dc'); a.rect(.41, .35, .54, .378, '#333333')
    for i in range(24): x = .412 + i * .0052; a.rect(x, .292, x + r.uniform(.0012, .0036), .34, '#333333')
    if kind == 'BİSİKLET': [a.ring(x, .10, .045, .007, d) for x in (.09, .20)]; a.line([(.09, .10), (.12, .155), (.175, .155), (.145, .10), (.09, .10)], .006, d); a.line([(.145, .10), (.12, .155)], .006, d); a.line([(.20, .10), (.17, .17), (.185, .175)], .006, d); a.line([(.118, .155), (.112, .172)], .006, d); a.line([(.10, .173), (.125, .173)], .007, d)
    return a.lin()


def m_carton(kind): return once('m' + kind, lambda: S.printed('l_carton_' + str(sum(map(ord, kind))), carton_art(kind), .25, .85))


def cartons(b, x, y, z, nx, ny, nz, w=.40, d=.40, h=.32, kinds=('FINDIK', 'ÇAY', 'BİSİKLET'), missing=0.0, r=None):
    """Boxes on a pallet, never quite in line."""
    r = r or b.r; m = m_carton(kinds[int(r.integers(len(kinds)))])
    for k in range(nz):
        for i in range(nx):
            for j in range(ny):
                if k == nz - 1 and r.random() < missing: continue
                g = .006 + .012 * r.random(); ox, oy = r.uniform(-.008, .008, 2)
                with b.at(x + (i + .5) * w + ox, y + (j + .5) * d + oy, z + k * h, rot=r.uniform(-2.5, 2.5)): b.box(-w / 2 + g / 2, w / 2 - g / 2, -d / 2 + g / 2, d / 2 - g / 2, .002, h - .004, m, 'u')


def pallet(b, x, y, z=0.0, L=1.2, D=.8, rot=0, m=None, detail=True):
    """Wooden pallet, 0.144 high, centre at (x, y)."""
    m = m or M.pine; mv = M.pine_v
    with b.at(x, y, z, rot=rot):
        for i, (w, c) in enumerate(((.145, -.3275), (.10, -.17), (.145, 0), (.10, .17), (.145, .3275))): e = c / .8 * D; b.box(-L / 2, L / 2, e - w / 2, e + w / 2, .122, .144, m)
        for cx in (-.5275, 0, .5275): e = cx / 1.2 * L; b.box(e - .0725, e + .0725, -D / 2, D / 2, .100, .122, mv)
        for cy in (-.3275, 0, .3275):
            for cx in (-.5275, 0, .5275): ex, ey = cx / 1.2 * L, cy / .8 * D; b.box(ex - .0725, ex + .0725, ey - .05, ey + .05, .022, .100, mv, 'tu')
            b.box(-L / 2, L / 2, cy / .8 * D - .05, cy / .8 * D + .05, 0, .022, m)
        with own(b, 101):
            e = [(c / .8 * D - w / 2, c / .8 * D + w / 2) for w, c in ((.145, -.3275), (.10, -.17), (.145, 0), (.10, .17), (.145, .3275))]
            for cx in (-.5275, 0, .5275): x_ = cx / 1.2 * L; [b.quad((x_ - .0725, p[1], .1225), (x_ + .0725, p[1], .1225), (x_ + .0725, q[0], .1225), (x_ - .0725, q[0], .1225), mv, .5) for p, q in zip(e, e[1:])]


def drum_mat(name, color, rust=.6, seed=0, text=None):
    """Steel drum: coloured paint, worn ribs."""
    return paint(name, color, rust, seed, 0, side='u', gloss=.42, age=.7, low=.12)


def drum(b, x, y, z, m, R=.29, H=.88, n=14, lid=None, rot=0, rx=0):
    with b.at(x, y, z, rot=rot, rx=rx):
        b.lathe([(R - .004, 0), (R + .006, .012), (R, .025), (R, .28), (R + .014, .295), (R, .31), (R, .57), (R + .014, .585), (R, .60), (R, H - .03), (R + .008, H - .015), (R + .002, H), (R - .012, H - .004), (R - .014, H - .022)], m, n); b.lathe([(R - .014, H - .022), (0, H - .022)], lid or m, n); b.lathe([(.034, 0), (.034, .012), (0, .012)], M.steel, 6, R * .62, 0, H - .022); b.lathe([(.018, 0), (.018, .010), (0, .010)], M.steel, 6, -R * .66, 0, H - .022)


def sack(b, x, y, z, w, d, h, m, rot=0, seed=0):
    """Filled bag lying flat: a cushion with drooping ends."""
    r = np.random.default_rng(seed); a = r.uniform(0, 6, 3); f = lambda u, v, t: h * .5 * max(0, (1 - abs(2 * u - 1) ** 3.2) * (1 - abs(2 * v - 1) ** 2.6)) ** .5 * (1 + .10 * math.sin(u * 7 + a[0]) * math.sin(v * 6 + a[1]))
    with b.at(x, y, z, rot=rot): b.sheet(lambda u, v: ((u - .5) * w, (v - .5) * d, h * .5 + f(u, v, 1)), 7, 5, m); b.box(-w * .46, w * .46, -d * .44, d * .44, .004, h * .52, m, 'tu')


def crate(b, x, y, z, w, d, h, text=None, rot=0, m=None):
    """Wooden shipping crate with frame boards and a stencilled mark."""
    m = m or M.pine; t = .024; fw = .085
    with b.at(x, y, z, rot=rot):
        st = None if not text else once('st' + text, lambda: _stencil(text)); b.box(-w / 2 + t, w / 2 - t, -d / 2 + t, d / 2 - t, .0, h - t, m if not st else st, 'tu'); b.box(-w / 2 + t, w / 2 - t, -d / 2 + t, d / 2 - t, h - t, h - t * .5, M.pine_v, 'u')
        for x0, x1 in ((-w / 2, -w / 2 + fw), (w / 2 - fw, w / 2)): b.box(x0, x1, -d / 2, -d / 2 + t, 0, h, M.pine_v, 'b'); b.box(-w / 2 if x0 < 0 else w / 2 - t, -w / 2 + t if x0 < 0 else w / 2, -d / 2 + t, d / 2, 0, fw, m); b.box(-w / 2 if x0 < 0 else w / 2 - t, -w / 2 + t if x0 < 0 else w / 2, -d / 2 + t, d / 2, h - fw, h, m)
        for z0 in (0, h - fw): b.box(-w / 2 + fw, w / 2 - fw, -d / 2, -d / 2 + t, z0, z0 + fw, m, 'b')
        with own(b, 93): b.quad((w / 2, -d / 2 + t, h - fw), (-w / 2, -d / 2 + t, h - fw), (-w / 2, -d / 2 + t, h), (w / 2, -d / 2 + t, h), M.pine_v); [b.quad((x + t, -d / 2 + t, 0), (x, -d / 2 + t, 0), (x, -d / 2 + t, h - fw), (x + t, -d / 2 + t, h - fw), M.pine_v) for x in (-w / 2, w / 2 - t)]
        beam(b, (-w / 2 + t * .5, d / 2 - fw, fw), (-w / 2 + t * .5, -d / 2 + t, h - fw), fw * .8, t * .9, M.pine, (-1, 0, 0), False); L = math.hypot(w - 2 * fw, h - 2 * fw); beam(b, (-w / 2 + fw, -d / 2 + t * .5, fw), (w / 2 - fw, -d / 2 + t * .5, h - fw), fw * .8, t * .9, M.pine, (0, -1, 0), False)


def _stencil(text):
    a = Art(1.0, .7, 300); a.text(text, .5, .46, .20, '#2f2a26', 'BarlowCondensed-700', max_width=.8); a.text('DİK TUTUNUZ', .5, .28, .085, '#2f2a26', 'BarlowCondensed-600')
    for x in (.16, .84): a.poly([(x - .035, .20), (x + .035, .20), (x + .035, .30), (x + .07, .30), (x, .40), (x - .07, .30), (x - .035, .30)], '#2f2a26')
    im = a.lin(); w = fine(S.wood('x', '#b8946a', 'u', .14, .3, len(text), gap=.012, vary=.4))
    def f(q): r = w.f(q); t = sample(im, q.uv[:, 0], q.uv[:, 1], False, 2); k = t[:, 3] * (np.minimum(q.NG[:, 0], q.NG[:, 1]) < -.5) * .85; r['c'] = mix(r['c'], t[:, :3], k); return r
    return Mat('l_stencil_' + str(sum(map(ord, text))), f, w.avg, .8)


def container_open():
    """Side-door container: four leaves swung out, pallets, drums, crates and sacks inside."""
    b = B('container_open', 204); k = Box('cop', C20, 29, 'KIRLANGIÇ', 'kirlangic', 'KRÇÜ 552087 4', '22G1', 2, .5); h = C20 / 2; container(b, k, C20, front=False); p = k.p; y0 = -HW; r = b.r; inn = paint('cop_in', '#cfcabd', .5, 30, .55, side='u', age=.7); fl = S.wood('cop_fl', '#6f5539', 'u', .14, .75, 31, vary=.35)
    b.box(-h + .178, h - .178, y0 + .003, y0 + .07, CH - .095, CH, p, 't'); holes = [(-1.205, -.845, .035, .148), (.845, 1.205, .035, .148)]; b.wall(-h + .178, h - .178, .015, .165, y0 + .006, holes, p, .30)
    for hh in holes: b.quad((hh[0], y0 + .305, hh[2]), (hh[1], y0 + .305, hh[2]), (hh[1], y0 + .305, hh[3]), (hh[0], y0 + .305, hh[3]), M.dark)
    b.quad((-h + .1, y0 + .006, .165), (h - .1, y0 + .006, .165), (h - .1, HW - .06, .165), (-h + .1, HW - .06, .165), fl, .5); b.quad((-h + .1, HW - .06, CH - .05), (h - .1, HW - .06, CH - .05), (h - .1, y0, CH - .05), (-h + .1, y0, CH - .05), inn, .5); corr(b, -h + .12, h - .12, HW - .10, .165, CH - .05, inn, .556, .22, .20, .036)
    with b.at(x=-h + .185, y=y0 + .05, rot=90): b.quad((0, 0, .165), (2.36, 0, .165), (2.36, 0, CH - .05), (0, 0, CH - .05), inn)
    with b.at(x=h - .185, y=HW, rot=-90): b.quad((.06, 0, .165), (2.36, 0, .165), (2.36, 0, CH - .05), (.06, 0, CH - .05), inn)
    for s in (-1, 1):                                                         # leaves: the outer pair stands out towards the camera, folded once
        for i, (off, a) in enumerate(((0, 97 if s < 0 else 84), (.075, 101 if s < 0 else 80))):
            with b.at(x=s * (h - .175 - off), y=y0 - .012, rot=-a if s < 0 else a): sd = 1 if s < 0 else -1; x0, x1 = sorted((0, sd * 1.36)); z0, z1 = .19, 2.46; b.box(x0, x1, -.02, .02, z0, z1, p, 'fb'); f = .07; [b.box(u0, u1, -.024, .024, z0 + .01, z1 - .01, p) for u0, u1 in ((x0, x0 + f), (x1 - f, x1))]; [b.box(x0 + f, x1 - f, -.024, .024, v0, v1, p) for v0, v1 in ((z0 + .01, z0 + .1), (z1 - .1, z1 - .01))]; corr(b, x0 + f, x1 - f, -.012, z0 + .1, z1 - .1, p, .30, .10, .10, .020); b.quad((x1 - f, .016, z0 + .1), (x0 + f, .016, z0 + .1), (x0 + f, .016, z1 - .1), (x1 - f, .016, z1 - .1), inn, .5); xr = x0 + .93 if sd > 0 else x1 - .93; [b.tube([(xr, yy, z0 - .02), (xr, yy, z1 + .03)], .017, M.gal, 6) for yy in (-.05,)]; b.box(xr - .22, xr + .02, -.066, -.054, 1.08, 1.115, M.gal)
    z = .165                                                                  # load
    pallet(b, -2.18, .35, z, 1.2, 1.0); cartons(b, -2.76, -.13, z + .144, 3, 2, 4, .39, .46, .30, ('FINDIK',), .3); pallet(b, -.86, .42, z, 1.15, 1.0); cartons(b, -1.36, -.05, z + .144, 2, 2, 3, .50, .46, .36, ('BİSİKLET',), .2); crate(b, -1.0, -.62, z, .95, .62, .60, 'POMPA', 4)
    db = drum_mat('l_drum_b', '#2f68a8', .7, 41); dr = drum_mat('l_drum_r', '#b9402f', .7, 42)
    for i, (x, y, m) in enumerate(((.15, .55, db), (.78, .62, db), (.42, .05, dr), (1.02, .08, db))): drum(b, x, y, z, m, rot=40 * i)
    ju = S.cloth('l_jute', '#b59566', '#8d6f47', 'plain', soft=.05); jw = S.cloth('l_jutew', '#d8cdb4', '#8d6f47', 'plain', soft=.05); pallet(b, 2.15, .35, z, 1.2, 1.1)
    for lay in range(5):
        for j in range(2): sack(b, 2.15 + r.uniform(-.03, .03), .05 + .54 * j + r.uniform(-.03, .03), z + .144 + lay * .155, 1.12 - .04 * lay, .60, .20, (ju, jw)[(lay + j) % 2], r.uniform(-4, 4), lay * 2 + j)
    crate(b, 2.1, -.72, z, .74, .56, .46, 'ÇAPA', -5); tyre(b, 1.28, -.78, z + .27, .27, .17, M.rubber, rx=62, rot=8, n=12)
    return ride(b, [(-h, CH), (h, CH)], 'metal')


# ==================================================================================================== steel ramp, tread plate
def tread(name, color='#70767a', rust=.5, seed=0, tint=0.0, pitch=.062, polish=1.0, w=1.2, line=0.0):
    """Tread plate: raised lens pattern, polished where the tyres run (around y = line), rusty towards the borders (w = half width)."""
    base = C(color)

    def f(q):
        s = seed * 13 + 1; x, y = q.x, q.y; i, j = np.floor(x / pitch), np.floor(y / pitch); fx, fy = (x / pitch - i - .5) * pitch, (y / pitch - j - .5) * pitch; sg = np.where((i + j) % 2 == 0, 1.0, -1.0); a = (fx * sg + fy) * .7071; b_ = (fy - fx * sg) * .7071; lens = step((a / .036) ** 2 + (b_ / .0105) ** 2, 1.0, .35) * (np.abs(q.NG[:, 2]) > .3); fi = q.fbm(60, 2, .5, s); mid = q.fbm(3.3, 4, .6, s + 1); big = q.fbm(.7, 3, .6, s + 2); wn = np.exp(-((y - line) / .5) ** 2) * polish * step(q.fbm((.7, 5, 5), 3, .6, s + 8), .25, .6)
        c = sc(mix(base * .70, base * 1.08, step(big, .3, .7)), .80 + .40 * mid); c = mix(c, C('#7a5c42') * .9, .34 * step(mid * .5 + big * .5, .46, .66) * (1 - wn)); c = mix(c, C('#a9adb0'), np.clip(lens * (.30 + .55 * wn) + .30 * wn, 0, .8)); h = lens * .0028 + fi * .0002; edge = step(np.abs(y - line), w * .62, w * 1.02); c, h, ru = rusty(q, field(q, s + 3) + q.edge * .06 + .06 * edge + (big - .5) * .18 - .07 * wn - lens * .02 - .042, c, h, rust, fi, .8); ty = tyremarks(q, s); c = sc(c, 1 - .5 * ty); return dict(c=c, h=h, paint=tint * (1 - ru), rough=mix(np.full(q.n, .50, np.float32), .95, np.clip(ru + .5 * (1 - wn), 0, 1)))
    return Mat(name, f, avg=base * .8, rough=.5, spec=.6)


def arc(R, a0, a1, n, x=0.0, z=0.0):
    """Points of a transition with radius R between two slopes (degrees), starting at (x, z)."""
    t = np.radians(np.linspace(a0, a1, n + 1)); return [(x + R * (math.sin(q) - math.sin(t[0])), z + R * (math.cos(t[0]) - math.cos(q))) for q in t]


def hazard(name, a='#e8b21c', c='#232323', w=.16, seed=0, slope=1.0):
    """Yellow and black warning stripes on painted steel."""
    pa = paint(name + '_p', a, .55, seed, 0, side='u', age=.6); C2 = C(c)
    def f(q): r = pa.f(q); k = step(np.abs(((q.u + q.v * slope) / (2 * w)) % 1 - .5) * 2 * w, w * .5 + .004, w * .5 - .004); r['c'] = mix(r['c'], sc(C2, .8 + .5 * q.fbm(9, 3, .6, seed)), k * (r['rough'] < .8)); return r
    return Mat(name, f, avg=(C(a) + C2) / 2, rough=.5)


def container_ramp():
    """20 ft box with a welded steel ramp up its left side: transition, 28° slope, then the roof."""
    b = B('container_ramp', 205); pts = arc(4.0, 0, 28, 5); e = pts[-1]; run = (CH - e[1]) / math.tan(math.radians(28)); pts = pts + [(e[0] + run * t, e[1] + (CH - e[1]) * t) for t in (.5, 1)]; Lr = pts[-1][0]; tot = Lr + C20; x0 = -tot / 2; pts = [(x + x0, z) for x, z in pts]; xc = x0 + Lr + C20 / 2; gm = _tag('DİK İNİŞ', 'ramp')
    k = Box('crp', C20, 33, 'LODOS', 'marti', 'MRTİ 296631 8', '22G1', 2, .5, graffiti=[(gm, 'f', -2.1, 2.0, .42, 1.62, 2.0)], org=xc)
    with b.at(x=xc): container(b, k, C20)
    top = tread('crp_t', seed=5); st = paint('crp_s', '#4f5b63', .9, 34, 0, side='u', age=.7); hz = hazard('crp_h', seed=35); y0, y1 = -1.22, 1.22; xe = pts[-1][0]; plate(b, pts, y0, y1, .012, top, st)
    zt = lambda x: float(np.interp(x, [q[0] for q in pts], [q[1] for q in pts]))
    for y in (y0, y1 - .06, -.03):                                            # stringers under the plate
        for (xa, za), (xb, zb) in zip(pts, pts[1:]):
            h0, h1 = min(.20, za - .004), min(.20, zb - .004)
            if h1 > .01: b.face([(xa, y, za - .012 - h0), (xb, y, zb - .012 - h1), (xb, y, zb - .010), (xa, y, za - .010)], hz if y == y0 else st, None, .5); b.quad((xb, y, zb - .012 - h1), (xa, y, za - .012 - h0), (xa, y + .06, za - .012 - h0), (xb, y + .06, zb - .012 - h1), st)
    for (xa, za), (xb, zb) in zip(pts, pts[1:]):                              # … and the rear one from behind
        h0, h1 = min(.20, za - .004), min(.20, zb - .004)
        if h1 > .01: b.quad((xb, y1, zb - .012 - h1), (xa, y1, za - .012 - h0), (xa, y1, za - .010), (xb, y1, zb - .010), st, .5)
    n = 9
    for i in range(n): x = x0 + 1.5 + (Lr - 1.7) * i / (n - 1); z = zt(x) - .014; b.box(x - .035, x + .035, y0 + .06, y1 - .06, z - .10, z, st, 't')
    cols = [x0 + 2.55, x0 + 3.75, x0 + 4.95, xe - .10]
    for y in (y0 + .05, y1 - .08):
        for i, x in enumerate(cols): z = zt(x) - .20; b.box(x - .045, x + .045, y - .045, y + .045, .012, z, st, 'tu'); b.box(x - .13, x + .13, y - .11, y + .11, 0, .014, st, 'u')
        for i in range(3): xa, xb = cols[i], cols[i + 1]; za, zb = zt(xa) - .30, zt(xb) - .30; beam(b, (xa, y, .16), (xb, y, zb), .055, .055, st); beam(b, (xa, y, za), (xb, y, .16), .055, .045, st) if i else None
        beam(b, (cols[0], y, .16), (cols[-1], y, .16), .05, .05, st)
        for i in (1, 2, 3): x = cols[i]; b.prism([(x - .045, zt(x) - .46), (x - .045, zt(x) - .20 - .02), (x - .30, zt(x - .30) - .20)], y - .006, y + .006, st)
    for x in (cols[1], cols[2]): beam(b, (x, y0 + .05, .3), (x, y1 - .08, zt(x) - .3), .045, .045, st)
    for i in range(6): t = (i + .7) / 6.4; x = x0 + Lr * t; z = zt(x)
    rail(b, xe - .0, xe + C20 - .05, 1.17, CH, M.yellow, 1.0, 1.5); a = [(x, 1.17, zt(x) + 1.0) for x in (x0 + 2.2, xe)]; b.tube(a, .022, M.yellow, 6, caps=True); b.tube([(p_[0], p_[1], p_[2] - .5) for p_ in a], .017, M.yellow, 5)
    for x in np.linspace(x0 + 2.2, xe - .02, 4): b.tube([(x, 1.17, zt(x) - .05), (x, 1.17, zt(x) + 1.0)], .022, M.yellow, 5)
    pallet(b, xe - 1.0, -.25, 0, rot=8); pallet(b, xe - 1.02, -.22, .144, rot=3); drum(b, xe - 2.0, .1, 0, drum_mat('l_drum_b', '#2f68a8', .7, 41)); ringof(b, xe - 1.0, -.25, .335, .22, .035, M.rope, 12, 5)
    return ride(b, pts + [(-x0, CH)], 'metal')


def _tag(text, kind='', w=4.1, h=1.2, cols=('#ffd23c', '#ff6a3d', '#e02c78')):
    """Spray-painted lettering with outline, fill and drips (transparent around)."""
    def f():
        r = np.random.default_rng(len(text)); a = Art(w, h, 230); im = a.im; k = a.k; x = .28; sizes = []
        for i, ch in enumerate(text): sizes.append((ch, .98 + .10 * math.sin(i * 1.9), .06 * math.sin(i * 2.3), r.uniform(-7, 7)))
        tw = sum(T.width(c, round(z * k), 'BarlowCondensed-800i') if c != ' ' else .2 * k for c, z, _, _ in sizes) / k; q = min((w - min(.5, w * .16)) / tw, (h - .2) / (1.16 if set(text) & set('ÇŞĞİ') else .98))
        for lay, (grow, col) in enumerate(((.085, '#f4f1e8'), (.052, '#1d2530'), (0, None))):
            x = (w - tw * q) / 2
            for ch, z, dy, rot in sizes:
                if ch == ' ': x += .2 * q; continue
                size = round(z * q * k * .98); cw = T.width(ch, size, 'BarlowCondensed-800i') / k; g = Image.new('RGBA', (int((cw + .8) * k), int(1.5 * k)), (0, 0, 0, 0)); gc = (g.width / 2, g.height / 2)
                if col: T.write(g, ch, gc, size, col, 'BarlowCondensed-800i', stroke=round(grow * k), stroke_color=col)
                else:
                    ms = Image.new('L', g.size, 0); t = Image.new('RGBA', g.size, (0, 0, 0, 0)); T.write(t, ch, gc, size, '#ffffff', 'BarlowCondensed-800i'); ms = t.split()[3]; yy = np.linspace(0, 1, g.height)[:, None]; v = np.clip((yy - .5) * 1.5 * k / (.74 * size) + .5, 0, 1); c0, c1, c2 = (np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) for h in cols); gr = np.where(v < .5, c0 + (c1 - c0) * v * 2, c1 + (c2 - c1) * (v * 2 - 1)); arr = np.broadcast_to(gr[:, None, :], (g.height, g.width, 3)).astype(np.uint8); g = Image.fromarray(np.dstack([arr, np.asarray(ms)]), 'RGBA')
                g = g.rotate(rot, Image.BICUBIC); px, py = a.p(x + cw / 2, h / 2 + dy); ox, oy = int(px - g.width / 2), int(py - g.height / 2); im.alpha_composite(g, (max(0, ox), max(0, oy)), (max(0, -ox), max(0, -oy))); x += cw + .012
        a.d = ImageDraw.Draw(im)
        for _ in range(int(w * 2.2)): x = r.uniform(w / 2 - tw * q * .45, w / 2 + tw * q * .45); y = h / 2 - .40 * q + r.uniform(.0, .10); a.line([(x, y), (x, y - r.uniform(.04, .14))], .010, '#1d2530')
        return a.lin()
    return once('tag' + text + kind, f)


# ==================================================================================================== ramps for the freestyle yard
def ahead(im): return np.ascontiguousarray(np.rot90(im, -1))                  # picture on a riding surface: its top points along the ride (+x), as the rider behind reads it


def chevrons(c='#f4efe2', w=1.9, n=3, pitch=.62, t=.24, line=None):
    """Arrows on a take-off, pointing up in the picture."""
    def f():
        a = Art(w, n * pitch + .45, 110, ss=2)
        for i in range(n): y = .04 + i * pitch; k = line if line and i == n - 1 else c; a.poly([(.05, y), (w / 2, y + .42), (w - .05, y), (w - .05, y + t), (w / 2, y + .42 + t), (.05, y + t)], k)
        return ahead(a.lin())
    return once(f'chev{c}{w}{n}{pitch}{t}{line}', f)


def stripes(cols, w=3.6, h=.5):
    """Bands right across a ramp."""
    def f():
        a = Art(w, h, 60, ss=2); k = h / sum(q for _, q in cols); y = 0
        for c, q in cols:
            if c: a.rect(-.1, y, w + .1, y + q * k, c)
            y += q * k
        return ahead(a.lin())
    return once('stripes' + str(cols) + str(h), f)


def ply(name, color='#c79d68', seed=0, sheet=(1.22, 2.44), coat=.35, tint=0.0, marks=(), wear=1.0, x0=0.0):
    """Plywood skin of a ramp (uv = metres along the curve, y): sheets with screws and joints, scuffs and tyre marks along the line."""
    base = C(color)

    def f(q):
        s = seed * 19 + 3; u, v = q.uv[:, 0] + x0, q.uv[:, 1] + 1.25; row = np.floor(v / sheet[1]); cu = u + (row % 2) * sheet[0] * .5; i = np.floor(cu / sheet[0]); fu, fv = cu - i * sheet[0], v - row * sheet[1]; r = rand(i, row, seed=s); r2 = rand(i, row, seed=s + 1); d = np.minimum(np.minimum(fu, sheet[0] - fu), np.minimum(fv, sheet[1] - fv)); L = r * 31; F = lambda a, b_, o_, g_, k: fbm(np.column_stack([a, b_, r * 50]).astype(np.float32), 1, o_, g_, s + k); W = np.column_stack([u, v, np.zeros(q.n)]).astype(np.float32); mid = fbm(W, 3.1, 5, .62, s + 4); big = fbm(W, .6, 3, .6, s + 5)
        bow = F(u * 1.3, v * .45 + L, 2, .5, 0) * 1.1; ring = np.abs((((fu - sheet[0] * (.35 + .3 * r2)) * 7 + bow * 9) % 1) - .5) * 2; g = .55 * ring + .45 * F(u * 26, v * 1.1 + L, 3, .6, 2); fi = F(u * 62, v * 2.6 + L, 3, .7, 3); pore = step(F(u * 95, v * 7 + L, 2, .6, 6), .60, .72)      # peeled veneer: arched growth rings, fine fibres, dark pores
        c = sc(mix(base * .80, base * 1.10, step(g, .12, .85)), (.86 + .24 * r) * (.80 + .40 * fi) * (1 - .22 * pore)); c = mix(c, sat(c, .62, 1.0), .6 * step(r2, .35, .7)); h = g * .0003 + fi * .0005; c = c * mix(np.ones(3, np.float32), C('#a3978a') * 1.35, np.clip(step(mid * .55 + big * .45, .50, .74) * .45 * wear, 0, 1)); ds = np.minimum(np.hypot(np.minimum(fu, sheet[0] - fu) - .035, ((fv + .15) % .305) - .15), np.hypot(((fu + .15) % .305) - .15, np.minimum(fv, sheet[1] - fv) - .035)); scr_ = step(ds, .010, .006); c = mix(c, C('#5a5450'), scr_ * .85); c = sc(c, 1 - .20 * step(ds, .020, .010)); h = h - scr_ * .001; seam = step(d, .0055, .002); c = mix(c, C('#2b221a'), seam * .9); h = h - .003 * seam; c = sc(c, 1 - .16 * step(d, .04, .0))
        if marks: mc, ma = decals_uv(u, v - 1.25, marks); ma = ma * (1 - .75 * step(.6 * mid + .4 * fi, .56, .63)) * (.94 - .22 * pore); c = mix(c, sc(mc, .86 + .22 * fi), ma)
        t = tyre_uv(u, v - 1.25, s) * wear; c = sc(c, 1 - .56 * t); sk = step(fbm(np.column_stack([u * .8, v * 40, r]).astype(np.float32), 1, 3, .5, s + 8), .68, .75) * step(mid, .45, .6); c = mix(c, base * 1.25, sk * .45 * wear); return dict(c=c, h=h, paint=tint, rough=mix(np.full(q.n, .55, np.float32), .85, np.clip(mid, 0, 1)))
    return Mat(name, f, avg=base * .85, rough=.6, spec=.35)


def decals_uv(u, v, marks):
    c = np.zeros((len(u), 3), np.float32); a = np.zeros(len(u), np.float32)
    for im, u0, u1, v0, v1 in marks:
        x, y = (u - u0) / (u1 - u0), (v - v0) / (v1 - v0); i = np.nonzero((x > 0) & (x < 1) & (y > 0) & (y < 1))[0]
        if len(i): t = sample(im, x[i], y[i], False, 1.8); c[i] = c[i] * (1 - t[:, 3:4]) + t[:, :3] * t[:, 3:4]; a[i] = np.maximum(a[i], t[:, 3])
    return c, a


def tyre_uv(u, v, seed=0):
    """Tyre marks in unrolled coordinates, dense around v = 0."""
    return treads(u, v, seed, 6, .95)


def edgeply(name='l_edgeply', color='#c9a06b'):
    """Cut edge and inner side of plywood: thin layers."""
    base = C(color)
    def f(q): n = q.fbm((3, 3, 3), 4, .6, 3); g = q.fbm((2.2, 40, 40), 3, .6, 4); c = sc(base, .70 + .30 * n + .22 * g); return dict(c=c, h=g * .0004, paint=0.0, rough=.8)
    return Mat(name, f, avg=base * .85, rough=.8)


M.edge = edgeply(); M.tmpl = S.wood('l_tmpl', '#b98f5c', 'u', 0, .35, 7, vary=.3)


def rib(b, y, R, H, deck, m, d=.20, t=.018, th=.04, studs=(1.15, 1.75, 2.3), girt=True, n=12):
    """One frame of a transition that rises to the right: curved template, sole plate, studs, deck beam. x = 0 at the start of the curve."""
    a1 = math.acos((R - H) / R); th_ = np.linspace(0, a1, n + 1); po = [((R + t) * math.sin(q), max(0, R - (R + t) * math.cos(q))) for q in th_]; pi = [((R + d) * math.sin(q), max(0, R - (R + d) * math.cos(q))) for q in th_]; xl = R * math.sin(a1); xe = xl + deck; x0 = math.sqrt((R + d) ** 2 - R * R); zi = lambda x: R - math.sqrt((R + d) ** 2 - x * x) if x < (R + d) * math.sin(a1) - .02 else H - t - .15
    for i in range(n):
        a, c, e, f = pi[i], pi[i + 1], po[i + 1], po[i]
        if abs(a[0] - f[0]) + abs(a[1] - f[1]) < 1e-3: continue
        b.quad((a[0], y, a[1]), (c[0], y, c[1]), (e[0], y, e[1]), (f[0], y, f[1]), M.tmpl, .4); b.quad((c[0], y + th, c[1]), (a[0], y + th, a[1]), (f[0], y + th, f[1]), (e[0], y + th, e[1]), M.tmpl, .4)
        if c[1] > .002: b.quad((c[0], y, c[1]), (a[0], y, a[1]), (a[0], y + th, a[1]), (c[0], y + th, c[1]), M.edge)
    b.box(x0 + .02, xe, y, y + .09, 0, .045, m)
    if deck > .1: b.box(xl + .045, xe, y, y + .045, H - t - .15, H - t, m, 't')
    for x in [*studs, *((xl + .03, xe - .10) if deck > .1 else ())]:
        if x < xe: b.box(x, x + .09, y + .005, y + .05, .045, zi(x + .045), M.pine_v, 'u')
    if girt and deck > .1: z = H * .47; xa = math.sqrt((R + d) ** 2 - (R - z) ** 2); b.box(xa, xe, y + .052, y + .095, z, z + .09, m); beam(b, (xl + .14, y + .075, .08), (xe - .10, y + .075, H - .22), .09, .04, m, (0, 1, 0))


def quarter(b, name, R=2.6, H=2.4, deck=1.5, y0=-1.25, y1=2.35, seed=1, marks=()):
    """Quarter pipe rising to the right, x = 0 at the start of the curve. → points of the riding line"""
    a1 = math.degrees(math.acos((R - H) / R)); P = arc(R, 0, a1, 13); xl = P[-1][0]; xe = xl + deck; skin = ply(name + '_skin', '#c39a66', seed, marks=marks); dk = ply(name + '_deck', '#b48b5b', seed + 5, x0=.4, wear=.7)
    plate(b, P, y0, y1, .018, skin, M.edge); plate(b, [(xl + .03, H), (xe, H)], y0, y1, .018, dk, M.edge)
    b.tube([(xl + .012, y0 - .03, H - .030), (xl + .012, y1 + .02, H - .030)], .0305, M.gal, 10, caps=True)
    for i, y in enumerate(np.linspace(y0 + .003, y1 - .045, 4)): rib(b, y, R, H, deck, M.pine, girt=i in (0, 3))
    for x, z in ((xl + .06, H * .47 + .1), (xe - .1, H * .47 + .1), (1.76, .06)): b.box(x, x + .045, y0 + .1, y1 - .05, z, z + .09, M.pine)
    return P + [(xe, H)], xl, xe


def pennant(b, x, y, z, h=1.5, m=None, L=.75, w=.42, seed=0):
    """Small flag on a pole, moving in the wind."""
    b.tube([(x, y, z), (x, y, z + h)], .014, M.gal, 6, caps=True); m = m or S.cloth('l_flag', '#e5532d', '#f4efe2', 'band', seed=seed, soft=.35)
    with b.moving(wind=lambda p: max(0, min(1, (p[0] - x) / L))): b.sheet(lambda u, v: (x + .012 + u * L, y + .05 * math.sin(u * 7 + seed) * u, z + h - .03 - w * (1 - v) * (1 - .42 * u) - .21 * w * u - .06 * u * u), 6, 2, m, two_sided=True)


def deckrail(b, x0, x1, y, z, board=None):
    """Timber rail behind a ramp deck, with an optional painted board."""
    for x in (x0, (x0 + x1) / 2, x1 - .09): b.box(x, x + .09, y, y + .05, z - .5, z + 1.05, M.pine_v)
    for zz in (.98, .52): b.bevbox(x0 - .06, x1 + .06, y - .035, y, z + zz, z + zz + .12, M.pine, .008)
    if board: b.box(x0 + .02, x1 - .02, y - .055, y - .037, z + .10, z + .92, M.edge, 'f'); b.quad((x0 + .02, y - .056, z + .10), (x1 - .02, y - .056, z + .10), (x1 - .02, y - .056, z + .92), (x0 + .02, y - .056, z + .92), board)


def board_art(kind):
    a = Art(1.4, .82, 300, '#f0eadc'); r = np.random.default_rng(3)
    if kind == 'logo': a.rect(0, 0, 1.4, .82, '#1f6f78'); [a.poly([(x, 0), (x + .16, 0), (x + .52, .82), (x + .36, .82)], '#2a848d') for x in np.arange(-.5, 1.5, .34)]; a.text('DİK', .70, .575, .36, '#ffd24a', 'BarlowCondensed-800i'); a.text('İNİŞ', .70, .205, .36, '#f6f1e4', 'BarlowCondensed-800i')
    elif kind == 'ok': a.rect(0, 0, 1.4, .82, '#ffcf33'); [a.poly([(x, .10), (x + .22, .41), (x, .72), (x + .16, .72), (x + .38, .41), (x + .16, .10)], '#232323') for x in (.10, .50, .90)]
    elif kind == 'yunus': a.rect(0, 0, 1.4, .82, '#e4572e'); a.disc(1.02, .52, .20, '#ffd24a'); a.poly(curve([(0, .20), (.2, .30), (.45, .20), (.7, .30), (.95, .20), (1.2, .30), (1.4, .22)], 8) + [(1.4, 0), (0, 0)], '#f6f1e4'); emblem(a, 'yunus', .52, .52, .22, '#1d2a3a')
    return S.printed('l_board_' + kind, a.lin(), .55, .6, seed=3)


def _backart():
    """Picture on the back of the quarter pipe: rider flying over the waves in front of the sun, gulls, lettering."""
    def f():
        a = Art(2.80, 2.10, 200, '#1f6f78', ss=2); x0, y0 = 1.78, 1.02
        for k in range(18): u, v = 2 * math.pi * k / 18, 2 * math.pi * (k + .5) / 18; a.poly([(x0, y0), (x0 + 3 * math.cos(u), y0 + 3 * math.sin(u)), (x0 + 3 * math.cos(v), y0 + 3 * math.sin(v))], '#2a848d')
        a.disc(x0, y0, .60, '#f6e3b0'); a.disc(x0, y0, .54, '#f2a03a')
        for dy, c, ph in ((.62, '#f4efe2', 0), (.52, '#58b8b4', .5), (.40, '#f4efe2', 1.1), (.31, '#2f8fa8', 1.6), (.14, '#174a5c', 2.4)): a.poly([(x, dy + .075 * math.sin(x * 4.4 + ph) + .02 * math.sin(x * 9 + ph)) for x in np.linspace(-.05, 2.85, 60)] + [(2.9, -.1), (-.1, -.1)], c)
        k = '#1b2530'; w = [(x0 - .30, .98), (x0 + .28, 1.20)]                    # bike and rider, tilted for the jump
        for x, y in w: a.ring(x, y, .185, .034, k)
        A = [(w[0], (x0 - .06, 1.02)), ((x0 - .06, 1.02), (x0 + .17, 1.38)), ((x0 - .16, 1.26), (x0 + .17, 1.38)), ((x0 - .06, 1.02), (x0 - .16, 1.26)), (w[0], (x0 - .16, 1.26)), ((x0 + .15, 1.44), w[1])]; [a.line(q, .036, '#e4573a') for q in A]; a.line([(x0 + .10, 1.46), (x0 + .21, 1.47)], .034, k)
        a.line([(x0 - .05, 1.03), (x0 + .02, 1.24), (x0 - .20, 1.36)], .072, k); a.line([(x0 - .20, 1.38), (x0 - .02, 1.63)], .125, '#f4efe2'); a.line([(x0 - .02, 1.61), (x0 + .08, 1.48), (x0 + .16, 1.47)], .058, '#f4efe2'); a.disc(x0 + .05, 1.74, .098, '#e4573a'); a.line([(x0 + .04, 1.72), (x0 + .17, 1.72)], .045, k)
        for x, y, r in ((.34, 1.86, .10), (.72, 1.72, .07), (2.52, 1.86, .08)): emblem(a, 'marti', x, y, r, '#f4efe2')
        a.text('DİK', .60, 1.36, .56, '#ffd24a', 'BarlowCondensed-800i'); a.text('İNİŞ', .60, .90, .56, '#f6f1e4', 'BarlowCondensed-800i'); a.rect(.04, .04, 2.76, .075, '#f4efe2'); a.rect(.04, 2.025, 2.76, 2.06, '#f4efe2'); return a.lin()
    return once('backart', f)


def quarter_l():
    b = B('quarter_l', 211)
    with b.at(x=0, scale=(-1, 1, 1)):
        with b.at(x=-2.05): P, xl, xe = quarter(b, 'ql', seed=11); deckrail(b, xl + .10, xe - .03, 2.29, 2.4)
    x0, x1 = 2.05 - xe, 2.05 - xl - .10; b.quad((x0 + .02, 2.233, 2.5), (x1, 2.233, 2.5), (x1, 2.233, 3.32), (x0 + .02, 2.233, 3.32), board_art('logo')); w = .012; g = _tag('UÇ!', 'q', 1.5, 1.15); pn = _panel('ql_panel', '#2d7f86', [(g, -2.03, -.60, .72, 1.82)], 21); b.box(x0 + .03, x1 - .06, -1.25 - w, -1.25, .10, 2.16, pn, 'b'); pennant(b, x0 + .10, 2.32, 3.4, 1.0, seed=1)
    # back towards the upright camera: painted boards, ladder bay with tools on the far side
    xe_ = 2.05 - xe - .004; bk = _panel('ql_back', '#1f6f78', [(_backart(), -1.53, 1.27, .08, 2.18)], 23, side='l'); b.box(xe_ - .015, xe_, -1.27, 1.53, .08, 2.18, bk, 'r')
    for y in (-1.27, .13, 1.49): b.box(xe_ - .040, xe_ - .015, y, y + .045, .02, 2.22, M.pine_v, 'r')
    for z in (.02, 2.18): b.box(xe_ - .046, xe_ - .015, -1.29, 1.55, z, z + .07, M.pine, 'r')
    with b.at(xe_, 1.94, 0, rot=-90): ladder(b, 0, -.02, .0, 2.55, M.yellow, .44)
    with b.at(xe_ + .5, 1.95, 0, rot=-90): b.box(-.36, .36, -.02, .0, .2, 2.0, M.dark, 'b')
    crate(b, xe_ + .22, 1.93, 0, .36, .55, .34, None, 4); return ride(b, [(2.05 - x, z) for x, z in P[::-1]], 'wood')


def _panel(name, color, marks, seed=0, tint=0.0, age=.5, side='f'):
    """Painted plywood board with graffiti (marks: (picture, x0, x1, z0, z1))."""
    w = S.paintwood(name + 'w', color, 'u', 0, age, seed, tint=tint)

    def f(q):
        r = w.f(q); c, a = decals(q, [(m[0], side, *m[1:5], 2.0) for m in marks]); a = a * (1 - .6 * (step(q.fbm(8, 4, .62, seed + 4), .60, .70) if side == 'f' else step(.5 * q.fbm(8, 4, .62, seed + 4) + .5 * q.fbm(26, 3, .6, seed + 5) + .12 * q.edge, .62, .68))); r['c'] = mix(r['c'], c, a); r['paint'] = np.broadcast_to(np.asarray(r['paint'], np.float32), (q.n,)) * (1 - a); return r
    return Mat(name, f, avg=w.avg, rough=.6, spec=.3)


def quarter_r():
    b = B('quarter_r', 212)
    with b.at(x=-2.05): P, xl, xe = quarter(b, 'qr', seed=14, marks=[(stripes([('#1f8f8a', .16), (None, .05), ('#e8653a', .10), (None, .05), ('#f0b83a', .06)], 3.6, .42), 2.62, 3.04, -1.25, 2.35), (ahead(_tag('DİK İN!', 'qr', 2.9, 1.0, ('#fff3b0', '#ffb52e', '#f0563a'))), 1.45, 2.45, -.95, 1.95)]); deckrail(b, xl + .10, xe - .03, 2.29, 2.4, board_art('yunus')); pennant(b, xe - .12, 2.32, 3.4, 1.0, S.cloth('l_flag2', '#2b7fa8', '#f4efe2', 'check', 4, soft=.35), seed=3); cone(b, xl + .55, -.75, .0); tyre(b, xl + .95, -.55, .09, .31, .18, M.rubber, rx=0, n=14); tyre(b, xl + .98, -.52, .27, .31, .18, M.rubber, rx=0, n=14); crate(b, 1.95, .1, 0, .7, .5, .42, None, 6)
    return ride(b, [(x - 2.05, z) for x, z in P], 'wood')


def cone(b, x, y, z, s=1.0, m=None):
    """Traffic cone with two white bands."""
    o = S.flat('l_cone', '#ee5a1c', .6, vary=.1); w = S.flat('l_conew', '#efece4', .5, vary=.1); b.bevbox(x - .19 * s, x + .19 * s, y - .19 * s, y + .19 * s, z, z + .035 * s, o, .012); p = lambda h: .135 - (.135 - .028) * h / .70
    for h0, h1, mm in ((.035, .26, o), (.26, .38, w), (.38, .47, o), (.47, .56, w), (.56, .70, o)): b.lathe([(p(h0) * s, h0 * s), (p(h1) * s, h1 * s)], mm, 12, x, y, z)
    b.lathe([(.028 * s, .70 * s), (0, .70 * s)], M.dark, 8, x, y, z)


def _gulls():
    def f():
        a = Art(2.8, 1.1, 130, ss=2)
        for x, y, q in ((1.15, .50, .56), (2.25, .74, .30), (.32, .86, .20)): emblem(a, 'marti', x + .03, y - .03, q, '#1d2a38'); emblem(a, 'marti', x, y, q, '#f4efe2')
        return a.lin()
    return once('gulls', f)


def spine_24():
    """Two quarters back to back: radius 2.4, 1.8 m high."""
    b = B('spine_24', 213); R, H, g, y0, y1 = 2.4, 1.8, .08, -1.25, 2.35; a1 = math.degrees(math.acos((R - H) / R)); P = arc(R, 0, a1, 11); xl = P[-1][0]
    for sd in (-1, 1):
        with b.at(scale=(sd, 1, 1)):
            with b.at(x=-xl - g):
                plate(b, P, y0, y1, .018, ply(f'sp{sd}', '#c39a66', 31 + sd, marks=[(stripes([('#c4452f', .20), (None, .05), ('#f4efe2', .08)], 3.6, .33), 1.90, 2.23, -1.25, 2.35), (ahead(_gulls()), .62, 1.72, -.85, 1.95)] if sd > 0 else [(stripes([('#c4452f', .20), (None, .05), ('#f4efe2', .08)], 3.6, .33), 1.90, 2.23, -1.25, 2.35)]), M.edge); b.tube([(xl + .012, y0 - .03, H - .03), (xl + .012, y1 + .02, H - .03)], .0305, M.gal, 10, caps=True)
                for y in np.linspace(y0 + .003, y1 - .045, 4): rib(b, y, R, H, 0, M.pine, studs=(1.05, 1.6, 2.1), n=11)
    b.quad((-g + .02, y0, H), (g - .02, y0, H), (g - .02, y1, H), (-g + .02, y1, H), tread('l_tread', seed=5), .5); b.box(-.10, .10, y0 + .002, y0 + .05, 0, H - .06, M.pine_v)
    for y in (-.05, 1.15): b.box(-.05, .05, y, y + .045, 0, H - .05, M.pine_v)
    b.box(-1.0, 1.0, y0 + .054, y0 + .10, .62, .71, M.pine); z = ((.42, 1.30), (-1.30, -.42)); g1 = _tag('LODOS', 'sp', 2.5, .95, ('#f6f1e4', '#ffd24a', '#ff8a3c')); pn = _panel('sp_panel', '#c4452f', [(g1, -1.0, 1.0, .18, .94)], 24); b.prism([(-1.12, .10), (1.12, .10), (.72, 1.02), (-.72, 1.02)], y0 - .014, y0 - .001, pn, cap_mat=pn)
    top = [(x - xl - g, z) for x, z in P]; return ride(b, top + [(-x, z) for x, z in top[::-1]], 'wood')


# ---------------------------------------------------------------------------------------------------- scaffolding and kickers
def coupler(b, x, y, z): b.box(x - .045, x + .045, y - .045, y + .045, z - .032, z + .032, M.steel); b.box(x + .022, x + .038, y - .07, y - .04, z - .008, z + .008, M.steel, 'b')


def legs(b, xs, ys, zt, m=None, z1=.22, diag=True, sole=True):
    """Scaffold tubes: standards at xs × ys up to zt(x), ledgers, braces, couplers, base plates on sleepers."""
    m = m or M.gal; r = .0242
    for y in ys:
        for x in xs:
            b.tube([(x, y, .05), (x, y, zt(x))], r, m, 7); b.box(x - .075, x + .075, y - .075, y + .075, .045, .053, M.steel); b.lathe([(.034, .053), (.034, .12), (.026, .12)], M.steel, 7, x, y)
        if sole: b.bevbox(xs[0] - .22, xs[-1] + .22, y - .11, y + .11, 0, .045, M.plank, .006)
        b.tube([(xs[0] - .13, y - .05, z1), (xs[-1] + .13, y - .05, z1)], r, m, 7, caps=True); [coupler(b, x, y - .025, z1) for x in xs]
        for i, (xa, xb) in enumerate(zip(xs, xs[1:])):
            if diag and zt(xb) > .5: za, zb = (z1 + .06, zt(xb) - .10) if i % 2 == 0 or zt(xa) < .6 else (zt(xa) - .10, z1 + .06); b.tube([(xa - .03, y + .05, za), (xb + .03, y + .05, zb)], r * .9, m, 6, caps=True)
        if zt(xs[-1]) > .8: xa = xs[-2]; z = min(zt(xa), zt(xs[-1])) - .12; b.tube([(xa - .15, y - .05, z), (xs[-1] + .15, y - .05, z)], r, m, 7, caps=True); [coupler(b, x, y - .025, z) for x in (xa, xs[-1])]
    for x in xs:
        z = zt(x) - .06; b.tube([(x + .05, ys[0] - .16, z), (x + .05, ys[-1] + .16, z)], r, m, 7, caps=True); [coupler(b, x + .025, y, z) for y in ys]
        if z > .75: b.tube([(x + .05, ys[0], z1 + .05), (x + .05, ys[-1], z - .1)], r * .9, m, 6)


def curved_beam(b, pts, y, th, d0, d1, m, edge=None):
    """Board on edge that follows the line pts: from d0 to d1 below it, never below the ground."""
    def off(d):
        o = []
        for i, p in enumerate(pts): a, c = pts[max(0, i - 1)], pts[min(i + 1, len(pts) - 1)]; L = math.hypot(c[0] - a[0], c[1] - a[1]); o.append((p[0] + (c[1] - a[1]) / L * d, max(0.0, p[1] - (c[0] - a[0]) / L * d)))
        return o
    A, D = off(d0), off(d1)
    for i in range(len(pts) - 1):
        a, c, e, f = D[i], D[i + 1], A[i + 1], A[i]
        if abs(a[1] - f[1]) < .002 and abs(c[1] - e[1]) < .002: continue
        b.quad((a[0], y, a[1]), (c[0], y, c[1]), (e[0], y, e[1]), (f[0], y, f[1]), m, .5); b.quad((c[0], y + th, c[1]), (a[0], y + th, a[1]), (f[0], y + th, f[1]), (e[0], y + th, e[1]), m, .5)
        if c[1] > .003: b.quad((c[0], y, c[1]), (a[0], y, a[1]), (a[0], y + th, a[1]), (c[0], y + th, c[1]), edge or m, .5)
    a, f = D[-1], A[-1]; b.quad((a[0], y, a[1]), (a[0], y + th, a[1]), (f[0], y + th, f[1]), (f[0], y, f[1]), edge or m, .5)


KICK = arc(7.10, 7, 33, 13)                                              # 3.0 m long, 1.09 m high, lip 33°


def kicker_wood():
    b = B('kicker_wood', 221); P = [(x - 1.5, z) for x, z in KICK]; y0, y1 = -1.25, 1.5; r = b.r; mk = [(chevrons('#f4efe2', 1.8, 3, .62, .24, '#e8653a'), 't', -.72, 1.05, -.78, 1.02)]; pa, pb = over(M.plank, 'kw_a', mk, tyres=.8, seed=61), over(M.pine, 'kw_b', mk, tyres=.8, seed=61); zt = lambda x: float(np.interp(x, [p[0] for p in P], [p[1] for p in P]))
    for i, (p, q) in enumerate(zip(P, P[1:])):                                # one plank per step, laid across, ends never flush
        L = math.hypot(q[0] - p[0], q[1] - p[1]); a = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])); u0, u1 = r.uniform(-.03, .03, 2); m = pa if i % 5 else pb; t = min(.036, max(.006, p[1] * .8 + .004))
        with b.at(p[0], 0, p[1], ry=-a): b.box(0, L - .008, y0 + u0, y1 + u1, -t, 0, m, 'u' if p[1] < .05 else ''); b.quad((L - .008, y0, -.0045), (L, y0, -.0045), (L, y1, -.0045), (L - .008, y1, -.0045), M.dark); p[1] < .05 and b.quad((0, y1 + u1, -t), (L - .008, y1 + u1, -t), (L - .008, y0 + u0, -t), (0, y0 + u0, -t), m, .5)
    for y in (y0 + .12, .18, y1 - .16): curved_beam(b, P, y, .045, .038, .20, M.pine)
    e = P[-1]; b.box(e[0] - .004, e[0] + .012, y0 - .02, y1 + .02, e[1] - .16, e[1] - .004, hazard('l_hz_rw', '#d8402c', '#efe9dc', .14, 4))
    legs(b, [-.12, .66, 1.42], [y0 + .07, y1 - .06], lambda x: zt(x) - .10, z1=.15); b.box(-1.62, -1.42, y0, y1, -.01, .004, M.steel)
    for x in (.3, 1.45): b.tube([(x, 1.62, 0), (x, 1.62, 2.02)], .024, M.gal, 7, caps=True)
    b.box(.18, 1.58, 1.585, 1.595, 1.24, 2.0, M.edge, 'f'); b.quad((.18, 1.584, 1.24), (1.58, 1.584, 1.24), (1.58, 1.584, 2.0), (.18, 1.584, 2.0), board_art('ok')); pallet(b, .2, .3, 0, rot=12)
    return ride(b, P, 'wood')


def kicker_steel():
    b = B('kicker_steel', 222); P = [(x - 1.5, z) for x, z in KICK]; y0, y1 = -1.25, 1.5; zt = lambda x: float(np.interp(x, [p[0] for p in P], [p[1] for p in P])); st = paint('l_kst', '#c8452e', .8, 44, 0, side='u', age=.7); plate(b, P, y0, y1, .008, over(tread('l_ktr', seed=9, w=1.4), 'l_ktr2', [(chevrons('#f0b83a', 1.8, 3), 't', -.72, 1.05, -.78, 1.02)], seed=62), M.steel, st)
    for y in (y0 + .002, .20, y1 - .06): curved_beam(b, P, y, .055, .010, .19, hazard('l_khz', seed=45) if y < -1 else st, st)
    for i in range(3, 13): x, z = P[i]; b.box(x - .02, x + .02, y0 + .06, y1 - .06, z - .07, z - .012, st, 't')
    e = P[-1]; b.tube([(e[0] - .004, y0 - .01, e[1] - .020), (e[0] - .004, y1 + .01, e[1] - .020)], .0195, M.gal, 8, caps=True); legs(b, [-.05, .68, 1.40], [y0 + .09, y1 - .08], lambda x: zt(x) - .17, M.yellow, z1=.15)
    for y in (y0 + .09, y1 - .08): b.box(-1.0, -.7, y - .05, y + .05, 0, .03, st)
    for x in (.35, 1.42): b.tube([(x, 1.60, 0), (x, 1.60, 1.9)], .024, M.yellow, 7, caps=True)
    with b.at(x=.88, y=1.57, z=1.52): b.box(-.62, .62, -.008, .012, -.30, .32, M.steel, 'f'); b.quad((-.62, -.009, -.30), (.62, -.009, -.30), (.62, -.009, .32), (-.62, -.009, .32), board_art('ok'))
    cone(b, -.35, 2.0, 0, .9); cone(b, 1.95, 1.75, 0, .9); return ride(b, P, 'metal')


def over(m, name, marks=(), tyres=0.0, cracks=0.0, drops=(), side='f', org=0.0, moss=0.0, wet=None, seed=0, stain='#8a5a36', dust=0.0, tint=None, scuff=0.0):
    """Adds to another material: painted pictures, tyre marks, cracks, rust streaks, moss, a wet green band (z0, z1), dust, long scuffs."""
    def f(q):
        r = m.f(q); c = np.array(r['c'], np.float32); h = np.array(np.broadcast_to(r['h'], (q.n,)), np.float32); s = seed * 17 + 9; pn = np.array(np.broadcast_to(np.asarray(r.get('paint', 0.0), np.float32), (q.n,))); mid = q.fbm(3.1, 5, .62, s); up_ = np.clip(q.NG[:, 2], 0, 1)
        if cracks: w = np.stack([q.fbm(1.3, 5, .62, s + k) for k in (3, 4, 5)], 1) - .5; _, e, _, _ = cells(q.P + w * 1.0, 1.6, .9, s + 6); k = step(e, .010, .002) * step(q.fbm(.6, 3, .6, s + 7), .47, .60) * cracks; c = sc(c, 1 - .70 * k); h = h - .010 * k
        if marks: mc, ma = decals(q, marks, org); ma = ma * (1 - .85 * step(.5 * mid + .5 * q.fbm(14, 3, .6, s + 8), .56, .64)); c = mix(c, sc(mc, .86 + .2 * mid), ma * .96); pn = pn * (1 - ma)
        if len(drops): k, src = runs(q, SIDES[side][1](q) - org, drops, s + 11); c = c * mix(np.ones(3, np.float32), C(stain) * 1.8, k * .9); c = mix(c, C('#7e4726') * .9, np.clip(k * .5 + src * .5, 0, .8)); pn = pn * (1 - .5 * k)
        if scuff: l = q.fbm((.8, 30, 30), 3, .55, s + 12); k = step(l, .60, .74) * step(q.fbm(.9, 3, .6, s + 13), .42, .6) * scuff; c = sc(c, 1 - .5 * k)
        if dust: k = up_ * step(mid * .5 + q.fbm(.6, 3, .6, s + 14) * .5, .40, .66) * dust; c = mix(c, C('#a89a84') * .85, k)
        if tyres: c = sc(c, 1 - .55 * tyremarks(q, s) * tyres * up_)
        if moss: k = step(q.fbm(2.4, 6, .66, s + 15) + q.ao * .14 + step(q.z, .6, 0) * .10, .64, .72) * moss; c = mix(c, sc(C('#4b5530'), .5 + .8 * mid), k * .8); h = h + k * .004
        if wet: z = q.z + (mid - .5) * .18; k = step(z, wet[1], wet[1] - .10) * (1 - up_); g = k * step(z, wet[0] - .5, wet[0] + .15); c = c * mix(np.ones(3, np.float32), np.array((.55, .57, .55), np.float32), k); c = mix(c, sc(C('#46562c'), .5 + 1.0 * q.fbm(12, 3, .6, s + 16)), g * step(q.fbm(5, 4, .62, s + 17), .36, .58) * .85); pn = pn * (1 - .7 * k)
        r['c'], r['h'], r['paint'] = c, h, pn if tint is None else pn * 0 + tint; return r
    return Mat(name, f, avg=m.avg, rough=m.rough, metal=m.metal, spec=m.spec, coat=m.coat, soft=m.soft, bump=m.bump)


def solid(b, pts, y0, y1, top, side, back=True):
    """Massive ramp below the line pts; front, ends and back go down to the ground."""
    sid = b._sid(); run = 0.0
    for i, ((xa, za), (xb, zb)) in enumerate(zip(pts, pts[1:])):
        L = math.hypot(xb - xa, zb - za); b.face([(xa, y0, za), (xb, y0, zb), (xb, y1, zb), (xa, y1, za)], top, [(run, y0), (run + L, y0), (run + L, y1), (run, y1)], .5, False, sid); run += L
        if za > 1e-4: b.quad((xa, y0, 0), (xb, y0, 0), (xb, y0, zb), (xa, y0, za), side, .5)
        elif zb > 1e-4: b.face([(xa, y0, 0), (xb, y0, 0), (xb, y0, zb)], side, None, .5)
        if back and zb > 1e-4: b.face([(xb, y1, 0), (xa, y1, 0), (xa, y1, za), (xb, y1, zb)] if za > 1e-4 else [(xb, y1, 0), (xa, y1, 0), (xb, y1, zb)], side, None, .5)
    for (x, z), f in ((pts[0], True), (pts[-1], False)):
        if z > .001: b.face([(x, y0, 0), (x, y1, 0), (x, y1, z), (x, y0, z)], side, None, .5, flip=f)


def weeds(b, x, y, z, n=9, h=.22, seed=0, m=None):
    """Tuft of grass growing out of a joint."""
    r = np.random.default_rng(seed); m = m or S.leaf('l_weed', '#6d7a35', '#a7ad58', 5, soft=.3, dead=.2)
    with b.moving(wind=lambda p: max(0, min(.6, (p[2] - z) / h * .6))):
        for i in range(n): a = r.uniform(0, 6.28); d = r.uniform(.02, .09); c = np.array([x + math.cos(a) * d, y + math.sin(a) * d * .5, z]); L = h * r.uniform(.6, 1.3); t = np.array([math.cos(a) * L * .55, -abs(math.sin(a)) * L * .25, L]); w = np.array([.010, 0, 0]); b.face([c - w, c + w, c + t * .6 + w * .8, c + t, c + t * .6 - w * .8], m, [(0, 0), (1, 0), (1, .6), (.5, 1), (0, .6)])


def bank_ramp():
    """Concrete slipway: 26°, exactly as high as a container (2.59 m), short flat top."""
    b = B('bank_ramp', 231); P = arc(1.5, 0, 26, 4); e = P[-1]; xs = e[0] + (CH - e[1]) / math.tan(math.radians(26)); P = [(x - 3, z) for x, z in P + [((e[0] + xs) / 2, (e[1] + CH) / 2), (xs, CH), (6, CH)]]; y0, y1 = -1.25, 2.5; g = _tag('FREN YOK', 'bank', 3.3, .95, ('#7fe0d8', '#2f9fc4', '#2b4fa0')); n = Art(.9, .3, 200); n.text('R-07', .45, .15, .28, '#e9e4d8')
    drops = [(2.38, 1.36, .8, .05, .9), (-.6, .9, .5, .02, .7), (1.1, 1.8, .7, .025, .6), (2.8, 2.45, .8, .03, .8), (.3, 1.3, .5, .02, .6)]
    side = over(S.concrete('bk_c1', '#a39e92', boards=.14, stain=.75, seed=51), 'bk_side', [(g, 'f', -.75, 2.05, .16, .98, 2.0), (n.lin(), 'f', 2.05, 2.75, 1.95, 2.2)], cracks=.7, drops=drops, moss=.7, seed=51); top = over(S.concrete('bk_c2', '#98948a', panel=2.0, stain=.5, seed=52), 'bk_top', [(chevrons('#f0b83a', 1.9, 3, .70, .26), 't', -1.55, .85, -.55, 1.35), (ahead(_tag('DALGA', 'bk', 2.6, 1.0, ('#ffe9b0', '#ff9d3d', '#d8405a'))), 't', 1.0, 1.95, -.85, 1.75)], tyres=1.0, cracks=.9, dust=.3, scuff=.6, seed=52); solid(b, P, y0, y1, top, side)
    zt = lambda x: float(np.interp(x, [p[0] for p in P], [p[1] for p in P]))
    curved_beam(b, P[3:], y0 - .008, .010, -.001, .050, M.steel); b.box(2.955, 3.006, y0 - .006, y1, CH - .06, CH + .001, hazard('l_hz1', seed=1), 'b'); b.box(2.30, 2.46, y0 - .10, y0, 1.32, 1.48, M.dark, 'b'); b.tube([(2.38, y0 + .02, 1.40), (2.38, y0 - .12, 1.39)], .07, M.rust, 10)
    b.quad((-3, y1, 0), (3, y1, 0), (3, y0, 0), (-3, y0, 0), M.dark, .5)
    for x, z in ((-1.9, .02), (-.25, 0), (1.35, 0), (2.72, 0)): weeds(b, x, y0 - .05, 0, 10, .2, int(x * 10) % 7)
    pts = [(x, 2.32, zt(x) + .95) for x in (-1.4, xs - 3, 2.95)]; b.tube(pts, .024, M.gal, 7, caps=True); b.tube([(x, y, z - .45) for x, y, z in pts], .019, M.gal, 6)
    for x in (-1.4, -.1, 1.2, xs - 3, 2.95): b.tube([(x, 2.32, zt(x) - .03), (x, 2.32, zt(x) + .95)], .024, M.gal, 6)
    return ride(b, P, 'concrete')


def funbox_8():
    """Up, flat, down: 8 m long, 1.2 m high, with a ledge along the back."""
    b = B('funbox_8', 232); a = arc(2.0, 0, 28, 5); e = a[-1]; H = 1.2; x1 = e[0] + (H - e[1]) / math.tan(math.radians(28)); half = [(x - 4, z) for x, z in a + [(x1, H)]]; P = half + [(-x, z) for x, z in half[::-1]]; y0, y1 = -1.25, 1.35; r = b.r
    ar = Art(8, 1.2, 150); w = curve([(-.2, .0), (.9, .25), (1.8, .10), (2.7, .42), (3.7, .18), (4.7, .46), (5.6, .14), (6.6, .32), (7.4, .08), (8.2, .10)], 10)
    for dy, c in ((.30, '#f4efe2'), (.20, '#ffcf4a'), (.10, '#f0703c'), (0, '#23404f')): ar.poly([(x, y + dy) for x, y in w] + [(8.2, -.1), (-.2, -.1)], c)
    emblem(ar, 'marti', 3.05, .86, .20, '#f4efe2'); emblem(ar, 'marti', 5.15, .92, .14, '#f4efe2'); emblem(ar, 'yunus', 4.1, .80, .20, '#23404f'); base = S.paintwood('fb_side0', WHITE, 'u', 0, .45, 61, tint=1.0); fr = _panelmat('fb_side', base, [(ar.lin(), -4, 4, 0, 1.2)], 61)
    solid(b, P, y0, y1, ply('fb_top', '#bf9562', 62, marks=[(chevrons('#e8653a', 1.8, 2, .62, .24, '#24606f'), .75, 2.30, -.85, .95), (ahead(_tag('LİMAN', 'fb', 2.2, .95, ('#d8fff4', '#4fd0c0', '#1b7f9e'))), 3.40, 4.35, -1.05, 1.15)], wear=1.6), fr); curved_beam(b, P, y0 - .006, .008, -.0008, .034, M.gal)
    b.quad((-4, y1, 0), (4, y1, 0), (4, y0, 0), (-4, y0, 0), M.dark, .5)
    for x in np.arange(-3.0, 3.1, 1.22): z = float(np.interp(x, [p[0] for p in P], [p[1] for p in P])); b.box(x - .004, x + .004, y0 - .003, y0 + .001, 0, z - .03, M.dark, 'bu')
    L = [(x, z + .34) for x, z in P[4:-4]]; led = _panelmat('fb_ledge', S.paintwood('fb_l0', '#24606f', 'u', 0, .5, 63, tint=0), [], 63); y2, y3 = 1.36, 1.78
    for (xa, za), (xb, zb) in zip(L, L[1:]): b.quad((xa, y2, za), (xb, y2, zb), (xb, y3, zb), (xa, y3, za), led, .5); b.quad((xa, y2, za - .36), (xb, y2, zb - .36), (xb, y2, zb), (xa, y2, za), led, .5); b.quad((xb, y3, 0), (xa, y3, 0), (xa, y3, za), (xb, y3, zb), led)
    for (x, z), f in ((L[0], True), (L[-1], False)): b.face([(x, y2, 0), (x, y3, 0), (x, y3, z), (x, y2, z)], led, None, .5, flip=f)
    curved_beam(b, L, y2 - .006, .03, -.004, .03, M.gal)
    with own(b, 2320):                                                           # what a real one has: steel to roll up on, a bolted steel edge over both knees, a ledge of single boards, posts with flags
        bolt = lambda x, y, z: b.face([(x + .013 * math.cos(a), y + .013 * math.sin(a), z) for a in np.arange(6) * math.pi / 3], M.dark, None, .5)
        for sg in (-1, 1):                                                       # (it lies on the curve: the box is as long as before)
            K = [(sg * x, z + .004) for x, z in P[-1:-4:-1]]; K = K if sg < 0 else K[::-1]
            for (xa, za), (xb, zb) in zip(K, K[1:]): b.quad((xa, y0 + .03, za), (xb, y0 + .03, zb), (xb, y1 - .03, zb), (xa, y1 - .03, za), M.steel, .5)
            [bolt(sg * x, y, float(np.interp(-x, [p[0] for p in P], [p[1] for p in P])) + .0055) for x in (3.95, 3.66) for y in np.linspace(y0 + .14, y1 - .14, 7)]
        k = len(half) - 1; (xa, za), (xk, zk) = P[k - 1], P[k]; d = math.hypot(xk - xa, zk - za); ux, uz = (xk - xa) / d * .075, (zk - za) / d * .075; e_ = .0045
        for sg in (1, -1):
            K = [(sg * (xk - ux), zk - uz + e_), (sg * xk, zk + e_ * 1.2), (sg * (xk + .075), zk + e_)]; K = K if sg > 0 else K[::-1]
            for (xa, za), (xb, zb) in zip(K, K[1:]): b.quad((xa, y0, za), (xb, y0, zb), (xb, y1, zb), (xa, y1, za), M.gal, .5)
            [bolt(sg * (xk + .045), y, zk + e_ + .0015) for y in np.linspace(y0 + .10, y1 - .10, 9)]
        for j in range(3):                                                       # boards on the ledge, a finger apart, each a little different
            ya = y2 + .034 + j * .130; yb = ya + .118; up = .012 + .004 * b.r.random(); rn = float(b.r.random()); m = S.paintwood(f'fb_l{j + 1}', ('#24606f', '#2b6b79', '#24606f')[j], 'u', 0, .75, 64 + j, tint=0)
            for (xa, za), (xb, zb) in zip(L, L[1:]): b.quad((xa, ya, za + up), (xb, ya, zb + up), (xb, yb, zb + up), (xa, yb, za + up), m, rn); b.quad((xa, ya, za), (xb, ya, zb), (xb, ya, zb + up), (xa, ya, za + up), m, rn)
            for (x, z), f in ((L[0], True), (L[-1], False)): b.face([(x, ya, z), (x, yb, z), (x, yb, z + up), (x, ya, z + up)], m, None, rn, flip=f)
        for x, sd in ((L[0][0] + .10, 1), (L[-1][0] - .10, 2)):                      # a flag at each end of the ledge, held by two clamps
            pennant(b, x, y3 + .022, .06, 2.35, seed=sd); [b.box(x - .03, x + .03, y3 + .001, y3 + .012, z, z + .05, M.gal, 'f') for z in (.24, .62)]
    return ride(b, P, 'wood')


def _panelmat(name, w, marks, seed):
    def f(q):
        r = w.f(q); c, a = decals(q, [(m[0], 'f', *m[1:5], 1.6) for m in marks]) if marks else (0, 0)
        if marks: a = a * (1 - .8 * step(q.fbm(8, 4, .62, seed + 4), .62, .70)); r['c'] = mix(r['c'], sc(c, .88 + .2 * q.fbm(2, 3, .6, seed)), a); r['paint'] = np.broadcast_to(np.asarray(r['paint'], np.float32), (q.n,)) * (1 - a)
        k = step(q.fbm((.8, .8, 34), 3, .55, seed + 5), .62, .74) * step(q.fbm(1.1, 3, .6, seed + 6), .45, .62); r['c'] = sc(r['c'], 1 - .4 * k); return r
    return Mat(name, f, avg=w.avg, rough=.55, spec=.35)


# ---------------------------------------------------------------------------------------------------- barrier row
def jersey_barrier():
    """Two concrete barriers with tapered end pieces: a narrow ride 0.81 m above the ground."""
    b = B('jersey_barrier', 233); prof = [(-.30, 0), (.30, 0), (.30, .075), (.125, .33), (.092, .79), (.072, .81), (-.072, .81), (-.092, .79), (-.125, .33), (-.30, .075)]; c0 = C('#b2aea4')

    def painted(q):
        r = base.f(q); u = q.x + 3.9; n = q.fbm(7, 5, .64, 5); k = ((u / .98) % 2 < 1); col = np.where(k[:, None], C('#c23a2c'), C('#ece7db')); band = step(q.z, .335, .345); wear = 1 - step(n + q.edge * .20 + .10 * np.clip(q.NG[:, 2], 0, 1), .60, .67); r['c'] = mix(r['c'], sc(col, .82 + .3 * n), band * wear * .96); sf = step(q.fbm((.7, 9, 30), 3, .55, 9), .58, .74) * step(q.fbm(.9, 3, .6, 10), .40, .55) * step(q.z, .06, .2); r['c'] = sc(r['c'], 1 - .55 * sf); r['c'] = sc(r['c'], 1 - .5 * tyremarks(q, 4, .03) * np.clip(q.NG[:, 2], 0, 1)); return r
    base = over(S.concrete('jb_c', '#b2aea4', stain=.6, seed=53), 'jb_c2', cracks=.5, moss=.4, seed=53); m = Mat('jb', painted, avg=c0 * .9, rough=.85)
    def seg(x0, x1, f0, f1):
        for i in range(1, len(prof)): (ya, za), (yb, zb) = prof[i], prof[(i + 1) % len(prof)]; b.face([(x0, ya, za * f0), (x0, yb, zb * f0), (x1, yb, zb * f1), (x1, ya, za * f1)], m, None, .5)
        for x, f, fl in ((x0, f0, True), (x1, f1, False)): b.face([(x, y, z * f) for y, z in prof], m, None, .5, flip=fl)
    g = .012; seg(-3.9, -2.0 - g, .035, 1); seg(-2.0 + g, -g, 1, 1); seg(g, 2.0 - g, 1, 1); seg(2.0 + g, 3.9, 1, .035)
    for x in (-2.0, 0, 2.0): b.box(x - g, x + g, -.068, .068, .02, .81, M.dark, 'u'); [b.tube([(x - .05, -.14, z), (x + .05, -.14, z)], .012, M.rust, 5) for z in (.28, .55)]
    for x in (-1.0, 1.0): b.box(x - .25, x + .25, -.302, -.28, 0, .055, M.dark, 'b')
    for x in (-2.6, -1.0, 1.0, 2.6): z = .60 if abs(x) < 2 else .42; b.bevbox(x - .05, x + .05, -.128, -.095, z, z + .06, S.flat('l_refl', '#f08a1c', .3, spec=.9), .008, 'b')
    for x, s_ in ((-1.98, 2), (.03, 4), (2.1, 6)): weeds(b, x, -.33, 0, 9, .16, s_)
    return ride(b, [(-3.9, .81 * .035), (-2.0, .81), (2.0, .81), (3.9, .81 * .035)], 'concrete')


def pallet_pile(b, x, y, n, z=0.0, L=1.2, D=.8, seed=0, top=True):
    """Stack of n pallets (only what shows from outside)."""
    r = np.random.default_rng(seed)
    for i in range(n):
        ox, oy, a = r.uniform(-.025, .025), r.uniform(-.02, .02), r.uniform(-1.6, 1.6)
        if i == n - 1: ox = oy = a = 0
        if i == n - 1 and top: pallet(b, x, y, z + i * .144, L, D); continue
        m = M.pine if r.random() < .55 else M.plank; mv = M.pine_v if m is M.pine else M.plank_v
        with b.at(x + ox, y + oy, z + i * .144, rot=a):
            b.box(-L / 2, L / 2, -D / 2, D / 2, .122, .144, m, 'b'); b.box(-L / 2, L / 2, -D / 2, -D / 2 + .10, 0, .022, m, 'b'); b.box(-L / 2, L / 2, D / 2 - .10, D / 2, 0, .022, m); b.box(-L / 2, L / 2, -.05, .05, 0, .022, m)
            for cx in (-.5275, 0, .5275): b.box(cx - .0725, cx + .0725, -D / 2, D / 2, .100, .122, mv, 'b'); b.box(cx - .0725, cx + .0725, -D / 2, -D / 2 + .10, .022, .100, mv, 'tu'); b.box(cx - .0725, cx + .0725, -.05, .05, .022, .100, mv, 'tu')
            with own(b, 87 + i):                                              # from behind
                b.box(-L / 2, L / 2, -D / 2, D / 2, .122, .144, m, 'flrtu'); b.box(-L / 2, L / 2, -D / 2, -D / 2 + .10, 0, .022, m, 'flrtu')
                for cx in (-.5275, 0, .5275): b.box(cx - .0725, cx + .0725, -D / 2, D / 2, .100, .122, mv, 'flrtu'); b.box(cx - .0725, cx + .0725, D / 2 - .10, D / 2, .022, .100, mv, 'tu')


def pallet_stack_ramp():
    """Planks up a stack of pallets, then two stacks with a plywood sheet: 1.03 m high."""
    b = B('pallet_stack_ramp', 234); Hp = 7 * .144; t = .018; H = Hp + t; r = b.r; x0 = -2.6; xa = .20; ang = math.degrees(math.atan2(H - .004, xa - x0)); ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang)); Lp = (xa - x0) / ca
    for y in (-.83, 0, .83): pallet_pile(b, .82, y, 7, seed=int(9 + y * 10), top=False); pallet_pile(b, 2.04, y, 7, seed=int(19 + y * 10), top=False); pallet_pile(b, -.52, y, 3, seed=int(29 + y * 10), top=False)
    b.box(.20, 2.66, -1.25, 1.25, Hp, H, ply('ps_top', '#c79d68', 71), 'u'); m = [M.plank_v, M.pine_v, M.plank_v, M.plank_v, M.pine_v, M.plank_v, M.pine_v, M.plank_v]      # on a tilted face u runs across the slope
    with b.at(x0, 0, 0, ry=-ang):
        for i, y in enumerate(-1.235 + .306 * np.arange(8)): d = 0 if i == 4 else r.uniform(-.0, .16); b.bevbox(-.012 - d * .3, Lp + (0 if i == 4 else r.uniform(-.02, .0)), y, y + .294, -.040, 0 if i in (4,) else -r.uniform(.0, .006), m[i], .006)
        for u in (.9, 1.9): b.box(u, u + .09, -1.2, 1.18, -.085, -.040, M.pine_v)
        b.quad((.10, -1.20, -.036), (Lp - .02, -1.20, -.036), (Lp - .02, 1.16, -.036), (.10, 1.16, -.036), M.dark)                 # no sky between the planks
    b.box(xa - .12, xa - .02, -1.2, 1.2, Hp - .13, Hp - .075, M.pine); b.box(-.50, -.40, -1.18, 1.18, .432, .715, M.plank)
    drum(b, -.55, 1.85, 0, drum_mat('l_drum_b', '#2f68a8', .7, 41), rot=20)
    with b.at(1.3, 2.05, .02, rx=74): pallet(b, 0, .4, 0)
    return ride(b, [(x0, 0), (xa, H), (2.66, H)], 'wood')


# ==================================================================================================== barge, pipe, transporter
def bollard(b, x, y, z, m=None, s=1.0, kind='tee'):
    """Mooring bollard."""
    m = m or M.black
    if kind == 'tee': b.lathe([(.20 * s, 0), (.20 * s, .03 * s), (.13 * s, .05 * s), (.115 * s, .12 * s), (.115 * s, .36 * s), (.17 * s, .42 * s), (.185 * s, .47 * s), (.17 * s, .52 * s), (.10 * s, .55 * s), (0, .56 * s)], m, 14, x, y, z)
    else:                                                                     # double bitts
        b.bevbox(x - .42 * s, x + .42 * s, y - .16 * s, y + .16 * s, z, z + .05 * s, m, .012)
        for sx in (-.24, .24): b.lathe([(.095 * s, .05 * s), (.095 * s, .50 * s), (.125 * s, .51 * s), (.125 * s, .56 * s), (0, .57 * s)], m, 12, x + sx * s, y, z)


def coil(b, x, y, z, R=.42, r=.032, turns=4, layers=3, m=None, seed=0):
    """Coiled mooring rope."""
    m = m or M.rope; q = np.random.default_rng(seed); n = 13
    for l in range(layers):
        for t in range(turns - l): ringof(b, x + q.uniform(-.015, .015), y + q.uniform(-.015, .015), z + r + l * r * 1.7, R - t * r * 2.05 - l * r * .7, r, m, n, 5, squash=.94)


def fender(b, x, y, z, R=.42, w=.24, chain=.9, m=None):
    """Truck tyre hanging on chains in front of a wall (plane y)."""
    tyre(b, x, y - w * .5, z, R, w, m or M.rubber, rx=90, n=16)
    for sx in (-1, 1): b.tube([(x + sx * R * .45, y - w * .4, z + R * .62), (x + sx * R * .30, y - .03, z + R + chain)], .015, M.rust, 4)


def cable(b, p, q, r, m, sag=.2, n=8, k=5):
    p, q = np.array(p, float), np.array(q, float); b.tube([p + (q - p) * t - np.array([0, 0, sag * 4 * t * (1 - t)]) for t in np.linspace(0, 1, n + 1)], r, m, k)


def barge_deck_20():
    """Harbour barge: hull plates with rust, tyre fenders, a worn deck 1.5 m above the water (z = 0 is the water line)."""
    b = B('barge_deck_20', 241); y0, y1, D = -1.28, 5.4, 1.5; xs = 10.0; n = Art(3.6, .62, 160); n.text('MAVNA 07', 1.8, .33, .62, '#ece7da', 'BarlowCondensed-700', spacing=.03); d = Art(.34, 1.4, 160)
    for i in range(6): d.text(str(6 + i * 2), .17, .12 + i * .23, .15, '#ece7da', 'BarlowCondensed-700')
    r = b.r; dr = [(x, z, L, w, .9) for x, z, L, w in zip(r.uniform(-9.6, 9.6, 34), r.choice([1.42, 1.08, .62], 34), r.uniform(.3, 1.0, 34), r.uniform(.02, .06, 34))]
    hull = over(paint('bg_hull', '#33566b', 1.25, 81, 0, side='f', drops=dr, plates=1.0, low=.2, age=.8, grain=.6, dents=[(x, z, .6, .4, .05) for x, z in ((-7, .8), (-2.6, .7), (3.2, .9), (7.2, .7))]), 'bg_hull2', [(n.lin(), 'f', -8.1, -4.9, .66, 1.24), (d.lin(), 'f', 7.9, 8.18, .05, 1.2)], wet=(0, .22), seed=81)
    deck = deckplates('bg_deck'); st = paint('bg_st', '#c79a2c', .8, 83, 0, side='u', age=.7); P = [(-xs, D), (-xs, .95), (-8.7, -.7), (8.7, -.7), (xs, .95), (xs, D)]
    b.face([(x, y0, z) for x, z in P[1:5]] + [(xs, y0, D), (-xs, y0, D)], hull); b.quad((-xs, y0, D), (xs, y0, D), (xs, y1, D), (-xs, y1, D), deck, .5)
    for (xa, za), (xb, zb) in zip(P, P[1:]): b.quad((xb, y0, zb), (xa, y0, za), (xa, y1, za), (xb, y1, zb), hull)
    b.box(-xs, xs, y1 - .01, y1, -.7, D, hull)
    for z, rr in ((1.38, .055), (.52, .045)): b.tube([(-xs - .02, y0 - .02, z), (xs + .02, y0 - .02, z)], rr, st if z > 1 else M.rust, 7, caps=True); b.tube([(-xs - .02, y0 - .02, z), (-xs - .02, y1, z)], rr, st if z > 1 else M.rust, 6, caps=True)
    for x in (-8.7, -4.4, -.6, 3.4, 6.6, 9.2): fender(b, x + r.uniform(-.15, .15), y0 - .05, .62 + r.uniform(-.05, .05), .40, .24, .30)
    b.box(-xs, xs, y1 - .06, y1, D, D + .12, st, 'u'); rail(b, -9.8, 9.8, y1 - .10, D, M.white, 1.0, 1.96, toe=False)
    for x in (-9.3, 9.3): bollard(b, x, 1.75, D, kind='bitts', m=M.black); bollard(b, x, 4.6, D, kind='bitts', m=M.black)
    nl = Art(2.6, .56, 180); nl.text('MAVNA 07', 1.3, .30, .56, '#ece7da', 'BarlowCondensed-700', spacing=.03); b.quad((-xs - .012, 3.35, .72), (-xs - .012, .75, .72), (-xs - .012, .75, 1.28), (-xs - .012, 3.35, 1.28), _emb('bg_name', '#33566b', nl), .5)
    with b.at(-xs, 0, 0, rot=-90): [fender(b, x, -.05, .60, .40, .24, .30) for x in (.72, -3.95)]; [eyebolt(b, x, -.02, 1.18, .09) for x in (-.05, -4.7)]; b.box(-5.38, 1.26, -.05, 0, D - .10, D - .005, hazard('l_hz1', seed=1), 'b')
    coil(b, -8.35, 1.75, D, .44, m=M.rope_b); cable(b, (-9.3, 1.75, D + .35), (-8.75, 1.75, D + .12), .03, M.rope_b, .08, 5)
    for x0, x1, m in ((-6.9, -3.9, M.green), (-3.3, -.3, M.green)):                # hatches
        b.box(x0, x1, 2.2, 4.7, D, D + .34, st, 'u'); b.bevbox(x0 - .06, x1 + .06, 2.14, 4.76, D + .34, D + .43, m, .02); [b.box(x0 - .06 + (x1 - x0 + .12) * t - .02, x0 - .06 + (x1 - x0 + .12) * t + .02, 2.13, 4.77, D + .43, D + .455, m, 'u') for t in (.25, .5, .75)]; [b.box(x, x + .10, 2.09, 2.15, D + .12, D + .30, M.steel) for x in (x0 + .5, x1 - .6)]
    winch(b, 1.5, 3.2, D); mg = drum_mat('l_drum_g', '#3b7c5a', .7, 43); [drum(b, x, y, D, m, rot=i * 50) for i, (x, y, m) in enumerate(((3.55, 3.9, mg), (4.2, 3.75, drum_mat('l_drum_b', '#2f68a8', .7, 41)), (3.9, 4.45, mg)))]; crate(b, 5.6, 4.0, D, 1.1, .8, .8, 'ZİNCİR', 5); crate(b, 5.55, 4.0, D + .8, .8, .6, .5, None, -9); lifebuoy(b, 7.4, 5.24, D + .72, rot=0); cone(b, 7.1, 2.6, D, .9); sp = spool(b, 8.0, 3.8, D, .62, .7)
    for x in (-7.8, .6, 6.4): b.box(x - .3, x + .3, 1.35, 1.95, D, D + .035, M.steel, 'u'); b.tube([(x - .08, 1.65, D + .06), (x + .08, 1.65, D + .06)], .014, M.steel, 4)
    return ride(b, [(-xs, D), (xs, D)], 'metal', water=0.0)


def deckplates(name, color='#7b4a38', seed=82, line=0.0):
    """Barge deck: red-brown primer worn to steel along the riding line, weld seams, puddle stains."""
    pa = paint(name + '_p', color, .9, seed, 0, side='t', age=.4, low=0); B2 = C('#8c9094')

    def f(q):
        r = pa.f(q); s = seed; x, y = q.x, q.y; c, h = r['c'], r['h']; i, j = np.floor(x / 2.5), np.floor((y + 1.28) / 1.67); fx, fy = np.abs(x / 2.5 - i - .5) * 2.5, np.abs((y + 1.28) / 1.67 - j - .5) * 1.67; d = np.minimum(1.25 - fx, .835 - fy); c = sc(c, .84 + .32 * rand(i, j, seed=s)); w = step(d, .022, .010); c = mix(c, C('#5d3a2a'), w * .6); h = h + .004 * w; mid = q.fbm(3, 5, .62, s + 1); big = q.fbm(.45, 3, .6, s + 2); pud = step(big * .6 + mid * .4, .52, .60); c = c * mix(np.ones(3, np.float32), C('#8d8272') * 1.35, pud * .8); wear = np.exp(-((y - line) / .65) ** 2) * step(q.fbm((.6, 4, 4), 4, .6, s + 3), .34, .60) + .5 * step(q.fbm((1.2, 5, 5), 4, .62, s + 4), .60, .72); wear = np.clip(wear, 0, 1); c = mix(c, sc(B2, .66 + .5 * mid), wear * .62); c = sc(c, 1 - .5 * tyremarks(q, s)); r['c'], r['h'] = c, h; r['rough'] = mix(np.full(q.n, .75, np.float32), .42, wear * .8); return r
    return Mat(name, f, avg=C(color) * .9, rough=.6, spec=.5)


def winch(b, x, y, z, m=None):
    """Deck winch with drum, frame, motor and wire."""
    m = m or M.green; b.box(x - .75, x + .75, y - .45, y + .45, z, z + .07, m, 'u'); 
    for sx in (-.55, .55): b.prism([(x + sx - .03, z + .07), (x + sx + .03, z + .07), (x + sx + .03, z + .8), (x + sx - .03, z + .8)], y - .30, y + .30, m)
    with b.at(x - .50, y, z + .52, ry=90): b.lathe([(0, 0), (.36, 0), (.36, .04), (.20, .05), (.20, .95), (.36, .96), (.36, 1.0)], m, 16); b.lathe([(.27, .06), (.275, .30), (.262, .60), (.27, .94)], M.steel, 16)
    with b.at(x + .60, y, z + .52, ry=90): b.lathe([(.17, 0), (.17, .34), (.12, .38), (0, .38)], M.blue, 12)
    b.tube([(x - .7, y - .46, z + .12), (x - .7, y - .50, z + 1.0)], .015, M.red, 5, caps=True)
    with own(b, 81), b.at(x + .60, y, z + .52, ry=90): b.lathe([(0, 0), (.17, 0)], M.blue, 12); b.lathe([(.36, -.10), (.17, -.10)], m, 16)


def lifebuoy(b, x, y, z, R=.30, rot=0, m1=None):
    """Orange and white ring, front to the street."""
    o, w = S.flat('l_buoy_o', '#ee5423', .5, vary=.1), S.flat('l_buoy_w', '#efece4', .5, vary=.1); r = .062
    with b.at(x, y, z, rot=rot, rx=90):
        for i in range(8): a0, a1 = i * math.pi / 4, (i + 1) * math.pi / 4; q = [a0, (a0 + a1) / 2, a1]; b.tube([(R * math.cos(t), R * math.sin(t), 0) for t in np.linspace(a0, a1, 4)], r, o if i % 2 else w, 8)


def spool(b, x, y, z, R=.6, w=.75, m=None, upright=True, rot=0):
    """Timber cable drum lying on its flange (upright) or standing on the rims."""
    m = m or M.pine; k = S.flat('l_cable', '#26282b', .55, vary=.15)
    with b.at(x, y, z if upright else z + R, rot=rot, rx=0 if upright else 90):
        o = 0 if upright else -w / 2; b.lathe([(R, o), (R, o + .06), (R * .4, o + .06)], m, 20); b.lathe([(0, o + .0), (R, o)][::-1], m, 20) if not upright else None; b.lathe([(R * .40, o + .06), (R * .74, o + .07), (R * .76, o + w * .5), (R * .74, o + w - .07), (R * .4, o + w - .06)], k, 18); b.lathe([(R * .4, o + w - .06), (R, o + w - .06), (R, o + w), (R * .09, o + w), (R * .09, o + w - .1), (0, o + w - .1)], m, 20)
        for i in range(4): a = i * math.pi / 2 + .3; b.lathe([(.022, 0), (.022, .02), (0, .02)], M.steel, 6, R * .55 * math.cos(a), R * .55 * math.sin(a), o + w)
    return R


def pipe_big():
    """Concrete drain pipe lying along x on timber wedges, outer diameter 2.2 m."""
    b = B('pipe_big', 242); L, R, ri, n = 3.0, 1.10, .915, 32; t = Art(3.4, .8, 170); t.text('DN 1800', .05, .55, .36, '#33302b', 'BarlowCondensed-700', 'lm'); t.text('BETON BORU  C40/50', .05, .20, .19, '#33302b', 'BarlowCondensed-600', 'lm'); g = _tag('GAZLA', 'pipe', 2.6, 1.1, ('#fff2c8', '#ffb13d', '#e8432e')); base = S.concrete('pb_c', '#b0aca1', stain=.20, seed=91); band = stripes([('#e8653a', .30), ('#f4efe2', .14)], 7.0, .44)

    def out(q):                                                               # uv: x, metres along the girth from the crown towards the street
        r = base.f(q); c = np.array(r['c'], np.float32); h = r['h']; u, v = q.uv[:, 0], q.uv[:, 1]; s = 91; mid = q.fbm(3.1, 5, .62, s); c = sc(c, 1 - .10 * step(np.abs(((u + .4) / .62) % 1 - .5), .47, .5)); se = np.abs(((v + .3) / 1.7276) % 1 - .5) * 1.7276; c = sc(c, (1 - .22 * step(se, .012, .004)) * (.93 + .12 * rand(np.floor((u + .4) / .62), seed=5))); mc, ma = decals_uv(u, v, [(t.lin(), -2.20, .90, -2.0, -1.26), (g, .45, 2.95, -2.3, -1.2), (band, -2.80, -2.36, -7.0, .01), (band, -2.80, -2.36, -.01, 7.0), (chevrons('#f0b83a', 1.0, 3, .62, .20), -2.05, -.10, -.50, .50)]); ma = ma * (1 - .8 * step(mid, .56, .68)); c = mix(c, mc, ma * .95); st = step(q.fbm((3.2, 3.2, .4), 4, .6, s + 2), .52, .80) * step(q.NG[:, 1], .2, -.4); c = c * mix(np.ones(3, np.float32), C('#8d7f6a') * 1.5, st * .30); gr = step(q.z + mid * .5, .62, .10); c = mix(c, C('#6d6148') * (.7 + .6 * mid[:, None]), gr * .75); lich = step(q.fbm(5, 6, .68, s + 3), .63, .70) * step(q.NG[:, 2], .1, .7); c = mix(c, C('#c4bd9d'), lich * .45); c = sc(c, 1 - .5 * tyremarks(q, s) * np.clip(q.NG[:, 2], 0, 1)); r['c'] = c; return r
    mo = Mat('pb_out', out, avg=C('#a8a397') * .85, rough=.9); mi = over(S.concrete('pb_i', '#8f8b80', stain=.8, seed=92), 'pb_in', moss=.5, seed=92); ang = np.pi / 2 + np.arange(n + 1) * 2 * np.pi / n; sid = b._sid(); sp = .13
    ring = lambda x, r: [(x, r * math.cos(a), R + r * math.sin(a)) for a in ang]                              # from the crown away from the street
    for xa, xb, r_, m, inn in ((-L + sp, L, R, mo, 0), (-L, -L + sp, R - .075, mo, 0), (-L, L, ri, mi, 1)):
        A, C_ = ring(xa, r_), ring(xb, r_); sid = b._sid()
        for i in range(n):
            g0, g1 = [(-(k if k <= n / 2 else k - n)) * 2 * math.pi / n * R for k in (i, i + 1)] if i != n // 2 else [-(n / 2) * 2 * math.pi / n * R, (n / 2 - 1) * 2 * math.pi / n * R]; q = [A[i], A[i + 1], C_[i + 1], C_[i]]; uv = [(xa, g0), (xa, g1), (xb, g1), (xb, g0)]; b.face(q if not inn else q[::-1], m, uv if not inn else uv[::-1], .5, False, sid)
    for x, r0, r1, f in ((-L, ri, R - .075, True), (-L + sp, R - .075, R, True), (L, ri, R, False)):
        A, C_ = ring(x, r0), ring(x, r1)
        for i in range(n): b.face([A[i], C_[i], C_[i + 1], A[i + 1]], mo, [(x, 3)] * 4, .5, flip=f)
    for x in (-2.0, 2.0):
        for sy in (-1, 1): b.prism([(sy * .30, 0), (sy * .95, 0), (sy * .95, .34)][::sy], x - .13, x + .13, M.plank, axis='x')
        b.bevbox(x - .14, x + .14, -1.05, 1.05, -.02, .05, M.plank, .01)
    for x, sd in ((-2.6, 1), (.7, 3), (2.7, 5)): weeds(b, x, -.72, 0, 9, .2, sd)
    return ride(b, [(-L + sp, 2 * R), (L, 2 * R)], 'concrete')


def flatbed_truck():
    """Shipyard transporter: a flat platform on ten steered wheels, driver's cabin slung under the front end, so that the whole deck is free."""
    b = B('flatbed_truck', 243); h, D, y0, y1 = 5.2, 1.5, -1.28, 1.76; r = b.r; n = Art(3.2, .30, 200); n.text('LİMAN TAŞIMA', .05, .15, .27, '#26262a', 'BarlowCondensed-700', 'lm'); n.text('100 t', 3.15, .15, .27, '#26262a', 'BarlowCondensed-700', 'rm')
    bd = paint('ft_body', '#eaa51c', .5, 107, 0, [(n.lin(), 'f', -3.55, -.35, 1.12, 1.42)], [(x, 1.2, .3, .15, .02) for x in (-4.3, 1.2, 3.1)], [(x, 1.44, .3, .03, .8) for x in r.uniform(-5, 5, 16)], 'f', low=.05, age=.6, grain=.8); gr = paint('ft_dark', '#3d4348', .7, 102, 0, side='u', age=.8, low=.3); hz = hazard('ft_hz', seed=103, w=.13); wood = over(fine(S.wood('ft_wood', '#8c7356', 'u', .195, .6, 104, gap=.016, vary=.62), k=.45), 'ft_deck', tyres=1.0, scuff=.8, dust=.25, seed=104); steel = over(M.steel, 'ft_steel', tyres=.6, seed=105); chrome = S.flat('l_chrome', '#b9bec2', .18, spec=1.0, dirt=.1)
    # platform: deep side beams with ribs, timber between steel edges
    for x0, x1, m in ((-h, -h + .34, hz), (-h + .34, h - .34, bd), (h - .34, h, hz)): b.quad((x0, y0, D - .40), (x1, y0, D - .40), (x1, y0, D), (x0, y0, D), m, .5)
    b.quad((-h, y1, D - .4), (-h, y0, D - .4), (-h, y0, D), (-h, y1, D), hz); b.quad((h, y0, D - .4), (h, y1, D - .4), (h, y1, D), (h, y0, D), hz); b.quad((h, y1, D - .4), (-h, y1, D - .4), (-h, y1, D), (h, y1, D), bd); b.quad((-h, y1, D - .4), (h, y1, D - .4), (h, y0, D - .4), (-h, y0, D - .4), gr)
    for ya, yb in ((y0, y0 + .20), (y1 - .20, y1)): b.quad((-h, ya, D), (h, ya, D), (h, yb, D), (-h, yb, D), steel, .5)
    xb = np.linspace(-h, h, 5)
    for i in range(4): b.quad((xb[i] + .09, y0 + .20, D), (xb[i + 1] - .09, y0 + .20, D), (xb[i + 1] - .09, y1 - .20, D), (xb[i] + .09, y1 - .20, D), wood, .5)
    for i, x in enumerate(xb): xa, xc = max(-h, x - .09), min(h, x + .09); b.quad((xa, y0 + .20, D), (xc, y0 + .20, D), (xc, y1 - .20, D), (xa, y1 - .20, D), steel, .5)
    b.box(-h + .02, h - .02, y0 - .028, y0, D - .045, D - .004, bd, 'b'); b.box(-h + .34, h - .34, y0 - .028, y0, D - .40, D - .365, bd, 'b')
    for x in np.arange(-4.55, 4.7, .70):
        if -3.6 < x < -.2: continue
        b.box(x - .012, x + .012, y0 - .026, y0, D - .365, D - .045, bd, 'btu')
        if -.2 < x < 4: b.tube([(x + .30, y0 - .05, D - .02), (x + .30, y0 - .055, D - .12), (x + .40, y0 - .055, D - .12), (x + .40, y0 - .05, D - .02)], .010, M.steel, 5)
    # wheels: five axle lines, twin tyres, swing arms, cylinders
    for i, x in enumerate((-3.35, -1.95, -.55, .85, 2.25)):
        for yy in (-.98, -.55, 1.02, 1.45): tyre(b, x, yy, .43, .43, .30, M.rubber, n=18 if yy == -.98 else 12, hub=bd, inner=.24, plain=yy > -.98)
        with b.at(x, -1.16, .43, rx=90): b.lathe([(.10, -.02), (.10, .05), (.07, .06), (.07, .075), (0, .075)], gr, 10); [b.lathe([(.014, .0), (.014, .028), (0, .028)], M.steel, 5, .16 * math.cos(a), .16 * math.sin(a), -.035) for a in np.arange(6) * math.pi / 3]
        for ya, yb in ((-.78, -.75), (.1, .16), (1.18, 1.24)): b.prism([(x - .12, .36), (x + .10, .36), (x + .42, D - .42), (x + .12, D - .42)], ya, yb, bd if ya < 0 else gr)
        b.tube([(x - .30, -.765, D - .42), (x - .20, -.765, .86)], .055, gr, 8); b.tube([(x - .20, -.765, .86), (x - .10, -.765, .52)], .030, chrome, 8); b.tube([(x - .12, -.765, .43), (x - .12, 1.2, .43)], .06, gr, 8)
        b.box(x - .52, x - .50, -1.22, -.40, .42, D - .42, M.rubber)
    for yy in (-.35, .55): ibeam(b, (-4.2, yy, D - .55), (3.3, yy, D - .55), .28, .16, gr)
    for z, q in ((D - .46, 0), (D - .50, .07)): b.tube([(-4.0, y0 + .30 + q, z), (3.4, y0 + .30 + q, z)], .014, M.black, 5)
    # engine and tanks at the back (left), cabin under the front (right)
    b.bevbox(-5.10, -4.05, y0 + .06, .75, .42, D - .42, bd, .03, 'b'); lv = S.flat('l_louver', '#2b2e31', .6, dirt=.3)
    for i in range(7): z = .55 + i * .066; b.box(-4.98, -4.42, y0 + .035, y0 + .07, z, z + .035, lv, 'b')
    with b.at(-4.25, y0 + .055, .78, rx=90): b.lathe([(.10, 0), (.10, .012), (0, .012)], M.black, 12)
    with b.at(-5.10, 0, 0, rot=-90):                                          # left end: radiator, number, tow bar, reflectors
        b.box(-.68, .02, -.03, 0, .52, .98, gr, 'b'); [b.box(-.65, -.01, -.05, -.028, .55 + i * .062, .55 + i * .062 + .036, lv, 'b') for i in range(7)]; pl_ = Art(.62, .40, 300, '#efe9dc'); pl_.rect(.015, .015, .605, .385, '#26262a'); pl_.rect(.03, .03, .59, .37, '#efe9dc'); pl_.text('T-07', .31, .20, .33, '#26262a', 'BarlowCondensed-700'); b.box(.22, .84, -.02, 0, .56, .96, S.printed('l_t07', pl_.lin(), .4, .45), 'b')
        b.box(-.74, 1.21, -.045, 0, .42, .50, hazard('ft_hz2', '#d8402c', '#efe9dc', .11, 106), 'b'); b.box(.06, .16, -.07, 0, .60, .92, gr, 'b'); [b.box(x, x + .08, -.055, 0, .52, .60, M.red, 'b') for x in (-.74, 1.10)]
    b.bevbox(-5.52, -5.08, -.10, .10, .28, .40, gr, .02); ringof(b, -5.60, 0, .34, .10, .030, M.steel, 14, 6)
    for y in (-.95, .95): b.tube([(-5.20, y, 1.10), (-5.30, y, 1.02), (-5.28, y, .80)], .012, M.black, 5)
    b.tube([(-5.10, y0 + .35, .62), (-5.22, y0 + .35, .62), (-5.24, y0 + .35, .55)], .04, M.rust, 8, caps=True); lr, la = S.flat('l_tail', '#c3261f', .25, spec=.9, dirt=.1), S.flat('l_amber', '#f0901c', .25, spec=.9, dirt=.1)
    for sy, y in ((-1, y0 + .10), (1, y1 - .42)): b.box(-h - .03, -h, y, y + .32, D - .33, D - .17, M.black, 'r'); b.box(-h - .038, -h - .03, y + .02, y + .15, D - .31, D - .19, lr, 'r'); b.box(-h - .038, -h - .03, y + .17, y + .30, D - .31, D - .19, la, 'r')
    for sx in (-1, 1): b.lathe([(.06, 0), (.06, .03), (.05, .035), (.045, .13), (0, .15)], la, 10, sx * (h - .5), y0 - .10, D - .40); b.box(sx * (h - .5) - .05, sx * (h - .5) + .05, y0 - .14, y0, D - .42, D - .40, gr)
    xa, xc, ya, yc, z0, z1 = 3.35, 5.12, y0 + .02, .10, .30, D - .42; gl = cabglass(); e = .06                     # cabin
    b.quad((xa, ya, z0), (xc - .10, ya, z0), (xc, ya, z0 + .32), (xa, ya, z0 + .32), bd, .5); b.quad((xa, ya, z1 - .06), (xc - .02, ya, z1 - .06), (xc - .02, ya, z1), (xa, ya, z1), bd, .5)
    for x0, x1 in ((xa, xa + .07), (xa + .86, xa + .94), (xc - .07, xc)): b.box(x0, x1, ya, ya + .04, z0 + .32, z1 - .06, bd, 'b')
    for x0, x1 in ((xa + .07, xa + .86), (xa + .94, xc - .07)): b.quad((x0, ya + .004, z0 + .32), (x1, ya + .004, z0 + .32), (x1, ya + .004, z1 - .06), (x0, ya + .004, z1 - .06), gl)
    b.quad((xc - .10, ya, z0), (xc - .10, yc, z0), (xc, yc, z0 + .32), (xc, ya, z0 + .32), hz); b.quad((xc, ya + .06, z0 + .32), (xc, yc - .06, z0 + .32), (xc, yc - .06, z1 - .04), (xc, ya + .06, z1 - .04), gl); b.box(xc - .04, xc + .01, ya, ya + .06, z0 + .32, z1, bd); b.box(xc - .04, xc + .01, yc - .06, yc, z0 + .32, z1, bd); b.quad((xa, yc, z0), (xa, ya, z0), (xa, ya, z1), (xa, yc, z1), bd); b.quad((xc, yc, z0), (xa, yc, z0), (xa, yc, z1), (xc, yc, z1), bd); b.quad((xa, yc, z0), (xc - .1, yc, z0), (xc - .1, ya, z0), (xa, ya, z0), gr)
    b.box(xa + .74, xa + .80, ya - .022, ya, z0 + .25, z0 + .28, M.black, 'b'); b.box(xa + .02, xa + .92, ya - .006, ya, z0 + .02, z0 + .035, M.black, 'b'); b.tube([(xc - .02, ya, z1 - .1), (xc + .12, ya - .16, z1 - .14)], .012, M.black, 5); b.bevbox(xc + .07, xc + .20, ya - .20, ya - .14, z1 - .36, z1 - .12, M.black, .015)
    for y in (ya + .14, yc - .28): b.box(xc - .035, xc + .012, y, y + .16, z0 + .13, z0 + .24, M.lamp, 'l')
    for i in (0, 1): b.box(xa - .32, xa - .02, ya, ya + .24, .34 + i * .30, .37 + i * .30, gr)
    b.tube([(xa - .30, ya + .02, .34), (xa - .30, ya + .02, D - .42)], .015, M.yellow, 5)
    for x in np.linspace(-h + .3, h - .3, 7): b.box(x - .03, x + .03, y1 - .08, y1 - .02, D, D + .55, M.orange, 'u')
    for z in (.22, .46): cablex(b, np.linspace(-h + .3, h - .3, 7), y1 - .05, D + z, M.steel)
    for x in (-3.35, -1.95, -.55, .85, 2.25): tyreback(b, x, 1.45, .43, .43, .30, M.rubber, bd, 12, .24); b.face([(x + .37 * math.cos(t), 1.165, .43 + .37 * math.sin(t)) for t in -np.arange(12) * math.pi / 6], M.rubber, None, .5)
    b.quad((-4.05, .75, .42), (-5.10, .75, .42), (-5.10, .75, D - .42), (-4.05, .75, D - .42), bd, .5)
    b.box(-3.3, -2.5, 1.12, 1.52, D, D + .32, M.green, 'u'); b.box(-3.32, -2.48, 1.10, 1.54, D + .32, D + .36, M.green, 'u'); coil(b, 2.6, 1.28, D, .26, .024, 3, 3, M.rope_b, 3)
    return ride(b, [(-h, D), (h, D)], 'wood')


def cablex(b, xs, y, z, m, sag=.07, r=.009):
    for a, c in zip(xs, xs[1:]): b.tube([(a + (c - a) * t, y, z - sag * 4 * t * (1 - t)) for t in np.linspace(0, 1, 5)], r, m, 4)


# ---------------------------------------------------------------------------------------------------- the wall ride
def mural():
    """Own design: an octopus in goggles rides the Bosphorus waves with a wheel, a glass of tea, a simit and an anchor. 12 × 3.8 m."""
    a = Art(12, 3.8, 125, '#f2855a', ss=2); ink = '#1b2740'; cx, cy = 6.0, 1.75; r = np.random.default_rng(5)
    for i in range(30):
        t0, t1 = 2 * math.pi * i / 30, 2 * math.pi * (i + .5) / 30; a.poly([(cx, cy)] + [(cx + 9 * math.cos(t), cy + 9 * math.sin(t)) for t in (t0, t1)], '#f79a63')
    a.disc(cx, 2.05, 1.86, '#ffd98a'); a.disc(cx, 2.05, 1.62, '#ffe9b0')
    for i in range(9):                                                        # halftone dots at the top corners
        for j in range(14):
            for sx in (-1, 1): q = .055 - .0055 * i; a.disc(cx + sx * (5.9 - j * .17), 3.72 - i * .15 - (j % 2) * .075, max(.004, q * (1 - j / 16)), '#e56a4a')
    # suspension bridge and hills far behind
    a.poly(curve([(0, .9), (1.2, 1.35), (2.6, 1.08), (3.8, 1.25), (4.8, .9)], 10) + [(4.8, 0), (0, 0)], '#d9604a'); a.poly(curve([(7.2, .9), (8.3, 1.22), (9.6, 1.05), (10.9, 1.42), (12, 1.1)], 10) + [(12, 0), (7.2, 0)], '#d9604a')
    for x in (.75, 3.55): a.rect(x - .05, .8, x + .05, 2.35, '#c24f45')
    a.line([(0, 1.42), (4.6, 1.42)], .05, '#c24f45'); a.line([(.75 + 2.8 * t, 2.35 - .85 * 4 * t * (1 - t)) for t in np.linspace(0, 1, 30)], .022, '#c24f45'); a.line([(3.55, 2.35), (4.7, 1.45)], .022, '#c24f45'); a.line([(.75, 2.35), (0, 1.75)], .022, '#c24f45'); [a.line([(.75 + 2.8 * t, 2.35 - 3.4 * t * (1 - t)), (.75 + 2.8 * t, 1.42)], .010, '#c24f45') for t in np.linspace(.07, .93, 13)]
    skin, dark, lite, suck = '#1fa19b', '#137780', '#6fdcc9', '#ffc9ae'

    def tent(P, w0, side=1, tip=.045):
        c = np.array(curve(P, 16)); d = np.gradient(c, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.column_stack([-d[:, 1], d[:, 0]]); t = np.linspace(0, 1, len(c)); w = w0 * (1 - t) ** .75 + tip; out = lambda k, e=0: [tuple(p) for p in c + n * (w * k + e)[:, None]]
        a.poly(out(1, .055) + out(-1, -.055)[::-1], ink); a.disc(*c[-1], tip + .055, ink); a.poly(out(1) + out(-1)[::-1], skin); a.disc(*c[-1], tip, skin); a.poly(out(-side) + out(-side * .35)[::-1], dark); a.line([tuple(p) for p in (c + n * (w * side * .62)[:, None])[4:int(len(c) * .8)]], .030, lite); run = 0
        for i in range(3, len(c) - 1):
            run += np.linalg.norm(c[i] - c[i - 1])
            if run > w[i] * .95 + .035: run = 0; q = c[i] - n[i] * w[i] * side * .55; a.disc(*q, w[i] * .36, ink); a.disc(*q, w[i] * .27, suck)
        return c
    # things in the arms
    wx, wy = 1.72, 2.42; a.ring(wx, wy, .92, .20, ink); a.ring(wx, wy, .74, .035, '#f4efe2'); a.ring(wx, wy, .70, .05, '#ffcf4a')
    for i in range(16): t = i * math.pi / 8; a.line([(wx + .10 * math.cos(t + .5), wy + .10 * math.sin(t + .5)), (wx + .68 * math.cos(t), wy + .68 * math.sin(t))], .014, '#f4efe2')
    for i in range(26): t = i * math.pi / 13; a.poly([(wx + ra * math.cos(t + dt), wy + ra * math.sin(t + dt)) for ra, dt in ((.90, -.05), (.97, -.035), (.97, .035), (.90, .05))], ink)
    a.disc(wx, wy, .15, ink); a.disc(wx, wy, .09, '#ffcf4a')
    gx, gy = 3.72, 2.95; a.disc(gx, gy - .52, .34, ink, .10); a.disc(gx, gy - .50, .30, '#f4efe2', .075); pr = [(-.17, .42), (-.115, .12), (-.10, -.02), (-.17, -.28), (-.13, -.47)]; L = curve([(gx + x, gy + y) for x, y in pr], 8); R_ = [(2 * gx - x, y) for x, y in L]; o = lambda q, e: [(x + (e if x > gx else -e), y) for x, y in q]; a.poly(o(L, .035) + o(R_, .035)[::-1], ink); a.poly(L + R_[::-1], '#f4e3cf'); k = [p for p in L if p[1] < gy + .30]; a.poly(k + [(2 * gx - x, y) for x, y in k][::-1], '#c2351f'); a.line([(gx - .10, gy + .22), (gx - .06, gy + .02), (gx - .10, gy - .22)], .022, '#ef8a68')
    for i in range(3): a.line(curve([(gx - .10 + i * .10, gy + .50), (gx - .14 + i * .10, gy + .60), (gx - .06 + i * .10, gy + .70), (gx - .10 + i * .10, gy + .80)], 6), .020, '#f4efe2')
    sx, sy = 8.35, 3.02; a.ring(sx, sy, .47, .28, ink); a.ring(sx, sy, .43, .20, '#c97a2e'); a.ring(sx, sy, .40, .05, '#e6a552')
    for i in range(46): t, ra = r.uniform(0, 6.28), .33 + r.uniform(-.065, .065); a.disc(sx + ra * math.cos(t), sy + ra * math.sin(t), .013, '#fbe7bd')
    ax, ay = 10.35, 2.35                                                      # anchor
    for e, col in ((.05, ink), (0, '#f4efe2')):
        a.ring(ax, ay + .86, .17 + e, .07 + 2 * e, col); a.line([(ax, ay + .72), (ax, ay - .68)], .13 + 2 * e, col); a.line([(ax - .36, ay + .46), (ax + .36, ay + .46)], .10 + 2 * e, col); a.line(curve([(ax - .72, ay - .22), (ax - .50, ay - .60), (ax, ay - .80), (ax + .50, ay - .60), (ax + .72, ay - .22)], 10), .13 + 2 * e, col)
        for sg in (-1, 1): a.poly([(ax + sg * (.56 - e), ay - .30 - e), (ax + sg * (.94 + e), ay - .24 - e * .4), (ax + sg * (.76 + e * .3), ay + .10 + e * 1.6)], col)
    tent([(5.6, 1.35), (4.6, 1.02), (3.4, 1.30), (2.75, 2.05), (2.25, 2.95), (1.55, 3.42), (.95, 3.05), (.88, 2.40)], .30, 1); tent([(5.5, 1.7), (4.75, 1.72), (4.42, 2.3), (4.30, 2.82), (3.92, 2.98), (3.56, 2.82), (3.60, 2.62)], .23, 1)
    tent([(6.4, 1.35), (7.4, 1.00), (8.6, 1.22), (9.35, 1.95), (9.85, 2.62), (10.45, 2.62), (10.72, 2.20), (10.40, 1.92)], .30, -1); tent([(6.5, 1.7), (7.25, 1.75), (7.55, 2.3), (7.72, 2.95), (8.15, 3.38), (8.62, 3.28), (8.66, 2.92)], .23, -1)
    tent([(5.8, 1.3), (5.2, .75), (4.4, .55), (3.7, .75), (3.2, .62)], .24, 1); tent([(6.2, 1.3), (6.8, .75), (7.6, .52), (8.3, .74), (8.9, .60)], .24, -1)
    hd = curve([(6.0, 3.58), (6.62, 3.36), (6.93, 2.72), (6.72, 2.02), (6.62, 1.55), (6.0, 1.22), (5.38, 1.55), (5.28, 2.02), (5.07, 2.72), (5.38, 3.36)], 12, True); c0 = np.array([6.0, 2.4]); a.poly([tuple(c0 + (np.array(p) - c0) * 1.055) for p in hd], ink); a.poly(hd, skin); a.poly([(6.0 + (x - 6.0) * .98, y) for x, y in hd if x > 6.0 or y < 1.5] + curve([(5.75, 1.35), (6.25, 1.62), (6.42, 2.4), (6.38, 3.1), (6.1, 3.5)], 10), dark)
    for x, y, q in ((5.62, 3.14, .13), (5.86, 3.32, .07), (5.42, 2.86, .06)): a.disc(x, y, q, lite)
    a.poly(curve([(5.02, 2.66), (5.5, 2.78), (6.5, 2.78), (6.98, 2.66)], 8) + curve([(6.98, 2.36), (6.5, 2.42), (5.5, 2.42), (5.02, 2.36)], 8), ink); a.rect(5.22, 2.12, 6.78, 2.90, ink, .26); a.rect(5.29, 2.19, 6.71, 2.83, '#f4efe2', .22); a.rect(5.38, 2.27, 6.62, 2.75, '#e0406a', .17); a.rect(5.38, 2.40, 6.62, 2.75, '#f0683f', .17); a.rect(5.40, 2.54, 6.60, 2.75, '#ffa63d', .13); a.poly([(5.56, 2.31), (5.72, 2.31), (5.98, 2.72), (5.82, 2.72)], '#fff3d6'); a.poly([(5.80, 2.31), (5.86, 2.31), (6.12, 2.72), (6.06, 2.72)], '#fff3d6'); a.poly([(5.86, 2.12), (6.14, 2.12), (6.0, 2.30)], ink)
    a.line(curve([(5.66, 1.86), (5.86, 1.72), (6.12, 1.72), (6.36, 1.90)], 8), .045, ink)
    # waves
    def wave(y, amp, n, ph, col, foam=None): q = [(x, y + amp * math.sin(x / 12 * n * 2 * math.pi + ph) + amp * .35 * math.sin(x / 12 * n * 4.6 * math.pi + ph * 2)) for x in np.linspace(-.1, 12.1, 220)]; a.poly([(x, z + .05) for x, z in q] + [(12.1, -.1), (-.1, -.1)], ink); a.poly(q + [(12.1, -.1), (-.1, -.1)], col); a.line([(x, z - .07) for x, z in q], .045, foam) if foam else None
    wave(.82, .12, 5, .4, '#58b7d8', '#f4efe2'); wave(.56, .13, 4, 2.1, '#2c7fb4', '#8fd4e8'); wave(.27, .10, 6, 4.0, '#1d4f86', '#4b9fcb')
    for x, y, q in ((2.75, 3.38, .30), (9.75, 3.42, .24), (11.35, 3.22, .30), (.62, 3.62, .18)): emblem(a, 'marti', x, y, q * 1.16, ink); emblem(a, 'marti', x, y + .01, q, '#f7f2e6')
    a.text('LİMAN BİZİM', 1.92, .33, .52, ink, 'BarlowCondensed-800i', spacing=.03); a.text('LİMAN BİZİM', 1.90, .36, .52, '#ffe08a', 'BarlowCondensed-800i', spacing=.03); a.text('DİK İNİŞ', 11.2, .24, .24, '#f4efe2', 'BarlowCondensed-800i'); return a.lin()


def wall_ride_12():
    """Wall for riding along its front (y = 0): 12 × 5 m, brick below, mural above. Everything in front of it is flush."""
    b = B('wall_ride_12', 251); x0, x1, zb, H = -6.0, 6.0, 1.2, 5.0; pic = once('mural', mural); pl = S.plaster('wr_pl', '#efe7d8', .62, 'brick', 111, ground=.4, peel=.8); bl = S.C('#efe7d8') * np.array((.2126, .7152, .0722)); br = over(S.brick('wr_br', '#97543c', '#6f3a2c', '#a3947f', dirt=.8, seed=112), 'wr_brick', moss=.25, seed=112)

    def front(q):
        r = pl.f(q); keep = step(np.asarray(r['paint'], np.float32), .02, .10); c = np.asarray(r['c'], np.float32); lum = (c * np.array((.2126, .7152, .0722), np.float32)).sum(1) / float(bl.sum()); t = sample(pic, (q.x - x0) / 12, (q.z - zb) / (H - zb), False, 1.25)[:, :3]; n = q.fbm(2.2, 6, .66, 113); fade = step(n, .66, .72) * .30 + step(q.fbm(.8, 3, .6, 116), .45, .75) * .10; col = mix(sc(t, .42 + .42 * lum), c, fade); c = mix(c, col, keep)
        for i, (xc, w, zt_, zl) in enumerate(((-2.2, 3.4, 3.3, 1.0), (1.4, 3.9, 3.7, .9), (3.0, 2.6, 2.7, 1.0), (-.4, 4.6, 3.0, .8), (-3.6, 1.9, 2.5, 1.1))):
            z = zl + (zt_ - zl) * (1 - ((q.x - xc) / w) ** 2); d = np.abs(q.z - z) / np.sqrt(1 + (2 * (zt_ - zl) * (q.x - xc) / w ** 2) ** 2); k = step(d, .034, .018) * step(fbm(np.column_stack([q.x * .8, np.full(q.n, i * 7.0)]), 1, 3, .6, 115), .40, .60) * (.6 + .4 * step((q.x * 30) % 1, .2, .5)); c = sc(c, 1 - .62 * k)
        r['c'] = c; r['paint'] = 0.0; return r
    fm = Mat('wr_front', front, avg='#c98a62', rough=.85); conc = S.concrete('wr_cap', '#a9a498', stain=.7, seed=114); T_ = .55; mb = Mat('wr_brick2', lambda q: _ridden(br.f(q), q), br.avg, .9)
    b.quad((x0, 0, zb), (x1, 0, zb), (x1, 0, H), (x0, 0, H), fm, .5); b.quad((x0, 0, 0), (x1, 0, 0), (x1, 0, zb), (x0, 0, zb), mb, .5); b.quad((x0, 0, -4), (x1, 0, -4), (x1, 0, 0), (x0, 0, 0), S.stone('wr_base', 'ashlar', ('#8f8a80', '#7f7a70', '#a09a8e'), size=.62, course=.36, seed=113, moss=.12, dirt=.8), .5)
    for x, f in ((x0, True), (x1, False)): b.face([(x, 0, -4), (x, T_, -4), (x, T_, H), (x, 0, H)], br, None, .5, flip=f)
    b.quad((x1, T_, -4), (x0, T_, -4), (x0, T_, H), (x1, T_, H), br)
    for i in range(8): xa = x0 - .05 + i * 1.5125; xb = xa + 1.50; b.prism([(xa, H), (xb, H), (xb, H + .10), (xa, H + .10)], -.045, T_ + .05, conc); b.quad((xa, -.045, H + .10), (xb, -.045, H + .10), (xb, T_ / 2, H + .16), (xa, T_ / 2, H + .16), conc); b.quad((xb, T_ + .05, H + .10), (xa, T_ + .05, H + .10), (xa, T_ / 2, H + .16), (xb, T_ / 2, H + .16), conc)
    for x, sd in ((-4.7, 2), (-.9, 4), (3.6, 8)): weeds(b, x, .06, H + .11, 9, .20, sd)
    b.extras.update(kind='wallride', wall=[x0, x1, 0.0, H], surf='concrete'); return b


def _ridden(r, q):
    r['c'] = sc(np.asarray(r['c'], np.float32), 1 - .35 * step(q.fbm((.7, 9, 26), 3, .55, 121), .56, .72) * step(q.z, .1, .5)); return r


# ==================================================================================================== quay walls
def cabglass(name='l_pane', a='#10191f', b_='#35505e'):
    """Dark pane of a cabin: gradient and slanted reflections (uv 0..1)."""
    A, B2 = C(a), C(b_)
    def f(q): u, v = q.uv[:, 0], q.uv[:, 1]; w = u * .8 + v * .45 + q.rnd * .7; k = step(np.abs((w * 1.35) % 1 - .5), .16, .13) * .6 + step(np.abs((w * 1.35 + .30) % 1 - .5), .045, .03) * .5; c = mix(A, B2, step(v, -.1, 1.1) * .7); return dict(c=mix(c, C('#8fb0bf'), k * .30 * step(v, 0, .5)), h=np.zeros(q.n, np.float32), paint=0.0, rough=.06)
    return Mat(name, f, avg='#1c2930', rough=.06, spec=.6, coat=1.0)


def lifted(m, dz):
    """The same material, thought dz higher (weathering of walls that go down from z = 0)."""
    def f(q): return m.f(S.Q(q.P + np.array((0, 0, dz), np.float32), q.N, q.NG, q.uv, q.rnd, q.ao, q.edge, q.up))
    return Mat(m.name + '_up', f, avg=m.avg, rough=m.rough, metal=m.metal, spec=m.spec, coat=m.coat, soft=m.soft, bump=m.bump)


def tidal(m, name, z0=-2.35, seed=0, dark=.52):
    """Sea wall: wet below z0, green weed, barnacles, mussels near the water."""
    W, G1, G2, BA, MU = np.array((dark, dark * 1.02, dark * .98), np.float32), C('#4c5a2a'), C('#2c3a22'), C('#cfc8b6'), C('#23262c')

    def f(q):
        r = m.f(q); s = seed * 19 + 3; c, h = np.array(r['c'], np.float32), np.array(np.broadcast_to(r['h'], (q.n,)), np.float32); mid = q.fbm(2.6, 5, .62, s); fi = q.fbm(17, 4, .62, s + 1); st = q.fbm((6, 6, .5), 4, .62, s + 2); z = q.z + (mid - .5) * .26 + (st - .5) * .5; wet = step(z, z0 + .22, z0 - .02)
        c = c * mix(np.ones(3, np.float32), W, wet * .85); g = step(z, z0 + .04, z0 - .16) * step(.6 * fi + .4 * st, .36, .56); c = mix(c, sc(mix(G1, G2, step(z, z0 - .1, z0 - .75)), .45 + 1.1 * fi), g * .92); h = h + g * (.004 + .010 * fi)
        f1, _, rn, _ = cells(q.plane(), .040, .95, s + 5); clus = step(q.fbm(3.2, 4, .62, s + 6) + step(np.abs(z - z0 + .10), .30, .05) * .16, .58, .68); bn = step(f1, .013, .007) * (rn > .25) * clus * step(z, z0 + .20, z0 + .05); c = mix(c, sc(BA, .55 + .6 * rn), bn * .85); h = h + bn * .006
        f2, _, r2, _ = cells(q.plane(), .055, .95, s + 7); mu = step(z, z0 - .62, z0 - .82) * step(q.fbm(2.2, 4, .62, s + 8), .40, .52); c = mix(c, sc(MU, .5 + 1.2 * r2 * step(f2, .03, .01)), mu * .9); h = h + mu * .016 * step(f2, .034, .008)
        r['c'], r['h'] = c, h; r['paint'] = 0.0; r['rough'] = mix(np.broadcast_to(np.asarray(r['rough'], np.float32), (q.n,)), .35, wet * .7); return r
    return Mat(name, f, avg=m.avg, rough=.8, spec=.4)


def quay(b, seed, holes, marks, drops, patch=()):
    """Cast segment 6 m long with coping beam and steel edge; expansion joints at both ends (so any two segments fit together)."""
    c0 = lifted(S.concrete(b.name + '_c0', '#a29d91', panel=1.5, stain=.7, seed=seed), 4.1); wall = tidal(over(c0, b.name + '_c1', marks, cracks=.7, drops=drops, seed=seed), b.name + '_c', seed=seed); cap = over(lifted(S.concrete(b.name + '_k0', '#b1aca0', stain=.6, seed=seed + 1), 4.1), b.name + '_k', drops=[(x, -.03, .4, .03, .7) for x in (.7, 2.3, 3.4, 4.9, 5.6)], cracks=.5, dust=.2, seed=seed + 1); y = .07; j = .012; zc = -.52
    b.wall(j, 6 - j, -3.5, zc, y, holes, wall, .30, wall); b.quad((j, -.0, zc), (6 - j, 0, zc), (6 - j, 0, -.012), (j, 0, -.012), cap, .5); b.quad((j, y, zc), (6 - j, y, zc), (6 - j, 0, zc), (j, 0, zc), cap); b.quad((j, 0, 0), (6 - j, 0, 0), (6 - j, 1.0, 0), (j, 1.0, 0), cap, .5)
    ed = paint('l_edge', '#d9a521', .85, 131, 0, side='u', age=.7); b.quad((j, -.006, -.12), (6 - j, -.006, -.12), (6 - j, -.006, 0), (j, -.006, 0), ed, .5); b.quad((j, -.006, .003), (6 - j, -.006, .003), (6 - j, .13, .003), (j, .13, .003), ed, .5); b.quad((j, 0, -.12), (6 - j, 0, -.12), (6 - j, -.006, -.12), (j, -.006, -.12), ed)
    for x0, x1 in ((0, j), (6 - j, 6)): b.quad((x0, y + .05, -3.5), (x1, y + .05, -3.5), (x1, y + .05, -.02), (x0, y + .05, -.02), M.dark); b.quad((x0, .0, -.02), (x1, 0, -.02), (x1, 1.0, -.02), (x0, 1.0, -.02), M.dark)
    for x, f in ((j, True), (6 - j, False)): b.face([(x, y, -3.5), (x, y + .05, -3.5), (x, y + .05, zc), (x, y, zc)], wall, None, .5, flip=f); b.face([(x, 0, zc), (x, .1, zc), (x, .1, 0), (x, 0, 0)], cap, None, .5, flip=f)
    b.quad((j, 1.0, -3.5), (j, .099, -3.5), (j, .099, -.004), (j, 1.0, -.004), wall, .5)                                                # left end, seen where a row of segments begins
    b.extras.update(kind='quay', water=-3.0); return wall


def eyebolt(b, x, y, z, R=.10):
    """Ring on a plate in a wall (front to −y)."""
    b.box(x - .09, x + .09, y - .018, y, z - .09, z + .09, M.rust, 'b'); b.tube([(x - .03, y, z + .02), (x - .03, y - .07, z + .02), (x + .03, y - .07, z + .02), (x + .03, y, z + .02)], .014, M.rust, 5); ringof(b, x, y - .055, z + .02 - R, R, .016, M.rust, 12, 5, rx=78)


def quay_wall_a():
    """Quay segment with three hanging tyres, mooring ring, drain and berth number."""
    b = B('quay_wall_a', 261); n = Art(1.5, .8, 170); n.rect(0, 0, 1.5, .8, '#e9e4d6', .05); n.rect(.05, .05, 1.45, .75, '#1f4e79', .03); n.text('RIHTIM', .75, .55, .30, '#e9e4d6', 'BarlowCondensed-700'); n.text('3', .75, .24, .34, '#ffcf4a', 'BarlowCondensed-700')
    dr = [(1.0, -.42, 1.5, .06, .9), (3.0, -.42, 1.3, .06, .8), (5.0, -.42, 1.6, .05, .9), (4.02, -1.42, 1.6, .10, 1.0), (1.95, -.72, .8, .04, .8), (.3, -.55, 1.2, .03, .5), (5.7, -.55, .9, .03, .5)]
    quay(b, 141, [(3.88, 4.16, -1.40, -1.12)], [(n.lin(), 'f', 1.35, 2.70, -1.62, -.90)], dr); b.quad((3.88, .36, -1.40), (4.16, .36, -1.40), (4.16, .36, -1.12), (3.88, .36, -1.12), M.dark)
    with b.at(4.02, -.10, -1.26, rx=-90): b.lathe([(.125, 0), (.125, -.0), (.125, .40)][:1] + [(.125, .40)], M.rust, 14); b.lathe([(.10, .40), (.10, 0), (.125, 0)], M.dark, 14)
    for x, R in ((1.0, .56), (3.0, .50), (5.0, .58)): fender(b, x, .0, -1.55, R, .30, .62); b.box(x - R * .30 - .06, x + R * .30 + .06, -.03, .0, -.40, -.30, M.rust, 'b')
    eyebolt(b, 1.95, .07, -.62); weeds(b, 5.62, .02, -.50, 9, .22, 3); weeds(b, 2.45, .06, -1.9, 7, .16, 5); return b


def quay_wall_b():
    """Quay segment with a ladder in a niche, timber fender piles and a long rubber fender."""
    b = B('quay_wall_b', 262); d = Art(.5, 2.2, 150)
    for i in range(5): d.text(str(1 + i), .16, .2 + i * .44, .26, '#e9e4d6', 'BarlowCondensed-700'); d.rect(.30, .19 + i * .44, .50, .21 + i * .44, '#e9e4d6'); d.rect(.30, .19 + i * .44 + .22, .40, .21 + i * .44 + .22, '#e9e4d6')
    dr = [(2.05, -.5, 1.0, .05, .7), (.85, -.55, 1.8, .06, .9), (3.55, -.75, 1.4, .05, .9), (5.35, -.75, 1.6, .05, .9), (2.6, -.52, .9, .03, .6)]
    quay(b, 151, [(1.70, 2.42, -3.5, -.52)], [(d.lin(), 'f', 2.62, 3.05, -2.75, -.85)], dr); lad = paint('l_ladder', '#d9a521', 1.0, 132, 0, side='u', age=.8); wood = tidal(lifted(S.wood('qp_wood', '#75624a', 'v', 0, .8, 133), 4.1), 'qp_wood2', -2.25, 133, .5)
    nb = tidal(over(lifted(S.concrete('qwb_n', '#7d786d', stain=.9, seed=152), 4.1), 'qwb_n1', cracks=.5, seed=152), 'qwb_n2', seed=152); b.quad((1.70, .37, -3.5), (2.42, .37, -3.5), (2.42, .37, -.52), (1.70, .37, -.52), nb)
    for x in (1.84, 2.28): b.tube([(x, .10, -3.5), (x, .10, -.05), (x, .16, -.004)], .026, lad, 7)
    for z in np.arange(-3.3, -.1, .30): b.tube([(1.84, .10, z), (2.28, .10, z)], .017, lad, 6)
    pile(b, .82, -.18, wood)
    pile(b, 5.72, -.18, wood)
    b.prism([(-.24, -1.42), (-.24, -1.02), (-.13, -.88), (.07, -.88), (.07, -1.56), (-.13, -1.56)][::-1], 3.25, 5.35, M.rubber, axis='x', cap_mat=M.black)
    for x in (3.55, 5.05): b.tube([(x, -.255, -1.22), (x, -.26, -1.05), (x, -.14, -.86), (x, .03, -.62)], .018, M.rust, 5); eyebolt(b, x, .07, -.60, .06)
    weeds(b, 4.4, .02, -.50, 9, .2, 7); weeds(b, 1.62, .05, -2.0, 6, .14, 8); return b


def pile(b, x, y, m, r=.16, zt=-.02, z0=-3.5):
    """Timber fender pile with iron band and slanted head."""
    b.lathe([(r * 1.04, z0), (r, -1.6), (r * .98, zt - .10), (r * .84, zt - .02), (0, zt)], m, 12, x, y); b.lathe([(r + .006, zt - .30), (r + .010, zt - .29), (r + .010, zt - .22), (r + .006, zt - .21)], M.rust, 12, x, y)
    for z in (-.42, -1.9): b.tube([(x - r - .01, .08, z), (x - r - .01, y, z), (x - .10, y - r - .005, z), (x + .10, y - r - .005, z), (x + r + .01, y, z), (x + r + .01, .08, z)], .018, M.rust, 5)


# ==================================================================================================== halls
def uvbrick(name, a='#97543c', b_='#6f3a2c', mortar='#a3947f', w=.24, h=.075, seed=0):
    """Bricks laid in the uv plane (metres): arches, chimneys."""
    def f(q): q2 = S.Q(q.P, q.N, q.NG, q.uv, q.rnd, q.ao, q.edge, q.up); q2.u, q2.v = q.uv[:, 0], q.uv[:, 1]; c, hh, _ = S._brick(q2, w, h, .012, a, b_, mortar, seed); c, _d = weather(q, c, .7, 0, seed); return dict(c=c, h=hh, paint=0.0, rough=.9)
    return Mat(name, f, avg=C(a) * .85, rough=.9)


def archring(b, xa, xb, zs, rise, y, m, w=.26, d=.035, n=10):
    """Ring of standing bricks above an arched opening."""
    P = arch_pts(xa, xb, zs, rise, n); c = np.array([(xa + xb) / 2, 0]); R = ((xb - xa) ** 2 / 4 + rise ** 2) / (2 * rise); c = np.array([(xa + xb) / 2, zs + rise - R]); run = 0; sid = b._sid(); O = [tuple(c + (np.array(p) - c) * (R + w) / R) for p in P]
    for i in range(len(P) - 1):
        L = math.hypot(P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1]); b.face([(P[i][0], y - d, P[i][1]), (P[i + 1][0], y - d, P[i + 1][1]), (O[i + 1][0], y - d, O[i + 1][1]), (O[i][0], y - d, O[i][1])], m, [(0, run), (0, run + L), (w * .95, run + L), (w * .95, run)], .5); b.quad((O[i][0], y - d, O[i][1]), (O[i + 1][0], y - d, O[i + 1][1]), (O[i + 1][0], y, O[i + 1][1]), (O[i][0], y, O[i][1]), m, smooth=sid); b.quad((P[i + 1][0], y - d, P[i + 1][1]), (P[i][0], y - d, P[i][1]), (P[i][0], y, P[i][1]), (P[i + 1][0], y, P[i + 1][1]), m, smooth=sid); run += L


def panes(name, nu, nv, seed=0, broken=.08, board=.05, dust=.6, a='#22303a', b_='#5d7a86'):
    """Factory glazing in the uv plane 0..1: nu × nv panes, each a little different; some broken, patched or painted over."""
    A, B2 = C(a), C(b_)

    def f(q):
        u, v = np.clip(q.uv[:, 0], 0, .9999) * nu, np.clip(q.uv[:, 1], 0, .9999) * nv; i, j = np.floor(u), np.floor(v); k = (q.rnd * 9973).astype(int); r1, r2, r3 = rand(i, j, k, seed=seed + 1), rand(i, j, k, seed=seed + 2), rand(i, j, k, seed=seed + 3); fu, fv = u - i, v - j; n = q.fbm(3, 4, .6, seed + 4); n2 = q.fbm(13, 4, .62, seed + 5)
        c = mix(sc(A, .7 + .6 * r1), B2, np.clip(.15 + .55 * r2 * (.4 + .6 * fv) + .2 * (n - .5), 0, 1)); d = np.clip(step(.5 * n + .5 * n2, .38, .66) * dust + step(np.minimum(np.minimum(fu, 1 - fu), np.minimum(fv, 1 - fv)), .16, 0) * .35 * dust, 0, .8); c = mix(c, C('#8d8b7f') * .8, d * .8); w = np.abs(((fu - .5) * np.cos(r1 * 9) + (fv - .5) * np.sin(r1 * 9))) + (n2 - .5) * .7
        br = (r3 < broken); hole = br * step(w, .30, .22); c = mix(c, C('#0c0e10'), hole); c = mix(c, C('#c8d6da') * .8, br * step(np.abs(w - .27), .035, .01) * .7); bo = (r3 > 1 - board); c = np.where(bo[:, None], sc(mix(C('#8a7a62'), C('#6f7a7c'), (r1 > .5) * 1.0), .75 + .5 * n2), c); return dict(c=c, h=np.where(bo, .004, 0) - .0 * n, paint=0.0, rough=np.where(bo | (hole > .5), .9, .16 + .5 * d))
    return Mat(name, f, avg='#46555c', rough=.2, spec=.5, coat=.7)


def factory_window(b, xa, xb, za, zb, rise, y, gl, m, nu=4, nv=6, bar=.032, open_=None):
    """Steel window with real glazing bars behind an arched opening (hole of B.wall with the same rise)."""
    P = arch_pts(xa, xb, zb - rise, rise, 8); b.face([(xa, y, za), (xb, y, za)] + [(x, y, z) for x, z in P[::-1]], gl, [(0, 0), (1, 0)] + [((x - xa) / (xb - xa), (z - za) / (zb - za)) for x, z in P[::-1]], b.r.random()); zt = lambda x: float(np.interp(x, [p[0] for p in P], [p[1] for p in P])); t = .045
    for i in range(nu + 1): x = xa + (xb - xa) * i / nu; w = bar if 0 < i < nu else bar * 1.3; x = min(max(x, xa + w / 2), xb - w / 2); b.box(x - w / 2, x + w / 2, y - t, y, za, zt(x) + .01, m, 'btu')
    for j in range(nv): z = za + (zb - za) * j / nv; w = bar if j else bar * 1.6; b.box(xa, xb, y - t * .9, y, z, z + w, m, 'blr')
    for (x0, z0), (x1, z1) in zip(P, P[1:]): b.quad((x0, y - t, z0 - .045), (x1, y - t, z1 - .045), (x1, y - t, z1 + .01), (x0, y - t, z0 + .01), m)


def downpipe(b, x, y, zt, zb=-.2, m=None, r=.055, hopper=True):
    m = m or M.gal; b.tube([(x, y - .10, zt), (x, y - .10, zb)], r, m, 8)
    if hopper: b.prism([(x - .09, zt - .02), (x + .09, zt - .02), (x + .15, zt + .16), (x + .15, zt + .26), (x - .15, zt + .26), (x - .15, zt + .16)], y - .24, y, m)
    for z in np.arange(zt - .5, max(zb, 0) + .3, -1.35): b.box(x - r - .02, x + r + .02, y - .165, y, z - .02, z + .02, m, 'b')


def louver(b, x, z, r, y, m, ring):
    """Round ventilation opening with slats."""
    with b.at(x, y, z, rx=90): b.lathe([(r + .10, 0), (r + .10, .05), (r, .05), (r, 0)], ring, 20); b.lathe([(r, .004), (0, .004)], M.dark, 16)
    for i in range(5): zz = z - r * .72 + i * r * .36; w = math.sqrt(max(0, r * r - (zz - z) ** 2)) * .97; b.quad((x - w, y - .045, zz - .05), (x + w, y - .045, zz - .05), (x + w, y - .004, zz + .06), (x - w, y - .004, zz + .06), m)


def propeller(b, x, y, z, R, m, blades=4, a0=0):
    """Ship's propeller, axis along the local z."""
    b.lathe([(.16 * R, -.16 * R), (.20 * R, 0), (.17 * R, .22 * R), (.09 * R, .32 * R), (0, .33 * R)], m, 14, x, y, z)
    with own(b, 92): b.lathe([(0, z - .16 * R), (.16 * R, z - .16 * R)], M.dark, 14, x, y)
    for i in range(blades):
        t0 = math.radians(a0 + 360 * i / blades)
        def f(u, v, t0=t0): r = R * (.15 + .85 * v); w = (.62 + .38 * math.sin(math.pi * v ** .8)) * (1 if v < .8 else math.sqrt(max(.04, 1 - ((v - .8) / .205) ** 2))); t = t0 + (u - .5) * w * 1.25 + .16 * v; return (x + r * math.cos(t), y + r * math.sin(t), z + (u - .5) * R * .42 * (1 - .55 * v) + .03 * R)
        for sg in (-1, 1): b.sheet(lambda u, v, sg=sg, f=f: (lambda p: (p[0], p[1], p[2] + sg * .004 * R))(f(u if sg < 0 else 1 - u, v)), 4, 7, m)


def stork(b, x, y, z, s=1.0, rot=0):
    """White stork standing in its nest."""
    w, k, o = S.flat('l_stork_w', '#f1eee6', .8, vary=.08, dirt=.1), S.flat('l_stork_k', '#222326', .7), S.flat('l_stork_o', '#d5482a', .6)
    with b.at(x, y, z, rot=rot, scale=s): b.tube([(-.42, 0, .50), (-.24, 0, .56), (0, 0, .60), (.17, 0, .66), (.24, 0, .78), (.25, 0, .92), (.31, 0, 1.0), (.36, 0, 1.0)], [.02, .09, .135, .10, .055, .04, .05, .015], w, 8); b.tube([(.35, 0, 1.0), (.58, 0, .95)], [.018, .004], o, 5); b.tube([(-.46, -.05, .47), (-.20, -.10, .57), (.05, -.12, .62)], [.012, .055, .02], k, 6); b.tube([(-.46, .05, .47), (-.20, .10, .57), (.05, .12, .62)], [.012, .055, .02], k, 6); [b.tube([(.02, sy * .05, .50), (.0, sy * .05, .26), (.03, sy * .05, 0)], .011, o, 4) for sy in (-1, 1)]


def standout(b, x, y0, y1, z0, z1, art, name, bracket=True, age=.4):
    """Sign plate at right angles to a front (y0 < y1 <= 0): the upright camera reads it from the left."""
    b.box(x - .02, x + .02, y0, y1, z0, z1, M.black, 'fbut'); b.quad((x - .022, y1, z0), (x - .022, y0, z0), (x - .022, y0, z1), (x - .022, y1, z1), S.printed(name, art.lin(), age), .5)
    with own(b, 99): b.box(x - .02, x + .02, y0, y1, z0, z1, M.black, 'lrbu')
    if bracket: b.tube([(x, 0, z1 + .10), (x, y0 - .06, z1 + .10)], .022, M.black, 6, caps=True); b.tube([(x, 0, z1 + .55), (x, (y0 + y1) / 2, z1 + .10)], .012, M.black, 4); [b.box(x - .008, x + .008, y - .012, y + .012, z1, z1 + .10, M.black) for y in (y0 + .08, y1 - .08)]; b.box(x - .04, x + .04, -.02, 0, z1 + .02, z1 + .62, M.black, 'b')


def gear_ad():
    """Old painted advert of the boiler shop on its brick side wall."""
    a = Art(2.30, 3.9, 130, '#28594f', ss=2); c, y = '#efe2c0', '#e2a63a'; a.rect(.05, .05, 2.25, 3.85, c, .03); a.rect(.09, .09, 2.21, 3.81, '#28594f', .02); a.rect(.13, .13, 2.17, .62, c); a.text('1931\u2019DEN BERİ', 1.15, .375, .34, '#28594f', 'BarlowCondensed-700', max_width=1.9)
    a.text('KAZAN', 1.15, 3.42, .62, c, 'BarlowCondensed-800i', spacing=.04, max_width=1.95); a.text('ATÖLYESİ', 1.15, 2.98, .36, y, 'BarlowCondensed-700', spacing=.05, max_width=1.95); a.line([(.25, 2.76), (2.05, 2.76)], .025, c)
    cx, cy = 1.15, 1.72
    for i in range(14): t = i * math.pi / 7; a.poly([(cx + r_ * math.cos(t + d), cy + r_ * math.sin(t + d)) for r_, d in ((.80, -.14), (.95, -.09), (.95, .09), (.80, .14))], c)
    a.disc(cx, cy, .82, c); a.disc(cx, cy, .62, '#28594f'); a.poly(curve([(cx, cy + .52), (cx + .16, cy + .22), (cx + .36, cy + .02), (cx + .30, cy - .32), (cx, cy - .48), (cx - .30, cy - .32), (cx - .34, cy + .0), (cx - .20, cy + .16), (cx - .10, cy + .08)], 8, True), y); a.poly(curve([(cx + .02, cy + .14), (cx + .16, cy - .10), (cx + .12, cy - .34), (cx - .06, cy - .40), (cx - .18, cy - .22), (cx - .08, cy - .06)], 8, True), c); return a.lin()


def warehouse_a():
    """Old boiler shop: brick hall with four saw teeth (glazing faces left), arched steel windows, sliding gate, chimney with a stork's nest."""
    b = B('warehouse_a', 301); W, D, E, T_, bay = 16.0, 9.0, 5.85, 8.0, 4.0; r = b.r; low = 6.2; n, n2 = Art(2.9, .8, 120), Art(3.2, .8, 120); n.text('KAZAN', 1.45, .40, .80, '#e9e2d2', 'BarlowCondensed-700', spacing=.10); n2.text('ATÖLYESİ', 1.6, .40, .80, '#e9e2d2', 'BarlowCondensed-700', spacing=.05, max_width=3.1); g = _tag('RÜZGÂR BİZDEN', 'wa', 3.3, .95, ('#ffe27a', '#ff9d3d', '#e0523a')); gate_n = Art(1.0, 1.0, 120); gate_n.text('3', .5, .5, 1.0, '#e9e2d2', 'BarlowCondensed-700')
    dr = [(x, z, L, w, .75) for x, z, L, w in [(4.45, 5.6, 3.2, .10), (8.45, 5.6, 2.6, .10), (12.45, 5.6, 3.0, .12), (.9, 1.32, .8, .05), (2.9, 1.32, .7, .05), (9.0, 1.32, .8, .05), (13.4, 1.32, .8, .06), (15.0, 1.32, .7, .05), (5.3, 4.2, .9, .04)]]
    br = over(S.brick('wa_br', '#9d5a40', '#73402f', '#a59681', dirt=.7, seed=302), 'wa_brick', [(n.lin(), 'f', 4.75, 7.65, 4.62, 5.42), (n2.lin(), 'f', 8.62, 11.68, 4.62, 5.42), (g, 'f', 12.35, 15.65, .20, 1.15)], cracks=.4, drops=dr, moss=.30, seed=302, stain='#4d3d30'); side = over(S.brick('wa_brs', '#9d5a40', '#73402f', '#a59681', dirt=.8, seed=303), 'wa_bricks', [(gear_ad(), 'l', -5.66, -3.36, 1.13, 5.08)], cracks=.5, moss=.35, seed=303); ub = uvbrick('wa_ub', '#8f4b35', '#643325', seed=304); st = S.stone('wa_st', 'smooth', ('#a39c8c', '#bdb5a2'), seed=305, dirt=.7); base = S.stone('wa_base', 'ashlar', ('#938c7e', '#7f796d', '#a29a8a'), size=.66, course=.34, seed=306, moss=.2, dirt=.8); steel = paint('wa_steel', '#4d6a5f', .75, 307, 0, side='u', age=.7); gl = panes('wa_gl', 4, 6, 308, .10, .08); gl2 = panes('wa_gl2', 8, 3, 309, .05, .04, .8); gate = paint('wa_gate', '#476b7c', .95, 310, 0, [(gate_n.lin(), 'f', 5.05, 6.05, 1.9, 2.9)], drops=[(x, 3.7, 1.2, .04, .7) for x in (4.6, 5.4, 6.2, 6.9)], side='f', plates=1.25, low=.5, age=.8)
    win = [(xa, xa + 2.3, 1.35, 4.25, .42) for xa in (.85, 8.85, 12.85)]; go = (5.35, 7.55, 0, 3.55); top = []
    for i in range(4): top += [(i * bay, T_), ((i + 1) * bay, low)]
    b.wall(0, W, 0, E, 0, win + [go], br, .34, br, [(0, E)] + top + [(W, E)]); b.quad((0, -.06, -4), (W, -.06, -4), (W, -.06, 0), (0, -.06, 0), base, .5); b.quad((0, -.06, -4), (0, -.06, 0), (0, D, 0), (0, D, -4), base, .5); 
    with b.at(0, D, 0, rot=-90):                                              # left side: two real windows, the old advert between them, plinth, lamp, steam pipe
        sw = [(.42, 2.42, 1.35, 4.35, .38), (6.52, 8.36, 1.35, 4.35, .34)]; b.wall(0, D, 0, E, 0, sw, side, .34, side)
        for (xa, xb, za, zb, rise), g_ in zip(sw, (gl, gl)): archring(b, xa, xb, zb - rise, rise, 0, ub); b.bevbox(xa - .12, xb + .12, -.12, .34, za - .13, za, st, .02, 'b'); factory_window(b, xa, xb, za, zb, rise, .22, g_, steel)
        b.prism([(0, 0), (0, .56), (-.10, .46), (-.10, 0)], 0, D, base, axis='x', smooth=0); lampion(b, 4.52, -.02, 5.32, .7)
        b.box(3.30, 3.36, -.05, 0, 1.12, 5.10, st, 'b'); b.box(5.66, 5.72, -.05, 0, 1.12, 5.10, st, 'b'); b.box(3.26, 5.76, -.09, 0, 5.08, 5.18, st, 'b'); b.box(3.26, 5.76, -.09, 0, 1.04, 1.13, st, 'b')
        pz = S.cloth('l_lag', '#cfc8b6', '#b9b19d', 'stripe', 6, 3); b.tube(sm([(2.78, .1, 4.9), (2.78, -.26, 4.9), (2.78, -.26, 4.6), (2.78, -.26, .75), (2.78, .1, .75)], 3), .10, pz, 9); [b.box(2.65, 2.91, -.30, 0, z, z + .05, M.steel, 'b') for z in (1.3, 2.6, 3.9)]
        b.tube([(6.18, -.05, .1), (6.18, -.05, 5.4)], .03, M.gal, 6); b.box(6.0, 6.36, -.16, 0, 1.45, 1.95, M.grey, 'b')
    for x0, x1 in ((0, go[0] - .15), (go[1] + .15, W)): b.prism([(0, 0), (0, .56), (-.10, .46), (-.10, 0)], x0, x1, base, axis='x', smooth=0)
    for i in range(5): xc = min(max(i * bay, .28), W - .28); b.box(xc - .28, xc + .28, -.14, 0, .5, E - .28, br, 'btu'); b.box(xc - .32, xc + .32, -.19, 0, E - .28, E - .16, st, 'b'); b.box(xc - .34, xc + .34, -.17, 0, .46, .56, st, 'b')
    b.box(-.09, W, -.09, 0, E - .16, E - .02, br, 'br'); b.box(-.13, W + .04, -.13, 0, E - .02, E + .08, st, 'b'); [b.box(x, x + .11, -.085, 0, E - .32, E - .16, br, 'bt') for x in np.arange(.72, W - .6, .23) if all(abs(x + .055 - k * bay) > .40 for k in range(5))]
    for i, (xa, xb, za, zb, rise) in enumerate(win):
        archring(b, xa, xb, zb - rise, rise, 0, ub); b.bevbox(xa - .12, xb + .12, -.10, .34, za - .12, za, st, .02, 'b'); factory_window(b, xa, xb, za, zb, rise, .24, gl, steel)
        if i == 1: [b.quad((xa + .02, .19 - .01 * j, za + .1 + j * .30), (xb - .02, .19 - .01 * j, za + .06 + j * .30), (xb - .02, .19 - .01 * j, za + .33 + j * .30), (xa + .02, .19 - .01 * j, za + .37 + j * .30), M.plank) for j in range(3)]
    for i in range(4): louver(b, i * bay + .98, 6.93, .36, 0, steel, st)
    # roof: teeth
    rs = clad(paint('wa_roof', '#8d8f8c', .9, 311, 0, side='t', age=.9), 'wa_roof2', .076, .018, 'x'); fr = steel
    for i in range(4):
        xa, xb = i * bay, (i + 1) * bay; b.quad((xa - .10, .12, T_ + .06), (xb, .12, low + .10), (xb, D, low + .10), (xa - .10, D, T_ + .06), rs, .5); beam(b, (xa - .05, .16, T_ + .02), (xb - .02, .16, low + .06), .46, .11, st); b.box(xa - .16, xa + .02, -.12, D, T_ - .02, T_ + .09, M.gal); z0, z1 = (E + .1 if i == 0 else low + .16), T_ - .03
        for k in range(3): ya, yb = .32 + k * 2.9, .32 + (k + 1) * 2.9; b.quad((xa + .02, yb, z0), (xa + .02, ya, z0), (xa + .02, ya, z1), (xa + .02, yb, z1), gl2)
        for y in np.arange(.32, D, .725): b.box(xa - .03, xa + .02, y - .02, y + .02, z0, z1, fr, 'rtu')
        for z in (z0, (z0 + z1) / 2, z1 - .05): b.box(xa - .035, xa + .02, .30, D, z, z + .05, fr, 'rbt')
        b.box(xa - .03, xa + .30, -.02, .32, (low - .25) if i else E + .08, T_, br, 'tu')
    # gate: rail, leaf pushed to the left, dark hall behind
    b.quad((go[0], 2.4, 0), (go[1], 2.4, 0), (go[1], 2.4, go[3]), (go[0], 2.4, go[3]), S.flat('wa_in', '#1d1a18', .9)); b.quad((go[0], .34, 0), (go[1], .34, 0), (go[1], 2.4, 0), (go[0], 2.4, 0), S.concrete('wa_fl', '#6f6a60', seed=312)); b.quad((go[1], 2.4, 0), (go[1], .34, 0), (go[1], .34, go[3]), (go[1], 2.4, go[3]), side); b.light(6.9, 1.5, 2.6, '#ffc78a', 9, .06)
    ibeam(b, (go[0] - .35, -.02, go[3] + .13), (go[1] + .35, -.02, go[3] + .13), .26, .12, steel); ibeam(b, (4.15, -.24, 3.98), (7.75, -.24, 3.98), .12, .10, M.steel); x0, x1 = 4.28, 6.62
    b.box(x0, x1, -.20, -.13, .06, 3.74, gate); [b.box(x, x + .07, -.225, -.20, .06, 3.74, gate, 'b') for x in (x0, (x0 + x1) / 2 - .035, x1 - .07)]; [b.box(x0 + .07, x1 - .07, -.222, -.20, z, z + .07, gate, 'blr') for z in (.06, 1.28, 2.50, 3.67)]
    for x in (x0 + .35, x1 - .35): b.box(x - .03, x + .03, -.27, -.25, 3.62, 4.0, M.steel)
    b.tube([(6.40, -.235, 1.0), (6.40, -.29, 1.02), (6.40, -.29, 1.38), (6.40, -.235, 1.40)], .014, M.steel, 5); [b.box(x - .05, x + .05, -.30, -.10, 0, .10, M.steel) for x in (4.3, 7.4)]
    # hoist beam above the gate
    ibeam(b, (7.15, .1, 4.36), (7.15, -1.75, 4.36), .24, .13, M.yellow); b.box(7.04, 7.26, -1.45, -1.15, 4.02, 4.24, M.yellow); b.tube([(7.15, -1.30, 4.02), (7.15, -1.30, 3.18)], .012, M.steel, 5); b.tube([(7.22, -1.30, 4.02), (7.23, -1.33, 2.6), (7.27, -1.30, 2.5), (7.30, -1.27, 2.62), (7.27, -1.3, 4.02)], .007, M.steel, 4); hook(b, 7.15, -1.30, 3.18, .7)
    for i in (1, 2, 3): downpipe(b, i * bay + .45, 0, 5.36, .1)
    lampion(b, 5.0, -.02, 4.30); lampion(b, 11.95 - .5, -.02, 4.30); b.box(7.72, 8.28, -.30, -.14, 1.10, 1.80, M.red, 'b'); f_ = Art(.5, .64, 220, '#c5372b'); f_.text('YANGIN', .25, .50, .15, '#f1ede2', 'BarlowCondensed-700'); f_.disc(.25, .23, .16, '#f1ede2'); f_.disc(.25, .23, .11, '#c5372b'); f_.disc(.25, .23, .05, '#f1ede2'); b.quad((7.75, -.302, 1.13), (8.25, -.302, 1.13), (8.25, -.302, 1.77), (7.75, -.302, 1.77), S.printed('wa_fire', f_.lin(), .5))
    hs_ = Art(1.0, .72, 200, '#28594f'); hs_.rect(.03, .03, .97, .69, '#efe2c0', .04); hs_.rect(.055, .055, .945, .665, '#28594f', .03); hs_.text('KAZAN', .5, .44, .34, '#efe2c0', 'BarlowCondensed-800i', max_width=.8); hs_.text('ATÖLYESİ', .5, .18, .17, '#e2a63a', 'BarlowCondensed-700', max_width=.8); standout(b, .28, -1.30, -.30, 3.35, 4.07, hs_, 'wa_hang')
    # propeller, gas bottles, drums before the wall
    br_ = S.metal('l_bronze', '#b98a48', .12, 21, gloss=.32)
    with b.at(11.25, -.52, .80, rot=8, rx=74): propeller(b, 0, 0, 0, .84, br_, 4, 45)
    b.box(10.85, 11.7, -.75, -.32, 0, .10, M.plank)
    for i, (x, m) in enumerate(((3.42, M.blue), (3.70, M.red))): b.lathe([(.115, 0), (.115, 1.22), (.08, 1.34), (.04, 1.38), (.04, 1.46), (0, 1.47)], m, 10, x, -.30, 0)
    b.tube([(3.26, -.17, .95), (3.26, -.44, .95), (3.86, -.44, .95), (3.86, -.17, .95)], .010, M.steel, 4); drum(b, 13.0, -.55, 0, drum_mat('l_drum_b', '#2f68a8', .7, 41)); drum(b, 13.62, -.45, 0, drum_mat('l_drum_g', '#3b7c5a', .7, 43)); pallet(b, .95, -.62, 0); pallet(b, .97, -.60, .144); weeds(b, 9.9, -.12, 0, 11, .34, 3); weeds(b, 2.3, -.12, 0, 9, .28, 4); weeds(b, 14.9, -.14, 0, 11, .36, 6)
    for y in (.28, 3.0, 6.0): b.box(-.12, 0, y - .28, y + .28, .5, E - .28, side, 'rtu'); b.box(-.17, 0, y - .32, y + .32, E - .28, E - .16, st, 'r')
    b.box(-.09, 0, 0, D, E - .16, E - .02, side, 'rfb'); b.box(-.13, 0, 0, D, E - .02, E + .08, st, 'rf')
    # chimney
    xc, yc, H = 13.3, 6.6, 13.6; pr = [(1.02, 4.0), (.78, H - 1.0), (.88, H - .86), (.88, H - .72), (.98, H - .58), (.98, H - .30), (.80, H - .22)]; N = 14
    for i, ((ra, za), (rb, zb)) in enumerate(zip(pr, pr[1:])):
        sid = b._sid()
        for k in range(N):
            a, c = 2 * math.pi * k / N, 2 * math.pi * (k + 1) / N; b.face([(xc + ra * math.cos(a), yc + ra * math.sin(a), za), (xc + ra * math.cos(c), yc + ra * math.sin(c), za), (xc + rb * math.cos(c), yc + rb * math.sin(c), zb), (xc + rb * math.cos(a), yc + rb * math.sin(a), zb)], ub, [(k * .384, za), (k * .384 + .384, za), (k * .384 + .384, zb), (k * .384, zb)], .5, False, sid)
    for z in (6.9, 8.6, 10.3, 11.9): ra = 1.02 - .24 * (z - 4) / (H - 5) + .012; b.lathe([(ra, z), (ra + .006, z + .01), (ra + .004, z + .09), (ra - .004, z + .10)], M.rust, N, xc, yc)
    nest = S.wood('l_nest', '#7d684c', 'u', 0, .8, 22); q = np.random.default_rng(4); b.lathe([(.80, H - .22), (1.0, H + .02), (1.02, H + .16), (.86, H + .22), (.60, H + .12), (0, H + .10)], nest, 14, xc, yc)
    for i in range(26): a = q.uniform(0, 6.28); e = a + q.uniform(.5, 1.0) * q.choice((-1, 1)); rr = q.uniform(.98, 1.10); z = H + q.uniform(-.06, .20); b.tube([(xc + rr * math.cos(a), yc + rr * math.sin(a), z), (xc + rr * 1.05 * math.cos(e), yc + rr * 1.05 * math.sin(e), z + q.uniform(-.10, .14))], .014, nest, 3)
    stork(b, xc - .1, yc - .1, H + .12, 1.15, 200)
    with own(b, 83):
        k_ = .10; side2 = over(S.brick('wa_brr', '#9d5a40', '#73402f', '#a59681', dirt=.8, seed=313), 'wa_brickr', cracks=.5, moss=.35, side='r', drops=[(y, z, l, w_, .7) for y, z, l, w_ in ((1.5, 1.3, .8, .06), (3.2, 5.6, 2.6, .10), (5.9, 5.6, 2.2, .08), (7.4, 1.3, .9, .06))], seed=313, stain='#4d3d30')
        with b.at(W, 0, 0, rot=90):                                           # right side: two windows between three piers, plinth, cornice, a flue pipe
            sw = [(.92, 2.82, 1.35, 4.35, .36), (5.90, 7.90, 1.35, 4.35, .38)]; b.wall(0, D, 0, E, k_, sw, side2, .26, side2, [(0, low + .08), (D, low + .08)])
            for xa, xb, za, zb, rise in sw: archring(b, xa, xb, zb - rise, rise, k_, ub, d=.05); b.bevbox(xa - .12, xb + .12, -.03, .36, za - .13, za, st, .02, 'b'); factory_window(b, xa, xb, za, zb, rise, .32, gl, steel, 4, 4)
            for x0, x1 in ((0, .56), (4.08, 4.64), (D - .56, D)): b.box(x0, x1, 0, k_, 0, low + .06, side2, 'btu')
            b.box(-.02, D, -.03, k_ + .02, E - .02, E + .08, st, 'bl'); b.box(0, D, -.015, k_, 0, .52, base, 'bu'); b.quad((-.06, -.001, -4), (D, -.001, -4), (D, -.001, 0), (-.06, -.001, 0), base, .5)
            b.tube([(3.42, .16, 4.7), (3.42, .02, 4.7), (3.42, .02, .5)], .055, M.rust, 6); [b.box(3.33, 3.51, -.05, k_, z, z + .05, M.steel, 'b') for z in (1.4, 3.6)]
        b.quad((go[0], .34, 0), (go[0], 2.4, 0), (go[0], 2.4, go[3]), (go[0], .34, go[3]), side); b.quad((go[0], 2.4, go[3]), (go[1], 2.4, go[3]), (go[1], .34, go[3]), (go[0], .34, go[3]), S.flat('wa_in', '#1d1a18', .9)); b.quad((go[0], -.06, .005), (go[1], -.06, .005), (go[1], .36, .005), (go[0], .36, .005), st)
        b.box(W - k_ - .02, W + .03, .02, D, low - .04, low + .13, M.gal, 'l'); b.quad((0, D, -4), (W, D, -4), (W, -.06, -4), (0, -.06, -4), M.dark, .5)
        b.quad((W - .001, -.09, E - .16), (W - .001, 0, E - .16), (W - .001, 0, E - .02), (W - .001, -.09, E - .02), br)
        b.face([(W, D, 0), (0, D, 0), (0, D, E)] + [(x, D, z) for x, z in top] + [(W, D, E)], side2)
    b.extras.update(kind='large', door=6.4, floors=1); return b


def hook(b, x, y, z, s=1.0, m=None):
    """Crane hook with block; z: where the rope ends."""
    m = m or M.yellow; b.bevbox(x - .11 * s, x + .11 * s, y - .07 * s, y + .07 * s, z - .34 * s, z, m, .02 * s); b.tube([(x, y, z - .34 * s), (x, y, z - .46 * s), (x + .09 * s, y, z - .54 * s), (x + .10 * s, y, z - .66 * s), (x, y, z - .74 * s), (x - .10 * s, y, z - .66 * s), (x - .10 * s, y, z - .60 * s)], [.03 * s, .03 * s, .034 * s, .036 * s, .036 * s, .028 * s, .012 * s], M.steel, 7, caps=True)


def lampion(b, x, y, z, out=.75, m=None):
    """Enamel yard lamp on a bent pipe."""
    m = m or M.black; w = S.flat('l_enamel', '#2f6a57', .35, dirt=.2); b.box(x - .06, x + .06, y - .02, y + .02, z - .10, z + .10, m, 'b'); b.tube([(x, y, z), (x, y - out * .4, z + .22), (x, y - out * .8, z + .22), (x, y - out, z + .08)], .018, m, 6); b.lathe([(.21, -.10), (.19, -.06), (.07, .02), (.05, .09), (0, .10)], w, 14, x, y - out, z); b.lathe([(0, -.115), (.06, -.10), (.07, -.06)], M.lamp, 10, x, y - out, z)
    with own(b, 91): b.lathe([(.06, -.064), (.209, -.099)], S.flat('l_enamel_in', '#e4e0d4', .4, dirt=.3), 14, x, y - out, z)


def clad(m, name, pitch=.25, depth=.032, along='x', seam=1.0, screws=0.0):
    """Trapezoid sheeting in relief on a flat face; along: the axis across the ribs ('x', 'y')."""
    def f(q):
        r = m.f(q); a = q.x if along == 'x' else q.y; k = (a / pitch) % 1; t = step(np.abs(k - .5) * 2, .30, .56); c, h = np.array(r['c'], np.float32), np.asarray(r['h'], np.float32) + depth * t; c = sc(c, .90 + .12 * t); w = np.exp(-(((k - .5) * 2 - .62) / .10) ** 2) + .6 * np.exp(-(((k - .5) * 2 + .62) / .10) ** 2); c = sc(c, 1 - .18 * np.clip(w, 0, 1)); j = np.floor(a / (pitch * 4)); c = sc(c, .96 + .08 * rand(j, seed=5)); e = np.abs((a / (pitch * 4)) % 1 - .5) * pitch * 4; c = sc(c, 1 - .35 * step(e, pitch * 2 - .012, pitch * 2 - .002))
        if screws: z = q.z; dz = np.abs((z / screws) % 1 - .5) * screws; s = step(np.hypot((k - .5) * pitch, dz), .020, .012); c = sc(c, 1 - .55 * s); st = step(np.abs(k - .5) * pitch, .016, .004) * step(((z / screws + .5) % 1) * screws, screws - .45, screws) * (((z / screws + .5) % 1) > .5) * step(rand(np.floor(a / pitch), np.floor(z / screws + .5), seed=7), .55, .7); c = mix(c, C('#8b5630') * .9, st * .45)
        r['c'], r['h'] = c, h; return r
    return Mat(name, f, avg=m.avg, rough=m.rough, metal=m.metal, spec=m.spec, coat=m.coat, bump=m.bump)


def rollerdoor(name, color, seed, marks=(), rust=.5):
    """Slatted steel curtain."""
    m = paint(name + '_p', color, rust, seed, 0, marks, side='f', low=.7, age=.8, grain=.5)
    def f(q): r = m.f(q); k = (q.z / .105) % 1; g = np.sin(k * math.pi) ** .6; c = np.array(r['c'], np.float32); r['c'] = sc(c, .74 + .30 * g); r['h'] = np.asarray(r['h'], np.float32) + .014 * g; return r
    return Mat(name, f, avg=m.avg, rough=.5, spec=.45)


def whale():
    """Own design for the shed's left end: a whale leaps out of the strait, a rider jumps over it. 6.6 × 4.1 m, transparent around."""
    a = Art(6.6, 4.1, 115, ss=2); ink, w_ = '#16283d', '#f4efe2'; a.disc(4.35, 2.35, 1.62, '#ffd27a'); a.disc(4.35, 2.35, 1.42, '#ff9a5c')
    for i in range(5): y = 1.05 + i * .24; hw = math.sqrt(max(0, 1.42 ** 2 - (y - 2.35) ** 2)); a.line([(4.35 - hw, y), (4.35 + hw, y)], .075 - .012 * i, '#ffd27a')
    top = [(.95, 1.52), (1.75, 1.62), (2.75, 2.12), (3.85, 2.68), (4.85, 2.80), (5.62, 2.50), (6.02, 1.98)]; bot = [(5.78, 1.72), (5.05, 1.42), (4.10, 1.02), (3.05, .72), (1.95, .98), (1.10, 1.32)]; body = curve(top + bot, 12, True); c0 = np.array([3.6, 1.75])
    fl = curve([(1.12, 1.42), (.66, 1.62), (.42, 2.10), (.30, 2.62), (.72, 2.42), (.98, 2.06), (1.28, 1.96), (1.70, 2.12), (1.98, 1.98), (1.62, 1.70)], 8, True)
    for e, col in ((.075, ink), (0, '#245a83')):
        for P in (fl, body): q = np.array(P); d = np.roll(q, -1, 0) - np.roll(q, 1, 0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; n_ = np.column_stack([d[:, 1], -d[:, 0]]) * (1 if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) > 0 else -1); a.poly([tuple(v) for v in q + n_ * e], col)
    be = curve([(5.98, 1.96), (5.3, 1.86), (4.5, 1.60), (3.6, 1.20), (2.7, 1.02), (1.95, 1.02)], 10); a.poly(be + curve([(1.95, .98), (3.05, .74), (4.10, 1.04), (5.05, 1.44), (5.78, 1.74)], 10), w_)
    for k in range(1, 5): f = k / 5; lo_ = curve([(2.4, .90), (3.05, .74), (4.10, 1.04), (5.05, 1.44), (5.74, 1.74)], 10); up_ = curve([(2.4, 1.0), (3.6, 1.20), (4.5, 1.60), (5.3, 1.86), (5.94, 1.95)], 10); m_ = min(len(lo_), len(up_)); a.line([(lo_[i][0] * (1 - f) + up_[i][0] * f, lo_[i][1] * (1 - f) + up_[i][1] * f) for i in range(4, m_ - 3)], .020, '#9fb7c4')
    a.line(curve([(1.9, 1.66), (2.9, 2.08), (3.9, 2.52), (4.8, 2.62)], 10), .05, '#4f93b8'); a.disc(5.02, 2.02, .105, w_); a.disc(5.04, 2.02, .075, ink); a.disc(5.07, 2.05, .025, w_)
    fin = curve([(4.35, 1.50), (4.10, 1.02), (3.62, .52), (3.42, .42), (3.52, .92), (3.86, 1.36)], 8, True); a.poly([(x + (.04 if x > 3.8 else -.05), y - .03) for x, y in fin], ink); a.poly(fin, '#1b4566')
    for dx, h_ in ((-.24, .50), (0, .74), (.24, .50)): a.line(curve([(4.62, 2.86), (4.62 + dx * .3, 2.86 + h_ * .7), (4.62 + dx * 1.3, 2.86 + h_), (4.62 + dx * 2.2, 2.86 + h_ * .72)], 8), .065, w_)
    for x, y, r_ in ((2.0, 2.55, .05), (2.45, 2.85, .035), (1.55, 2.9, .04), (5.9, 3.1, .045), (6.15, 2.7, .03)): a.disc(x, y, r_, w_)
    # rider over its back
    wx, wy, r_ = 2.55, 2.72, .27; wb = (wx + .66, wy + .30); g = lambda pts, w: (a.line(pts, w, ink))
    for x, y in ((wx, wy), wb): a.ring(x, y, r_ + .035, .075, ink); a.ring(x, y, r_ - .06, .018, w_); a.disc(x, y, .045, ink)
    bb = (wx + .30, wy + .04); se = (wx + .14, wy + .42); hd = (wx + .52, wy + .60); g([(wx, wy), bb, hd, se, bb], .045); g([(wx, wy), se], .035); g([wb, hd, (hd[0] - .04, hd[1] + .10)], .05); g([bb, (bb[0] + .10, bb[1] - .02)], .06)
    hip, sh, hn = (wx - .02, wy + .62), (wx + .28, wy + .98), (hd[0] - .02, hd[1] + .10); g([hip, sh], .17); a.line([hip, sh], .10, '#e0513a'); g([sh, (wx + .52, wy + .86), hn], .085); g([hip, (wx + .30, wy + .50), (bb[0] + .06, bb[1] + .02)], .11); a.disc(wx + .42, wy + 1.16, .135, ink); a.disc(wx + .43, wy + 1.17, .095, '#ffcf4a'); a.line([(wx + .44, wy + 1.13), (wx + .56, wy + 1.15)], .045, ink)
    for y, amp, ph, c, f_ in ((.62, .10, .2, '#4fb0cf', w_), (.40, .10, 2.2, '#2a7aad', '#8fd4e8'), (.17, .07, 4.1, '#1b4a7c', '#4b9fcb')): q = [(x, y + amp * math.sin(x * 2.5 + ph) + .03 * math.sin(x * 6 + ph)) for x in np.linspace(.0, 6.6, 160)]; a.poly([(x, z + .045) for x, z in q] + [(6.6, 0), (0, 0)], ink); a.poly(q + [(6.6, 0), (0, 0)], c); a.line([(x, z - .06) for x, z in q[2:-2]], .035, f_)
    emblem(a, 'marti', .95, 3.45, .30, w_); emblem(a, 'marti', 1.75, 3.75, .19, w_); return a.lin()


def warehouse_b():
    """Corrugated harbour shed: gable front with canopy, three roller doors (one half open), roof with skylights and vents. Walls take the paint."""
    b = B('warehouse_b', 321); W, D, E, R_ = 18.0, 11.0, 6.3, 7.9; r = b.r; a = Art(18, 7.9, 60); wv = curve([(-.5, 5.35), (2, 5.75), (4.6, 5.20), (7.2, 5.70), (10, 5.25), (12.8, 5.75), (15.6, 5.25), (18.5, 5.7)], 10)
    for dy, w, al in ((0, .30, '#f4f0e6'), (-.38, .10, '#f4f0e6')): a.line([(x, z + dy) for x, z in wv], w, al)
    t = Art(6.0, 1.5, 90); t.text('DEPO 2', 3.0, .72, 1.45, '#f4f0e6', 'BarlowCondensed-800i', spacing=.10); N = [Art(1.0, 1.4, 110) for _ in range(3)]; [q.text(str(i + 1), .5, .68, 1.45, '#f4f0e6', 'BarlowCondensed-800i') for i, q in enumerate(N)]
    xd = [(1.7, 5.3), (7.2, 10.8), (12.7, 16.3)]; hd = 4.2; nx = [.78, 6.28, 11.78]; marks = [(a.lin(), 'f', 0, 18, 0, 7.9, 2.0), (t.lin(), 'f', 6.0, 12.0, 6.02, 7.52)] + [(q.lin(), 'f', x - .42, x + .42, 2.5, 3.68) for q, x in zip(N, nx)]
    dr = [(x, z, L, w, .8) for x, z, L, w in zip(r.uniform(.3, 17.7, 26), r.choice([4.95, 6.2, 5.6], 26), r.uniform(.4, 1.6, 26), r.uniform(.02, .06, 26))]
    wall = clad(paint('wb_wall', WHITE, .5, 322, 1.0, marks, [(5.9, .9, .3, .3, .06), (11.5, .7, .4, .3, .05), (17.0, 1.0, .3, .4, .06)], dr, 'f', low=1.0, age=.8, grain=.4), 'wb_wall2', .25, .034, 'x', screws=1.45); side = clad(paint('wb_side', WHITE, .6, 323, 1.0, [(whale(), 'l', -10.72, -4.12, .72, 4.82)], (), [(y, 6.1, 1.3, .05, .8) for y in (1.2, 4.4, 7.0, 9.3)], 'l', low=1.0, age=.9, grain=.4), 'wb_side2', .25, .034, 'y', screws=1.45); roof = clad(paint('wb_roof', '#b0b1ab', .8, 324, 0, side='t', age=.9, grain=.35), 'wb_roof2', .25, .03, 'y'); trim = paint('wb_trim', '#2b3d4a', .5, 325, 0, side='u', age=.6); conc = over(S.concrete('wb_c', '#a39e93', stain=.8, seed=326), 'wb_c1', cracks=.6, tyres=0, moss=.2, seed=326)
    hz = hazard('l_hz1', seed=1); poly_ = S.flat('wb_poly', '#c9cdb4', .3, vary=.15, spec=.6, dirt=.6)
    # walls on a concrete plinth; front with door openings and a flat gable
    p0 = .55; holes = [(x0, x1, 0, hd) for x0, x1 in xd]; b.wall(0, W, p0, E, 0, [(x0, x1, p0 - .01, hd) for x0, x1 in xd] + [(6.62, 7.0, 9.0, 9.1)][:0], wall, .12, trim, [(0, E), (W / 2, R_), (W, E)]); b.quad((0, D, p0), (0, 0, p0), (0, 0, E), (0, D, E), side, .5)
    xs = [0] + [v for q in xd for v in q] + [W]
    for i in range(0, 8, 2): b.box(xs[i] - (.06 if i == 0 else 0), xs[i + 1], -.06, .1, 0, p0, conc, 'bu' + ('l' if i == 0 else ''))
    b.quad((-.06, -.06, -4), (W, -.06, -4), (W, -.06, 0), (-.06, -.06, 0), conc, .5); b.quad((-.06, D, -4), (-.06, -.06, -4), (-.06, -.06, p0), (-.06, D, p0), conc, .5); b.quad((-.06, -.06, p0), (0, -.06, p0), (0, D, p0), (-.06, D, p0), conc)
    # roof with verge, skylights, vents
    sl = (R_ - E) / (W / 2); ov = .35; zr = lambda x: E + (W / 2 - abs(x - W / 2)) * sl
    for sx in (0, 1): xa = -ov if sx == 0 else W / 2; xb = W / 2 if sx == 0 else W + ov; za, zb = (E - ov * sl + .10, R_ + .10) if sx == 0 else (R_ + .10, E - ov * sl + .10); b.quad((xa, -.30, za), (xb, -.30, zb), (xb, D, zb), (xa, D, za), roof, .5); beam(b, (xa, -.31, za - .10), (xb, -.31, zb - .10), .06, .30, trim); b.quad((xb, -.28, zb - .02), (xa, -.28, za - .02), (xa, 0, za - .02), (xb, 0, zb - .02), trim)
    for x0, x1 in ((2.2, 6.8),):
        for y in (1.6, 5.2, 8.8): b.quad((x0, y - .5, zr(x0) + .14), (x1, y - .5, zr(x1) + .14), (x1, y + .5, zr(x1) + .14), (x0, y + .5, zr(x0) + .14), poly_, .5)
    for x, y in ((8.7, 2.0), (8.7, 6.0)): turbine(b, x, y, R_ + .05, .42)
    b.tube([(W / 2, -.28, R_ + .13), (W / 2, D, R_ + .13)], .10, trim, 6); b.box(-ov - .12, -ov + .04, -.3, D, E - .22, E - .04, trim, 'r')
    downpipe(b, .12, -.02, E - .35, .1, trim, .06, False); downpipe(b, W - .12, -.02, E - .35, .1, trim, .06, False)
    # canopy: steel frame with corrugated sheet, ties, lamps below
    zc = 4.82; cs = clad(paint('wb_can', '#b9b7ae', .8, 327, 0, side='t', age=.8, grain=.4), 'wb_can2', .2, .025, 'x'); b.quad((.5, -1.75, zc - .16), (W - .5, -1.75, zc - .16), (W - .5, .0, zc + .06), (.5, .0, zc + .06), cs, .5); b.box(.5, W - .5, -1.80, -1.74, zc - .34, zc - .14, trim); b.quad((W - .5, -1.75, zc - .18), (.5, -1.75, zc - .18), (.5, 0, zc + .04), (W - .5, 0, zc + .04), trim)
    for x in np.linspace(.56, W - .56, 7): beam(b, (x, -1.75, zc - .22), (x, 0, zc - .02), .07, .10, trim); b.tube([(x, -1.68, zc - .14), (x, -.02, zc + 1.0)], .016, M.steel, 5); b.box(x - .07, x + .07, -.03, 0, zc + .92, zc + 1.08, trim, 'b')
    lm = S.flat('l_tubelamp', '#fbf7e6', .4, dirt=0, emit=1.2)
    for x0, x1 in xd: xm = (x0 + x1) / 2; b.box(xm - .6, xm + .6, -1.05, -.90, zc - .20, zc - .12, M.white, 'b'); b.box(xm - .56, xm + .56, -1.03, -.92, zc - .225, zc - .20, lm, 't')
    # doors
    g1 = _tag('RAMPA!', 'wb', 3.3, 1.5, ('#8ff0d0', '#28b6a8', '#1c6fa0')); cols = [('wb_d1', '#9aa3a6', 331, ()), ('wb_d2', '#9aa3a6', 332, ()), ('wb_d3', '#a4a69f', 333, [(g1, 'f', 12.85, 16.1, .45, 2.0)])]
    for (x0, x1), (n_, c_, sd, mk) in zip(xd, cols):
        half = n_ == 'wb_d2'; z0 = 2.35 if half else 0.03; m = rollerdoor(n_, c_, sd, mk, .7); b.quad((x0, .10, z0 + .10), (x1, .10, z0 + .10), (x1, .10, hd), (x0, .10, hd), m, .5); b.box(x0, x1, .05, .13, z0, z0 + .12, hz if half else M.black, 'b'); b.box(x0 - .10, x1 + .10, -.30, .02, hd, hd + .44, trim, 'b')
        for x in (x0, x1): sx = -1 if x == x0 else 1; b.box(min(x, x + sx * .12), max(x, x + sx * .12), -.10, .12, 0, hd, trim, 'bu'); post(b, x + sx * .30, -.62, 1.05)
    # half open bay: dark hall with goods
    x0, x1 = xd[1]; dk = S.flat('wb_in', '#33302c', .9, vary=.2); y2 = 3.4; b.quad((x0, y2, 0), (x1, y2, 0), (x1, y2, 3.2), (x0, y2, 3.2), dk); b.quad((x0, .12, 0), (x1, .12, 0), (x1, y2, 0), (x0, y2, 0), S.concrete('wb_fl', '#8b867c', seed=328)); b.quad((x0, .12, 0), (x0, y2, 0), (x0, y2, 3.2), (x0, .12, 3.2), dk); b.quad((x1, y2, 0), (x1, .12, 0), (x1, .12, 3.2), (x1, y2, 3.2), dk); b.light((x0 + x1) / 2, 1.4, 2.9, '#fff0d0', 12, .08)
    pallet(b, 8.05, 1.1, 0, detail=False); cartons(b, 7.45, .72, .144, 3, 2, 4); pallet(b, 9.5, 1.5, 0, detail=False); cartons(b, 8.9, 1.1, .144, 3, 2, 5, missing=.12); sack(b, 10.35, .9, 0, .55, .5, .55, M_bag(), 10, 3)
    # small door, meter box, conduit, bumpers, clutter
    xa, xb = 5.72, 6.52
    b.box(17.0, 17.6, -.22, 0, 1.3, 2.2, M.grey, 'b'); b.tube([(17.3, -.10, 2.2), (17.3, -.10, 4.7)], .022, M.gal, 5); b.box(17.08, 17.52, -.226, -.22, 1.9, 2.05, hz, 'b')
    for x in (.35, 11.35): drum(b, x, -.52, 0, drum_mat('l_drum_b', '#2f68a8', .7, 41) if x < 1 else drum_mat('l_drum_r', '#b9402f', .7, 42))
    pallet(b, 6.25, -.75, 0, rot=4); pallet(b, 6.25, -.75, .144, rot=2); pallet(b, 6.22, -.77, .288, rot=6); cone(b, 11.85, -1.1, 0)
    for x, sd in ((.9, 2), (17.6, 3), (6.9, 5)): weeds(b, x, -.10, 0, 10, .30, sd)
    # ladder on the left side wall
    with b.at(0, 3.2, 0, rot=-90): ladder(b, 0, 0, .6, E + 1.0, M.yellow, .44, cage=True)
    wg = panes('wb_gl', 6, 2, 329, .06, .05, .7)
    with b.at(0, D, 0, rot=-90):                                              # left end: high windows over the mural, staff door with steps, meter, vent, conduits
        for xa in (.45, 2.75, 5.05): xb, za, zb = xa + 1.95, 5.08, 5.92; b.quad((xa, -.03, za), (xb, -.03, za), (xb, -.03, zb), (xa, -.03, zb), wg); b.box(xa - .06, xa, -.09, 0, za - .06, zb + .06, trim, 'b'); b.box(xb, xb + .06, -.09, 0, za - .06, zb + .06, trim, 'b'); b.box(xa - .10, xb + .10, -.14, 0, zb, zb + .07, trim, 'b'); b.box(xa - .06, xb + .06, -.11, 0, za - .07, za, trim, 'b'); [b.box(xa + 1.95 * i / 6 - .018, xa + 1.95 * i / 6 + .018, -.055, -.03, za, zb, trim, 'btu') for i in range(1, 6)]; b.box(xa, xb, -.055, -.03, (za + zb) / 2 - .018, (za + zb) / 2 + .018, trim, 'b')
        xa, xb, z0 = 8.95, 9.90, .55; db = paint('wb_door', '#2f6d86', .6, 330, 0, side='u', age=.8); b.box(xa, xb, -.05, 0, z0, z0 + 2.12, db, 'b'); [b.box(x, x + .08, -.10, 0, z0, z0 + 2.20, trim, 'b') for x in (xa - .08, xb)]; b.box(xa - .16, xb + .16, -.62, 0, z0 + 2.34, z0 + 2.40, trim); b.box(xa - .08, xb + .08, -.10, 0, z0 + 2.12, z0 + 2.20, trim, 'b'); b.box(xa + .16, xb - .16, -.062, -.05, z0 + 1.15, z0 + 1.85, M.black, 'b'); b.quad((xa + .20, -.064, z0 + 1.19), (xb - .20, -.064, z0 + 1.19), (xb - .20, -.064, z0 + 1.81), (xa + .20, -.064, z0 + 1.81), cabglass()); b.tube([(xb - .12, -.05, z0 + 1.0), (xb - .12, -.11, z0 + 1.0), (xb - .24, -.11, z0 + 1.0)], .014, M.steel, 5)
        b.box(xa - .25, xb + .25, -1.05, -.06, 0, z0, conc, 'blr' + 'u'); [b.box(xb + .25, xb + .25 + .28 * (3 - i), -1.05, -.06, 0, z0 * i / 3, conc, 'bru') for i in (1, 2)] ; [b.tube([(x, -1.0, z0), (x, -1.0, z0 + .95)], .02, M.yellow, 6) for x in (xa - .2, xb + .2)]; b.tube([(xa - .2, -1.0, z0 + .95), (xb + .2, -1.0, z0 + .95)], .02, M.yellow, 6, caps=True); b.tube([(xa - .2, -1.0, z0 + .5), (xb + .2, -1.0, z0 + .5)], .014, M.yellow, 5)
        lampion(b, (xa + xb) / 2, -.02, 3.62, .6, M.steel); b.box(10.30, 10.70, -.18, 0, 1.6, 2.2, M.grey, 'b'); b.tube([(10.5, -.08, 2.2), (10.5, -.08, 5.9)], .022, M.gal, 5); louver(b, 8.55, 5.35, .34, 0, trim, trim); b.box(0, D, -.05, 0, .52, .60, trim, 'bu')
    hs_ = Art(1.15, .80, 200, '#2b3d4a'); hs_.rect(.03, .03, 1.12, .77, '#efeae0', .04); hs_.rect(.055, .055, 1.095, .745, '#2b3d4a', .03); hs_.text('DEPO 2', .575, .47, .40, '#ffcf4a', 'BarlowCondensed-800i', max_width=.95); hs_.text('YÜKLEME', .575, .18, .19, '#efeae0', 'BarlowCondensed-700', max_width=.95); standout(b, .30, -1.45, -.30, 5.30, 6.10, hs_, 'wb_hang')
    with own(b, 84):
        ar = Art(11, 7.9, 60); wr = curve([(-.5, 5.55), (1.6, 5.75), (4.2, 5.20), (6.8, 5.70), (9.4, 5.25), (11.6, 5.7)], 10); [ar.line([(x, z + dy) for x, z in wr], w_, '#f4f0e6') for dy, w_ in ((0, .30), (-.38, .10))]; ar.text('2', 2.0, 2.75, 3.4, '#f4f0e6', 'BarlowCondensed-800i')
        side2 = clad(paint('wb_sider', WHITE, .6, 334, 1.0, [(ar.lin(), 'r', 0, 11, 0, 7.9, 2.0)], [(6.4, .9, .4, .3, .05)], [(y, 6.1, 1.3, .05, .8) for y in (1.0, 3.6, 6.2, 9.1)], 'r', low=1.0, age=.9, grain=.4), 'wb_sider2', .25, .034, 'y', screws=1.45)
        with b.at(W, 0, 0, rot=90):                                           # right side: plinth, high windows, a door to the yard, downpipe
            b.quad((0, 0, p0), (D, 0, p0), (D, 0, E), (0, 0, E), side2, .5); b.quad((-.06, -.06, -4), (D, -.06, -4), (D, -.06, 0), (-.06, -.06, 0), conc, .5); b.quad((-.06, -.06, 0), (D, -.06, 0), (D, -.06, p0), (-.06, -.06, p0), conc, .5); b.quad((-.06, -.06, p0), (D, -.06, p0), (D, 0, p0), (0, 0, p0), conc)
            for xa in (3.9, 6.6): xb, za, zb = xa + 1.95, 4.0, 4.84; b.quad((xa, -.02, za), (xb, -.02, za), (xb, -.02, zb), (xa, -.02, zb), wg); [b.box(x, x + .06, -.08, 0, za - .06, zb + .06, trim, 'btu') for x in (xa - .06, (xa + xb) / 2 - .03, xb)]; b.box(xa - .10, xb + .10, -.12, 0, zb + .06, zb + .12, trim, 'b'); b.box(xa - .06, xb + .06, -.10, 0, za - .07, za, trim, 'b')
            xa, xb = 7.05, 8.0; b.box(xa, xb, -.05, 0, p0, p0 + 2.12, paint('wb_door', '#2f6d86', .6, 330, 0, side='u', age=.8), 'bu'); [b.box(x, x + .08, -.10, 0, p0, p0 + 2.20, trim, 'bu') for x in (xa - .08, xb)]; b.box(xa - .12, xb + .12, -.34, 0, p0 + 2.20, p0 + 2.28, trim, 'b'); [b.box(xa - .1, xb + .1, -.36 + .15 * i, -.06, 0, p0 * (i + 1) / 2 - .02, conc, 'bu') for i in (0, 1)]
            b.tube([(10.6, -.10, E - .3), (10.6, -.10, .6)], .06, trim, 6); b.box(0, D, -.05, 0, .52, .60, trim, 'bu')
        b.quad((W, -.06, -4), (W + .06, -.06, -4), (W + .06, -.06, p0), (W, -.06, p0), conc)
        for x0, x1, z0_, z1_ in ((-ov, 0, E - ov * sl + .02, E + .02), (W, W + ov, E + .02, E - ov * sl + .02)): b.quad((x0, D, z0_), (x1, D, z1_), (x1, -.28, z1_), (x0, -.28, z0_), trim)      # soffits
        b.box(W + ov - .14, W + ov + .02, -.3, D, E - .20, E - ov * sl + .094, trim, 'l'); b.quad((-ov, D, E - ov * sl), (-ov, -.3, E - ov * sl), (-ov, -.3, E - ov * sl + .098), (-ov, D, E - ov * sl + .098), trim)      # gutter, fascia
        b.quad((0, -.006, E - .04), (W / 2, -.006, R_ - .04), (W / 2, -.006, R_ + .085), (0, -.006, E + .085), trim); b.quad((W / 2, -.006, R_ - .04), (W, -.006, E - .04), (W, -.006, E + .085), (W / 2, -.006, R_ + .085), trim)
        for i_, (x0, x1) in enumerate(xd): b.quad((x0, -.06, .006), (x1, -.06, .006), (x1, .14, .006), (x0, .14, .006), conc); i_ != 1 and b.quad((x0, .13, 0), (x1, .13, 0), (x1, .13, .05), (x0, .13, .05), M.black)
        x0, x1 = xd[1]; b.quad((x0, y2, 3.2), (x1, y2, 3.2), (x1, .12, 3.2), (x0, .12, 3.2), dk)
        for x, sg in ((.5, -1), (W - .5, 1)): q = [(x, -1.75, zc - .34), (x, 0, zc + .02), (x, 0, zc + .06), (x, -1.75, zc - .14)]; b.quad(*(q if sg > 0 else (q[1], q[0], q[3], q[2])), trim)
        b.face([(W, D, 0), (0, D, 0), (0, D, E), (W / 2, D, R_), (W, D, E)], side2); b.quad((-.06, D, -4), (W + .06, D, -4), (W + .06, -.06, -4), (-.06, -.06, -4), M.dark, .5)
    b.extras.update(kind='large', door=9.0, floors=1); return b


def M_bag(): return S.cloth('l_bag', '#e6e1d3', '#d6cfbd', 'stripe', 14, 3)


def post(b, x, y, h=1.0, r=.075):
    """Yellow and black steel post."""
    m = once('m_post', lambda: _bands('l_post', '#e9b41f', '#26272a', .22)); b.lathe([(r, 0), (r, h - .03), (r * .8, h), (0, h + .015)], m, 10, x, y, 0); b.lathe([(r + .05, 0), (r + .05, .015), (r, .015)], M.dark, 10, x, y, 0)


def _bands(name, a, c, w, seed=0, rust=.4):
    m = paint(name + '_p', a, rust, 60 + seed, 0, side='u', age=.7); C2 = C(c)
    def f(q): r = m.f(q); k = ((q.z / w) % 2) < 1; r['c'] = np.where((k & (np.asarray(r['rough']) < .8))[:, None], sc(C2, .8 + .5 * q.fbm(7, 3, .6, seed)), r['c']); return r
    return Mat(name, f, avg=m.avg, rough=.5, spec=.4)


def turbine(b, x, y, z, r=.4):
    """Turbine ventilator on a roof."""
    def f(q): u = q.uv[:, 0]; n = q.fbm(9, 3, .6, 2); k = step(u, .66, .74); return dict(c=mix(sc(C('#a9afb1'), .75 + .3 * u + .3 * (n - .5)), C('#17181a'), k), h=-.03 * k, paint=0.0, rough=.45)
    g = M.gal; m = once('turbine', lambda: Mat('l_turbine', f, avg='#7c8183', rough=.45, spec=.7)); b.lathe([(r * .62, -.3), (r * .62, .25)], g, 12, x, y, z); b.lathe([(r * .66, .25), (r * .98, .43), (r * 1.02, .60), (r * .92, .76), (r * .70, .86)], m, 16, x, y, z); b.lathe([(r * .70, .86), (r * .5, .95), (0, .99)], g, 12, x, y, z)


# ==================================================================================================== harbour office, lighthouse, silos, tanks
def signalflags(b, p, q, n=10, w=.42, h=.34, seed=0, sag=.25):
    """String of code flags between two points; they flutter."""
    pal = [('#d8342b', '#f3efe4', 'check'), ('#f2c230', '#2a5ca8', 'band'), ('#2a5ca8', '#f3efe4', 'stripe'), ('#f3efe4', '#d8342b', 'band'), ('#f2c230', '#d8342b', 'stripe'), ('#2a5ca8', '#f2c230', 'check'), ('#d8342b', '#f2c230', 'dots')]; p, q = np.array(p, float), np.array(q, float); at = lambda t: p + (q - p) * t - np.array([0, 0, sag * 4 * t * (1 - t)]); b.tube([at(t) for t in np.linspace(0, 1, 9)], .007, M.rope, 3); L = np.linalg.norm(q - p)
    with b.moving(wind=.55):
        for i in range(n): a, c, k = pal[(i * 3 + seed) % len(pal)]; m = S.cloth(f'l_flag{(i * 3 + seed) % len(pal)}', a, c, k, 2 if k != 'stripe' else 3, 5); t0 = (i + .5) / n; u, v = at(t0 - w / 2 / L), at(t0 + w / 2 / L); d = np.array([0, .03 * (-1) ** i, -h]); b.face([u + d, v + d * np.array((1, -1, 1)), v, u], m, [(0, 0), (1, 0), (1, 1), (0, 1)]); o = np.cross(q - p, (0, 0, 1)); o = -o / max(1e-6, np.linalg.norm(o)) * .005; b.face([u + d + o, u + o, v + o, v + d * np.array((1, -1, 1)) + o], m, [(0, 0), (0, 1), (1, 1), (1, 0)])


def rose():
    """Painted compass rose with waves for the side wall of the office."""
    a = Art(3.4, 2.7, 130, ss=2); bl, li, rd = '#235a86', '#8fc3da', '#d8583d'; cx, cy = 1.7, 1.45; a.ring(cx, cy, 1.18, .06, bl); a.ring(cx, cy, 1.04, .025, bl)
    for i in range(32): t = i * math.pi / 16; a.line([(cx + 1.06 * math.cos(t), cy + 1.06 * math.sin(t)), (cx + (1.13 if i % 4 else 1.12) * math.cos(t), cy + 1.13 * math.sin(t))], .022, bl)
    for off, R_, r_, cc in ((math.pi / 4, .74, .20, (li, '#5d9fc0')), (0, 1.0, .20, (bl, '#efe9da'))):
        for i in range(4):
            t = off + i * math.pi / 2; tip = (cx + R_ * math.cos(t), cy + R_ * math.sin(t))
            for sg, c in ((1, cc[0]), (-1, cc[1])): q = (cx + r_ * math.cos(t + sg * math.pi / 4), cy + r_ * math.sin(t + sg * math.pi / 4)); a.poly([(cx, cy), q, tip], c); a.line([(cx, cy), tip, q], .014, bl)
    a.disc(cx, cy, .10, rd); a.disc(cx, cy, .045, '#efe9da'); a.poly([(cx - .09, cy + 1.02), (cx + .09, cy + 1.02), (cx, cy + 1.24)], rd)
    for y, x0, x1 in ((.20, .1, 3.3), (.07, .5, 2.9)): a.line([(x, y + .035 * math.sin(x * 9)) for x in np.linspace(x0, x1, 80)], .035, bl)
    return a.lin()


def office():
    """Harbour office: two storeys in white and sea blue, glazed look-out on the roof, signal flags, radar."""
    b = B('harbour_office', 341); k = H.Kit(341, '#f1ede3', '#f6f3ea', .5, '#2c5f86', stone=('#a9a294', '#938c7e', '#bdb5a4', '#837c6f')); W, D, z1, h = 9.2, 7.0, 3.55, 6.75; bl = S.paintwood('of_blue', '#2c638f', 'v', 0, .45, 342, tint=0); r = b.r; holes = []
    holes.append(H.door(b, 4.0, .18, 1.3, 2.55, 0, k, leaves=2, steps=1, lamp=False)); xs = (.75, 2.45, 6.1, 7.75); [holes.append(H.sash_window(b, x, 1.0, .95, 1.6, 0, k, hood='cornice', shutters=bl if i in (0, 3) else None, grille=i in (1, 2))) for i, x in enumerate(xs)]
    for i, x in enumerate((.75, 2.45, 4.17, 6.1, 7.75)): holes.append(H.sash_window(b, x, z1 + .85, .95, 1.6, 0, k, hood='cornice', shutters=bl, open_=(.1, .5, 0, .2, .7)[i], flowers=i in (1, 3)))
    b.wall(0, W, .62, h, 0, holes, k.wall, .16, k.plain); b.wall(0, W, 0, .62, 0, [q for q in holes[:1]], k.wall, .16, k.plain); b.quad((-.02, -.05, -4), (W + .02, -.05, -4), (W + .02, -.05, 0), (-.02, -.05, 0), k.stone, .5); [b.box(x0, x1, -.05, .02, 0, .62, k.stone, 'b') for x0, x1 in ((-.02, 3.86), (5.44, W + .02))]; b.cornice(0, 3.86, 0, .62, [(.05, 0), (.07, .02), (.07, .05), (0, .09)], k.trim); b.cornice(5.44, W, 0, .62, [(.05, 0), (.07, .02), (.07, .05), (0, .09)], k.trim)
    with b.at(0, D, 0, rot=-90): sh = [H.sash_window(b, 4.6, 1.0, .9, 1.55, 0, k, hood='none', grille=True), H.sash_window(b, 1.6, z1 + .85, .9, 1.55, 0, k, hood='none', shutters=bl), H.sash_window(b, 4.6, z1 + .85, .9, 1.55, 0, k, hood='none', shutters=bl)]; b.wall(0, D, 0, h, 0, sh, over(k.wall, 'of_side', [(rose(), 'l', -6.62, -3.22, .74, 3.44)], seed=345), .16, k.plain); b.quad((0, -.02, -4), (D + .05, -.02, -4), (D + .05, -.02, 0), (0, -.02, 0), k.stone, .5); H.ac_unit(b, 3.0, 0, z1 + .9, k)
    with b.at(0, D, 0, rot=-90):
        b.cornice(0, D, 0, z1 - .05, [(0, 0), (.05, .03), (.06, .12), (.11, .17), (.11, .22), (0, .27)], k.trim, False, False); b.cornice(0, D, 0, h - .30, [(0, 0), (.06, .04), (.07, .20), (.16, .28), (.24, .34), (.24, .42), (0, .46)], k.trim, False, False); b.cornice(0, D, 0, .53, [(.03, 0), (.05, .02), (.05, .06), (0, .09)], k.trim, False, False); b.box(0, D, -.03, 0, 0, .53, k.stone, 'b')
        downpipe(b, 6.35, 0, h - .55, .1, M.white, .05); b.tube([(4.25, -.02, .7), (4.25, -.02, 3.3)], .018, M.gal, 5); b.box(4.08, 4.42, -.14, 0, 1.25, 1.75, M.grey, 'b'); lampion(b, 5.05, -.02, 3.12, .6)
    for x in (0, W): b.box(x - .16 if x else -.03, x + .03 if x else .16, -.045, .02, .62, h, k.trim, 'bu')
    b.cornice(0, W, 0, z1 - .05, [(0, 0), (.05, .03), (.06, .12), (.11, .17), (.11, .22), (0, .27)], k.trim); b.cornice(0, W, 0, h - .30, [(0, 0), (.06, .04), (.07, .20), (.16, .28), (.24, .34), (.24, .42), (0, .46)], k.trim)
    fl = S.concrete('of_fl', '#a7a196', stain=.7, seed=343); b.quad((0, .3, h + .02), (W, .3, h + .02), (W, D, h + .02), (0, D, h + .02), fl, .5); b.box(0, W, 0, .22, h, h + .52, k.wall, 'b'); b.box(-.03, W + .03, -.04, .26, h + .52, h + .60, k.trim, 'b'); b.box(0, .22, .22, D, h, h + .52, k.wall, 'f'); b.box(-.03, .26, .26, D, h + .52, h + .60, k.trim, 'f')
    # sign on the frieze between the storeys and a clock
    a = Art(3.7, .56, 220, '#1f4e79'); a.rect(.03, .03, 3.67, .53, '#e9c35a', .05); a.rect(.05, .05, 3.65, .51, '#1f4e79', .04); a.text('LİMAN OFİSİ', 1.85, .28, .44, '#f4efe2', 'BarlowCondensed-700', spacing=.045); b.box(2.80, 6.50, -.13, -.02, z1 - .02 + .30, z1 + .86 - .02, S.flat('l_white2', '#e8e4d8', .5), 'b'); b.quad((2.82, -.133, z1 + .295), (6.48, -.133, z1 + .295), (6.48, -.133, z1 + .825), (2.82, -.133, z1 + .825), S.printed('of_sign', a.lin(), .35)); [lampion(b, x, -.02, z1 + 1.05, .5) for x in (3.55, 5.75)]
    H.gutter(b, -.1, W + .1, -.26, h + .06, k, down=W - .45); H.cables(b, 0, W, 0, z1 - .22, k, 2, 5)
    # look-out: panelled base, leaning windows, flat roof with rail and radar
    x0, x1, y0, y1, zb = 5.35, 8.75, .75, 3.9, h + .04; pn = S.paintwood('of_pn', '#f0ece2', 'v', .14, .45, 344, tint=1.0); gl = cabglass(); zs, zt = zb + 1.05, zb + 2.35; o = .22
    b.box(x0, x1, y0, y1, zb, zs, pn, 'bt'); b.box(x0 - .05, x1 + .05, y0 - .05, y1 + .05, zs - .05, zs + .03, bl, 'u')
    for i in range(4): xa, xb = x0 + (x1 - x0) * i / 4, x0 + (x1 - x0) * (i + 1) / 4; f = lambda t, x: x + (x - (x0 + x1) / 2) / (x1 - x0) * 2 * o * t; b.quad((xa, y0, zs), (xb, y0, zs), (f(1, xb), y0 - o, zt), (f(1, xa), y0 - o, zt), gl)
    for i in range(3): ya, yb = y0 + (y1 - y0) * i / 3, y0 + (y1 - y0) * (i + 1) / 3; g = lambda y: y + (y - (y0 + y1) / 2) / (y1 - y0) * 2 * o; b.quad((x0, yb, zs), (x0, ya, zs), (x0 - o, g(ya), zt), (x0 - o, g(yb), zt), gl)
    for i in range(5): x = x0 + (x1 - x0) * i / 4; beam(b, (x, y0, zs), (x + (i / 2 - 1) * o, y0 - o, zt), .06, .06, k.trim)
    for i in range(1, 4): y = y0 + (y1 - y0) * i / 3; beam(b, (x0, y, zs), (x0 - o, y + (i / 1.5 - 1) * o, zt), .06, .06, k.trim)
    b.box(x0 - .55, x1 + .55, y0 - .60, y1 + .4, zt, zt + .16, k.trim); b.box(x0 - .50, x1 + .50, y0 - .55, y1 + .35, zt + .16, zt + .20, fl, 'u'); zr = zt + .18
    rail(b, x0 - .35, x1 + .35, y0 - .40, zr, M.white, .8, 1.0, toe=False); xm = 7.1; b.lathe([(.09, 0), (.06, 1.3)], M.white, 8, xm, 2.0, zr); b.bevbox(xm - .16, xm + .16, 1.84, 2.16, zr + 1.3, zr + 1.55, M.white, .03); b.bevbox(xm - .95, xm + .95, 1.93, 2.07, zr + 1.57, zr + 1.72, M.white, .03)
    b.tube([(5.6, 3.0, zr), (5.6, 3.0, zr + 2.6)], .028, M.gal, 6); [b.tube([(5.6 - w_, 3.0, zr + z_), (5.6 + w_, 3.0, zr + z_)], .010, M.gal, 4) for w_, z_ in ((.35, 1.6), (.25, 2.0), (.18, 2.35))]; b.lathe([(0, 0), (.30, .10), (.36, .30), (.30, .52), (0, .66)], M.white, 14, 8.3, 2.6, zr)
    with own(b, 85):                                                          # right side and back of the look-out, parapets
        for i in range(3): ya, yb = y0 + (y1 - y0) * i / 3, y0 + (y1 - y0) * (i + 1) / 3; g = lambda y: y + (y - (y0 + y1) / 2) / (y1 - y0) * 2 * o; b.quad((x1, ya, zs), (x1, yb, zs), (x1 + o, g(yb), zt), (x1 + o, g(ya), zt), gl)
        for i in range(4): xa, xb = x0 + (x1 - x0) * i / 4, x0 + (x1 - x0) * (i + 1) / 4; f = lambda x: x + (x - (x0 + x1) / 2) / (x1 - x0) * 2 * o; b.quad((xb, y1, zs), (xa, y1, zs), (f(xa), y1 + o, zt), (f(xb), y1 + o, zt), gl)
        for i in range(1, 4): y = y0 + (y1 - y0) * i / 3; beam(b, (x1, y, zs), (x1 + o, y + (i / 1.5 - 1) * o, zt), .06, .06, k.trim, caps=False)
        for i in range(1, 4): x = x0 + (x1 - x0) * i / 4; beam(b, (x, y1, zs), (x + (i / 2 - 1) * o, y1 + o, zt), .06, .06, k.trim, caps=False)
        b.box(W - .22, W, .22, D, h, h + .52, k.wall, 'fbu'); b.box(W - .26, W + .03, .26, D, h + .52, h + .60, k.trim, 'fb'); b.box(.22, W - .22, D - .22, D, h, h + .52, k.wall, 'lru'); b.box(.26, W - .26, D - .26, D, h + .52, h + .60, k.trim, 'lr'); b.quad((W - .22, .22, h), (.22, .22, h), (.22, .22, h + .52), (W - .22, .22, h + .52), k.wall)
        with b.at(W, 0, 0, rot=90):
            sh = [H.sash_window(b, 4.4, 1.0, .9, 1.55, 0, k, hood='none', grille=True), H.sash_window(b, 1.9, z1 + .85, .9, 1.55, 0, k, hood='none', shutters=bl), H.sash_window(b, 4.4, z1 + .85, .9, 1.55, 0, k, hood='none', shutters=bl)]; b.wall(0, D, 0, h, 0, sh, k.wall, .16, k.plain); b.quad((-.05, -.02, -4), (D, -.02, -4), (D, -.02, 0), (-.05, -.02, 0), k.stone, .5); b.box(0, D, -.03, 0, 0, .53, k.stone, 'b')
            b.cornice(0, D, 0, z1 - .05, [(0, 0), (.05, .03), (.06, .12), (.11, .17), (.11, .22), (0, .27)], k.trim, False, False); b.cornice(0, D, 0, h - .30, [(0, 0), (.06, .04), (.07, .20), (.16, .28), (.24, .34), (.24, .42), (0, .46)], k.trim, False, False); b.cornice(0, D, 0, .53, [(.03, 0), (.05, .02), (.05, .06), (0, .09)], k.trim, False, False); downpipe(b, 6.35, 0, h - .55, .1, M.white, .05)
        b.quad((W, D, 0), (0, D, 0), (0, D, h), (W, D, h), k.plain, .5); b.quad((0, D, -4), (W, D, -4), (W, -.05, -4), (0, -.05, -4), M.dark, .5)
    # mast with flags
    mx, my = 1.55, 1.35; b.lathe([(.075, 0), (.06, 3.2), (.035, 5.6), (.035, 5.62), (.06, 5.68), (0, 5.74)], M.white, 10, mx, my, h); b.tube([(mx - 1.15, my, h + 3.6), (mx + 1.15, my, h + 3.6)], .026, M.white, 6, caps=True); signalflags(b, (mx + 1.1, my, h + 3.6), (x0 - .45, y0 - .3, zt + .1), 6, seed=1, sag=.15); signalflags(b, (mx - 1.1, my, h + 3.6), (.25, .35, h + .75), 6, seed=4, sag=.10); signalflags(b, (mx, my, h + 5.5), (xm, 2.0, zr + 1.5), 9, seed=2, sag=.45)
    hs_ = Art(.86, .86, 220, '#1f4e79'); hs_.rect(.025, .025, .835, .835, '#e9c35a', .05); hs_.rect(.045, .045, .815, .815, '#1f4e79', .04); an = '#f4efe2'; hs_.ring(.43, .72, .065, .03, an); hs_.line([(.43, .66), (.43, .24)], .05, an); hs_.line([(.30, .57), (.56, .57)], .04, an); hs_.line(curve([(.20, .40), (.26, .27), (.43, .20), (.60, .27), (.66, .40)], 8), .05, an); hs_.text('LİMAN', .43, .115, .13, '#e9c35a', 'BarlowCondensed-700'); standout(b, .10, -1.08, -.22, 2.55, 3.41, hs_, 'of_hang')
    lifebuoy(b, 5.92 - .22, -.10, 1.75, .30); [H.pot_plant(b, x, -.35, 0, k, 1.0, 1) for x in (3.52, 5.78)] ; b.extras = dict(kind='house', door=4.65, floors=2); return b


def lighthouse():
    """Small harbour light, 9.6 m: white tower with red bands on a stone plinth, gallery, glass lantern."""
    b = B('lighthouse', 351); base = S.stone('lh_base', 'ashlar', ('#a29a8a', '#8d8677', '#b4ab99'), size=.52, course=.30, seed=352, moss=.4, dirt=.8); st = S.stone('lh_st', 'smooth', ('#a8a090', '#c0b8a6'), seed=353, dirt=.6); pl = S.plaster('lh_pl', '#f2eee4', .6, 'brick', 354, tint=False, peel=.8); R2 = C('#c23a2c')
    def tower(q):
        r = pl.f(q); z = q.z + (q.fbm(4, 4, .6, 8) - .5) * .02; k = np.maximum(step(z, 2.70, 2.715) * step(z, 4.015, 4.0), step(z, 5.30, 5.315)); n = .5 * q.fbm(5, 5, .65, 9) + .5 * q.fbm(19, 4, .6, 10); k = k * (1 - .7 * step(n, .64, .68)) * step(np.asarray(r['paint'], np.float32), -.5, 0); lum = (r['c'] * np.array((.2126, .7152, .0722), np.float32)).sum(1); r['c'] = mix(r['c'], sc(R2, .35 + .85 * lum), k); r['paint'] = 0.0; return r
    m = Mat('lh_tower', tower, avg='#c8a096', rough=.8); red = paint('lh_red', '#b8342a', .55, 355, 0, side='u', age=.7); wh = M.white; N = 24
    for x0, x1, z0, z1 in ((-2.05, 2.05, -1.2, .35), (-1.75, 1.75, .35, .85)): c = .55; P = [(x0 + c, -x1), (x1 - c, -x1), (x1, -x1 + c), (x1, x1 - c), (x1 - c, x1), (x0 + c, x1), (x0, x1 - c), (x0, -x1 + c)]; b.prism(P, z0, z1, base, axis='z', cap_mat=st)
    b.lathe([(1.42, .85), (1.40, 1.05), (1.33, 1.10), (1.20, 2.7), (1.10, 4.0), (1.0, 5.3), (.93, 6.45)], m, N); b.lathe([(.93, 6.35), (.98, 6.42), (1.02, 6.52), (1.18, 6.66), (1.42, 6.76), (1.46, 6.78), (1.46, 6.88), (.7, 6.89)], st, N)
    for i in range(12): a = 2 * math.pi * i / 12; x, y = 1.38 * math.cos(a), 1.38 * math.sin(a); b.tube([(x, y, 6.88), (x, y, 7.78)], .018, wh, 5)
    for z, rr in ((7.78, .024), (7.48, .013), (7.18, .013)): ringof(b, 0, 0, z, 1.38, rr, wh, 24, 5)
    b.lathe([(.78, 6.88), (.78, 7.35), (.80, 7.37), (.80, 7.42), (.74, 7.42)], red, 16); gl = S.flat('lh_gl', '#9fc3cc', .06, vary=.05, spec=.9, dirt=.1, coat=1.0); b.lathe([(.70, 7.42), (.70, 8.42)], gl, 8, a0=22.5, a1=382.5)
    for i in range(8): a = 2 * math.pi * (i + .5) / 8; x, y = .72 * math.cos(a), .72 * math.sin(a); b.tube([(x, y, 7.40), (x, y, 8.44)], .028, red, 5)
    lens = S.flat('lh_lens', '#fff0b8', .2, dirt=0, spec=1.0, emit=.5); b.lathe([(.88, 8.40), (.90, 8.46), (.86, 8.50), (.74, 8.72), (.50, 8.96), (.22, 9.10), (.10, 9.14), (.10, 9.22), (.14, 9.30), (.10, 9.40), (.02, 9.44), (.018, 9.95), (0, 9.96)], red, 18); b.lathe([(0, 8.41), (.88, 8.40)], M.black, 16)
    b.tube([(.0, 0, 9.72), (.30, 0, 9.72)], .012, M.black, 4); b.face([(-.36, 0, 9.62), (-.08, 0, 9.72), (-.36, 0, 9.82)], M.black); b.face([(-.36, 0, 9.62), (-.08, 0, 9.72), (-.36, 0, 9.82)], M.black, flip=True)
    k = H.Kit(356, '#f1ede3', '#ece6d8', .5, '#2c638f'); 
    with b.at(0, -1.36, .85): hl = H.door(b, -.42, 0, .84, 1.80, -.10, k, arch=.30, leaves=1, steps=0, lamp=False, depth=.10); b.wall(-.64, .64, 0, 2.08, -.10, [hl], pl, .10); b.box(-.64, .64, -.10, .45, 0, 2.08, pl, 'bfu'); b.bevbox(-.72, .72, -.18, .45, 2.08, 2.18, st, .02, 'b')
    for z, y in ((3.2, -1.165), (5.55, -.985)): b.bevbox(-.24, .24, y - .06, y + .1, z - .06, z, st, .01); b.box(-.22, .22, y - .03, y + .1, z, z + .62, k.trim, 'bu'); b.quad((-.16, y - .034, z + .05), (.16, y - .034, z + .05), (.16, y - .034, z + .56), (-.16, y - .034, z + .56), cabglass()); b.box(-.012, .012, y - .045, y - .03, z + .05, z + .56, k.trim, 'btu')
    for i in range(3): b.bevbox(-.70, .70, -1.75 - .30 * (3 - i), -1.70, -.02 + i * .285, .285 + i * .285, st, .015, 'b')
    lifebuoy(b, 1.02, -.92, 2.0, .27, 42); lampion(b, 0, -1.43, 3.0, .35); b.extras.update(kind='prop', lamp=[[0, 0, 7.9]]); return b


def silowall(name, r, seed, marks=(), pitch=.16, x0=0.0, y0=0.0, color='#9da4a6'):
    """Corrugated galvanised rings with bolted stiffeners."""
    m = S.metal(name + '_m', color, .34, seed, gloss=.42, bare=True); base = over(m, name + '_o', marks, drops=[(x, z, 1.8, .05, .7) for x, z in ((x0 - 1.3, 9.5), (x0 + .4, 10.8), (x0 + 1.6, 8.0), (x0 - .3, 5.4), (x0 + 1.1, 4.5))], seed=seed)
    def f(q): v = base.f(q); a = np.arctan2(q.y - y0, q.x - x0); g = .5 + .5 * np.cos(q.z / pitch * 2 * math.pi); st = np.abs((a / (2 * math.pi) * 20) % 1 - .5) * 2 * math.pi * r / 20; k = step(st, .055, .045); hub = step(np.hypot(st, np.abs((q.z / .55) % 1 - .5) * .55), .030, .020); c = np.array(v['c'], np.float32); sh = np.abs((q.z / 1.10) % 1 - .5) * 1.10; c = sc(c, (.72 + .36 * g) * (1 - .25 * step(sh, .012, .004))); j = np.floor(q.z / 1.10); i = np.floor(a / (2 * math.pi) * 10 + .5 * (j % 2)); c = sc(c, .88 + .24 * rand(i, j, seed=seed)); c = mix(c, sc(C('#b3b8b9'), .8 + .1 * g), k * .85); c = sc(c, 1 - .5 * hub); v['c'] = c; v['h'] = .02 * g * (1 - k) + .03 * k + .012 * hub; return v
    return Mat(name, f, avg=m.avg, rough=.45, spec=.7)


def silos():
    """Three grain silos of corrugated steel with elevator tower and conveyor gallery on top."""
    b = B('silos', 361); R_, h = 2.55, 11.0; cx = (-1.6, 3.9, 9.4); cy = 2.8; gal = M.gal; st = paint('si_st', '#3e7f86', .6, 362, 0, side='u', age=.6); roof = S.metal('si_roof', '#b4b9ba', .3, 363, gloss=.4, bare=True); conc = S.concrete('si_c', '#a59f93', stain=.8, seed=364)
    a = Art(3.6, 1.2, 60); a.text('TAHIL', 1.8, .58, 1.2, '#23566b', 'BarlowCondensed-700', spacing=.08); a2 = Art(3.0, 2.2, 60); emblem(a2, 'dalga', 1.5, 1.1, 1.0, '#23566b')
    ribs = lambda x: (lambda q: _ribroof(roof, q, x, cy))
    for i, x in enumerate(cx):
        nr = Art(1.0, 1.4, 90); nr.text(str(i + 1), .5, .68, 1.45, '#c23a2c', 'BarlowCondensed-700'); marks = [(nr.lin(), 'f', x - .5, x + .5, 7.9, 9.3)] + ([(nr.lin(), 'l', -cy - .72, -cy + .72, 7.3, 9.3), (a2.lin(), 'l', -cy - 1.2, -cy + 1.2, 4.7, 6.5)] if i == 0 else []) + ([(a.lin(), 'f', x - 1.8, x + 1.8, 5.6, 6.8)] if i == 1 else [(a2.lin(), 'f', x - 1.2, x + 1.2, 4.9, 6.7)] if i == 0 else []); m = silowall(f'si_w{i}', R_, 365 + i, marks, x0=x, y0=cy)
        b.lathe([(R_ + .30, -.6), (R_ + .30, .30), (R_, .34)], conc, 28, x, cy); b.lathe([(R_, .30), (R_, 4), (R_, 7.5), (R_, h)], m, 32, x, cy); b.lathe([(R_, h - .02), (R_ + .16, h - .02), (R_ + .16, h + .05), (.62, h + 1.55), (.55, h + 1.56)], Mat(f'si_r{i}', ribs(x), avg=roof.avg, rough=.45, spec=.7), 28, x, cy); b.lathe([(.55, h + 1.5), (.55, h + 1.85), (0, h + 1.86)], gal, 14, x, cy)
        for k in range(20): t = 2 * math.pi * k / 20; b.tube([(x + 2.62 * math.cos(t), cy + 2.62 * math.sin(t), h + .02), (x + 2.62 * math.cos(t), cy + 2.62 * math.sin(t), h + .95)], .02, M.yellow, 3) if math.sin(t) < .6 else None
        for z in (.95, .5): ringof(b, x, cy, h + z, 2.62, .022, M.yellow, 24, 4)
        b.box(x - .42, x + .42, cy - R_ - .08, cy - R_ + .1, .5, 1.75, st, 'b'); b.box(x - .34, x + .34, cy - R_ - .10, cy - R_ - .08, .58, 1.67, gal, 'b'); b.tube([(x + .28, cy - R_ - .10, 1.12), (x + .28, cy - R_ - .15, 1.12)], .03, M.black, 6, caps=True)
        with b.at(x + 1.55, cy - R_ + .10, 0): b.lathe([(.36, .10), (.36, .62), (.20, .70), (.18, .74), (0, .75)], st, 12, 0, -.45, 0); b.box(-.18, .18, -.45, .3, .16, .52, gal, 'b')
    # elevator tower
    tx, ty, tw, th = -6.3, 2.0, 1.9, 16.4; P = [(tx, ty), (tx + tw, ty), (tx + tw, ty + tw), (tx, ty + tw)]
    for x, y in P: beam(b, (x, y, -.3), (x, y, th), .16, .16, st)
    lev = np.linspace(0, th, 8)
    for (za, zb) in zip(lev, lev[1:]):
        for i in range(4): (xa, ya), (xb, yb) = P[i], P[(i + 1) % 4]; beam(b, (xa, ya, zb), (xb, yb, zb), .11, .11, st, caps=False); i != 2 and beam(b, (xa, ya, za), (xb, yb, zb), .08, .08, st, caps=False)
    for x in (tx + .45, tx + 1.05): b.box(x, x + .36, ty + .7, ty + 1.1, .4, th + 1.0, gal, 'b')
    b.box(tx + .2, tx + tw - .2, ty + .45, ty + 1.35, 0, .9, st, 'b'); hd = clad(paint('si_hd', '#c9c6bb', .8, 368, 0, side='f', age=.8, grain=.6), 'si_hd2', .2, .025, 'x'); b.box(tx - .35, tx + tw + .35, ty - .35, ty + tw + .3, th, th + 2.3, hd, 't'); b.prism([(tx - .5, th + 2.25), (tx + tw + .5, th + 2.25), (tx + tw / 2, th + 2.95)], ty - .5, ty + tw + .4, roof); b.box(tx + .35, tx + 1.15, ty - .37, ty - .34, th + .9, th + 1.7, cabglass(), 'b')
    with b.at(tx - .35, 0, 0, rot=-90): b.box(-ty - 1.45, -ty - .45, -.03, 0, th + .85, th + 1.75, cabglass(), 'b'); [b.box(x, x + .07, -.07, 0, th + .78, th + 1.82, st, 'b') for x in (-ty - 1.52, -ty - .98, -ty - .45)]; [b.box(-ty - 1.6, -ty - .34, -.09, 0, z, z + .07, st, 'b') for z in (th + .78, th + 1.75)]; b.box(-ty - tw - .3, -ty + .35, -.05, 0, th, th + .22, st, 'b')
    with b.at(tx + tw / 2, ty, 0): ladder(b, .0, -.02, .4, th, M.yellow, .42)
    # conveyor gallery over the silo tops
    zg = h + 2.6; gl = clad(paint('si_gal', '#c9c6bb', .75, 369, 0, side='f', age=.8, grain=.6), 'si_gal2', .2, .025, 'x'); b.box(tx + tw, 10.5, ty + .35, ty + 1.65, zg, zg + 1.5, gl, 't'); b.prism([(ty + .2, zg + 1.5), (ty + 1.8, zg + 1.5), (ty + 1.0, zg + 1.85)], tx + tw - .1, 10.6, roof, axis='x'); beam(b, (tx + tw, ty + .4, zg - .12), (10.5, ty + .4, zg - .12), .16, .24, st); [b.box(x, x + .75, ty + .33, ty + .36, zg + .6, zg + 1.1, cabglass(), 'b') for x in np.arange(-3.4, 9.8, 2.2)]
    for x in cx: b.tube([(x, ty + 1.0, zg), (x, cy, h + 1.8)], .20, gal, 8); [beam(b, (x + sx * .9, ty + .4, zg - .2), (x + sx * 1.15, ty + .4 + .1, h + .75), .10, .10, st) for sx in (-1, 1)]
    b.tube([(-4.4, ty + .5, th + .6), (cx[0] - .3, cy - .4, h + 1.75)], .16, gal, 8)
    with b.at(cx[2], cy - R_, 0): ladder(b, -1.0, .30, .4, h + .9, M.yellow, .42)
    with own(b, 100): [b.lathe([(0, -.6), (R_ + .30, -.6)], M.dark, 28, x, cy) for x in cx]
    b.extras.update(kind='large'); return b


def _ribroof(m, q, x0, y0):
    r = m.f(q); a = np.arctan2(q.y - y0, q.x - x0); rr = np.hypot(q.x - x0, q.y - y0); d = np.abs((a / (2 * math.pi) * 24) % 1 - .5) / 24 * 2 * math.pi * rr; k = step(d, .05, .03); c = np.array(r['c'], np.float32); i = np.floor(a / (2 * math.pi) * 24 + .5); r['c'] = sc(c, (.86 + .28 * rand(i, seed=3)) * (1 - .30 * step(np.abs(d - .06), .02, .005))); r['h'] = .04 * k; return r


def shell(name, r, seed, marks=(), color=WHITE, tint=1.0, course=1.2, x0=0.0, drops=(), rust=.5, y0=0.0, girth=()):
    """Welded plates of a round tank (coordinates: metres along the girth, height)."""
    m = paint(name + '_p', color, rust, seed, tint, marks, (), drops, 'f', low=.6, age=.8, grain=.5)
    def f(q):
        v = m.f(q); a = np.arctan2(q.x - x0, y0 - q.y) * r; a = np.where(a > 2.3 * r, a - 2 * math.pi * r, a)
        if girth: mc, ma = decals_uv(a, q.z, girth); ma = ma * (1 - .75 * step(.6 * q.fbm(3.1, 5, .62, seed) + .4 * q.fbm(14, 3, .6, seed + 1), .60, .68)); v['c'] = mix(v['c'], sc(mc, .84 + .24 * q.fbm(.8, 3, .6, seed + 2)), ma); v['paint'] = np.asarray(v['paint'], np.float32) * (1 - ma)
        e, rr, _, _ = courses(a, q.z, course * 2.6, course, .005, .25, None, seed); w = step(np.abs(e), .03, .004); c = np.array(v['c'], np.float32); v['c'] = sc(c, (.93 + .14 * rr) * (1 - .22 * w)); v['h'] = np.asarray(v['h'], np.float32) + .006 * w; return v
    return Mat(name, f, avg=m.avg, rough=.5, spec=.4)


def valve(b, x, y, z, s=1.0, rot=0):
    """Flanged valve with a red hand wheel, pipe along x."""
    with b.at(x, y, z, rot=rot, scale=s):
        with b.at(-.22, 0, 0, ry=90): b.lathe([(0, 0), (.17, 0), (.17, .04), (.11, .05), (.13, .14), (.13, .30), (.11, .39), (.17, .40), (.17, .44), (0, .44)], M.blue, 12)
        b.lathe([(.07, .10), (.07, .30), (.03, .31), (.025, .50)], M.steel, 8); ringof(b, 0, 0, .50, .16, .018, M.red, 14, 5); [b.box(-.16 if k else -.012, .16 if k else .012, -.012 if k else -.16, .012 if k else .16, .492, .508, M.red) for k in (0, 1)]


def tank_oil():
    """Fuel tank: 9 m across, 7 m high, winding stair on the front, pipes and valves. The shell takes the paint."""
    b = B('tank_oil', 371); r, h, cy = 4.5, 7.0, 4.8; a = Art(5.2, 1.3, 60); a.text('YAKIT 07', 2.6, .62, 1.3, '#25506e', 'BarlowCondensed-700', spacing=.07); d = Art(1.2, 1.2, 160); d.poly([(.6, .03), (1.17, .6), (.6, 1.17), (.03, .6)], '#c8322a'); d.poly([(.6, .09), (1.11, .6), (.6, 1.11), (.09, .6)], '#f3eee2'); d.poly([(.6, .14), (1.06, .6), (.6, 1.06), (.14, .6)], '#c8322a')
    fl = curve([(.60, .98), (.72, .78), (.86, .62), (.80, .40), (.60, .33), (.40, .40), (.35, .58), (.46, .68), (.50, .84)], 8, True); d.poly(fl, '#f3eee2'); wv = Art(9.4, 1.0, 50); w = curve([(-.2, .45), (1.0, .72), (2.4, .30), (3.8, .70), (5.2, .30), (6.6, .72), (8.0, .32), (9.6, .62)], 10); wv.line(w, .30, '#25506e')
    q = b.r; dr = [(x, z, L, ww, .8) for x, z, L, ww in zip(q.uniform(-4, 4, 18), q.choice([6.95, 6.0, 4.8], 18), q.uniform(.6, 2.6, 18), q.uniform(.04, .10, 18))]; big = Art(4.6, 3.1, 60); [big.text('07', 2.3 + o, 1.52 - o * .6, 3.9, c, 'BarlowCondensed-800i') for o, c in ((.14, '#25506e'), (0, '#f0a035'))]; W = 24.0; wb = Art(W, 1.7, 45); wl = lambda y, h: curve([(x, y + h * (-1) ** i) for i, x in enumerate(np.arange(-1.5, W + 3, 1.5))], 8)
    for y, w_, c in ((1.12, .46, '#25506e'), (.62, .30, '#3f9aa3'), (.28, .16, '#f0a035')): wb.line(wl(y, .20), w_, c)
    m = shell('to_sh', r, 372, drops=dr, y0=cy, girth=[(wb.lin(), -17.4, 6.6, 5.05, 6.75), (big.lin(), -10.2, -5.6, 1.55, 4.65), (a.lin(), -.80, 3.90, 2.6, 3.72), (d.lin(), 1.0, 2.1, 1.25, 2.35)]); st = paint('to_st', '#d8a326', .6, 373, 0, side='u', age=.7); con = S.concrete('to_c', '#a49e92', stain=.9, seed=374); rf = paint('to_rf', '#d8d5ca', .8, 375, 0, side='t', age=.9, grain=.4)
    b.lathe([(r + .45, -.6), (r + .45, .16), (r + .02, .20)], con, 40, 0, cy); b.lathe([(r, .18), (r, 2.4), (r, 4.7), (r, h - .10), (r + .09, h - .09), (r + .09, h), (r - .02, h + .01)], m, 44, 0, cy); b.lathe([(r, h), (2.2, h + .42), (0, h + .62)], rf, 36, 0, cy); b.lathe([(.30, h + .55), (.30, h + .95), (.38, h + .96), (.38, h + 1.02), (0, h + 1.10)], M.gal, 14, .6, cy + .3)
    n = 26
    for i in range(n):
        t = 2 * math.pi * i / n
        if math.sin(t) < .75: b.tube([(4.42 * math.cos(t), cy + 4.42 * math.sin(t), h), (4.42 * math.cos(t), cy + 4.42 * math.sin(t), h + 1.0)], .022, st, 3)
    for z in (1.0, .55): ringof(b, 0, cy, h + z, 4.42, .024, st, 32, 4)
    # stair: from the lower left round the front to the top right
    N, a0, a1 = 30, 196, 318; R0, R1 = r + .02, r + .82; P = []
    for i in range(N + 1): t = math.radians(a0 + (a1 - a0) * i / N); P.append((math.cos(t), math.sin(t), .25 + (h - .25) * i / N))
    for i in range(N):
        c0, s0, z0 = P[i]; c1, s1, z1 = P[i + 1]; z = z1 - .02; pt = lambda R, c, s_, zz: (R * c, cy + R * s_, zz); b.quad(pt(R1, c0, s0, z), pt(R1, c1, s1, z), pt(R0, c1, s1, z), pt(R0, c0, s0, z), M.gal); b.quad(pt(R1, c0, s0, z - .05), pt(R1, c1, s1, z - .05), pt(R1, c1, s1, z), pt(R1, c0, s0, z), M.gal); b.quad(pt(R0, c0, s0, z - .05), pt(R1, c0, s0, z - .05), pt(R1, c0, s0, z), pt(R0, c0, s0, z), M.gal)
    for R_ in (R1,): 
        for k0, k1 in ((-.22, .06),): sid = b._sid(); [b.quad(pt(R_ + .02, *P[i][:2], P[i][2] + k0), pt(R_ + .02, *P[i + 1][:2], P[i + 1][2] + k0), pt(R_ + .02, *P[i + 1][:2], P[i + 1][2] + k1), pt(R_ + .02, *P[i][:2], P[i][2] + k1), st, smooth=sid) for i in range(N)]
        for dz, rr in ((1.02, .024), (.56, .016)): b.tube([pt(R_, c, s_, z + dz) for c, s_, z in P], rr, st, 5)
        for i in range(0, N + 1, 3): c, s_, z = P[i]; b.tube([pt(R_, c, s_, z), pt(R_, c, s_, z + 1.02)], .02, st, 4); i % 6 == 0 and beam(b, pt(R_, c, s_, z - .12), pt(R0, c, s_, max(.2, z - .75)), .06, .06, st)
    with own(b, 86):
        for i in range(N): c0, s0, z0 = P[i]; c1, s1, z1 = P[i + 1]; z = z1 - .073; b.quad(pt(R0, c0, s0, z), pt(R0, c1, s1, z), pt(R1, c1, s1, z), pt(R1, c0, s0, z), M.gal); b.quad(pt(R1 + .005, c1, s1, z1 - .22), pt(R1 + .005, c0, s0, z0 - .22), pt(R1 + .005, c0, s0, z0 + .06), pt(R1 + .005, c1, s1, z1 + .06), st)
    # pipes
    for x, y0, m2 in ((-1.2, .02, M.gal), (1.1, -.05, M.gal)): b.tube([(x, cy - r + .1, .75), (x, y0 - .75, .75), (x + .35, y0 - .95, .75), (5.4, y0 - .95 + (.2 if x > 0 else -.25), .75)], .12, m2, 10); valve(b, x + 1.5, y0 - .95, .75, 1.0); [b.box(xx - .06, xx + .06, y0 - 1.05, y0 - .85, 0, .64, M.steel) for xx in (x + .7, x + 2.6)]
    with own(b, 94):
        b.lathe([(0, -.6), (r + .45, -.6)], M.dark, 40, 0, cy)
        for x, y0 in ((-1.2, .02), (1.1, -.05)):
            with b.at(5.38, y0 - .95 + (.2 if x > 0 else -.25), .75, ry=90): b.lathe([(.12, -.02), (.122, .012), (0, .012)], M.gal, 10)
    with b.at(-2.55, cy - math.sqrt(r * r - 2.55 ** 2) - .02, 1.0, rot=-34.5, rx=90): b.lathe([(.40, 0), (.40, .08), (.34, .10), (0, .11)], M.white, 16); [b.lathe([(.022, .10), (.022, .125), (0, .125)], M.steel, 5, .37 * math.cos(t), .37 * math.sin(t), 0) for t in np.arange(12) * math.pi / 6]
    for x, sd in ((-3.2, 3), (2.4, 5), (4.1, 7)): weeds(b, x, .1, 0, 9, .28, sd)
    b.extras.update(kind='large'); return b


def tank_gas():
    """Gas sphere 6.6 m across on braced columns, with stair tower and bridge."""
    b = B('tank_gas', 381); r, zc, cy = 3.3, 5.3, 3.6; a = Art(3.2, 1.1, 60); a.text('LPG 2', 1.6, .54, 1.15, '#b8342a', 'BarlowCondensed-700', spacing=.08); q = b.r; dr = [(x, zc + z, L, w, .7) for x, z, L, w in ((-1.5, .3, 1.6, .06), (.9, .1, 1.8, .05), (2.1, .4, 1.5, .05), (-2.5, .1, 1.2, .05), (0, -.4, 1.2, .04))]
    p_ = paint('tg_p', WHITE, .45, 382, 1.0, [(a.lin(), 'f', -1.5, 1.5, zc + .80, zc + 1.83)], (), dr, 'f', low=.1, age=.8, grain=.5)
    def f(q): v = p_.f(q); az = np.arctan2(q.x, -(q.y - cy)); el = np.arcsin(np.clip((q.z - zc) / r, -1, 1)); k = np.abs((az / (2 * math.pi) * 12) % 1 - .5) / 12 * 2 * math.pi * r * np.cos(el); e = np.minimum(np.where(np.abs(el) < .95, k, 9), np.minimum(np.abs(np.abs(el) - .95), np.abs(np.abs(el) - .42)) * r); w = step(e, .030, .006); c = np.array(v['c'], np.float32); wr = 1 - .7 * step(.6 * q.fbm(3.1, 5, .62, 5) + .4 * q.fbm(14, 3, .6, 6), .60, .68); zz = q.z - zc; g1, g2 = step(np.abs(zz - .30), .27, .255) * wr, step(np.abs(zz + .16), .10, .085) * wr; c = mix(c, C('#c8472f'), g1); c = mix(c, C('#25506e'), g2); v['paint'] = np.asarray(v['paint'], np.float32) * (1 - np.maximum(g1, g2)); v['c'] = sc(c, 1 - .22 * w); v['h'] = np.asarray(v['h'], np.float32) + .006 * w; return v
    m = Mat('tg_sph', f, avg=p_.avg, rough=.45, spec=.45); st = paint('tg_st', '#8d9599', .7, 383, 0, side='u', age=.8); ye = M.yellow; con = S.concrete('tg_c', '#a49e92', stain=.9, seed=384); K = 18
    b.lathe([(max(0, r * math.cos(t)) if abs(abs(t) - math.pi / 2) > 1e-6 else 0, zc + r * math.sin(t)) for t in np.linspace(-math.pi / 2, math.pi / 2, K + 1)], m, 36, 0, cy); ang = [2 * math.pi * (i + .5) / 8 for i in range(8)]; F = [(r * 1.0 * math.cos(t), cy + r * 1.0 * math.sin(t)) for t in ang]
    for x, y in F: b.lathe([(.18, .30), (.18, zc + .15), (.10, zc + .30), (0, zc + .32)], st, 9, x, y); b.lathe([(.42, -.4), (.42, .26), (.34, .32), (.18, .33)], con, 9, x, y)
    for i in range(8): (xa, ya), (xb, yb) = F[i], F[(i + 1) % 8]; b.tube([(xa, ya, .6), (xb, yb, zc - .7)], .030, st, 4); b.tube([(xb, yb, .6), (xa, ya, zc - .7)], .030, st, 4)
    b.lathe([(.95, zc + r - .10), (.95, zc + r + .10), (0, zc + r + .11)], M.gal, 16, 0, cy)
    for t in np.arange(10) * 2 * math.pi / 10: b.tube([(1.0 * math.cos(t), cy + 1.0 * math.sin(t), zc + r + .1), (1.0 * math.cos(t), cy + 1.0 * math.sin(t), zc + r + 1.05)], .02, ye, 4)
    for z in (1.05, .6): ringof(b, 0, cy, zc + r + z, 1.0, .022, ye, 18, 4)
    for x in (-.25, .3): b.tube([(x, cy - .2, zc + r + .1), (x, cy - .2, zc + r + .75)], .07, M.gal, 8); b.lathe([(.12, 0), (.12, .05), (.05, .08), (.05, .22), (0, .23)], M.red, 10, x, cy - .2, zc + r + .72)
    # stair tower with bridge on the left
    tx, ty, w, H_ = -6.2, cy - .9, 1.5, zc + r + .1; Pq = [(tx, ty), (tx + w, ty), (tx + w, ty + w), (tx, ty + w)]
    for x, y in Pq: beam(b, (x, y, 0), (x, y, H_ + 1.0), .10, .10, st)
    b.bevbox(tx - .45, tx + w + .45, ty - .45, ty + w + .45, -.4, .10, con, .03, 'b'); [b.box(x - .13, x + .13, y - .13, y + .13, .10, .14, st) for x, y in Pq]
    lev = np.linspace(0, H_, 6)
    for k, (za, zb) in enumerate(zip(lev, lev[1:])):
        for i in (0, 1, 3): (xa, ya), (xb, yb) = Pq[i], Pq[(i + 1) % 4]; beam(b, (xa, ya, zb), (xb, yb, zb), .08, .10, st, caps=False)
        xa, xb = (tx + .1, tx + w - .1) if k % 2 == 0 else (tx + w - .1, tx + .1); y = ty + (.35 if k % 2 == 0 else 1.1); n = 7
        for sy in (-.30, .30): beam(b, (xa, y + sy, za), (xb, y + sy, zb), .035, .14, st, caps=False)
        for i in range(n): t = (i + .5) / n; x, z = xa + (xb - xa) * t, za + (zb - za) * t; b.box(x - .11, x + .11, y - .28, y + .28, z - .02, z + .015, M.gal, 'b')
        b.tube([(xa, y - .30, za + .95), (xb, y - .30, zb + .95)], .018, ye, 5); b.box(tx, tx + w, ty, ty + w, zb - .03, zb, M.gal, 'blr') if k == 4 else None
    b.box(tx + w, -.8, cy - .45, cy + .45, H_ - .06, H_, M.gal); [b.tube([(tx + w, cy - .45, H_ + z), (-.95, cy - .45, H_ + z)], .02, ye, 5) for z in (.55, 1.0)]; [b.tube([(x, cy - .45, H_), (x, cy - .45, H_ + 1.0)], .02, ye, 4) for x in np.linspace(tx + w, -.95, 5)]; beam(b, (tx + w, cy - .4, H_ - .14), (-.9, cy - .4, H_ - .14), .08, .16, st); [b.tube([(tx, ty, H_ + z), (tx + w, ty, H_ + z)], .02, ye, 5) for z in (.55, 1.0)]
    b.tube([(0, cy, .55), (0, cy - .5, .55), (0, cy - r - .9, .55), (3.6, cy - r - .9, .55)], .10, M.gal, 9); b.tube([(0, cy, zc - r + .1), (0, cy, .55)], .10, M.gal, 9); valve(b, 1.3, cy - r - .9, .55, .9); [b.box(x - .05, x + .05, cy - r - 1.0, cy - r - .8, 0, .45, M.steel) for x in (.5, 2.4)]
    for x, sd in ((-2.4, 3), (2.6, 6)): weeds(b, x, .6, 0, 9, .28, sd)
    b.extras.update(kind='large'); return b


# ==================================================================================================== boats (z = 0 is the water line)
class Hull:
    """Lofted boat, bow to the right. L, W: length and beam · sheer(u) height of the rail · draft · rake/tumble: how far the stem leans out ·
    full: how round the midship section is · stern: breadth of the transom (0 = pointed)."""
    def __init__(h, L, W, sheer, draft=.6, rake=.9, srake=.3, stern=.75, full=.32, fine=1.1, fwd=.42):
        h.L, h.W, h.sheer, h.draft, h.rake, h.srake, h.stern, h.full, h.fine, h.fwd = L, W, sheer, draft, rake, srake, stern, full, fine, fwd

    def half(h, u):
        f = h.fwd; k = 1 - ((u - (1 - f)) / f) ** 2.1 if u > 1 - f else h.stern + (1 - h.stern) * (1 - ((1 - f - u) / (1 - f)) ** 2.2); return h.W / 2 * max(k, 0) ** (.80 if u > 1 - f else 1)

    def at(h, u, v, side=-1):
        zs = h.sheer(u); z = -h.draft + (zs + h.draft) * v; e = h.full + (h.fine - h.full) * max(0, (u - .45) / .55) ** 1.6; y = h.half(u) * v ** e; xs, xb = -h.L / 2 + h.srake * (1 - v), h.L / 2 - h.rake * (1 - v ** 1.25); return (xs + (xb - xs) * u, side * y, z)

    def build(h, b, m, nu=16, nv=7, t=.06, inner=None, deck=None, zd=None, transom=None, back=True):
        """Near side, transom, inside of both bulwarks and the deck at height zd(u)."""
        b.sheet(lambda u, v: h.at(u, v), nu, nv, m); inner = inner or m; zd = zd or (lambda u: h.sheer(u) - .5); vd = lambda u: (zd(u) + h.draft) / (h.sheer(u) + h.draft); W = lambda u: 1 - t / max(.06, h.half(u))
        def ins(u, v, s): q = h.at(u, vd(u) + (1 - vd(u)) * v, s); k = max(0, abs(q[1]) - t); return (q[0] - t * 2.2 * max(0, (u - .82) / .18) ** 2 + (t if u < .01 else 0), s * k, q[2])
        b.sheet(lambda u, v: ins(u, v, 1), nu, 1, inner); b.sheet(lambda u, v: ins(1 - u, v, -1), nu, 1, inner); b.sheet(lambda u, v: (ins(u, 1, -1)[0], ins(u, 1, -1)[1] + (h.at(u, 1)[1] - ins(u, 1, -1)[1]) * (1 - v), h.sheer(u)), nu, 1, inner); b.sheet(lambda u, v: (ins(u, 1, 1)[0], ins(u, 1, 1)[1] + (h.at(u, 1, 1)[1] - ins(u, 1, 1)[1]) * v, h.sheer(u)), nu, 1, inner)
        if deck: b.sheet(lambda u, v: (ins(u, 0, 1)[0], ins(u, 0, -1)[1] + (ins(u, 0, 1)[1] - ins(u, 0, -1)[1]) * v, zd(u) + .01), nu, 1, deck)
        if h.stern: b.sheet(lambda u, v: h.at(0, v, 1 - 2 * u) if v > 0 else h.at(0, 0, 1), 6, nv, transom or m); vi = lambda v: vd(0) + (1 - vd(0)) * v; b.sheet(lambda u, v: (h.at(0, vi(v))[0] + t, h.at(0, vi(v), 1)[1] * (2 * u - 1), h.at(0, vi(v))[2]), 1, 2, inner); x0, w0, z0 = h.at(0, 1)[0], h.half(0), h.sheer(0); b.quad((x0, -w0, z0), (x0 + t, -w0, z0), (x0 + t, w0, z0), (x0, w0, z0), inner)

    def far(h, b, m, nu=16, nv=7):
        """The side that looks away from the street; uv v is the height here as well, the paint needs it."""
        b.sheet(lambda u, v: h.at(1 - u, v, 1), nu, nv, m)

    def line(h, v, n=16, off=.03, side=-1, u0=0, u1=1): return [(x, y + side * off, z) for x, y, z in (h.at(u0 + (u1 - u0) * i / n, v, side) for i in range(n + 1))]


def boatpaint(name, base='#ece7db', bands=(), bottom='#8a3427', seed=0, marks=(), strakes=9, wood=True, zb=.12, rust=.3, drops=(), tint=0.0):
    """Hull: planks (or plates) following the sheer (uv v), painted strakes bands = [(v0, v1, colour)], red bottom below zb, weed at the water line."""
    m0 = S.paintwood(name + '_w', base, 'u', 0, .45, seed, tint=tint) if wood else paint(name + '_p', base, rust, seed, tint, (), [(a, b_, .10, .16, .03) for a, b_ in ()], drops, 'f', low=.05, age=.7, grain=.7); D = C(bottom); bs = [(a, c, C(k)) for a, c, k in bands]

    def f(q):
        r = m0.f(q); s = seed * 11 + 5; v = q.uv[:, 1]; c = np.array(r['c'], np.float32); h = np.array(np.broadcast_to(np.asarray(r['h'], np.float32), (q.n,))); pn = np.array(np.broadcast_to(np.asarray(r['paint'], np.float32), (q.n,))); mid = q.fbm(3, 5, .62, s); fi = q.fbm(15, 4, .62, s + 1); wear = 1 - step(fi * .6 + mid * .4 + q.edge * .12, .60, .67) * .8
        for a, b_, k in bs: w = step(v, a - .004, a + .004) * step(v, b_ + .004, b_ - .004); c = mix(c, sc(k, .82 + .32 * mid), w * wear); pn = pn * (1 - w)
        if wood: e = np.abs((v * strakes) % 1 - .5) / strakes; g = step(e, .5 / strakes - .012, .5 / strakes); c = sc(c, 1 - .30 * g); h = h - .004 * g; c = sc(c, .95 + .1 * rand(np.floor(v * strakes), seed=s))
        if marks: mc, ma = decals(q, marks); ma = ma * (1 - .6 * step(fi, .60, .68)); c = mix(c, mc, ma); pn = pn * (1 - ma)
        z = q.z + (mid - .5) * .06; k = step(q.z, zb + .012, zb - .004); c = mix(c, sc(D, .62 + .6 * mid), k * (1 - .5 * step(fi, .58, .68))); pn = pn * (1 - k); al = step(z, .16, .02) * step(.5 * fi + .5 * mid, .38, .56); c = mix(c, sc(C('#4a5530'), .5 + 1.0 * fi), al * .75); st = step(q.fbm((7, 7, .5), 4, .6, s + 2), .52, .78) * step(z, .7, .1); c = c * mix(np.ones(3, np.float32), C('#9a8260') * 1.4, st * .5); r['c'], r['h'], r['paint'] = c, h, pn * (1 - .5 * st); return r
    return Mat(name, f, avg=C(base) * .8, rough=.5, spec=.4)


def tug():
    """Harbour tug, 14 m: rope fender on the bow, tyres along the side, wheelhouse, funnel, mast. The hull takes the paint."""
    b = B('tug', 391); h = Hull(14.0, 4.9, lambda u: 1.12 + .10 * (1 - u) ** 2 + 1.55 * max(0, (u - .35) / .65) ** 2.2, .75, 1.15, .45, .80, .22, .95, .46); n = Art(2.0, .84, 200); T.write(n.im, 'KARAYEL 3', n.p(1.0, .42), round(.42 * n.k), '#f4efe2', 'BarlowCondensed-700', 'mm', .03 * n.k, stroke=round(.022 * n.k), stroke_color='#1f3444'); n.d = ImageDraw.Draw(n.im); nt = Art(2.6, .78, 180); [(T.write(nt.im, s_, nt.p(1.3, y_), round(z_ * nt.k), '#f4efe2', 'BarlowCondensed-700', 'mm', .04 * nt.k, stroke=round(.020 * nt.k), stroke_color='#1f3444')) for s_, y_, z_ in (('KARAYEL 3', .53, .40), ('İSTANBUL', .16, .23))]; d = Art(.22, 1.0, 170); [d.text(str(k), .11, .1 + i * .26, .18, '#f4efe2', 'BarlowCondensed-700') for i, k in enumerate((2, 3, 4, 5))]
    q = b.r; dr = [(x, z, L, w, .8) for x, z, L, w in zip(q.uniform(-6.6, 5.0, 22), q.uniform(.7, 1.3, 22), q.uniform(.3, .9, 22), q.uniform(.02, .05, 22))]; hull = boatpaint('tg_hull', WHITE, [(.90, 1.01, '#ece7da')], '#7d2f25', 392, [(n.shear(.216), 'f', 2.80, 4.80, .87, 1.71), (d.lin(), 'f', 4.75, 4.93, .15, 1.0), (nt.lin(), 'l', -1.30, 1.30, .28, 1.06), (n.shear(-.216), 'b', -4.80, -2.80, .87, 1.71), (d.lin(), 'b', -4.93, -4.75, .15, 1.0)], wood=False, rust=.75, drops=dr, tint=1.0); inn = paint('tg_in', '#c9a24a', .7, 393, 0, side='u', age=.7); deck = over(paint('tg_deck', '#5c6f63', 1.0, 394, 0, side='t', age=.8), 'tg_deck2', dust=.2, scuff=.6, seed=394); cream = paint('tg_house', '#efe9da', .42, 395, 0, side='u', age=.8, low=0, grain=.45); och = paint('tg_och', '#d9912a', .5, 396, 0, side='u', age=.7); gl = cabglass(); wd = M.plank
    zd = lambda u: max(.62, h.sheer(u) - .72); h.build(b, hull, 22, 7, .07, inn, deck, zd); b.tube(h.line(1.0, 22, .03), .055, och, 7, caps=True); b.tube(h.line(.70, 22, .05, u1=.93), .075, M.rubber, 7, caps=True); b.tube(h.line(1.0, 22, -.03, 1), .05, och, 6)
    for i in range(1, 11):                                                    # bulwark frames on the far side, leaning with the hull
        u = i / 12; x, y, z = h.at(u, 1, 1); k_ = (y - h.at(u, (zd(u) + h.draft) / (z + h.draft), 1)[1] + .02) / (z - .03 - zd(u)); sh = np.eye(4); sh[1, 2], sh[1, 3] = k_, -k_ * (z - .03)
        with b.at(m=sh): b.box(x - .02, x + .02, y - .16, y - .08, zd(u), z - .03, inn, 'bu')
    # bow fender: thick rope pudding and tyres
    P = [h.at(u, .98) for u in (.90, .94, .975, 1.0)]; Q = [(x, -y, z) for x, y, z in P[::-1]]; b.tube([(x + .08, y - .05, z - .10) for x, y, z in P] + [(h.L / 2 + .16, 0, h.sheer(1) - .10)] + [(x + .08, y + .05, z - .10) for x, y, z in Q], .20, S.flat('l_pudding', '#3a3530', .95, vary=.35, dirt=.6), 9, caps=True)
    for u in (.12, .26, .40, .53, .66): x, y, z = h.at(u, .72); fender(b, x, y - .05, z - .02, .36, .22, max(.06, h.sheer(u) - z - .37))
    with b.at(h.at(0, .9)[0] + .02, 0, 0, rot=-90): [fender(b, x, 0, .62, .34, .22, .18) for x in (-1.72, 1.72)]
    # deckhouse and wheelhouse
    z0, z1, z2 = .70, 3.05, 5.35; hx0, hx1, hy = -1.9, 3.3, 1.42; b.box(hx0, hx1, -hy, hy, z0, z1, cream, 'u'); b.box(hx0 - .25, hx1 + .25, -hy - .22, hy + .22, z1, z1 + .09, och); b.box(hx0 - .20, hx1 + .20, -hy - .18, hy + .18, z1 + .09, z1 + .10, deck, 'u')
    for x in (-.35, .55, 1.45, 2.35): port(b, x, -hy, 2.20, .19, cream, gl)
    b.box(-1.45, -.80, -hy - .035, -hy, z0 + .18, z0 + 1.95, och, 'b'); port(b, -1.125, -hy - .035, 2.18, .13, och, gl); b.box(-1.02, -.96, -hy - .07, -hy - .03, 1.55, 1.60, M.steel, 'b')
    with b.at(hx0, 0, 0, rot=-90):                                            # aft end of the house, straight in front of the upright camera
        b.box(-.38, .38, -.035, 0, z0 + .18, z0 + 1.98, och, 'b'); [b.box(x, x + .05, -.06, 0, z0 + .12, z0 + 2.04, cream, 'b') for x in (-.43, .38)]; b.box(-.50, .50, -.18, 0, z0 + 2.04, z0 + 2.09, och); port(b, 0, -.035, 2.26, .14, och, gl); b.box(.24, .30, -.09, -.03, 1.55, 1.61, M.steel, 'b'); [port(b, x, 0, 2.20, .17, cream, gl) for x in (-.95, .95)]; lifebuoy(b, .95, -.07, 1.42, .25); b.box(-1.18, -.76, -.16, 0, 1.15, 1.72, M.red, 'b'); lampion(b, .62, -.02, 2.66, .4, M.white); [b.tube([(x, -.03, z0), (x, -.03, z1)], .022, M.gal, 5) for x in (-1.30, 1.30)]; b.box(-1.42, 1.42, -.02, 0, z0, z0 + .14, och, 'b')
    wx0, wx1, wy = .35, 3.05, 1.18; o = .14; zs, zt = z1 + 1.05, z1 + 1.95; b.box(wx0, wx1, -wy, wy, z1 + .1, zs, cream, 'bu'); b.box(wx0 - .02, wx1 + .02, -wy - .03, wy + .03, zs - .05, zs + .01, och, 'b')
    lean = lambda x, t: x + (o if x > wx1 - .01 else 0) * t
    for i in range(3): xa, xb = wx0 + (wx1 - wx0) * i / 3, wx0 + (wx1 - wx0) * (i + 1) / 3; b.quad((xa, -wy, zs), (xb, -wy, zs), (lean(xb, 1), -wy, zt), (lean(xa, 1), -wy, zt), gl)
    for i in range(2): b.quad((wx0, wy - wy * i, zs), (wx0, -wy * i, zs), (wx0, -wy * i, zt), (wx0, wy - wy * i, zt), gl); b.quad((wx1, -wy + wy * i, zs), (wx1, wy * i, zs), (wx1 + o, wy * i, zt), (wx1 + o, -wy + wy * i, zt), gl)
    for i in range(4): x = wx0 + (wx1 - wx0) * i / 3; beam(b, (x, -wy, zs), (lean(x, 1), -wy, zt), .09, .06, cream)
    for y in (0, wy): beam(b, (wx0, y, zs), (wx0, y, zt), .08, .08, cream)
    b.box(wx0 - .22, wx1 + .42, -wy - .24, wy + .24, zt, zt + .10, och); b.box(wx0 - .14, wx1 + .34, -wy - .16, wy + .16, zt + .10, zt + .13, cream, 'u'); zr = zt + .13
    # funnel, mast, monitor, search light, rails
    b.prism([(-1.35, z1 + .1), (-.45, z1 + .1), (-.50, z1 + 1.95), (-1.50, z1 + 1.95)], -.62, .62, och); b.prism([(-1.46, z1 + 1.42), (-.48, z1 + 1.42), (-.49, z1 + 1.72), (-1.485, z1 + 1.72)], -.635, .635, M.white); b.prism([(-1.50, z1 + 1.95), (-.50, z1 + 1.95), (-.52, z1 + 2.12), (-1.53, z1 + 2.12)], -.60, .60, M.black); e = Art(.6, .6, 260); emblem(e, 'marti', .3, .3, .26, '#f4efe2'); b.quad((-1.28, -.625, z1 + .72), (-.68, -.625, z1 + .72), (-.68, -.625, z1 + 1.32), (-1.28, -.625, z1 + 1.32), over(och, 'tg_emb', seed=1)); b.quad((-1.28, -.638, z1 + .72), (-.68, -.638, z1 + .72), (-.68, -.638, z1 + 1.32), (-1.28, -.638, z1 + 1.32), _emb('tg_emblem', '#d9912a', e))
    for y in (-.25, .25): b.tube([(-1.05, y, z1 + 2.1), (-1.08, y, z1 + 2.42), (-1.20, y, z1 + 2.55)], .07, M.steel, 7, caps=True)
    mx = 1.05; b.lathe([(.07, 0), (.045, 2.5), (0, 2.52)], M.white, 8, mx, 0, zr); b.tube([(mx, -.75, zr + 1.45), (mx, .75, zr + 1.45)], .025, M.white, 5, caps=True); b.tube([(mx - .05, 0, zr + 2.0), (-.9, 0, z1 + 2.15)], .02, M.white, 4); [b.lathe([(.05, 0), (.06, .02), (.06, .12), (.04, .15), (0, .16)], S.flat('l_amber', '#f0901c', .25, spec=.9, dirt=.1) if i else M.lamp, 8, mx + .09, 0, zr + .55 + .5 * i) for i in range(3)]; b.bevbox(mx + .25 - .55, mx + .25 + .55, -.06, .06, zr + 1.05, zr + 1.17, M.white, .02); b.lathe([(.06, zr), (.05, zr + 1.05)], M.white, 7, mx + .25, 0)
    with b.at(2.6, -.75, zr): b.lathe([(.05, 0), (.05, .22)], M.black, 7); b.tube([(-.02, 0, .30), (.20, 0, .32)], [.14, .15], M.white, 10, caps=True)
    b.tube([(1.9, .55, zr), (1.9, .55, zr + .35), (2.45, .55, zr + .62)], [.06, .06, .035], M.red, 8, caps=True); signalflags(b, (mx, -.7, zr + 1.45), (mx - .02, -.72, zr + .25), 3, .30, .26, seed=2, sag=0)
    zq = z1 + .1
    for x0, x1, y in ((hx0 - .1, .25, -hy - .12),): rail(b, x0, x1, y, zq, M.white, .85, .8, r=.018, toe=False)
    lifebuoy(b, 2.05, -wy - .06, z1 + .62, .27)
    with b.at(-1.6, .75, zq + .24, ry=90): b.lathe([(0, 0), (.24, 0), (.24, 1.0), (0, 1.0)], M.white, 12)
    # aft deck: winch, bitts, ropes, tow hook
    with b.at(-3.35, 0, zd(.25), rot=90): winch(b, 0, 0, 0, M.green)
    for x, y in ((-5.9, -1.15), (-5.9, 1.15), (4.7, 0)): bollard(b, x, y, zd((x + 7) / 14), M.black, .8, 'bitts' if x < 0 else 'tee')
    coil(b, -4.9, -.85, zd(.15), .42, .034, 4, 3, M.rope, 2); coil(b, 4.0, -.75, zd(.79), .32, .03, 3, 2, M.rope_b, 4); b.tube([(-2.0, 0, 1.15), (-2.35, 0, 1.25), (-2.5, 0, 1.05)], .06, M.red, 7, caps=True); sx = h.at(0, 1)[0]; b.tube([(sx + .1, 0, h.sheer(0)), (sx - .35, 0, h.sheer(0) + 1.5)], .022, M.plank, 5); P2 = h.at(.86, 1, 1)
    anchor(b, 5.35, -1.0, 1.42, .55, M.black, flat=True)
    with own(b, 80):                                                          # the far side: hull with rubbing strake and tyres, house, wheelhouse windows
        h.far(b, hull, 22, 7); b.tube(h.line(.70, 22, .05, 1, u1=.93), .075, M.rubber, 6, caps=True)
        for u in (.12, .30, .48, .66):
            x, y, z = h.at(u, .72, 1)
            with b.at(x, y, 0, rot=180): tyre(b, 0, -.10, z - .02, .36, .17, M.rubber, rx=90, n=12, plain=True); [b.tube([(sx * .16, -.10, z + .20), (sx * .11, -.03, z + .34 + max(.06, h.sheer(u) - z - .37))], .015, M.rust, 3) for sx in (-1, 1)]
        with b.at(0, 0, 0, rot=180):
            for x in (.35, -1.45, -2.35): port(b, x, -hy, 2.20, .19, cream, gl)
            b.box(-.90, -.25, -hy - .035, -hy, z0 + .18, z0 + 1.95, och, 'b'); port(b, -.575, -hy - .035, 2.18, .13, och, gl); b.box(-.80, -.74, -hy - .07, -hy - .03, 1.55, 1.60, M.steel, 'b'); b.box(-hx1, -hx0, -hy - .02, -hy, z0, z0 + .14, och, 'b')
            b.quad((.68, -.638, z1 + .72), (1.28, -.638, z1 + .72), (1.28, -.638, z1 + 1.32), (.68, -.638, z1 + 1.32), _emb('tg_emblem', '#d9912a', e))
        b.box(wx0, wx1, -wy, wy, z1 + .1, zs, cream, 'flrtu'); b.box(wx0 - .02, wx1 + .02, -wy - .03, wy + .03, zs - .05, zs + .01, och, 'flrtu')
        for i in range(3): xa, xb = wx0 + (wx1 - wx0) * i / 3, wx0 + (wx1 - wx0) * (i + 1) / 3; b.quad((xb, wy, zs), (xa, wy, zs), (lean(xa, 1), wy, zt), (lean(xb, 1), wy, zt), gl)
        for i in range(4): x = wx0 + (wx1 - wx0) * i / 3; beam(b, (x, wy, zs), (lean(x, 1), wy, zt), .09, .06, cream, caps=False)
    b.extras.update(kind='boat', water=0.0); return b


def _emb(name, ground, art):
    m = paint(name + '_p', ground, .3, 77, 0, side='u', age=.6); im = art.lin()
    def f(q): r = m.f(q); t = sample(im, q.uv[:, 0], q.uv[:, 1], False, 1.5); r['c'] = mix(r['c'], t[:, :3], t[:, 3] * .95); return r
    return Mat(name, f, avg=m.avg, rough=.5)


def port(b, x, y, z, r, m, gl):
    """Round porthole with rim (front to −y)."""
    with b.at(x, y, z, rx=90): b.lathe([(r + .05, 0), (r + .05, .03), (r + .015, .04), (r, .03), (r, .005)], m, 14)
    n = 12; b.face([(x + r * math.cos(2 * math.pi * i / n), y - .006, z + r * math.sin(2 * math.pi * i / n)) for i in range(n)], gl, [(.5 + .5 * math.cos(2 * math.pi * i / n), .5 + .5 * math.sin(2 * math.pi * i / n)) for i in range(n)])


def anchor(b, x, y, z, s=1.0, m=None, flat=False):
    """Stockless anchor hanging in front of a wall, height about 1.3 s; crown at the lower end."""
    m = m or M.black; b.bevbox(x - .06 * s, x + .06 * s, y - .06 * s, y + .06 * s, z - .55 * s, z + .55 * s, m, .015 * s); ringof(b, x, y, z + .62 * s, .09 * s, .025 * s, m, 10, 5, rx=90); b.bevbox(x - .36 * s, x + .36 * s, y - .11 * s, y + .09 * s, z - .70 * s, z - .50 * s, m, .03 * s)
    for sx in (-1, 1): b.prism([(x + sx * .22 * s, z - .60 * s), (x + sx * .42 * s, z - .55 * s), (x + sx * .50 * s, z + .02 * s), (x + sx * .40 * s, z + .10 * s), (x + sx * .28 * s, z - .10 * s)][::sx], y - .10 * s, y + .02 * s, m)


def netmat(name, a, c, seed=0):
    """Heap of fishing net: mesh lines, folds, corks."""
    A, B2 = C(a), C(c)
    def f(q): n = q.fbm(5, 5, .65, seed); w = q.fbm(2.2, 4, .6, seed + 1) * 3; l = np.minimum(np.abs(((q.u + w * .10) * 24 + (q.v) * 13) % 1 - .5), np.abs(((q.u + w * .07) * 21 - (q.v) * 15) % 1 - .5)); k = step(l, .16, .06); c_ = sc(mix(A, B2, step(n, .35, .65)), .35 + .75 * k + .5 * (n - .5)); return dict(c=c_, h=.012 * k + .05 * n, paint=0.0, rough=.95)
    return Mat(name, f, avg=(A + B2) / 2, rough=.95)


def ball(b, x, y, z, r, m, n=8): b.lathe([(0, -r), (r * .72, -r * .70), (r, 0), (r * .72, r * .70), (0, r)], m, n, x, y, z)


def fishbox(b, x, y, z, m, rot=0, full=True, w=.56, d=.36, h=.17):
    """Plastic crate with the catch of the day."""
    def fish(q): e, f2, r, _ = cells(np.column_stack([q.x * 9 + q.y * 3, q.y * 34]), 1.0, .8, 7); n = q.fbm(30, 2, .5, 8); k = step(f2, .02, .16); return dict(c=mix(C('#41525e'), C('#c9d3d6'), np.clip(k * (.35 + .75 * r) + (n - .5) * .4, 0, 1)), h=.02 * k, paint=0.0, rough=.25)
    with b.at(x, y, z, rot=rot): b.box(-w / 2, w / 2, -d / 2, d / 2, 0, h, m, 'tb'); t = .018; b.box(-w / 2, w / 2, d / 2 - t, d / 2, h - .06, h, m, 'bu'); b.box(-w / 2, w / 2, -d / 2, -d / 2 + t, h - .06, h, m, 'fu'); [b.box(s_ * (w / 2 - t / 2) - t / 2, s_ * (w / 2 - t / 2) + t / 2, -d / 2, d / 2, h - .06, h, m, 'u') for s_ in (-1, 1)]; b.quad((w / 2, d / 2, 0), (-w / 2, d / 2, 0), (-w / 2, d / 2, h), (w / 2, d / 2, h), m, .4); b.quad((-w / 2 + t, -d / 2 + t, h - .045), (w / 2 - t, -d / 2 + t, h - .045), (w / 2 - t, d / 2 - t, h - .045), (-w / 2 + t, d / 2 - t, h - .045), once('fish', lambda: Mat('l_fish', fish, avg='#93a2a8', rough=.25, spec=.8)) if full else M.dark)


def fishboat(name, seed, title, base, bands, trim, style):
    """Wooden fishing boat of the Bosphorus, 7 m, pointed at both ends, high stem."""
    b = B(name, seed); h = Hull(6.9, 2.35, lambda u: .62 + .22 * max(0, .35 - u) ** 2 * 6 + .72 * max(0, (u - .35) / .65) ** 2.3, .42, .55, .22, .42, .30, .85, .50); n = Art(1.5, .62, 260); T.write(n.im, title, n.p(.75, .31), round(.36 * n.k), bands[0][2] if style != 2 else '#1d3f4a', 'BarlowCondensed-700', 'mm', .03 * n.k); n.d = ImageDraw.Draw(n.im); k = f'fb{seed}'
    hull = boatpaint(k, base, bands, '#8a3427', seed, [(n.shear(.10), 'f', .72, 2.12, .13, .71), (n.shear(-.10), 'b', -2.12, -.72, .13, .71)], 8, True, .10); inn = S.paintwood(k + 'i', trim, 'u', .14, .55, seed + 1, tint=0); dk = S.wood(k + 'd', '#a9835a', 'u', .11, .55, seed + 2); tr = S.paintwood(k + 't', trim, 'u', 0, .5, seed + 3, tint=0); wh = S.paintwood(k + 'w', '#ece7db', 'v', .13, .28, seed + 4, tint=0); wd = M.plank
    zd = lambda u: .20 + .20 * max(0, (u - .6) / .4) if style else .22 + .24 * max(0, (u - .55) / .45); h.build(b, hull, 16, 6, .045, inn, dk, zd); b.tube(h.line(1.0, 16, .015), .032, tr, 6, caps=True); b.tube(h.line(1.0, 16, -.015, 1), .028, tr, 5); b.tube(h.line(.84, 16, .012), .018, tr, 5)
    sx = h.L / 2; st = [(h.at(1, v)[0] + .015, 0, h.at(1, v)[2]) for v in (.05, .35, .65, 1.0)] + [(sx + .07, 0, h.sheer(1) + .20), (sx + .02, 0, h.sheer(1) + .38)]; [beam(b, p_, q_, .09, .15, tr, up=(1, 0, .3)) for p_, q_ in zip(st, st[1:])]; P = [(h.at(0, v)[0] - .03, 0, h.at(0, v)[2]) for v in (.05, .5, 1.0)] + [(-sx - .02, 0, h.sheer(0) + .16), (-sx + .05, 0, h.sheer(0) + .30)]; [beam(b, p_, q_, .08, .13, tr, up=(1, 0, .3)) for p_, q_ in zip(P, P[1:])]
    for u in (.24, .46, .68): x, y, z = h.at(u, 1); hw = -y - .05; b.box(x - .13, x + .13, -hw, hw, z - .16, z - .12, dk, 'u')                         # thwarts
    for u in (.22, .42, .60): x, y, z = h.at(u, .80); ball(b, x, y - .11, z - .16, .115, S.flat('l_float_o', '#e8622a', .45, vary=.1)); b.tube([(x, y - .03, z + .16), (x, y - .10, z - .05)], .010, M.rope, 4)
    b.tube([(-sx + .25, .12, .95), (-sx - .42, .20, .30), (-sx - .46, .20, -.30)], [.03, .03, .02], wd, 5) if style == 1 else None
    r = b.r; fo, fy, fw = S.flat('l_float_o', '#e8622a', .45, vary=.1), S.flat('l_float_y', '#efc02f', .45, vary=.1), S.flat('l_float_w', '#f1ede2', .45, vary=.1); gl = cabglass()
    if style == 0:                                                            # wheelhouse aft, nets on the foredeck
        x0, x1, w, z0, z1, z2 = -2.35, -.85, .72, .30, 1.35, 2.12; b.box(x0, x1, -w, w, z0, z1, wh, 'bu'); b.box(x0 - .02, x1 + .02, -w - .02, w + .02, z1 - .03, z1 + .03, tr, 'b')
        for i in range(2): xa, xb = x0 + (x1 - x0) * i / 2, x0 + (x1 - x0) * (i + 1) / 2; b.quad((xa, -w + .01, z1), (xb, -w + .01, z1), (xb, -w + .01, z2), (xa, -w + .01, z2), gl)
        b.quad((x0 + .01, w, z1), (x0 + .01, -w, z1), (x0 + .01, -w, z2), (x0 + .01, w, z2), gl); b.quad((x1 - .01, -w, z1), (x1 - .01, w, z1), (x1 - .01, w, z2), (x1 - .01, -w, z2), gl)
        for x in (x0, (x0 + x1) / 2, x1): b.box(x - .035, x + .035, -w - .012, -w + .03, z1, z2, wh, 'btu')
        with b.at(x0, 0, 0, rot=-90): b.box(-.30, .28, -.022, 0, z0 + .06, z1 - .06, tr, 'b'); b.box(-.24, .22, -.030, -.022, z0 + .14, z1 - .14, wh, 'b'); b.box(.14, .19, -.06, -.02, .92, .96, M.brass, 'b'); b.tube([(-.62, -.02, 1.22), (-.60, -.05, 1.10), (-.46, -.05, 1.10), (-.44, -.02, 1.22)], .012, M.rope, 4)
        for y in (0, w): b.box(x0 - .012, x0 + .03, y - .035, y + .035, z1, z2, wh, 'tu'); b.box(x1 - .03, x1 + .012, y - .035, y + .035, z1, z2, wh, 'tu')
        b.bevbox(x0 - .14, x1 + .22, -w - .13, w + .13, z2, z2 + .09, tr, .02); b.box(x0 - .10, x1 + .18, -w - .09, w + .09, z2 + .09, z2 + .10, wh, 'u'); b.blob(1.15, .05, .62, .80, .52, .34, netmat('l_net_g', '#2f7f74', '#5fae96', 1), 3, .30, 14, 8); [ball(b, 1.15 + r.uniform(-.7, .7), r.uniform(-.45, .25), .80 + r.uniform(-.05, .16), .075, m) for m in (fw, fo, fw, fy, fw, fo, fw)]
        b.lathe([(.035, 0), (.022, 1.75), (0, 1.76)], wd, 7, -.35, 0, .9); b.tube([(-.35, 0, 2.55), (2.9, 0, 1.45)], .007, M.rope, 3); b.tube([(-.35, 0, 2.6), (-1.6, 0, z2 + .1)], .007, M.rope, 3); b.lathe([(.05, 0), (.06, .02), (.06, .13), (.03, .17), (0, .18)], M.lamp, 8, -.35, 0, 2.65); lifebuoy(b, -1.6, -w - .07, .88, .22); b.tube([(x0 + .3, .35, z2 + .1), (x0 + .3, .35, z2 + .55), (x0 + .18, .35, z2 + .62)], .035, M.steel, 6, caps=True); coil(b, 2.35, 0, .62, .22, .022, 3, 2, M.rope_b, 5)
    elif style == 1:                                                          # open boat with awning, night lamps, crates
        for x in (-2.35, -.55):
            for y in (-.70, .70): b.tube([(x, y, .55), (x, y, 2.0)], .022, wd, 5)
        aw = S.cloth('l_awn', '#f1ede2', '#c8402f', 'stripe', 9, 6, .1); f_ = lambda u, v: (-2.6 + 2.3 * u, -.88 + 1.76 * v, 2.02 + .20 * math.sin(math.pi * v) - .03 * math.sin(math.pi * u * 2) ** 2)
        with b.moving(wind=.12): b.sheet(f_, 4, 5, aw); b.sheet(lambda u, v: (-2.6 + 2.3 * u, -.88, 1.90 + .12 * v), 9, 1, aw); b.sheet(lambda u, v: (-2.6, .88 - 1.76 * u, 1.90 + (.12 + .20 * math.sin(math.pi * u)) * v), 6, 1, aw)
        b.box(-1.9, -1.0, -.32, .32, .24, .66, wh, 'u'); b.box(-1.94, -.96, -.36, .36, .66, .70, tr); b.tube([(-1.9, .2, .5), (-2.0, .2, .95)], .035, M.steel, 6, caps=True); blue = S.flat('l_boxblue', '#2f6ea8', .5, vary=.1, dirt=.3)
        fishbox(b, .35, -.28, .24, blue, 3); fishbox(b, .32, .26, .24, blue, -5); fishbox(b, 1.02, -.12, .24, S.flat('l_boxorange', '#e07a2c', .5, vary=.1, dirt=.3), 88); fishbox(b, .34, -.26, .41, blue, -2)
        for x in (-2.2, -1.45, -.7): b.lathe([(.11, 0), (.09, .06), (.03, .10), (0, .11)], M.white, 10, x, -.62, 1.82); b.lathe([(0, -.03), (.07, -.02), (.08, .0)], M.lamp, 8, x, -.62, 1.82)
        b.blob(2.05, 0, .62, .42, .38, .22, netmat('l_net_r', '#9a4a32', '#c97a4c', 2), 5, .3, 11, 7); b.tube([(-.9, -.52, .52), (2.2, -.40, .78)], .022, wd, 5); b.tube([(-1.1, -.44, .55), (2.0, -.30, .80)], .022, wd, 5); [ball(b, 1.6 + .25 * i, .30, .60, .085, m) for i, m in enumerate((fy, fo, fw))]
    else:                                                                     # cuddy forward, net drum aft
        x0, x1, w, z0, z1 = .50, 1.62, .58, .34, 1.28; b.prism([(x0, z0), (x1 + .25, z0 + .1), (x1 + .10, z1 - .10), (x0, z1)], -w, w, wh); b.prism([(x0 - .10, z1), (x1 + .18, z1 - .115), (x1 + .18, z1 - .055), (x0 - .10, z1 + .06)], -w - .07, w + .07, tr); [port(b, x, -w, .88, .11, tr, gl) for x in (.80, 1.32)]; b.tube([(x0 + .1, 0, z1), (x0 + .1, 0, z1 + 1.45)], .025, wd, 6); [b.tube([(x0 + .1, 0, z1 + 1.35), (x, 0, z)], .007, M.rope, 3) for x, z in ((3.1, 1.5), (-3.1, 1.0))]; b.lathe([(.05, 0), (.06, .02), (.06, .13), (.03, .17), (0, .18)], M.lamp, 8, x0 + .1, 0, z1 + 1.45)
        with b.at(-1.95, .62, .72, rx=90): b.lathe([(0, 0), (.40, 0), (.40, .05), (.12, .06)], M.blue, 14); b.lathe([(.30, .06), (.34, .25), (.31, .62), (.34, .95), (.30, 1.16)], netmat('l_net_b', '#2d5f8f', '#5b93b8', 3), 14); b.lathe([(.12, 1.16), (.40, 1.17), (.40, 1.22), (0, 1.22)], M.blue, 14)
        b.box(-2.05, -1.85, -.52, .56, .22, .40, M.blue, 'u'); fishbox(b, -.75, -.25, .22, S.flat('l_boxorange', '#e07a2c', .5, vary=.1, dirt=.3), 5); fishbox(b, -.72, .22, .22, S.flat('l_boxblue', '#2f6ea8', .5, vary=.1, dirt=.3), -4); fishbox(b, -.12, .02, .22, S.flat('l_boxorange', '#e07a2c', .5, vary=.1, dirt=.3), 92)
        for i, (x, m) in enumerate(((-2.75, fo), (-2.62, fy))): b.tube([(x, -.16 + .2 * i, .45), (x - .12, -.16 + .2 * i, 2.15)], .014, wd, 4); ball(b, x - .02, -.16 + .2 * i, .85, .11, m)
        for i, x in enumerate((-2.85, -2.72)):
            fm = S.cloth('l_buoyflag' + str(i), ('#d8342b', '#1f2a33')[i], ('#d8342b', '#1f2a33')[i], 'plain', 1, i); y = -.16 + .2 * i
            with b.moving(wind=.6): b.face([(x - .01, y, 1.80), (x - .42, y - .04, 1.88), (x - .40, y + .03, 2.12), (x - .02, y, 2.12)][::-1], fm, [(1, 1), (0, 1), (0, 0), (1, 0)]); b.face([(x - .01, y + .004, 1.80), (x - .42, y - .036, 1.88), (x - .40, y + .034, 2.12), (x - .02, y + .004, 2.12)], fm, [(1, 0), (0, 0), (0, 1), (1, 1)])
        coil(b, 2.5, 0, .66, .20, .022, 3, 2, M.rope, 8)
    with own(b, 79):                                                          # the far side: the trail looks at it from the shore
        h.far(b, hull, 16, 6); b.tube(h.line(.84, 16, .012, 1), .018, tr, 5)
        if style == 0:                                                        # back of the wheelhouse with its windows
            b.box(x0, x1, -w, w, z0, z1, wh, 'flrtu'); b.box(x0 - .02, x1 + .02, -w - .02, w + .02, z1 - .03, z1 + .03, tr, 'flrtu')
            for i in range(2): xa, xb = x0 + (x1 - x0) * i / 2, x0 + (x1 - x0) * (i + 1) / 2; b.quad((xb, w - .01, z1), (xa, w - .01, z1), (xa, w - .01, z2), (xb, w - .01, z2), gl)
            for x in (x0, (x0 + x1) / 2, x1): b.box(x - .035, x + .035, w - .03, w + .012, z1, z2, wh, 'ftu')
        elif style == 1:                                                      # awning from below, its valances from the other side
            with b.moving(wind=.12): b.quad((-2.59, .87, 1.965), (-.31, .87, 1.965), (-.31, -.87, 1.965), (-2.59, -.87, 1.965), aw); b.sheet(lambda u, v: (-.3, -.88 + 1.76 * u, 1.965 + (.055 + .20 * math.sin(math.pi * u)) * v), 6, 1, aw); b.sheet(lambda u, v: (-.3 - 2.3 * u, .88, 1.90 + .12 * v), 9, 1, aw); a_, c_, d_, e_, z_, y_ = -2.585, -.31, -.865, .865, 1.90, 1.97; b.quad((a_, e_, z_), (c_, e_, z_), (c_, e_, y_), (a_, e_, y_), aw); b.quad((c_, d_, z_), (a_, d_, z_), (a_, d_, y_), (c_, d_, y_), aw); b.quad((a_, d_, z_), (a_, e_, z_), (a_, e_, y_), (a_, d_, y_), aw)
        else: [b.quad((x + .13, w + .003, z), (x - .13, w + .003, z), (x - .13, w + .003, z + .22), (x + .13, w + .003, z + .22), gl) for x, z in ((.80, .77), (1.32, .77))]
    b.extras.update(kind='boat', water=0.0); return b


def boat_a(): return fishboat('boat_a', 401, 'UMUT', '#efeadd', [(.86, 1.02, '#1f5f9a'), (.80, .83, '#1f5f9a'), (.0, .30, '#24506f')], '#2a6ea8', 0)
def boat_b(): return fishboat('boat_b', 411, 'NAZLI', '#efeadd', [(.84, 1.02, '#b8372b'), (.76, .80, '#2f7d56')], '#b8402f', 1)
def boat_c(): return fishboat('boat_c', 421, 'DERYA', '#2f9a94', [(.88, 1.02, '#efc23a'), (.80, .84, '#efeadd')], '#efc23a', 2)


# ==================================================================================================== cranes
def taper(b, p, q, a, c, m, up=(0, 1, 0), caps=False):
    """Box member from p to q whose section changes from a = (w, h) to c = (w, h)."""
    p, q = np.array(p, float), np.array(q, float); d = q - p; d /= np.linalg.norm(d); s_ = np.cross(np.array(up, float), d); s_ /= np.linalg.norm(s_); u = np.cross(d, s_); R_ = lambda o, w, h: [o + s_ * x * w / 2 + u * y * h / 2 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; A, C_ = R_(p, *a), R_(q, *c)
    for i in range(4): k = (i + 1) % 4; b.quad(A[i], A[k], C_[k], C_[i], m)
    if caps: b.quad(*A[::-1], m); b.quad(*C_, m)


def lattice(b, p, q, secs, n, m, chord=.16, brace=.08, side=(0, 1, 0), rungs=True, tri=False, chords=None, k=4):
    """Lattice girder from p to q. secs: [(t, half width along `side`, half height)], n bays; tri: three chords (one on top)."""
    p, q, sd = np.array(p, float), np.array(q, float), np.array(side, float); d = (q - p) / np.linalg.norm(q - p); up = np.cross(d, sd); up /= np.linalg.norm(up); up = up if up[2] >= 0 or abs(up[2]) < 1e-6 else -up; T1 = [x[0] for x in secs]
    def corner(t, i): w, h = np.interp(t, T1, [x[1] for x in secs]), np.interp(t, T1, [x[2] for x in secs]); s_ = [(-1, -1), (1, -1), (1, 1), (-1, 1)][i] if not tri else [(-1, -1), (1, -1), (0, 1)][i]; return p + (q - p) * t + sd * w * s_[0] + up * h * s_[1]
    N = 3 if tri else 4
    for i in range(N):
        for t0, t1 in zip(T1, T1[1:]): beam(b, corner(t0, i), corner(t1, i), chord, chord, chords or m, up=tuple(up), caps=False)
    bar = (lambda u, v: b.tube([u, v], brace * .62, m, 3)) if k == 3 else (lambda u, v: beam(b, u, v, brace, brace, m, up=tuple(up), caps=False))
    for j in range(n):
        t0, t1 = T1[0] + (T1[-1] - T1[0]) * j / n, T1[0] + (T1[-1] - T1[0]) * (j + 1) / n
        for i in range(N):
            a, c = (i, (i + 1) % N) if j % 2 else ((i + 1) % N, i); bar(corner(t0, a), corner(t1, c))
            if rungs and j and (i % 2 == 1 or tri): bar(corner(t0, i), corner(t0, (i + 1) % N))
    return corner


def sheave(b, x, y, z, r, m, w=.14, n=14):
    with b.at(x, y + w / 2, z, rx=90): b.lathe([(0, 0), (r * .86, 0), (r, .0), (r, w * .2), (r * .88, w * .5), (r, w * .8), (r, w), (r * .86, w), (r * .80, w * .7), (r * .3, w * .7), (r * .25, w * 1.1), (0, w * 1.1)][1:], m, n)


def crane_portal():
    """Slewing portal crane of a shipyard, 32 m high: portal on rails, machine house, A-frame, lattice jib raised to the right, hook block."""
    b = B('crane_portal', 431); mn = paint('cr_main', WHITE, .42, 432, 1.0, side='u', age=.7, low=0, grain=.4, plates=1.9); wh = paint('cr_white', '#e6e2d6', .42, 433, 0, side='u', age=.8, low=0, grain=.6); dk = paint('cr_dark', '#3b4247', .7, 434, 0, side='u', age=.8); ye = M.yellow; gl = cabglass(); hz = hazard('l_hz1', seed=1); ro = M.black
    X, Y, zp = 4.6, 3.9, 9.2
    for sx in (-1, 1):                                                        # bogies and legs
        for sy in (-1, 1):
            x, y = sx * X, sy * Y; b.bevbox(x - 1.45, x + 1.45, y - .20, y + .20, .82, 1.30, mn, .04, 'b')
            for k in (-1, 1):
                xk = x + k * .82; b.box(xk - .58, xk + .58, y - .17, y + .17, .34, .72, dk, 'b'); b.box(xk - .10, xk + .10, y - .19, y + .19, .60, .90, dk, 'btu')
                for w in (-.33, .33):
                    if sy < 0:
                        with b.at(xk + w, y - .17, .30, rx=90): b.lathe([(.30, -.02), (.30, .05), (.255, .06), (.10, .05), (.09, .09), (0, .09)], M.steel, 12)
                    else: b.box(xk + w - .22, xk + w + .22, y - .1, y, .02, .5, dk, 'btu')
            b.box(x + sx * 1.45 - (.22 if sx < 0 else 0), x + sx * 1.45 + (.22 if sx > 0 else 0), y - .10, y + .10, .95, 1.17, ro, 'b'); b.box(x - .55, x + .55, y - .206, y - .20, .86, 1.26, hz, 'b') if sy < 0 else None
            taper(b, (x, y, 1.25), (sx * 3.35, sy * 3.0, zp), (.95, .55), (.70, .95), mn, up=(0, 1, 0))
    for sy in (-1, 1): beam(b, (-X + .3, sy * 3.82, 2.15), (X - .3, sy * 3.82, 2.15), .32, .55, mn, caps=False)
    for sx in (-1, 1): lz = 5.6; xz = sx * (X - 1.25 * (lz - 1.25) / (zp - 1.25)); beam(b, (xz, -3.4, lz), (xz, 3.4, lz), .30, .42, mn, caps=False); beam(b, (xz, -3.35, lz + .2), (sx * 3.4, 2.9, zp), .20, .20, mn, caps=False); beam(b, (xz, 3.35, lz + .2), (sx * 3.4, -2.9, zp), .20, .20, mn, caps=False)
    n4 = Art(6.6, 1.3, 110); n4.text('LİMAN', 2.2, .64, 1.15, '#f4efe2', 'BarlowCondensed-800i', spacing=.08); n4.text('4', 5.85, .64, 1.5, '#f4efe2', 'BarlowCondensed-800i'); gd = paint('cr_gird', WHITE, .5, 435, 1.0, [(n4.lin(), 'f', -3.3, 3.3, zp + .02, zp + 1.32)], side='f', age=.7, low=0, grain=.4, plates=1.3)
    b.quad((-4.1, -3.4, zp), (4.1, -3.4, zp), (4.1, -3.4, zp + 1.35), (-4.1, -3.4, zp + 1.35), gd, .5); b.box(-4.1, 4.1, -3.4, -2.6, zp, zp + 1.35, mn, 'f'); b.box(-4.1, 4.1, 2.6, 3.4, zp, zp + 1.35, mn, 'b')
    for x in (-3.4, 3.4): b.box(x - .45, x + .45, -2.6, 2.6, zp + .1, zp + 1.3, mn, 'fb')
    zd = zp + 1.35; b.box(-4.45, 4.45, -3.75, 3.75, zd, zd + .07, dk); rail(b, -4.4, 4.4, -3.70, zd + .07, ye, 1.0, 1.75, r=.024, toe=False)
    with b.at(-4.40, 0, 0, rot=-90): rail(b, -3.7, 3.7, 0, zd + .07, ye, 1.0, 1.85, r=.024, toe=False)
    b.lathe([(2.0, zd + .07), (1.75, zd + .5), (1.55, zd + 2.2), (1.62, zd + 2.21), (1.62, zd + 2.5)], mn, 20); b.lathe([(1.55, zd + 2.5), (1.85, zd + 2.5), (1.85, zd + 2.75), (1.7, zd + 2.76)], dk, 20); zu = zd + 2.76
    b.box(-6.9, 3.4, -1.75, 1.75, zu, zu + .55, mn, ''); zh = zu + .55                                                     # turntable
    hs = clad(paint('cr_house', '#e6e2d6', .42, 436, 0, [], (), [(x, zh + 3.2, 1.6, .05, .8) for x in (-4.6, -3.1, -1.2, -.2)], 'f', low=0, age=.9, grain=.4), 'cr_house2', .22, .028, 'x'); b.box(-5.4, .7, -1.65, 1.65, zh, zh + 3.1, hs, 'tl'); b.quad((-5.4, 1.65, zh), (-5.4, -1.65, zh), (-5.4, -1.65, zh + 3.1), (-5.4, 1.65, zh + 3.1), clad(wh, 'cr_house3', .22, .028, 'y'))
    b.box(-5.6, .9, -1.85, 1.85, zh + 3.1, zh + 3.22, dk); [b.box(x, x + .95, -1.69, -1.65, zh + 1.55, zh + 2.35, gl, 'b') for x in (-3.3, -1.15)]; [b.box(-4.85, -3.85, -1.71, -1.65, zh + .5 + i * .16, zh + .60 + i * .16, dk, 'b') for i in range(7)]; b.box(-2.05, -1.30, -1.70, -1.65, zh + .02, zh + 2.05, mn, 'b'); b.box(-1.9, -1.45, -1.71, -1.70, zh + 1.2, zh + 1.75, gl, 'b')
    c25 = Art(1.3, 1.2, 130); c25.text('25 t', .65, .6, 1.0, '#26262a', 'BarlowCondensed-700'); b.box(-7.7, -5.6, -1.55, 1.55, zu - .35, zu + 2.4, over(S.concrete('cr_cw', '#b0a998', stain=.9, seed=437), 'cr_cw2', [(c25.lin(), 'f', -7.3, -6.0, zu + .4, zu + 1.6)], seed=437), 'b')
    rail(b, -5.3, .9, -1.74, zh + 3.22, ye, .9, 1.55, r=.022, toe=False); b.box(-4.2, -3.2, -.5, .5, zh + 3.2, zh + 3.75, wh, 'u'); turbine(b, -2.2, 0, zh + 3.25, .35)
    # cabin of the driver
    x0, x1, y0, y1, z0, z1 = 2.1, 4.15, -3.05, -1.75, zu - .45, zu + 1.95; b.box(x0, x1, y0, y1, z0, z0 + .75, wh, ''); b.box(x0 - .1, x1 + .35, y0 - .1, y1 + .05, z1, z1 + .12, mn); xm = x0 + .85
    b.quad((xm, y0, z0 + .75), (x1, y0, z0 + .75), (x1 + .25, y0, z1), (xm, y0, z1), gl); b.quad((x0, y0, z0 + .75), (xm - .06, y0, z0 + .75), (xm - .06, y0, z1), (x0, y0, z1), wh); b.quad((x0, y1, z0 + .75), (x0, y0, z0 + .75), (x0, y0, z1), (x0, y1, z1), wh); b.quad((x1, y0, z0 + .75), (x1, y1, z0 + .75), (x1 + .25, y1, z1), (x1 + .25, y0, z1), gl); b.box(xm - .06, xm, y0 - .01, y0 + .05, z0 + .75, z1, mn, 'b'); beam(b, (x1, y0, z0 + .75), (x1 + .25, y0, z1), .06, .06, mn); b.box(x0 + .12, x0 + .68, y0 - .012, y0, z0 + 1.25, z0 + 1.95, gl, 'b'); b.box(x0 - .02, x1 + .05, y0 - .02, y0, z0 + .70, z0 + .78, mn, 'b')
    # A-frame
    top = np.array((-1.2, 0, zh + 11.0))
    for sy in (-1, 1): beam(b, (1.9, sy * 1.45, zh), top + (0, sy * .55, 0), .34, .34, mn, caps=False); beam(b, (-4.9, sy * 1.5, zh + 3.2), top + (0, sy * .55, 0), .26, .26, mn, caps=False)
    F = lambda t, sy: np.array((1.9, sy * 1.45, zh)) * (1 - t) + (top + (0, sy * .55, 0)) * t; Bk = lambda t, sy: np.array((-4.9, sy * 1.5, zh + 3.2)) * (1 - t) + (top + (0, sy * .55, 0)) * t; ts = (.32, .50, .68, .85)
    for k, t in enumerate(ts):
        beam(b, F(t, -1), F(t, 1), .16, .16, mn, caps=False); t2 = ts[k + 1] if k + 1 < len(ts) else 1.0; beam(b, F(t, -1 if k % 2 else 1), F(t2, 1 if k % 2 else -1), .11, .11, mn, caps=False)
        tb = max(.05, (t * 11.0 - 3.2) / 7.8); [beam(b, F(t, sy), Bk(tb, sy), .12, .12, mn, caps=False) for sy in (-1, 1)]; k < 3 and [beam(b, F(t2, sy), Bk(tb, sy), .10, .10, mn, caps=False) for sy in (-1, 1)]
    b.box(-1.75, -.65, -.95, .95, top[2] - .05, top[2] + .12, dk); [sheave(b, -1.2, y, top[2] + .55, .48, ye) for y in (-.45, .45)]; [beam(b, (-1.2 + dx, y, top[2] + .1), (-1.2, y, top[2] + .6), .10, .16, mn, caps=False) for y in (-.45, .45) for dx in (-.4, .4)]; b.lathe([(.05, 0), (.04, 1.6), (0, 1.62)], M.white, 6, -1.5, .7, top[2] + .1); b.lathe([(.10, 0), (.10, .18), (0, .22)], S.flat('l_redlamp', '#d8291f', .3, spec=.9, emit=.4), 8, -1.5, .7, top[2] + 1.7)
    # jib
    J0, J1 = np.array((2.9, 0, zh + .35)), np.array((16.6, 0, 31.3)); cn = lattice(b, J0, J1, [(0, 1.15, .12), (.13, 1.05, .85), (.72, .62, .62), (1, .36, .16)], 15, mn, .19, .085); d = (J1 - J0) / np.linalg.norm(J1 - J0); 
    for sy in (-1, 1): b.box(2.6, 3.2, sy * 1.15 - .12, sy * 1.15 + .12, zu + .5, zh + .7, dk)
    [sheave(b, J1[0] + .25, y, J1[2] + .15, .42, ye) for y in (-.22, .22)]; b.box(J1[0] - .5, J1[0] + .5, -.42, -.36, J1[2] - .25, J1[2] + .35, mn); b.box(J1[0] - .5, J1[0] + .5, .36, .42, J1[2] - .25, J1[2] + .35, mn); b.lathe([(.09, 0), (.09, .18), (0, .22)], S.flat('l_redlamp', '#d8291f', .3, spec=.9, emit=.4), 8, J1[0], 0, J1[2] + .6)
    for sy in (-1, 1): b.tube([top + (0, sy * .45, .95), J1 + (.1, sy * .3, .3)], .028, ro, 3); b.tube([top + (.2, sy * .3, .85), cn(.70, 3 if sy < 0 else 2)], .045, ro, 3)
    hx = J1[0] + .67; zb = 11.0
    for y in (-.22, .22): b.tube([(hx, y, J1[2] + .1), (hx, y, zb + 1.2)], .022, ro, 3); b.tube([(hx - .30, y, J1[2] - .2), (hx - .28, y, zb + 1.2)], .022, ro, 3)
    b.bevbox(hx - .62, hx + .34, -.30, .30, zb + .15, zb + 1.35, ye, .06, 'b'); b.box(hx - .62, hx + .34, -.306, -.30, zb + .35, zb + .75, hz, 'b'); hook(b, hx - .14, 0, zb + .55, 2.1, ye)
    # caged ladder on the front left leg, cable drum, lamps
    la, lb = np.array((-X + .10, -4.28, 1.4)), np.array((-3.30, -3.46, zp + 1.4)); s_ = np.array((.24, 0, 0))
    for sg in (-1, 1): b.tube([la + s_ * sg, lb + s_ * sg + (0, -.05, 1.0)], .028, ye, 4)
    for i in range(24): c = la + (lb - la) * (i + .5) / 24; b.tube([c - s_, c + s_], .018, ye, 3)
    for i in range(3, 12): c = la + (lb - la) * i / 11.5; b.tube([c + s_ * 1.2, c + (.34, -.42, 0), c + (0, -.70, 0), c + (-.34, -.42, 0), c - s_ * 1.2], .016, ye, 3)
    for dx, dy in ((.34, -.42), (0, -.70), (-.34, -.42)): b.tube([la + (lb - la) * 3 / 11.5 + (dx, dy, 0), la + (lb - la) * 11 / 11.5 + (dx, dy, 0)], .014, ye, 3)
    with b.at(3.55, -4.10, 2.95, rx=90): b.lathe([(0, 0), (1.15, 0), (1.18, .02), (1.18, .06), (.55, .07), (.55, .10), (.90, .11), (.92, .30), (.55, .31), (.55, .34), (1.18, .35), (1.18, .39), (1.13, .41), (.30, .41), (.22, .50), (0, .50)], S.flat('cr_reel', '#d8762a', .55, vary=.2, dirt=.5), 22)
    b.tube([(4.45, -4.28, 3.1), (4.72, -4.28, 1.6), (4.80, -4.25, .06)], .045, ro, 5)
    for x in (-2.2, 2.2): b.box(x - .28, x + .28, -3.62, -3.42, zp - .30, zp - .02, dk, 'b'); b.quad((x - .24, -3.63, zp - .28), (x + .24, -3.63, zp - .28), (x + .24, -3.63, zp - .06), (x - .24, -3.63, zp - .06), M.lamp)
    b.extras.update(kind='large', hook=[round(float(hx) - .14, 2), 0.0, zb]); return b


def crane_tower():
    """Distant tower crane, 41 m high, jib 27 m to the right."""
    b = B('crane_tower', 441); mn = paint('ct_main', WHITE, .3, 442, 1.0, side='u', age=.6, low=0, grain=.6); con = S.concrete('ct_c', '#aba598', stain=.8, seed=443); dk = M.black; gl = cabglass(); H_ = 33.0
    b.box(-2.6, 2.6, -.35, .35, 0, .55, con, 'bu'); b.box(-.35, .35, -2.6, 2.6, 0, .55, con, 'u'); [b.box(x - .55, x + .55, y - .55, y + .55, .55, 1.5, con, 'u') for x, y in ((-1.9, 0), (1.9, 0), (0, -1.9), (0, 1.9))]
    lattice(b, (0, 0, .5), (0, 0, H_), [(0, .8, .8), (1, .8, .8)], 22, mn, .17, .10, k=3); cl = paint('ct_cl', '#3a6c93', .4, 444, 0, side='u'); 
    for z in (22.0, 25.6): b.box(-1.15, 1.15, -1.15, 1.15, z, z + .10, dk); b.box(-1.05, 1.05, -1.05, 1.05, z, z + .35, cl, 'tu')
    for x, y in ((-1.02, -1.02), (1.02, -1.02), (-1.02, 1.02), (1.02, 1.02)): beam(b, (x, y, 22), (x, y, 25.9), .14, .14, cl)
    for z in (22.1, 25.7): [b.tube([(-1.12, -1.12, z + k), (1.12, -1.12, z + k)], .025, M.yellow, 3) for k in (.55, 1.0)]
    b.lathe([(0, H_), (1.0, H_), (1.05, H_ + .1), (1.05, H_ + .6), (.9, H_ + .7)], dk, 14); z = H_ + .7; b.box(-1.0, 1.0, -.9, .9, z, z + 1.5, mn); tp = np.array((0, 0, z + 7.0)); [beam(b, (x, y, z + 1.4), tp + (x * .12, y * .2, 0), .16, .16, mn, caps=False) for x in (-.8, .8) for y in (-.7, .7)]; [beam(b, (-.8 + .8 * .88 * t, -.7 + .56 * t, z + 1.4 + 5.6 * t), (.8 - .8 * .88 * t, -.7 + .56 * t, z + 1.4 + 5.6 * t), .09, .09, mn, caps=False) for t in (.25, .5, .75)]
    zj = z + .6; c1 = lattice(b, (1.0, 0, zj + .55), (27.0, 0, zj + .55), [(0, .62, .60), (.92, .62, .60), (1, .62, .25)], 20, mn, .13, .075, tri=True, k=3); c2 = lattice(b, (-1.0, 0, zj + .25), (-10.0, 0, zj + .25), [(0, .62, .30), (1, .62, .30)], 7, mn, .13, .075, k=3)
    b.box(-9.9, -7.9, -.75, .75, zj - 1.7, zj + .9, con); b.box(-7.0, -5.0, -.7, .7, zj + .55, zj + 1.9, cl)
    for p_, q_ in ((tp, c1(.42, 2)), (tp, c1(.86, 2)), (tp + (0, -.2, 0), (-8.6, -.5, zj + .55)), (tp + (0, .2, 0), (-8.6, .5, zj + .55))): b.tube([p_, q_], .035, dk, 3)
    b.box(1.05, 2.75, -1.95, -.70, zj - 2.0, zj - 1.25, M.white, ''); b.box(1.05, 2.75, -1.95, -.70, zj - 1.25, zj - .10, gl, 'tu'); b.box(.98, 2.85, -2.0, -.65, zj - .10, zj, M.white); [b.box(x - .04, x + .04, -1.965, -1.90, zj - 1.25, zj - .1, M.white, 'btu') for x in (1.09, 1.9, 2.71)]
    xt = 17.0; b.box(xt - .7, xt + .7, -.55, .55, zj - .32, zj - .12, cl); [b.tube([(xt + dx, 0, zj - .3), (xt + dx * .6, 0, 21.0)], .020, dk, 3) for dx in (-.35, .35)]; hook(b, xt, 0, 21.0, 1.6); [b.tube([(xt, 0, 19.75), (xt + dx, dy, 18.4)], .02, dk, 3) for dx, dy in ((-1.3, -.3), (1.3, -.3), (-1.3, .3), (1.3, .3))]
    for i in range(3): b.box(xt - 1.9, xt + 1.9, -.45 + i * .3, -.20 + i * .3, 18.05, 18.4, M.rust); 
    b.lathe([(.12, 0), (.12, .2), (0, .24)], S.flat('l_redlamp', '#d8291f', .3, spec=.9, emit=.4), 8, tp[0], 0, tp[2] + .1); b.extras.update(kind='far'); return b


# ==================================================================================================== ship in the dry dock
class Bow:
    """Form of a ship's bow seen from ahead: stem at the front (y about 0), hull widening into the picture. at(side, u, z) → point."""
    Y1, Z0, ZW, ZT = 19.0, 1.3, 7.0, 16.0
    def stem(h, z): return float(np.interp(z, [1.3, 3.0, 5.6, 7.0, 9.0, 12.0, 14.4, 16.0], [3.6, 3.2, 2.9, 2.75, 2.15, 1.10, .35, -.10]))
    def half(h, z, y): k = np.interp(z, [1.3, 7, 16], [21.0, 19.0, 12.5]); e = np.interp(z, [1.3, 7, 10, 16], [1.35, 1.55, 1.85, 2.7]); t = np.clip((y - h.stem(z)) / k, 0, 1); g = 1.0 if z > 4.2 else math.sqrt(max(0, 1 - ((4.2 - z) / 3.6) ** 2)); return 13.0 * (1 - (1 - t) ** e) * g
    def at(h, s_, u, z): y0 = h.stem(z); y = y0 + (h.Y1 - y0) * u ** 1.75; return np.array((s_ * h.half(z, y), y, z))
    def frame(h, s_, dist, z):
        """Point, turn and tilt for something that sits on the hull `dist` metres from the stem (measured along the hull)."""
        P = [h.at(s_, u, z) for u in np.linspace(0, 1, 160)]; L = np.concatenate([[0], np.cumsum([np.linalg.norm(b_ - a) for a, b_ in zip(P, P[1:])])]); u = float(np.interp(dist, L, np.linspace(0, 1, 160))); p = h.at(s_, u, z); a = h.at(s_, u + .01, z) - h.at(s_, u - .01, z); c = h.at(s_, u, z + .1) - h.at(s_, u, z - .1); n = np.cross(a, c) * s_; n /= np.linalg.norm(n); return p, math.degrees(math.atan2(n[0], -n[1])), math.degrees(math.asin(-n[2])), n


def hullpaint(marks, drops, seed=451):
    """Ship's side in uv = (metres from the stem along the side, height): plates, frames showing through, boot line, red bottom."""
    BOT, PRI, W2 = C('#84302a'), C('#8f8579'), C('#e9e4d8'); base = C(WHITE)

    def f(q):
        s = seed; u, z = q.uv[:, 0], q.uv[:, 1]; au = np.abs(u); big = q.fbm(.16, 4, .6, s); mid = q.fbm(1.1, 5, .62, s + 1); fi = q.fbm(9, 4, .62, s + 2); st = fbm(np.column_stack([u * 2.6, z * .10, np.zeros(q.n)]).astype(np.float32), 1, 4, .62, s + 3); up = step(z, 7.36, 7.40); e, r, _, _ = courses(u, z, 6.2, 1.9, .01, .5, None, s); w = step(np.abs(e), .030, .006); fr = .5 + .5 * np.cos(u / .78 * 2 * math.pi)
        c = sc(np.broadcast_to(base, (q.n, 3)), .84 + .14 * r + .20 * (mid - .5) + .10 * (big - .5)); pn = up.copy(); h = .010 * fr * step(mid, .3, .6) + .008 * w; c = sc(c, 1 - .05 * fr)
        for (a0, a1, z0, z1, k) in ((-9.2, -5.6, 8.2, 10.6, 1.10), (5.0, 9.5, 9.3, 12.6, 1.12), (-4.2, -1.5, 13.0, 14.6, .88)): m = step(np.minimum(np.minimum(u - a0, a1 - u), np.minimum(z - z0, z1 - z)) + (fi - .5) * .12, 0, .05); c = sc(c, 1 + (k - 1) * m)          # freshly rolled patches
        if marks: mc, ma = decals_uv(u, z, marks); ma = ma * (1 - .75 * step(.55 * fi + .45 * mid, .58, .65)); c = mix(c, mc, ma); pn = pn * (1 - ma)
        b0 = sc(BOT, .62 + .50 * r + .55 * (mid - .5)); pr = step(q.fbm(.55, 5, .66, s + 5), .55, .60); b0 = mix(b0, sc(PRI, .7 + .6 * fi), pr * .75); sh = step(q.fbm((.5, .5, 4), 4, .6, s + 6), .56, .66) * step(z, 4.5, 2.0); b0 = mix(b0, sc(C('#6f6a63'), .7 + .6 * fi), sh * .7); lo = step(z, 6.86, 6.82); c = mix(sc(W2, .66 + .5 * mid), c, up); c = mix(c, b0, lo)
        al = np.exp(-((z - 7.15 + (mid - .5) * 1.1) / .50) ** 2); c = mix(c, sc(C('#6b6242'), .6 + .9 * fi), np.clip(al * step(.6 * fi + .4 * st, .40, .60), 0, .85) * .85); pn = pn * (1 - al * .6)
        dirt = step(st, .50, .78) * .45 + step(q.ao, .3, .95) * .35; c = mix(c, C('#7d7059') * .9, np.clip(dirt, 0, .7) * .55); pn = pn * (1 - .5 * np.clip(dirt, 0, 1))
        q2 = S.Q(np.column_stack([u, np.zeros(q.n), z]).astype(np.float32), q.N, q.NG, q.uv, q.rnd, q.ao, q.edge, q.up); k, src = runs(q2, u, drops, s + 7); c = c * mix(np.ones(3, np.float32), C('#8a4a26') * 1.8, k * .9); c = mix(c, C('#7e4222') * (.7 + .6 * fi[:, None]), k * .62); pn = pn * (1 - .8 * k)
        c, h, ru = rusty(q, field(q, s + 9, .22) - .020 + w * .02 + src * .12 + step(np.abs(z - 7.1), .6, .1) * .022 + q.edge * .05, c, h, .5, q.fbm(60, 2, .5, s + 8)); return dict(c=c, h=h, paint=pn * (1 - ru), rough=mix(np.full(q.n, .46, np.float32), .92, np.clip(ru + dirt + lo * .4, 0, 1)))
    return Mat('sb_hull', f, avg=base * .7, rough=.5, spec=.45)


def blockend(b, h, tr):
    """Rear end of the bow. The ship is built in blocks: the hull stops at a bulkhead of primed steel with frames, girders and the edges of three decks, on top lies the plated deck with its hatch inside the bulwark."""
    Y, Yb, Zd, L_ = h.Y1, h.Y1 - .50, 15.33, (1.38, 5.2, 8.6, 12.0, 15.25); t = .09; w = lambda z, y=Yb: h.half(z, y) - t
    a = Art(26, 14.7, 45); red = '#e8e2d2'; a.text('BLOK 3', 17.95, 9.15, 1.5, red, 'BarlowCondensed-700', spacing=.06); a.poly([(20.6, 8.75), (21.4, 9.15), (20.6, 9.55)], red)
    for x, z in ((8.05, 1.35), (12.45, 1.35), (16.85, 1.35), (8.05, 5.2), (12.45, 5.2), (16.85, 5.2), (4.75, 5.2), (21.25, 5.2)): a.disc(x, z, .37, '#b9a08c', .52); a.disc(x, z, .30, '#141210', .45)                                 # manholes
    for x, z in ((9.9, 11.9), (15.1, 8.3), (6.7, 2.4)): a.line([(x - .5, z), (x + .5, z)], .03, '#f2efe6'); a.line([(x, z - .4), (x, z + .4)], .03, '#f2efe6')                                                                 # chalk marks of the fitters
    q = b.r; dr = [(x, z, l, ww, .7) for x, z, l, ww in zip(q.uniform(-12, 12, 30), q.choice([5.1, 8.5, 11.9, 15.2], 30), q.uniform(.6, 2.6, 30), q.uniform(.05, .13, 30))]; m = paint('sb_block', '#9a6650', .55, 459, 0, [(a.lin(), 'b', -13, 13, 1.3, 16.0)], (), dr, side='b', plates=2.9, low=0, grain=.28, age=.9, gloss=.7); fr = paint('sb_frame', '#ab7860', .5, 460, 0, side='u', low=0, grain=.3, age=.8, gloss=.7); dk = over(paint('sb_deck', '#5d7168', 1.0, 461, 0, side='t', age=.9, grain=.35), 'sb_deck2', dust=.35, scuff=.4, seed=461)
    zs = [1.3, 1.9, 2.8, 4.2, 5.6, 7.0, 8.4, 9.8, 11.2, 12.6, 14.0, 15.0, 16.0]; zi = [1.38] + zs[1:]
    for s_ in (-1, 1):                                                        # cut edge of the shell and its inner side
        for z0, z1, y0, y1 in zip(zs, zs[1:], zi, zi[1:]):
            O, I = [(s_ * h.half(z, Y), Y, z) for z in (z0, z1)], [(s_ * w(z, Y), Y, v) for z, v in ((z0, y0), (z1, y1))]; J = [(s_ * w(z), Yb, v) for z, v in ((z0, y0), (z1, y1))]
            for A, C_, mm in ((O, I, M.steel), (I, J, fr)): f = (A[0], C_[0], C_[1], A[1]) if s_ > 0 else (C_[0], A[0], A[1], C_[1]); b.quad(*f, mm, .5)
    e, i_ = h.half(1.3, Y), w(1.3, Y); b.quad((e, Y, 1.3), (-e, Y, 1.3), (-i_, Y, 1.38), (i_, Y, 1.38), M.steel); b.quad((i_, Y, 1.38), (-i_, Y, 1.38), (-w(1.3), Yb, 1.38), (w(1.3), Yb, 1.38), fr)
    zc = [z for z in zi if z < 15.1] + [15.33]
    for z0, z1 in zip(zc, zc[1:]): b.quad((w(z0), Yb, z0), (-w(z0), Yb, z0), (-w(z1), Yb, z1), (w(z1), Yb, z1), m, .5)
    zo = np.linspace(1.38, 6, 40); wo = [w(z) for z in zo]; floor = lambda x: float(np.interp(abs(x), wo, zo)) if abs(x) > wo[0] else 1.38
    for z in L_[1:4]: x = w(z); b.box(-x, x, Yb, Y - .03, z - .10, z, fr, 'flr')                          # deck edges
    b.box(-w(15.2) - .02, w(15.2) + .02, Yb, Y + .07, 15.21, 15.335, fr, 'flr')
    for x in np.arange(-12.1, 12.2, 1.1):
        big = min(abs(abs(x) - k) for k in (0, 4.4, 8.8)) < .3; d, k = (.44, .06) if big else (.17, .035)
        for z0, z1 in zip(L_, L_[1:]):
            z0 = max(z0, floor(x) + .02)
            if z1 - z0 > .4 and abs(x) < w(max(z0, 1.9)): b.box(x - k, x + k, Yb, Yb + d, z0, z1 - .08, fr, 'ftu')
    # deck, bulwark from inside, hatch
    U = np.linspace(0, 1, 13); P = [[h.at(s_, u, z) for u in U] for s_ in (-1, 1) for z in (15.33, 16.0)]; ins = lambda p, s_: np.array((s_ * max(0, abs(p[0]) - t), p[1] + (.12 if abs(p[0]) < t else .03), p[2]))
    for k, s_ in ((0, -1), (2, 1)):
        for i in range(len(U) - 1): A, C_, E, G = [ins(P[k + j][i + n_], s_) for j, n_ in ((0, 0), (0, 1), (1, 1), (1, 0))]; b.quad(*((A, C_, E, G) if s_ < 0 else (C_, A, G, E)), tr, .5)
        for i in range(2, len(U) - 1, 1): p = ins(P[k][i], s_); g = np.array((-s_ * .34, .10, 0)); b.quad(p + g, p, p + (0, 0, .62), p + (0, 0, .62), tr); b.quad(p, p + g, p + (0, 0, .62), p + (0, 0, .62), tr)
    b.face([tuple(ins(p, -1)) for p in P[0][::-1]] + [tuple(ins(p, 1)) for p in P[2][1:]] , dk)
    b.box(-2.3, 2.3, 10.4, 14.6, 15.33, 16.05, tr, 'u'); b.box(-2.45, 2.45, 10.25, 14.75, 16.05, 16.17, M.grey); [b.box(x - .05, x + .05, 10.25, 14.75, 16.17, 16.24, M.grey, 'u') for x in (-1.2, 0, 1.2)]
    for x in (-7.6, 7.6): bollard(b, x, 15.2, 15.33, M.black, 1.2, 'bitts')


def ship_bow():
    """Bow of a freighter in the dry dock, 26 m wide, 16 m to the rail (mast 24 m): bulb on keel blocks, anchors, draught marks, ropes, painters' cradle."""
    b = B('ship_bow', 451); h = Bow(); r = b.r; nm = Art(7.6, 1.15, 90); nm.text('DENİZ YILDIZI', 3.8, .56, 1.12, '#f4efe2', 'BarlowCondensed-700', spacing=.08); dm = Art(.8, 13.4, 70); [dm.text(str(2 * k), .4, 2 * k - 1.5 + .02, .62, '#f4efe2', 'BarlowCondensed-700') for k in range(1, 8)]; [dm.rect(.28, k + .62 - .5, .52, k + .69 - .5, '#f4efe2') for k in range(1, 14, 1) if (k % 2 == 0)]
    ic = Art(1.5, 1.5, 100); ic.ring(.75, .75, .72, .10, '#f4efe2'); [ic.poly([(.75, .75)] + [(.75 + .52 * math.cos(t), .75 + .52 * math.sin(t)) for t in np.linspace(a, a + .85, 8)], '#f4efe2') for a in np.arange(4) * math.pi / 2]; bu = Art(1.7, 1.5, 100); bu.line([(1.55, .15), (1.55, 1.35)], .10, '#f4efe2'); bu.line(curve([(1.55, 1.0), (1.05, 1.02), (.55, .95), (.22, .70), (.45, .42), (1.0, .36), (1.55, .36)], 8), .10, '#f4efe2')
    ln = Art(8.4, 2.2, 70); ln.text('KUZEY HATTI', 4.2, 1.08, 2.1, '#f4efe2', 'BarlowCondensed-700', spacing=.10, max_width=8.2)
    mk = [(ln.lin(), -19.6, -11.2, 9.4, 11.6), (ln.lin(), 11.2, 19.6, 9.4, 11.6), (nm.lin(), -11.6, -4.0, 13.35, 14.50), (nm.lin(), 4.0, 11.6, 13.35, 14.50), (dm.lin(), -1.35, -.55, .5 + 1.0, 14.9), (dm.lin(), .55, 1.35, 1.5, 14.9), (ic.lin(), -10.2, -8.8, 7.9, 9.3), (ic.lin(), 8.8, 10.2, 7.9, 9.3), (bu.lin(), -8.3, -6.8, 7.95, 9.27), (Art.flip(bu), 6.8, 8.3, 7.95, 9.27)]
    dr = [(u, z, L, w, a) for u, z, L, w, a in [(-5.2, 11.0, 4.4, .22, 1.0), (-4.7, 10.6, 3.0, .12, .9), (5.2, 11.0, 4.0, .20, 1.0), (4.6, 10.6, 3.4, .14, .9)]] + [(u, z, L, w, .8) for u, z, L, w in zip(r.uniform(-17, 17, 44), r.choice([15.0, 12.6, 9.4, 14.2], 44), r.uniform(1.0, 5.0, 44), r.uniform(.04, .14, 44))]
    m = hullpaint(mk, dr); us = np.linspace(0, 1, 15); zs = [1.3, 1.9, 2.8, 4.2, 5.6, 7.0, 8.4, 9.8, 11.2, 12.6, 14.0, 15.0, 16.0]
    for s_ in (-1, 1):
        sid = b._sid(); G = [[h.at(s_, u, z) for u in us] for z in zs]; Ln = [np.concatenate([[0], np.cumsum([np.linalg.norm(q - p) for p, q in zip(g, g[1:])])]) for g in G]
        for j in range(len(zs) - 1):
            for i in range(len(us) - 1): P = [G[j][i], G[j][i + 1], G[j + 1][i + 1], G[j + 1][i]]; uv = [(s_ * Ln[j][i], zs[j]), (s_ * Ln[j][i + 1], zs[j]), (s_ * Ln[j + 1][i + 1], zs[j + 1]), (s_ * Ln[j + 1][i], zs[j + 1])]; b.face(P if s_ > 0 else P[::-1], m, uv if s_ > 0 else uv[::-1], .5, False, sid)
    # bulb, blending into the stem
    rb, sid, K, N = 1.72, b._sid(), 12, 20; pr = [(.02, -1.05), (.62, -.92), (1.10, -.60), (1.45, -.10), (1.64, .7), (rb, 1.8), (1.70, 3.2), (1.52, 4.8), (1.1, 6.6), (.5, 8.2)]
    ring = lambda k: [np.array((pr[k][0] * .92 * math.cos(t), pr[k][1], 3.35 + pr[k][0] * 1.18 * math.sin(t))) for t in 2 * math.pi * np.arange(N + 1) / N]
    for k in range(len(pr) - 1):
        A, C_ = ring(k), ring(k + 1)
        for i in range(N): P = [A[i], C_[i], C_[i + 1], A[i + 1]]; b.face(P, m, [(20 + p[0], p[2]) for p in P], .5, False, sid)
    # rail, deck, stem bar
    top = [h.at(-1, u, 16) for u in us[::-1]] + [h.at(1, u, 16) for u in us[1:]]; tr = paint('sb_trim', '#e6e1d4', .7, 452, 0, side='u', age=.8, low=0, grain=.5); b.tube(top, .11, tr, 7); b.face([(p[0], p[1] + .05, 15.3) for p in [h.at(-1, u, 15.3) * (.995, 1, 1) for u in us[::-1]] + [h.at(1, u, 15.3) * (.995, 1, 1) for u in us[1:]]], M.dark)
    st = [np.array((0, h.stem(z) - .03, z)) for z in (5.0, 7.0, 9.0, 12.0, 14.4, 16.05)]; bl = M.black; b.tube(st[1:], .085, paint('sb_stem', WHITE, .7, 455, 1.0, side='u', age=.7, low=0, grain=.4), 7); b.tube(st[:2], .085, paint('sb_stem2', '#84302a', .7, 456, 0, side='u', age=.7, low=0, grain=.4), 7)
    for s_ in (-1, 1):                                                        # anchors in their pockets, fairleads, scuppers
        p, rot, rx, n = h.frame(s_, 5.1, 11.2)
        with b.at(*p, rot=rot, rx=rx):
            with b.at(0, -.02, 0, rx=90): b.lathe([(.95, -.10), (.95, .10), (.78, .14), (.60, .05), (.55, -.05)], tr, 18); b.lathe([(.56, .02), (0, .02)], M.dark, 14)
            anchor(b, 0, -.30, -.95, 2.35, bl)
        for ds in (2.1, 7.6, 10.2):
            p, rot, rx, n = h.frame(s_, ds, 15.25)
            with b.at(*p, rot=rot, rx=rx): 
                with b.at(0, -.01, 0, rx=90): b.lathe([(.40, -.04), (.40, .06), (.33, .09), (.25, .04), (.24, -.03)], tr, 14); b.lathe([(.25, .012), (0, .012)], M.dark, 12)
    # ropes to the quay
    for s_, ds, q, sag in ((-1, 7.6, (-17.6, 3.2, .3), 1.3), (-1, 10.2, (-18.4, 9.5, .3), 1.0), (1, 7.6, (17.8, 3.6, .3), 1.4), (1, 10.2, (18.8, 10.0, .3), 1.0)): p = h.frame(s_, ds, 15.25); cable(b, p[0] + p[3] * .05, q, .055, M.rope, sag, 12, 5); bollard(b, q[0], q[1], 0, bl, 1.3)
    # keel blocks, shores
    cb, tb = S.concrete('sb_cb', '#9f998d', stain=1.0, seed=453), S.wood('sb_tb', '#8a6c49', 'u', .3, .8, 454)
    for i, y in enumerate((3.7, 5.6, 7.6, 9.8, 12.2)):
        b.bevbox(-1.0, 1.0, y - .55, y + .55, 0, .80, cb, .04, 'b'); b.box(-.90, .90, y - .42, y + .42, .80, 1.06, tb, 'bu'); b.box(-.72, .72, y - .36, y + .36, 1.06, 1.33, tb, 'bu')
        for sx in (-1, 1): x = sx * (2.6 + 1.15 * i); i and (b.bevbox(x - .7, x + .7, y - .5, y + .5, 0, .85, cb, .04, 'b'), b.box(x - .6, x + .6, y - .4, y + .4, .85, 1.62, tb, 'bu'))
    for s_ in (-1, 1):
        for u, z, dx in ((.62, 5.2, 3.3), (.78, 5.6, 3.4)): p = h.at(s_, u, z); q = np.array((p[0] + s_ * dx, p[1] - 1.6, 0)); b.tube([q, p], [.15, .12], M.plank, 7, caps=True); b.box(q[0] - .4, q[0] + .4, q[1] - .35, q[1] + .35, 0, .14, tb, 'b')
    # scaffold towers with sheeting where the picture of the hull ends
    ns = netmat('sb_net', '#2f7d6a', '#4f9c86', 457); al2 = M.gal; sg = Art(3.0, 1.5, 90, '#f4efe2'); sg.rect(.05, .05, 2.95, 1.45, '#1f5f78'); sg.text('KIZAK 2', 1.5, .92, .72, '#ffd24a', 'BarlowCondensed-800i', max_width=2.6); sg.text('BAKIMDA', 1.5, .38, .42, '#f4efe2', 'BarlowCondensed-700', max_width=2.6); sgm = S.printed('sb_sign', sg.lin(), .4, .5)
    for s_ in (-1, 1):
        xa, xb = (-15.3, -13.15) if s_ < 0 else (13.15, 15.3); Y = (15.6, 17.5, 19.4); L_ = np.arange(1.9, 17.2, 2.15)
        for x in (xa, xb):
            for y in Y: b.tube([(x, y, 0), (x, y, 18.0)], .065, al2, 5); b.box(x - .25, x + .25, y - .25, y + .25, 0, .08, tb, 'b')
        for i, z in enumerate(L_):
            b.box(xa, xb, Y[0], Y[2], z - .06, z, M.plank, 'b'); [b.tube([(x, Y[0], z + dz), (x, Y[2], z + dz)], .045, al2, 4) for x in (xa, xb) for dz in ((.55, 1.05) if x == (xa if s_ < 0 else xb) else (1.05,))]; [b.tube([(xa, y, z + dz), (xb, y, z + dz)], .045, al2, 4) for y in (Y[0],) for dz in (.55, 1.05)]
            ya, yb = (Y[0], Y[1]) if i % 2 else (Y[1], Y[2]); b.tube([(xa if s_ < 0 else xb, ya, z), (xa if s_ < 0 else xb, yb, z + 2.15 if i < len(L_) - 1 else z + 1.05)], .04, al2, 4)
        xo = xa - .05 if s_ < 0 else xb + .05
        for k0, k1, y0_, y1_ in ((2, 4, Y[1], Y[2]), (4, 7, Y[1], Y[2]), (0, 1, Y[0], Y[1])):                    # sheeting, sagging a little between the ties
            za, zb = L_[k0], L_[k1]; g = lambda u, v, za=za, zb=zb, y0_=y0_, y1_=y1_: (xo + s_ * .10 * math.sin(math.pi * u) * math.sin(math.pi * v * (k1 - k0)) ** 2, (y1_ + (y0_ - y1_) * u) if s_ < 0 else (y0_ + (y1_ - y0_) * u), za + (zb - za) * v)
            b.sheet(g, 3, 4, ns)
        with b.at(xo - .02 if s_ < 0 else xo + .02, 0, 0, rot=-90 if s_ < 0 else 90): u0 = -17.3 if s_ < 0 else 15.4; s_ < 0 and b.quad((-18.75 + 1.3, -.03, 6.6), (-18.75 + 3.2, -.03, 6.6), (-18.75 + 3.2, -.03, 7.6), (-18.75 + 1.3, -.03, 7.6), sgm)
    # painters' cradle on the right, freshly painted patch behind it
    p, rot, rx, n = h.frame(1, 7.3, 9.7); al = M.gal
    with b.at(p[0] + n[0] * .55, p[1] + n[1] * .55, 9.3, rot=rot):
        b.box(-1.9, 1.9, -.35, .35, 0, .08, al); [b.box(-1.9, 1.9, y, y + .03, .08, .24, M.orange) for y in (-.35, .32)]; rail(b, -1.88, 1.88, -.33, .08, al, .95, .95, r=.022, toe=False); [b.tube([(x, -.02, .08), (x, -.02, 1.15), (x, .45, 5.6)], .018, bl, 4) for x in (-1.75, 1.75)]
        for x, mm in ((-.9, M.white), (-.45, M.blue), (.8, M.white)): b.lathe([(.14, .08), (.16, .40), (.15, .40), (.14, .36), (0, .36)], mm, 10, x, .05, 0)
        b.tube([(.35, -.1, .10), (.55, .20, 1.9)], .015, M.plank, 5); b.tube([(.45, .20, 1.92), (.68, .20, 1.92)], .045, M.white, 7, caps=True); b.blob(-1.35, 0, .22, .22, .16, .14, S.flat('l_rag', '#c9bfa8', .9, vary=.2), 3)
    # forecastle: mast, vents, jackstaff, bell
    b.lathe([(.38, 15.4), (.30, 17.5), (.20, 21.5), (.10, 24.0), (0, 24.05)], tr, 12, 0, 6.0); b.tube([(-1.5, 6.0, 21.0), (1.5, 6.0, 21.0)], .06, tr, 6, caps=True); b.box(-.7, .7, 5.4, 6.4, 19.4, 19.5, tr); [b.lathe([(0, 0), (.12, 0), (.14, .03), (.14, .24), (.06, .30), (0, .31)], M.lamp, 9, x, 5.9, z) for x, z in ((-1.4, 21.05), (1.4, 21.05), (0, 24.0))]; b.bevbox(-1.1, 1.1, 5.55, 5.75, 19.75, 19.98, M.white, .04); b.lathe([(.08, 19.5), (.08, 19.8)], M.white, 7, 0, 5.65)
    for s_ in (-1, 1): b.tube([(0, 6.0, 23.4), (s_ * 5.2, 9.0, 16.2)], .025, bl, 4); b.lathe([(.36, 15.4), (.36, 17.0), (.62, 17.1), (.62, 17.5), (.30, 17.7), (0, 17.72)], tr, 14, s_ * 3.4, 7.2)
    b.tube([(0, .5, 15.6), (0, .15, 18.6)], .035, tr, 6); signalflags(b, (0, .2, 18.5), (0, 5.9, 23.8), 9, .7, .55, seed=3, sag=.2)
    with own(b, 78):                                                          # the side towards the trail: end of the block, backs of the keel blocks, sheeting and sign from inside
        blockend(b, h, tr)
        for i, y in enumerate((3.7, 5.6, 7.6, 9.8, 12.2)):
            b.box(-.96, .96, y - .5, y + .55, 0, .76, cb, 'flrtu'); b.box(-.90, .90, y - .42, y + .42, .80, 1.06, tb, 'flrtu'); b.box(-.72, .72, y - .36, y + .36, 1.06, 1.33, tb, 'flrtu')
            for sx in (-1, 1): x = sx * (2.6 + 1.15 * i); i and (b.box(x - .66, x + .66, y - .5, y + .5, 0, .81, cb, 'flrtu'), b.box(x - .6, x + .6, y - .4, y + .4, .85, 1.62, tb, 'flrtu'))
        for s_ in (-1, 1):
            xa, xb = (-15.3, -13.15) if s_ < 0 else (13.15, 15.3); xo = xa - .05 if s_ < 0 else xb + .05
            for z in L_: b.box(xa, xb, Y[0], Y[2], z - .06, z, M.plank, 'flrtu')
            for x in (xa, xb): [b.box(x - .25, x + .25, y - .25, y + .25, 0, .08, tb, 'flrtu') for y in Y]
            for u, z, dx in ((.62, 5.2, 3.3), (.78, 5.6, 3.4)): p = h.at(s_, u, z); b.box(p[0] + s_ * dx - .4, p[0] + s_ * dx + .4, p[1] - 1.95, p[1] - 1.25, 0, .14, tb, 'flrtu')
            for k0, k1, y0_, y1_ in ((2, 4, Y[1], Y[2]), (4, 7, Y[1], Y[2]), (0, 1, Y[0], Y[1])): za, zb = L_[k0], L_[k1]; ya, yb = (y0_, y1_) if s_ < 0 else (y1_, y0_); x_ = xo - s_ * .035; b.quad((x_, ya, za), (x_, yb, za), (x_, yb, zb), (x_, ya, zb), ns, .5)      # (flat and well behind the sagging sheet: simplified for the distance, the two must not cut through each other)
        with b.at(-15.37, 0, 0, rot=-90): b.quad((-18.75 + 3.2, -.02, 6.6), (-18.75 + 1.3, -.02, 6.6), (-18.75 + 1.3, -.02, 7.6), (-18.75 + 3.2, -.02, 7.6), M.grey)
    b.extras.update(kind='large'); return b


# ==================================================================================================== small things of the harbour
def prop(b, **kw): b.extras.update(dict(kind='prop', **kw)); return b


def p_bollard():
    """Cast mooring bollard on a stone with a rope round its neck."""
    b = B('bollard', 501); m = paint('po_b', '#d8a326', .9, 501, 0, side='u', age=.9, low=.25); b.bevbox(-.36, .36, -.36, .36, -.10, .06, S.concrete('po_c', '#a49e92', stain=.9, seed=502), .03); b.lathe([(.27, .06), (.27, .10), (.19, .13), (.155, .22), (.15, .42), (.17, .47), (.25, .52), (.27, .58), (.26, .64), (.20, .69), (0, .71)], m, 18)
    for t in np.arange(6) * math.pi / 3 + .3: b.lathe([(.022, .10), (.022, .125), (0, .13)], M.steel, 6, .23 * math.cos(t), .23 * math.sin(t))
    for z, r_ in ((.20, .192), (.262, .188), (.322, .186)): ringof(b, 0, 0, z, r_, .032, M.rope, 16, 6, rx=2 if z > .2 else -2)
    b.tube(sm([(.17, -.06, .20), (.30, -.22, .12), (.46, -.30, .088), (.62, -.24, .0), (.78, -.14, -.066), (1.0, -.20, -.068)], 4), .032, M.rope, 6, caps=True); return prop(b)


def p_bitts():
    b = B('bollard_twin', 502); m = _bands('po_b2', '#e9b41f', '#26272a', .14, 3, .7); b.bevbox(-.62, .62, -.24, .24, 0, .05, M.black, .012)
    for x in (-.34, .34): b.lathe([(.13, .05), (.13, .52), (.17, .54), (.17, .60), (.13, .62), (0, .625)], m, 16, x, 0); b.box(x - .012, x + .012, -.21, -.12, .05, .22, M.black)
    P = []                                                                    # figure of eight
    for k in range(3):
        for t in np.linspace(0, 2 * math.pi, 17)[:-1]: P.append((.34 * math.sin(t) * 1.42 + .0, .155 * math.sin(2 * t) * 1.05, .13 + .06 * (k + t / 6.3)))
    b.tube(P, .027, M.rope_b, 5); b.tube(sm([P[-1], (.56, -.18, .24), (.74, -.27, .07), (.90, -.24, .028), (1.10, -.12, .027)], 4), .027, M.rope_b, 5, caps=True); return prop(b)


def p_cone(): b = B('cone', 503); cone(b, 0, 0, 0, 1.0); return prop(b)


def p_barrel():
    """Single drum whose colour the level chooses."""
    b = B('barrel', 504); a = Art(.62, .36, 300); a.rect(0, 0, .62, .36, '#f4efe2', .02); a.text('YAĞ 200 L', .31, .24, .13, '#1f2a33', 'BarlowCondensed-700'); a.text('LİMAN KİMYA', .31, .09, .07, '#1f2a33', 'BarlowCondensed-700'); m = over(paint('pb_m', WHITE, .75, 505, 1.0, side='u', gloss=.42, age=.7, low=.14), 'pb_m2', [(a.lin(), 'f', -.14, .28, .33, .56), (a.lin(), 'l', -.22, .14, .335, .555)], seed=505); drum(b, 0, 0, 0, m, n=20, rot=15); return prop(b)


def p_barrels():
    """Group of drums on a pallet, one lying beside it."""
    b = B('barrels', 505); ms = [drum_mat('l_drum_b', '#2f68a8', .7, 41), drum_mat('l_drum_r', '#b9402f', .7, 42), drum_mat('l_drum_g', '#3b7c5a', .7, 43)]; pallet(b, -.25, 0, 0, 1.25, 1.2)
    for i, (x, y) in enumerate(((-.56, -.29), (.06, -.27), (-.54, .31), (.07, .32))): drum(b, x, y, .144, ms[(0, 1, 2, 0)[i]], n=16, rot=i * 70)
    drum(b, -.24, .02, .144 + .88, ms[2], n=16, rot=40); drum(b, .98, .40, .29, ms[1], n=16, rx=90, rot=16); b.box(.70, .80, -.36, -.26, 0, .07, M.plank)
    with own(b, 88), b.at(.98, .40, .29, rot=16, rx=90): b.lathe([(0, .022), (.272, .022), (.286, 0)], ms[1], 16)
    return prop(b)


def p_spool():
    """Big cable drum standing on its rims, cable end hanging down."""
    b = B('cable_drum', 506); n = Art(1.3, 1.3, 170); n.text('KABLO', .65, .98, .26, '#2a3f5c', 'BarlowCondensed-700'); n.text('3×185', .65, .30, .20, '#2a3f5c', 'BarlowCondensed-700'); R_ = .78; w = .82; wood = over(S.wood('sp_w', '#b98f5d', 'u', .14, .45, 506), 'sp_w2', [(n.lin(), 'f', -.65, .65, R_ - .65, R_ + .65)], seed=506); k = S.flat('l_cable', '#26282b', .55, vary=.15)
    def cab(q): v = k.f(q); t = (q.y / .052) % 1; g = np.sin(t * math.pi) ** .5; v['c'] = sc(v['c'], .55 + .9 * g); v['h'] = .012 * g; return v
    cm = Mat('sp_cable', cab, avg=k.avg, rough=.5, spec=.5); N = 26; ang = 2 * math.pi * np.arange(N) / N
    for y0, y1 in ((-w / 2, -w / 2 + .075), (w / 2 - .075, w / 2)): b.prism([(R_ * math.cos(t), R_ + R_ * math.sin(t)) for t in ang], y0, y1, wood, axis='y', smooth=0)
    with b.at(0, w / 2 - .07, R_, rx=90): b.lathe([(R_ * .76, 0), (R_ * .77, .34), (R_ * .76, w - .14)], cm, N); 
    with b.at(0, -w / 2 - .001, R_, rx=90): b.lathe([(.12, 0), (.12, .012), (.055, .014), (.05, -.05)], M.steel, 14); b.lathe([(.05, -.03), (0, -.03)], M.dark, 10); [b.lathe([(.024, 0), (.024, .018), (0, .02)], M.steel, 6, .36 * math.cos(t), .36 * math.sin(t)) for t in np.arange(6) * math.pi / 3 + .2]
    b.tube(sm([(-.60, -.12, .93), (-.64, -.14, .50), (-.70, -.20, .14), (-.88, -.27, .03), (-1.12, -.20, .025), (-1.32, -.30, .025)], 4), .024, k, 6, caps=True); [b.prism([(sx * .16, 0), (sx * .46, 0), (sx * .46, .15)][::sx], -.42, -.28, M.plank) for sx in (-1, 1)]; return prop(b)


def p_tyres():
    b = B('tyre_stack', 507); z = 0; q = b.r
    for i in range(4): w = (.27, .25, .27, .24)[i]; tyre(b, q.uniform(-.05, .05), q.uniform(-.04, .04), z + w / 2, (.52, .50, .48, .50)[i], w, M.rubber, rx=0, rot=i * 40, n=18); z += w
    tyre(b, .72, -.12, .47, .49, .24, M.rubber, rx=74, rot=28, n=18); weeds(b, -.52, -.25, 0, 8, .16, 3); return prop(b)


def p_pallets():
    b = B('pallet_stack', 508); pallet_pile(b, 0, 0, 7, seed=3); return prop(b)


def bagmat():
    """White woven bag with printed sign."""
    a = Art(.60, .62, 300); emblem(a, 'dalga', .30, .43, .16, '#2a62a0'); a.text('KUM', .30, .18, .23, '#1f5592', 'BarlowCondensed-700', spacing=.012); a.text('1000 KG', .30, .05, .10, '#2a62a0', 'BarlowCondensed-700'); im = a.lin(); W1 = C('#d9d4c4')
    def f(q): n = q.fbm(4, 5, .62, 4); fold = .65 * q.fbm((7, 7, 1.3), 3, .5, 5) + .35 * q.fbm((3, 3, 7), 3, .5, 6); tape = np.abs((q.u / .012) % 1 - .5); tp2 = np.abs((q.v / .012) % 1 - .5); wv = step(tape, .5, .2) * step(tp2, .5, .25); c = sc(np.broadcast_to(W1, (q.n, 3)), .82 + .22 * n + .05 * wv); c = sc(c, .84 + .34 * step(fold, .34, .66)); seam = np.minimum(np.abs(np.abs(q.x) - .43), np.abs(np.abs(q.y) - .43)); c = sc(c, 1 - .22 * step(seam, .016, .008)); d = step(q.z + n * .3, .50, .10); c = mix(c, C('#8d7d63'), d * .45); t = sample(im, (q.x + .30) / .60, (q.z - .36) / .62, False, 1.5); k = t[:, 3] * (q.NG[:, 1] < -.6) * (1 - .25 * step(n, .58, .66)); c = mix(c, t[:, :3], k * .9); t = sample(im, (-q.y + .30) / .60, (q.z - .36) / .62, False, 1.5); k = t[:, 3] * (q.NG[:, 0] < -.6) * (1 - .25 * step(n, .58, .66)); c = mix(c, t[:, :3], k * .9); return dict(c=c, h=(fold - .5) * .05 + wv * .0004, paint=0.0, rough=.85)
    return Mat('l_bigbag', f, avg=W1 * .85, rough=.85)


def p_bigbag():
    """Bulk bag of sand with lifting loops on a pallet."""
    b = B('big_bag', 509); m = once('bagmat', bagmat); pallet(b, 0, 0, 0, 1.1, 1.0); z0, H_ = .144, 1.02; N = 24; rows = []
    for v, k in ((0, .84), (.06, .97), (.25, 1.05), (.5, 1.06), (.78, 1.0), (.93, .90), (1.0, .70)):
        R_ = []
        for i in range(N): t = 2 * math.pi * i / N; e = 5.0; r_ = .47 * k / (abs(math.cos(t)) ** e + abs(math.sin(t)) ** e) ** (1 / e); r_ *= 1 + .018 * math.sin(3 * t + v * 9); R_.append((r_ * math.cos(t), r_ * math.sin(t), z0 + H_ * v + .015 * math.sin(4 * t) * (v > .9)))
        rows.append(R_)
    sid = b._sid()
    for A, C_ in zip(rows, rows[1:]):
        for i in range(N): b.quad(A[i], A[(i + 1) % N], C_[(i + 1) % N], C_[i], m, smooth=sid)
    b.face(rows[-1], m, None, .5, False, sid + 1); b.blob(.02, 0, z0 + H_ - .02, .30, .28, .13, S.flat('l_sand', '#c2a878', .95, vary=.15), 5, .2, 12, 6); lp = S.flat('l_strap', '#2a62a0', .8, vary=.1)
    for sx in (-1, 1):
        for sy in (-1, 1): b.tube([(sx * .40, sy * .40, z0 + H_ * .80), (sx * .41, sy * .40, z0 + H_ + .06), (sx * .33, sy * .40, z0 + H_ + .24), (sx * .22, sy * .41, z0 + H_ + .10), (sx * .22, sy * .42, z0 + H_ * .86)], .016, lp, 4)
    return prop(b)


def p_rope():
    """Heap of heavy mooring rope, eye splice on top."""
    b = B('rope_coil', 510); q = np.random.default_rng(2)
    for l, (n, R0) in enumerate(((5, .62), (5, .60), (4, .57), (3, .52))):
        for t in range(n): ringof(b, q.uniform(-.02, .02), q.uniform(-.02, .02), .045 + l * .075, R0 - t * .088, .044, M.rope, 18, 6, squash=.96, rx=q.uniform(-2, 2))
    b.tube(sm([(.50, -.10, .30), (.64, -.28, .21), (.72, -.50, .06), (.94, -.62, .045), (1.20, -.52, .045), (1.40, -.60, .045)], 4), .044, M.rope, 6, caps=True); b.tube(sm([(-.34, .05, .28), (-.14, -.12, .33), (.12, -.10, .34), (.18, .08, .33), (-.02, .16, .32), (-.26, .08, .30)], 3), .040, M.rope, 6); return prop(b)


def p_welding():
    """Gas welding trolley: oxygen, acetylene, hoses, torch, mask; welding machine beside it."""
    b = B('welding_set', 511); fr = M.black; ox, ac = paint('ws_o', '#2c62a4', .4, 511, 0, side='u', low=.1), paint('ws_a', '#a83428', .4, 512, 0, side='u', low=.1)
    for x, m, R_, H_ in ((-.17, ox, .115, 1.42), (.13, ac, .135, 1.12)): b.lathe([(R_ * .96, .08), (R_, .10), (R_, H_ - .16), (R_ * .80, H_ - .06), (R_ * .42, H_), (R_ * .40, H_ + .05), (0, H_ + .05)], m, 16, x, 0); b.lathe([(.022, H_ + .05), (.022, H_ + .16), (0, H_ + .16)], M.brass, 8, x, 0); b.box(x - .055, x + .055, -.02, .02, H_ + .11, H_ + .15, M.brass)
    for x, z in ((-.24, 1.60), (-.10, 1.60), (.07, 1.30), (.20, 1.30)):
        with b.at(x, -.03, z, rx=90): b.lathe([(.040, 0), (.040, .022), (.034, .024), (0, .024)], M.brass, 10); b.lathe([(.030, .025), (0, .025)], M.lamp, 10)
    b.box(-.32, .30, -.17, .17, .04, .08, fr); [b.tube([(x, .17, .06), (x, .19, 1.05), (x, .34, 1.20)], .017, fr, 6, caps=True) for x in (-.27, .24)]; b.tube([(-.27, .34, 1.20), (.24, .34, 1.20)], .019, fr, 6); b.tube([(-.32, -.10, .80), (-.17, -.15, .80), (.13, -.16, .80), (.30, -.10, .80)], .008, M.steel, 4)
    for x in (-.36, .33): tyre(b, x, .15, .13, .13, .07, M.rubber, rx=90, rot=-90 if x < 0 else 90, n=14, hub=M.steel)
    for m, y, o in ((M.red, -.20, 0), (M.blue, -.235, .03)): b.tube([(.20 if m is M.red else -.10, -.05, 1.28 if m is M.red else 1.58), (.36 + o, -.16, 1.20), (.42 + o, y, .70), (.30, y - .05, .20), (.02 + o, y - .16, .03), (-.35, y - .20 + o, .02), (-.56, y - .06 - o, .02), (-.40, y + .05, .03)], .011, m, 5)
    b.tube([(-.40, -.17, .03), (-.55, -.20, .04), (-.68, -.21, .035), (-.74, -.23, .015)], [.016, .014, .009, .006], M.brass, 6, caps=True)
    y0, y1 = -.20, .22; b.bevbox(.62, 1.18, y0, y1, .10, .56, M.orange, .02); b.box(.66, 1.14, y0 - .004, y0, .34, .52, M.black, 'b'); [b.tube([(x, y0, .20), (x, y0 - .05, .20)], .022, M.black, 7, caps=True) for x in (.75, 1.05)]; [b.box(.66 + i * .055, .69 + i * .055, y0 - .008, y0, .40, .47, M.lamp if i == 1 else M.grey, 'b') for i in range(5)]; b.tube([(.70, .0, .56), (.72, .0, .66), (1.08, .0, .66), (1.10, .0, .56)], .014, M.black, 5)
    for x in (.70, 1.10): tyre(b, x, y0 + .03, .10, .10, .05, M.rubber, n=12, hub=M.steel); tyre(b, x, y1 - .03, .10, .10, .05, M.rubber, n=12, hub=M.steel)
    b.tube([(.75, y0 - .05, .20), (.72, y0 - .16, .04), (1.0, y0 - .26, .02), (1.35, y0 - .16, .02), (1.42, y0 + .02, .02), (1.24, y0 - .02, .03)], .013, M.black, 5)
    b.sheet(lambda u, v: (1.02 + .13 * math.sin((u - .5) * 2.6), -.02 - .13 * math.cos((u - .5) * 2.6) + .10, .67 + .27 * v), 6, 2, M.black, two_sided=True); b.quad((.96, -.056, .82), (1.08, -.056, .82), (1.08, -.056, .89), (.96, -.056, .89), cabglass()); return prop(b)


def gull(name, seed, pose=0):
    """Herring gull. pose 0: standing upright; 1: resting on the ground, head turned."""
    b = B(name, seed); w, g, k = S.flat('l_gull_w', '#f3f1ea', .85, vary=.05, dirt=.1), S.flat('l_gull_g', '#8f9ba3', .85, vary=.08, dirt=.1), S.flat('l_gull_k', '#25282b', .8, vary=.1, dirt=0); y_, l_ = S.flat('l_gull_y', '#efb52a', .45, dirt=0), S.flat('l_gull_l', '#e2a08a', .6, dirt=.1); dz = 0 if pose == 0 else -.115
    P = [(-.25, .215), (-.18, .235), (-.08, .245), (.02, .262), (.10, .30), (.145, .355), (.165, .405), (.185, .432), (.215, .425)] if pose == 0 else [(-.25, .225), (-.18, .235), (-.08, .235), (.02, .245), (.10, .275), (.12, .315), (.125, .355), (.115, .378), (.085, .372)]
    b.tube([(x, 0, z + dz) for x, z in P], [.012, .045, .078, .085, .072, .048, .042, .044, .022], w, 10); hx, hz = P[-2]; d = 1 if pose == 0 else -1
    b.tube([(hx + d * .035, 0, hz + dz - .004), (hx + d * .075, 0, hz + dz - .010), (hx + d * .092, 0, hz + dz - .026)], [.014, .010, .003], y_, 6); [ball(b, hx + d * .012, sy * .036, hz + dz + .010, .0075, k, 6) for sy in (-1, 1)]
    for sy in (-1, 1): b.sheet(lambda u, v, sy=sy: (lambda u: (.09 - .36 * u, sy * (.060 + .034 * math.sin(math.pi * min(1, u * 1.1 + .1)) * (1 - .3 * v)), .205 + dz + .015 * u + (.105 - .055 * u) * v))(u if sy > 0 else 1 - u), 5, 3, g); b.tube([(-.20, sy * .060, .232 + dz), (-.29, sy * .030, .236 + dz), (-.335, sy * .012, .238 + dz)], [.022, .014, .003], k, 5)
    b.face([(-.23, -.03, .222 + dz), (-.33, -.045, .20 + dz), (-.33, .045, .20 + dz), (-.23, .03, .222 + dz)][::-1], w); b.face([(-.23, -.03, .216 + dz), (-.33, -.045, .194 + dz), (-.33, .045, .194 + dz), (-.23, .03, .216 + dz)], w)
    if pose == 0:
        for sy in (-1, 1): b.tube([(-.02, sy * .032, .20), (-.012, sy * .032, .10), (.0, sy * .032, .012)], .0065, l_, 5); b.face([(-.015, sy * .032, .008), (.055, sy * .032 - .024, .004), (.06, sy * .032, .004), (.055, sy * .032 + .024, .004)], l_)
    return prop(b)


def p_gull(): return gull('seagull', 512, 0)
def p_gull_b(): return gull('seagull_b', 513, 1)


def p_forklift():
    """Fork-lift truck, forks to the left, crate on the forks. The body takes the paint."""
    b = B('forklift', 521); bd = paint('fk_body', WHITE, .55, 521, 1.0, side='u', age=.7, low=.35); dk = paint('fk_dark', '#33383c', .5, 522, 0, side='u', age=.7); st = M.steel; se = S.flat('l_seat', '#26282b', .7, vary=.15); w = .54
    prof = [(-.42, .30), (.42, .30), (.95, .34), (1.20, .46), (1.24, .74), (1.16, 1.02), (.92, 1.12), (.30, 1.10), (.22, .98), (-.26, .96), (-.34, .74), (-.44, .66)]; b.prism(prof, -w, w, bd); b.prism([(.96, .52), (1.246, .52), (1.246, .60), (.96, .60)], -w - .004, w + .004, hazard('l_hz1', seed=1)); b.box(.25, .95, -w + .10, w - .10, 1.09, 1.18, se); b.bevbox(.30, .78, -.27, .27, 1.16, 1.30, se, .04); b.prism([(.72, 1.22), (.86, 1.24), (.98, 1.78), (.88, 1.80)], -.25, .25, se)
    b.box(-.44, .22, -w + .02, w - .02, .66, .70, dk); b.box(-.10, .20, -w - .02, -w, .40, .44, dk, 'b'); b.box(-.10, .20, -w - .05, -w, .42, .45, st)                       # floor, step
    for x, R_, ww in ((-.62, .33, .24), (.86, .26, .20)):
        for sy in (-1, 1): tyre(b, x, sy * (w - .08), R_, R_, ww, M.rubber, rx=90, n=16, hub=bd, plain=sy > 0)
    for x, R_, ww in ((-.62, .33, .24), (.86, .26, .20)): tyreback(b, x, w - .08, R_, R_, ww, M.rubber, bd, 14)
    b.box(-.90, -.34, -w + .1, w - .1, .22, .52, dk); b.tube([(-.40, 0, .70), (-.22, 0, 1.18)], .035, dk, 7); ringof(b, -.20, 0, 1.22, .17, .016, se, 14, 5, rx=0); [b.tube([(-.36, y, .92), (-.38, y, 1.12)], .010, st, 4, caps=True) for y in (-.25, -.31)]
    # guard
    for sy in (-1, 1): beam(b, (-.40, sy * (w - .05), .92), (-.18, sy * (w - .09), 2.08), .06, .06, dk); beam(b, (.98, sy * (w - .05), 1.08), (.80, sy * (w - .09), 2.08), .06, .06, dk); beam(b, (-.20, sy * (w - .09), 2.10), (.86, sy * (w - .09), 2.10), .06, .06, dk)
    for x in np.linspace(-.18, .84, 6): b.box(x - .02, x + .02, -w + .08, w - .08, 2.09, 2.125, dk, '')
    b.lathe([(.05, 0), (.05, .10), (.03, .13), (0, .14)], S.flat('l_amber', '#f0901c', .25, spec=.9, dirt=.1), 10, .70, -.25, 2.125)
    for y in (-.42, .42):
        with b.at(-.27, y, 1.98, rot=-90, rx=90): b.lathe([(.075, -.05), (.075, .02), (.065, .03)], dk, 12); b.lathe([(.066, .028), (0, .028)], M.lamp, 12)
    # mast, carriage, forks
    for y in (-.30, .30): b.box(-1.02, -.88, y - .045, y + .045, .10, 2.18, dk); b.box(-.98, -.92, y + (.05 if y < 0 else -.09), y + (.09 if y < 0 else -.05), .14, 2.08, st)
    for z in (.30, 1.20, 2.10): b.box(-.99, -.90, -.30, .30, z, z + .08, dk)
    b.tube([(-.94, 0, .3), (-.94, 0, 1.9)], .045, st, 9); [b.tube([(-.99, y, .5), (-.99, y, 2.08)], .012, M.black, 4) for y in (-.12, .12)]
    zf = .20; [b.box(-1.10, -1.04, -.46, .46, z, z + .09, dk) for z in (zf + .06, zf + .40)]; [b.box(-1.075, -1.045, y - .015, y + .015, zf + .1, zf + 1.05, dk) for y in (-.44, -.22, 0, .22, .44)]; b.box(-1.075, -1.045, -.455, .455, zf + 1.02, zf + 1.06, dk)
    for y in (-.26, .26): b.box(-1.14, -1.10, y - .055, y + .055, zf, zf + .52, st); b.prism([(-2.12, zf + .028), (-2.12, zf + .018), (-1.10, zf), (-1.10, zf + .045)], y - .055, y + .055, st)
    pallet(b, -1.70, 0, zf - .10, 1.02, .96); crate(b, -1.70, 0, zf - .10 + .144, .86, .78, .72, 'YEDEK', 3); return prop(b, front='left')


def p_lampmast():
    """Yard flood light 9 m: tapered pole with cable box, cross arm, four heads."""
    b = B('lamp_mast', 531); g = M.gal; z = 8.6; b.bevbox(-.34, .34, -.34, .34, -.25, .22, S.concrete('lm_c', '#a49e92', stain=.9, seed=532), .03); b.lathe([(.22, .22), (.22, .25), (.13, .26), (.125, 1.4), (.10, 4.6), (.075, z), (.075, z + .12), (0, z + .13)], _lowband('lm_pole', g, '#e9b41f', '#26272a', 1.4), 14); [b.lathe([(.022, .25), (.022, .30), (0, .30)], M.steel, 6, .175 * math.cos(t), .175 * math.sin(t)) for t in np.arange(4) * math.pi / 2 + .78]
    b.box(-.09, .09, -.165, -.10, .75, 1.15, M.grey, 'b'); beam(b, (-1.15, 0, z - .05), (1.15, 0, z - .05), .08, .08, g); hd = S.flat('l_head', '#4a5055', .5, vary=.1, dirt=.3); lm = S.flat('l_flood', '#f7f5ea', .15, spec=1.0, dirt=.05)
    for x in (-1.0, -.42, .42, 1.0):
        with b.at(x, -.02, z - .12, rx=38, rot=(-10 if x < 0 else 10)): b.bevbox(-.21, .21, -.10, .06, -.30, .10, hd, .02); b.quad((-.18, -.103, -.27), (.18, -.103, -.27), (.18, -.103, .07), (-.18, -.103, .07), lm); [b.box(-.17 + i * .085, -.155 + i * .085, .06, .12, -.27, .07, hd, 'f') for i in range(5)]; b.tube([(-.235, -.02, -.10), (-.235, -.02, .16), (.235, -.02, .16), (.235, -.02, -.10)], .014, M.steel, 4)
    for i in range(18): zz = 1.9 + i * .36; sx = 1 if i % 2 else -1; b.tube([(sx * .06, 0, zz), (sx * .24, 0, zz), (sx * .24, 0, zz + .03)], .011, M.steel, 4)
    a = Art(.34, .34, 300, '#efb92a'); a.poly([(.17, .31), (.03, .05), (.31, .05)], '#1d1f22'); a.poly([(.17, .265), (.065, .072), (.275, .072)], '#efb92a'); a.poly([(.185, .22), (.135, .135), (.172, .135), (.155, .085), (.205, .155), (.17, .155)], '#1d1f22'); b.quad((-.075, -.167, .88), (.075, -.167, .88), (.075, -.167, 1.03), (-.075, -.167, 1.03), S.printed('l_volt', a.lin(), .3)); return prop(b, lamp=[[x, -.12, z - .25] for x in (-1.0, -.42, .42, 1.0)])


def _lowband(name, m, a, c, zt, w=.35):
    A, C2 = C(a), C(c)
    def f(q): r = m.f(q); k = ((q.z / w) % 2) < 1; n = q.fbm(8, 4, .62, 3); on = (q.z < zt) & (q.z > .3) & (n < .62); r['c'] = np.where(on[:, None], sc(np.where(k[:, None], A, C2), .75 + .45 * n), r['c']); return r
    return Mat(name, f, avg=m.avg, rough=.5, spec=.5)


def p_traffic():
    """Harbour signal: three lamps with visors on a striped post, green is lit."""
    b = B('traffic_light', 541); b.bevbox(-.26, .26, -.26, .26, -.10, .10, S.concrete('tl_c', '#a49e92', stain=.9, seed=542), .02); b.lathe([(.12, .10), (.12, .13), (.055, .14), (.05, 2.55), (0, 2.56)], _lowband('tl_pole', M.gal, '#c5372b', '#efeae0', 2.2, .30), 12); hs = paint('tl_h', '#2b3033', .3, 543, 0, side='u', age=.6, low=0); z0 = 2.18; b.bevbox(-.20, .20, -.24, -.05, z0, z0 + .98, hs, .02); bx = Art(.62, 1.22, 200, '#1d2022'); bx.rect(.02, .02, .60, 1.20, '#f1ede2', .06); bx.rect(.045, .045, .575, 1.175, '#1d2022', .05); b.quad((-.31, -.048, z0 - .12), (.31, -.048, z0 - .12), (.31, -.048, z0 + 1.10), (-.31, -.048, z0 + 1.10), S.printed('tl_back', bx.lin(), .4)); b.quad((.31, -.040, z0 - .12), (-.31, -.040, z0 - .12), (-.31, -.040, z0 + 1.10), (.31, -.040, z0 + 1.10), M.black)
    for i, (c, e) in enumerate((('#1fd07a', 1.4), ('#8a5a12', 0), ('#7c1a16', 0))):
        zz = z0 + .18 + i * .31
        def lens(q, c=C(c), e=e, zz=zz): d = np.hypot(q.x, q.z - zz) / .115; g = .75 + .25 * np.cos(q.x * 260) * np.cos(q.z * 260); k = np.clip(1.15 - .6 * d * d, 0, 2); return dict(c=sc(np.broadcast_to(c, (q.n, 3)), .7 * g + .3 * k), h=0 * d, paint=0.0, rough=.12, emit=sc(np.broadcast_to(c, (q.n, 3)), e * k * g))
        with b.at(0, -.24, zz, rx=90): b.lathe([(.115, .012), (0, .03)], Mat('tl_l' + str(i), lens, avg=c, rough=.12, spec=.9), 16)
        for rr, sg in ((.126, 1), (.134, -1)): b.sheet(lambda u, v, zz=zz, rr=rr, sg=sg: (lambda t: (rr * math.cos(t), -.24 - .20 * v * (.35 + .65 * max(0, math.sin(t))), zz + rr * math.sin(t)))(math.radians(200 - 220 * (u if sg > 0 else 1 - u))), 12, 1, hs)
        with own(b, 95 + i): b.sheet(lambda u, v, zz=zz: (lambda t, rr: (rr * math.cos(t), -.24 - .20 * (.35 + .65 * max(0, math.sin(t))), zz + rr * math.sin(t)))(math.radians(200 - 220 * u), .126 + .008 * v), 12, 1, hs)
    with own(b, 98): b.box(-.31, .31, -.048, -.040, z0 - .12, z0 + 1.10, M.black, 'fb')
    s_ = Art(.60, .32, 250, '#1f4e79'); s_.rect(.012, .012, .588, .308, '#f1ede2', .03); s_.rect(.024, .024, .576, .296, '#1f4e79', .022); s_.text('YEŞİLDE BAS', .30, .215, .115, '#f1ede2', 'BarlowCondensed-700'); s_.text('RAMPA', .30, .095, .10, '#ffcf4a', 'BarlowCondensed-700'); b.quad((-.30, -.062, 1.62), (.30, -.062, 1.62), (.30, -.062, 1.94), (-.30, -.062, 1.94), S.printed('tl_sign', s_.lin(), .35)); b.box(-.30, .30, -.060, -.050, 1.62, 1.94, M.grey, 'f'); return prop(b, lamp=[[0, -.3, z0 + .18]])


def signboard(b, art, w, h, z, name, post=(-.0,), y=-.03, age=.35, r=.025, zt=None):
    for x in post: b.lathe([(.16, 0), (.16, .03), (.05, .06), (r, .07)], M.black, 10, x, 0); b.tube([(x, 0, .05), (x, 0, zt or z + h - .04)], r, M.gal, 7, caps=True)
    b.quad((-w / 2, y - .004, z), (w / 2, y - .004, z), (w / 2, y - .004, z + h), (-w / 2, y - .004, z + h), S.printed(name, art.lin(), age), .5); b.box(-w / 2, w / 2, y - .003, y + .008, z, z + h, M.grey, 'f')
    for x in post: [b.box(x - .05, x + .05, y + .008, y + .022, zz - .012, zz + .012, M.steel) for zz in (z + h * .22, z + h * .78)]


def p_sign_crane():
    b = B('sign_crane', 551); a = Art(.80, .98, 260, '#efb92a'); a.rect(.02, .02, .78, .96, '#1d1f22', .05); a.rect(.04, .04, .76, .94, '#efb92a', .04); a.rect(.04, .04, .76, .30, '#1d1f22', .03); a.text('DİKKAT VİNÇ', .40, .17, .17, '#efb92a', 'BarlowCondensed-700', max_width=.66)
    k = '#1d1f22'; a.line([(.40, .90), (.40, .72)], .022, k); a.rect(.32, .62, .48, .74, k, .02); a.line(curve([(.40, .64), (.40, .56), (.47, .50), (.44, .41), (.35, .40), (.32, .47)], 8), .034, k); a.poly([(.16, .36), (.64, .36), (.60, .345), (.20, .345)], k); [a.line([(x, .86), (x + .06, .80), (x, .74)], .016, k) for x in (.14, .20)]; [a.line([(x, .86), (x - .06, .80), (x, .74)], .016, k) for x in (.66, .60)]; signboard(b, a, .80, .98, 1.22, 'sg_crane'); return prop(b)


def p_sign_water():
    b = B('sign_water', 552); a = Art(1.0, .74, 260, '#c5372b'); a.rect(.02, .02, .98, .72, '#f1ede2', .05); a.rect(.04, .04, .96, .70, '#c5372b', .04); a.rect(.05, .05, .95, .24, '#f1ede2', .03); a.text('RIHTIM KENARI', .50, .145, .17, '#c5372b', 'BarlowCondensed-700', max_width=.84); w_ = '#f1ede2'
    a.disc(.44, .60, .052, w_); a.line([(.44, .53), (.50, .40)], .075, w_); a.line([(.46, .52), (.60, .55), (.66, .49)], .034, w_); a.line([(.46, .51), (.34, .45), (.27, .49)], .034, w_); a.line([(.49, .41), (.62, .40), (.66, .33)], .040, w_); a.line([(.50, .41), (.42, .34), (.30, .36)], .040, w_); a.line(curve([(.12, .30), (.24, .335), (.36, .29), (.48, .325), (.60, .285), (.72, .325), (.88, .29)], 8), .022, w_); signboard(b, a, 1.0, .74, 1.0, 'sg_water', post=(-.34, .34)); return prop(b)


def p_sign_ramp():
    """Humorous sign of the freestyle yard: arrow over a kicker."""
    b = B('sign_ramp', 553); a = Art(.92, .92, 260, '#1f7f78'); y_, w_ = '#ffcf4a', '#f1ede2'; a.rect(.02, .02, .90, .90, w_, .08); a.rect(.042, .042, .878, .878, '#1f7f78', .07); a.poly(curve([(.10, .30), (.26, .31), (.38, .37), (.46, .50)], 8) + [(.46, .30)], w_); a.line(curve([(.24, .46), (.40, .66), (.60, .74), (.74, .60)], 8), .040, y_); a.poly([(.70, .66), (.86, .62), (.76, .48)], y_); a.text('SERBEST UÇUŞ', .46, .17, .15, w_, 'BarlowCondensed-700', max_width=.76); emblem(a, 'marti', .62, .42, .09, w_); signboard(b, a, .92, .92, 1.15, 'sg_ramp'); return prop(b)


def p_lifebuoy():
    """Life buoy station with throwing line."""
    b = B('lifebuoy_post', 554); rd = paint('lb_r', '#c5372b', .4, 554, 0, side='u', age=.7); b.lathe([(.18, 0), (.18, .03), (.06, .05), (.035, .06), (.035, 2.02), (0, 2.03)], M.white, 10, 0, .05); a = Art(.86, 1.10, 240, '#c5372b'); a.rect(.015, .015, .845, 1.085, '#f1ede2', .05); a.rect(.032, .032, .828, 1.068, '#c5372b', .04); a.text('CAN SİMİDİ', .43, .97, .15, '#f1ede2', 'BarlowCondensed-700'); a.text('112', .43, .115, .17, '#f1ede2', 'BarlowCondensed-700'); b.bevbox(-.43, .43, -.03, .01, .92, 2.02, rd, .012); b.quad((-.418, -.032, .932), (.418, -.032, .932), (.418, -.032, 2.008), (-.418, -.032, 2.008), S.printed('lb_p', a.lin(), .35)); lifebuoy(b, 0, -.10, 1.47, .28); b.box(-.03, .03, -.17, -.03, 1.70, 1.74, M.steel); b.box(-.46, .46, -.20, .03, 2.02, 2.06, rd)
    for z in (1.18, 1.10, 1.02): b.tube(sm([(-.24, -.05, z + .05), (-.12, -.08, z), (.12, -.08, z), (.24, -.05, z + .05)], 3), .012, M.rope, 4)
    return prop(b)


def p_fence():
    """Mobile fence panel on concrete feet with sign."""
    b = B('fence_panel', 561); g = M.gal; L, z0, z1 = 3.4, .14, 2.0; h = L / 2
    for x in (-h + .02, h - .02): b.tube([(x, 0, .02), (x, 0, z1)], .021, g, 7, caps=True); b.prism([(x - .34, 0), (x + .34, 0), (x + .26, .13), (x - .26, .13)], -.12, .12, S.concrete('fe_c', '#9f998d', stain=.8, seed=562))
    for z in (z0 + .02, z1 - .02): b.tube([(-h, 0, z), (h, 0, z)], .018, g, 6)
    for x in np.linspace(-h, h, 24)[1:-1]: b.tube([(x, 0, z0), (x, 0, z1)], .0045, g, 3)
    for z in np.linspace(z0, z1, 10)[1:-1]: b.tube([(-h, -.006, z), (h, -.006, z)], .0045, g, 3)
    a = Art(.90, .60, 260, '#f1ede2'); a.rect(.015, .015, .885, .585, '#c5372b', .04); a.rect(.035, .035, .865, .565, '#f1ede2', .03); a.disc(.21, .30, .145, '#c5372b'); a.rect(.115, .27, .305, .33, '#f1ede2'); a.text('GİRİLMEZ', .60, .37, .19, '#c5372b', 'BarlowCondensed-700', max_width=.44); a.text('BİSİKLET HARİÇ', .60, .20, .10, '#1d1f22', 'BarlowCondensed-700', max_width=.44); b.quad((-.62, -.026, 1.08), (.28, -.026, 1.08), (.28, -.026, 1.68), (-.62, -.026, 1.68), S.printed('fe_s', a.lin(), .4)); b.box(-.62, .28, -.025, -.015, 1.08, 1.68, M.grey, 'f'); return prop(b)


def p_twist():
    """Steel bin with container twist-locks."""
    b = B('twistlock_bin', 571); m = paint('tw_b', '#2f7a57', .8, 571, 0, side='u', age=.8, low=.3); r = b.r; tl = paint('tw_l', '#c79226', 1.1, 572, 0, side='u', age=.9, low=0); L, D, H_ = .62, .42, .62
    for x in (-L, L):
        for y in (-D, D): beam(b, (x, y, 0), (x, y, .98), .06, .06, m)
    for z in (.16, H_): [b.box(-L, L, y - .02, y + .02, z, z + .06, m) for y in (-D, D)]; [b.box(x - .02, x + .02, -D, D, z, z + .06, m) for x in (-L, L)]
    b.quad((-L, -D + .01, .16), (L, -D + .01, .16), (L, -D + .01, H_), (-L, -D + .01, H_), m); b.quad((-L + .01, D, .16), (-L + .01, -D, .16), (-L + .01, -D, H_), (-L + .01, D, H_), m); b.quad((L, D - .01, .16), (-L, D - .01, .16), (-L, D - .01, H_), (L, D - .01, H_), m); b.quad((L - .01, -D, .16), (L - .01, D, .16), (L - .01, D, H_), (L - .01, -D, H_), m); b.quad((-L, -D, H_ - .12), (L, -D, H_ - .12), (L, D, H_ - .12), (-L, D, H_ - .12), M.rust)
    a = Art(.7, .24, 260); a.text('KİLİT', .35, .12, .22, '#f1ede2', 'BarlowCondensed-700'); b.quad((-.35, -D + .006, .28), (.35, -D + .006, .28), (.35, -D + .006, .52), (-.35, -D + .006, .52), _emb('tw_t', '#2f7a57', a))
    b.quad((-L + .004, .33, .28), (-L + .004, -.33, .28), (-L + .004, -.33, .52), (-L + .004, .33, .52), _emb('tw_t', '#2f7a57', a))
    for i in range(17):
        x, y, z = r.uniform(-.48, .48), r.uniform(-.28, .28), H_ - .04 + r.uniform(0, .13) * (1 if i > 8 else .3)
        with b.at(x, y, z, rot=r.uniform(0, 360), rx=r.uniform(50, 110)): b.lathe([(.02, -.10), (.05, -.055), (.05, -.03), (.03, -.025), (.075, -.015), (.075, .015), (.03, .025), (.05, .03), (.05, .055), (.02, .10), (0, .10)], tl, 8); b.tube([(.05, 0, 0), (.17, 0, .01)], .010, M.steel, 4, caps=True)
    with own(b, 89): b.quad((-L, D, .16), (L, D, .16), (L, -D, .16), (-L, -D, .16), m); z = H_ - .13; b.quad((L, -D + .014, z), (-L, -D + .014, z), (-L, -D + .014, H_), (L, -D + .014, H_), m); b.quad((-L, D - .014, z), (L, D - .014, z), (L, D - .014, H_), (-L, D - .014, H_), m); b.quad((-L + .014, -D, z), (-L + .014, D, z), (-L + .014, D, H_), (-L + .014, -D, H_), m); b.quad((L - .014, D, z), (L - .014, -D, z), (L - .014, -D, H_), (L - .014, D, H_), m)
    return prop(b)


def p_graffiti():
    """Hoarding of steel sheet with a big piece: DİK DUR, DİK İN."""
    b = B('graffiti_panel', 581); W, H_ = 5.0, 2.4; a = Art(W, H_, 190, '#e8dfcf'); r = np.random.default_rng(8)
    for y0, y1, c in ((1.55, 2.4, '#ffd08a'), (.95, 1.55, '#ff9f6e'), (0, .95, '#e2637a')): a.rect(0, y0, W, y1, c)
    a.disc(3.75, 1.35, .82, '#fff0c4'); a.disc(3.75, 1.35, .68, '#ffe08a'); [a.poly([(x, .55), (x + .34, .55 + h_), (x + .68, .55)], c) for x, h_, c in ((-.2, .75, '#7a3b6c'), (.35, 1.05, '#6a3266'), (.95, .7, '#7a3b6c'), (4.0, .8, '#7a3b6c'), (4.4, .6, '#6a3266'))]
    for y, amp, ph, c in ((.62, .07, .3, '#2f8fa8'), (.44, .08, 2.0, '#24677f'), (.24, .06, 3.6, '#1c4a63')): q = [(x, y + amp * math.sin(x * 2.6 + ph)) for x in np.linspace(-.1, W + .1, 120)]; a.poly(q + [(W + .1, -.1), (-.1, -.1)], c); a.line([(x, z - .03) for x, z in q], .022, '#bfe6e8')
    for x, y, q in ((.55, 2.08, .16), (1.05, 2.22, .11), (4.55, 2.12, .15)): emblem(a, 'marti', x, y, q, '#3a2440')
    for _ in range(90): x, y = r.uniform(0, W), r.uniform(.5, 2.35); a.disc(x, y, r.uniform(.004, .014), r.choice(['#fff6df', '#3a2440', '#e2637a']))
    t1, t2 = _tag('DİK DUR', 'gp', 3.6, 1.05, ('#c8fff2', '#3ad0c0', '#1b7f9e')), _tag('DİK İN!', 'gp2', 2.9, .95, ('#fff3b0', '#ffb52e', '#f0563a')); ba = a.lin()
    base = clad(paint('gp_b', '#cfc8b8', .42, 582, 0, side='f', age=.8, low=.5, grain=.5), 'gp_b2', .20, .022, 'x')
    def f(q): v = base.f(q); u, z = q.x + W / 2, q.z - .10; n = q.fbm(5, 5, .64, 583); keep = 1 - .80 * step(n + q.edge * .1, .70, .76); g = np.asarray(v['rough'], np.float32); t = sample(ba, u / W, z / H_, False, 1.2)[:, :3]; c = mix(np.asarray(v['c'], np.float32), sc(t, .80 + .22 * n), keep * (g < .85)); mc, ma = decals_uv(u, z, [(t1, .35, 3.95, 1.05, 2.10), (t2, 1.75, 4.65, .28, 1.23)]); c = mix(c, sc(mc, .86 + .2 * n), ma * keep); v['c'] = c; return v
    fm = Mat('gp_front', f, avg='#d99a78', rough=.55); b.quad((-W / 2, 0, .10), (W / 2, 0, .10), (W / 2, 0, .10 + H_), (-W / 2, 0, .10 + H_), fm, .5); b.quad((W / 2, .03, .10), (-W / 2, .03, .10), (-W / 2, .03, .10 + H_), (W / 2, .03, .10 + H_), base); b.box(-W / 2 - .02, W / 2 + .02, -.02, .05, .10 + H_, .16 + H_, M.gal); b.box(-W / 2 - .02, W / 2 + .02, -.02, .05, .06, .10, M.gal)
    for x in (-W / 2, 0, W / 2): b.box(x - .03, x + .03, .0 if x == 0 else -.02, .09, 0, H_ + .14, M.gal); beam(b, (x, .08, 1.7), (x, .85, .06), .05, .05, M.steel); b.bevbox(x - .22, x + .22, .55, 1.05, 0, .16, S.concrete('gp_c', '#a49e92', stain=.9, seed=584), .02)
    for x, sd in ((-1.9, 3), (.7, 5), (2.2, 6)): weeds(b, x, -.06, 0, 9, .22, sd)
    return prop(b)


PROPS = {'container_20': container_20, 'container_20b': container_20b, 'container_40': container_40, 'container_open': container_open, 'container_ramp': container_ramp, 'quarter_l': quarter_l, 'quarter_r': quarter_r, 'spine_24': spine_24, 'kicker_wood': kicker_wood, 'kicker_steel': kicker_steel,
         'bank_ramp': bank_ramp, 'funbox_8': funbox_8, 'jersey_barrier': jersey_barrier, 'pallet_stack_ramp': pallet_stack_ramp, 'barge_deck_20': barge_deck_20, 'pipe_big': pipe_big, 'flatbed_truck': flatbed_truck, 'wall_ride_12': wall_ride_12,
         'quay_wall_a': quay_wall_a, 'quay_wall_b': quay_wall_b, 'warehouse_a': warehouse_a, 'warehouse_b': warehouse_b,
         'harbour_office': office, 'lighthouse': lighthouse, 'silos': silos, 'tank_oil': tank_oil, 'tank_gas': tank_gas,
         'tug': tug, 'boat_a': boat_a, 'boat_b': boat_b, 'boat_c': boat_c,
         'crane_portal': crane_portal, 'crane_tower': crane_tower, 'ship_bow': ship_bow,
         'bollard': p_bollard, 'bollard_twin': p_bitts, 'cone': p_cone, 'barrel': p_barrel, 'barrels': p_barrels, 'cable_drum': p_spool, 'tyre_stack': p_tyres, 'pallet_stack': p_pallets, 'big_bag': p_bigbag, 'rope_coil': p_rope, 'welding_set': p_welding, 'seagull': p_gull, 'seagull_b': p_gull_b,
         'forklift': p_forklift, 'lamp_mast': p_lampmast, 'traffic_light': p_traffic, 'sign_crane': p_sign_crane, 'sign_water': p_sign_water, 'sign_ramp': p_sign_ramp, 'lifebuoy_post': p_lifebuoy, 'fence_panel': p_fence, 'twistlock_bin': p_twist, 'graffiti_panel': p_graffiti}


def _deck(d):
    """Barge: the riding strip and the side towards the camera get most of the picture, hatches and gear at the back less."""
    y = d.V[d.tri][:, :, 1].mean(1); z = d.V[d.tri][:, :, 2].mean(1); return np.where((y < 1.6) & (z > .2), 1.25, np.where(y < 2.6, .9, .62))


def _hull(d):
    """Dry dock: names, anchors and the stem matter most; ropes, props and keel blocks need less."""
    P = d.V[d.tri]; z = P[:, :, 2].mean(1); x = np.abs(P[:, :, 0].mean(1)); ink = np.array([m.name.startswith(('sb_', 'l_white', 'l_black')) for m in d.mats])[d.mat]; return np.where((x > 13.4) | (z < 1.6), .55, np.where(z > 16.2, .8, 1.12)) * np.where(ink, 1.0, .85)


def _parts(k):
    """Small props that are read from close up get more pixels than the big ones in the same picture (k: number in the set → factor)."""
    return lambda d: np.array([k.get(i, 1.0) for i in range(32)])[d.part]


# One picture for each line: models that are always baked together, width, height, options of the baker. See docs/CITY.md
SETS = [(['container_20', 'container_20b'], 1536, 1024, {}), (['container_40'], 1536, 1024, {}), (['container_open'], 1536, 1024, {}), (['container_ramp'], 1536, 1024, {}),
        (['quarter_l', 'quarter_r', 'spine_24'], 1536, 1536, {}), (['kicker_wood', 'kicker_steel', 'jersey_barrier', 'pallet_stack_ramp'], 1792, 1536, {}), (['bank_ramp', 'funbox_8', 'pipe_big'], 1536, 1536, {}),
        (['barge_deck_20'], 2048, 1536, dict(weight=_deck, low=.6)), (['flatbed_truck'], 1536, 1280, {}), (['wall_ride_12'], 2048, 1024, dict(low=.35)), (['quay_wall_a', 'quay_wall_b'], 1024, 1024, dict(low=1.0)),
        (['warehouse_a'], 2048, 1536, dict(low=.35)), (['warehouse_b'], 2048, 1536, dict(low=.35)), (['harbour_office'], 1536, 1024, dict(low=.35)), (['lighthouse', 'boat_a', 'boat_b', 'boat_c'], 1536, 1280, dict(weight=_parts({0: .62, 1: 1.12, 2: 1.12, 3: 1.12}))), (['silos'], 1536, 1024, {}), (['tank_oil', 'tank_gas'], 1536, 1024, {}), (['tug'], 1536, 1280, {}),
        (['crane_portal'], 2048, 1024, {}), (['crane_tower'], 1024, 512, {}), (['ship_bow'], 2048, 2048, dict(weight=_hull)),
        (['bollard', 'bollard_twin', 'cone', 'barrel', 'barrels', 'cable_drum', 'tyre_stack', 'pallet_stack', 'big_bag', 'rope_coil', 'welding_set', 'seagull', 'seagull_b'], 1536, 1536, dict(weight=_parts({0: 1.3, 1: 1.3, 2: 1.4, 3: 1.4, 9: 1.2, 10: 1.25, 11: 2.2, 12: 2.2}))),
        (['forklift', 'lamp_mast', 'traffic_light', 'sign_crane', 'sign_water', 'sign_ramp', 'lifebuoy_post', 'fence_panel', 'twistlock_bin', 'graffiti_panel'], 1536, 1536, dict(weight=_parts({1: .8, 2: 1.5, 3: 1.5, 4: 1.5, 5: 1.5, 6: 1.5, 7: 1.35, 8: 1.3})))]


def _left(more=None):
    """The upright camera looks at the left ends of things first: they get as many pixels as the fronts (the baker gives large side walls only 62 %)."""
    def f(d): a = np.bincount(d.poly, d.area)[d.poly]; w = np.where((d.fn[:, 0] < -.8) & (a > .8), 1 / .62, 1.0); return w if more is None else w * more(d)
    return f


def _eye(ms):
    """Where reflections are seen from: the upright camera behind the rider. (The baker's own eye stands in front; left windows would mirror the bright sky from there.)"""
    lo = min(m.V[:, 0].min() - m.V[:, 0].mean() for m in ms); return np.array([(lo - 11, -6, 3.8), (lo - 5, -9, 3.8)], np.float32)


def slim(ms):
    """Baked models without their material functions, for the cache on disk."""
    out = []
    for m in ms: q = object.__new__(Mesh); q.__dict__.update({k: getattr(m, k) for k in ('name', 'V', 'tri', 'uvt', 'at', 'anim', 'box', 'atlas', 'dens', 'extras', 'cut', 'rgba', 'area', 'fn') if hasattr(m, k)}); q.box = getattr(m, 'box', (m.V.min(0), m.V.max(0))); out.append(q)
    return out


def main():
    """kit_liman.py [models …] [--draft] [--parts DIR]: bakes the named sets again (all without names), takes the others from DIR, writes the GLB."""
    a = argparse.ArgumentParser(); a.add_argument('names', nargs='*'); a.add_argument('--draft', action='store_true'); a.add_argument('--parts'); a.add_argument('--only', action='store_true', help='bake into DIR, write no GLB'); a.add_argument('--join', action='store_true', help='bake nothing, only write the GLB from DIR'); a.add_argument('--quality', type=int, default=72); a.add_argument('--out', default=os.path.join(ROOT, 'assets/models/kit_liman.glb')); q = a.parse_args(); look = Look('liman'); done = {}
    if q.parts: os.makedirs(q.parts, exist_ok=True)
    for names, w, h, opt in SETS:
        f = q.parts and os.path.join(q.parts, names[0] + ('_draft' if q.draft else '') + '.pickle'); new = not q.join and (not q.names or bool(set(q.names) & set(names)))
        if not new:
            if f and not os.path.exists(f): f = f.replace('.pickle', '_draft.pickle')
            if f and os.path.exists(f): done.update({m.name: m for m in pickle.load(open(f, 'rb'))})
            continue
        t = time.time(); ms = [PROPS[n]().mesh() for n in names]; print(names[0], 'modelled', sum(len(m.tri) for m in ms), 'tris', round(time.time() - t, 1), 's', flush=True); kw = dict(n_sun=5 if q.draft else 10, n_sky=8 if q.draft else 20, rounded=True, eye=_eye(ms), **{**opt, 'weight': _left(opt.get('weight'))}); k = 2 if q.draft else 1
        r = slim([bake(ms[0], look, w // k, h // k, **kw)] if len(ms) == 1 else bake_many(ms, look, w // k, h // k, **kw)); print(names[0], 'done', round(time.time() - t, 1), 's', flush=True); done.update({m.name: m for m in r})
        if f: pickle.dump(r, open(f + '.tmp', 'wb'), 4); os.replace(f + '.tmp', f)
    for m in done.values(): m.extras = {k: v for k, v in m.extras.items() if k not in ('w', 'h', 'd', 'x0', 'px')}      # measured by save_kit
    if done and not q.only: save_kit(q.out, [done[n] for n in PROPS if n in done], q.quality)


if __name__ == '__main__': main()
