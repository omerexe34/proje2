"""Working harbour and shipyard on the Bosphorus: containers, ramps, barge, cranes, ship, boats, halls, quay. Light of the level 'liman'.

    python tools/bake/kit_liman.py [names…] [--draft] [--sheet folder] [--parts folder] [--out file.glb]
Without names everything is built. Models in one GROUPS entry share a picture and are always baked together. --parts keeps every finished
bake in a folder (and reuses it when the model did not change), so that the file can be put together step by step.

Rideable things have extras: top = [[x, z], …] (riding line at y = 0, left to right), surf = kind of ground; wall_ride_12 has wall = [x0, x1, z0, z1].
All of them stand on z = 0, centre at x = 0. The bike uses y = -0.4 … 0.4; nothing is higher than the line between y = -1.3 and 0.9.
"""
import argparse, math, os, pickle, sys, time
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


SIDES = {'f': (lambda q: q.NG[:, 1] < -.3, lambda q: q.x), 'l': (lambda q: q.NG[:, 0] < -.3, lambda q: -q.y), 'r': (lambda q: q.NG[:, 0] > .3, lambda q: q.y), 't': (lambda q: q.NG[:, 2] > .5, lambda q: q.x)}


def decals(q, marks, org=0.0):
    """Pictures painted on flat areas: marks = [(linear RGBA, side, a0, a1, z0, z1[, lod]), …]; side f, l, r (seen from that side) or t (from above, z = y). → colour, cover"""
    c = np.zeros((q.n, 3), np.float32); a = np.zeros(q.n, np.float32)
    for m in marks:
        im, sd, a0, a1, z0, z1 = m[:6]; w, pos = SIDES[sd]; u = (pos(q) - (org if sd in 'ft' else 0) - a0) / (a1 - a0); v = ((q.y if sd == 't' else q.z) - z0) / (z1 - z0); i = np.nonzero(w(q) & (u > 0) & (u < 1) & (v > 0) & (v < 1))[0]
        if len(i): t = sample(im, u[i], v[i], False, m[6] if len(m) > 6 else 1.6); k = t[:, 3]; c[i] = c[i] * (1 - k[:, None]) + t[:, :3] * k[:, None]; a[i] = a[i] + (1 - a[i]) * k
    return c, a


def rusty(q, t, c, h, rust, fi, halo=.7):
    """Chips and blisters where t (noise, mean 0.5, deviation 0.07, plus wear) is high: bare rust with a stained rim.
    rust 0.4: about 1.5 % of an open wall, 1: 6 %, 2: a third, 3: nearly everything. → colour, relief, cover"""
    t0 = .68 - .075 * rust; k = step(t, t0, t0 + .008); rim = step(t, t0 - .045, t0); n = q.fbm(24, 4, .62, 77); rc = mix(mix(C(RUST[0]), C(RUST[1]), step(n, .34, .56)), C(RUST[2]), step(n + .3 * (fi - .5), .60, .80)); c = mix(c, c * C('#c8926a') * 1.25, rim * halo); return mix(c, rc, k), h - .0009 * k + k * fi * .0012, k


def field(q, s, k=1.0): return .50 * q.fbm(6 * k, 6, .66, s) + .28 * q.fbm(3.3 * k, 4, .6, s + 1) + .22 * q.fbm(22 * k ** .5, 4, .62, s + 5)


def paint(name, color=WHITE, rust=.4, seed=0, tint=1.0, marks=(), dents=(), drops=(), side='f', gloss=.48, age=.5, scr=.5, patch=(), plates=0.0, low=0.5, stain='#8a5a36', dirt='#6b5f50', groove=None, org=0.0, grain=1.0):
    """Painted steel that has worked for years: chalky paint, chips and rust on edges, streaks below `drops`, scratches along the wall, dents.
    patch: [(a0, a1, z0, z1, colour or None)] repainted areas · plates: size of welded plates (seams) · low: dirt near the ground ·
    groove: (y of the outer flats, depth) of a corrugated wall, for the grime in the inner flats · org: x of the model part that a = 0 means ·
    grain: below 1 for large objects (bigger rust patches)."""
    base = C(color)

    def f(q):
        s = seed * 31 + 7; a = SIDES[side][1](q) - org if side != 'u' else q.u; wall = 1 - np.abs(q.NG[:, 2]); big = q.fbm(.55, 3, .6, s); mid = q.fbm(3.3, 4, .6, s + 1); fi = q.fbm(60, 2, .5, s + 2); t = field(q, s + 3, grain); st = q.fbm((7 * grain ** .5, 7 * grain ** .5, .32), 4, .6, s + 4); h = fi * .0002 + (q.fbm(1.7, 2, .5, s + 9) - .5) * .014
        c = sc(mix(sat(base, 1.0, .84), sat(base, .97, 1.04), step(big, .3, .7)), .94 + .10 * mid + .04 * (fi - .5)); pnt = np.full(q.n, tint, np.float32)
        for (a0, a1, z0, z1, col) in patch:
            k = step(np.minimum(np.minimum(a - a0, a1 - a), np.minimum(q.z - z0, z1 - q.z)) + (q.fbm(9, 2, .5, s + 12) - .5) * .02, -.003, .006)
            if col is None: c = mix(c, c * .86, k)
            else: c = mix(c, sc(C(col), .8 + .4 * mid), k); pnt = pnt * (1 - k)
        if marks: mc, ma = decals(q, marks, org); fade = ma * (1 - .75 * step(.6 * t + .4 * mid, .54, .60)); c = mix(c, sc(mc, .88 + .16 * big), fade); pnt = pnt * (1 - fade)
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
        c, h, ru = rusty(q, t - .018 + (q.fbm(.95 * grain, 3, .6, s + 13) - .5) * .16 + q.edge * .085 + q.ao * .035 + ground * .055 + step(q.up, .12, .02) * .04 + cut * .05 + dn * .03 + src * .13, c, h, rust, fi)
        return dict(c=c, h=h, paint=pnt * (1 - ru), rough=mix(np.full(q.n, gloss, np.float32), .95, np.clip(ru + w * .6 + k * .5, 0, 1)))
    return Mat(name, f, avg=base * .85, rough=gloss, spec=.45)


def roofsheet(name, color=WHITE, L=6.06, seed=0, rust=.4, tint=1.0, pitch=.209, marks=(), tyres=1.0, org=0.0):
    """Container roof: pressed troughs across, dust lying in them, tyre marks along the riding line."""
    base = C(color); e0 = L / 2 - .42

    def f(q):
        s = seed * 41 + 3; x, y = q.x - org, q.y; big = q.fbm(.7, 3, .6, s); mid = q.fbm(3.3, 5, .62, s + 1); fi = q.fbm(60, 2, .5, s + 2); fr = (x + e0) / pitch; k = fr - np.floor(fr); inside = step(np.abs(x), e0 + .02, e0 - .02) * step(np.abs(y), 1.09, 1.03); tr = step(np.abs(k - .5) * pitch, .074, .042) * inside; h = -.020 * tr + fi * .0003 + (q.fbm(1.3, 3, .5, s + 5) - .5) * .03
        c = sc(mix(base * .80, base * .98, step(big, .3, .7)), .93 + .14 * mid); c = sc(c, 1 - .16 * tr); pnt = np.full(q.n, tint, np.float32); w = np.clip(tr * (.30 + .55 * step(big, .35, .70)) + .55 * step(.5 * mid + .5 * big, .50, .66), 0, .9); c = mix(c, C('#8f8371') * (.8 + .5 * mid[:, None]), w * .55); pnt = pnt * (1 - .55 * w)
        if marks: mc, ma = decals(q, marks, org); ma = ma * (.92 - .6 * step(mid, .52, .7)); c = mix(c, mc, ma); pnt = pnt * (1 - ma)
        c, h, ru = rusty(q, field(q, s + 3) + q.edge * .07 + tr * .012, c, h, rust, fi); ty = tyremarks(q, s) * tyres; c = sc(c, 1 - .62 * ty); return dict(c=c, h=h, paint=pnt * (1 - ru), rough=mix(np.full(q.n, .55, np.float32), .95, np.clip(ru + w, 0, 1)))
    return Mat(name, f, avg=base * .8, rough=.6, spec=.4)


def tyremarks(q, seed=0, width=.05, along='x'):
    """Rubber left by the bikes: a few thin wandering lines near y = 0, stronger here and there."""
    x = q.x if along == 'x' else q.v; o = np.zeros(q.n, np.float32); p = np.column_stack([x * .33, np.zeros(q.n), np.zeros(q.n)]).astype(np.float32)
    for i in range(6): y = (fbm(p, 1, 3, .5, seed + 50 + i) - .5) * 1.5 + (i - 2.5) * .10; k = step(fbm(p * 2.2, 1, 3, .6, seed + 60 + i), .44, .60); o = np.maximum(o, step(np.abs(q.y - y), width * .5, width * .30) * k * (.6 + .4 * step((x * 38) % 1, .15, .4)))
    return o * step(q.fbm(9, 3, .6, seed + 70), .26, .50)


def casting(name, color=WHITE, tint=1.0, seed=0):
    """Corner casting: heavy cast steel with an oval hole on every face (uv 0..1)."""
    base = C(color)

    def f(q):
        u, v = np.abs(q.uv[:, 0] - .5), np.abs(q.uv[:, 1] - .5); d = np.hypot(np.maximum(u - .10, 0), np.maximum(v - .06, 0)); hole = step(d, .165, .145); rim = step(d, .215, .18) * (1 - hole); mid = q.fbm(8, 5, .65, seed + 1); fi = q.fbm(60, 2, .5, seed); c = sc(base, .72 + .4 * mid); c = c * mix(np.ones(3, np.float32), C('#7a6a55') * 1.4, .4 + .4 * q.ao); c, h, k = rusty(q, .8 * mid + .2 * fi + q.edge * .16 + rim * .10, c, fi * .001, .55, fi); c = mix(c, C('#15130f'), hole); return dict(c=c, h=h - .02 * hole, paint=tint * (1 - hole) * (1 - k), rough=.8)
    return Mat(name, f, avg=base * .6, rough=.8)


def iron(name, color='#8f9496', rust=.35, seed=0, gloss=.45, zinc=False): return S.metal(name, color, rust, seed, gloss=gloss, bare=zinc)


class M:
    """Materials that many models share (same name = same material)."""
    gal = S.metal('l_gal', '#a3a9ab', .22, 3, gloss=.42, bare=True); steel = S.metal('l_steel', '#7d8286', .42, 4, gloss=.42); dark = S.flat('l_dark', '#1b1b1c', .8, dirt=0); black = S.flat('l_black', '#2a2a2b', .7, vary=.12); rubber = S.flat('l_rubber', '#2f2e2d', .85, vary=.2, dirt=.5)
    yellow = paint('l_yellow', '#eab21e', .38, 5, 0, side='u', gloss=.45); red = paint('l_red', '#c5372b', .36, 6, 0, side='u', gloss=.45); blue = paint('l_blue', '#2c62a4', .36, 7, 0, side='u', gloss=.45); green = paint('l_green', '#2f7a57', .36, 8, 0, side='u', gloss=.45); white = paint('l_white', '#e9e6de', .26, 9, 0, side='u', gloss=.45); orange = paint('l_orange', '#e2701f', .34, 10, 0, side='u', gloss=.45); grey = paint('l_grey', '#8a9094', .34, 11, 0, side='u', gloss=.45); rust = paint('l_rust', '#7c4324', 1.0, 12, 0, side='u', gloss=.9)
    plank = S.wood('l_plank', '#a98358', 'u', 0, .45, 1); plank_v = S.wood('l_plank_v', '#a98358', 'v', 0, .45, 2); pine = S.wood('l_pine', '#c69a62', 'u', 0, .22, 3); pine_v = S.wood('l_pine_v', '#c69a62', 'v', 0, .22, 4); rope = S.flat('l_rope', '#c0a36c', .9, vary=.22); rope_b = S.flat('l_rope_b', '#3f6c9c', .85, vary=.2); glass = S.glass('l_glass', seed=5); lamp = S.flat('l_lamp', '#f3efdf', .3, dirt=0); brass = S.flat('l_brass', '#c79a45', .35, spec=.9)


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
    b.quad((-h + cx, HW - .01, .1), (-h + cx, HW - .01, CH), (h - cx, HW - .01, CH), (h - cx, HW - .01, .1), p)                                            # back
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
        L = math.hypot(w - 2 * fw, h - 2 * fw); beam(b, (-w / 2 + fw, -d / 2 + t * .5, fw), (w / 2 - fw, -d / 2 + t * .5, h - fw), fw * .8, t * .9, M.pine, (0, -1, 0), False)


def _stencil(text):
    a = Art(1.0, .7, 300); a.text(text, .5, .46, .20, '#2f2a26', 'BarlowCondensed-700', max_width=.8); a.text('DİK TUTUNUZ', .5, .28, .085, '#2f2a26', 'BarlowCondensed-600')
    for x in (.16, .84): a.poly([(x - .035, .20), (x + .035, .20), (x + .035, .30), (x + .07, .30), (x, .40), (x - .07, .30), (x - .035, .30)], '#2f2a26')
    im = a.lin(); w = S.wood('x', '#c69a62', 'u', .16, .22, len(text))
    def f(q): r = w.f(q); t = sample(im, q.uv[:, 0], q.uv[:, 1], False, 2); k = t[:, 3] * (q.NG[:, 1] < -.5) * .85; r['c'] = mix(r['c'], t[:, :3], k); return r
    return Mat('l_stencil_' + str(sum(map(ord, text))), f, w.avg, .8)


def container_open():
    """Side-door container: four leaves swung out, pallets, drums, crates and sacks inside."""
    b = B('container_open', 204); k = Box('cop', C20, 29, 'KIRLANGIÇ', 'kirlangic', 'KRÇÜ 552087 4', '22G1', 2, .5); h = C20 / 2; container(b, k, C20, front=False); p = k.p; y0 = -HW; r = b.r; inn = paint('cop_in', '#cfcabd', .5, 30, .55, side='u', age=.7); fl = S.wood('cop_fl', '#6f5539', 'u', .14, .75, 31, vary=.35)
    b.box(-h + .178, h - .178, y0 + .003, y0 + .07, CH - .095, CH, p, 't'); holes = [(-1.205, -.845, .035, .148), (.845, 1.205, .035, .148)]; b.wall(-h + .178, h - .178, .015, .165, y0 + .006, holes, p, .30)
    for hh in holes: b.quad((hh[0], y0 + .305, hh[2]), (hh[1], y0 + .305, hh[2]), (hh[1], y0 + .305, hh[3]), (hh[0], y0 + .305, hh[3]), M.dark)
    b.quad((-h + .1, y0 + .006, .165), (h - .1, y0 + .006, .165), (h - .1, HW - .06, .165), (-h + .1, HW - .06, .165), fl, .5); b.quad((-h + .1, HW - .06, CH - .05), (h - .1, HW - .06, CH - .05), (h - .1, y0, CH - .05), (-h + .1, y0, CH - .05), inn, .5); corr(b, -h + .12, h - .12, HW - .10, .165, CH - .05, inn, .556, .22, .20, .036)
    with b.at(x=-h + .10, y=y0, rot=90): b.quad((0, 0, .165), (2.4, 0, .165), (2.4, 0, CH), (0, 0, CH), inn)
    with b.at(x=h - .10, y=HW, rot=-90): b.quad((0, 0, .165), (2.4, 0, .165), (2.4, 0, CH), (0, 0, CH), inn)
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
        tw = sum(T.width(c, round(z * k), 'BarlowCondensed-800i') if c != ' ' else .2 * k for c, z, _, _ in sizes) / k; q = min((w - min(.5, w * .16)) / tw, (h - .2) / .98)
        for lay, (grow, col) in enumerate(((.085, '#f4f1e8'), (.052, '#1d2530'), (0, None))):
            x = (w - tw * q) / 2
            for ch, z, dy, rot in sizes:
                if ch == ' ': x += .2 * q; continue
                size = round(z * q * k * .98); cw = T.width(ch, size, 'BarlowCondensed-800i') / k; g = Image.new('RGBA', (int((cw + .8) * k), int(1.5 * k)), (0, 0, 0, 0)); gc = (g.width / 2, g.height / 2)
                if col: T.write(g, ch, gc, size, col, 'BarlowCondensed-800i', stroke=round(grow * k), stroke_color=col)
                else:
                    ms = Image.new('L', g.size, 0); t = Image.new('RGBA', g.size, (0, 0, 0, 0)); T.write(t, ch, gc, size, '#ffffff', 'BarlowCondensed-800i'); ms = t.split()[3]; yy = np.linspace(0, 1, g.height)[:, None]; v = np.clip((yy - .22) / .56, 0, 1); c0, c1, c2 = (np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) for h in cols); gr = np.where(v < .5, c0 + (c1 - c0) * v * 2, c1 + (c2 - c1) * (v * 2 - 1)); arr = np.broadcast_to(gr[:, None, :], (g.height, g.width, 3)).astype(np.uint8); g = Image.fromarray(np.dstack([arr, np.asarray(ms)]), 'RGBA')
                g = g.rotate(rot, Image.BICUBIC); px, py = a.p(x + cw / 2, h / 2 + dy); im.alpha_composite(g, (max(0, int(px - g.width / 2)), max(0, int(py - g.height / 2)))) ; x += cw + .012
        a.d = ImageDraw.Draw(im)
        for _ in range(int(w * 2.2)): x = r.uniform(w / 2 - tw * q * .45, w / 2 + tw * q * .45); y = h / 2 - .49 * q + r.uniform(.0, .10); a.line([(x, y), (x, y - r.uniform(.04, .14))], .010, '#1d2530')
        return a.lin()
    return once('tag' + text + kind, f)


# ==================================================================================================== ramps for the freestyle yard
def ply(name, color='#c79d68', seed=0, sheet=(1.22, 2.44), coat=.35, tint=0.0, marks=(), wear=1.0, x0=0.0):
    """Plywood skin of a ramp (uv = metres along the curve, y): sheets with screws and joints, scuffs and tyre marks along the line."""
    base = C(color)

    def f(q):
        s = seed * 19 + 3; u, v = q.uv[:, 0] + x0, q.uv[:, 1] + 1.25; row = np.floor(v / sheet[1]); cu = u + (row % 2) * sheet[0] * .5; i = np.floor(cu / sheet[0]); fu, fv = cu - i * sheet[0], v - row * sheet[1]; r = rand(i, row, seed=s); r2 = rand(i, row, seed=s + 1); d = np.minimum(np.minimum(fu, sheet[0] - fu), np.minimum(fv, sheet[1] - fv)); P = np.column_stack([u * 13 + fbm(np.column_stack([u * 1.5, v * .5, r * 9]), 1, 2, .5, s) * 5, v * .9 + r * 31, r * 50]).astype(np.float32); g = fbm(P, 1, 4, .6, s + 2); fi = fbm(np.column_stack([u * 170, v * 6, r]).astype(np.float32), 1, 2, .5, s + 3); W = np.column_stack([u, v, np.zeros(q.n)]).astype(np.float32); mid = fbm(W, 3.1, 5, .62, s + 4); big = fbm(W, .6, 3, .6, s + 5)
        c = sc(mix(base * .72, base * 1.12, step(g, .28, .72)), (.84 + .30 * r) * (.90 + .20 * fi)); c = mix(c, sat(c, .55, .95), .5 * step(r2, .5, .7)); h = g * .0004 + fi * .0003; c = c * mix(np.ones(3, np.float32), C('#8d7558') * 1.5, np.clip(step(mid * .6 + big * .4, .50, .72) * .7 * wear, 0, 1)); ds = np.minimum(np.hypot((fu - .03), ((fv + .15) % .305) - .15), np.hypot(fu - sheet[0] + .03, ((fv + .15) % .305) - .15)); scr_ = step(ds, .009, .005); c = mix(c, C('#4a4340'), scr_ * .8); h = h - scr_ * .001; seam = step(d, .004, .0015); c = mix(c, C('#2b221a'), seam * .85); h = h - .003 * seam; c = sc(c, 1 - .18 * step(d, .05, .0))
        if marks: mc, ma = decals_uv(u, v - 1.25, marks); ma = ma * (1 - .8 * step(.5 * mid + .5 * g, .52, .60)); c = mix(c, mc, ma)
        t = tyre_uv(u, v - 1.25, s) * wear; c = sc(c, 1 - .60 * t); sk = step(fbm(np.column_stack([u * .8, v * 40, r]).astype(np.float32), 1, 3, .5, s + 8), .68, .75) * step(mid, .45, .6); c = mix(c, base * 1.25, sk * .45 * wear); return dict(c=c, h=h, paint=tint, rough=mix(np.full(q.n, .55, np.float32), .85, np.clip(mid, 0, 1)))
    return Mat(name, f, avg=base * .85, rough=.6, spec=.35)


def decals_uv(u, v, marks):
    c = np.zeros((len(u), 3), np.float32); a = np.zeros(len(u), np.float32)
    for im, u0, u1, v0, v1 in marks:
        x, y = (u - u0) / (u1 - u0), (v - v0) / (v1 - v0); i = np.nonzero((x > 0) & (x < 1) & (y > 0) & (y < 1))[0]
        if len(i): t = sample(im, x[i], y[i], False, 1.8); c[i] = c[i] * (1 - t[:, 3:4]) + t[:, :3] * t[:, 3:4]; a[i] = np.maximum(a[i], t[:, 3])
    return c, a


def tyre_uv(u, v, seed=0, width=.05, n=9, spread=1.7):
    """Tyre marks in unrolled coordinates, dense around v = 0."""
    o = np.zeros(len(u), np.float32); p = np.column_stack([u * .35, np.zeros(len(u)), np.zeros(len(u))]).astype(np.float32); k0 = fbm(np.column_stack([u, v]).astype(np.float32), 8, 3, .6, seed + 70)
    for i in range(n): y = (fbm(p, 1, 3, .5, seed + 50 + i) - .5) * spread + (i - n / 2) * .06; k = step(fbm(p * 2.0, 1, 3, .6, seed + 60 + i), .42, .62); o = np.maximum(o, step(np.abs(v - y), width * .5, width * .28) * k * (.55 + .45 * step((u * 38) % 1, .15, .4)))
    return o * step(k0, .25, .50)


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
    if kind == 'logo': a.rect(0, 0, 1.4, .82, '#1f6f78'); [a.poly([(x, 0), (x + .16, 0), (x + .52, .82), (x + .36, .82)], '#2a848d') for x in np.arange(-.5, 1.5, .34)]; a.text('DİK', .70, .56, .42, '#ffd24a', 'BarlowCondensed-800i'); a.text('İNİŞ', .70, .24, .42, '#f6f1e4', 'BarlowCondensed-800i')
    elif kind == 'ok': a.rect(0, 0, 1.4, .82, '#ffcf33'); [a.poly([(x, .10), (x + .22, .41), (x, .72), (x + .16, .72), (x + .38, .41), (x + .16, .10)], '#232323') for x in (.10, .50, .90)]
    elif kind == 'yunus': a.rect(0, 0, 1.4, .82, '#e4572e'); a.disc(1.02, .52, .20, '#ffd24a'); a.poly(curve([(0, .20), (.2, .30), (.45, .20), (.7, .30), (.95, .20), (1.2, .30), (1.4, .22)], 8) + [(1.4, 0), (0, 0)], '#f6f1e4'); emblem(a, 'yunus', .52, .52, .22, '#1d2a3a')
    return S.printed('l_board_' + kind, a.lin(), .55, .6, seed=3)


def quarter_l():
    b = B('quarter_l', 211)
    with b.at(x=0, scale=(-1, 1, 1)):
        with b.at(x=-2.05): P, xl, xe = quarter(b, 'ql', seed=11); deckrail(b, xl + .10, xe - .03, 2.29, 2.4)
    x0, x1 = 2.05 - xe, 2.05 - xl - .10; b.quad((x0 + .02, 2.233, 2.5), (x1, 2.233, 2.5), (x1, 2.233, 3.32), (x0 + .02, 2.233, 3.32), board_art('logo')); w = .012; g = _tag('UÇ!', 'q', 1.5, 1.15); pn = _panel('ql_panel', '#2d7f86', [(g, -2.03, -.60, .72, 1.82)], 21); b.box(x0 + .03, x1 - .06, -1.25 - w, -1.25, .10, 2.16, pn, 'b'); pennant(b, x0 + .10, 2.32, 3.4, 1.0, seed=1)
    return ride(b, [(2.05 - x, z) for x, z in P[::-1]], 'wood')


def _panel(name, color, marks, seed=0, tint=0.0, age=.5):
    """Painted plywood board with graffiti (marks: (picture, x0, x1, z0, z1))."""
    w = S.paintwood(name + 'w', color, 'u', 0, age, seed, tint=tint)

    def f(q):
        r = w.f(q); c, a = decals(q, [(m[0], 'f', *m[1:5], 2.0) for m in marks]); a = a * (1 - .6 * step(q.fbm(8, 4, .62, seed + 4), .60, .70)); r['c'] = mix(r['c'], c, a); r['paint'] = np.broadcast_to(np.asarray(r['paint'], np.float32), (q.n,)) * (1 - a); return r
    return Mat(name, f, avg=w.avg, rough=.6, spec=.3)


def quarter_r():
    b = B('quarter_r', 212)
    with b.at(x=-2.05): P, xl, xe = quarter(b, 'qr', seed=14); deckrail(b, xl + .10, xe - .03, 2.29, 2.4, board_art('yunus')); pennant(b, xe - .12, 2.32, 3.4, 1.0, S.cloth('l_flag2', '#2b7fa8', '#f4efe2', 'check', 4, soft=.35), seed=3); cone(b, xl + .55, -.75, .0); tyre(b, xl + .95, -.55, .09, .31, .18, M.rubber, rx=0, n=14); tyre(b, xl + .98, -.52, .27, .31, .18, M.rubber, rx=0, n=14); crate(b, 1.95, .1, 0, .7, .5, .42, None, 6)
    return ride(b, [(x - 2.05, z) for x, z in P], 'wood')


def cone(b, x, y, z, s=1.0, m=None):
    """Traffic cone with two white bands."""
    o = S.flat('l_cone', '#ee5a1c', .6, vary=.1); w = S.flat('l_conew', '#efece4', .5, vary=.1); b.bevbox(x - .19 * s, x + .19 * s, y - .19 * s, y + .19 * s, z, z + .035 * s, o, .012); p = lambda h: .135 - (.135 - .028) * h / .70
    for h0, h1, mm in ((.035, .26, o), (.26, .38, w), (.38, .47, o), (.47, .56, w), (.56, .70, o)): b.lathe([(p(h0) * s, h0 * s), (p(h1) * s, h1 * s)], mm, 12, x, y, z)
    b.lathe([(.028 * s, .70 * s), (0, .70 * s)], M.dark, 8, x, y, z)


def spine_24():
    """Two quarters back to back: radius 2.4, 1.8 m high."""
    b = B('spine_24', 213); R, H, g, y0, y1 = 2.4, 1.8, .08, -1.25, 2.35; a1 = math.degrees(math.acos((R - H) / R)); P = arc(R, 0, a1, 11); xl = P[-1][0]
    for sd in (-1, 1):
        with b.at(scale=(sd, 1, 1)):
            with b.at(x=-xl - g):
                plate(b, P, y0, y1, .018, ply(f'sp{sd}', '#c39a66', 31 + sd), M.edge); b.tube([(xl + .012, y0 - .03, H - .03), (xl + .012, y1 + .02, H - .03)], .0305, M.gal, 10, caps=True)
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
    b = B('kicker_wood', 221); P = [(x - 1.5, z) for x, z in KICK]; y0, y1 = -1.1, 1.5; r = b.r; zt = lambda x: float(np.interp(x, [p[0] for p in P], [p[1] for p in P]))
    for i, (p, q) in enumerate(zip(P, P[1:])):                                # one plank per step, laid across, ends never flush
        L = math.hypot(q[0] - p[0], q[1] - p[1]); a = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])); u0, u1 = r.uniform(-.03, .03, 2); m = M.plank_v if i % 5 else M.pine_v; t = min(.036, max(.006, p[1] * .8 + .004))
        with b.at(p[0], 0, p[1], ry=-a): b.box(0, L - .008, y0 + u0, y1 + u1, -t, 0, m, 'u' if p[1] < .05 else ''); b.quad((L - .008, y0, -.0045), (L, y0, -.0045), (L, y1, -.0045), (L - .008, y1, -.0045), M.dark)
    for y in (y0 + .12, .18, y1 - .16): curved_beam(b, P, y, .045, .038, .20, M.pine)
    e = P[-1]; b.box(e[0] - .004, e[0] + .012, y0 - .02, y1 + .02, e[1] - .16, e[1] - .004, hazard('l_hz_rw', '#d8402c', '#efe9dc', .14, 4))
    legs(b, [-.12, .66, 1.42], [y0 + .07, y1 - .06], lambda x: zt(x) - .10, z1=.15); b.box(-1.62, -1.42, y0, y1, -.01, .004, M.steel)
    for x in (.3, 1.45): b.tube([(x, 1.62, 0), (x, 1.62, 2.02)], .024, M.gal, 7, caps=True)
    b.box(.18, 1.58, 1.585, 1.595, 1.24, 2.0, M.edge, 'f'); b.quad((.18, 1.584, 1.24), (1.58, 1.584, 1.24), (1.58, 1.584, 2.0), (.18, 1.584, 2.0), board_art('ok')); pallet(b, .2, .3, 0, rot=12)
    return ride(b, P, 'wood')


def kicker_steel():
    b = B('kicker_steel', 222); P = [(x - 1.5, z) for x, z in KICK]; y0, y1 = -1.1, 1.5; zt = lambda x: float(np.interp(x, [p[0] for p in P], [p[1] for p in P])); st = paint('l_kst', '#c8452e', .8, 44, 0, side='u', age=.7); plate(b, P, y0, y1, .008, tread('l_ktr', seed=9, w=1.4), M.steel, st)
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
    side = over(S.concrete('bk_c1', '#a39e92', boards=.14, stain=.75, seed=51), 'bk_side', [(g, 'f', -.75, 2.05, .16, .98, 2.0), (n.lin(), 'f', 2.05, 2.75, 1.95, 2.2)], cracks=.7, drops=drops, moss=.7, seed=51); top = over(S.concrete('bk_c2', '#98948a', panel=2.0, stain=.5, seed=52), 'bk_top', tyres=1.0, cracks=.9, dust=.3, scuff=.6, seed=52); solid(b, P, y0, y1, top, side)
    zt = lambda x: float(np.interp(x, [p[0] for p in P], [p[1] for p in P]))
    curved_beam(b, P[3:], y0 - .008, .010, -.001, .050, M.steel); b.box(2.955, 3.006, y0 - .006, y1, CH - .06, CH + .001, hazard('l_hz1', seed=1), 'b'); b.box(2.30, 2.46, y0 - .10, y0, 1.32, 1.48, M.dark, 'b'); b.tube([(2.38, y0 + .02, 1.40), (2.38, y0 - .12, 1.39)], .07, M.rust, 10)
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
    solid(b, P, y0, y1, ply('fb_top', '#bf9562', 62), fr); curved_beam(b, P, y0 - .006, .008, -.0008, .034, M.gal)
    for x in np.arange(-3.0, 3.1, 1.22): z = float(np.interp(x, [p[0] for p in P], [p[1] for p in P])); b.box(x - .004, x + .004, y0 - .003, y0 + .001, 0, z - .03, M.dark, 'bu')
    L = [(x, z + .34) for x, z in P[4:-4]]; led = _panelmat('fb_ledge', S.paintwood('fb_l0', '#24606f', 'u', 0, .5, 63, tint=0), [], 63); y2, y3 = 1.36, 1.78
    for (xa, za), (xb, zb) in zip(L, L[1:]): b.quad((xa, y2, za), (xb, y2, zb), (xb, y3, zb), (xa, y3, za), led, .5); b.quad((xa, y2, za - .36), (xb, y2, zb - .36), (xb, y2, zb), (xa, y2, za), led, .5); b.quad((xb, y3, 0), (xa, y3, 0), (xa, y3, za), (xb, y3, zb), led)
    for (x, z), f in ((L[0], True), (L[-1], False)): b.face([(x, y2, 0), (x, y3, 0), (x, y3, z), (x, y2, z)], led, None, .5, flip=f)
    curved_beam(b, L, y2 - .006, .03, -.004, .03, M.gal); return ride(b, P, 'wood')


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


def pallet_stack_ramp():
    """Planks up a stack of pallets, then two stacks with a plywood sheet: 1.03 m high."""
    b = B('pallet_stack_ramp', 234); Hp = 7 * .144; t = .018; H = Hp + t; r = b.r; x0 = -2.6; xa = .20; ang = math.degrees(math.atan2(H - .004, xa - x0)); ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang)); Lp = (xa - x0) / ca
    for y in (-.44, .38): pallet_pile(b, .82, y, 7, seed=int(9 + y * 10), top=False); pallet_pile(b, 2.04, y, 7, seed=int(19 + y * 10), top=False); pallet_pile(b, -.52, y, 4, seed=int(29 + y * 10), top=False)
    b.box(.20, 2.66, -.86, .80, Hp, H, ply('ps_top', '#c79d68', 71), 'u'); m = [M.plank, M.pine, M.plank, M.plank, M.pine]
    with b.at(x0, 0, 0, ry=-ang):
        for i, y in enumerate((-.74, -.445, -.15, .145, .44)): d = 0 if i == 2 else r.uniform(-.0, .16); b.bevbox(-.012 - d * .3, Lp + (0 if i == 2 else r.uniform(-.02, .0)), y, y + .285, -.040, 0 if i in (2,) else -r.uniform(.0, .006), m[i], .006)
        for u in (.9, 1.9): b.box(u, u + .09, -.76, .74, -.085, -.040, M.pine_v)
    b.box(xa - .30, xa + .02, -.80, .76, Hp - .09, Hp - .05, M.pine)
    drum(b, -.55, 1.45, 0, drum_mat('l_drum_b', '#2f68a8', .7, 41), rot=20)
    with b.at(1.55, 1.12, 0, rx=-0): pass
    with b.at(1.3, 1.62, .02, rx=74): pallet(b, 0, .4, 0)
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
    b = B('pipe_big', 242); L, R, ri, n = 3.0, 1.10, .915, 32; t = Art(3.4, .8, 170); t.text('DN 1800', .05, .55, .36, '#33302b', 'BarlowCondensed-700', 'lm'); t.text('BETON BORU  C40/50', .05, .20, .19, '#33302b', 'BarlowCondensed-600', 'lm'); g = _tag('GAZLA', 'pipe', 2.6, 1.1, ('#fff2c8', '#ffb13d', '#e8432e')); base = S.concrete('pb_c', '#aaa69b', stain=.45, seed=91)

    def out(q):                                                               # uv: x, metres along the girth from the crown towards the street
        r = base.f(q); c = np.array(r['c'], np.float32); h = r['h']; u, v = q.uv[:, 0], q.uv[:, 1]; s = 91; mid = q.fbm(3.1, 5, .62, s); c = sc(c, 1 - .10 * step(np.abs(((u + .4) / .62) % 1 - .5), .47, .5)); mc, ma = decals_uv(u, v, [(t.lin(), -2.75, .35, -2.0, -1.26), (g, .15, 2.75, -2.3, -1.2)]); ma = ma * (1 - .8 * step(mid, .56, .68)); c = mix(c, mc, ma * .95); st = step(q.fbm((3.2, 3.2, .4), 4, .6, s + 2), .52, .80) * step(q.NG[:, 1], .2, -.4); c = c * mix(np.ones(3, np.float32), C('#8d7f6a') * 1.4, st * .6); gr = step(q.z + mid * .5, .62, .10); c = mix(c, C('#6d6148') * (.7 + .6 * mid[:, None]), gr * .75); lich = step(q.fbm(5, 6, .68, s + 3), .63, .70) * step(q.NG[:, 2], .1, .7); c = mix(c, C('#c4bd9d'), lich * .45); c = sc(c, 1 - .5 * tyremarks(q, s) * np.clip(q.NG[:, 2], 0, 1)); r['c'] = c; return r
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
    bd = paint('ft_body', '#eaa51c', .5, 107, 0, [(n.lin(), 'f', -3.55, -.35, 1.12, 1.42)], [(x, 1.2, .3, .15, .02) for x in (-4.3, 1.2, 3.1)], [(x, 1.44, .3, .03, .8) for x in r.uniform(-5, 5, 16)], 'f', low=.05, age=.6, grain=.8); gr = paint('ft_dark', '#3d4348', .7, 102, 0, side='u', age=.8, low=.3); hz = hazard('ft_hz', seed=103, w=.13); wood = over(S.wood('ft_wood', '#8f6f4c', 'u', .19, .6, 104, vary=.4), 'ft_deck', tyres=1.0, scuff=.8, dust=.25, seed=104); steel = over(M.steel, 'ft_steel', tyres=.6, seed=105); chrome = S.flat('l_chrome', '#b9bec2', .18, spec=1.0, dirt=.1)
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
    b.extras.update(kind='quay', w=6.0, water=-3.0); return wall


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
    for i in range(blades):
        t0 = math.radians(a0 + 360 * i / blades)
        def f(u, v, t0=t0): r = R * (.15 + .85 * v); w = (.62 + .38 * math.sin(math.pi * v ** .8)) * (1 if v < .8 else math.sqrt(max(.04, 1 - ((v - .8) / .205) ** 2))); t = t0 + (u - .5) * w * 1.25 + .16 * v; return (x + r * math.cos(t), y + r * math.sin(t), z + (u - .5) * R * .42 * (1 - .55 * v) + .03 * R)
        b.sheet(f, 4, 7, m, two_sided=True)


def stork(b, x, y, z, s=1.0, rot=0):
    """White stork standing in its nest."""
    w, k, o = S.flat('l_stork_w', '#f1eee6', .8, vary=.08, dirt=.1), S.flat('l_stork_k', '#222326', .7), S.flat('l_stork_o', '#d5482a', .6)
    with b.at(x, y, z, rot=rot, scale=s): b.tube([(-.42, 0, .50), (-.24, 0, .56), (0, 0, .60), (.17, 0, .66), (.24, 0, .78), (.25, 0, .92), (.31, 0, 1.0), (.36, 0, 1.0)], [.02, .09, .135, .10, .055, .04, .05, .015], w, 8); b.tube([(.35, 0, 1.0), (.58, 0, .95)], [.018, .004], o, 5); b.tube([(-.46, -.05, .47), (-.20, -.10, .57), (.05, -.12, .62)], [.012, .055, .02], k, 6); b.tube([(-.46, .05, .47), (-.20, .10, .57), (.05, .12, .62)], [.012, .055, .02], k, 6); [b.tube([(.02, sy * .05, .50), (.0, sy * .05, .26), (.03, sy * .05, 0)], .011, o, 4) for sy in (-1, 1)]


def warehouse_a():
    """Old boiler shop: brick hall with four saw teeth (glazing faces left), arched steel windows, sliding gate, chimney with a stork's nest."""
    b = B('warehouse_a', 301); W, D, E, T_, bay = 16.0, 9.0, 5.85, 8.0, 4.0; r = b.r; low = 6.2; n, n2 = Art(2.9, .8, 120), Art(3.2, .8, 120); n.text('KAZAN', 1.45, .40, .80, '#e9e2d2', 'BarlowCondensed-700', spacing=.10); n2.text('ATÖLYESİ', 1.6, .40, .80, '#e9e2d2', 'BarlowCondensed-700', spacing=.05, max_width=3.1); g = _tag('RÜZGÂR BİZDEN', 'wa', 3.3, .95, ('#ffe27a', '#ff9d3d', '#e0523a')); gate_n = Art(1.0, 1.0, 120); gate_n.text('3', .5, .5, 1.0, '#e9e2d2', 'BarlowCondensed-700')
    dr = [(x, z, L, w, .75) for x, z, L, w in [(4.45, 5.6, 3.2, .10), (8.45, 5.6, 2.6, .10), (12.45, 5.6, 3.0, .12), (.9, 1.32, .8, .05), (2.9, 1.32, .7, .05), (9.0, 1.32, .8, .05), (13.4, 1.32, .8, .06), (15.0, 1.32, .7, .05), (5.3, 4.2, .9, .04)]]
    br = over(S.brick('wa_br', '#9d5a40', '#73402f', '#a59681', dirt=.7, seed=302), 'wa_brick', [(n.lin(), 'f', 4.75, 7.65, 4.62, 5.42), (n2.lin(), 'f', 8.62, 11.68, 4.62, 5.42), (g, 'f', 12.35, 15.65, .20, 1.15)], cracks=.4, drops=dr, moss=.30, seed=302, stain='#4d3d30'); side = over(S.brick('wa_brs', '#9d5a40', '#73402f', '#a59681', dirt=.8, seed=303), 'wa_bricks', cracks=.5, moss=.35, seed=303); ub = uvbrick('wa_ub', '#8f4b35', '#643325', seed=304); st = S.stone('wa_st', 'smooth', ('#a39c8c', '#bdb5a2'), seed=305, dirt=.7); base = S.stone('wa_base', 'ashlar', ('#938c7e', '#7f796d', '#a29a8a'), size=.66, course=.34, seed=306, moss=.2, dirt=.8); steel = paint('wa_steel', '#4d6a5f', .75, 307, 0, side='u', age=.7); gl = panes('wa_gl', 4, 6, 308, .10, .08); gl2 = panes('wa_gl2', 8, 3, 309, .05, .04, .8); gate = paint('wa_gate', '#476b7c', .95, 310, 0, [(gate_n.lin(), 'f', 5.05, 6.05, 1.9, 2.9)], drops=[(x, 3.7, 1.2, .04, .7) for x in (4.6, 5.4, 6.2, 6.9)], side='f', plates=1.25, low=.5, age=.8)
    win = [(xa, xa + 2.3, 1.35, 4.25, .42) for xa in (.85, 8.85, 12.85)]; go = (5.35, 7.55, 0, 3.55); top = []
    for i in range(4): top += [(i * bay, T_), ((i + 1) * bay, low)]
    b.wall(0, W, 0, E, 0, win + [go], br, .34, br, [(0, E)] + top + [(W, E)]); b.quad((0, -.06, -4), (W, -.06, -4), (W, -.06, 0), (0, -.06, 0), base, .5); b.quad((0, -.06, -4), (0, -.06, 0), (0, D, 0), (0, D, -4), base, .5); b.quad((0, D, 0), (0, 0, 0), (0, 0, E), (0, D, E), side, .5)
    for x0, x1 in ((0, go[0] - .15), (go[1] + .15, W)): b.prism([(0, 0), (0, .56), (-.10, .46), (-.10, 0)], x0, x1, base, axis='x', smooth=0)
    for i in range(5): xc = min(max(i * bay, .28), W - .28); b.box(xc - .28, xc + .28, -.14, 0, .5, E - .28, br, 'btu'); b.box(xc - .32, xc + .32, -.19, 0, E - .28, E - .16, st, 'b'); b.box(xc - .34, xc + .34, -.17, 0, .46, .56, st, 'b')
    b.box(0, W, -.09, 0, E - .16, E - .02, br, 'blr'); b.box(-.04, W + .04, -.13, 0, E - .02, E + .08, st, 'b'); [b.box(x, x + .11, -.085, 0, E - .32, E - .16, br, 'bt') for x in np.arange(.72, W - .6, .23) if all(abs(x + .055 - k * bay) > .40 for k in range(5))]
    for i, (xa, xb, za, zb, rise) in enumerate(win):
        archring(b, xa, xb, zb - rise, rise, 0, ub); b.bevbox(xa - .12, xb + .12, -.10, .34, za - .12, za, st, .02, 'b'); factory_window(b, xa, xb, za, zb, rise, .24, gl, steel)
        if i == 1: [b.quad((xa + .02, .19 - .01 * j, za + .1 + j * .30), (xb - .02, .19 - .01 * j, za + .06 + j * .30), (xb - .02, .19 - .01 * j, za + .33 + j * .30), (xa + .02, .19 - .01 * j, za + .37 + j * .30), M.plank) for j in range(3)]
    for i in range(4): louver(b, i * bay + .98, 6.93, .36, 0, steel, st)
    # roof: teeth
    rs = clad(paint('wa_roof', '#8d8f8c', .9, 311, 0, side='t', age=.9), 'wa_roof2', .076, .018, 'x'); fr = steel
    for i in range(4):
        xa, xb = i * bay, (i + 1) * bay; b.quad((xa - .10, .12, T_ + .06), (xb, .12, low + .10), (xb, D, low + .10), (xa - .10, D, T_ + .06), rs, .5); beam(b, (xa - .05, .16, T_ + .02), (xb - .02, .16, low + .06), .46, .11, st); b.box(xa - .16, xa + .02, -.12, D, T_ - .02, T_ + .09, M.gal, 'u'); z0, z1 = (E + .1 if i == 0 else low + .16), T_ - .03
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
    # propeller, gas bottles, drums before the wall
    br_ = S.metal('l_bronze', '#b98a48', .12, 21, gloss=.32)
    with b.at(11.25, -.52, .80, rot=8, rx=74): propeller(b, 0, 0, 0, .84, br_, 4, 45)
    b.box(10.85, 11.7, -.75, -.32, 0, .10, M.plank)
    for i, (x, m) in enumerate(((3.42, M.blue), (3.70, M.red))): b.lathe([(.115, 0), (.115, 1.22), (.08, 1.34), (.04, 1.38), (.04, 1.46), (0, 1.47)], m, 10, x, -.30, 0)
    b.tube([(3.26, -.17, .95), (3.26, -.44, .95), (3.86, -.44, .95), (3.86, -.17, .95)], .010, M.steel, 4); drum(b, 13.0, -.55, 0, drum_mat('l_drum_b', '#2f68a8', .7, 41)); drum(b, 13.62, -.45, 0, drum_mat('l_drum_g', '#3b7c5a', .7, 43)); pallet(b, .95, -.62, 0); pallet(b, .97, -.60, .144); weeds(b, 9.9, -.12, 0, 11, .34, 3); weeds(b, 2.3, -.12, 0, 9, .28, 4); weeds(b, 14.9, -.14, 0, 11, .36, 6)
    for y in (.28, 3.0, 6.0): b.box(-.12, 0, y - .28, y + .28, .5, E - .28, side, 'rtu'); b.box(-.17, 0, y - .32, y + .32, E - .28, E - .16, st, 'r')
    b.box(-.09, 0, 0, D, E - .16, E - .02, side, 'rfb'); b.box(-.13, 0, -.13, D, E - .02, E + .08, st, 'rf')
    # chimney
    xc, yc, H = 13.3, 6.6, 13.6; pr = [(1.02, 4.0), (.78, H - 1.0), (.88, H - .86), (.88, H - .72), (.98, H - .58), (.98, H - .30), (.80, H - .22)]; N = 14
    for i, ((ra, za), (rb, zb)) in enumerate(zip(pr, pr[1:])):
        sid = b._sid()
        for k in range(N):
            a, c = 2 * math.pi * k / N, 2 * math.pi * (k + 1) / N; b.face([(xc + ra * math.cos(a), yc + ra * math.sin(a), za), (xc + ra * math.cos(c), yc + ra * math.sin(c), za), (xc + rb * math.cos(c), yc + rb * math.sin(c), zb), (xc + rb * math.cos(a), yc + rb * math.sin(a), zb)], ub, [(k * .384, za), (k * .384 + .384, za), (k * .384 + .384, zb), (k * .384, zb)], .5, False, sid)
    for z in (6.9, 8.6, 10.3, 11.9): ra = 1.02 - .24 * (z - 4) / (H - 5) + .012; b.lathe([(ra, z), (ra + .006, z + .01), (ra + .004, z + .09), (ra - .004, z + .10)], M.rust, N, xc, yc)
    nest = S.wood('l_nest', '#7d684c', 'u', 0, .8, 22); q = np.random.default_rng(4); b.lathe([(.80, H - .22), (1.0, H + .02), (1.02, H + .16), (.86, H + .22), (.60, H + .12), (0, H + .10)], nest, 14, xc, yc)
    for i in range(26): a = q.uniform(0, 6.28); e = a + q.uniform(.5, 1.0) * q.choice((-1, 1)); rr = q.uniform(.98, 1.10); z = H + q.uniform(-.06, .20); b.tube([(xc + rr * math.cos(a), yc + rr * math.sin(a), z), (xc + rr * 1.05 * math.cos(e), yc + rr * 1.05 * math.sin(e), z + q.uniform(-.10, .14))], .014, nest, 3)
    stork(b, xc - .1, yc - .1, H + .12, 1.15, 200); b.extras.update(kind='large', door=6.4, floors=1); return b


def hook(b, x, y, z, s=1.0, m=None):
    """Crane hook with block; z: where the rope ends."""
    m = m or M.yellow; b.bevbox(x - .11 * s, x + .11 * s, y - .07 * s, y + .07 * s, z - .34 * s, z, m, .02 * s); b.tube([(x, y, z - .34 * s), (x, y, z - .46 * s), (x + .09 * s, y, z - .54 * s), (x + .10 * s, y, z - .66 * s), (x, y, z - .74 * s), (x - .10 * s, y, z - .66 * s), (x - .10 * s, y, z - .60 * s)], [.03 * s, .03 * s, .034 * s, .036 * s, .036 * s, .028 * s, .012 * s], M.steel, 7, caps=True)


def lampion(b, x, y, z, out=.75, m=None):
    """Enamel yard lamp on a bent pipe."""
    m = m or M.black; w = S.flat('l_enamel', '#2f6a57', .35, dirt=.2); b.box(x - .06, x + .06, y - .02, y + .02, z - .10, z + .10, m, 'b'); b.tube([(x, y, z), (x, y - out * .4, z + .22), (x, y - out * .8, z + .22), (x, y - out, z + .08)], .018, m, 6); b.lathe([(.21, -.10), (.19, -.06), (.07, .02), (.05, .09), (0, .10)], w, 14, x, y - out, z); b.lathe([(0, -.115), (.06, -.10), (.07, -.06)], M.lamp, 10, x, y - out, z)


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


def warehouse_b():
    """Corrugated harbour shed: gable front with canopy, three roller doors (one half open), roof with skylights and vents. Walls take the paint."""
    b = B('warehouse_b', 321); W, D, E, R_ = 18.0, 11.0, 6.3, 7.9; r = b.r; a = Art(18, 7.9, 60); wv = curve([(-.5, 5.35), (2, 5.75), (4.6, 5.20), (7.2, 5.70), (10, 5.25), (12.8, 5.75), (15.6, 5.25), (18.5, 5.7)], 10)
    for dy, w, al in ((0, .30, '#f4f0e6'), (-.38, .10, '#f4f0e6')): a.line([(x, z + dy) for x, z in wv], w, al)
    t = Art(6.0, 1.5, 90); t.text('DEPO 2', 3.0, .72, 1.45, '#f4f0e6', 'BarlowCondensed-800i', spacing=.10); N = [Art(1.0, 1.4, 110) for _ in range(3)]; [q.text(str(i + 1), .5, .68, 1.45, '#f4f0e6', 'BarlowCondensed-800i') for i, q in enumerate(N)]
    xd = [(1.7, 5.3), (7.2, 10.8), (12.7, 16.3)]; hd = 4.2; nx = [.78, 6.28, 11.78]; marks = [(a.lin(), 'f', 0, 18, 0, 7.9, 2.0), (t.lin(), 'f', 6.0, 12.0, 6.02, 7.52)] + [(q.lin(), 'f', x - .42, x + .42, 2.5, 3.68) for q, x in zip(N, nx)]
    dr = [(x, z, L, w, .8) for x, z, L, w in zip(r.uniform(.3, 17.7, 26), r.choice([4.95, 6.2, 5.6], 26), r.uniform(.4, 1.6, 26), r.uniform(.02, .06, 26))]
    wall = clad(paint('wb_wall', WHITE, .5, 322, 1.0, marks, [(5.9, .9, .3, .3, .06), (11.5, .7, .4, .3, .05), (17.0, 1.0, .3, .4, .06)], dr, 'f', low=1.0, age=.8, grain=.4), 'wb_wall2', .25, .034, 'x', screws=1.45); side = clad(paint('wb_side', WHITE, .6, 323, 1.0, (), (), [(y, 6.1, 1.3, .05, .8) for y in (1.2, 4.4, 7.0, 9.3)], 'l', low=1.0, age=.9, grain=.4), 'wb_side2', .25, .034, 'y', screws=1.45); roof = clad(paint('wb_roof', '#b0b1ab', .8, 324, 0, side='t', age=.9, grain=.35), 'wb_roof2', .25, .03, 'y'); trim = paint('wb_trim', '#2b3d4a', .5, 325, 0, side='u', age=.6); conc = over(S.concrete('wb_c', '#a39e93', stain=.8, seed=326), 'wb_c1', cracks=.6, tyres=0, moss=.2, seed=326)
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
        for i in range(n): a, c, k = pal[(i * 3 + seed) % len(pal)]; m = S.cloth(f'l_flag{(i * 3 + seed) % len(pal)}', a, c, k, 2 if k != 'stripe' else 3, 5); t0 = (i + .5) / n; u, v = at(t0 - w / 2 / L), at(t0 + w / 2 / L); d = np.array([0, .03 * (-1) ** i, -h]); b.face([u + d, v + d * np.array((1, -1, 1)), v, u], m, [(0, 0), (1, 0), (1, 1), (0, 1)]); o = np.array((0, .004, 0)); b.face([u + d + o, v + d * np.array((1, -1, 1)) + o, v + o, u + o], m, [(0, 0), (1, 0), (1, 1), (0, 1)], flip=True)


def office():
    """Harbour office: two storeys in white and sea blue, glazed look-out on the roof, signal flags, radar."""
    b = B('harbour_office', 341); k = H.Kit(341, '#f1ede3', '#f6f3ea', .5, '#2c5f86', stone=('#a9a294', '#938c7e', '#bdb5a4', '#837c6f')); W, D, z1, h = 9.2, 7.0, 3.55, 6.75; bl = S.paintwood('of_blue', '#2c638f', 'v', 0, .45, 342, tint=0); r = b.r; holes = []
    holes.append(H.door(b, 4.0, .18, 1.3, 2.55, 0, k, leaves=2, steps=1, lamp=False)); xs = (.75, 2.45, 6.1, 7.75); [holes.append(H.sash_window(b, x, 1.0, .95, 1.6, 0, k, hood='cornice', shutters=bl if i in (0, 3) else None, grille=i in (1, 2))) for i, x in enumerate(xs)]
    for i, x in enumerate((.75, 2.45, 4.17, 6.1, 7.75)): holes.append(H.sash_window(b, x, z1 + .85, .95, 1.6, 0, k, hood='cornice', shutters=bl, open_=(.1, .5, 0, .2, .7)[i], flowers=i in (1, 3)))
    b.wall(0, W, .62, h, 0, holes, k.wall, .16, k.plain); b.wall(0, W, 0, .62, 0, [q for q in holes[:1]], k.wall, .16, k.plain); b.quad((-.02, -.05, -4), (W + .02, -.05, -4), (W + .02, -.05, 0), (-.02, -.05, 0), k.stone, .5); [b.box(x0, x1, -.05, .02, 0, .62, k.stone, 'b') for x0, x1 in ((-.02, 3.86), (5.44, W + .02))]; b.cornice(0, 3.86, 0, .62, [(.05, 0), (.07, .02), (.07, .05), (0, .09)], k.trim); b.cornice(5.44, W, 0, .62, [(.05, 0), (.07, .02), (.07, .05), (0, .09)], k.trim)
    with b.at(0, D, 0, rot=-90): sh = [H.sash_window(b, 4.6, 1.0, .9, 1.55, 0, k, hood='none', grille=True), H.sash_window(b, 1.6, z1 + .85, .9, 1.55, 0, k, hood='none', shutters=bl), H.sash_window(b, 4.6, z1 + .85, .9, 1.55, 0, k, hood='none', shutters=bl)]; b.wall(0, D, 0, h, 0, sh, k.wall, .16, k.plain); b.quad((0, 0, -4), (D, 0, -4), (D, 0, 0), (0, 0, 0), k.stone, .5); H.ac_unit(b, 3.0, 0, z1 + .4, k)
    b.quad((W, 0, -4), (W, D, -4), (W, D, h), (W, 0, h), k.plain, .5)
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
    # mast with flags
    mx, my = 1.55, 1.35; b.lathe([(.075, 0), (.06, 3.2), (.035, 5.6), (.035, 5.62), (.06, 5.68), (0, 5.74)], M.white, 10, mx, my, h); b.tube([(mx - 1.15, my, h + 3.6), (mx + 1.15, my, h + 3.6)], .026, M.white, 6, caps=True); signalflags(b, (mx + 1.1, my, h + 3.6), (x0 - .45, y0 - .3, zt + .1), 6, seed=1, sag=.15); signalflags(b, (mx - 1.1, my, h + 3.6), (.25, .35, h + .75), 6, seed=4, sag=.10); signalflags(b, (mx, my, h + 5.5), (xm, 2.0, zr + 1.5), 9, seed=2, sag=.45)
    lifebuoy(b, 5.92 - .22, -.10, 1.75, .30); [H.pot_plant(b, x, -.35, 0, k, 1.0, 1) for x in (3.52, 5.78)] ; b.extras = dict(kind='house', door=4.65, floors=2); return b


def lighthouse():
    """Small harbour light, 9.6 m: white tower with red bands on a stone plinth, gallery, glass lantern."""
    b = B('lighthouse', 351); base = S.stone('lh_base', 'ashlar', ('#a29a8a', '#8d8677', '#b4ab99'), size=.52, course=.30, seed=352, moss=.4, dirt=.8); st = S.stone('lh_st', 'smooth', ('#a8a090', '#c0b8a6'), seed=353, dirt=.6); pl = S.plaster('lh_pl', '#f2eee4', .6, 'brick', 354, tint=False, peel=.8); R2 = C('#c23a2c')
    def tower(q):
        r = pl.f(q); z = q.z + (q.fbm(4, 4, .6, 8) - .5) * .02; k = np.maximum(step(z, 2.70, 2.715) * step(z, 4.015, 4.0), step(z, 5.30, 5.315)); n = q.fbm(5, 5, .65, 9); k = k * (1 - .85 * step(n, .64, .70)) * step(np.asarray(r['paint'], np.float32), -.5, 0); lum = (r['c'] * np.array((.2126, .7152, .0722), np.float32)).sum(1); r['c'] = mix(r['c'], sc(R2, .35 + .85 * lum), k); r['paint'] = 0.0; return r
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
    lifebuoy(b, 1.02, -.92, 2.0, .27, 42); lampion(b, 0, -1.43, 3.0, .35); H.cables(b, .3, .34, -1.1, 6.3, k, 1, 1); b.extras.update(kind='prop', lamp=[[0, 0, 7.9]]); return b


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
        nr = Art(1.0, 1.4, 90); nr.text(str(i + 1), .5, .68, 1.45, '#c23a2c', 'BarlowCondensed-700'); marks = [(nr.lin(), 'f', x - .5, x + .5, 7.9, 9.3)] + ([(a.lin(), 'f', x - 1.8, x + 1.8, 5.6, 6.8)] if i == 1 else [(a2.lin(), 'f', x - 1.2, x + 1.2, 4.9, 6.7)] if i == 0 else []); m = silowall(f'si_w{i}', R_, 365 + i, marks, x0=x, y0=cy)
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
    with b.at(tx + tw / 2, ty, 0): ladder(b, .0, -.02, .4, th, M.yellow, .42)
    # conveyor gallery over the silo tops
    zg = h + 2.6; gl = clad(paint('si_gal', '#c9c6bb', .75, 369, 0, side='f', age=.8, grain=.6), 'si_gal2', .2, .025, 'x'); b.box(tx + tw, 10.5, ty + .35, ty + 1.65, zg, zg + 1.5, gl, 't'); b.prism([(ty + .2, zg + 1.5), (ty + 1.8, zg + 1.5), (ty + 1.0, zg + 1.85)], tx + tw - .1, 10.6, roof, axis='x'); beam(b, (tx + tw, ty + .4, zg - .12), (10.5, ty + .4, zg - .12), .16, .24, st); [b.box(x, x + .75, ty + .33, ty + .36, zg + .6, zg + 1.1, cabglass(), 'b') for x in np.arange(-3.4, 9.8, 2.2)]
    for x in cx: b.tube([(x, ty + 1.0, zg), (x, cy, h + 1.8)], .20, gal, 8); [beam(b, (x + sx * .9, ty + .4, zg - .2), (x + sx * 1.15, ty + .4 + .1, h + .75), .10, .10, st) for sx in (-1, 1)]
    b.tube([(-4.4, ty + .5, th + .6), (cx[0] - .3, cy - .4, h + 1.75)], .16, gal, 8)
    with b.at(cx[2], cy - R_, 0): ladder(b, -1.0, .30, .4, h + .9, M.yellow, .42)
    b.extras.update(kind='large'); return b


def _ribroof(m, q, x0, y0):
    r = m.f(q); a = np.arctan2(q.y - y0, q.x - x0); rr = np.hypot(q.x - x0, q.y - y0); d = np.abs((a / (2 * math.pi) * 24) % 1 - .5) / 24 * 2 * math.pi * rr; k = step(d, .05, .03); c = np.array(r['c'], np.float32); i = np.floor(a / (2 * math.pi) * 24 + .5); r['c'] = sc(c, (.86 + .28 * rand(i, seed=3)) * (1 - .30 * step(np.abs(d - .06), .02, .005))); r['h'] = .04 * k; return r


def shell(name, r, seed, marks=(), color=WHITE, tint=1.0, course=1.2, x0=0.0, drops=(), rust=.5):
    """Welded plates of a round tank (coordinates: metres along the girth, height)."""
    m = paint(name + '_p', color, rust, seed, tint, marks, (), drops, 'f', low=.6, age=.8, grain=.5)
    def f(q): v = m.f(q); a = np.arctan2(q.x - x0, -q.y) * r; e, rr, _, _ = courses(a, q.z, course * 2.6, course, .005, .25, None, seed); w = step(np.abs(e), .03, .004); c = np.array(v['c'], np.float32); v['c'] = sc(c, (.93 + .14 * rr) * (1 - .22 * w)); v['h'] = np.asarray(v['h'], np.float32) + .006 * w; return v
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
    q = b.r; dr = [(x, z, L, ww, .8) for x, z, L, ww in zip(q.uniform(-4, 4, 18), q.choice([6.95, 6.0, 4.8], 18), q.uniform(.6, 2.6, 18), q.uniform(.04, .10, 18))]; m = shell('to_sh', r, 372, [(wv.lin(), 'f', -4.7, 4.7, 5.1, 6.1), (a.lin(), 'f', -3.2, 1.6, 2.2, 3.4), (d.lin(), 'f', 2.15, 3.25, 1.3, 2.4)], drops=dr); st = paint('to_st', '#d8a326', .6, 373, 0, side='u', age=.7); con = S.concrete('to_c', '#a49e92', stain=.9, seed=374); rf = paint('to_rf', '#d8d5ca', .8, 375, 0, side='t', age=.9, grain=.4)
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
    # pipes
    for x, y0, m2 in ((-1.2, .02, M.gal), (1.1, -.05, M.gal)): b.tube([(x, cy - r + .1, .75), (x, y0 - .75, .75), (x + .35, y0 - .95, .75), (5.4, y0 - .95 + (.2 if x > 0 else -.25), .75)], .12, m2, 10); valve(b, x + 1.5, y0 - .95, .75, 1.0); [b.box(xx - .06, xx + .06, y0 - 1.05, y0 - .85, 0, .64, M.steel) for xx in (x + .7, x + 2.6)]
    with b.at(-2.55, cy - math.sqrt(r * r - 2.55 ** 2) - .02, 1.0, rot=-34.5, rx=90): b.lathe([(.40, 0), (.40, .08), (.34, .10), (0, .11)], M.white, 16); [b.lathe([(.022, .10), (.022, .125), (0, .125)], M.steel, 5, .37 * math.cos(t), .37 * math.sin(t), 0) for t in np.arange(12) * math.pi / 6]
    for x, sd in ((-3.2, 3), (2.4, 5), (4.1, 7)): weeds(b, x, .1, 0, 9, .28, sd)
    b.extras.update(kind='large'); return b


def tank_gas():
    """Gas sphere 6.6 m across on braced columns, with stair tower and bridge."""
    b = B('tank_gas', 381); r, zc, cy = 3.3, 5.3, 3.6; a = Art(3.2, 1.1, 60); a.text('LPG 2', 1.6, .54, 1.15, '#b8342a', 'BarlowCondensed-700', spacing=.08); q = b.r; dr = [(x, zc + z, L, w, .7) for x, z, L, w in ((-1.5, .3, 1.6, .06), (.9, .1, 1.8, .05), (2.1, .4, 1.5, .05), (-2.5, .1, 1.2, .05), (0, -.4, 1.2, .04))]
    p_ = paint('tg_p', WHITE, .45, 382, 1.0, [(a.lin(), 'f', -1.6, 1.6, zc - .75, zc + .35)], (), dr, 'f', low=.1, age=.8, grain=.5)
    def f(q): v = p_.f(q); az = np.arctan2(q.x, -(q.y - cy)); el = np.arcsin(np.clip((q.z - zc) / r, -1, 1)); k = np.abs((az / (2 * math.pi) * 12) % 1 - .5) / 12 * 2 * math.pi * r * np.cos(el); e = np.minimum(np.where(np.abs(el) < .95, k, 9), np.minimum(np.abs(np.abs(el) - .95), np.abs(np.abs(el) - .42)) * r); w = step(e, .030, .006); c = np.array(v['c'], np.float32); v['c'] = sc(c, 1 - .22 * w); v['h'] = np.asarray(v['h'], np.float32) + .006 * w; return v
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
    lev = np.linspace(0, H_, 6)
    for k, (za, zb) in enumerate(zip(lev, lev[1:])):
        for i in (0, 1, 3): (xa, ya), (xb, yb) = Pq[i], Pq[(i + 1) % 4]; beam(b, (xa, ya, zb), (xb, yb, zb), .08, .10, st, caps=False)
        xa, xb = (tx + .1, tx + w - .1) if k % 2 == 0 else (tx + w - .1, tx + .1); y = ty + (.35 if k % 2 == 0 else 1.1); n = 7
        for sy in (-.30, .30): beam(b, (xa, y + sy, za), (xb, y + sy, zb), .035, .14, st, caps=False)
        for i in range(n): t = (i + .5) / n; x, z = xa + (xb - xa) * t, za + (zb - za) * t; b.box(x - .11, x + .11, y - .28, y + .28, z - .02, z + .015, M.gal, 'blr')
        b.tube([(xa, y - .30, za + .95), (xb, y - .30, zb + .95)], .018, ye, 5); b.box(tx, tx + w, ty, ty + w, zb - .03, zb, M.gal, 'blr') if k == 4 else None
    b.box(tx + w, -.8, cy - .45, cy + .45, H_ - .06, H_, M.gal); [b.tube([(tx + w, cy - .45, H_ + z), (-.95, cy - .45, H_ + z)], .02, ye, 5) for z in (.55, 1.0)]; [b.tube([(x, cy - .45, H_), (x, cy - .45, H_ + 1.0)], .02, ye, 4) for x in np.linspace(tx + w, -.95, 5)]; beam(b, (tx + w, cy - .4, H_ - .14), (-.9, cy - .4, H_ - .14), .08, .16, st); [b.tube([(tx, ty, H_ + z), (tx + w, ty, H_ + z)], .02, ye, 5) for z in (.55, 1.0)]
    b.tube([(0, cy, .55), (0, cy - .5, .55), (0, cy - r - .9, .55), (3.6, cy - r - .9, .55)], .10, M.gal, 9); b.tube([(0, cy, zc - r + .1), (0, cy, .55)], .10, M.gal, 9); valve(b, 1.3, cy - r - .9, .55, .9); [b.box(x - .05, x + .05, cy - r - 1.0, cy - r - .8, 0, .45, M.steel) for x in (.5, 2.4)]
    for x, sd in ((-2.4, 3), (2.6, 6)): weeds(b, x, .6, 0, 9, .28, sd)
    b.extras.update(kind='large'); return b


PROPS = {'container_20': container_20, 'container_20b': container_20b, 'container_40': container_40, 'container_open': container_open, 'container_ramp': container_ramp, 'quarter_l': quarter_l, 'quarter_r': quarter_r, 'spine_24': spine_24, 'kicker_wood': kicker_wood, 'kicker_steel': kicker_steel,
         'bank_ramp': bank_ramp, 'funbox_8': funbox_8, 'jersey_barrier': jersey_barrier, 'pallet_stack_ramp': pallet_stack_ramp, 'barge_deck_20': barge_deck_20, 'pipe_big': pipe_big, 'flatbed_truck': flatbed_truck, 'wall_ride_12': wall_ride_12,
         'quay_wall_a': quay_wall_a, 'quay_wall_b': quay_wall_b, 'warehouse_a': warehouse_a, 'warehouse_b': warehouse_b,
         'harbour_office': office, 'lighthouse': lighthouse, 'silos': silos, 'tank_oil': tank_oil, 'tank_gas': tank_gas}


def main():
    a = argparse.ArgumentParser(); a.add_argument('names', nargs='*'); a.add_argument('--draft', action='store_true'); a.add_argument('--sheet'); a.add_argument('--parts'); a.add_argument('--tint', default=''); a.add_argument('--out', default=os.path.join(ROOT, 'assets/models/kit_liman.glb')); q = a.parse_args(); look = Look('liman'); done = []


if __name__ == '__main__': main()
