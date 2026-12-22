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
import surf as S, lettering as T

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


def field(q, s): return .50 * q.fbm(6, 6, .66, s) + .28 * q.fbm(3.3, 4, .6, s + 1) + .22 * q.fbm(22, 4, .62, s + 5)


def paint(name, color=WHITE, rust=.4, seed=0, tint=1.0, marks=(), dents=(), drops=(), side='f', gloss=.48, age=.5, scr=.5, patch=(), plates=0.0, low=0.5, stain='#8a5a36', dirt='#6b5f50', groove=None, org=0.0):
    """Painted steel that has worked for years: chalky paint, chips and rust on edges, streaks below `drops`, scratches along the wall, dents.
    patch: [(a0, a1, z0, z1, colour or None)] repainted areas · plates: size of welded plates (seams) · low: dirt near the ground ·
    groove: (y of the outer flats, depth) of a corrugated wall, for the grime in the inner flats · org: x of the model part that a = 0 means."""
    base = C(color)

    def f(q):
        s = seed * 31 + 7; a = SIDES[side][1](q) - org if side != 'u' else q.u; wall = 1 - np.abs(q.NG[:, 2]); big = q.fbm(.55, 3, .6, s); mid = q.fbm(3.3, 4, .6, s + 1); fi = q.fbm(60, 2, .5, s + 2); t = field(q, s + 3); st = q.fbm((7, 7, .32), 4, .6, s + 4); h = fi * .0002 + (q.fbm(1.7, 2, .5, s + 9) - .5) * .014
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
        c, h, ru = rusty(q, t - .018 + (q.fbm(.95, 3, .6, s + 13) - .5) * .16 + q.edge * .085 + q.ao * .035 + ground * .055 + step(q.up, .12, .02) * .04 + cut * .05 + dn * .03 + src * .13, c, h, rust, fi)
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
    """Bent sheet along the polyline pts (x, z) from left to right (its upper side), from y0 to y1, t thick."""
    e = edge or m; n = [(-(q[1] - p[1]), q[0] - p[0]) for p, q in zip(pts, pts[1:])]; n = [(a / math.hypot(a, c), c / math.hypot(a, c)) for a, c in n]; low = []; sid = b._sid()
    for i, p in enumerate(pts): u = n[max(0, i - 1)]; v = n[min(i, len(n) - 1)]; k = 1 + u[0] * v[0] + u[1] * v[1]; low.append((p[0] - t * (u[0] + v[0]) / k, p[1] - t * (u[1] + v[1]) / k))
    for i in range(len(pts) - 1):
        (xa, za), (xb, zb) = pts[i], pts[i + 1]; (ua, wa), (ub, wb) = low[i], low[i + 1]; b.face([(xa, y0, za), (xb, y0, zb), (xb, y1, zb), (xa, y1, za)], m, None, .5, False, sid)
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


def tyre(b, x, y, z, R, w, m, rx=90, rot=0, n=16, hub=None, inner=None, tread=True):
    """Tyre with rounded shoulders, axis along its local z (rx=90: rolls along x)."""
    q = inner or R * .56
    with b.at(x, y, z, rot=rot, rx=rx):
        b.lathe([(q, -w * .34), (R * .80, -w * .5), (R * .93, -w * .46), (R, -w * .32), (R, w * .32), (R * .93, w * .46), (R * .80, w * .5), (q, w * .34)], m, n)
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
    def lab(): a = Art(1.8, .9, 160); a.text(text, .45, .45, .26, '#f2efe6', 'BarlowCondensed-700'); a.text(text, 1.35, .45, .26, '#f2efe6', 'BarlowCondensed-700'); return a.lin()
    return paint(name, color, rust, seed, 0, side='u', gloss=.42, age=.7, low=.12)


def drum(b, x, y, z, m, R=.29, H=.88, n=14, lid=None, rot=0, rx=0):
    with b.at(x, y, z, rot=rot, rx=rx):
        b.lathe([(R - .004, 0), (R + .006, .012), (R, .025), (R, .28), (R + .014, .295), (R, .31), (R, .57), (R + .014, .585), (R, .60), (R, H - .03), (R + .008, H - .015), (R + .002, H), (R - .012, H - .004), (R - .014, H - .022)], m, n); b.lathe([(R - .014, H - .022), (0, H - .022)], lid or m, n); b.lathe([(.034, 0), (.034, .012), (0, .012)], M.steel, 6, R * .62, 0, H - .022); b.lathe([(.018, 0), (.018, .010), (0, .010)], M.steel, 6, -R * .66, 0, H - .022)


def sack(b, x, y, z, w, d, h, m, rot=0, seed=0):
    """Filled bag lying flat: a cushion with drooping ends."""
    r = np.random.default_rng(seed); a = r.uniform(0, 6, 3); f = lambda u, v, t: h * .5 * max(0, (1 - abs(2 * u - 1) ** 3.2) * (1 - abs(2 * v - 1) ** 2.6)) ** .5 * (1 + .10 * math.sin(u * 7 + a[0]) * math.sin(v * 6 + a[1]))
    with b.at(x, y, z, rot=rot): b.sheet(lambda u, v: ((u - .5) * w, (v - .5) * d, h * .5 + f(u, v, 1)), 7, 5, m); b.sheet(lambda u, v: ((u - .5) * w, (v - .5) * d, h * .5 - f(u, v, -1)), 7, 4, m) if False else b.box(-w * .46, w * .46, -d * .44, d * .44, .004, h * .52, m, 'tu')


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
def tread(name, color='#8b9094', rust=.8, seed=0, tint=0.0, pitch=.062, polish=1.0):
    """Tread plate: raised lens pattern, polished where the tyres run, rusty at the sides."""
    base = C(color)

    def f(q):
        s = seed * 13 + 1; x, y = (q.x, q.y) if True else (q.u, q.v); i, j = np.floor(x / pitch), np.floor(y / pitch); fx, fy = (x / pitch - i - .5) * pitch, (y / pitch - j - .5) * pitch; sg = np.where((i + j) % 2 == 0, 1.0, -1.0); a = (fx * sg + fy) * .7071; b_ = (fy - fx * sg) * .7071; lens = step((a / .034) ** 2 + (b_ / .0095) ** 2, 1.0, .35) * (np.abs(q.NG[:, 2]) > .3); fi = q.fbm(60, 2, .5, s); mid = q.fbm(3.3, 4, .6, s + 1); big = q.fbm(.7, 3, .6, s + 2); mid_y = np.exp(-(y / .55) ** 2) * polish
        c = sc(mix(base * .72, base * 1.05, step(big, .3, .7)), .86 + .26 * mid); c = mix(c, base * 1.35, lens * (.35 + .4 * mid_y)); streak = q.fbm((.9, 26, 26), 3, .55, s + 6); c = sc(c, 1 - .22 * step(streak, .55, .75)); h = lens * .0025 + fi * .0002; c, h, ru = rusty(q, field(q, s + 3) + q.edge * .05 + .05 - .09 * mid_y - lens * .03, c, h, rust, fi, .8); ty = tyremarks(q, s); c = sc(c, 1 - .45 * ty); return dict(c=c, h=h, paint=tint * (1 - ru), rough=mix(np.full(q.n, .38, np.float32), .95, ru))
    return Mat(name, f, avg=base * .75, rough=.4, spec=.8)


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
    k = Box('crp', C20, 33, 'MARTI', 'marti', 'MRTİ 296631 8', '22G1', 2, .5, graffiti=[(gm, 'f', -2.1, 2.0, .42, 1.62, 2.0)], org=xc)
    with b.at(x=xc): container(b, k, C20)
    top = tread('crp_t', '#8a9095', .45, 5); st = paint('crp_s', '#4f5b63', .9, 34, 0, side='u', age=.7); hz = hazard('crp_h', seed=35); y0, y1 = -1.22, 1.22; xe = pts[-1][0]; plate(b, pts, y0, y1, .012, top, st)
    zt = lambda x: float(np.interp(x, [q[0] for q in pts], [q[1] for q in pts]))
    for y in (y0, y1 - .06, -.03):                                            # stringers under the plate
        for (xa, za), (xb, zb) in zip(pts, pts[1:]):
            h0, h1 = min(.20, za - .004), min(.20, zb - .004)
            if h1 > .01: b.face([(xa, y, za - .012 - h0), (xb, y, zb - .012 - h1), (xb, y, zb - .010), (xa, y, za - .010)], hz if y == y0 else st, None, .5); b.quad((xa, y, za - .012 - h0), (xa, y + .06, za - .012 - h0), (xb, y + .06, zb - .012 - h1), (xb, y, zb - .012 - h1), st) if False else b.quad((xb, y, zb - .012 - h1), (xa, y, za - .012 - h0), (xa, y + .06, za - .012 - h0), (xb, y + .06, zb - .012 - h1), st)
    n = 9
    for i in range(n): x = x0 + 1.5 + (Lr - 1.7) * i / (n - 1); z = zt(x) - .014; b.box(x - .035, x + .035, y0 + .06, y1 - .06, z - .10, z, st, 't')
    cols = [x0 + 2.55, x0 + 3.75, x0 + 4.95, xe - .10]
    for y in (y0 + .05, y1 - .08):
        for i, x in enumerate(cols): z = zt(x) - .20; b.box(x - .045, x + .045, y - .045, y + .045, .012, z, st, 'tu'); b.box(x - .13, x + .13, y - .11, y + .11, 0, .014, st, 'u')
        for i in range(3): xa, xb = cols[i], cols[i + 1]; za, zb = zt(xa) - .30, zt(xb) - .30; beam(b, (xa, y, .16), (xb, y, zb), .055, .055, st); beam(b, (xa, y, za), (xb, y, .16), .055, .045, st) if i else None
        beam(b, (cols[0], y, .16), (cols[-1], y, .16), .05, .05, st)
        for i in (1, 2, 3): x = cols[i]; b.prism([(x - .045, zt(x) - .46), (x - .045, zt(x) - .20 - .02), (x - .30, zt(x - .30) - .20)], y - .006, y + .006, st)
    for x in (cols[1], cols[2]): beam(b, (x, y0 + .05, .3), (x, y1 - .08, zt(x) - .3), .045, .045, st)
    for i in range(6): t = (i + .7) / 6.4; x = x0 + Lr * t; z = zt(x); b.box(x - .16, x + .16, y0 - .004, y0 + .001, z - .19, z - .188, st) if False else None
    rail(b, xe - .0, xe + C20 - .05, 1.17, CH, M.yellow, 1.0, 1.5); a = [(x, 1.17, zt(x) + 1.0) for x in (x0 + 2.2, xe)]; b.tube(a, .022, M.yellow, 6, caps=True); b.tube([(p_[0], p_[1], p_[2] - .5) for p_ in a], .017, M.yellow, 5)
    for x in np.linspace(x0 + 2.2, xe - .02, 4): b.tube([(x, 1.17, zt(x) - .05), (x, 1.17, zt(x) + 1.0)], .022, M.yellow, 5)
    pallet(b, xe - 1.0, -.25, 0, rot=8); pallet(b, xe - 1.02, -.22, .144, rot=3); drum(b, xe - 2.0, .1, 0, drum_mat('l_drum_b', '#2f68a8', .7, 41)); ringof(b, xe - 1.0, -.25, .335, .22, .035, M.rope, 12, 5)
    return ride(b, pts + [(-x0, CH)], 'metal')


def _tag(text, kind):
    """Spray-painted lettering with outline, fill and drips (transparent around)."""
    def f():
        r = np.random.default_rng(len(text)); w = 4.1; a = Art(w, 1.2, 230); im = a.im; k = a.k; x = .28; sizes = []
        for i, ch in enumerate(text): sizes.append((ch, .98 + .10 * math.sin(i * 1.9), .06 * math.sin(i * 2.3), r.uniform(-7, 7)))
        tw = sum(T.width(c, round(z * k), 'BarlowCondensed-800i') if c != ' ' else .2 * k for c, z, _, _ in sizes) / k; q = (w - .5) / tw
        for lay, (grow, col) in enumerate(((.085, '#f4f1e8'), (.052, '#1d2530'), (0, None))):
            x = .25
            for ch, z, dy, rot in sizes:
                if ch == ' ': x += .2 * q; continue
                size = round(z * q * k * .98); cw = T.width(ch, size, 'BarlowCondensed-800i') / k; g = Image.new('RGBA', (int((cw + .8) * k), int(1.5 * k)), (0, 0, 0, 0)); gc = (g.width / 2, g.height / 2)
                if col: T.write(g, ch, gc, size, col, 'BarlowCondensed-800i', stroke=round(grow * k), stroke_color=col)
                else:
                    ms = Image.new('L', g.size, 0); t = Image.new('RGBA', g.size, (0, 0, 0, 0)); T.write(t, ch, gc, size, '#ffffff', 'BarlowCondensed-800i'); ms = t.split()[3]; yy = np.linspace(0, 1, g.height)[:, None]; v = np.clip((yy - .22) / .56, 0, 1); c0, c1, c2 = (np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) for h in ('#ffd23c', '#ff6a3d', '#e02c78')); gr = np.where(v < .5, c0 + (c1 - c0) * v * 2, c1 + (c2 - c1) * (v * 2 - 1)); arr = np.broadcast_to(gr[:, None, :], (g.height, g.width, 3)).astype(np.uint8); g = Image.fromarray(np.dstack([arr, np.asarray(ms)]), 'RGBA')
                g = g.rotate(rot, Image.BICUBIC); px, py = a.p(x + cw / 2, .60 + dy); im.alpha_composite(g, (max(0, int(px - g.width / 2)), max(0, int(py - g.height / 2)))) ; x += cw + .012
        a.d = ImageDraw.Draw(im)
        for _ in range(9): x = r.uniform(.4, w - .4); y = r.uniform(.16, .30); a.line([(x, y), (x, y - r.uniform(.04, .14))], .010, '#1d2530')
        return a.lin()
    return once('tag' + text + kind, f)


PROPS = {'container_20': container_20, 'container_20b': container_20b, 'container_40': container_40, 'container_open': container_open, 'container_ramp': container_ramp}


def main():
    a = argparse.ArgumentParser(); a.add_argument('names', nargs='*'); a.add_argument('--draft', action='store_true'); a.add_argument('--sheet'); a.add_argument('--parts'); a.add_argument('--tint', default=''); a.add_argument('--out', default=os.path.join(ROOT, 'assets/models/kit_liman.glb')); q = a.parse_args(); look = Look('liman'); done = []


if __name__ == '__main__': main()
