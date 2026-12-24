"""The lower quarter of Balat and Fener: four small old houses below the street, made to be looked down on from the camera behind the rider. Roofs of single tiles, what lives on them, and the end wall
that looks at him. They stand unturned: x runs with the street, the street lies at y = D, the valley at y = 0 (nobody ever sees that side). They share one picture and are plain solid geometry
(kind 'low'), so the game draws them together. ridge = height of the ridge: city.js hangs them by it.

    python tools/bake/kit_balat.py low_a --draft --sheet folder --out file.glb          (always all four: one picture)
"""
import math
import numpy as np
import backs as BB
import houses as H
import kit_balat as KB
import surf as S
import tileroof as TR
from backs import both, own
from surf import C

D = 8.4                                                                # depth; the street side is y = D
NAMES, SIZE = ('low_a', 'low_d', 'low_e', 'low_g'), (2048, 2048)


# ==================================================================================================== parts
def start(name, seed, wall, trim, age, **kw): b = KB.B(name, seed); b.eco = 2; k = KB.Kit(seed, wall, trim, age, **kw); b.extras = {}; return b, k


def finish(b, w, h):
    b.anim = [(0., 0., 0.)] * len(b.anim); b.extras = dict(kind='low', wall=w, ridge=round(h, 2)); BB.foot(b, 0, w, 0, D, 0); return b      # (nothing moves: one part, one draw call for all of them)


def end(b, y1=D): return b.at(y=y1, rot=-90)                                     # the end wall at x = 0, which looks at the rider: x from the street side (0) to the valley
def street(b, w, y1=D): return b.at(x=w, y=y1, rot=180)                          # the long side at the street: x from the far end (0) to the near one (w)


def gable_x(b, w, ze, a, t, o=.42, sl=.24, sr=.12, y0=0., y1=D, seed=0):
    """Roof whose ridge runs along the street. → height of the ridge, height of the roof over y"""
    ym, T = (y0 + y1) / 2, math.tan(math.radians(a)); zr = ze + ((y1 - y0) / 2 + o) * T; xa, xb = -sl, w + sr
    TR.slope(b, (xb, y1 + o, ze), (xa, y1 + o, ze), (xa, ym, zr), (xb, ym, zr), t, seed=seed); TR.plain(b, (xa, y0 - o, ze), (xb, y0 - o, ze), (xb, ym, zr), (xa, ym, zr), t)
    for x, out, near in ((xa, (-1, 0, 0), True), (xb, (1, 0, 0), False)): TR.rake(b, (x, y1 + o, ze), (x, ym, zr), t, out, seed=seed, row=.46 if near else 1.2); TR.rake(b, (x, y0 - o, ze), (x, ym, zr), t, out, seed=seed + 1, row=.62 if near else 2.4)
    TR.ridge(b, (xa - .03, ym, zr), (xb + .03, ym, zr), t, seed=seed, fall=T); TR.eave(b, (xb, y1 + o, ze), (xa, y1 + o, ze), t, (0, 1, 0), back=o, rafters=False); TR.eave(b, (xa, y0 - o, ze), (xb, y0 - o, ze), t, (0, -1, 0), back=o, rafters=False)
    for y in (y1 - .5, ym + 1.6, ym + .05, ym - 1.8, y0 + .5): z = zr - abs(y - ym) * T; b.box(xa + .03, 0, y - .06, y + .06, z - .25, z - .09, t.board, 'r')          # ends of the purlins under the edge
    return zr, lambda y: zr - abs(y - ym) * T


def gable_y(b, w, ze, a, t, o=.38, y0=-.2, y1=D + .28, seed=0):
    """Roof whose ridge runs down to the street: one slope looks at the rider. → height of the ridge, height of the roof over x"""
    xm, T = w / 2, math.tan(math.radians(a)); zr = ze + (w / 2 + o) * T
    TR.slope(b, (-o, y1, ze), (-o, y0, ze), (xm, y0, zr), (xm, y1, zr), t, seed=seed); TR.plain(b, (w + o, y0, ze), (w + o, y1, ze), (xm, y1, zr), (xm, y0, zr), t)
    for x in (-o, w + o): TR.rake(b, (x, y1, ze), (xm, y1, zr), t, (0, 1, 0), seed=seed + (x > 0), row=.46 if x < 0 else 1.4)
    TR.ridge(b, (xm, y0, zr), (xm, y1 + .03, zr), t, seed=seed, fall=T); TR.eave(b, (-o, y1, ze), (-o, y0, ze), t, (-1, 0, 0), back=o, rafters=False); TR.eave(b, (w + o, y0, ze), (w + o, y1, ze), t, (1, 0, 0), back=o, rafters=False)
    return zr, lambda x: zr - abs(x - xm) * T


def collar(b, x, y, w, d, z, sx, sy, t):
    """Mortar around the foot of a chimney; sx, sy: how the roof rises along x and y at this place."""
    a, c = w / 2 + .10, d / 2 + .10; q = lambda u, v, k: (x + u, y + v, z + u * sx + v * sy + k); P = [q(-a, -c, .09), q(a, -c, .09), q(a, c, .09), q(-a, c, .09)]; I = [q(-w / 2, -d / 2, .20), q(w / 2, -d / 2, .20), q(w / 2, d / 2, .20), q(-w / 2, d / 2, .20)]
    for i in range(4): j = (i + 1) % 4; b.quad(P[i], P[j], I[j], I[i], t.lime)


def dormer(b, x, w, h, y, zf, t, k, slope, seed=0):
    """Little house on the slope that looks at the street: front at y (x … x + w), where the roof is zf high; its left cheek looks at the rider."""
    T = math.tan(math.radians(slope)); a = math.tan(math.radians(24)); zt = zf + h; zr = zt + (w / 2 + .16) * a; xm = x + w / 2; dp = lambda z: (z - zf) / T          # depth at which the roof reaches the height z
    with b.at(x=x + w, y=y, rot=180): hl = [KB.sash_window(b, .16, zf + .20, w - .32, h - .34, 0, k, .08, 0, .07, 'none')]; b.wall(0, w, zf - .2, zt, 0, hl, k.wall, .08, k.sash, top=[(0, zt), (w / 2, zr - .07), (w, zt)])
    b.face([(x, y, zf - .15), (x, y, zt), (x, y - dp(zt), zt)], k.wall, ((0, 0), (0, 1), (1, 1)), flip=True); b.face([(x + w, y, zf - .15), (x + w, y - dp(zt), zt), (x + w, y, zt)], k.plain, flip=True)
    xa, xb = x - .16, x + w + .16; yf = y + .20
    for s in (-1, 1):
        xe = xa if s < 0 else xb; q = [(xe, yf, zt), (xe, y - dp(zt), zt), (xm, y - dp(zr), zr), (xm, yf, zr)]; rows = max(3, int((dp(zt) + .2) / .21)); m = t.tiles
        for i in range(rows):                                                   # rows of tiles across the little roof, each a cap between two pans
            f0, f1, f2 = i / rows, (i + .5) / rows, (i + 1) / rows; L = lambda p, r, f: tuple(np.asarray(p, float) + (np.asarray(r, float) - np.asarray(p, float)) * f); up = lambda p, z: (p[0], p[1], p[2] + z); B0, B1, B2, C0, C1, C2 = L(q[0], q[1], f0), up(L(q[0], q[1], f1), .055), L(q[0], q[1], f2), L(q[3], q[2], f0), up(L(q[3], q[2], f1), .055), L(q[3], q[2], f2); v = float(np.linalg.norm(np.subtract(B0, C0))) / TR.COURSE
            for A, B_, U, V, u0, u1 in ((B0, B1, C1, C0, i + .18, i + .5), (B1, B2, C2, C1, i + .5, i + .82)): b.face((A, B_, U, V), m, ((u0, 0), (u1, 0), (u1, v), (u0, v)), .5, flip=s > 0)
            b.face((B0, B2, B1), t.lime, rnd=.5, flip=s > 0)
        q2 = [(xe, y - .02, zt - .012), (xm, y - .02, zr - .012), (xm, yf, zr - .012), (xe, yf, zt - .012)]; b.face(q2, t.under, rnd=.5, flip=s < 0); b.face([(xe, y - dp(zt), zt - .012), (x if s < 0 else x + w, y - dp(zt), zt + .06), (x if s < 0 else x + w, y, zt + .06), (xe, y, zt - .012)], t.under, rnd=.5, flip=s < 0)          # boards under its overhang
        b.quad(*(((xe, yf, zt - .09), (xm, yf, zr - .09), (xm, yf, zr + .02), (xe, yf, zt + .02))[::-1] if s < 0 else ((xe, yf, zt - .09), (xm, yf, zr - .09), (xm, yf, zr + .02), (xe, yf, zt + .02))[::1]), k.trim)
    TR.ridge(b, (xm, yf + .02, zr), (xm, y - dp(zr) - .05, zr), t, .085, .29, .45, 0, seed)


def attic(b, x, z, w, h, k, flowers=False):
    """Small window that stands on a gable (the triangle of a wall has no openings): deep frame, glass between two sashes, sill."""
    f = .085; [b.box(u, u + f, -.075, 0, z, z + h, k.trim, 'btu') for u in (x - f, x + w)]; b.box(x - f, x + w + f, -.075, 0, z + h, z + h + f, k.trim, 'b'); b.bevbox(x - f - .04, x + w + f + .04, -.13, 0, z - .075, z, k.trim, .02, 'b'); H.pane(b, x, x + w, z, z + h, -.050, k, .04, 2, 2)
    if flowers: KB.flower_box(b, x + .02, x + w - .02, -.15, z, k)


def wash(b, p, q, k, seed, posts=()):
    BB.laundry(b, p, q, k, seed, sag=.10)
    for v, z in posts: b.tube([(v[0], v[1], z), (v[0], v[1], v[2] + .06)], .024, k.zinc, 5)


def parapet(b, w, z, h, floor, m, g, t=.20):
    """Floor of a flat roof and the inner sides and copings of the wall around it."""
    zt = z + h; o = .05; b.quad((t, t, z), (w - t, t, z), (w - t, D - t, z), (t, D - t, z), floor)
    for p, q in (((w - t, t), (t, t)), ((w - t, D - t), (w - t, t)), ((t, D - t), (w - t, D - t)), ((t, t), (t, D - t))): b.quad((*p, z), (*q, z), (*q, zt), (*p, zt), m)
    for x0, x1, y0, y1, sk in ((-o, w + o, -o, t + o, ''), (-o, w + o, D - t - o, D + o, ''), (-o, t + o, t + o, D - t - o, 'fb'), (w - t - o, w + o, t + o, D - t - o, 'fb')): b.box(x0, x1, y0, y1, zt, zt + .07, g, sk)


def chair(b, x, y, z, m, rot=0, s=1.):
    """White plastic chair, as on every terrace."""
    with b.at(x=x, y=y, z=z, rot=rot, scale=s):
        b.box(-.21, .21, -.20, .20, .41, .44, m, ''); [b.tube([(u, v, 0), (u * .9, v * .9, .42)], .016, m, 4) for u in (-.21, .21) for v in (-.20, .20)]
        with b.at(y=.20, z=.44, rx=-12): b.box(-.21, .21, 0, .022, .06, .44, m, '')


def loft(b, x, y, z, k, wood, w=1.7, d=1.0, h=1.25):
    """Pigeon loft of boards and wire; its doves sit on it."""
    dark = k.dark; b.box(x, x + w, y, y + d, z + .30, z + h, wood, 'fu'); b.quad((x, y + .02, z + .30), (x + w, y + .02, z + .30), (x + w, y + .02, z + h), (x, y + .02, z + h), dark); [b.box(u, u + .05, y - .02, y + .03, z + .30, z + h, wood, 'b') for u in (x, x + w * .5, x + w - .05)]; [b.box(x, x + w, y - .02, y + .03, v, v + .05, wood, 'b') for v in (z + .30, z + h - .05, z + .30 + (h - .3) * .5)]
    for i in range(1, 7): u = x + w * i / 7; b.tube([(u, y - .005, z + .32), (u, y - .005, z + h - .04)], .004, k.zinc, 3)
    b.box(x - .04, x + w + .04, y - .30, y, z + .26, z + .30, wood, ''); [b.box(u, u + .07, v, v + .07, z, z + .30, wood, 'tu') for u in (x, x + w - .07) for v in (y, y + d - .07)]; b.box(x - .12, x + w + .12, y - .16, y + d + .1, z + h, z + h + .025, k.rust, '')


def dove(b, x, y, z, rot=0, white=True, s=1.):
    m = S.flat('dove_w', '#f1efe9', .6, dirt=.05) if white else S.flat('dove_g', '#7d8794', .6, vary=.15)
    with b.at(x=x, y=y, z=z, rot=rot, scale=s): b.tube([(-.19, 0, .07), (-.10, 0, .09), (.0, 0, .11), (.07, 0, .14), (.095, 0, .20)], [.012, .040, .055, .046, .026], m, 6, caps=True); b.blob(.105, 0, .225, .026, .022, .023, m, 1, 0, 5, 4)


def vines(b, x0, x1, y0, y1, z, k, seed=0, n=44, sag=.16, m=None):
    """Crown of a vine on a pergola: one lumpy surface with a torn rim, sprays and leaves on it."""
    r = np.random.default_rng(seed); lf, bk = m or (S.leaf('vine_l', '#5c8a34', '#9dbb4f', 7), KB.hedge('vine_b', '#456f2b', '#86a744', 9, .13)); nu, nv = 7, 5; P = {}
    for j in range(nv + 1):
        for i in range(nu + 1): e = i in (0, nu) or j in (0, nv); u, v = i / nu, j / nv; P[i, j] = np.array((x0 + (x1 - x0) * u + r.normal() * (.12 if e else .06), y0 + (y1 - y0) * v + r.normal() * (.12 if e else .06), z + (.10 + .16 * r.random() if not e else -.05 - sag * r.random())))
    sid = b._sid()
    for j in range(nv):
        for i in range(nu):
            if (i in (0, nu - 1) or j in (0, nv - 1)) and r.random() < .16: continue
            q = (P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]); b.face(q[:3], bk, smooth=sid); b.face((q[0], q[2], q[3]), bk, smooth=sid)
    for _ in range(n):
        u, v = r.random(2); p = np.array((x0 + (x1 - x0) * u, y0 + (y1 - y0) * v, z + .22 + .10 * r.random())); a = r.normal(size=3) * .55 + np.array((-.5, .2, .9)); a /= np.linalg.norm(a); t = np.cross(a, r.normal(size=3)); t /= np.linalg.norm(t); s_ = np.cross(a, t); L = .13 + .08 * r.random(); b.face([p, p + t * L * .5 + s_ * L * .42, p + t * L, p + t * L * .5 - s_ * L * .42][::-1], lf, [(.5, 1), (0, .5), (.5, 0), (1, .5)])
    for i in range(10): p = P[int(r.integers(nu + 1)), int(r.choice((0, nv)))] if i % 2 else P[0, int(r.integers(nv + 1))]; KB.tuft(b, p + np.array((0, 0, .03)), (-.6, .1, .8), .20 + .10 * r.random(), bk)


# ==================================================================================================== the four houses
def low_a():
    """Rendered cottage with its ridge along the street: brick chimney, dormer, iron skylight, a patch of new tiles, dish and cat."""
    w, ze, a = 5.6, 4.55, 20.5; b, k = start('low_a', 401, '#ece2d0', '#f2ecdd', .75, wood='#3f6f78', under='brick', peel=1.4); t = TR.Stuff(401, 'old', .7, .20, .60, fresh=((3.35, 5.05, 1.35, 2.75),), soot=((1.35, 3.95, 1.0),)); zr, z = gable_x(b, w, ze, a, t, seed=3); T = math.tan(math.radians(a)); ym = D / 2
    wood = k.door
    with end(b):
        hl = [KB.sash_window(b, x, 3.05, .92, 1.22, 0, k, .18, frame=.10, hood='flat', shutters=wood, open_=o_, flowers=fl) for x, o_, fl in ((1.05, 1., True), (6.15, .8, False))]; attic(b, 3.85, 4.78, .70, .72, k, True)
        b.wall(0, D, 0, ze, 0, hl, k.wall, .18, k.trim, top=[(0, z(D) - .05), (D / 2, zr - .06), (D, z(0) - .05)]); b.box(0, D, -.035, 0, 4.42, 4.54, k.trim, 'b'); KB.pipe(b, .18, 0, ze - .12, .4, k); KB.stove(b, 3.25, 3.45, k, 1.6); KB.meter(b, 5.25, 2.95, k); KB.wires(b, .3, D - .3, 4.30, k, drop=((5.42, 3.5),)); KB.ivy(b, [(8.05, 1.2), (7.85, 2.4, 1.2), (7.75, 3.5, 1.2), (7.9, 4.4, .8)], k, .50, 14)
    with street(b, w): hs = [KB.sash_window(b, x, 3.05, .86, 1.15, 0, k, .16, frame=.09, hood='none') for x in (1.0, 3.5)]; b.wall(0, w, 0, ze, 0, hs, k.wall, .16, k.trim)
    with b.at(x=w, rot=90): b.wall(0, D, 0, ze, 0, [], k.plain, .1, top=[(0, z(0) - .05), (D / 2, zr - .06), (D, z(D) - .05)])
    b.wall(0, w, 0, ze, 0, [], k.plain); TR.gutter(b, (w + .12, D + .42, ze - .02), (-.24, D + .42, ze - .02), t, (0, 1, 0), seed=1)
    cx, cy = 1.30, ym + .72; TR.chimney(b, cx, cy, z(cy) - .4, zr + .80, k.brick2, t, .66, .50, 3, name='chb'); collar(b, cx, cy, .66, .50, z(cy), 0, -T, t); TR.aerial(b, cx + .22, cy, zr + .7, t, 1.7, 20, 4); [b.box(cx - .345, cx + .345, cy - .265, cy + .265, zz, zz + .03, t.iron, 'tu') for zz in (zr + .15,)]
    dormer(b, 3.0, 1.35, .92, ym + 2.25, z(ym + 2.25) - .02, t, k, a, 5); F = TR.frame_of((w, D + .42, ze), (0, D + .42, ze), (w, ym, zr))
    with TR.on_slope(b, (w, D + .42, ze), *F, 4.55, 1.35, .05): TR.skylight(b, .62, .80, t, 26)
    BB.dish(b, .55, ym + .25, zr - .1, k, .40, 60); KB.cat(b, 2.35, ym + .02, zr + .15, KB.fur('fur_o', bib=.1), 205, 'loaf', 1.15); [dove(b, x, ym, zr + .13, r, wh) for x, r, wh in ((3.6, 80, False), (4.2, 60, True))]
    for x in np.arange(.2, 5.4, .33): KB.grass(b, x, x + .25, D + .50, ze - .07, KB.IVY[0], 2, .16) if b.r.random() < .4 else None
    return finish(b, w, zr + .1)


def low_d():
    """House with a flat roof people live on: vine over the table, washing, solar heater, water tank, pigeon loft, a rug that airs on the wall."""
    w, zt = 8.4, 5.05; b, k = start('low_d', 402, '#e9dfcf', '#efe8da', .8, wood='#7c4a34', under='brick', peel=1.2); t = TR.Stuff(402, 'red', .6, .25, .5); hp = .82; top = zt + hp; g = TR.lime('coping_l', '#cfc6b3', 3)
    tile = __import__('kit_side_roofs').decktiles('low_deck', .30, ('#a9654b', '#b37356', '#9f5b43', '#bb8063'), seed=6, moss=.5)
    with end(b):
        hl = [KB.sash_window(b, x, 3.15, .95, 1.25, 0, k, .18, frame=.11, hood='cornice', shutters=k.door, open_=o_) for x, o_ in ((.9, .9), (2.9, .2))] + [KB.sash_window(b, 5.9, 3.15, 1.25, 1.25, 0, k, .18, frame=.11, hood='cornice', cols=3)]; b.wall(0, D, 0, top, 0, hl, k.wall, .18, k.trim); b.cornice(-.02, D + .02, 0, zt - .30, [(0, 0), (.05, .03), (.06, .09), (.12, .14), (.12, .19), (0, .21)], k.trim); KB.pipe(b, 4.55, 0, zt + .02, .4, k); KB.meter(b, 4.95, 3.0, k)
        [H.ac_unit(b, 5.1, 0, 3.85, k) for _ in (0,)]; KB.ivy(b, [(8.1, 1.4), (7.8, 2.9, 1.1), (7.4, 4.2, 1.2), (7.2, 5.3, .8)], k, .55, 15)
        kl = S.printed('low_kilim', KB.kilim(3), .25, .9) if hasattr(KB, 'kilim') and False else S.cloth('low_rug', '#a83a32', '#ead9b4', 'stripe', 11); b.box(1.15, 2.45, -.075, -.045, top - .62, top + .09, kl, 'b')
    with street(b, w): hs = [KB.sash_window(b, x, 3.15, .90, 1.2, 0, k, .16, frame=.09, hood='none') for x in (1.1, 3.6, 6.1)]; b.wall(0, w, 0, top, 0, hs, k.wall, .16, k.trim); b.cornice(-.02, w + .02, 0, zt - .30, [(0, 0), (.05, .03), (.06, .09), (.12, .14), (.12, .19), (0, .21)], k.trim)
    with b.at(x=w, rot=90): b.wall(0, D, 0, top, 0, [], k.plain)
    b.wall(0, w, 0, top, 0, [], k.plain); parapet(b, w, zt, hp, tile, KB.render('low_in', '#e8e1d0', .8, 12, .3, 'brick'), g)
    # stair hut in the far corner, with a door towards the rider
    x0, x1, y0, y1, zh = 5.55, 8.05, 1.2, 4.0, zt + 2.05; hut = KB.render('low_hut', '#e2cfae', .7, 14, .6, 'brick'); b.box(x0, x1, y0, y1, zt, zh, hut, 'lu')
    with b.at(x=x0, y=y1, rot=-90): b.wall(0, y1 - y0, zt, zh, 0, [(.45, 1.35, zt, zt + 1.85)], hut, .10, k.trim); b.box(.45, 1.35, .07, .10, zt, zt + 1.85, S.metal('low_door', '#3f7f86', .5, 3), 'b'); [H.panel(b, .53, 1.27, zt + u, zt + v, .07, S.metal('low_door', '#3f7f86', .5, 3), .025, .014) for u, v in ((.12, .85), (.98, 1.72))]; b.box(1.62, 2.12, -.03, .02, zt + 1.15, zt + 1.55, k.trim, 'b'); b.quad((1.67, -.034, zt + 1.20), (2.07, -.034, zt + 1.20), (2.07, -.034, zt + 1.50), (1.67, -.034, zt + 1.50), k.glass)
    dz = .55; TR.slope(b, (x0 - .22, y1 + .2, zh + .04), (x0 - .22, y0 - .2, zh + .04), (x1 + .15, y0 - .2, zh + .04 + dz), (x1 + .15, y1 + .2, zh + .04 + dz), t, seed=4); [b.face([(x0 - .2, y, zh - .02), (x1 + .13, y, zh - .02), (x1 + .13, y, zh + dz), ], hut, flip=y > 2) for y in (y0, y1)]; b.quad((x1, y0, zh - .02), (x1, y1, zh - .02), (x1, y1, zh + dz + .03), (x1, y0, zh + dz + .03), hut); TR.eave(b, (x0 - .22, y1 + .2, zh + .04), (x0 - .22, y0 - .2, zh + .04), t, (-1, 0, 0), .10, back=.22); [TR.rake(b, (x0 - .22, y, zh + .04), (x1 + .15, y, zh + .04 + dz), t, (0, s, 0), seed=s + 2) for y, s in ((y1 + .2, 1), (y0 - .2, -1))]
    with b.at(x=x1, y=y1, rot=180): b.box(.62, 1.42, -.035, 0, zt + .98, zt + 1.62, k.trim, 'b'); b.quad((.68, -.040, zt + 1.04), (1.36, -.040, zt + 1.04), (1.36, -.040, zt + 1.56), (.68, -.040, zt + 1.56), k.glass); [b.box(u, u + .022, -.055, -.040, zt + 1.04, zt + 1.56, k.trim, 'btu') for u in (.80, .925, 1.05, 1.175)]; b.box(.54, 1.50, -.10, 0, zt + .92, zt + .98, k.trim, 'b'); KB.pipe(b, 2.08, 0, zh - .06, zt, k); KB.patch(b, 1.72, zt + .10, .62, .52, 0, k.brick2, 7) if hasattr(KB, 'patch') else None          # small barred window, rain pipe and a patch of bare brick on the side that looks at the street
    # vine over the table
    px0, px1, py0, py1, zp = .9, 4.1, .9, 4.0, zt + 2.05; ir = k.iron
    for x in (px0, px1): [b.tube([(x, y, zt), (x, y, zp)], .030, ir, 5) for y in (py0, py1)]; b.tube([(x, py0 - .2, zp), (x, py1 + .3, zp)], .024, ir, 4)
    [b.tube([(px0 - .3, y, zp + .03), (px1 + .2, y, zp + .03)], .018, ir, 4) for y in np.linspace(py0 - .1, py1 + .2, 7)]; vines(b, px0 - .1, px1 - .35, py0 - .15, py1 - .55, zp + .06, k, 5); b.tube([(px0 - .05, py0 + .1, zt), (px0 + .06, py0, zt + .9), (px0 - .04, py0 + .08, zp)], [.055, .045, .035], k.bark, 6); b.lathe([(.24, 0), (.30, .34), (.32, .34), (.32, .40), (.27, .40)], k.terra, 10, px0 - .02, py0 + .1, zt)
    b.lathe([(.05, 0), (.04, .66), (.50, .69), (.50, .725), (0, .73)], k.white, 14, 2.45, 3.55, zt); [chair(b, x, y, zt, k.white, r) for x, y, r in ((1.65, 3.7, 110), (2.6, 4.35, 10))]; b.lathe([(.05, 0), (.075, .12), (.03, .16), (0, .17)], k.copper, 8, 2.35, 3.6, zt + .73)
    # washing, heater, tank, loft, pots
    wash(b, (.9, 6.0, zt + 1.75), (5.2, 6.5, zt + 1.75), k, 14, (((.9, 6.0, zt + 1.75), zt), ((5.2, 6.5, zt + 1.75), zt)))
    TR.solar(b, 5.72, 6.15, zt, t, -84, 2, 40)          # (it takes 2.2 x 2.1 m: this is the free corner of the terrace, half a metre inside its wall on every side)
    blue = S.flat('low_blue', '#2f6f9f', .45, vary=.1); b.lathe([(.40, 0), (.42, .05), (.42, .30), (.40, .33), (.42, .36), (.42, .70), (.40, .73), (.42, .76), (.41, .98), (.18, 1.08), (.18, 1.14), (0, 1.15)], blue, 16, 7.55, .72, zt); BB.dish(b, 5.75, 1.45, zh + .1, k, .40, 70)
    loft(b, 4.45, .35, zt, k, S.wood('low_boards', '#8f8a62', 'v', .12, .8, 5)); [dove(b, x, .5 + y, zt + 1.28, r, wh, 1.15) for x, y, r, wh in ((4.8, .1, 200, True), (5.6, .3, 240, False))]
    for i, y in enumerate((.5, 1.1, 4.7, 6.6)): KB.pot(b, .10, y, top + .07, k, s=1.05 + .2 * (i % 2), flower=(None, 1, 3, 2, 0, 1)[i], h=.32) if i % 2 == 0 else KB.pot(b, .42, y, zt, k, S.flat('t_oil', '#c8a02e', .4), 1.3, 'tin', flower=(None, 1, 3, 2, 0, 1)[i], h=.45)
    for x in (2.1, 4.6): KB.pot(b, x, D - .10, top + .07, k, s=1.1, flower=int(x) % 4, h=.34)
    KB.gull(b, 6.9, 2.6, zh + .39, k, 200); KB.cat(b, .10, 6.1, top + .08, KB.fur('fur_k', '#3a3633', '#1f1c1b', bib=.2), 265, 'sit', 1.15); return finish(b, w, zt + 1.75)


def low_e():
    """Old timber house under a hipped roof of brown tiles that has been mended with whatever there was: sheet iron, a tarpaulin with bricks, a stove pipe; gulls on the ridge."""
    w, ze, a, o = 6.4, 4.55, 22.0, .46; b, k = start('low_e', 403, '#8a7156', '#d9cfba', .8, wood='#5b4636', boards=.17, natural=True, bare='#7d6a55'); t = TR.Stuff(403, 'brown', .9, .15, .85, fresh=((5.6, 7.6, .55, 1.6),)); T = math.tan(math.radians(a)); hw = w / 2 + o; zr = ze + hw * T; xm = w / 2; ya, yb = -o + hw, D + o - hw; A, B_, C_, E = (-o, D + o, ze), (-o, -o, ze), (w + o, -o, ze), (w + o, D + o, ze); P, Q = (xm, ya, zr), (xm, yb, zr)
    TR.slope(b, A, B_, P, Q, t, seed=11, sag=.08); TR.slope(b, E, A, Q, Q, t, seed=12); TR.plain(b, C_, E, Q, P, t); TR.plain(b, B_, C_, P, P, t)
    [TR.ridge(b, p, q, t, .10, e_, .22, seed=i, cap=(True, False)) for i, (p, q, e_) in enumerate(((A, Q, .36), (E, Q, .60), (B_, P, .60), (C_, P, 1.4)))]; TR.ridge(b, P, Q, t, .115, .32, T, seed=9)
    TR.eave(b, A, B_, t, (-1, 0, 0), .13, back=o, rafters=False); TR.eave(b, E, A, t, (0, 1, 0), .13, back=o, rafters=False); TR.eave(b, C_, E, t, (1, 0, 0), .13, back=o, rafters=False); TR.eave(b, B_, C_, t, (0, -1, 0), .13, back=o, rafters=False)
    with end(b): hl = [KB.sash_window(b, x, 2.95, .84, 1.30, 0, k, .10, frame=.10, hood='flat', cols=2, rows=3) for x in (.75, 2.15)] + [KB.closed_shutters(b, 4.55, 2.95, .84, 1.30, 0, k, k.door, gap=14), KB.sash_window(b, 6.25, 2.95, .84, 1.30, 0, k, .10, frame=.10, hood='flat', rows=3, flowers=True)]; b.wall(0, D, 0, ze - .06, 0, hl, k.wall, .12, k.trim); [b.box(x, x + .13, -.03, 0, 0, ze - .06, k.trim, 'b') for x in (0, D - .13)]; b.box(0, D, -.045, 0, ze - .24, ze - .10, k.trim, 'b'); KB.wires(b, .3, D - .3, 4.20, k); KB.hang(b, 3.35, 4.45, 3.9, k, 5, wind=False); KB.patch(b, 5.55, 3.2, .55, .7, 0, k.rust, 4)
    with street(b, w): hs = [KB.sash_window(b, x, 2.95, .84, 1.30, 0, k, .10, frame=.10, hood='flat', rows=3) for x in (.9, 2.8, 4.7)]; b.wall(0, w, 0, ze - .06, 0, hs, k.wall, .12, k.trim); b.box(0, w, -.045, 0, ze - .24, ze - .10, k.trim, 'b')
    with b.at(x=w, rot=90): b.wall(0, D, 0, ze - .06, 0, [], k.plain)
    b.wall(0, w, 0, ze - .06, 0, [], k.plain); F = TR.frame_of(A, B_, Q); L = hw / math.cos(math.radians(a))
    with TR.on_slope(b, A, *F, 6.15, .12, .0): TR.patch(b, 1.9, 1.75, t, TR.corrugated('low_corr', '#8f989b', .75, 3), 4, 4, t.caps, .085)
    with TR.on_slope(b, A, *F, 2.15, 1.25, .0): TR.patch(b, 1.75, 1.55, t, TR.sheeting('low_tarp', '#3d7d94', 2), 7, 6, k.brick)
    y, x = 4.7, 1.55; z = ze + (x + o) * T; TR.chimney(b, x, y, z - .3, zr + .62, KB.render('low_ch', '#cbb99b', .95, 21, 0, 'brick'), t, .52, .52, 1, 'cowl', name='chp'); collar(b, x, y, .52, .52, z, T, 0, t); F2 = TR.frame_of(E, A, Q)
    with TR.on_slope(b, E, *F2, 3.2, 1.2, .05): TR.skylight(b, .55, .70, t)
    KB.gull(b, xm, 3.9, zr + .15, k, 165, 1.1); BB.dish(b, .35, 7.6, ze + .28, k, .38, 65); TR.gutter(b, (-o, D + o, ze - .02), (-o, -o, ze - .02), t, (-1, 0, 0), seed=3, sag=.05); TR.gutter(b, (w + o, D + o, ze - .02), (-o, D + o, ze - .02), t, (0, 1, 0), seed=4)
    return finish(b, w, zr + .1)


def low_g():
    """Narrow house with its ridge down to the street, a lower shed of corrugated sheets before it, chimney like a little house, stove pipe, washing under the eaves."""
    w, ze, a, y1 = 4.6, 4.75, 23.0, 6.2; wood = S.wood('low_shed', '#86796a', 'v', .15, .9, 8); b, k = start('low_g', 404, '#e8d9c0', '#eee6d6', .85, wood='#4d6b47', under='brick', peel=1.6); t = TR.Stuff(404, 'ochre', .8, .25, .55, soot=((2.6, 2.3, .9),)); zr, z = gable_y(b, w, ze, a, t, seed=21, y1=y1 + .28); T = math.tan(math.radians(a)); xm = w / 2
    with end(b, y1):
        hl = [KB.sash_window(b, .85, 3.25, .86, 1.15, 0, k, .18, frame=.09, hood='flat', shutters=k.door, open_=.9), KB.sash_window(b, 4.35, 3.25, .86, 1.15, 0, k, .18, frame=.09, hood='flat', shutters=k.door, open_=.3, flowers=True)]; b.wall(0, y1, 0, ze + .1, 0, hl, k.wall, .18, k.trim); KB.stove(b, 3.1, 3.55, k, 1.75); BB.laundry(b, (2.0, -.42, 4.25), (4.0, -.42, 4.25), k, 31, sag=.06); [b.tube([(x, 0, 4.25), (x, -.46, 4.25)], .014, k.iron, 4) for x in (2.0, 4.0)]; KB.meter(b, .2, 3.1, k)
    with street(b, w, y1): attic(b, 1.95, 4.95, .70, .62, k); b.wall(0, w, 3.2, ze, 0, [], k.wall, .14, k.trim, top=[(0, ze + .38 * T - .05), (w / 2, zr - .07), (w, ze + .38 * T - .05)])
    with b.at(x=w, rot=90): b.wall(0, y1, 0, ze + .1, 0, [], k.plain); b.wall(y1, D, 0, 3.80, 0, [], wood, top=[(y1, 4.36), (D, 3.90)])
    b.wall(0, w, 0, ze, 0, [], k.plain, top=[(0, ze + .1), (w / 2, zr - .07), (w, ze + .1)])
    # shed before the gable: sheets on rafters, one of them tarred, stones and a tyre against the wind
    zs, z1 = 4.42, 3.86; Y = D + .30; dy = Y - y1; P = lambda x, f, h=0.: (x, y1 + dy * f, zs + (z1 - zs) * f + h); xa, xb = -.28, w + .20; n = 6
    for i in range(n):
        u, v = xa + (xb - xa) * i / n, xa + (xb - xa) * (i + 1) / n + .05; dh = .02 * (i % 2); m = TR.corrugated('low_corr', '#8f989b', .75, 3) if i not in (2, 3) else TR.corrugated('low_corr2', '#7a8f86', .35, 5); e = .03 * ((i * 5) % 3); f1 = 1 + e; q = (P(v, f1, dh), P(u, f1, dh), P(u, 0, dh), P(v, 0, dh)); L = dy * 1.06; b.face(q, m, ((v, 0), (u, 0), (u, L), (v, L)), .5); b.quad(P(v, f1, dh - .025), P(u, f1, dh - .025), P(u, f1, dh), P(v, f1, dh), t.zinc)
    b.quad(P(xa, 1, -.08), P(xa, 0, -.08), P(xa, 0, .0), P(xa, 1, .0), t.board); b.box(xa, xb, y1 - .01, y1 + .10, zs - .03, zs + .07, t.lime, 'f')
    with end(b): b.wall(0, D - y1, 0, z1 - .04, 0, [], wood, top=[(0, z1 + .06), (D - y1, zs - .06)])
    with street(b, w): b.wall(0, w, 0, z1, 0, [], wood)
    for x, f, r in ((.35, .30, 10), (1.6, .75, 40), (2.9, .35, -20), (4.0, .8, 5)): 
        with b.at(m=np.array(((1, 0, 0, x), (0, 1, 0, P(x, f)[1]), (0, (z1 - zs) / dy, 1, P(x, f)[2] + .02), (0, 0, 0, 1.)))), b.at(rot=r): b.box(-.12, .12, -.06, .06, 0, .09, k.brick, 'u')
    KB.tyre(b, 2.25, P(0, .55)[1], P(0, .55)[2] + .03, k.dark, .30, .06) if hasattr(KB, 'tyre') else None
    # roof things
    cx, cy = 1.25, 2.55; TR.chimney(b, cx, cy, z(cx) - .4, zr + .45, KB.render('low_ch2', '#d8c6a6', .95, 23, 0, 'brick'), t, .62, .62, 0, 'arch', name='chq'); collar(b, cx, cy, .62, .62, z(cx), T, 0, t); TR.aerial(b, xm, 5.6, zr, t, 2.0, 70, -5); dove(b, xm, 4.2, zr + .13, 200, False); dove(b, xm, 4.5, zr + .13, 160, True); BB.dish(b, .1, 5.7, ze + .18, k, .36, 50)
    TR.gutter(b, (-.38, y1 + .28, ze - .02), (-.38, -.2, ze - .02), t, (-1, 0, 0), seed=5, sag=.04)
    return finish(b, w, zr + .1)


# ==================================================================================================== baking
def eyes(h=6.4):
    """The camera behind and above the rider, on the street beside the first row and beside the second one; a few looks back (mirror). (`python tools/bake/kit_balat_low.py` writes the same places into seen.json for the tests.)"""
    r = np.random.default_rng(4); P = [(-x, y, h + dz + 3.4 + .10 * x) for x in (13, 16, 20, 25, 31, 38, 47, 58, 72, 90) for y, dz in ((9.8, 1.4), (11.6, 2.2), (13.4, 1.6), (15.2, 2.8), (16.6, 1.2))] + [(-x, y, h + dz + 3.4 + .10 * x) for x in (14, 20, 28, 40, 56, 80) for y, dz in ((25.5, 7.), (28., 8.2), (30., 7.4))]
    return np.array(P + [(8.4 + x, y, h + 3.6 - .05 * x) for x in (9, 16, 27, 45) for y in (11.5, 14.5)], np.float32)


def weight(d):
    """Room in the picture for what the camera looks at: roofs, things on them, the end wall at x = 0; hardly any for the far sides and for what stands in the ground."""
    c = d.V[d.tri].mean(1); n = d.fn; w = np.array([min(1.4, getattr(m, 'w', 1.0)) for m in d.mats])[d.mat] * np.interp(c[:, 2], (1.4, 2.6, 3.4, 4.4), (.06, .50, .85, 1.0)); w = np.where(n[:, 0] > .75, w * .28, w); w = np.where(n[:, 1] < -.75, w * .22, w); w = np.where((n[:, 1] < -.2) & (n[:, 2] > .5), w * .55, w); w = np.where(n[:, 2] < -.7, w * .2, w); return w


def bake_set(look, draft=False, names=NAMES, size=None):
    """All of them in one picture → baked models."""
    from bake import bake_many
    f = globals(); ms = [f[n]().mesh() for n in names]; print('lower houses', {m.name: len(m.tri) for m in ms}, flush=True); W, H_ = size or SIZE; k = 2 if draft else 1
    r = bake_many(ms, look, W // k, H_ // k, n_sun=6 if draft else 12, n_sky=8 if draft else 28, cams=eyes(), eye=np.array([(-16, 13, 12.)], np.float32), weight=weight, low=1.0, min_vis=0.0, rounded=True, rear=True, gloss=4 if draft else 8)
    for m in r: m.atlas = 'low_houses'
    return r


if __name__ == '__main__':                                             # writes the places of the camera into tools/bake/seen.json, for the tests through, fight and flicker
    import os, re
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'seen.json'); L = [x for x in open(p).read().split('\n') if not re.match(r'"(%s)":' % '|'.join(NAMES), x)]; T = lambda v: format(round(float(v), 1), 'g')
    new = ['"%s":[%s],' % (n, ','.join('[%s]' % ','.join(T(v) for v in e) for e in eyes(globals()[n]().extras['ridge']))) for n in NAMES]; at = next((i for i, x in enumerate(L) if i and re.match(r'"([^"]+)":', x) and re.match(r'"([^"]+)":', x)[1] > 'low_g'), 1); L[at:at] = new; open(p, 'w').write('\n'.join(L))
