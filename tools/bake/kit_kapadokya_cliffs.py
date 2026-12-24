"""Cliffs of the Cappadocia kit: the painted pigeon houses, fluted rock walls that close the rows, and far off the castle rock and the table mountain."""
import math
import numpy as np
import kit_kapadokya_parts as P
import kit_kapadokya_rock as R
import kit_mardin_parts as MP
import surf as S
from kit_kapadokya_parts import KK, MBK, once
from kit_kapadokya_rain import Land
from kit_kapadokya_rock import Cone, Face, hat
from noise import fbm, rand, step
from surf import C, Mat, mix, sc


def U(f, x): n = len(f.p) // 6; return float(np.interp(x, f.p[n:-n, 0], f.u[n:-n]))
def UL(f, y): n = len(f.p) // 3; g = f.p[:n]; i = int(np.argmin(np.abs(g[:, 1] - y) + 9 * (g[:, 0] > g[:, 0].min() + .02))); return float(f.u[i])


def lime(seed=0): return once(f'plime{seed}', lambda: _lime(seed))
def _lime(seed):
    """White lime on the rock around the pigeon holes, washed off from below."""
    def f(q):
        n = q.fbm(3.5, 5, .62, seed + 2); fn = q.fbm(24, 3, .6, seed + 3); c = sc(np.broadcast_to(C('#f3ebdb'), (q.n, 3)), (.84 + .24 * n) * (.93 + .12 * fn)); w = step(q.fbm(1.4, 6, .64, seed + 4) + .10 * q.edge, .55, .64); st = step(q.fbm((3, 3, .3), 4, .6, seed + 5), .54, .74); c = mix(c, C('#d8b795') * .95, w * .85); c = sc(c, 1 - .20 * st - .22 * step(q.ao, .2, .95)); return dict(c=c, h=.006 * n + .002 * fn - .006 * w, paint=0., rough=.92)
    return Mat(f'plime{seed}', f, avg='#e6d8c2', rough=.92, spec=.08)


def ochre():
    def f(q): n = q.fbm(4, 5, .62, 3); c = sc(mix(C('#a8472c'), C('#bb6a34'), step(n, .35, .65)), .8 + .4 * q.fbm(22, 3, .6, 4)); return dict(c=mix(c, C('#e2cfb0'), step(q.fbm(2.6, 6, .64, 5), .56, .62) * .8), h=.001 * n, paint=0., rough=.92)
    return once('kochre', lambda: Mat('kochre', f, avg='#b0603a', rough=.92, spec=.06))


def loft(b, f, u, z, k, cols=5, rows=3, seed=0, pitch=.46, kind=0, turn=0.0):
    """A pigeon house in the cliff: white face with rows of holes, painted signs between them, perches, a rain edge of rock above. turn < 0: it looks a little towards those who come
    down the lane, so that they see the holes and not the deep cheek of the niche."""
    w = cols * pitch + .50; h = rows * .80 + .55; p = f.panel(u, w, z, z + h, lime(seed), side=k.rock, inset=.10, rise=.55 if kind == 1 else 0.0, turn=turn)
    with p.at(b):
        hs = [q for j in range(rows) for q in P.holes(-cols * pitch / 2, cols * pitch / 2, z + .28 + .80 * j, cols, .20, .28, .34)]; P.backs(b, hs, 0, k.dark, .33); p.holes += hs; r = b.r
        for j in range(rows):
            P.painted(b, -cols * pitch / 2 - .04, cols * pitch / 2 + .04, z + .28 + .80 * j + .33, z + .28 + .80 * j + .33 + .36, 0, seed * 3 + j, rep=1.0); b.box(-cols * pitch / 2 - .06, cols * pitch / 2 + .06, -.055, .02, z + .235 + .80 * j, z + .275 + .80 * j, k.cut, 'b')
            for i in range(cols):
                if r.random() < .42: x = -cols * pitch / 2 + pitch * (i + .5); b.tube([(x + .15, .03, z + .24 + .80 * j), (x + .15, -.17, z + .25 + .80 * j)], .012, k.wood, 4)
                if r.random() < .16: MP.pigeon(b, -cols * pitch / 2 + pitch * (i + .5), -.03, z + .275 + .80 * j, r.uniform(180, 360), 1.0, bool(r.random() < .6))
        x0, x1, z0, z1 = -w / 2 + .10, w / 2 - .10, z + .06, z + h - (.42 if kind else .10); oc = ochre(); [b.face([(a, -.006, c), (d, -.006, c), (d, -.006, e), (a, -.006, e)], oc, None, .5) for a, d, c, e in ((x0, x0 + .11, z0, z1), (x1 - .11, x1, z0, z1), (x0 + .11, x1 - .11, z1 - .11, z1))]
        P.band(b, -w / 2 + .03, z + .03, w - .06, h - .06, 0.0, 0, k.cut, .10, .045, foot=False) if kind == 0 else None
    return p


def wall_land(w, D, h, tops, seed, spots=(), feet=(), d=.085, lobes=.22, batter=.07, time=.75, share=.55, wide=1.35, free=(), **kw):
    """Land of a rock wall that stands free: an upright body h metres high with broad pointed cones on it, tops: (x, y, height, radius, neck, number[, cap]), `wide` times as
    wide as deep, and buttresses at its foot, feet: (x, y, height, radius). The rain cuts flutes into the wall (share: how much of it reaches the wall) and more into the
    cones; spots: (x, y, radius) where rooms are cut and it does less."""
    L = Land(-1.6, w + 1.6, -1.9, D + 1.6, d, seed=seed); L.block(.15, w - .15, .35, D + .8, 0, h, r=1.0, batter=batter, k=.4, lobes=lobes, seed=seed)
    for q in tops: L.cone(*q[:6], z0=h - .5, lobes=.36, curve=1.06, k=.5, cap=q[6] if len(q) > 6 else None, sq=(wide, 1), low=9.0, facet=.9)
    for i, q in enumerate(feet): L.cone(*q, .12, seed + 20 + i, lobes=.30, curve=1.1, k=.45, facet=.9)
    low = lambda x, y, z: share + (1 - share) * step(z, h - .8, h + .8)
    return L.weather(P.LOOK.dir, time, mask=lambda x, y, z: low(x, y, z) * (1 - .7 * np.max([np.exp(-((x - a) ** 2 + (y - c) ** 2) / r ** 2) for a, c, r in spots], 0) if spots else 1), benches=.46, edge=.08, fine=.2, foot=dict(seed=seed, top=.55, free=free), **kw)      # free: (x, y, radius) in front of a door


def wall(b, k, L, plan, seed, n, H, level, depth=2.4): return Face(b, k.rock, plan, seed, .44, r=depth, depth=depth, land=L, H=H, level=level, n=n)


def rubble(b, f, k, seed, X, size=(.14, .32), skip=None):
    """Stones that have come down and dry grass along the foot."""
    r = np.random.default_rng(seed); X = [x for x in X if skip is None or abs(x - skip[0]) > skip[1]]; y = lambda x: f.on(U(f, x), .05)[1]; P.stones(b, [(x, y(x) - .06 - .45 * r.random(), 0, size[0] + size[1] * r.random() ** 2) for x in X[::2]], k.rock, seed + 5); P.tufts(b, [(x, y(x) - .10, .02) for x in X[1::2]], k, .5)


def pigeon_cliff(name='pigeon_cliff'):
    b = MBK(name, 301); w, D = 14.0, 5.0; L = wall_land(w, D, 7.8, [(2.6, 2.95, 12.0, 2.5, .14, 81), (6.7, 3.0, 14.4, 2.9, .13, 82), (11.2, 2.9, 13.0, 2.7, .14, 83)], 81, [(3.15, .4, 1.4), (6.35, .4, 1.3), (10.4, .4, 1.9)], [(1.1, 1.5, 3.4, 1.4), (4.7, 1.2, 2.4, 1.1), (8.3, 1.3, 3.6, 1.2), (13.0, 1.5, 3.2, 1.4)], free=[(6.2, -.2, 1.6)]); k = KK(301, crust=.42, land=L)
    f = wall(b, k, L, [(.1, 3.9), (.1, .50), (4.0, .40), (7.4, .55), (10.6, .40), (w - .1, .50), (w - .1, 3.9)], 81, 3300, 14.2, 6.4)
    loft(b, f, U(f, 3.15), 2.9, k, 4, 3, 1, turn=-24); loft(b, f, U(f, 6.35), 4.2, k, 4, 4, 2, kind=1, turn=-24); loft(b, f, U(f, 10.4), 2.3, k, 6, 3, 3, turn=-20); loft(b, f, U(f, 10.6), 5.7, k, 4, 2, 4, turn=-24); loft(b, f, UL(f, 2.6), 3.2, k, 2, 2, 5, kind=1)
    for x, z, w_, h_, kd in ((4.7, 1.25, .62, .9, 'dark'), (7.9, 2.1, .55, .8, 'dark'), (7.3, 8.9, .5, .7, 'dark')):
        q = f.panel(U(f, x), w_ + .34, z - .2, z + h_ + .3, k.cut, side=k.rock, inset=.05, rise=.4, turn=-14)
        with q.at(b): q.holes.append(P.window(b, -w_ / 2, z, w_, h_, 0, k, kd))
    p = f.panel(U(f, 6.2), 1.7, -.8, 2.5, k.cut, side=k.rock, inset=.10, rise=.7)
    with p.at(b): p.holes.append(P.door(b, -.43, .12, .86, 1.92, 0, k, m=k.sash))
    f.build(-4, f.H); rubble(b, f, k, 3, (1.2, 2.0, 2.9, 3.9, 5.0, 8.6, 9.3, 11.5, 12.2, 13.1), skip=(6.2, 1.1)); b.extras = dict(kind='large', door=6.2, wall=w); return b


def rock_wall_a(name='rock_wall_a'):
    """Long wall of rock with deep channels, three empty rooms high up."""
    b = MBK(name, 302); w, D = 12.0, 4.6; L = wall_land(w, D, 3.8, [(2.3, 2.75, 7.6, 2.3, .13, 91), (4.9, 2.75, 10.6, 2.7, .14, 92), (9.0, 2.75, 9.4, 2.9, .13, 93)], 91, [(3.3, .4, .9), (8.9, .4, .9)], [(1.3, 1.5, 2.8, 1.4), (5.0, 1.2, 3.2, 1.3), (7.4, 1.4, 2.4, 1.2), (10.9, 1.4, 3.0, 1.4)], share=.8, batter=.11, lobes=.34); k = KK(302, crust=.55, land=L); f = wall(b, k, L, [(.1, 3.6), (.1, .50), (4.0, .35), (7.0, .55), (9.0, .40), (w - .1, .50), (w - .1, 3.6)], 91, 2700, 10.6, 3.2, 2.2)
    for x, z, w_, h_ in ((3.3, 2.6, .75, 1.05), (5.3, 5.6, .5, .7), (9.0, 2.5, .85, 1.3)):
        q = f.panel(U(f, x), w_ + .4, z - .22, z + h_ + .3, k.cut, side=k.rock, inset=.05, rise=.5, turn=-18)
        with q.at(b): q.holes.append(P.window(b, -w_ / 2, z, w_, h_, 0, k, 'dark', sill=False, ring=x < 4))
    f.build(-4, f.H); rubble(b, f, k, 4, np.linspace(.9, 11.2, 11), (.16, .42)); b.extras = dict(kind='large', wall=w); return b


def rock_wall_b(name='rock_wall_b'):
    """Lower wall that falls towards the right, a slab of basalt on its shoulder, a store with a board door."""
    b = MBK(name, 303); w, D = 12.0, 4.4; L = wall_land(w, D, 2.9, [(3.2, 2.55, 7.2, 2.6, .66, 97, .70), (7.5, 2.6, 7.4, 2.6, .13, 98), (10.4, 2.6, 5.0, 1.8, .12, 99)], 97, [(7.6, .4, 1.4), (3.0, .4, .8)], [(1.2, 1.4, 2.4, 1.3), (5.2, 1.2, 2.6, 1.2), (9.7, 1.2, 2.2, 1.2)], share=.8, batter=.12, lobes=.32, free=[(7.4, -.2, 1.7)]); k = KK(303, 'old', '#7b4f30', crust=.40, land=L, drip=[(3.2, 2.55, 7.2, 1.0)]); f = wall(b, k, L, [(.1, 3.5), (.1, .50), (3.6, .40), (7.4, .45), (w - .1, .50), (w - .1, 3.5)], 97, 2500, 7.4, 2.5, 2.1)
    p = f.panel(U(f, 7.6), 2.3, -.8, 2.5, k.cut, side=k.rock, inset=.10, rise=.8)
    with p.at(b): p.holes += [P.door(b, -.75, .10, .95, 2.0, 0, k), P.window(b, .48, 1.15, .42, .6, 0, k, 'dark')]; MP.jar(b, .62, -.32, 0, k, .7)
    q = f.panel(U(f, 3.0), 1.2, 2.3, 3.6, k.cut, side=k.rock, inset=.05, rise=.5, turn=-18)
    with q.at(b): q.holes.append(P.window(b, -.32, 2.55, .64, .85, 0, k, 'dark'))
    f.build(-4, f.H); hat(b, 3.2, 2.55, float(L.at('form', 3.2, 2.55)) - .16, 1.40, k.basalt, 25, None, (5, 6), 15); hat(b, 10.2, -.35, .10, .75, k.basalt, 27, None, (12, 8), 60, 'wedge', 110); rubble(b, f, k, 6, np.linspace(.9, 11.2, 11), (.16, .40), (7.6, 1.3)); b.extras = dict(kind='large', wall=w); return b


# ---------------------------------------------------------------------------------------------------- far away
def terrain(b, f, X, Y, mat):
    """Slope of a hill as a height field z = f(x, y)."""
    sid = b._sid(); Z = np.array([[f(x, y) for x in X] for y in Y])
    for j in range(len(Y) - 1):
        for i in range(len(X) - 1): b.face(((X[i], Y[j], Z[j, i]), (X[i + 1], Y[j], Z[j, i + 1]), (X[i + 1], Y[j + 1], Z[j + 1, i + 1]), (X[i], Y[j + 1], Z[j + 1, i])), mat, None, .5, False, sid)


def scaled(m, k, name, extra=None):
    """The same material k times as large, for rock that is only seen from far away. extra(q, r): change the result (q in metres)."""
    def f(q):
        g = object.__new__(S.Q); g.__dict__.update(q.__dict__); g.P = (q.P / k).astype(np.float32); g.x, g.y, g.z = g.P[:, 0], g.P[:, 1], g.P[:, 2]; g.u, g.v = q.u / k, q.v / k; r = m.f(g); r['h'] = r['h'] * k; return extra(q, r) if extra else r
    return Mat(name, f, avg=m.avg, rough=m.rough, spec=m.spec)


class Big:
    """A land seen k times as large (for `true_rock`)."""
    def __init__(s, land, k): s.land, s.k, s.d = land, k, land.d * k
    def pull(s, P): return s.land.pull(P / s.k)
    def at(s, name, x, y): return s.land.at(name, x, y) * (s.k if name in ('g', 'form', 'h') else 1)


def comb(q, r, seed=3):
    """Hundreds of windows, pigeon holes and rooms that have broken open in the castle rock: dark, with a pale worked edge and light on the sill."""
    side = step(np.abs(q.NG[:, 2]), .80, .50); c = r['c']
    for size, w, h, keep, sd, z0 in ((3.3, .66, 1.05, .44, 1, 9), (2.0, .36, .50, .46, 2, 12), (7.0, 1.7, 2.3, .34, 3, 11)):
        g = q.fbm(.05, 2, .5, sd + 5); u = q.u / size + g * 2; v = q.z / size + (q.fbm(.10, 2, .5, sd + 21) - .5) * 1.1; row = np.floor(v); uu = u + rand(row.astype(int), seed=sd); col = np.floor(uu); k = rand((col * 131 + row * 17).astype(int), seed=seed + sd); k2 = rand((col * 57 + row * 29).astype(int), seed=seed + sd + 7)
        x = (uu - col - .5) * size + (k2 - .5) * size * .3; z = (v - row - .45) * size; s_ = .75 + .6 * k2; x, z = x / s_, z / s_; on = (k < keep) & (q.z > z0) & (q.fbm(.05, 3, .5, sd + 9) > .44); wob = (q.fbm(.9, 3, .6, sd + 30) - .5) * (.5 if size > 5 else .16); ar = np.where(z > h * .2, np.hypot(x / (w * .5), (z - h * .2) / (h * .42)), np.abs(x) / (w * .5)) + wob; o = step(ar, 1.08, .82) * step(z, -h * .56, -h * .46) * on * side; rim = step(ar, 2.0, 1.2) * (z > -h * .85) * on * side; sill = step(np.abs(z + h * .56), .22, .08) * step(np.abs(x), w * .7, w * .5) * on * side
        c = mix(c, C('#f0e2ca') * .92, rim * .38); c = mix(c, mix(C('#5a3f2c'), C('#1c120c'), step(z / h, -.5, .1)), o * .95); c = mix(c, C('#f3e4c8'), sill * .55)
    r['c'] = c; return r


def far_wall(seed=0):
    """Small houses of the village: sawn tuff, arched windows with a pale frame, a cornice, here and there a blue or green shutter or a light. uv in metres, v from the top down."""
    pal = np.array([C(x) for x in ('#e6d0ad', '#dcbf98', '#efdec1', '#d3b48f', '#e0c2a8', '#cdb08c')], np.float32); sh = np.array([C(x) for x in ('#4b7ea6', '#5d8a66', '#7a5134', '#8a6a4a')], np.float32)

    def f(q):
        c = pal[np.clip(q.rnd * 6, 0, 5).astype(int)]; n = q.fbm(.6, 4, .6, seed); fn = q.fbm(3.2, 3, .6, seed + 1); c = sc(c, (.74 + .40 * n) * (.86 + .28 * fn)); u, v = q.uv[:, 0], -q.uv[:, 1]; wall = np.abs(q.NG[:, 2]) < .5; w = 1.75; i, j = np.floor(u / w), np.floor((v - .55) / 2.9); x, z = (u / w - i - .5) * w, 1.25 - ((v - .55) - j * 2.9); k = rand((i * 37 + j * 11 + q.rnd * 997).astype(int), seed=5); k2 = rand((i * 17 + j * 71 + q.rnd * 613).astype(int), seed=6); door = (k2 > .86); hh = np.where(door, 1.0, .60)
        ar = np.where(z > .25, np.hypot(x / .34, (z - .25) / .34), np.abs(x) / .34); on = (k < .70) & wall & (v > .55); o = (ar < 1) & (z > -hh) & on; fr = (ar < 1.42) & (z > -hh - .14) & on; leaf = (np.abs(np.abs(x) - .52) < .16) & (np.abs(z + .05) < .52) & on & (k2 < .42); c = np.where(fr[:, None], c * 1.18 + .02, c); c = np.where(leaf[:, None], sh[np.clip(k2 * 9, 0, 3).astype(int)] * .8, c); lit = o & (k < .13); c = np.where(o[:, None], np.where(door[:, None], sh[np.clip(k * 5, 0, 3).astype(int)] * .7, mix(C('#4a3a30'), C('#231a14'), step(z, -.4, .3))), c); em = np.where(lit[:, None], C('#ffc070') * .55, 0).astype(np.float32)
        edge = step(np.abs(v - .20), .16, .10) * wall; c = mix(c, c * 1.25 + .02, edge * .8); c = sc(c, 1 - .38 * step(np.abs(v - .44), .10, .04) * wall); st = step(q.fbm((1.6, 1.6, .15), 3, .6, 8), .55, .75) * wall; c = sc(c, 1 - .22 * st)
        c = np.where((np.abs(q.NG[:, 2]) > .7)[:, None], sc(np.broadcast_to(C('#cbb08e'), (q.n, 3)), .72 + .5 * fn), c); return dict(c=c, h=np.zeros(q.n, np.float32), paint=0., rough=.9, emit=em)
    return Mat('kfar_wall', f, avg='#d9bf9a', rough=.9, spec=.08)


def village(b, m, spots):
    """Houses: (x, y, z, width, depth, height); every second one has an upper room that stands back, with a terrace in front of it."""
    r = np.random.default_rng(5)

    def box(x, y, z, w, d, h, low, rn):
        for p, L in ((((x, y, z - low), (x + w, y, z - low), (x + w, y, z + h), (x, y, z + h)), w), (((x, y + d, z - low), (x, y, z - low), (x, y, z + h), (x, y + d, z + h)), d), (((x + w, y, z - low), (x + w, y + d, z - low), (x + w, y + d, z + h), (x + w, y, z + h)), d)): b.face(p, m, ((0, -h - low), (L, -h - low), (L, 0), (0, 0)), rn)
        b.face(((x, y, z + h), (x + w, y, z + h), (x + w, y + d, z + h), (x, y + d, z + h)), m, ((0, 0), (1, 0), (1, 1), (0, 1)), rn)
    for i, (x, y, z, w, d, h) in enumerate(spots):
        rn = float(r.random()); box(x, y, z, w, d, h, 4, rn)
        if i % 2: a = w * r.uniform(.45, .7); c = r.choice((0, w - a)); box(x + c, y + d * .38, z + h, a, d * .62, r.uniform(2.6, 3.2), 0, rn)


def far_green():
    def f(q): n = q.fbm(.55, 4, .62, 2); c = mix(C('#46592f'), C('#97a35a'), n * 1.2 - .15); return dict(c=sc(c, .62 + .62 * q.fbm(1.6, 3, .6, 3)), h=np.zeros(q.n, np.float32), paint=0., rough=.95)
    return once('fgreen', lambda: Mat('kfar_green', f, avg='#6b7a45', rough=.95, spec=.03))


def castle_rock(name='castle_rock'):
    """The castle of rock: one honeycombed block with a torn top that towers over cones and the village at its foot. Origin: middle of its front, street level."""
    b = MBK(name, 401); K = 3.6; L = Land(-14.2, 14.2, .2, 12.5, .085, floor=-1.0, seed=41)
    for q in ((-6.6, 6.2, 4.3, 6.4, 2.3, .16), (-5.3, 5.0, 4.6, 9.2, 1.7, .09), (-9.6, 9.4, 5.3, 4.2, 1.8, .2), (-12.0, 11.6, 5.9, 2.5, 1.7, .25)): L.block(q[0], q[1], q[2], 12, 0, q[3], r=q[4], batter=q[5], k=.6, lobes=.60, seed=int(q[3] * 10))
    for q in ((-5.1, -3.3, 5.2, 10.4), (-4.2, -2.3, 5.1, 12.0), (-3.1, -1.0, 5.4, 12.5), (-1.7, .3, 5.0, 12.7), (-.2, 1.7, 5.4, 11.6), (1.1, 3.1, 5.1, 12.0), (2.6, 4.1, 5.4, 10.9), (3.6, 5.1, 5.6, 9.6)): L.block(q[0], q[1], q[2], 11, q[3] - 5, 5, r=.26, batter=.09, k=.12, lobes=.45, seed=int(q[3] * 10))      # the torn top: stumps of walls and towers of rock
    O = [(-7.4, 7.2, 8.0, 2.4, .3, 5), (-10.3, 7.3, 5.6, 2.0, .2, 6), (7.4, 7.1, 7.2, 2.4, .3, 7), (10.2, 7.3, 5.0, 2.0, .2, 8)]
    for q in O: L.cone(*q, z0=min(4.0, q[2] - 3.2), lobes=.40, curve=1.0, k=.6, low=6, sq=(1.15, 1))
    N = [(-10.9, 3.3, 3.9, 1.5, .11, 21), (-6.3, 3.0, 4.2, 1.6, .12, 22), (7.6, 3.4, 4.4, 1.6, .12, 23), (11.4, 4.0, 3.4, 1.4, .11, 24)]
    for q in N: L.cone(*q, lobes=.34, curve=1.05, k=.3)
    L.weather(P.LOOK.dir, .75, fine=.40, benches=.36, rough=.34, mask=lambda x, y, z: 1 - .93 * step(z, 6.8, 9.0)); base = R.tuff('kcastle', 41, crust=.55, lichen=.25, tint=0.0, dust=.3, land=L); m = scaled(base, K, 'kcastle_far', comb); m.land = Big(L, K); soil = scaled(R.soil('kcsoil', 3, '#cdb08c', .8), 5.0, 'kcsoil_far'); wall = far_wall(1); gr = far_green()
    with b.at(scale=K):
        f = Face(b, m, [(-13.4, 6.6), (-12.6, 3.4), (-6, 3.2), (0, 2.4), (6, 3.2), (12.6, 3.4), (13.4, 6.6)], 9, .30, r=4.2, depth=4.3, land=L, H=13.4, level=1.5, n=2250, steep=1.6); f.build(-.9, f.H)
        for q in N: c = Cone(b, m, q[0], q[1], float(L.at('form', q[0], q[1])) - .02, neck=q[4], seed=q[5], arc=(-215., 35.), step_=.55, land=L, z0=-.9, n=110); c.build(-.9, c.H); c.tip(.12, 7, .16)
    nz = lambda x, y: float(fbm(np.array([[x, y, 0]], np.float32), .07, 3, .5, 9)[0] - .5) * 5
    ground = lambda x, y: -3.0 + .62 * max(0, y + 1 - 6 * (abs(x) / 45) ** 2) * (1 - .35 * (abs(x) / 45) ** 2) + nz(x, y) - 6 * max(0, abs(x) / 45 - .8) ** 2 * 10 if y > -7 else -16.0
    terrain(b, ground, np.linspace(-50, 50, 17), np.concatenate([[-10, -6], np.linspace(-1, 27, 8)]), soil)      # the slope with the village
    r = np.random.default_rng(12); spots = []; free = lambda x, y, w: all(math.hypot(x - q[0] * K, y - q[1] * K) > q[3] * K * .62 + w * .5 for q in N)
    for y, n in ((2.5, 14), (6.5, 13), (10.5, 12), (14.5, 10), (18.5, 8)):
        for i in range(n):
            x = (i + .5) / n * 82 - 41 + r.uniform(-2.2, 2.2); w = r.uniform(3.8, 7.2); yy = y + 5.5 * (abs(x) / 45) ** 2 + r.uniform(-1, 1); z = ground(x, yy) + .4
            if free(x, yy + 2, w) and float(L.at('form', x / K, (yy + 2.5) / K)) * K < z + 2.5: spots.append((x - w / 2, yy, z, w, r.uniform(4.5, 6.5), r.uniform(3.0, 5.2)))
    village(b, wall, spots)
    for i in range(24): x = r.uniform(-43, 43); t = r.random(); y = 1.0 + 15 * t + 5 * (abs(x) / 45) ** 2; z = ground(x, y); tall = i % 3 == 0; h = r.uniform(5, 9) if tall else r.uniform(2.4, 4.0); w = .85 if tall else h * .55; b.blob(x, y, z + h * .48, w, w, h * .55, gr, i, .3, 5, 4)
    b.extras = dict(kind='far', wall=90.0); return b


def ridge_far(name='ridge_far'):
    """Table mountain: a flat dark lid of basalt, under it pale beds that the rain has cut into folds, a long apron of rubble. Origin: middle of its front."""
    b = MBK(name, 402); K = 7.0; L = Land(-13.2, 13.2, -1.2, 8.0, .075, floor=-1.3, seed=43); gr = far_green()
    L.ridge([(-10.4, 4.9, 2.9, 4.0), (-5.6, 4.3, 3.1, 4.1), (0, 3.9, 3.2, 3.9), (5.8, 4.3, 3.1, 4.1), (10.2, 5.0, 2.7, 4.0)], 1, curve=1.45, lobes=.34, crest=.05, k=.3)
    L.block(-11.0, 10.7, 2.5, 8.6, 2.0, 2.35, r=1.6, batter=.16, k=.2, lobes=.85, seed=3); L.cone(-7.6, 2.0, 2.3, 1.5, .1, 5, lobes=.4, k=.3); L.cone(4.0, 1.7, 2.0, 1.4, .1, 6, lobes=.4, k=.3)
    L.weather(P.LOOK.dir, .8, fine=.4, benches=.14, rough=.16, mask=lambda x, y, z: 1 - .93 * step(z, 3.3, 3.8)); base = R.tuff('kridge', 43, crust=.30, lichen=.1, tint=0.0, dust=0.0, contrast=1.1, land=L)

    def dress(q, r):
        n = q.fbm(.06, 4, .6, 3); z = q.z + (n - .5) * 5; c = r['c']; top = step(z, 26.3, 27.6); c = mix(c, sc(np.broadcast_to(C('#5f534a'), (q.n, 3)), (.55 + .8 * q.fbm((.45, .45, .07), 4, .6, 4))), top * .92); lo = step(z, 12.0, 6.0); g = step(q.fbm(.12, 5, .62, 5), .47, .58); c = mix(c, mix(C('#cfb08c'), C('#8b8e56'), g) * (.70 + .5 * n)[:, None], lo * .85); sc_ = step(q.fbm(.30, 4, .62, 7), .62, .68) * step(z, 26, 20); c = mix(c, C('#6f7a45'), sc_ * .6); r['c'] = c; return r
    m = scaled(base, K, 'kridge_far', dress); m.land = Big(L, K)
    with b.at(scale=K): f = Face(b, m, [(-12.4, 6.6), (-11.6, 1.2), (-6, .4), (0, .0), (6, .4), (11.4, 1.3), (12.2, 6.6)], 9, .52, r=4.6, depth=4.7, land=L, H=4.6, level=1.2, n=1900); f.build(-1.25, f.H)
    b.extras = dict(kind='far', wall=160.0); return b


PROPS = {f.__name__: f for f in (pigeon_cliff, rock_wall_a, rock_wall_b, castle_rock, ridge_far)}
