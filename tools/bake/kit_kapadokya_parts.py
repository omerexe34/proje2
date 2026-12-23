"""What the houses, terraces and cones of the Cappadocia kit have in common: palette of the cut tuff, doors and windows carved into the rock, wooden
balconies, ladders, chimneys, pigeon holes, painted frames, stones and dry grass at the foot. Built on kit_mardin_parts (MP) with other stone."""
import math
import numpy as np
import kit_kapadokya_rock as R
import kit_mardin_parts as MP
import surf as S
from look import Look
from noise import step
from shape import B, arch_pts
from surf import C, Mat, mix, sc

LOOK = Look('kapadokya'); MP.LOOK = LOOK; MP.SUN = LOOK.dir                      # shine of copper and brass in the light of this map
MP.HONEY = ('#e4d1b0', '#dcc5a0', '#ecdcc0', '#d9bb95', '#e0c2a6', '#cfb189', '#e8d3b8', '#d8b595')                      # sawn tuff: straw, sand, pale rose
MP.PALE = ('#efe3cb', '#e7d6b8', '#f3ead7', '#e0ceb0', '#ead9bf', '#dcc6a6')
MP.BLOCK = ('#cdb391', '#bfa17e', '#d8c3a3', '#b59673', '#c9ab88')
MP.OLD = ('#cdb594', '#bfa381', '#d8c3a4', '#b39572', '#c6aa8b', '#a98c6c')
BL = {}
MBK = MP.MB
def nseg(w): return MP.nseg(w)


def once(key, make):
    if key not in BL: BL[key] = make()
    return BL[key]


def dark():
    """The inside of a cave seen from the light: brown at the sill, black above."""
    def f(q): n = q.fbm(3, 3, .6, 1); c = sc(np.broadcast_to(C('#241a13'), (q.n, 3)), .55 + .9 * n); return dict(c=c, h=np.zeros(q.n, np.float32), paint=0., rough=.95)
    return once('dark', lambda: Mat('kdark', f, avg='#1a130e', rough=.95, spec=.05))


def glow(w=1.1, h=1.5, var=0):
    """A carved room by lamplight, painted on the wall behind the opening: lamp on a cord, a niche with a jug, a shelf with copper, cushions on the bench, a curtain at one
    side. w, h: size of that wall in metres, var: arrangement."""
    r = np.random.default_rng(91 + var); sd = 1 if var % 2 else -1; xl, zl = sd * w * r.uniform(.03, .13), h * r.uniform(.70, .78); xn, zn = -sd * w * r.uniform(.15, .22), h * .36; cloth_ = ('#cdb48c', '#a8432c', '#c08f3c', '#7f8f7a')[var % 4]

    def f(q):
        x, z = (q.uv[:, 0] - .5) * w, q.uv[:, 1] * h; n = q.fbm(2.2, 4, .6, 3 + var); fn = q.fbm(12, 4, .6, 5 + var); d = np.hypot(x - xl, (z - zl) * .9); k = 1 / (1 + (d / .40) ** 2); c = sc(mix(C('#b08256'), C('#e2bb86'), n), .75 + .5 * fn)
        nx, nz = np.abs(x - xn), z - zn; arch = (nz > 0) & np.where(nz < .20, nx < .13, (nx / .13) ** 2 + ((nz - .20) / .13) ** 2 < 1); c = mix(c, c * .34, arch); jug = (nz > 0) & (nz < .23) & (nx < .030 + .042 * np.sin(np.clip(nz / .19, 0, 1) * math.pi)); c = mix(c, C('#a0522d'), (arch & jug) * 1.)
        sh = (np.abs(z - h * .60) < .013) & (x * sd > .02) & (x * sd < w * .36); c = mix(c, C('#4a2f1d'), sh * 1.); pl = (np.hypot((x * sd - .06) % .13 - .065, z - h * .60 - .055) < .040) & (x * sd > .06) & (x * sd < w * .34) & (z > h * .60); c = mix(c, C('#c8743a'), pl * 1.)
        lo = z < h * .22; st = ((x * 17 + var) % 1 < .5); c = mix(c, mix(C('#a63a2a'), C('#e0b25a'), st), lo * .9); c = mix(c, c * .35, step(z, h * .05, .0)); fold = .55 + .45 * np.sin(x * 62 + np.sin(z * 5) * .8); cu = x * -sd > w * (.27 + .03 * np.sin(z * 4)); c = mix(c, sc(np.broadcast_to(C(cloth_), (q.n, 3)), .45 + .75 * fold), cu * 1.)
        e = c * (C('#ffb262') * 1.25) * (.10 + 1.55 * k)[:, None]; cord = (np.abs(x - xl) < .006) & (z > zl); e = mix(e, e * .2, cord * 1.); e = mix(e, np.broadcast_to(np.array((1.5, 1.05, .55), np.float32), (q.n, 3)), step(d, .060, .035)); return dict(c=c * .5, h=.003 * n, paint=0., rough=.9, emit=e.astype(np.float32))
    n = f'kglow{int(w * 100)}_{int(h * 100)}_{var}'; return once(n, lambda: Mat(n, f, avg='#c98a4c', rough=.9, spec=.05))


class KK(MP.K):
    """Materials of one house. rose: how pink its rock is; the woodwork colours are blue, green or brown."""
    def __init__(k, seed, tone='honey', door='#3d7aa8', shut=None, sash='#6b4a32', lit=.45, soot=(), drip=(), crust=.45, rock=None, land=None, **kw):
        super().__init__(seed, tone, door, shut, sash, lit=lit, **{'size': .50, 'course': .27, 'age': .45, **kw}); n = f'k{seed}_'; k.rock = rock or R.tuff(n + 'rock', seed, crust=crust, soot=soot, drip=drip, land=land); k.cut = R.tuff(n + 'cut', seed + 3, cut=1.0, crust=0, lichen=0.0, soot=soot); k.dark = dark(); k.basalt = once('basalt', lambda: R.basalt('kbasalt', 3)); k.wood = once('kwood', lambda: S.wood('kwood', '#8a6340', 'u', 0, .6, 4)); k.woodv = once('kwoodv', lambda: S.wood('kwoodv', '#84603f', 'v', 0, .6, 5)); k.pipe = once('kpipe', lambda: S.metal('kpipe', '#6e6a64', .55, 6, gloss=.4)); k.lime = once('klime', lambda: S.plaster('klime', '#f1eadc', .50, 'none', 7, tint=False)); k.straw = once('kstraw', lambda: S.leaf('kstraw', '#a8975a', '#dcc98a', 4, soft=.3))


# ---------------------------------------------------------------------------------------------------- openings
def band(b, x, z, w, h, rise, y, m, t=.11, out=.035, fn=arch_pts, foot=True):
    """Raised band left standing round an arched opening."""
    p = fn(x, x + w, z + h - rise, rise, nseg(w)) if rise else [(x, z + h), (x + w, z + h)]; b.sweep(([(x, z)] if foot else []) + list(p) + ([(x + w, z)] if foot else []), [(0, 0), (.012, out), (t - .015, out), (t, 0)], y, m)


def lunette(b, x, w, zs, rise, y, k, rnd=None):
    """Glass above a door leaf, with rays."""
    p = arch_pts(x, x + w, zs, rise, nseg(w)); c = x + w / 2; b.face([(q[0], y, q[1]) for q in p[::-1]], k.glass, [((q[0] - x) / w, (q[1] - zs) / rise) for q in p[::-1]], b.r.random() if rnd is None else rnd)
    for a in (35, 90, 145): t = math.radians(a); b.tube([(c, y - .012, zs + .02), (c + math.cos(t) * w * .47, y - .012, zs + math.sin(t) * rise * .94)], .013, k.sash, 4)
    b.sweep(p, [(-.045, 0), (-.045, .03), (0, .03)], y, k.sash, ends=False)


def door(b, x, z, w, h, y, k, m=None, rise=None, depth=.32, stepw=.22, ring=True, lit=None, open_=0, nails=True):
    """Arched door cut into the rock: a leaf of boards on two battens, forged ring, glass in the arch, one stone step. → opening"""
    rise = w * .5 if rise is None else rise; zs = z + h - rise; e = y + depth; m = m or k.door; n = max(4, int(round(w / .155)))
    lunette(b, x, w, zs, rise, e - .01, k, lit); b.box(x, x + w, e - .075, e, zs - .05, zs + .03, m, 'blr'); [b.box(a, c, e - .07, e, z, zs - .05, m, 'bu' + ('l' if a == x else 'r')) for a, c in ((x, x + .06), (x + w - .06, x + w))]
    for i in range(n): a = x + .06 + (w - .12) * i / n; q = .008 * b.r.random(); b.box(a + .003, a + (w - .12) / n - .003, e - .035 - q, e, z + .015, zs - .05, m, 'btu')
    for t in (.16, .52, .84): Z = z + (zs - z) * t; b.box(x + .08, x + w - .08, e - .066, e - .036, Z, Z + .09, m, 'b'); [b.box(X - .012, X + .012, e - .076, e - .062, Z + .032, Z + .058, k.iron, 'b') for X in np.linspace(x + .16, x + w - .16, 4 * nails)]
    with b.at(x=x + w * .80, y=e - .085, z=z + (zs - z) * .47): b.tube([(.05 * math.cos(t), -.004, .05 * math.sin(t) - .05) for t in np.linspace(0, TAU, 9)[:-1]], .009, k.iron, 4, closed=True); b.box(-.03, .03, .0, .02, -.03, .05, k.iron, 'b')
    b.quad((x + .02, e + .015, z), (x + w - .02, e + .015, z), (x + w - .02, e + .015, zs), (x + .02, e + .015, zs), k.dark)      # no light through the joints
    if ring: band(b, x, z, w, h, rise, y, k.cut, .12, .04)
    if stepw: b.slab(x - stepw, x + w + stepw, y - .30, y + depth, z - .15, z, k.step, .025)
    return (x, x + w, z, z + h, rise, None, depth)
TAU = 2 * math.pi


def window(b, x, z, w, h, y, k, kind='glass', rise=None, ring=True, sill=True, shut=None, depth=.26, flowers=None, deep=None):
    """Small arched window. kind: 'glass' (sash and panes), 'dark' (open hole of a cave), 'glow' (a lamp burns inside), 'boards' (closed leaf).
    deep: how far back the dark or the lamplight of an open window lies. → opening"""
    rise = w * .5 if rise is None else rise; zs = z + h - rise; e = y + depth; p = arch_pts(x, x + w, zs, rise, nseg(w))
    if kind == 'glass': MP.lights(b, x, x + w, z, zs, e - .05, k, rise, arch_pts, 2, 2)
    elif kind == 'boards': MP.shutter_leaf(b, x, x + w, z, zs, e - .10, shut or k.shut, p)
    else:
        d = deep or (.75 if kind == 'glow' else .55); g = .25; F = [(x - g, y + d, z - .1), (x + w + g, y + d, z - .1), (x + w + g, y + d, z + h + g), (x - g, y + d, z + h + g)]; b.face(F, glow(round(w + 2 * g, 1), round(h + g + .1, 1), int(b.r.integers(4))) if kind == 'glow' else k.dark, ((0, 0), (1, 0), (1, 1), (0, 1)), .5); depth = d
        if kind == 'glow' and w > .55: b.box(x + w / 2 - .02, x + w / 2 + .02, y + .16, y + .20, z, z + h - .03, k.sash, 'btu'); b.box(x, x + w, y + .165, y + .195, zs - .025, zs + .02, k.sash, 'blr')      # frame against the light
    if ring: band(b, x, z, w, h, rise, y, k.cut, .09, .032)
    if sill: b.slab(x - .13, x + w + .13, y - .11, y + .06, z - .085, z, k.smooth, .018, '')
    if shut is not None and kind != 'boards':
        for sd in (-1, 1):
            a = 8 + 16 * b.r.random(); hx = x - .03 if sd < 0 else x + w + .03
            with b.at(x=hx, y=y - .05, rot=(180 + a) if sd < 0 else -a): MP.board_shutter(b, w / 2, z + .02, zs + rise * .45, shut, sd < 0)
    if flowers is not None: box_flowers(b, x + w / 2, y - .17, z, w * .9, k, flowers)
    return (x, x + w, z, z + h, rise, None, depth)


def box_flowers(b, x, y, z, w, k, kind=1):
    """Wooden box with geraniums on a sill."""
    b.bevbox(x - w / 2, x + w / 2, y - .09, y + .09, z, z + .16, k.sash, .01, 'b'); n = max(2, int(w / .26)); [MP.foliage(b, x - w / 2 + w * (i + .5) / n, y, z + .24, .17, k, 16, kind) for i in range(n)]


def holes(x0, x1, z, n, w=.19, h=.26, depth=.30, arch=True):
    """A row of pigeon holes. → openings"""
    d = (x1 - x0) / n; return [(x0 + d * (i + .5) - w / 2, x0 + d * (i + .5) + w / 2, z, z + h, w * .5 if arch else 0, None, depth) for i in range(n)]


def backs(b, hs, y, m, d=.29):
    """Dark ends of open holes that have nothing inside."""
    for h in hs: b.quad((h[0] - .02, y + d, h[2] - .02), (h[1] + .02, y + d, h[2] - .02), (h[1] + .02, y + d, h[3] + .02), (h[0] - .02, y + d, h[3] + .02), m)


# ---------------------------------------------------------------------------------------------------- paint of the pigeon houses
def ornament(seed=0, w=128, h=128, bands=3):
    """White lime with simple ochre and red signs of the villages: zigzag, sun wheels, combs, trees of life. → linear RGBA"""
    r = np.random.default_rng(seed); white, red, ochre, dk = (C(x) for x in ('#f2ead9', '#a8432c', '#c98a34', '#5a3a2c')); im = np.tile(white, (h, w, 1)); Y, X = np.mgrid[0:h, 0:w]; bh = h // bands
    for i in range(bands):
        k = int(r.integers(5)); y0 = i * bh; a, c = (red, ochre) if (i + seed) % 2 else (ochre, red); y = Y - y0 - bh / 2; on = (Y >= y0) & (Y < y0 + bh); p = w / 4; xx = (X % p) - p / 2; q = np.zeros((h, w), bool); q2 = q.copy()
        if k == 0: q = np.abs(np.abs(xx) - (y + bh * .30)) < 3.0; q2 = np.abs(np.abs(xx) - (y + bh * .30) - 9) < 1.8
        elif k == 1: d = np.hypot(xx, y); t = np.arctan2(y, xx); q = (d < bh * .34) & (np.cos(t * 6) > .25) & (d > 3); q2 = np.abs(d - bh * .40) < 1.8
        elif k == 2: q = (np.abs(xx) < 1.8) & (np.abs(y) < bh * .38); q2 = (np.abs((np.abs(xx) * .9 + y) % 9 - 4.5) < 1.5) & (np.abs(xx) < bh * .26) & (np.abs(y) < bh * .36)
        elif k == 3: q = np.abs(np.abs(xx) + np.abs(y) - bh * .32) < 2.6; q2 = (np.abs(xx) + np.abs(y)) < bh * .13
        else: q = (np.abs(y) < bh * .30) & (np.abs((X % 16) - 8) < 2.4) & ((Y // 7) % 2 == 0); q2 = np.abs(np.abs(y) - bh * .38) < 1.6
        im[q & on] = a; im[q2 & on] = c; im[(Y >= y0) & (Y < y0 + 2)] = dk * .6 + ochre * .4
    n = np.random.default_rng(seed + 1).random((h, w, 1)); return np.dstack([im * (.88 + .16 * n), np.ones((h, w))]).astype(np.float32)


def limewash(seed=0): return once(f'orn{seed}', lambda: _orn(seed))
def _orn(seed):
    base = S.printed(f'korn{seed}', ornament(seed), .30, .9, lod=1.0); f0 = base.f

    def f(q): d = f0(q); n = q.fbm(5, 5, .64, 3); w = step(q.fbm(2.2, 5, .62, seed), .56, .66); d['c'] = mix(d['c'], sc(np.broadcast_to(C('#d9bf9c'), (q.n, 3)), .75 + .5 * n), w * .85); d['c'] = sc(d['c'], .86 + .26 * n); return d
    m = Mat(f'korn{seed}', f, avg='#ddc9ac', rough=.92, spec=.08); return m


def painted(b, x0, x1, z0, z1, y, seed=0, rep=None):
    """Patch of white lime with painted signs, 6 mm in front of the wall."""
    n = (x1 - x0) / (rep or (z1 - z0)); b.face([(x0, y - .006, z0), (x1, y - .006, z0), (x1, y - .006, z1), (x0, y - .006, z1)], limewash(seed), ((0, 0), (n, 0), (n, 1), (0, 1)), .5)


# ---------------------------------------------------------------------------------------------------- wood, iron
def balcony(b, x0, x1, z, y, k, out=.95, m=None, h=.92, slats='cross'):
    """Small wooden balcony on beams that stick in the rock."""
    m = m or k.sash; n = max(2, int(round((x1 - x0) / .75)) + 1)
    for i in range(n): x = x0 + .10 + (x1 - x0 - .20) * i / (n - 1); b.box(x - .055, x + .055, y - out - .10, y + .05, z - .20, z - .06, k.wood, 'b'); b.tube([(x, y - out * .86, z - .20), (x, y - .01, z - .78)], .042, k.wood, 5)
    q = max(4, int(round(out / .17))); [b.box(x0 - .04, x1 + .04, y - out + out * i / q + .004, y - out + out * (i + 1) / q - .004, z - .06, z, k.wood, '') for i in range(q)]; P = [(x0, y - .03), (x0, y - out + .03), (x1, y - out + .03), (x1, y - .03)]
    for (a, c), (d, e) in zip(P[:-1], P[1:]):
        L = math.hypot(d - a, e - c); t = math.degrees(math.atan2(e - c, d - a)); u = max(1, int(round(L / .55)))
        with b.at(x=a, y=c, z=z, rot=t):
            b.box(-.02, L + .02, -.035, .035, h - .06, h, m, ''); b.box(0, L, -.02, .02, .08, .13, m, '')
            for i in range(u + 1): b.box(L * i / u - .03, L * i / u + .03, -.03, .03, 0, h - .05, m, 'tu')
            for i in range(u):
                g, s_ = L * i / u + .03, L * (i + 1) / u - .03
                if slats == 'cross': b.tube([(g, 0, .13), (s_, 0, h - .06)], .017, m, 4); b.tube([(g, .012, h - .06), (s_, .012, .13)], .017, m, 4)
                else: [b.box(X - .014, X + .014, -.012, .012, .13, h - .06, m, 'tu') for X in np.linspace(g, s_, 5)[1:-1]]


def ladder(b, p, q, k, w=.42, m=None):
    """Ladder of poles from p to q."""
    p, q = np.array(p, float), np.array(q, float); d = q - p; L = np.linalg.norm(d); d /= L; u = np.cross(d, (0, 0, 1.0)); u = np.cross((0, 0, 1.0), u) if np.linalg.norm(u) < 1e-6 else u; h = np.array([d[0], d[1], 0]); h = h / max(np.linalg.norm(h), 1e-6); u = np.array([-h[1], h[0], 0]); m = m or k.woodv
    for s_ in (-1, 1): b.tube([p + u * s_ * w / 2, q + u * s_ * w * .42], .032, m, 6, caps=True)
    n = int(L / .30); [b.tube([p + d * L * (i + .6) / n - u * w * .56, p + d * L * (i + .6) / n + u * w * .56], .020, m, 5, caps=True) for i in range(n)]


def stovepipe(b, x, y, z, k, out=.42, up=1.3, r=.058):
    """Sheet iron pipe that comes out of the rock, bends upwards and ends in a hat."""
    b.tube([(x, y + .15, z), (x, y - out + .07, z), (x, y - out, z + .07), (x, y - out, z + up)], r, k.pipe, 8); b.lathe([(r * 1.9, 0), (r * 1.9, .012), (.0, .11)], k.pipe, 9, x, y - out, z + up + .07); [b.tube([(x + a, y - out + c, z + up - .02), (x + a * 1.3, y - out + c * 1.3, z + up + .08)], .006, k.pipe, 3) for a, c in ((r, 0), (-r, 0), (0, -r))]; b.tube([(x, y + .20, z + .14), (x, y - out, z + up * .52)], .010, k.iron, 4); b.lathe([(r * 1.7, 0), (r * 1.7, .012), (r, .014)], k.pipe, 9, x, y - out, z + up * .40)


def fairy_chimney(b, x, y, z, k, s=1.0):
    """Stone chimney of the houses: a small tower with holes for the smoke and a pointed cap."""
    b.bevbox(x - .24 * s, x + .24 * s, y - .24 * s, y + .24 * s, z - .4, z + .85 * s, k.wall, .02, 'bu'); b.slab(x - .31 * s, x + .31 * s, y - .31 * s, y + .31 * s, z + .85 * s, z + .95 * s, k.trim, .02, ''); b.box(x - .22 * s, x + .22 * s, y - .22 * s, y + .22 * s, z + .95 * s, z + 1.22 * s, k.smooth, 'bu')
    for rot in (0, -90, 90):
        with b.at(x=x, y=y, rot=rot): [b.face([(u - .06 * s, -.224 * s, z + .98 * s), (u + .06 * s, -.224 * s, z + .98 * s)] + [(a, -.224 * s, c) for a, c in arch_pts(u - .06 * s, u + .06 * s, z + 1.09 * s, .06 * s, 5)[::-1]], k.dark) for u in (-.10 * s, .10 * s)]
    b.slab(x - .30 * s, x + .30 * s, y - .30 * s, y + .30 * s, z + 1.22 * s, z + 1.30 * s, k.trim, .02, ''); z1 = z + 1.30 * s; q = [(x - .26 * s, y - .26 * s), (x + .26 * s, y - .26 * s), (x + .26 * s, y + .26 * s), (x - .26 * s, y + .26 * s)]; [b.face(((*q[i], z1), (*q[(i + 1) % 4], z1), (x, y, z1 + .55 * s)), k.trim) for i in range(4)]


# ---------------------------------------------------------------------------------------------------- at the foot
def stones(b, spots, m, seed=0):
    """Broken pieces of the cliff: (x, y, z, size)."""
    for i, (x, y, z, s_) in enumerate(spots): R.chunk(b, x, y, z + s_ * .22, s_, s_ * .82, s_ * .66, m, seed + i, 10, 37 * i, z - .05)


def tufts(b, spots, k, h=.42, n=9):
    """Dry grass."""
    r = b.r
    with b.moving(wind=lambda p: .0):
        for x, y, z in spots:
            for _ in range(n): a = r.uniform(0, TAU); d = .10 * r.random(); q = h * (.5 + .7 * r.random()); u = np.array([math.cos(a), math.sin(a), 0]); w = np.array([-u[1], u[0], 0]) * .014; p = np.array([x, y, z - .03]) + u * d; t = p + u * q * r.uniform(.2, .7) + (0, 0, q); b.face((p - w, p + w, t), k.straw, ((0, 0), (1, 0), (.5, 1))); b.face((p + w, p - w, t), k.straw, ((0, 0), (1, 0), (.5, 1)))


def canopy(b, k, pts, half, n=130, shoots=(), grapes=5, seed=0, thick=.13, size=.165, hang=(.35, .85)):
    """Vine that lies on the beams of an arbour: one closed body of leaves along the line pts (half: its half width), single leaves that grow out of its rim, shoots that
    hang from it at the sides in `shoots` ('l', 'r' of the line, 'e' = its end) and grapes under it. Nothing hangs free in the air."""
    r = np.random.default_rng(seed); P_ = np.array(pts, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]); at = lambda t: np.array([np.interp(t * L[-1], L, P_[:, i]) for i in range(3)]); nv = max(6, int(L[-1] / .27)); g = np.linspace(0, 1, nv + 1); end = np.clip(np.minimum(g, 1 - g) * L[-1] / .55, .10, 1) ** .55; end[[0, -1]] = .02
    hw = [half * end * (.42 + 1.05 * MP._wave(g * L[-1], .55, r)) for _ in (0, 1)]; hi = thick * end * (.65 + .9 * MP._wave(g * L[-1], .45, r)); lo = thick * .55 * end * (.6 + .8 * MP._wave(g * L[-1], .5, r)); J = r.uniform(-1, 1, (nv + 1, 8))
    def side(t): d = at(min(1, t + .03)) - at(max(0, t - .03)); q = np.cross((0, 0, 1.0), d); return q / (np.linalg.norm(q) + 1e-9)
    def body(t, a, out=0.0, j=None):                                             # a: 0 = right rim, 1/4 = top, 1/2 = left rim, 3/4 = under
        c, s_ = math.cos(TAU * a), math.sin(TAU * a); w = np.interp(t, g, hw[c > 0]) * (1 if j is None else 1 + .13 * J[j, int(a * 8) % 8]); h = np.interp(t, g, hi if s_ > 0 else lo); q = side(t); return at(t) - q * (c * (w + out)) + np.array([0, 0, s_ * (h + out) + .02])
    b.sheet(lambda u, v: tuple(body(v, 1 - u, 0, int(round(v * nv)))), 8, nv, MP.VMASS); down = np.array([0, 0, -1.0]); pick = lambda: MP.VLEAF[int(r.choice(2, p=(.65, .35)))]
    with b.moving(wind=.22):
        for i in range(n):
            t = r.random(); a = r.choice([0, .5]) + r.normal(0, .075) if r.random() < .72 else r.uniform(.04, .46); c = body(t, a, -.015); o = body(t, a, .2) - c; o /= np.linalg.norm(o); s_ = size * (.72 + .6 * r.random()); MP.vine_leaf(b, c, o * .8 + down * r.uniform(.25, .95) + r.normal(0, .25, 3), s_, pick())
        for t0, w_ in shoots:
            t = t0 + r.uniform(-.02, .02); a = {'l': .5, 'r': 0.0, 'e': .75}[w_]; c = body(t, a, -.03); o = side(t) * (1 if w_ == 'l' else -1 if w_ == 'r' else 0); q = r.uniform(*hang); m = max(3, int(q / .105)); X = [c + o * .16 * math.sqrt(i / m) + down * q * (i / m) ** 1.25 + np.array([.03 * math.sin(i * 1.3 + seed), .02 * math.cos(i * 1.7), 0]) for i in range(m + 1)]; b.tube([X[0], X[m // 2], X[-1]], [.009, .007, .004], k.pole, 3)
            for i in range(1, m + 1): e = X[i] if i in (m // 2, m) else X[i] * .5 + (X[0] + (X[m // 2] - X[0]) * i / max(1, m // 2) if i < m // 2 else X[m // 2] + (X[-1] - X[m // 2]) * (i - m // 2) / max(1, m - m // 2)) * .5; z = (1 if i % 2 else -1); MP.vine_leaf(b, e, np.array([.75 * z, -.25 * z, -.55]) + r.normal(0, .18, 3), size * (1.12 - .55 * i / m), pick())
    for i in range(grapes): t = .10 + .82 * (i + r.random()) / max(1, grapes); c = body(t, r.uniform(.62, .88), -.02); s_ = .85 + .35 * r.random(); b.tube([c, c + down * .10], .005, k.pole, 3); MP.bunch(b, c + down * .13, s_, MP.GRAPE[int(r.random() < .4)], r)


def ground_plate(z=-.5, x0=-20, x1=36, y0=-16, y1=20, c='#cbb094'):
    """Pale lane in front of a model: only light and shade come from it."""
    g = B('gr'); g.quad((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), S.flat('gr', c, .9, dirt=0), .5); return g.mesh()


def sign(b, x, y, z, text, k, size=.30, color='#5a3420', name=None):
    """Letters painted on a white board over a door (invented signs only)."""
    w = .17 * size / .30 * len(text) * 1.15 + .3; MP.letters(b, x - w / 2, x + w / 2, z, z + size * 1.45, y, text, k, .62, color, '#efe4cc')
