"""Goods and furniture of the street kit, second make: fruit boxes with labels one can read, market crates, lettuces, cats, hydrant, letter box, rubbish bags, gas
bottles, cushions; and fine(): the older builders with enough corners in everything that is round. Same axes and outer sizes as kit_street_things.py."""
import math
from contextlib import contextmanager
import numpy as np
from skimage.measure import marching_cubes
import kit_street_autos as A
import kit_street_cars as K
import kit_street_more as X
import kit_street_parts as P
import kit_street_things as T
import surf as S
from kit_crowd_reduce import reduce
from kit_street_parts import C, beam, canvas, mix, offset, rbox, rrect, sc, spline, step, sweep, turn, write
from noise import cells, fbm
from shape import B
TAU = 2 * math.pi


# ---------------------------------------------------------------------------------------------------- the older builders, finer
_tube, _sheet = B.tube, B.sheet


def _turn(b, prof, mat, n=20, a0=0.0, a1=360.0, smooth=True, sharp=False):
    if smooth and not sharp and n >= 7: n = max(n, int(min(34, 8 + 90 * max(p[0] for p in prof)) * min(1.0, (a1 - a0) / 360) + .5))
    turn(b, prof, mat, n, a0, a1, smooth, sharp)


def _tubes(s, pts, r, mat, n=6, caps=False, closed=False): _tube(s, pts, r, mat, max(n, int(min(16, 5 + 170 * float(np.max(r))))) if n >= 5 else n, caps, closed)


def _loft(b, rings, mat, caps=(True, True), uv=None): P_loft(b, P.spline(np.array(rings, float), 3) if len(rings) > 2 else rings, mat, caps, uv)


P_loft, P_ring = P.loft, P.ring
def _ring(x, y, z, w, h, p=2.4, n=12): return P_ring(x, y, z, w, h, p, n * 2)
def _wheel(b, x, z, r, s, rim, n=26, spokes=18, w=0.034): return T_wheel(b, x, z, r, s, rim, 40, spokes, w)
def _spoked(b, x, y, z, r, s, rim=None, tyre_=None, n=24, spokes=14, w=0.045, hub=None, flat=False): return T_spoked(b, x, y, z, r, s, rim, tyre_, 40, spokes, w, hub, flat)
T_wheel, T_spoked = T.bike_wheel, T.spoked
def _scroll(b, path, r0, r1, m, turns=1.25, side=1, ax=(1, 0), rad=0.09, n=11, nn=4): T_scroll(b, path, r0, r1, m, turns, side, ax, rad, 9, 3)
def _simit(b, x, y, z, s, m, tilt=0.0, rot=0.0, R=0.062, r=0.0165, n=8):
    with b.at(x=x, y=y, z=z, rot=rot, rx=tilt): _tube(b, [(R * math.cos(a), R * math.sin(a), 0.004 * math.sin(a * 5)) for a in np.arange(n) * TAU / n], r, m, 3, closed=True)
T_scroll, T_simit = T.scroll, T.simit_ring


def cushion(b, x, y, z, w, d, h, m, n=5):
    """Stuffed cushion: full in the middle, thin seams, corners drawn out into tips."""
    def f(u, v, k): a, c = 2 * u - 1, 2 * v - 1; e = (max(0., 1 - abs(a) ** 2.4) * max(0., 1 - abs(c) ** 2.4)) ** .50; q = 1 - .045 * (1 - a * a) * abs(c) ** 6; o = 1 - .045 * (1 - c * c) * abs(a) ** 6; return (x + w / 2 * a * o, y + d / 2 * c * q, z + h * .46 + k * h * .54 * e - .006 * k * math.exp(-(a * a + c * c) * 14))
    n = max(n, 9); _sheet(b, lambda u, v: f(u, v, 1), n, n, m); _sheet(b, lambda u, v: f(u, 1 - v, -.8), n, 3, m)


@contextmanager
def fine():
    """Builders called in here: turned parts, bars, wheels and lofts get as many corners as their size asks for."""
    swap = [(turn, _turn), (P_loft, _loft), (P_ring, _ring), (T_wheel, _wheel), (T_spoked, _spoked), (T_scroll, _scroll), (T_simit, _simit), (T.cushion, cushion), (T.cat, cat)]; keep = []
    for mod in (A, X, T, P):
        for n, v in list(vars(mod).items()):
            for o, q in swap:
                if v is o: keep.append((mod, n, v)); setattr(mod, n, q)
    B.tube = _tubes
    try: yield
    finally:
        B.tube = _tube
        for mod, n, v in keep: setattr(mod, n, v)


def finer(f, cars=False):
    def g(*a, **q):
        with fine():
            if not cars: return f(*a, **q)
            with K.pressed(): return f(*a, **q)
    g.__name__ = f.__name__; g.__doc__ = f.__doc__; return g


def wrap(b, outline, levels, mat, rnd=None, top=None):
    """A wall around a closed outline (counter-clockwise from above). levels: (outwards, height[, material]) from below to above. uv: metres around, 0 at the middle of the first edge
    that faces the street; metres up along the wall. top: material of a lid."""
    O = np.asarray(outline, float); n = len(O); i0 = min(range(n), key=lambda i: (round(O[i, 1] + O[(i + 1) % n, 1], 4), -np.linalg.norm(O[(i + 1) % n] - O[i]))); O = np.roll(O, -i0, 0); e = np.linalg.norm(np.roll(O, -1, 0) - O, axis=1); s = np.concatenate([[0], np.cumsum(e)]) - e[0] / 2; rows = [np.column_stack([offset(O, l[0]) if abs(l[0]) > 1e-9 else O, np.full(n, l[1])]) for l in levels]; sid = b._sid(); ln = levels[0][1]; rn = float(b.r.random()) if rnd is None else rnd
    for j in range(len(rows) - 1):
        d = math.hypot(levels[j + 1][0] - levels[j][0], levels[j + 1][1] - levels[j][1]); ma = levels[j + 1][2] if len(levels[j + 1]) > 2 else mat
        for i in range(n): k = (i + 1) % n; b.face((rows[j][i], rows[j][k], rows[j + 1][k], rows[j + 1][i]), ma, ((s[i], ln), (s[i + 1], ln), (s[i + 1], ln + d), (s[i], ln + d)), rn, False, sid)
        ln += d
    if top is not None: b.face(rows[-1], top, [(p[0], p[1]) for p in rows[-1]], rn, False, sid)


# ---------------------------------------------------------------------------------------------------- fruit
# few corners, set regularly (eight around): rounder than a fine fruit with corners taken out
SHAPE = dict(orange=[(0, -.95), (.64, -.79), (1.01, -.26), (1.0, .24), (.63, .78), (0, .93)], tomato=[(0, -.80), (.66, -.70), (1.04, -.18), (1.0, .26), (.58, .67), (0, .55)], lemon=[(0, -1.28), (.24, -1.04), (.78, -.55), (.97, .06), (.66, .74), (.22, 1.05), (0, 1.19)])
LONG = {k: sum(math.hypot(b_[0] - a_[0], b_[1] - a_[1]) for a_, b_ in zip(v[:-1], v[1:])) for k, v in SHAPE.items()}


def peel(name, a, b_, kind='orange'):
    """Skin of a piece of fruit(): uv = (turns, distance along the profile in radii)."""
    A_, B_ = C(a), C(b_); L = LONG[kind]

    def f(q):
        u, d = q.uv[:, 0], L - q.uv[:, 1]; r2 = (q.rnd * 7.31) % 1; c = mix(A_, B_, .15 + .7 * q.rnd); n = q.fbm(26, 3, .6, 1); c = sc(c, (.90 + .20 * r2) * (.93 + .14 * n)); h = n * .0006; ro = np.full(q.n, .34, np.float32)
        if kind == 'tomato':
            star = .20 + .50 * np.abs(np.cos(math.pi * 2.5 * u)) ** 3.5; k = step(d, star, star - .05); c = mix(c, C('#d8622a'), step(d, .95, .2) * .30); c = mix(c, sc(np.broadcast_to(C('#3f6b22'), (q.n, 3)), .75 + .5 * n), k); c = mix(c, C('#2b3a16'), step(d, .10, .06)); h = h + .0016 * k; ro = np.where(k > .5, .7, .16)
        else:
            f1, *_ = cells(q.P, .0052, .8, 3); po = step(f1, .0020, .0008); c = sc(c, 1 - .10 * po); h = h - .00035 * po; e = np.minimum(d, L - d if kind == 'lemon' else 9.0); c = mix(c, C('#7d8a34' if kind == 'orange' else '#a8b43a'), step(e, .22, .08) * .55); c = mix(c, C('#5a5a2a'), step(d, .09, .05)); ro = np.full(q.n, .36 if kind == 'orange' else .30, np.float32)
        return dict(c=sc(c, 1 - .42 * step(q.ao, .2, .95)), h=h, paint=0.0, rough=ro)
    m = S.Mat(name, f, avg=(A_ + B_) * .45, rough=.3, spec=.30 if kind == 'orange' else .42, coat=.06 if kind == 'tomato' else 0.0); m.firm = 3.0; return m


PEEL = dict(orange=('#dc6602', '#ee860c'), tomato=('#a50d05', '#c2220c'), lemon=('#e8bf18', '#f4d83e'))
def skins(kind): return peel('peel_' + kind, *PEEL[kind], kind)


def piece(b, kind, x, y, z, r, m, tilt=25, n=8):
    q = b.r.uniform; lie = kind == 'lemon'; th, a = (q(62, 104), q(0, 360)) if lie else (abs(q(-tilt, tilt)) * 1.4, q(0, 360))
    with b.at(x=x, y=y, z=z, rot=a), b.at(ry=th, scale=r * q(.93, 1.07)): turn(b, SHAPE[kind], m, n)


def pile(b, kind, x0, x1, y0, y1, z, r, m=None, second=.62, n=8):
    """Fruit poured into a box: a packed layer that ends at height z, and a loose heap on it."""
    m = m or skins(kind); q = b.r.uniform; w, d = x1 - x0, y1 - y0; ny = max(2, int((d - .2 * r) / (r * 1.74))); nx = max(2, int((w + .3 * r) / (r * 2.03)))
    for j in range(ny):
        for i in range(nx - (j % 2)): x = x0 + r + (w - 2 * r) * (i + .5 * (j % 2)) / max(1, nx - 1); y = y0 + r + (d - 2 * r) * j / max(1, ny - 1); piece(b, kind, x + q(-.10, .10) * r, y + q(-.10, .10) * r, z - r * .55 + q(-.10, .12) * r, r, m, 40, n)
    for j in range(ny - 1):
        for i in range(nx - 1):
            x = x0 + r + (w - 2 * r) * (i + .5 + .5 * (j % 2) * (.6 if i < nx - 2 else -.6)) / max(1, nx - 1); y = y0 + r + (d - 2 * r) * (j + .5) / max(1, ny - 1); u, v = (x - x0) / w * 2 - 1, (y - y0) / d * 2 - 1
            if u * u * .9 + v * v * .8 < second * q(.7, 1.25): piece(b, kind, x + q(-.15, .15) * r, y + q(-.15, .15) * r, z + r * .82 + q(-.08, .12) * r, r, m, 60, n)


def label(kind, text, col, fg='#fdf5df'):
    """Paper label of a fruit box, printed in two colours."""
    im = canvas(960, 420, col); d = T.P_draw(im); d.rectangle([14, 14, 945, 405], outline='#f3e2b4', width=8); d.ellipse([46, 50, 366, 370], fill='#f7ebca'); f = C(PEEL[kind][0]); a = PEEL[kind]
    if kind == 'lemon': d.ellipse([86, 130, 326, 290], fill=a[0]); d.polygon([(70, 210), (104, 178), (104, 242)], fill=a[0]); d.polygon([(342, 210), (308, 178), (308, 242)], fill=a[0]); d.arc([110, 146, 300, 270], 190, 280, fill=a[1], width=12)
    else: d.ellipse([92, 106, 320, 328], fill=a[0]); d.arc([116, 128, 292, 304], 185, 275, fill=a[1] if kind == 'orange' else '#f0785a', width=14)
    if kind == 'tomato': [d.polygon([(206, 122), (206 + 74 * math.cos(t), 122 + 40 * math.sin(t)), (206 + 26 * math.cos(t + .5), 122 + 18 * math.sin(t + .5))], fill='#3f7a26') for t in np.arange(0, TAU, TAU / 6)]
    else: d.polygon([(206, 112), (246, 66), (316, 62), (276, 108)], fill='#3f7a26'); d.line([(206, 112), (296, 72)], fill='#2c5a1a', width=5)
    del f; write(im, text, (654, 138), 176, fg, 'BarlowCondensed-700', spacing=4, max_width=520); d.line([(404, 236), (904, 236)], fill='#f3e2b4', width=6); write(im, 'BİRİNCİ KALİTE', (654, 290), 78, '#f3e2b4', 'BarlowCondensed-700', spacing=5, max_width=500); write(im, 'NET 10 KG', (654, 360), 54, '#f3e2b4', 'BarlowCondensed-600', spacing=6); m = P.printed('label2_' + kind, im, .10, .55); m.dens = 2.3; return m


def crate(b, x0, x1, y0, y1, z, h, m, lab=None, gaps=3, t=.009):
    """Fruit box of thin sawn boards: corner posts inside, boards with gaps, staples, a paper label."""
    hh = (h - .012 * (gaps - 1)) / gaps
    for i in range(gaps):
        z0 = z + i * (hh + .012) + float(b.r.uniform(-.0015, .0015)); z1 = z0 + hh; e = float(b.r.uniform(-.004, .004))
        for y, s in ((y0, -1), (y1, 1)): b.box(x0 + e - .004, x1 + e + .004, *((y, y + t) if s < 0 else (y - t, y)), z0, z1, m)
        for x, s in ((x0, -1), (x1, 1)): b.box(*((x, x + t) if s < 0 else (x - t, x)), y0 + t, y1 - t, z0, z1, m, 'fb')
    for x in (x0 + t, x1 - t - .024):
        for y in (y0 + t, y1 - t - .024): rbox(b, x, x + .024, y, y + .024, z, z + h + .024, m, .002, 'u', 'z')
    n = 5; w = (y1 - y0 - .02) / n; [b.box(x0 + .002, x1 - .002, y0 + .01 + w * i + .003, y0 + .01 + w * (i + 1) - .003, z + .001, z + .009, m) for i in range(n)]
    if lab:
        a, c = (x1 - x0) * .27, h * .37; x, zc = (x0 + x1) / 2 + .008, z + h * .5; b.quad((x - a, y0 - .0022, zc - c), (x + a, y0 - .0022, zc - c), (x + a, y0 - .0022, zc + c), (x - a, y0 - .0022, zc + c), lab, .5); c2 = min(c, (y1 - y0) * .42 / 2.29 * 1.0); ym = (y0 + y1) / 2; a2 = c2 * 2.29; b.quad((x0 - .0022, ym + a2, zc - c2), (x0 - .0022, ym - a2, zc - c2), (x0 - .0022, ym - a2, zc + c2), (x0 - .0022, ym + a2, zc + c2), lab, .4)


def fruit_box(kind, name, seed, r, text, col, leaves):
    b = B(name, seed); wd = P.timber('cratewood2', '#c9a26c', .22, 3, knots=.5, rough=.75); wd.dens = 1.25
    with b.at(rot=float(b.r.uniform(-6, 6))):
        crate(b, -.27, .27, -.18, .18, 0, .20, wd, label(kind, text, col)); pile(b, kind, -.255, .255, -.166, .166, .188, r); lf = S.leaf('fruitleaf2', '#24481a', '#47702a')
        for i in range(leaves): T.leaf_(b, (b.r.uniform(-.2, .2), b.r.uniform(-.12, .06), .235 + b.r.uniform(0, .02)), (b.r.uniform(-1, 1), b.r.uniform(-1, .2), .05), .072, .034, lf)
    b.extras = dict(kind='prop'); return b


def crate_orange(name='crate_orange', seed=41): return fruit_box('orange', name, seed, .041, 'PORTAKAL', '#1f5a3c', 0)
def crate_tomato(name='crate_tomato', seed=42): return fruit_box('tomato', name, seed, .041, 'DOMATES', '#9c1c18', 0)
def crate_lemon(name='crate_lemon', seed=43): return fruit_box('lemon', name, seed, .038, 'LİMON', '#174f78', 0)


# ---------------------------------------------------------------------------------------------------- market
def lattice(name, color, h):
    """Side of a plastic market crate: rows of upright slots between ribs, a solid band above; dark behind the slots. uv from wrap()."""
    base = C(color)

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1] - np.floor(q.uv[:, 1] / 10) * 10; n = q.fbm(5, 4, .6, 3); fi = q.fbm(80, 2, .5, 4); w = .020; a = (u / w) % 1 - .5; rows = ((v - .022) / ((h - .085) / 2)); fr = rows % 1; on = (rows > 0) & (rows < 2); lz = np.abs(fr - .5) * (h - .085) / 2; e = np.hypot(np.abs(a) * w, np.maximum(lz - ((h - .085) / 4 - .012), 0)); hole = on * step(e, .0066, .0054); rib = step(np.abs((u / .10) % 1 - .5), .455, .475); hole = hole * (1 - rib)
        c = sc(np.broadcast_to(base, (q.n, 3)), (.86 + .24 * n) * (.97 + .06 * fi)); d = np.clip(step(n + .3 * step(v, .10, .0), .55, .95), 0, 1) * .45; c = mix(c, C('#8d7c66'), d); c = mix(c, c * 1.35 + .012, q.edge * .45); c = mix(c, C('#0d0c0b'), hole * .93); return dict(c=sc(c, 1 - .5 * step(q.ao, .2, .95)), h=-.004 * hole + .003 * rib * on, paint=0.0, rough=np.clip(.36 + .3 * d + .6 * hole, 0, .97))
    return S.Mat(name, f, avg=base * .8, rough=.36, spec=.5)


def tub(b, x0, x1, y0, y1, z, h, color, name, fill=.045):
    """Plastic market crate with round corners, a thick rolled rim and grips."""
    m = lattice('tub2_' + name, color, h); pl = P.plain('tubrim_' + name, color, .36, .5, vary=.12, dirt=.35); O = rrect(x0, x1, y0, y1, .028, 3); wrap(b, O, [(-.014, z), (-.010, z + .012), (-.002, z + h - .045), (.003, z + h - .040, pl), (.016, z + h - .034, pl), (.018, z + h - .006, pl), (.014, z + h, pl), (-.004, z + h, pl), (-.008, z + h - .006, pl), (-.012, z + h - fill - .02, pl)], m, .5); dk = P.plain('tub_deep', '#1a1512', .95, .1); b.face([(p[0], p[1], z + h - fill - .02) for p in offset(O, -.012)], dk)
    for x, s in ((x0, -1), (x1, 1)): xx = x + s * .0185; q = rrect(-.045, .045, z + h - .031, z + h - .012, .009, 3); P_ = [(xx, (y0 + y1) / 2 + (-s) * p[0] * -1, p[1]) for p in q]; b.face(P_ if s > 0 else P_[::-1], dk)
    b.face([(p[0], p[1], z + .002) for p in offset(O, -.014)][::-1], dk)


def greens(name='lettuce', a='#5f8f28', b_='#b7d06a'):
    """Curly leaves: light ribs and a pale heart, dark frills."""
    A_, B_ = C(a), C(b_)

    def f(q): u, v = q.uv[:, 0], q.uv[:, 1]; n = q.fbm(30, 4, .62, 2); w = np.abs(((u * 9 + .22 * np.sin(v * 9)) % 1) - .5); rib = step(w, .10, .02) * step(v, 1.0, .1); c = mix(B_, A_, np.clip(.25 + .9 * step(q.ao * -1 + 1 + .25 * (n - .5), .35, .95) * step(v, 1.35, .2), 0, 1)); c = mix(c, C('#dfe8b4'), rib * .55); c = sc(c, .66 + .62 * n); return dict(c=sc(c, 1 - .55 * step(q.ao, .15, .85)), h=.003 * n + .0025 * rib, paint=0.0, rough=.42)
    return S.Mat(name, f, avg=(A_ + B_) * .4, rough=.42, spec=.35, soft=.25)


def eggplant():
    """Skin of an aubergine: nearly black violet, a green calyx with points at the thick end of the stem. uv: metres along the profile."""
    A_, B_ = C('#1a0d24'), C('#321a40')

    def f(q): u, d = q.uv[:, 0], q.uv[:, 1]; n = q.fbm(14, 3, .6, 2); c = mix(A_, B_, .7 * n); k = step(d, .172 - .022 * np.abs(np.cos(math.pi * 2.5 * u)), .180 - .022 * np.abs(np.cos(math.pi * 2.5 * u))); c = mix(c, sc(np.broadcast_to(C('#54752f'), (q.n, 3)), .75 + .5 * n), k); return dict(c=sc(c, 1 - .4 * step(q.ao, .2, .95)), h=.0015 * k, paint=0.0, rough=np.where(k > .5, .7, .14))
    return S.Mat('aubergine3', f, avg='#24122e', rough=.14, spec=.5, coat=.3)


def lettuce(b, x, y, z, r, m, n=20, k=7):
    """Head of curly lettuce: a ball whose surface is thrown into frills."""
    s = float(b.r.uniform(0, 50)); rows = []; th = np.linspace(-.55, math.pi / 2, k + 1)
    for j, e in enumerate(th):
        a = np.arange(n) * TAU / n + s; P0 = np.column_stack([np.cos(a) * math.cos(e), np.sin(a) * math.cos(e), np.full(n, math.sin(e))]); f = fbm((P0 * 1.5 + s).astype(np.float32), 1.6, 3, .6, 3); fr = np.sin(a * 11 + 5 * np.sin(e * 5 + s) + 9 * f) * .075 * math.cos(e) ** .6; q = r * (.80 + .42 * f + fr); rows.append(np.column_stack([x + P0[:, 0] * q, y + P0[:, 1] * q, z + P0[:, 2] * q * .82]))
    P.skin(b, rows, m, True, uv=(1, 1.4), rnd=float(b.r.random()))


def tag(b, x, y, z, text, name, rot=0, w=.17, h=.115):
    """Handwritten price card on a stick."""
    im = canvas(600, 400, '#fbf6e8'); d = T.P_draw(im); d.rounded_rectangle([10, 10, 589, 389], 26, outline='#c2281e', width=14); write(im, text[0], (300, 130), 140, '#191b20', 'BarlowCondensed-700i', max_width=520); write(im, text[1], (300, 278), 170, '#c2281e', 'BarlowCondensed-800i', max_width=520); m = P.printed('price2_' + name, im, .06, .5); m.dens = 2.6
    with b.at(x=x, y=y, z=z, rot=rot, rx=-10): rbox(b, -.004, .004, .002, .007, -.12, .02, P.plain('stick', '#c9a878', .8), .001, 'u'); P.plate(b, -w / 2, w / 2, 0, h, 0, m, .003, r=.008)


def veg_stack(name='veg_stack', seed=44):
    """Market crates with tomatoes, lettuces, aubergines, green peppers and price cards, 1.6 m wide."""
    b = B(name, seed); tub(b, -.78, -.32, -.18, .18, 0, .225, '#1c1e22', 'black'); tub(b, -.785, -.325, -.185, .175, .228, .215, '#1d5a38', 'green'); tub(b, -.26, .235, -.185, .19, 0, .215, '#8e1f1a', 'red'); tub(b, .30, .78, -.18, .18, 0, .225, '#1c1e22', 'black'); tub(b, .295, .775, -.175, .185, .228, .225, '#1d5a38', 'green'); tub(b, .305, .785, -.18, .18, .456, .215, '#8e1f1a', 'red')
    pile(b, 'tomato', -.765, -.345, -.165, .155, .426, .047, None, .34, 7); tag(b, -.44, -.13, .555, ('DOMATES', '35 TL'), 'tomato', -8); g = greens()
    for x, y, r in ((-.165, -.085, .098), (-.005, -.095, .094), (.145, -.080, .098), (-.095, .075, .10), (.075, .080, .098)): lettuce(b, x, y, .212, r, g)
    tag(b, .135, -.165, .315, ('MARUL', '15 TL'), 'lettuce', 6); au = eggplant(); gp = P.fruit('pepper2', '#5f8f22', '#86ac34', .24, coat=.25)
    for i in range(11):
        j = i // 7; x = .345 + .063 * (i % 7) + .03 * j; y = -.055 + .02 * j + b.r.uniform(-.02, .02)
        if x > .76: continue
        with b.at(x=x, y=y, z=.655 + .036 * j + .006 * math.sin(i * 2.1), rot=90 + b.r.uniform(-9, 9), ry=90 + b.r.uniform(-4, 4)): turn(b, [(0, -.118), (.020, -.112), (.032, -.085), (.036, -.045), (.032, .015), (.023, .060), (.021, .080), (.008, .094), (.005, .124), (0, .125)], au, 10)
    for i in range(11): x = .35 + .040 * i; y = .115 + b.r.uniform(-.015, .015); _tube(b, spline([(x - .012, y - .085, .672), (x + b.r.uniform(-.015, .015), y - .02, .688), (x + .004, y + .055, .676)], 3), [.003, .009, .013, .016, .017, .016, .012], gp, 8, True)
    tag(b, .42, -.15, .735, ('PATLICAN', '30 TL'), 'aubergine', 10); b.extras = dict(kind='prop'); return b


# ---------------------------------------------------------------------------------------------------- cats
def _smin(a, b_, k): h = np.maximum(k - np.abs(a - b_), 0) / k; return np.minimum(a, b_) - h * h * k * .25
def _cone(p, a, c, r0, r1): a, c = np.array(a, np.float32), np.array(c, np.float32); d = c - a; t = np.clip((p - a) @ d / (d @ d), 0, 1); return np.linalg.norm(p - a - t[..., None] * d, axis=-1) - (r0 + (r1 - r0) * t)
def _ell(p, c, r): q = (p - np.array(c, np.float32)) / np.array(r, np.float32); return (np.linalg.norm(q, axis=-1) - 1) * min(r)


def _head(p, c, a, o):
    """Head at c, looking along the angle a (degrees) in the level plane. → list of (distance, softness), eyes, nose in the coordinates of the cat."""
    ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a)); w = lambda x, y, z: (c[0] + x * ca - y * sa, c[1] + x * sa + y * ca, c[2] + z); L = [(_ell(p, w(0, 0, 0), (.050, .050, .043)), .022), (_cone(p, w(.034, 0, -.010), w(.050, 0, -.013), .021, .016), .016), (_cone(p, w(.044, 0, -.003), w(.056, 0, -.008), .009, .006), .010)] + [(_cone(p, w(.030, s * .022, -.012), w(.044, s * .012, -.015), .017, .013), .012) for s in (-1, 1)] + [(_cone(p, w(-.004, s * .030, .026), w(-.006, s * .040, .066), .019, .0028), .010) for s in (-1, 1)]; o['w'] = w; o['a'] = a; return L


CATS = {}


def _cat(pose):
    """Body of a cat as one smooth surface. → points, triangles, places of the face"""
    if pose in CATS: return CATS[pose]
    o = {}; lo, hi = ((-.22, -.13, -.01), (.16, .17, .47)) if pose == 'sit' else ((-.27, -.16, -.01), (.25, .15, .27)); st = .0052; ax = [np.arange(a, c, st, dtype=np.float32) for a, c in zip(lo, hi)]; p = np.stack(np.meshgrid(*ax, indexing='ij'), -1)
    if pose == 'sit':
        L = [(_ell(p, (-.055, 0, .115), (.105, .080, .108)), .03), (_cone(p, (-.045, 0, .17), (.030, 0, .255), .078, .054), .05), (_cone(p, (.030, 0, .255), (.044, 0, .315), .052, .040), .04), (_ell(p, (.045, 0, .215), (.040, .046, .070)), .03)] + [(_ell(p, (-.030, s * .062, .080), (.074, .036, .076)), .022) for s in (-1, 1)] + [(_cone(p, (.040, s * .034, .19), (.064, s * .030, .030), .028, .0155), .018) for s in (-1, 1)] + [(_cone(p, (.064, s * .030, .013), (.088, s * .031, .011), .0155, .0135), .008) for s in (-1, 1)] + [(_cone(p, (.000, s * .078, .015), (.050, s * .076, .012), .017, .0145), .010) for s in (-1, 1)]
        t = spline([(-.140, .01, .045), (-.175, .055, .022), (-.120, .115, .018), (-.030, .132, .018), (.050, .112, .017), (.080, .080, .016)], 3); L += [(_cone(p, a, c, .017 - .0004 * i, .017 - .0004 * (i + 1)), .008) for i, (a, c) in enumerate(zip(t[:-1], t[1:]))]; L += _head(p, (.064, 0, .352), 12, o)
    else:
        L = [(_ell(p, (-.045, 0, .085), (.155, .088, .082)), .03), (_ell(p, (.055, 0, .088), (.095, .074, .076)), .04), (_cone(p, (.09, 0, .105), (.140, 0, .150), .058, .040), .04)] + [(_ell(p, (-.095, s * .062, .055), (.080, .040, .055)), .025) for s in (-1, 1)] + [(_cone(p, (.085, s * .040, .030), (.185, s * .034, .017), .026, .017), .016) for s in (-1, 1)]
        t = spline([(-.190, .00, .045), (-.225, -.055, .024), (-.170, -.115, .018), (-.080, -.122, .017), (.000, -.112, .016)], 3); L += [(_cone(p, a, c, .0165 - .0004 * i, .0165 - .0004 * (i + 1)), .008) for i, (a, c) in enumerate(zip(t[:-1], t[1:]))]; L += _head(p, (.160, 0, .182), 10, o)
    d = L[0][0]
    for e, k in L[1:]: d = _smin(d, e, k)
    V, F, *_ = marching_cubes(d, 0.0, spacing=(st,) * 3); V = V + np.array(lo); r = reduce(V, F.astype(np.int64), 2300, None); V, F = r[0], r[1]; n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); F = F if (n * (V[F].mean(1) - V.mean(0))).sum() > 0 else F[:, ::-1]; CATS[pose] = V, F, o; return CATS[pose]


def coat(name, a, dark, white, M, pose, k):
    """Tabby fur in the coordinates of the cat (M: its place): stripes across back and legs, rings on the tail, an M on the brow, pale muzzle, bib and paws, single hairs."""
    A_, D, W = C(a), C(dark), C(white); I = np.linalg.inv(M); w = CATS[pose][2]['w']; H = np.array(w(0, 0, 0)); N = np.array(w(.056, 0, -.009)); hd = np.array(w(1, 0, 0)) - H

    def f(q):
        p = q.P @ I[:3, :3].T.astype(np.float32) + I[:3, 3].astype(np.float32); nl = q.N @ I[:3, :3].T.astype(np.float32); nl /= np.linalg.norm(nl, axis=1, keepdims=True) + 1e-9; x, y, z = p.T; n = fbm(p, 11, 3, .6, 2); hair = fbm((p * np.array([260, 260, 90], np.float32)), 1, 2, .6, 4); s = (z * 46 - x * 14 if pose == 'sit' else x * 46 + z * 10) + 2.2 * n; st = step(np.sin(s * TAU / 2.2), .15, .75); back = step(nl[:, 2] + .5 * np.abs(nl[:, 1]) + .3 * n, .05, .55); c = mix(A_, D, st * back * .80); r = np.linalg.norm(p - H, axis=1); h_ = p - H; fw = h_ @ hd; brow = step(r, .058, .054) * step(h_[:, 2], .012, .026) * step(fw, -.03, .01) * step(np.sin(np.abs(y - H[1]) * 420), .2, .8); c = mix(c, D, brow * .7); c = sc(c, .78 + .44 * hair)
        front = step(nl @ hd, .20, .75) * step(np.abs(y + .3 * (x - .05) * 0), .046, .030) * (z < H[2] - .035) * (z > .05) * (1 if pose == 'sit' else 0); paw = step(z, .036, .026) * (x > .02) * (np.abs(y) < .062); mz = step(np.linalg.norm((p - N) * np.array([1, .8, 1.25], np.float32), axis=1), .030, .020) * (h_[:, 2] < .006); wm = np.clip(front + paw + mz, 0, 1); c = mix(c, sc(np.broadcast_to(W, (q.n, 3)), .80 + .28 * hair), wm); ear = step(h_[:, 2], .034, .044) * step(nl @ hd, .55, .85); c = mix(c, C('#c98f80'), ear * .75); return dict(c=sc(c, 1 - .45 * step(q.ao, .2, .95)), h=hair * .0016, paint=0.0, rough=.86)
    m = S.Mat(name, f, avg=A_ * .8, rough=.86, spec=.15); m.dens = 1.7; return m


def cat(b, x, y, z, rot, m, pose='sit', k=1.0):
    """Street cat. pose: sit or loaf. The colour comes from the material's name."""
    pose = 'sit' if pose == 'sit' else 'loaf'; V, F, o = _cat(pose); grey = 'grey' in m.name; w = o['w']
    with b.at(x=x, y=y, z=z, rot=180 - rot, scale=k * .98):
        fu = coat(m.name + '_2', '#8f8a82' if grey else '#c97a34', '#35322f' if grey else '#7e3a12', '#efe8dc', b.M.copy(), pose, k); sid = b._sid(); [b.face(V[t], fu, None, .5, False, sid) for t in F]; iris = '#a8b83a' if grey else '#c9a21e'

        def eye(q): r = np.hypot(q.uv[:, 0] - .5, q.uv[:, 1] - .5) * 2; c = mix(C('#0c0b0a'), sc(np.broadcast_to(C(iris), (q.n, 3)), 1.15 - .5 * r), step(np.abs(q.uv[:, 0] - .5) * 2, .14 + .06 * (1 - r), .24)); c = mix(c, C('#0c0b0a'), step(r, .80, .92)); return dict(c=c, h=np.zeros(q.n, np.float32), paint=0.0, rough=.06)
        em = S.Mat('cateye' + ('g' if grey else 'o'), eye, avg='#55551a', rough=.06, spec=1.2, coat=1.0); em.dens = 5.0; no = P.plain('catnose', '#b5625a', .4, .4); no.dens = 3
        for s in (-1, 1):
            p = np.array(w(.0385, s * .0205, .0085))
            with b.at(x=p[0], y=p[1], z=p[2], rot=o['a'] + s * 24), b.at(ry=84): a = np.arange(14) * TAU / 14; R = [(.0098, 0), (.0072, .0036), (0, .0052)]; sd = b._sid(); L = [[(r * .80 * math.cos(t), r * math.sin(t), h) for t in a] for r, h in R[:2]]; uvs = lambda r: [(.5 + .5 * r / .0098 * math.sin(t), .5 - .5 * r / .0098 * math.cos(t)) for t in a]; u0, u1 = uvs(.0098), uvs(.0072); [b.face((L[0][i], L[0][(i + 1) % 14], L[1][(i + 1) % 14], L[1][i]), em, (u0[i], u0[(i + 1) % 14], u1[(i + 1) % 14], u1[i]), .5, False, sd) for i in range(14)]; [b.face((L[1][i], L[1][(i + 1) % 14], (0, 0, .0052)), em, (u1[i], u1[(i + 1) % 14], (.5, .5)), .5, False, sd) for i in range(14)]
        p = np.array(w(.0625, 0, -.0035)); P.spheroid(b, *p, .0052, no, 8, 4, .7, False)


# ---------------------------------------------------------------------------------------------------- iron and tin
def hydrant(name='hydrant', seed=55):
    """Fire hydrant, 0.83 m: flange with bolts, ribbed barrel, domed bonnet with its nut, a large outlet to the street and one on each side, caps on chains."""
    b = B(name, seed); red = K.paint('hydrant_red', '#b5150f', 0.0, None, None, None, .22, .17, seed, .16, rust=.30); al = P.shine('hyd_alu', '#8f9294', .30, 4.0, .7); st = P.shine('hyd_bolt', '#5d6062', .4, 3.0, .6, rust=.4); ch = P.shine('hyd_chain', '#6f7274', .35, 4.0, .5)
    turn(b, [(.172, 0), (.172, .030), (.165, .036), (.118, .037), (.098, .062), (.096, .235), (.128, .247), (.132, .268), (.106, .277), (.097, .30), (.095, .565), (.124, .581), (.128, .606), (.112, .616), (.110, .640), (.096, .698), (.070, .734), (.030, .757), (.024, .774)], red, 20); turn(b, [(.026, .772), (.023, .824), (0, .831)], al, 5, smooth=False)
    for i in range(8):
        a = TAU * (i + .5) / 8; c, q = math.cos(a), math.sin(a); T.turn_at(b, .142 * c, .142 * q, .036, [(.0145, 0), (.0145, .010), (0, .014)], st, 6); T.turn_at(b, .1165 * c, .1165 * q, .271, [(.009, 0), (.009, .008), (0, .010)], st, 5); T.turn_at(b, .1125 * c, .1125 * q, .611, [(.009, 0), (.009, .008), (0, .010)], st, 5)
        with b.at(rot=45 * i): P.skin(b, [[(r - (.020 if s else 0), s * .010, z) for s in (-1, 0, 1)] for r, z in ((.121, .612), (.119, .645), (.105, .702), (.079, .740), (.034, .768))], red)
    for rot, r, L in ((0, .058, .050), (90, .044, .055), (-90, .044, .055)):
        with b.at(rot=rot, z=.468), b.at(rx=90): turn(b, [(r + .010, .080), (r + .010, .098 + L * .35)], red, 16); turn(b, [(r + .010, .098 + L * .35), (r + .022, .100 + L * .40), (r + .020, .100 + L * .66), (r + .008, .100 + L), (r * .66, .100 + L + .014), (.016, .100 + L + .018)], al, 16); turn(b, [(.019, .100 + L + .016), (.017, .100 + L + .042), (0, .100 + L + .043)], al, 5, smooth=False)
    for s in (-1, 1): L = [(s * .165, -.03, .43), (s * .14, -.085, .375), (s * .085, -.125, .365), (s * .035, -.150, .40)]; p = spline(L, 3); [_link(b, p[i], p[i + 1], ch, i, .0032, .0085) for i in range(len(p) - 1)]
    b.extras = dict(kind='prop'); return b


def _link(b, p, q, m, i, r=.0026, w=.0075):
    """One link of a chain from p to q."""
    M4, L = P.frame(p, q)
    with b.at(m=M4), b.at(x=L / 2, rx=90 * (i % 2) + 20): e = L * .5 + .004; _tube(b, [(-e * .15, -w, 0), (e, 0, 0), (e * .15, w, 0), (-e, 0, 0)], r, m, 3, closed=True)


def letter_box(name='letter_box', seed=54):
    """Yellow pillar box, 1.43 m: rounded sheet steel on a black plinth, a hooded slot, a door with hinges and lock, times of collection."""
    b = B(name, seed); O = rrect(-.205, .205, -.185, .185, .060, 5); pic = canvas(760, 900, (0, 0, 0, 0)); d = T.P_draw(pic); ink = '#17191d'; write(pic, 'POSTA', (380, 150), 270, ink, 'BarlowCondensed-700', spacing=10, max_width=700); d.rounded_rectangle([130, 330, 630, 660], 26, outline=ink, width=26); d.line([(142, 350), (380, 540), (618, 350)], fill=ink, width=26, joint='curve'); write(pic, 'HER GÜN TOPLANIR', (380, 780), 92, ink, 'BarlowCondensed-700', spacing=4, max_width=700)
    side = canvas(1300, 300, (0, 0, 0, 0)); write(side, 'POSTA', (650, 160), 330, ink, 'BarlowCondensed-700', spacing=30, max_width=1240); side = side.rotate(90, expand=True); u1 = .145 + math.pi / 2 * .060 + .125; door = [(-.150, .30), (.150, .30), (.150, .985), (-.150, .985), (-.150, .30)]
    m = K.paint('postyellow', '#f2b40a', 0.0, None, dict(f=[door]), None, .50, .16, seed, .45, extra=None, decals=[('f', -.128, .128, .600, .900, pic), ('f', -u1 - .055, -u1 + .055, .56, 1.04, side), ('f', u1 - .055, u1 + .055, .56, 1.04, side)], rust=.08); m.dens = 1.5; bk = K.K().black; al = P.shine('post_steel', '#8f9296', .16, 5.0, .4)
    wrap(b, O, [(-.004, 0), (.012, .004), (.012, .100), (.004, .112), (-.004, .114)], bk); wrap(b, O, [(-.006, .112), (.0, .118), (.0, 1.215), (.006, 1.222), (.010, 1.232), (.010, 1.252), (.004, 1.262), (-.004, 1.300), (-.022, 1.345), (-.052, 1.382), (-.092, 1.408), (-.130, 1.418)], m, top=m)
    dk = P.plain('slot', '#08080a', .95, .05); q = rrect(-.125, .125, 1.075, 1.118, .012, 3); y = -.185; b.face([(p[0], y - .0012, p[1]) for p in q], dk); sweep(b, [(p[0], y, p[1]) for p in q], [(-.004, -.010), (.010, -.010), (.010, .002), (-.004, .004)], al, closed=True, up=(0, -1, 0)); P.skin(b, [[(x, y + yy, z) for x in np.linspace(-.140, .140, 5)] for yy, z in ((-.074, 1.112), (-.078, 1.118), (-.060, 1.134), (.0, 1.152))], m); P.skin(b, [[(x, y + yy, z) for x in np.linspace(-.140, .140, 5)] for yy, z in ((-.074, 1.110), (.0, 1.142))][::-1], m)
    [b.face([(x, y - .074, 1.111), (x, y - .078, 1.118), (x, y - .060, 1.134), (x, y, 1.152), (x, y, 1.142)][::1 if x > 0 else -1], m) for x in (-.140, .140)]
    im = canvas(520, 340, '#f7f4ea'); d = T.P_draw(im); d.rectangle([8, 8, 511, 331], outline=ink, width=8); write(im, 'TOPLAMA SAATLERİ', (260, 62), 58, ink, 'BarlowCondensed-700', max_width=470); d.line([(30, 104), (490, 104)], fill=ink, width=5); [write(im, t, (260, 158 + 72 * i), 64, ink, 'BarlowCondensed-600', spacing=3) for i, t in enumerate(('HAFTA İÇİ  09.00', 'HAFTA SONU  11.00'))]; pl = P.printed('posttimes', im, .05, .3, .5); pl.dens = 3
    with b.at(y=y - .0015): P.plate(b, -.075, .075, .390, .488, -.003, pl, .003, al, .004); rbox(b, -.004, .004, -.012, 0, .355, .355, al) if False else None
    K.turn_at_y(b, .118, y - .001, .635 - .06, [(.016, 0), (.016, .006), (.010, .010), (0, .010)], al, 16); [rbox(b, -.166, -.150, y - .010, y + .004, z, z + .070, m, .004, 'b') for z in (.38, .84)]; b.extras = dict(kind='prop'); return b


def bag_mat(name, color):
    """Thin plastic film: folds that run to the knot, sharp glints. uv from bag(): (turns, height 0 … 1)."""
    base = C(color); sd = sum(map(ord, name)) % 50

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; a = u * TAU; w = np.column_stack([np.cos(a) * 2.6, np.sin(a) * 2.6, v * 1.3]).astype(np.float32); fold = fbm(w, 3.2, 4, .6, sd, ridged=True); cr = q.fbm((26, 26, 14), 4, .62, sd + 1, ridged=True); n = q.fbm(7, 3, .6, sd + 2); h = .010 * fold * (.35 + .65 * v) + .0045 * cr; c = sc(np.broadcast_to(base, (q.n, 3)), .75 + .5 * n); c = mix(c, C('#77695a'), step(q.z, .08, .0) * .30 + .10 * step(n, .55, .8)); return dict(c=c, h=h, paint=0.0, rough=.20 + .12 * n)
    return S.Mat(name, f, avg=base * 1.2, rough=.22, spec=.9, coat=.35)


def bag(b, x, y, z, r, h, m, seed, tie, lean=(0, 0), n=30, k=20):
    """Full rubbish bag tied at the top: a sagging sack with bulges, folds gathered at the neck, a ragged top."""
    a = np.arange(n) * TAU / n; rows = []; hs = np.linspace(0, 1, k + 1); g = np.random.default_rng(seed); ph = g.uniform(0, 6, 4)
    for t in hs:
        zt = h * t; body = math.sin(min(1.0, (t / .80) * .5 + .30) * math.pi) ** .72 if t < .80 else 0; neck = .13; rr = max(neck, body) if t < .80 else neck; rr = rr if t < .72 else (rr * (1 - S.step(np.array([t], np.float32), .70, .82)[0]) + neck * S.step(np.array([t], np.float32), .70, .82)[0] if t < .84 else neck + (t - .84) * 2.3); g_ = S.step(np.array([t], np.float32), .42, .82)[0]; c = np.column_stack([np.cos(a), np.sin(a), np.full(n, t * 1.6)]); f = fbm((c * 1.1 + seed).astype(np.float32), 1.5, 3, .55, 5) - .5; pl = np.abs(np.sin(a * 6.5 + ph[0] + 1.2 * np.sin(a * 2 + ph[1]))) - .5; q = r * rr * (1 + .50 * f * (1 - g_) + .22 * f * g_ + (.05 + .36 * g_) * pl * (.35 + .65 * g_)); rows.append(np.column_stack([x + np.cos(a) * q + lean[0] * t * t, y + np.sin(a) * q + lean[1] * t * t, z + zt + (0 if t < .84 else .022 * np.sin(a * 5 + ph[2])) - (.0 if t else 0) + r * .10 * f * (t > .15) * (t < .8)]))
    P.skin(b, rows, m, True, rnd=float(g.random())); low = rows[0][::3]; c = low.mean(0); [b.face((low[(j + 1) % len(low)], low[j], c), m, ((0, 0), (.1, 0), (.05, .05)), .5, False, 0) for j in range(len(low))]          # its underside: on steep streets one looks up at it
    i = int(np.argmin(np.abs(hs - .84))); c = rows[i].mean(0); _tube(b, [c + np.array([math.cos(t) * r * .15, math.sin(t) * r * .15, 0]) for t in np.arange(12) * TAU / 12], .0055, tie, 6, closed=True); top = rows[-1].mean(0) - (0, 0, .05); [b.face((rows[-1][(j + 1) % n], rows[-1][j], top), m, ((0, 1), (.1, 1), (.05, .9)), .5, False, 0) for j in range(n)]


def trash_bags(name='trash_bags', seed=53):
    """Rubbish put out for the lorry: five bags, an open cardboard box and a flattened one."""
    b = B(name, seed); bk, bl, gr = bag_mat('bag2_black', '#0c0d10'), bag_mat('bag2_blue', '#0e2c6a'), bag_mat('bag2_grey', '#24282c'); ye = P.plain('tie2', '#d8b21c', .4, .4); bag(b, -.40, -.05, 0, .285, .62, bk, 3, ye, (-.05, 0)); bag(b, .02, .12, 0, .285, .72, gr, 8, ye); bag(b, -.13, .02, .40, .235, .46, bk, 5, ye, (.03, -.04)); bag(b, .01, -.25, 0, .235, .48, bl, 6, ye, (.04, -.05)); bag(b, .36, .16, 0, .235, .50, bk, 9, ye, (.05, .02)); cb = T.cardboard('carton2'); cb.dens = .9
    with b.at(x=.56, y=-.10, rot=-14):
        w, d, h, t = .185, .145, .27, .004
        for x0, x1, y0, y1 in ((-w, w, -d, -d + t), (-w, w, d - t, d), (-w, -w + t, -d, d), (w - t, w, -d, d)): rbox(b, x0, x1, y0, y1, 0, h, cb, .0012)
        b.quad((-w, -d, .01), (w, -d, .01), (w, d, .01), (-w, d, .01), cb); b.quad((-w, d, .002), (w, d, .002), (w, -d, .002), (-w, -d, .002), cb)
        for (px, py), (ex, ey), a in (((-w, -d), (w, -d), 38), ((w, d), (-w, d), 20), ((w, -d), (w, d), 62), ((-w, d), (-w, -d), 48)):
            p, e = np.array((px, py, h)), np.array((ex, ey, h)); L = np.linalg.norm(e - p); o = np.cross((e - p) / L, (0, 0, 1.0)); q = o * math.sin(math.radians(a)) + np.array((0, 0, math.cos(math.radians(a)))); q = q * .125; g = np.cross((e - p) / L, q / .125) * t; b.face((p, e, e + q, p + q), cb, ((0, 0), (L, 0), (L, .12), (0, .12)), .4); b.face((e + g * -1, p - g, p + q - g, e + q - g), cb, ((0, 0), (L, 0), (L, .12), (0, .12)), .6); b.face((p + q, e + q, e + q - g, p + q - g), cb, None, .5)
    with b.at(x=.62, y=-.32, z=.006, rot=24, rx=2): rbox(b, -.21, .21, -.13, .13, 0, .012, cb, .003)
    b.extras = dict(kind='prop'); return b


def gas_bottles(name='gas_bottles', seed=59):
    """Three gas bottles on a pallet with a chain in front, 1.05 m wide: rolled shoulders, foot ring, collar with grips, brass valve, a warning label."""
    b = B(name, seed); wd = P.timber('pallet', '#a08558', .55, 9, knots=.8); br = P.shine('gasbrass', '#a9802f', .24, 3.4, .4)
    for y in (-.155, 0, .155): b.box(-.54, .54, y - .035, y + .035, 0, .030, wd)
    for i in range(7): x = -.49 + .163 * i; b.box(x - .055, x + .055, -.19, .19, .030, .048, wd)
    im = canvas(520, 420, '#f6f3ea'); d = T.P_draw(im); d.rectangle([10, 10, 509, 409], outline='#17191d', width=10); d.polygon([(130, 36), (232, 210), (28, 210)], fill='#f2c418', outline='#17191d'); d.line([(130, 36), (232, 210), (28, 210), (130, 36)], fill='#17191d', width=12); d.polygon([(130, 92), (156, 150), (142, 188), (116, 188), (104, 150)], fill='#c2281e'); write(im, 'DİKKAT', (372, 92), 104, '#c2281e', 'BarlowCondensed-700', max_width=250); write(im, 'TÜP GAZ', (372, 178), 72, '#17191d', 'BarlowCondensed-700', max_width=250); [d.line([(40, y), (480, y)], fill='#8c8f94', width=8) for y in (266, 300, 334, 368)]; lab = P.printed('gaslabel', im, .08, .35, .5); lab.dens = 2.4
    for i, (x, col, tn, a) in enumerate(((-.345, '#d9d6cc', 1.0, 10), (0, '#e8a412', 0.0, 40), (.345, '#2b5d86', 0.0, -15))):
        m = K.paint(f'gas2_{i}', col, tn, [('#efe9da', lambda q, a_, c, f: step(np.abs(c - .405), .024, .022) * (q.uv[:, 0] < 9), 0.0)], None, None, .55, .20, seed + i, .28, rust=.42)
        with b.at(x=x, z=.048, rot=a):
            turn(b, [(.116, 0), (.121, .030), (.119, .046), (.144, .076), (.1565, .125), (.1565, .420), (.150, .470), (.128, .522), (.090, .549), (.046, .557)], m, 22); turn(b, [(.034, .553), (.034, .580), (.022, .586), (.019, .622), (0, .628)], br, 9); turn(b, [(.099, .541), (.101, .566)], m, 22); turn(b, [(.097, .566), (.095, .541)], m, 22)
            for a0 in (18, 108, 198, 288): turn(b, [(.101, .560), (.103, .635)], m, 3, a0, a0 + 42); turn(b, [(.099, .635), (.097, .560)], m, 3, a0, a0 + 42)
            turn(b, [(.095, .632), (.107, .634), (.110, .652), (.102, .667), (.094, .652), (.095, .632)], m, 22)
            with b.at(z=.603, ry=90): turn(b, [(.010, 0), (.010, .034), (.027, .036), (.027, .047), (0, .050)], br, 10)
        with b.at(x=x): b.sheet(lambda u, v: (.1585 * math.sin((u - .5) * .92), -.1585 * math.cos((u - .5) * .92), .262 + .098 * v), 6, 1, lab)
    we = P.plain('gasstrap', '#c2461c', .7, .2, vary=.2, dirt=.3); al = P.shine('gasbuckle', '#8f9296', .25, 4.0, .4); R = .1595; path = [(x + R * math.sin(math.radians(t)), -R * math.cos(math.radians(t))) for x in (-.345, 0, .345) for t in ((-172, -130, -88, -58, -29, 0, 26) if x < 0 else (-26, 0, 26) if x == 0 else (-26, 0, 29, 58, 88, 130, 172))]; o = np.array(path); t = np.gradient(o, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); q = np.column_stack([t[:, 1], -t[:, 0]]); P.skin(b, [[(x + a * n_[0], y + a * n_[1], .205 + h) for (x, y), n_ in zip(o, q)] for a, h in ((0, -.021), (.0035, -.0195), (.0035, .0195), (0, .021))], we)
    with b.at(x=.115, y=-.157): rbox(b, -.034, .034, -.016, .004, .176, .234, al, .005, 'b'); rbox(b, -.026, .026, -.028, -.014, .210, .226, al, .004, 'b')
    b.extras = dict(kind='prop'); return b


# ---------------------------------------------------------------------------------------------------- all of them
# Flowers of the stand: a round head has a wide and a narrow ring and a tip, what the leaves hide below is not built
def _bloom(b, x, y, z, r, kind, d=(0, -0.3, 1)):
    if kind in ('daisy', 'gerbera'): return T_bloom(b, x, y, z, r, kind, d)
    a, c = T.FLOWERS[kind]; m = P.fruit('fl_' + kind, a, c, .75, vary=.16); m.soft = .3; M, _ = P.frame((x, y, z), (x + d[0], y + d[1], z + d[2]), (0, 1, 0)); R = np.eye(4); R[:3, 0], R[:3, 1], R[:3, 2] = (0, 1, 0), (0, 0, 1), (1, 0, 0)
    with b.at(m=M @ R): turn(b, *(([(r * .34, -r * .6), (r * .78, r * .05), (r * .54, r * .95), (0, r * .70)], m, 5) if kind.startswith('tulip') else ([(r * .97, -r * .20), (r * .80, r * .42), (0, r * .70)], m, 7 if r > .034 else 6)))
def _bouquet(b, x, y, z, R, h, kinds, n, r, lf, lean=(0, -.12)):
    for i in range(6): a = TAU * i / 6 + b.r.uniform(-.2, .2); T.leaf_(b, (x + R * .5 * math.cos(a), y + R * .5 * math.sin(a), z), (math.cos(a) * .9 + lean[0], math.sin(a) * .9 + lean[1], 1.2), h * b.r.uniform(.80, 1.05), R * .80, lf, .4)
    for i in range(n):
        q = (i + .5) / n; t = i * 2.39996; e = math.sqrt(q); dx, dy = e * math.cos(t), e * math.sin(t); _bloom(b, x + dx * R * 1.25 + lean[0] * h * .4, y + dy * R * 1.25 + lean[1] * h * .4, z + h * (1.02 - .38 * q) + b.r.uniform(-.012, .012), r * b.r.uniform(.94, 1.14), kinds[int(b.r.integers(len(kinds)))], (dx * .8, dy * .8 - .25, 1. - .4 * q))
def _bucket(b, x, y, z, r, h, m, n=11):
    T.turn_at(b, x, y, z, [(r * .78, 0), (r * 1.0, h * .95), (r * 1.06, h), (r * .90, h * .84)], m, n)
    with P.apart(b), b.at(x=x, y=y, z=z): b.face([(r * .905 * math.cos(TAU * i / n), r * .905 * math.sin(TAU * i / n), h * .842) for i in range(n)], P.plain('bucketwater', '#1b211d', .35, .4), None, .5)
def _board(b, x0, x1, y0, y1, z0, z1, mat, r=.004, skip='', along='x', rnd=None, end=None):
    """rbox without the rounding: an edge of 4 mm is less than half a point on the screen."""
    rn = float(b.r.random()) if rnd is None else rnd; o = (rn * 7919) % 40; ax = 'xyz'.index(along); O = (x0, y0, z0); X, Y, Z = (x0, x1), (y0, y1), (z0, z1)
    for n, k, c, q in ((0, 0, 'l', [(0, 1, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1)]), (0, 1, 'r', [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]), (1, 0, 'f', [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]), (1, 1, 'b', [(1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)]), (2, 0, 'u', [(0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 0)]), (2, 1, 't', [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])):
        if c in skip: continue
        w = {0: (1 if n == 2 else 2), 1: (0 if n == 2 else 2), 2: (0 if n == 1 else 1)}[ax]; Q = [(X[i], Y[j], Z[l]) for i, j, l in q]; b.face(Q, mat, [(p[ax] - O[ax] + o, p[w] - O[w] + o * .37 + n * .5) for p in Q], rn)
T_bloom = T.bloom


BUNCHES = dict(tulip_red='tulip', daisy='daisy', rose_pink='rose_pink', gerbera='gerbera', rose_red='rose_red', corn='sun', carn='carn', lilac='lilac', tulip_yellow='rose_tea', rose_white='tulip_pink')


def _bunch(b, x, y, z, R, h, kinds, n, r, lf):
    import kit_pots as KP; k = 'gerbera' if kinds == ['tulip_red'] else BUNCHES[kinds[0]]; KP.bunch(b, x, y, z + .05, k, float(b.r.uniform(.94, 1.06)), (-.34, -.68, .65))
def _pail(b, x, y, z, r, h, m, n=9): T.turn_at(b, x, y, z, [(r * .74, 0), (r * 1.0, h * .94), (r * 1.07, h), (r * .90, h * .93)], m, n)


def flower_stand(name='flower_stand', seed=46):
    """Buckets full of cut flowers; every bunch is four cards cut along painted blossoms (kit_pots.bunch) instead of single petals."""
    keep = T.bouquet, T.bucket, T.rbox; T.bouquet, T.bucket, T.rbox = _bunch, _pail, _board
    try: return T.flower_stand(name, seed)
    finally: T.bouquet, T.bucket, T.rbox = keep


PROPS = {**{n: finer(f) for n, f in dict(lamp_double=T.lamp_double, bench_iron=T.bench_iron, bench_blue=T.bench_blue, cafe_set=T.cafe_set, stools_tavla=T.stools_tavla, simit_cart=T.simit_cart, chestnut_cart=T.chestnut_cart, book_boxes=T.book_boxes, notice_board=T.notice_board, cat_house=T.cat_house, cobbler_box=T.cobbler_box, broom_bucket=T.broom_bucket, bicycle_city=T.bicycle_city, bicycle_old=T.bicycle_old, hand_cart=T.hand_cart).items()},
         **{n: finer(f, True) for n, f in dict(scooter=X.scooter, moped_crate=X.moped, container=T.container).items()}, 'crate_orange': crate_orange, 'crate_tomato': crate_tomato, 'crate_lemon': crate_lemon, 'veg_stack': veg_stack, 'hydrant': hydrant, 'letter_box': letter_box, 'trash_bags': trash_bags, 'gas_bottles': gas_bottles, 'flower_stand': flower_stand}
globals().update({'p_' + k: v for k, v in PROPS.items()})
