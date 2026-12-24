"""What the rides without an end need on the street: things to steer around, to jump over and that come rolling, the flag of the best ride and the
dayi's moped → assets/models/kit_play_<look>.glb, the same models in the light of every map.

    python tools/bake/kit_play.py --look balat                        # everything in the light of one map
    python tools/bake/kit_play.py --look balat --draft --sheet DIR    # quick pictures for the eye
Sizes and names: HAZARDS in src/game/hazards.js, MOPED in src/render/folk.js. The rider comes from −x (left end), so everything looks to −x; things
that lie across the street are long in y. barrel, melon and the wheel turn about their own middle (origin in the middle, axle along y)."""
import argparse, math, os, sys
import numpy as np
import kit_street_autos as A
import kit_street_parts as P
import kit_street_race as R
import kit_street_things as T
import kit_uludag_rocks as K
import surf as S
import bake as BK
from bake import bake_many, save_kit, show
from kit_street_parts import C, Mat, beam, canvas, loft, mix, rbox, ring, sc, skin, spline, step, turn, write
from look import ROOT, Look
from noise import fbm
from shape import B, Mesh

TAU = 2 * math.pi
GO, WHITE, INK = '#ee4a14', '#f2ede2', '#15181a'      # the one bright colour of the game, its white, its black


def adopt(b, o, **at):
    """Puts a finished model into another one, moved and turned."""
    top = max([0, *b.sm]) + 10; n = len(b.v)
    with b.at(**at):
        M = b.M; b.v += [tuple(float(x) for x in (M @ np.array([*v, 1.0]))[:3]) for v in o.v]; b.anim += list(o.anim)
    b.f += [[n + k for k in f] for f in o.f]; b.mi += [b.mat(o.mats[i]) for i in o.mi]; b.uv += list(o.uv); b.rn += list(o.rn); b.sm += [s + top if s else 0 for s in o.sm]
    b._n = max([getattr(b, '_n', 0), *b.sm]) + 10


def cushion(b, x0, x1, y0, y1, z0, z1, mat, p=3.2, puff=0.0, n=9, m=12, along='y', sag=0.0):
    """Stuffed thing: a rounded body along y (or x), thinner towards its ends, a little fuller in the middle."""
    if along == 'x': f = lambda t, a, k: (x0 + (x1 - x0) * t, a, k); L0, L1, W0, W1 = x0, x1, y0, y1
    else: f = lambda t, a, k: (a, y0 + (y1 - y0) * t, k); L0, L1, W0, W1 = y0, y1, x0, x1
    cw, hw, cz, hh = (W0 + W1) / 2, (W1 - W0) / 2, (z0 + z1) / 2, (z1 - z0) / 2; rows = []
    for i in range(m + 1):
        t = 0.5 - 0.5 * math.cos(math.pi * i / m); e = abs(2 * t - 1); k = max(0.02, (1 - e ** 5.0)) ** 0.36; q = 2 / p; row = []
        for j in range(4 * (n // 2)):
            a = TAU * j / (4 * (n // 2)); s, c = math.sin(a), math.cos(a); w = hw * k * (1 + puff * (1 - e * e)); h = hh * k * (1 + puff * (1 - e * e)); row.append(f(t, cw + w * math.copysign(abs(s) ** q, s), cz + h * math.copysign(abs(c) ** q, c) - sag * (1 - e * e)))
        rows.append(row)
    skin(b, rows, mat, True, (1, 1), flip=along == 'x')


def crate(b, x0, x1, y0, y1, z, h, m, t=0.009, gaps=3):
    """Light wooden box of thin boards with gaps, right from all four sides."""
    hh = (h - 0.010 * (gaps - 1)) / gaps
    for i in range(gaps):
        z0 = z + i * (hh + 0.010); z1 = z0 + hh; [rbox(b, x0, x1, *y, z0, z1, m, 0.0025) for y in ((y0, y0 + t), (y1 - t, y1))]; [b.box(*x, y0 + t, y1 - t, z0, z1, m, 'fb') for x in ((x0, x0 + t), (x1 - t, x1))]
    for x in (x0 + t, x1 - t - 0.022):
        for y in (y0 + t, y1 - t - 0.022): b.box(x, x + 0.022, y, y + 0.022, z, z + h + 0.022, m, 'u')
    b.quad((x0, y0, z + 0.008), (x1, y0, z + 0.008), (x1, y1, z + 0.008), (x0, y1, z + 0.008), m); b.quad((x0, y1, z + 0.007), (x1, y1, z + 0.007), (x1, y0, z + 0.007), (x0, y0, z + 0.007), m)


def sprayed(m, where, color=GO, name=None):
    """The same material with a coat of spray paint. where: function (q) → 0..1"""
    c0 = C(color)
    def f(q):
        s = m.f(q); n = q.fbm(9, 4, 0.6, 5); k = np.clip(where(q) * step(n + 0.25 * q.edge, 0.86, 0.60), 0, 1); s['c'] = mix(s['c'], sc(np.broadcast_to(c0, (q.n, 3)), 0.80 + 0.35 * n), k * 0.93); return s
    o = Mat(name or m.name + '_spray', f, avg=m.avg, rough=m.rough, spec=m.spec); o.soft = m.soft; return o


# ---------------------------------------------------------------------------------------------------- things to steer around
def _hatch(w, h, seed=0, side=1):
    """Diagonal stripes of a road barrier, chipped and dusty."""
    from PIL import ImageDraw
    im = canvas(w, h, WHITE); d = ImageDraw.Draw(im); s = int(h * 0.92)
    for x in range(-2 * h, w + 2 * h, 2 * s): d.polygon([(x, h), (x + s, h), (x + s + side * h, 0), (x + side * h, 0)], fill='#d02a12')
    d.line([(0, 4), (w, 4)], fill='#c9c2b2', width=5); d.line([(0, h - 5), (w, h - 5)], fill='#b9b2a2', width=6); return im


def barrier(name='barrier', seed=301):
    """Road works: two striped boards on timber trestles, warning lamps, sandbags on the feet. 2.4 m wide."""
    b = B(name, seed); wd = P.timber('barrier_wood', '#a9794c', 0.4, 31, 0.0, '#e9e3d5', 0.55); zinc = S.metal('zinc', '#9aa0a3', 0.10, 5, gloss=0.42, bare=True); a = P.printed('barrier_a', _hatch(1920, 176, 1, 1), 0.42, 0.45); c = P.printed('barrier_b', _hatch(1920, 176, 2, -1), 0.42, 0.45); edge = P.plain('barrier_edge', '#d9d2c2', 0.6, 0.3, dirt=0.6)
    for y in (-0.92, 0.92):
        for s in (-1, 1): beam(b, (s * 0.245, y, 0.0), (s * 0.022, y, 0.985), 0.075, 0.045, wd, (0, 1, 0))
        rbox(b, -0.19, 0.19, y - 0.018, y + 0.018, 0.27, 0.335, wd, 0.005); P.cyl(b, (-0.05, y, 0.955), (0.05, y, 0.955), 0.012, zinc, 7)
        for s in (-1, 1): cushion(b, s * 0.245 - 0.10, s * 0.245 + 0.10, y - 0.24, y + 0.20, 0.0, 0.135, P.plain('sandsack', '#b9a988', 0.92, 0.1, vary=0.16, dirt=0.7, grain=0.4), 2.6, 0.06, 7, 8) if (s < 0) == (y > 0) else None
    lean = math.atan2(0.223, 0.985); hz = lambda z: -0.245 + 0.223 * z / 0.985
    for sx, m1, m2 in ((-1, a, c), (1, c, a)):
        for z0, z1, m in ((0.735, 0.965, m1), (0.405, 0.605, m2)):
            x0, x1 = sx * -hz(z0) if sx > 0 else hz(z0), sx * -hz(z1) if sx > 0 else hz(z1); o = 0.026 * sx; q = [(x0 + o, -1.2, z0), (x1 + o, -1.2, z1), (x1 + o, 1.2, z1), (x0 + o, 1.2, z0)]; i = [(x - 0.022 * sx, y, z) for x, y, z in q]
            uv = ((0, 0), (0, 1), (1, 1), (1, 0)); b.face([q[k] for k in ((0, 1, 2, 3) if sx < 0 else (3, 2, 1, 0))][::-1] if sx < 0 else q[::-1], m, [uv[k] for k in (3, 2, 1, 0)], 0.5) if False else None
            F = [q[3], q[0], q[1], q[2]] if sx < 0 else [q[0], q[3], q[2], q[1]]; b.face(F, m, ((0, 0), (1, 0), (1, 1), (0, 1)), 0.5); G = [i[0], i[3], i[2], i[1]] if sx < 0 else [i[3], i[0], i[1], i[2]]; b.face(G, wd, ((0, 0), (2.4, 0), (2.4, 0.2), (0, 0.2)), 0.5)
            for u, v in ((0, 1), (1, 2), (2, 3), (3, 0)): w = (q[u], q[v], i[v], i[u]); b.face(w if sx > 0 else w[::-1], edge)
            for y in (-0.92, 0.92):
                for k in (0.3, 0.7): z = z0 + (z1 - z0) * k; P.spheroid(b, x0 + (x1 - x0) * k + o, y, z, 0.013, zinc, 6, 2, 0.8, False)
    lamp = P.lampglass('barrier_lamp', '#ff9a2a', 7.0, '#f0a030'); blk = P.plain('lamp_body', '#26282b', 0.5, 0.4, 0.2)
    for y in (-0.70, 0.70):
        rbox(b, -0.045, 0.045, y - 0.075, y + 0.075, 0.975, 1.095, blk, 0.014)
        for s in (-1, 1):
            with b.at(x=0.0, y=y, z=1.175, ry=90 * s): turn(b, [(0.094, 0.0), (0.094, 0.026)], blk, 18); turn(b, [(0.086, 0.026), (0.080, 0.040), (0.045, 0.054), (0, 0.058)], lamp, 18); turn(b, [(0.094, 0.026), (0.086, 0.030)], blk, 18)
        if P.night(): b.light(-0.10, y, 1.175, '#ffa23c', 0.5, 0.05)
    b.extras = dict(kind='prop'); return b


def crates(name='crates', seed=302):
    """A greengrocer's boxes stacked in the street, the upper ones full of fruit. 1.5 m wide, 1.1 m deep, 1.15 m high."""
    b = B(name, seed); s = T.Set(); wd = [s.crate, P.timber('crate_b', '#b08a58', 0.45, 6, knots=1.0), P.timber('crate_c', '#d0ae78', 0.25, 7, knots=0.8)]; L, W, H = 0.50, 0.355, 0.265; r = b.r
    # layer: boxes (x, y of the middle, turned, fruit or None)
    lay = [[(-0.36, -0.50, 90, None), (-0.36, 0.0, 90, 'aubergine'), (-0.36, 0.50, 90, None), (0.0, -0.50, 90, None), (0.0, 0.0, 90, None), (0.0, 0.50, 90, None), (0.37, -0.27, 0, None), (0.37, 0.27, 0, 'potato')],
           [(-0.30, -0.44, 90, 'tomato'), (-0.32, 0.36, 86, None), (0.05, -0.46, 92, None), (0.05, 0.05, 90, 'onion'), (0.05, 0.56, 90, 'pepper'), (0.36, -0.22, 4, None)],
           [(-0.26, 0.36, 82, 'orange'), (0.08, -0.38, 96, 'lemon'), (0.36, -0.20, 90, 'quince')], [(0.10, -0.36, 78, 'apple')]]
    rad = dict(aubergine=0.040, potato=0.036, tomato=0.036, onion=0.034, pepper=0.034, orange=0.042, lemon=0.036, quince=0.045, apple=0.038); k = 0
    for i, row in enumerate(lay):
        for x, y, a, f in row:
            with b.at(x=x, y=y, z=i * (H + 0.020), rot=a + float(r.uniform(-2.5, 2.5))):
                h = H if i < 3 else 0.20; crate(b, -L / 2, L / 2, -W / 2, W / 2, 0, h, wd[k % 3]); k += 1
                if f: q = rad[f]; b.quad((-L / 2 + .01, -W / 2 + .01, h - 0.075), (L / 2 - .01, -W / 2 + .01, h - 0.075), (L / 2 - .01, W / 2 - .01, h - 0.075), (-L / 2 + .01, W / 2 - .01, h - 0.075), P.plain('crate_dark', '#2a2018', 0.95, 0.1)); T.heap(b, -L / 2 + 0.015, L / 2 - 0.015, -W / 2 + 0.015, W / 2 - 0.015, h - 0.045, q, [T.fr(f)], 0.045, *((8, 3) if i > 1 else (6, 2)), 1.25 if f == 'aubergine' else 1.0)
    lf = S.leaf('fruitleaf', '#41661f', '#7fa03a')
    for i in range(7): T.leaf_(b, (-0.26 + r.uniform(-.15, .15), 0.36 + r.uniform(-.16, .16), 0.86 + r.uniform(0, .02)), (r.uniform(-1, .2), r.uniform(-1, 1), 0.25), 0.09, 0.04, lf)
    for x, y in ((-0.60, -0.30), (-0.66, 0.24)): P.spheroid(b, x, y, 0.036, 0.040, T.fr('orange'), 9, 4, 1.0, False)      # two that have rolled away
    b.extras = dict(kind='prop'); return b


def sofa(name='sofa', seed=303):
    """An old velvet sofa somebody has put out into the street, with a kilim and a crocheted cushion. 2 m wide; one sits looking uphill."""
    b = B(name, seed); s = T.Set(); vel = P.plain('sofa_velvet', '#8f3b2a', 0.88, 0.18, vary=0.26, dirt=0.45, grain=0.25, scale=5); vel2 = P.plain('sofa_velvet2', '#9c4632', 0.88, 0.18, vary=0.24, dirt=0.35, grain=0.25, scale=6); leg = s.walnut; pip = P.plain('sofa_piping', '#6b2a1d', 0.7, 0.2, dirt=0.4)
    for x in (-0.38, 0.36):
        for y in (-0.88, 0.88): b.tube([(x, y, 0.13), (x * 1.05, y * 1.02, 0.0)], [0.032, 0.020], leg, 8, caps=True)
    rbox(b, -0.43, 0.42, -0.95, 0.95, 0.11, 0.28, vel, 0.035, 'u'); rbox(b, -0.445, -0.425, -0.93, 0.93, 0.115, 0.15, leg, 0.006, '', 'y')
    for y0, y1 in ((-0.78, -0.005), (0.005, 0.78)): cushion(b, -0.47, 0.20, y0, y1, 0.265, 0.445, vel2, 4.2, 0.03, 9, 12); cushion(b, 0.02, 0.29, y0 + 0.01, y1 - 0.01, 0.40, 0.80, vel2, 3.0, 0.05, 9, 12)
    rows = [[(x, y, z) for x, z in ((0.44, 0.20), (0.46, 0.55), (0.445, 0.80), (0.40, 0.865), (0.33, 0.875), (0.25, 0.84), (0.215, 0.76), (0.21, 0.30))] for y in np.linspace(-0.93, 0.93, 9)]; rows = [[(x, y, z + 0.018 * math.sin(math.pi * (y + 0.93) / 1.86) * (z > 0.7)) for x, y, z in r] for r in rows]; skin(b, rows, vel, False, (1, 1), flip=True); [b.face(r[::-1] if f else r, vel) for r, f in ((rows[0], False), (rows[-1], True))]
    for sg in (-1, 1):          # rolled arms
        y = sg * 0.90; pr = [(-0.095, 0.12), (-0.095, 0.42), (-0.115, 0.50), (-0.105, 0.585), (-0.045, 0.635), (0.03, 0.635), (0.09, 0.59), (0.115, 0.52), (0.095, 0.44), (0.09, 0.12)]; rr = [[(x, y + sg * a * k, z if z < 0.45 else 0.50 + (z - 0.50) * k + (0.03 * (x + 0.45))) for a, z in pr] for x, k in ((-0.475, 0.86), (-0.462, 0.96), (-0.44, 1.0), (0.0, 1.0), (0.40, 1.0))]; skin(b, rr, vel, True, (1, 1), flip=sg > 0); b.face(rr[0] if sg > 0 else rr[0][::-1], vel2); b.face(rr[-1][::-1] if sg > 0 else rr[-1], vel); b.tube([(-0.478, y + sg * a * 0.88, 0.50 + (z - 0.50) * 0.88 if z >= 0.45 else z) for a, z in pr], 0.007, pip, 4)
        with b.at(x=-0.479, y=y + sg * 0.0, z=0.535, ry=-90): turn(b, [(0.026, 0.0), (0.020, 0.010), (0, 0.013)], pip, 9)
    ki = P.kilim('sofa_kilim', 5, n=6, m=9); f = lambda u, v: ((0.47 if v < .22 else 0.47), 0, 0)
    path = spline([(-0.49, 0.30), (-0.475, 0.43), (-0.40, 0.462), (-0.15, 0.468), (0.00, 0.50), (0.05, 0.70), (0.12, 0.835), (0.26, 0.885), (0.37, 0.902), (0.462, 0.83), (0.482, 0.55)], 2); m_ = len(path) - 1; P.cloth2(b, lambda u, v: (path[int(round(v * m_))][0] - 0.004, 0.16 + 0.56 * (1 - u) + 0.012 * math.sin(v * 9), path[int(round(v * m_))][1] + 0.006 + 0.006 * math.sin(u * 8 + v * 7)), 6, m_, ki, None, 0.010)
    fr = P.plain('kilim_fringe', '#e6dcc2', 0.9, 0.1); [b.tube([(-0.494, 0.18 + 0.052 * i, 0.305), (-0.498, 0.182 + 0.052 * i, 0.235)], [0.007, 0.004], fr, 4) for i in range(11)]
    with b.at(x=-0.03, y=-0.47, z=0.60, ry=-22, rx=14): im = _crochet(); cushion(b, -0.075, 0.075, -0.20, 0.20, -0.19, 0.19, P.printed('crochet', im, 0.15, 0.85), 2.4, 0.08, 9, 10)
    b.extras = dict(kind='prop'); return b


def _crochet():
    from PIL import ImageDraw
    im = canvas(512, 512, '#efe6d0'); d = ImageDraw.Draw(im)
    for i in range(4):
        for j in range(4):
            x, y = 64 + 128 * i, 64 + 128 * j; a, c, e = [('#c8402c', '#e0a030', '#2f6f7f'), ('#2f6f7f', '#efe6d0', '#c8402c'), ('#e0a030', '#c8402c', '#f6efdc')][(i + 2 * j) % 3]; d.rectangle([x - 60, y - 60, x + 60, y + 60], fill='#efe6d0', outline='#5a4636', width=5); d.rectangle([x - 48, y - 48, x + 48, y + 48], fill=a); d.rectangle([x - 34, y - 34, x + 34, y + 34], fill=c); d.ellipse([x - 22, y - 22, x + 22, y + 22], fill=e); d.ellipse([x - 8, y - 8, x + 8, y + 8], fill='#f6efdc')
    return im


def simit_cart(name='simit_cart', seed=304): b = B(name, seed); adopt(b, T.simit_cart(), rot=-90, y=-0.13); b.extras = dict(kind='prop'); return b


def melonskin(name='melonskin', dark='#1f4a22', pale='#86a860', n=11):
    """Water melon: dark jagged bands from pole to pole on pale green. uv: u around, v from pole to pole."""
    D, A2 = C(dark), C(pale)
    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; o = q.rnd * 37; w = fbm(np.column_stack([u * 9 + o, v * 13, o]).astype(np.float32), 1, 4, 0.6, 3) - 0.5; w2 = fbm(np.column_stack([u * 40 + o, v * 46, o]).astype(np.float32), 1, 3, 0.6, 4) - 0.5; a = 0.5 + 0.5 * np.cos(TAU * (u * n + 0.42 * w + 0.16 * w2)); k = step(a, 0.40, 0.62); c = mix(A2, D, k); c = sc(c, (0.85 + 0.35 * (w + 0.5)) * (0.86 + 0.28 * q.rnd)); pole = step(np.minimum(v, 1 - v), 0.07, 0.0); c = mix(c, C('#c9c08a'), pole * 0.55); c = sc(c, 1 - 0.5 * step(q.ao, 0.12, 0.9)); return dict(c=c, h=w * 0.0012, paint=0.0, rough=0.30)
    return Mat(name, f, avg='#3a5a30', rough=0.30, spec=0.5, coat=0.30)


def melonflesh(name='melonflesh'):
    """The cut side: red, pale towards the rind, black pips in a ring. uv: x, y / radius."""
    def f(q):
        x, y = q.uv[:, 0], q.uv[:, 1]; r = np.hypot(x, y); n = q.fbm(60, 3, 0.6, 3); c = mix(C('#d8282a'), C('#e8504a'), step(n, 0.35, 0.7)); c = mix(c, C('#f0c8b0'), step(r, 0.80, 0.88)); c = mix(c, C('#e6ecc8'), step(r, 0.88, 0.91)); c = mix(c, C('#3f7a35'), step(r, 0.945, 0.965)); a = np.arctan2(y, x); s = np.zeros(q.n)
        for rr, m, o in ((0.42, 9, 0.0), (0.60, 13, 0.3), (0.72, 15, 0.1)): t = (a / TAU * m + o) % 1 - 0.5; s = np.maximum(s, step(np.hypot(t * TAU * rr / m * 2.0, (r - rr)), 0.036, 0.022))
        return dict(c=mix(c, C('#1a1412'), s), h=n * 0.001, paint=0.0, rough=0.22)
    return Mat(name, f, avg='#c8443c', rough=0.22, spec=0.5, coat=0.35)


def ball(b, x, y, z, r, m, n=12, k=7, rx=0, ry=0, rot=0, long=1.08, rnd=None):
    with b.at(x=x, y=y, z=z, rot=rot, rx=rx, ry=ry, scale=(1, 1, long)): P.spheroid(b, 0, 0, 0, r, m, n, k, 1.0, False, rnd)


def melon_cart(name='melon_cart', seed=305):
    """A melon seller's hand cart, heaped with water melons, one cut open. 2 m long, 1.4 m wide."""
    b = B(name, seed); s = T.Set(); wd = P.timber('melon_wood', '#9a6f42', 0.45, 41); bl = P.timber('melon_blue', '#8a6a48', 0.4, 42, 0.0, '#2f6f86', 0.5); rd = P.timber('melon_red', '#8a6a48', 0.4, 43, 0.0, '#b8371f', 0.45); x0, x1, y0, y1, z = -0.96, 0.62, -0.56, 0.56, 0.58; mk = melonskin(); fl = melonflesh(); q = b.r
    for y in (-0.46, 0.46): beam(b, (x0, y, z - 0.04), (1.02, y, z + 0.06), 0.055, 0.065, wd)
    b.tube([(0.98, -0.50, z + 0.055), (0.98, 0.50, z + 0.055)], 0.020, s.oak, 8, caps=True)
    for i in range(8): rbox(b, x0, x1, y0 + 0.14 * i, y0 + 0.14 * i + 0.134, z, z + 0.022, wd, 0.004)
    for y, sg in ((y0, -1), (y1, 1)):
        rbox(b, x0, x1, min(y, y + 0.022 * sg), max(y, y + 0.022 * sg), z + 0.02, z + 0.115, bl, 0.005); rbox(b, x0, x1, min(y, y + 0.022 * sg), max(y, y + 0.022 * sg), z + 0.125, z + 0.22, rd, 0.005)
        for x in (x0 + 0.05, -0.17, x1 - 0.05): rbox(b, x - 0.025, x + 0.025, min(y + 0.022 * sg, y + 0.050 * sg), max(y + 0.022 * sg, y + 0.050 * sg), z - 0.05, z + 0.25, wd, 0.005, '', 'z')
    for x, sg in ((x0, -1), (x1, 1)): rbox(b, min(x, x + .022 * sg), max(x, x + .022 * sg), y0, y1, z + 0.02, z + 0.115, bl, 0.005, '', 'y'); rbox(b, min(x, x + .022 * sg), max(x, x + .022 * sg), y0, y1, z + 0.125, z + 0.22, rd, 0.005, '', 'y')
    iron = P.shine('ironband', '#4b4a4a', 0.4, 4.0, 0.7, rust=0.5); ww = P.timber('melon_wheel', '#8a6036', 0.45, 44, 0.0, '#b8371f', 0.6)
    for y in (y0 - 0.085, y1 + 0.085): T.spoked(b, -0.22, y, 0.36, 0.36, s, ww, iron, 26, 12, 0.055, s.black, True)
    b.tube([(-0.22, y0 - 0.10, 0.36), (-0.22, y1 + 0.10, 0.36)], 0.022, s.black, 7); [beam(b, (-0.22, y, 0.36), (-0.22, y, z - 0.07), 0.07, 0.08, wd, (0, 1, 0)) for y in (-0.44, 0.44)]; [beam(b, (0.46, y, 0.0), (0.46, y, z - 0.03), 0.05, 0.05, wd, (0, 1, 0)) for y in (-0.44, 0.44)]
    straw_ = P.plain('melon_straw', '#c9a55c', 0.95, 0.1, vary=0.3, grain=0.6); b.quad((x0, y0, z + 0.10), (x1, y0, z + 0.10), (x1, y1, z + 0.10), (x0, y1, z + 0.10), straw_)
    R0 = 0.165; k = 0
    for zz, nx, ny, ox in ((z + 0.19, 5, 3, 0.0), (z + 0.43, 4, 2, 0.0), (z + 0.645, 2, 1, -0.05)):
        for i in range(nx):
            for j in range(ny): r = R0 * q.uniform(0.92, 1.06); x = (x0 + x1) / 2 + ox + (i - (nx - 1) / 2) * 0.305 + (0.02 if j % 2 else -0.02); y = (j - (ny - 1) / 2) * 0.345 + q.uniform(-.012, .012); k += 1; ball(b, x, y, zz + q.uniform(-.012, .012), r, mk, 12, 7, q.uniform(35, 145), q.uniform(-40, 40), q.uniform(0, 360))
    with b.at(x=x0 + 0.20, y=0.02, z=z + 0.455, ry=-62, rot=4):          # the half that shows how red they are
        r = 0.168; n = 22; sid = b._sid(); rows = [[(r * math.cos(e) * math.cos(TAU * i / n), r * math.cos(e) * math.sin(TAU * i / n), -r * 1.04 * math.sin(e)) for i in range(n)] for e in np.linspace(math.pi / 2 * 0.98, 0, 6)]
        for j in range(5):
            for i in range(n): c = (i + 1) % n; b.face((rows[j][i], rows[j][c], rows[j + 1][c], rows[j + 1][i]), mk, ((i / n, j / 10), ((i + 1) / n, j / 10), ((i + 1) / n, (j + 1) / 10), (i / n, (j + 1) / 10)), 0.4, False, sid)
        b.face(rows[-1], fl, [(math.cos(TAU * i / n), math.sin(TAU * i / n)) for i in range(n)])
    with b.at(rot=-90, x=x0 - 0.02, y=-0.34): T.price(b, 0, 0, z + 0.26, ('KARPUZ', 'KİLO 9'), 'karpuz', w=0.30, h=0.20)
    b.extras = dict(kind='prop'); return b


def hay(name='hay', seed=306):
    """Straw bales, three layers. 2 m wide, 1 m deep, 1.15 m high."""
    b = B(name, seed); wd = R.W()
    for i, (x, y, z, a) in enumerate(((-0.25, -0.51, 0, 90), (-0.25, 0.51, 0, 91), (0.26, -0.51, 0, 89), (0.26, 0.50, 0, 90), (-0.21, 0.03, 0.375, 88), (0.27, -0.36, 0.375, 93), (0.27, 0.60, 0.375, 92), (0.04, 0.10, 0.75, 72))): R.bale(b, x, y, z, a, wd, 1.0 if i < 6 else 0.92, 0.49, 0.385, 20 + i)
    b.extras = dict(kind='prop'); return b


def rock(name='rock', seed=307):
    """A boulder that has come down onto the trail, with smaller pieces beside it. 1.6 m wide, 0.95 m high."""
    b = B(name, seed); m = K.granite('granite', moss=0.25, soil=0.75); K.rockform(b, 0.02, -0.10, 0.34, 0.60, 0.66, 0.66, m, 71, 3, 17, 0.11, rot=20, low=-0.05); K.rockform(b, -0.14, 0.52, 0.16, 0.36, 0.33, 0.34, m, 74, 2, 13, 0.12, rot=70, low=-0.05)
    for x, y, r, s in ((-0.52, -0.38, 0.13, 81), (-0.50, 0.20, 0.10, 82), (0.40, 0.62, 0.15, 83), (-0.60, 0.62, 0.07, 84), (0.30, -0.78, 0.10, 85)): K.rockform(b, x, y, r * 0.35, r * 1.1, r, r * 0.8, m, s, 1, 9, 0.12, low=-0.05)
    b.extras = dict(kind='prop'); return b


# ---------------------------------------------------------------------------------------------------- things to jump over
def bark_lying(name='bark_lying', a='#8b6f55', d='#3f2d20'):
    """Pine bark of a trunk that lies along y: long flat plates between deep dark cracks, reddish where they have flaked off, dust and scuffs on top."""
    A2, D = C(a), C(d)
    def f(q):
        an = np.arctan2(q.x, q.z - 0.19); u, y = an * 0.19, q.y; w = q.fbm((3, 3, 3), 3, 0.6, 2) - 0.5; X = lambda k, l, s: np.column_stack([u * k + w * 0.5 + s, y * l + s, np.zeros(q.n)]).astype(np.float32); r1 = fbm(X(19, 3.4, 3.1), 1, 4, 0.55, 5, ridged=True); r2 = fbm(X(46, 9.0, 7.7), 1, 3, 0.55, 6, ridged=True); n = q.fbm(30, 3, 0.6, 7); big = q.fbm(1.6, 4, 0.6, 8); crack = np.clip(step(r1, 0.62, 0.86) + 0.45 * step(r2, 0.70, 0.90), 0, 1)
        c = mix(A2 * 0.86, C('#a58a6c'), step(big + 0.3 * (n - 0.5), 0.35, 0.70)); c = mix(c, C('#9a5a38'), step(q.fbm(5.5, 4, 0.62, 9), 0.60, 0.72) * 0.65); c = sc(c, 0.72 + 0.56 * n); c = mix(c, D * 0.75, crack * 0.92); c = mix(c, sc(np.broadcast_to(C('#b3a487'), (q.n, 3)), 0.8 + 0.4 * n), step(q.NG[:, 2], 0.55, 0.95) * 0.28 * (1 - crack)); return dict(c=sc(c, 1 - 0.45 * step(q.ao, 0.15, 0.95)), h=0.010 * (1 - crack) + 0.002 * n, paint=0.0, rough=0.92)
    return Mat(name, f, avg='#7a6148', rough=0.92, spec=0.12)


def log(name='log', seed=308):
    """A trunk across the whole lane, 4.3 m, wedged with stones; three sprayed arrows say: jump."""
    b = B(name, seed); bark = bark_lying(); bk = sprayed(bark, _chev, GO, 'log_spray'); en = K.rings()
    with b.at(rot=90): K.trunk_x(b, -2.12, 2.14, 0.0, 0.185, 0.205, 0.180, bk, en, 95, 14, 10, wob=0.012); b.tube([(1.2, -0.10, 0.30), (1.27, -0.18, 0.44)], [0.045, 0.030], bark, 7, True); b.tube([(-1.45, 0.08, 0.30), (-1.52, 0.16, 0.40)], [0.040, 0.028], bark, 7, True)
    m = K.granite('granite', moss=0.25, soil=0.75)
    for y, x, r in ((-1.7, -0.25, 0.085), (-1.62, 0.26, 0.10), (1.55, -0.26, 0.095), (1.66, 0.25, 0.08), (0.05, 0.27, 0.075)): K.rockform(b, x, y, r * 0.4, r * 1.2, r, r, m, int(200 + 40 * y), 1, 9, 0.12, low=-0.05)
    b.extras = dict(kind='prop'); return b


def _chev(q, ys=(-1.15, 0.0, 1.15), w=0.16):
    """Upward arrows on the side that the rider sees."""
    o = np.zeros(q.n)
    for y in ys:
        d = np.abs(q.y - y)
        for z in (0.10, 0.215): o = np.maximum(o, step(np.abs(q.z - (z + 0.10 - d * 0.62)), 0.036, 0.026) * step(d, w, w - 0.015))
    return o * step(q.NG[:, 0], 0.05, -0.15)


def sandbags(name='sandbags', seed=309):
    """Two rows of sandbags across the lane, 4.3 m wide, 0.4 m high; the bags in the middle are sprayed."""
    b = B(name, seed); q = b.r; cs = [T.sackcloth('bag_a', '#b89a68'), T.sackcloth('bag_b', '#c7ad7c'), T.sackcloth('bag_c', '#a58a5a')]; tie = P.plain('rope', '#b79a6a', 0.9, 0.1, grain=0.5); cs = [sprayed(m, _chevs, GO, m.name + 's') for m in cs]
    def bag(x, y, z, a, m, L=0.56, W=0.40, H=0.20):
        with b.at(x=x, y=y, z=z, rot=a + q.uniform(-4, 4)): cushion(b, -W / 2, W / 2, -L / 2, L / 2, 0, H, m, 2.7, 0.07, 9, 11, sag=0.006); e = L / 2 * 0.985; [b.tube([(-W * 0.22, s * e, H * 0.52), (0, s * (e + 0.012), H * 0.50), (W * 0.22, s * e, H * 0.52)], 0.008, tie, 4) for s in (-1, 1)]
    for i in range(8): bag(0.015 * math.sin(i * 2.4), -1.88 + 0.538 * i, 0.0, 0, cs[i % 3], 0.57, 0.46, 0.215)
    for i in range(7): bag(0.012 * math.cos(i * 1.9), -1.60 + 0.535 * i, 0.190, 0, cs[(i + 1) % 3], 0.57, 0.41, 0.205)
    b.extras = dict(kind='prop'); return b


def _chevs(q): return _chev(q, (-1.07, 0.0, 1.07), 0.17)


# ---------------------------------------------------------------------------------------------------- soft things
def cone(name='cone', seed=310):
    """Rubber cone with two white bands, 0.7 m."""
    b = B(name, seed); o = P.plain('cone_o', '#ee4a14', 0.55, 0.4, 0.1, vary=0.12, dirt=0.5, scale=6); w = P.plain('cone_w', '#efece2', 0.45, 0.4, 0.1, dirt=0.45, scale=6); k = P.plain('cone_k', '#2b2c2f', 0.8, 0.2, dirt=0.7); q = P.rrect(-0.19, 0.19, -0.19, 0.19, 0.04, 3)
    P.sweep(b, [(0, 0, 0.0), (0, 0, 0.032)], [(-y, x) for x, y in q][::1], k, up=(1, 0, 0)) if False else None
    rbox(b, -0.19, 0.19, -0.19, 0.19, 0.0, 0.035, k, 0.012, 'u'); p = lambda h: 0.128 - 0.100 * h / 0.70
    turn(b, [(0.150, 0.034), (0.140, 0.050), (p(0.06), 0.060), (p(0.25), 0.25), (p(0.25) + 0.002, 0.252, w), (p(0.38) + 0.002, 0.38, w), (p(0.38), 0.382), (p(0.47), 0.47), (p(0.47) + 0.002, 0.472, w), (p(0.555) + 0.002, 0.555, w), (p(0.555), 0.557), (p(0.69), 0.69), (0.024, 0.705), (0.014, 0.700), (0, 0.66)], o, 18)
    b.extras = dict(kind='prop'); return b


def stools(name='stools', seed=311):
    """A small table with tea and two low stools of a tea house."""
    b = B(name, seed); s = T.Set(); h = 0.42; br = P.shine('tray', '#b98a3a', 0.24, 2.6, 0.35); t = T.Set().red
    for i in range(3): a = TAU * i / 3 + 0.4; b.tube([(0.20 * math.cos(a), 0.20 * math.sin(a), 0), (0.05 * math.cos(a), 0.05 * math.sin(a), h * 0.55), (0.17 * math.cos(a), 0.17 * math.sin(a), h - 0.01)], 0.013, s.walnut, 6, caps=True)
    turn(b, [(0, h - 0.012), (0.255, h - 0.008), (0.285, h + 0.018), (0.278, h + 0.021), (0.250, h + 0.002), (0, h + 0.002)], br, 26); T.tea(b, -0.10, -0.06, h + 0.002, s); T.tea(b, 0.09, 0.10, h + 0.002, s, 0.5)
    turn_ = [(0.040, 0), (0.044, 0.006), (0.036, 0.034), (0.040, 0.038), (0.034, 0.036), (0, 0.012)]; T.turn_at(b, 0.06, -0.12, h + 0.002, turn_, s.china, 10); [rbox(b, 0.045 + .02 * i, 0.060 + .02 * i, -0.13 + 0.012 * i, -0.115 + 0.012 * i, h + 0.026, h + 0.041, s.white, 0.002, 'u') for i in range(2)]
    with b.at(x=-0.14, y=-0.44, rot=14): T.stool(b, s)
    with b.at(x=0.12, y=0.45, rot=-18): T.stool(b, s)
    b.extras = dict(kind='prop'); return b


# ---------------------------------------------------------------------------------------------------- things that roll (origin in the middle, axle along y)
def barrel(name='barrel', seed=312):
    """Steel drum, 0.6 m, with two rolling hoops; blue paint, dents, rust."""
    b = B(name, seed); base, wh = C('#2f6888'), C(WHITE)
    def f(q):
        a = np.arctan2(q.z, q.x); u = a * 0.29; n = fbm(np.column_stack([np.cos(a) * 2, np.sin(a) * 2, q.y * 3]).astype(np.float32), 1, 5, 0.62, 4); fi = q.fbm(60, 3, 0.6, 5); c = sc(np.broadcast_to(base, (q.n, 3)), 0.86 + 0.28 * n); band = step(np.abs(q.y), 0.105, 0.098) * step(np.hypot(q.x, q.z), 0.2, 0.25); c = mix(c, wh * 0.95, band); t = q.fbm(5, 5, 0.66, 7) + 0.14 * q.edge + 0.10 * q.ao; k = step(t, 0.66, 0.70); halo = step(t, 0.58, 0.66) * 0.6; c = mix(c, c * C('#c08a5c'), halo); c = mix(c, mix(C('#5a2d18'), C('#a05a2c'), step(fi, 0.35, 0.65)), k); sr = step(fbm(np.column_stack([u * 1.0, q.y * 30, q.z * 0]).astype(np.float32), 1, 3, 0.6, 9), 0.66, 0.72) * 0.5; c = mix(c, C('#9aa0a3') * 0.8, sr * (1 - k)); return dict(c=c, h=0.001 * k * fi, paint=0.0, rough=np.clip(0.42 + 0.4 * k, 0, 0.9))
    m = Mat('drum', f, avg=base, rough=0.42, spec=0.6, coat=0.15); r, L = 0.283, 0.44; pr = [(0, -L + 0.012), (r - 0.022, -L + 0.012), (r - 0.018, -L), (r + 0.010, -L), (r + 0.012, -L + 0.018), (r, -L + 0.030)]; pr += [(r, -0.165), (r + 0.016, -0.150), (r + 0.016, -0.138), (r, -0.123), (r, 0.123), (r + 0.016, 0.138), (r + 0.016, 0.150), (r, 0.165)]; pr += [(x, -h) for x, h in pr[:6][::-1]]
    with b.at(rx=90): turn(b, pr, m, 30); [turn_plug(b, x, y, s) for x, y, s in ((0.15, 0.08, 1), (-0.17, -0.05, 1), (0.15, 0.08, -1))]
    b.extras = dict(kind='prop'); return b


def turn_plug(b, x, y, s):
    m = P.plain('drum_plug', '#3a3d40', 0.45, 0.5, dirt=0.5)
    with b.at(x=x, y=y, z=0.428 * s, rx=0 if s > 0 else 180): turn(b, [(0.034, 0), (0.034, 0.012), (0.020, 0.016), (0, 0.016)], m, 10)


def melon(name='melon', seed=313):
    b = B(name, seed)
    with b.at(rx=90): ball(b, 0, 0, 0, 0.180, melonskin(), 22, 13, long=1.06, rnd=0.45)
    st = P.plain('melon_stem', '#8a7a3c', 0.8, 0.2)
    with b.at(rx=90): b.tube([(0, 0, 0.186), (0.006, 0.004, 0.205), (0.022, 0.010, 0.215)], [0.008, 0.006, 0.004], st, 5, True)
    b.extras = dict(kind='prop'); return b


# ---------------------------------------------------------------------------------------------------- the best ride so far
def flag(name='flag', seed=314):
    """Pole with a flag, 2.6 m: here ended the best ride. The cloth is orange with a white chequered hem."""
    from PIL import ImageDraw
    b = B(name, seed); pole = P.plain('flag_pole', '#ece7da', 0.4, 0.5, 0.3, dirt=0.4); k = P.rubber('flag_foot', '#2a2b2e', 0, 0.2); im = canvas(900, 560, GO); d = ImageDraw.Draw(im); c = 70
    for i in range(3):
        for j in range(8): d.rectangle([900 - 210 + i * c, j * c, 900 - 210 + i * c + c, j * c + c], fill=WHITE if (i + j) % 2 else INK)
    P.glyph(im, 'mountain', (150, 120, 540, 450), WHITE); m = P.printed('flag_cloth', im, 0.10, 0.85); m.soft = 0.35
    turn(b, [(0.21, 0.0), (0.225, 0.03), (0.215, 0.075), (0.15, 0.105), (0.055, 0.110), (0.050, 0.17), (0.030, 0.18), (0, 0.18)], k, 18); b.tube([(0, 0, 0.10), (0, 0, 2.60)], [0.019, 0.015], pole, 9, caps=True); P.spheroid(b, 0, 0, 2.62, 0.030, P.shine('brass', '#b9852c', 0.26, 2.6, 0.4), 10, 5, 1.0, False)
    X = lambda u, v: (0.018 + 0.86 * u, 0.055 * math.sin(u * 5.2 + v * 0.7) * u, 1.98 + 0.56 * v - 0.055 * u * u + 0.012 * math.sin(u * 7))
    with b.moving(wind=lambda p: min(1.0, 0.75 * max(0, p[0]) / 0.86)): P.cloth2(b, X, 9, 5, m, None, 0.005)
    [T.turn_at(b, 0, 0, z, [(0.022, -0.012), (0.026, 0.0), (0.022, 0.012)], P.plain('flag_ring', '#b9bdbf', 0.3, 0.6), 9) for z in (2.02, 2.50)]
    b.extras = dict(kind='prop'); return b


# ---------------------------------------------------------------------------------------------------- the moped (looks to +x)
MOPED = dict(r=0.28, rear=-0.50, front=0.64, seat=(-0.20, 0.76), grip=(0.30, 1.03, 0.29), peg=(0.17, 0.29, 0.19), head=(0.40, 0.86), rake=0.36)
BLUE = '#1f5f7d'


def _paint(name, color, seed=0):
    m = P.carpaint(name, color, 0.0, None, None, 0.38, 0.22, 0.26, seed, 0.12, 0.45); m.coat = 0.20; m.spec = 0.6; return m


def _metal():
    """Fittings of an old moped: chrome that has seen some winters, so it mirrors softly."""
    m = A.M(); m.chrome = P.shine('chrome_old', '#5d6063', 0.22, 3.0, 0.60, rust=0.12); return m


def moped(name='moped', seed=321):
    """The dayi's old moped: pressed frame, long bench, crate of slippers behind it. Origin: on the street between the wheels."""
    b = B(name, seed); m = _metal(); s = T.Set(); fr = _paint('moped_paint', BLUE, 5); cr = _paint('moped_cream', '#e9dfc6', 6); r = MOPED['r']; xr, xf = MOPED['rear'], MOPED['front']; hx, hz = MOPED['head']; rub = P.plain('moped_black', '#232326', 0.62, 0.35, dirt=0.5); st = P.plain('moped_seat', '#2a211d', 0.48, 0.5, 0.25, vary=0.15); alu = P.shine('moped_alu', '#5b5e60', 0.36, 2.6, 0.75)
    # frame: one tube from the steering head down and back to the axle, a second one under the bench
    b.tube([(hx - 0.045, 0, hz + 0.075), (hx + 0.030, 0, hz - 0.125)], 0.030, fr, 12, caps=True); b.tube(spline([(hx - 0.005, 0, hz - 0.045), (0.26, 0, 0.66), (0.12, 0, 0.50), (-0.06, 0, 0.435), (-0.22, 0, 0.44)], 4), 0.030, fr, 10); b.tube(spline([(-0.05, 0, 0.44), (-0.17, 0, 0.60), (-0.36, 0, 0.665), (-0.66, 0, 0.675)], 4), 0.022, fr, 8)
    for sy in (-1, 1): b.tube([(-0.16, sy * 0.055, 0.42), (-0.33, sy * 0.085, 0.335), (xr, sy * 0.088, r)], 0.015, fr, 8, caps=True); b.tube([(-0.36, sy * 0.060, 0.655), (-0.72, sy * 0.080, 0.690)], 0.011, m.chrome, 7, caps=True)
    # shocks: chrome springs around dark rods
    for sy in (-1, 1):
        p, q = np.array((xr + 0.02, sy * 0.105, r + 0.045)), np.array((-0.40, sy * 0.098, 0.655)); b.tube([p, q], 0.010, m.black, 7, caps=True); d = q - p; L = np.linalg.norm(d); d /= L; u = np.cross(d, (0, 1, 0)); u /= np.linalg.norm(u); v = np.cross(d, u); h = [p + d * (0.05 + (L - 0.12) * t) + (u * math.cos(TAU * 8 * t) + v * math.sin(TAU * 8 * t)) * 0.021 for t in np.linspace(0, 1, 65)]; b.tube(h, 0.0048, m.chrome, 5); b.tube([q - d * 0.075, q - d * 0.01], 0.025, fr, 10, caps=True)
    # tank: a drop between head and bench, cream sides with a line, filler cap
    sec = [(0.345, 0.700, 0.020, 0.030), (0.325, 0.705, 0.060, 0.058), (0.27, 0.708, 0.094, 0.082), (0.18, 0.700, 0.112, 0.093), (0.08, 0.684, 0.108, 0.088), (0.00, 0.668, 0.086, 0.072), (-0.055, 0.655, 0.058, 0.050), (-0.085, 0.650, 0.020, 0.022)]; loft(b, [ring(x, 0, z, w, h, 2.25, 18) for x, z, w, h in sec][::-1], fr)
    for sy in (-1, 1):
        def pad(u, v, sy=sy): x = 0.275 - 0.225 * u; i = np.interp(x, [q[0] for q in sec[::-1]], range(len(sec))); z0 = np.interp(x, [q[0] for q in sec[::-1]], [q[1] for q in sec[::-1]]); w = np.interp(x, [q[0] for q in sec[::-1]], [q[2] for q in sec[::-1]]); h = np.interp(x, [q[0] for q in sec[::-1]], [q[3] for q in sec[::-1]]); a = (v - 0.5) * 1.15 * math.sin(math.pi * min(1, max(0.0, 0.10 + 0.80 * u))) ** 0.6; return (x, sy * (w * abs(math.cos(a)) ** (2 / 2.25) + 0.0035), z0 - 0.004 + h * math.copysign(abs(math.sin(a)) ** (2 / 2.25), a))
        P.cloth2(b, (lambda u, v, pad=pad, sy=sy: pad(u if sy > 0 else 1 - u, v)), 8, 5, cr, None, 0.002)
    with b.at(x=0.175, z=0.790): turn(b, [(0.034, -0.004), (0.036, 0.010), (0.030, 0.018), (0.012, 0.021), (0, 0.021)], m.chrome, 16)
    # bench with a chrome strip and piping
    sec = [(-0.555, 0.735, 0.060, 0.022), (-0.545, 0.737, 0.098, 0.034), (-0.50, 0.738, 0.118, 0.041), (-0.36, 0.728, 0.122, 0.040), (-0.20, 0.718, 0.118, 0.042), (-0.06, 0.716, 0.098, 0.040), (0.015, 0.712, 0.074, 0.032), (0.035, 0.710, 0.040, 0.018)]; loft(b, [ring(x, 0, z, w, h, 3.0, 16) for x, z, w, h in sec], st)
    for sy in (-1, 1): b.tube([(x, sy * (w + 0.002), z - h * 0.45) for x, z, w, h in sec[1:-1]], 0.0055, m.chrome, 5)
    for x in np.linspace(-0.47, -0.05, 8): w, zz, h = (np.interp(x, [q[0] for q in sec], [q[k] for q in sec]) for k in (2, 1, 3)); b.tube([(x, -w * 0.86, zz + h * 0.72), (x, -w * 0.45, zz + h * 0.985), (x, w * 0.45, zz + h * 0.985), (x, w * 0.86, zz + h * 0.72)], 0.0035, P.plain('seat_seam', '#120e0d', 0.6, 0.3), 4)
    # side covers with a round reflector; tool box
    for sy in (-1, 1):
        rows = [ring(x, sy * 0.062, z, w, h, 2.6, 12) for x, z, w, h in ((-0.415, 0.555, 0.016, 0.035), (-0.395, 0.555, 0.040, 0.070), (-0.32, 0.552, 0.052, 0.088), (-0.22, 0.545, 0.050, 0.082), (-0.165, 0.535, 0.034, 0.055), (-0.150, 0.530, 0.012, 0.025))]; loft(b, rows, cr)
        with b.at(x=-0.30, y=sy * 0.1145, z=0.560, rx=90 if sy < 0 else -90): turn(b, [(0.026, 0.0), (0.024, 0.007), (0, 0.009)], m.amber, 12)
    # engine: crankcase, fins, carburettor, cover, kick pedals, exhaust on the right (builder −y)
    loft(b, [ring(x, 0, z, w, h, 2.8, 12) for x, z, w, h in ((-0.17, 0.315, 0.045, 0.060), (-0.145, 0.315, 0.075, 0.095), (-0.02, 0.310, 0.085, 0.108), (0.085, 0.310, 0.075, 0.092), (0.110, 0.312, 0.045, 0.055))], alu)
    for i in range(8): x = 0.110 + 0.024 * i; loft(b, [ring(q, 0, 0.350 + 0.010 * i, 0.062 - 0.0015 * i, 0.066 - 0.0015 * i, 3.2, 12) for q in (x, x + 0.009)], alu)
    b.tube([(0.10, 0, 0.345), (0.305, 0, 0.425)], 0.041, m.dull, 10, caps=True); b.tube([(0.300, 0, 0.424), (0.345, 0, 0.440)], [0.022, 0.012], P.plain('plug', '#e9e4d8', 0.3, 0.5), 8, caps=True); b.tube(spline([(0.340, 0, 0.438), (0.36, 0.02, 0.50), (0.28, 0.05, 0.56), (0.12, 0.04, 0.53)], 3), 0.0045, m.black, 5)
    with b.at(x=-0.015, y=-0.086, z=0.312, rx=90): turn(b, [(0.082, 0.0), (0.078, 0.016), (0.050, 0.026), (0.018, 0.028), (0, 0.028)], m.chrome, 20)
    with b.at(x=-0.035, y=0.086, z=0.312, rx=-90): turn(b, [(0.074, 0.0), (0.070, 0.014), (0.030, 0.022), (0, 0.022)], alu, 18)
    rbox(b, -0.50, -0.04, 0.094, 0.112, 0.262, 0.345, cr, 0.009)          # chain cover
    loft(b, [ring(x, -0.045, 0.462, w, w, 2.0, 10) for x, w in ((-0.02, 0.018), (0.0, 0.030), (0.045, 0.030), (0.062, 0.022))], m.dull)
    b.tube(spline([(0.150, -0.045, 0.315), (0.155, -0.110, 0.235), (0.08, -0.135, 0.185), (-0.10, -0.138, 0.178), (-0.26, -0.140, 0.190)], 3), 0.014, m.chrome, 8); b.tube([(-0.235, -0.140, 0.189), (-0.265, -0.141, 0.191), (-0.62, -0.147, 0.222), (-0.655, -0.148, 0.225)], [0.016, 0.031, 0.036, 0.022], m.chrome, 14, caps=True); b.tube([(-0.655, -0.148, 0.225), (-0.70, -0.148, 0.229)], 0.012, m.dull, 8, caps=True)
    b.tube([(-0.02, -0.17, 0.200), (0.085, -0.19, 0.215)], 0.009, m.dull, 6)
    for sy in (-1, 1): b.tube([(0.02, sy * 0.05, 0.262), (0.145, sy * 0.120, 0.262), (0.165, sy * 0.135, 0.265)], 0.011, m.dull, 7, caps=True); b.tube([(0.165, sy * 0.125, 0.268), (0.170, sy * 0.250, 0.272)], 0.018, rub, 9, caps=True)
    b.tube([(-0.12, -0.085, 0.235), (-0.27, -0.125, 0.125)], 0.010, m.dull, 6, caps=True); b.tube([(-0.12, 0.085, 0.235), (-0.27, 0.125, 0.125)], 0.010, m.dull, 6, caps=True); b.tube([(-0.262, -0.15, 0.130), (-0.262, 0.15, 0.130)], 0.009, m.dull, 6, caps=True)          # stand, folded up
    # rear mudguard, tail lamp, plate without a number
    guard(b, xr, r, r + 0.034, 8, 176, fr, 0.054, 17); b.tube([(-0.80, 0, 0.42), (-0.735, 0, 0.505)], 0.011, m.dull, 6)
    with b.at(x=-0.815, z=0.455, ry=-90): turn(b, [(0.040, -0.020), (0.042, 0.004), (0.036, 0.016), (0, 0.022)], m.red, 14); turn(b, [(0.046, -0.024), (0.046, 0.002), (0.040, 0.004)], m.chrome, 14)
    M4 = np.eye(4); M4[:3, 0], M4[:3, 1], M4[:3, 2], M4[:3, 3] = (0, -1, 0), (1, 0, 0), (0, 0, 1), (-0.812, 0, 0.345)
    with b.at(m=M4): rbox(b, -0.095, 0.095, -0.004, 0.004, -0.050, 0.050, P.plain('plate_blank', '#ece8dc', 0.4, 0.5, dirt=0.5), 0.004)
    # carrier with a market crate, full of slippers
    for sy in (-1, 1): b.tube([(-0.52, sy * 0.10, 0.700), (-0.92, sy * 0.10, 0.700)], 0.009, m.chrome, 6, caps=True); b.tube([(-0.86, sy * 0.10, 0.698), (xr - 0.02, sy * 0.105, r + 0.05)], 0.008, m.chrome, 6)
    for x in (-0.60, -0.74, -0.90): b.tube([(x, -0.10, 0.700), (x, 0.10, 0.700)], 0.007, m.chrome, 6)
    x0, x1, y0, y1, z, h = -0.93, -0.58, -0.225, 0.225, 0.712, 0.235; tb = P.plain('moped_crate', GO, 0.45, 0.4, 0.15, vary=0.08, dirt=0.4); lattice(b, x0, x1, y0, y1, z, h, tb)
    slip = [P.plain('slip_' + k, c, 0.6, 0.3, dirt=0.3) for k, c in (('a', '#2f7fa8'), ('b', '#efe6d0'), ('c', '#b8322a'), ('d', '#3f8f5a'))]; q = np.random.default_rng(7)
    for i in range(15):
        lx = -0.755 + q.uniform(-0.11, 0.11); ly = q.uniform(-0.15, 0.15); lz = z + 0.115 + 0.010 * i
        with b.at(x=lx, y=ly, z=lz, rot=q.uniform(0, 360), rx=q.uniform(-38, 38), ry=q.uniform(-38, 38)): slipper(b, slip[i % 4], rub)
    b.tube([(x0 - 0.004, -0.02, z + 0.05), (x0 - 0.012, 0.0, z + h * 0.6), (-0.82, 0.03, z + h + 0.10), (-0.66, 0.02, z + h + 0.095), (x1 + 0.006, 0.0, z + h * 0.6), (x1 + 0.02, 0, z - 0.01)], 0.007, rub, 5)
    b.extras = dict(kind='vehicle'); return b


def guard(b, x, z, g, a0, a1, m, w, n):
    """Mudguard of rolled sheet, right from outside and from below, with a rolled edge."""
    k = np.radians(np.linspace(a0, a1, n)); sec = ((-w, 0.014), (-w * 0.92, 0.004), (-w * 0.5, 0.0), (0, -0.003), (w * 0.5, 0.0), (w * 0.92, 0.004), (w, 0.014)); o = [[(x + (g - e) * math.cos(a), y, z + (g - e) * math.sin(a)) for y, e in sec] for a in k]; i = [[(x + (g - e - 0.004) * math.cos(a), y * 0.985, z + (g - e - 0.004) * math.sin(a)) for y, e in sec] for a in k]
    skin(b, o, m); skin(b, i, m, flip=True)
    for j in (0, -1): b.face((o[j] + i[j][::-1])[::1 if j else -1], m)
    for s in (0, -1): skin(b, [[p[s] for p in o], [p[s] for p in i]], m, flip=s == 0)


def lattice(b, x0, x1, y0, y1, z, h, m):
    """Plastic market crate with open sides."""
    t = 0.012; rbox(b, x0, x1, y0, y1, z, z + 0.014, m, 0.004)
    for a, c, e, g in ((x0, x1, y0, y0 + t), (x0, x1, y1 - t, y1), (x0, x0 + t, y0, y1), (x1 - t, x1, y0, y1)):
        for z0, z1 in ((0.0, 0.040), (0.090, 0.110), (0.155, 0.172), (h - 0.034, h)): rbox(b, a, c, e, g, z + z0, z + z1, m, 0.003, '', 'x' if c - a > g - e else 'y')
        L = (c - a) if c - a > g - e else (g - e); n = max(3, int(L / 0.065))
        for i in range(n + 1):
            k = i / n; w = 0.007 if 0 < i < n else 0.011
            if c - a > g - e: x = a + w + (c - a - 2 * w) * k; b.box(x - w, x + w, e, g, z, z + h - 0.004, m, 'tu')
            else: y = e + w + (g - e - 2 * w) * k; b.box(a, c, y - w, y + w, z, z + h - 0.004, m, 'tu')


def slipper(b, m, sole, L=0.25):
    """Bathroom slipper: sole and a band over the toes."""
    q = [(-0.5, 0.0, 0.030), (-0.46, 0.0, 0.040), (-0.2, 0.0, 0.040), (0.08, 0.0, 0.045), (0.32, 0.004, 0.050), (0.44, 0.005, 0.040), (0.5, 0.004, 0.022)]; up, lo = [(x * L, c + w) for x, c, w in q], [(x * L, c - w) for x, c, w in q]; o = lo + up[::-1]; b.prism([(x, y) for x, y in o], 0.0, 0.020, m, axis='z')
    rows = [[(x * L, w * 1.05 * math.cos(a), 0.012 + 0.046 * math.sin(a) * k) for a in np.linspace(0, math.pi, 8)] for x, w, k in ((0.02, 0.046, 1.12), (0.16, 0.049, 1.05), (0.30, 0.051, 0.86))]; skin(b, rows, m, two=True)


def moped_fork(name='moped_fork', seed=322):
    """Everything that turns with the handlebars. Origin: steering head; same axes as the moped."""
    b = B(name, seed); m = _metal(); fr = _paint('moped_paint', BLUE, 5); hx, hz = MOPED['head']; r = MOPED['r']; ax, az = MOPED['front'] - hx, r - hz; rub = P.plain('moped_black', '#232326', 0.62, 0.35, dirt=0.5); gx, gz, gy = MOPED['grip'][0] - hx, MOPED['grip'][1] - hz, MOPED['grip'][2]; k = MOPED['rake']; D = np.array((math.sin(k), 0, -math.cos(k)))
    P0 = lambda t, y, o=0.0: tuple(D * t + np.array((math.cos(k) * o, y, math.sin(k) * o)))
    for t in (-0.085, 0.135): loft_plate(b, P0(t, 0), D, 0.098, 0.034, 0.018, fr)          # upper and lower yoke
    for sy in (-1, 1):
        y = sy * 0.078; b.tube([P0(-0.095, y, 0.02), P0(0.30, y, 0.02)], 0.0165, m.chrome, 10, caps=True); b.tube([P0(0.275, y, 0.02), P0(0.30, y, 0.02), (ax - 0.028, y, az + 0.055), (ax, y, az)], [0.0235, 0.0235, 0.022, 0.019], fr, 11, caps=True); b.tube([P0(0.150, y, 0.02), P0(0.275, y, 0.02)], [0.024, 0.021], rub, 10); [b.tube([P0(0.160 + 0.022 * i, y, 0.02), P0(0.168 + 0.022 * i, y, 0.02)], 0.0265, rub, 10) for i in range(5)]
        with b.at(x=ax, y=y + sy * 0.018, z=az, rx=90 if sy < 0 else -90): turn(b, [(0.014, 0), (0.014, 0.010), (0, 0.014)], m.chrome, 6, sharp=True)
    # mudguard: chrome, close around the wheel, with stays
    g = r + 0.026; guard(b, ax, az, g, 18, 158, fr, 0.050, 15)
    for sy in (-1, 1): b.tube([(ax + g * 0.93 * math.cos(math.radians(150)), sy * 0.050, az + g * 0.93 * math.sin(math.radians(150))), (ax, sy * 0.066, az)], 0.005, m.chrome, 5)
    # headlamp in its shell, speedometer
    with b.at(x=0.082, z=0.045, ry=90 - 4):
        turn(b, [(0.0, -0.118), (0.040, -0.108), (0.072, -0.070), (0.086, -0.015), (0.088, 0.010)], fr, 20); turn(b, [(0.088, 0.008), (0.094, 0.010), (0.094, 0.026), (0.082, 0.032)], m.chrome, 20)
        with b.at(rot=90): turn(b, [(0.082, 0.030), (0.045, 0.046), (0, 0.052)], P.lampglass('moped_lamp', '#ffe7b8', 9.0, '#eef3f5') if P.night() else m.head(0.082), 20)
    for sy in (-1, 1): b.tube([(0.050, sy * 0.090, 0.030), (0.020, sy * 0.082, 0.020)], 0.010, m.chrome, 6, caps=True)
    with b.at(x=-0.020, z=0.118, ry=-24): turn(b, [(0.030, -0.03), (0.040, -0.008), (0.040, 0.012), (0.035, 0.016)], m.chrome, 16); turn(b, [(0.035, 0.014), (0, 0.016)], P.printed('moped_dial', _dial(), 0.05, 0.2, 0.6) if False else m.white, 16)
    # handlebars, grips, levers, mirrors, cables
    bar = spline([(gx - 0.075, -gy - 0.035, gz - 0.006), (gx + 0.005, -gy + 0.045, gz + 0.004), (-0.035, -0.130, gz + 0.018), (-0.012, -0.055, gz - 0.045), (-0.010, 0.055, gz - 0.045), (-0.035, 0.130, gz + 0.018), (gx + 0.005, gy - 0.045, gz + 0.004), (gx - 0.075, gy + 0.035, gz - 0.006)], 5); b.tube(bar, 0.0115, m.chrome, 9, caps=True)
    for sy in (-1, 1):
        p, q = np.array((gx + 0.030, sy * (gy - 0.058), gz + 0.005)), np.array((gx - 0.070, sy * (gy + 0.038), gz - 0.006)); b.tube([p, p + (q - p) * 0.05, p + (q - p) * 0.95, q], [0.0195, 0.0170, 0.0170, 0.0185], rub, 10, caps=True); [b.tube([p + (q - p) * t, p + (q - p) * (t + 0.03)], 0.0188, rub, 10) for t in np.linspace(0.12, 0.88, 7)]
        rbox(b, gx + 0.028, gx + 0.060, min(sy * (gy - 0.105), sy * (gy - 0.070)), max(sy * (gy - 0.105), sy * (gy - 0.070)), gz - 0.012, gz + 0.022, m.dull, 0.005); b.tube(spline([(gx + 0.052, sy * (gy - 0.085), gz + 0.004), (gx + 0.066, sy * (gy - 0.045), gz + 0.002), (gx + 0.018, sy * (gy + 0.030), gz - 0.006)], 4), [0.0060] * 9, m.chrome, 6, caps=True)
        b.tube([(gx + 0.036, sy * (gy - 0.088), gz + 0.015), (gx + 0.040, sy * (gy - 0.070), gz + 0.110), (gx + 0.030, sy * (gy - 0.020), gz + 0.155)], 0.0050, m.chrome, 6)
        with b.at(x=gx + 0.028, y=sy * (gy + 0.008), z=gz + 0.178, ry=-90): turn(b, [(0.0, -0.016), (0.034, -0.012), (0.046, -0.002), (0.048, 0.006), (0.043, 0.008)], m.chrome, 16); turn(b, [(0.043, 0.007), (0, 0.008)], P.shine('mirror_glass', '#56636c', 0.10, 3.0, 0.1), 16)
        b.tube(spline([(gx + 0.056, sy * (gy - 0.098), gz + 0.004), (0.050, sy * 0.110, gz - 0.02), (0.055, sy * 0.055, 0.02), (0.020, sy * 0.030, -0.10)], 3), 0.0042, m.black, 5)
    b.extras = dict(kind='vehicle'); return b


def loft_plate(b, c, d, w, l, t, m):
    """Yoke: a flat oval across the steering axis d through c."""
    c, d = np.asarray(c, float), np.asarray(d, float); u = np.array((0, 1.0, 0)); v = np.cross(d, u); o = [c + u * (w * math.copysign(abs(math.cos(a)) ** 0.7, math.cos(a))) + v * (l * math.sin(a)) + v * 0.012 for a in np.arange(18) * TAU / 18]; A_, C_ = [p - d * t / 2 for p in o], [p + d * t / 2 for p in o]; sid = b._sid()
    for i in range(18): k = (i + 1) % 18; b.face((A_[i], A_[k], C_[k], C_[i]), m, None, 0.5, False, sid)
    b.face(A_, m, None, 0.5, True); b.face(C_[::-1], m, None, 0.5, True)


def _dial(): return canvas(64, 64, '#efeae0')


def moped_wheel(name='moped_wheel', seed=323):
    """Spoked wheel with a brake drum, about its axle."""
    b = B(name, seed); m = _metal(); r = MOPED['r']; w = 0.066; ty = P.rubber('moped_tyre', '#232326', 34, 0.16, 0.055, 0.135); rim = m.chrome; n = 32
    with b.at(rx=90):
        turn(b, [(r - 0.052, -w * 0.36), (r - 0.036, -w * 0.49), (r - 0.014, -w * 0.45), (r - 0.003, -w * 0.26), (r, 0.0), (r - 0.003, w * 0.26), (r - 0.014, w * 0.45), (r - 0.036, w * 0.49), (r - 0.052, w * 0.36)], ty, n)
        turn(b, [(r - 0.050, w * 0.37), (r - 0.058, w * 0.35), (r - 0.070, w * 0.18), (r - 0.070, -w * 0.18), (r - 0.058, -w * 0.35), (r - 0.050, -w * 0.37)], rim, n)
        turn(b, [(0, -0.062), (0.020, -0.062), (0.022, -0.048), (0.066, -0.044), (0.072, -0.036), (0.072, -0.022), (0.046, -0.014), (0.044, 0.018), (0.062, 0.026), (0.062, 0.038), (0.024, 0.044), (0.022, 0.060), (0, 0.060)], P.shine('moped_hub', '#55585a', 0.36, 2.6, 0.7), 20)
        for i in range(28):
            a = TAU * i / 28; e = a + (0.42 if i % 2 else -0.42); h = 0.026 if i % 4 < 2 else -0.026; p, q = np.array([0.056 * math.cos(e), 0.056 * math.sin(e), h]), np.array([(r - 0.068) * math.cos(a), (r - 0.068) * math.sin(a), 0.006 if h > 0 else -0.006]); b.tube([p, q], 0.0021, m.steel, 3)
    b.extras = dict(kind='vehicle'); return b


PROPS = dict(barrier=barrier, crates=crates, sofa=sofa, simit_cart=simit_cart, melon_cart=melon_cart, hay=hay, rock=rock, log=log, sandbags=sandbags, cone=cone, stools=stools, barrel=barrel, melon=melon, flag=flag, moped=moped, moped_fork=moped_fork, moped_wheel=moped_wheel)
# pictures: (width, height, models)
SETS = dict(play_a=(1536, 1536, ['barrier', 'crates', 'sofa', 'simit_cart', 'melon_cart', 'hay', 'rock', 'log', 'sandbags', 'cone', 'stools', 'flag']), play_b=(1024, 768, ['moped', 'moped_fork', 'moped_wheel']), play_c=(512, 256, ['barrel', 'melon']))


# triangles of the heaviest things (tools/bake/thin.py takes out what nobody misses): several of them stand on the street at the same time
AIM = dict(crates=5600, simit_cart=3000, melon_cart=3400, sandbags=3000, hay=1700)


def lighter(m):
    if m.name not in AIM: return m
    from thin import thin
    sc = BK.scene_of(m); return thin(m, AIM[m.name], BK.really_seen(m, BK.visibility(m, eyes(), sc), sc, None, 0.0))


def eyes(near=(3.0, 8.0), n=14):
    """Seen from everywhere: the rider comes from −x and passes on both sides; in the mirror one sees the far side."""
    return np.array([(d * math.cos(a), d * math.sin(a), z) for d in near for z in (0.7, 2.4, 5.0) for a in np.arange(n) * TAU / n + 0.1], np.float32)


def still(look):
    """The light for things that turn over: the same amount from everywhere, so that no shadow rolls along."""
    k = Look(look.name); e = look.sun * (0.30 * max(0.25, look.dir[2])); k.sun = look.sun * 0.0 + 1e-6; k.zen = (look.zen * 0.6 + look.mid * 0.4 + e) * 0.8; k.mid = (look.mid + e) * 0.8; k.hor = (look.hor + e) * 0.8; k.glow = 0; k.fill = None; return k


def ground(look, L=3.0): g = B('gr'); g.quad((-L, -L, -.003), (L, -L, -.003), (L, L, -.003), (-L, L, -.003), S.asphalt('gr', look.d['street'], cracks=0.2), 0.5); return g.mesh()


def bake_set(key, look, scale=1.0, sun=10, sky=20, only=None):
    w, h, names = SETS[key]; names = [n for n in names if not only or n in only]
    if not names: return []
    ms = [lighter(PROPS[n]().mesh()) for n in names]; k = still(look) if key == 'play_c' else look; ex = []
    if key != 'play_c':
        for i, n in enumerate(names):          # the street below throws light back; parts that hang in the air by themselves have none under them
            if n in ('moped_fork', 'moped_wheel'): continue
            g = ground(look); g.V = g.V + np.array([40.0 * i, 0, 0]); ex.append(g)
    return bake_many(ms, k, int(w * scale), int(h * scale), extra=ex, n_sun=sun, n_sky=sky, gloss=0 if key == 'play_c' else 6, rounded=True, relief=P.night(), eye=np.array([(-6.0, -1.0, 3.4)], np.float32), rear='all', cams=eyes(), low=1.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('names', nargs='*'); ap.add_argument('--look', default='balat'); ap.add_argument('--draft', action='store_true'); ap.add_argument('--sheet', default=''); ap.add_argument('--out', default=''); q = ap.parse_args(); look = Look(q.look); P.Now.look = look; P.Now.lit = look.lit; done = []
    for key in SETS:
        r = bake_set(key, look, 0.5 if q.draft else 1.0, *((4, 8) if q.draft else (6, 14)), only=q.names)
        for m in r: m.atlas = key
        done += r
    if q.sheet:
        os.makedirs(q.sheet, exist_ok=True)
        by = {m.name: m for m in done}
        if 'moped' in by and 'moped_fork' in by and 'moped_wheel' in by:          # put together as in the game
            a = [(0, 0, 0, 0), (1, MOPED['head'][0], 0, MOPED['head'][1]), (2, MOPED['rear'], 0, MOPED['r']), (2, MOPED['front'], 0, MOPED['r'])]
            for tag, e in (('front', (2.0, -1.35, 1.35)), ('side', (0.05, -2.6, 0.85)), ('back', (-1.9, 1.6, 1.5))): show([by[n] for n in ('moped', 'moped_fork', 'moped_wheel')], os.path.join(q.sheet, f'moped_all_{tag}.png'), eye=e, at=(-0.05, 0, 0.56), fov=44, size=(860, 620), bg='#8f959b', places=a)
        for m in done:
            lo, hi = m.box; c = (lo + hi) / 2; d = float(np.linalg.norm(hi - lo)) * 1.02 + 0.10
            for tag, e in (('a', (-0.80, -0.42, 0.42)), ('b', (0.62, 0.62, 0.42))): e = np.array(e) / np.linalg.norm(e); show([m], os.path.join(q.sheet, f'{m.name}_{tag}.png'), eye=tuple(c + e * d), at=tuple(c), fov=44, size=(560, 440), bg='#8f959b')
    if not q.names: save_kit(q.out or os.path.join(ROOT, 'assets', 'models', f'kit_play_{q.look}.glb'), done)


if __name__ == '__main__': sys.modules['kit_play'] = sys.modules['__main__']; main()
