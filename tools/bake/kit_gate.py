"""The tunnel that joins the end of a trail with its beginning (rides without an end) → assets/models/kit_gate_<look>.glb, one for every map in the building style of its place.

    python tools/bake/kit_gate.py --look balat [--draft] [--sheet DIR]
`mouth`: front towards −x in the plane x = 0 (18 m wide, 9–10 m high) and the first 9.2 m inside; the game also uses it turned by 180 degrees as the way out.
`vault`: a ring of 4.6 m with a lamp in its middle, put one behind the other. Inside: y −2.4 … 4.6 (middle 1.1), 6.2 m high, floor 2 cm above the street (render/playset.js)."""
import argparse, math, os, sys
import numpy as np
import kit_street_parts as P
import surf as S
from bake import bake, save_kit, show
from kit_street_parts import C, Mat, beam, canvas, mix, rbox, sc, skin, spline, step, turn
from look import ROOT, Look
from noise import fbm
from shape import B, Mesh

TAU, YC, R, ZS = 2 * math.pi, 1.1, 3.5, 2.7
YA, YB, RING, DEEP, N, FLOOR = YC - R, YC + R, 4.6, 9.2, 18, 0.02


def outline(o=0.0, n=N):
    """Inside of the tunnel from the right foot over the crown to the left foot: points (y, z), lengths along it. o: how far it is drawn in."""
    p = [(YA + o, -0.4), (YA + o, 0.9), (YA + o, 1.8)] + [(YC - (R - o) * math.cos(math.pi * i / n), ZS + (R - o) * math.sin(math.pi * i / n)) for i in range(n + 1)] + [(YB - o, 1.8), (YB - o, 0.9), (YB - o, -0.4)]; L = [0.0]
    for a, b in zip(p, p[1:]): L.append(L[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return p, L


def course(m, name=None):
    """The same material, but its rows of stones follow the uv (metres) of the vault instead of the level."""
    def f(q): q.u, q.v = q.uv[:, 0].astype(np.float32), q.uv[:, 1].astype(np.float32); return m.f(q)
    o = Mat(name or m.name + '_c', f, avg=m.avg, rough=m.rough, spec=m.spec, bump=m.bump); return o


def lining(b, x0, x1, low, vault, o=0.0, nx=2, move=None):
    """Walls (below the spring of the vault) and vault, seen from inside. move: function (point) → point for rough rock."""
    p, L = outline(o); X = np.linspace(x0, x1, nx + 1); rows = [[(x, y, z) for y, z in p] for x in X]; rows = [[move(q) for q in r] for r in rows] if move else rows; s1, s2 = b._sid(), b._sid()
    for i in range(nx):
        for j in range(len(p) - 1): wall = (p[j][1] + p[j + 1][1]) / 2 < ZS; b.face((rows[i][j], rows[i][j + 1], rows[i + 1][j + 1], rows[i + 1][j]), low if wall else vault, ((X[i], L[j]), (X[i], L[j + 1]), (X[i + 1], L[j + 1]), (X[i + 1], L[j])), 0.5, False, s1 if wall and not move else s2)


def rib(b, x0, x1, t, m):
    """Stone arch that stands out from the vault by t."""
    p, L = outline(); q, _ = outline(t); s = b._sid()
    for j in range(len(p) - 1):
        uv = lambda a, c, k: (a, L[k]); b.face(((x0, *q[j]), (x0, *q[j + 1]), (x1, *q[j + 1]), (x1, *q[j])), m, ((0, L[j]), (0, L[j + 1]), (x1 - x0, L[j + 1]), (x1 - x0, L[j])), 0.5, False, s)
        b.face(((x0, *p[j]), (x0, *p[j + 1]), (x0, *q[j + 1]), (x0, *q[j])), m, ((0, L[j]), (0, L[j + 1]), (t, L[j + 1]), (t, L[j])), 0.5); b.face(((x1, *p[j]), (x1, *q[j]), (x1, *q[j + 1]), (x1, *p[j + 1])), m, ((0, L[j]), (t, L[j]), (t, L[j + 1]), (0, L[j + 1])), 0.5)


def floor(b, x0, x1, look, c=None): b.quad((x0, YA, FLOOR), (x1, YA, FLOOR), (x1, YB, FLOOR), (x0, YB, FLOOR), S.asphalt('gate_floor', c or look.d['street'], cracks=0.0), 0.5)          # (the game lays the stones of the street over it; the colour counts for the light it throws back)


def walk(b, x0, x1, st):
    """A raised path along both walls: kerb stones with slabs behind them, in the mountain a log and trodden earth. (The pavement of the street, 13 cm high, would show through the floor without it.)"""
    sd = st['seed']; rock = st['kind'] == 'rock'; n = max(1, round((x1 - x0) / 1.15)); X = [x0 + (x1 - x0) * i / n for i in range(n + 1)]
    if rock: import kit_uludag_rocks as K; top = K.earth('gate_earth', sd + 7, grass=0.0, c='#77604a')
    elif st['kind'] == 'concrete': top = course(S.concrete('gate_slab', '#b0aca3', boards=0.0, panel=1.15, stain=0.9, seed=sd + 7, holes=False)); kerb = S.concrete('gate_kerb', '#c9c5bb', boards=0.0, panel=0.0, stain=0.7, seed=sd + 8, holes=False)
    else: top = course(S.stone('gate_slab', 'ashlar', st['inside'], '#6f6656', 0.78, 0.415, 0.012, 0.8, 0.10, sd + 7, 1.0)); kerb = S.stone('gate_kerb', 'smooth', (st['stone'][3], st['stone'][1]), seed=sd + 8, dirt=0.7, chip=1.5)
    for s in (-1, 1):
        y = lambda k: YC + s * k; sid = b._sid()          # k: how far from the middle of the tunnel
        up = lambda a, c, K0, K1, z: b.face([(a, y(K0), z(a, K0)), (c, y(K0), z(c, K0)), (c, y(K1), z(c, K1)), (a, y(K1), z(a, K1))][::s], top, [(a, K0), (c, K0), (c, K1), (a, K1)][::s], 0.5, False, sid)
        if rock:
            h = lambda x, k: 0.15 + 0.10 * (k - 2.6) + 0.035 * math.sin(TAU * x / RING * 2 + s + 4 * k) * (k > 2.7)
            for a, c in zip(X, X[1:]): [up(a, c, k0, k1, h) for k0, k1 in ((2.56, 2.80), (2.80, 3.20), (3.20, 3.95))]
            for a in np.arange(x0, x1 - 0.5, RING): e = min(x1, a + RING); log_(b, (a + 0.03, y(2.50), 0.085), (e - 0.03, y(2.49), 0.095), 0.115, st['log']); [b.tube([(x, y(2.37), -0.1), (x, y(2.37), 0.25)], 0.035, st['log'], 7, caps=True) for x in (a + 0.7, a + 3.6) if x < e]
        else:
            for a, c in zip(X, X[1:]): f = sorted((y(2.45), y(2.67))); rbox(b, a + 0.003, c - 0.003, *f, -0.05, 0.17, kerb, 0.018, 'ub' if s > 0 else 'uf'); up(a, c, 2.66, 3.5, lambda x, k: 0.163)
            q = [(x0, y(2.66), -0.05), (x0, y(3.5), -0.05), (x0, y(3.5), 0.163), (x0, y(2.66), 0.163)]; b.face(q[::-s], kerb)          # its end, seen from the street


def power(look): return 15.0 * 1.7 / look.exposure          # a lamp that lights the tunnel as brightly by day as at night


# ---------------------------------------------------------------------------------------------------- styles
def rustic(name, stone, brick=None, seed=0, course_=0.36, period=1.62, band=0.50, joint=0.014, moss=0.0, dirt=0.55):
    """Old town wall: rows of limestone blocks; brick: (a, b) five rows of flat bricks after every four of stone, as in the land walls of Istanbul."""
    st = S.stone(name + '_s', 'ashlar', stone, '#94866e', 0.62, course_, joint, dirt, moss, seed, 1.4); br = S.brick(name + '_b', *brick, '#b9a88c', 0.34, 0.10, 0.45, seed + 1) if brick else None
    def f(q):
        a = st.f(q)
        if br is None: return a
        n = q.fbm(1.3, 3, 0.6, seed + 3) - 0.5; k = step(np.abs((q.v + 0.05 * n) % period - (period - band / 2)), band / 2 + 0.008, band / 2 - 0.008); c = br.f(q); return {i: (mix(a[i], c[i], k) if i == 'c' else np.asarray(a[i]) * (1 - k) + np.asarray(c[i]) * k) for i in a}
    return Mat(name, f, avg=st.avg, rough=0.9, spec=0.2)


def tiles(kind, w=1280, h=360):
    """Picture of a wall panel: tulips and carnations on white (blue, turquoise, tomato red), or a carved star pattern."""
    from PIL import ImageDraw
    if kind == 'star':
        im = canvas(w, h, '#caa873'); d = ImageDraw.Draw(im); s = h // 3; ink, hi = '#8e6b3e', '#e6cb96'
        for i in range(w // s + 2):
            for j in range(4):
                x, y = i * s, j * s + (s // 2 if i % 2 else 0) - s // 4; q = [(x + s * 0.50 * (1 if k % 2 == 0 else 0.62) * math.cos(TAU * k / 16), y + s * 0.50 * (1 if k % 2 == 0 else 0.62) * math.sin(TAU * k / 16)) for k in range(16)]; d.polygon(q, fill=hi, outline=ink); d.line(q + [q[0]], fill=ink, width=5); r = s * 0.17; d.ellipse([x - r, y - r, x + r, y + r], fill='#b98f58', outline=ink, width=4)
        d.rectangle([4, 4, w - 5, h - 5], outline=ink, width=12); return im
    im = canvas(w, h, '#f1eee4'); d = ImageDraw.Draw(im); blue, turq, red = '#1f4a86', '#2a8f9c', '#c23a22'; s = h
    for i in range(int(w / s * 2) + 2):
        x = i * s / 2; up = i % 2 == 0; y0 = h * 0.95 if up else h * 0.05; k = -1 if up else 1
        d.line([(x, y0), (x + 0.03 * s, y0 + k * 0.40 * s), (x, y0 + k * 0.62 * s)], fill=turq, width=9)
        for sx in (-1, 1): d.polygon([(x, y0 + k * 0.10 * s), (x + sx * 0.17 * s, y0 + k * 0.34 * s), (x + sx * 0.12 * s, y0 + k * 0.52 * s), (x + sx * 0.05 * s, y0 + k * 0.28 * s)], fill=turq)
        c = red if up else blue; t = y0 + k * 0.58 * s; d.polygon([(x - 0.10 * s, t + k * 0.04 * s), (x - 0.12 * s, t + k * 0.26 * s), (x - 0.045 * s, t + k * 0.15 * s), (x, t + k * 0.30 * s), (x + 0.045 * s, t + k * 0.15 * s), (x + 0.12 * s, t + k * 0.26 * s), (x + 0.10 * s, t + k * 0.04 * s), (x, t - k * 0.03 * s)], fill=c)
    for i in range(int(w / 40)): x = 20 + i * 40; [d.polygon([(x - 14, y), (x, y - 12), (x + 14, y), (x, y + 12)], fill=blue) for y in (17, h - 18)]
    d.rectangle([2, 2, w - 3, h - 3], outline=blue, width=8); d.line([(0, 34), (w, 34)], fill=turq, width=5); d.line([(0, h - 35), (w, h - 35)], fill=turq, width=5)
    for i in range(1, int(w / 180) + 1): d.line([(i * 180, 0), (i * 180, h)], fill='#d5d0c2', width=3)
    d.line([(0, h // 2), (w, h // 2)], fill='#d5d0c2', width=3); return im


STYLES = dict(
    balat=dict(kind='wall', stone=('#d3c7ac', '#c3b496', '#dccfb4', '#b5a586'), brick=('#b8643f', '#8d4731'), inside=('#c3b496', '#a99a7d', '#d0c2a4'), vault=('#a9583a', '#80432f'), panel='tile', seed=11),
    istanbul=dict(kind='wall', stone=('#aba291', '#978d7c', '#b9b09f', '#847b6c'), brick=('#8f4a33', '#6c3526'), inside=('#a39a88', '#8b826f', '#b3a996'), vault=('#8a4a34', '#66372a'), panel='tile', seed=12),
    mardin=dict(kind='wall', stone=('#dcb67e', '#cfa66b', '#e6c592', '#c59a5e'), brick=None, inside=('#d9b680', '#c9a167', '#e3c48f'), vault=None, panel='star', seed=13),
    liman=dict(kind='concrete', seed=14), uludag=dict(kind='rock', seed=15, moss=0.30, timber='#7d6a54'), karadeniz=dict(kind='rock', seed=16, moss=0.62, timber='#6f5c48'), kapadokya=dict(kind='tuff', seed=17))


def lantern(b, x, y, z, glow, iron, look, arm=0.5, on=True):
    """Iron lantern on a curled arm that comes out of the wall (local axes: wall in the plane y = 0)."""
    b.tube(spline([(x, y, z + 0.02), (x, y - arm * 0.45, z + 0.24), (x, y - arm, z + 0.20), (x, y - arm, z + 0.02)], 4), 0.016, iron, 6); rbox(b, x - 0.045, x + 0.045, y - 0.02, y, z - 0.14, z + 0.16, iron, 0.006)
    with b.at(x=x, y=y - arm, z=z): turn(b, [(0.0, -0.50), (0.06, -0.48), (0.075, -0.44)], iron, 6, sharp=True); turn(b, [(0.070, -0.44), (0.125, -0.12)], glow, 6, sharp=True); turn(b, [(0.150, -0.125), (0.150, -0.10), (0.05, 0.0), (0.02, 0.05), (0, 0.06)], iron, 6, sharp=True); [b.tube([(0.074 * math.cos(a), 0.074 * math.sin(a), -0.44), (0.130 * math.cos(a), 0.130 * math.sin(a), -0.12)], 0.008, iron, 4) for a in np.arange(6) * TAU / 6]
    if on: b.light(x, y - arm, z - 0.26, '#ffc27a', 7.0, 0.09)


def lamp(b, x, look, z=5.55, y=YC, shade='#2f4a3c', k=1.0):
    """Enamel lamp on the crown of the vault; its light is the only one in there."""
    en = P.plain('enamel', shade, 0.32, 0.5, 0.4, dirt=0.4); wh = S.flat('enamel_in', '#f2ead8', 0.6, emit=1.6, dirt=0); iron = S.metal('gate_iron', '#2b2a29', 0.3, 3, gloss=0.3)
    b.tube([(x, y, z + 0.17), (x, y, ZS + R - 0.01)], 0.014, iron, 6)
    with b.at(x=x, y=y, z=z): turn(b, [(0.24, 0.0), (0.235, 0.012), (0.10, 0.10), (0.045, 0.14), (0.04, 0.19), (0, 0.20)], en, 18); turn(b, [(0, 0.085), (0.09, 0.085), (0.235, 0.0), (0.24, 0.0)][::1], wh, 18, sharp=False); turn(b, [(0, -0.075), (0.040, -0.060), (0.055, -0.02), (0.035, 0.04), (0.02, 0.08)], S.flat('gate_bulb', '#fff0cc', 0.5, emit=6.0, dirt=0), 10)
    b.light(x, y, z - 0.36, '#ffc88a', power(look) * k, 0.10)          # a little below the bulb: the shade darkens the crown above it, the vault around is lit


def cable(b, x0, x1, y, m, sag=0.05, n=3):
    """Electric cable under the vault, held by clips."""
    a = math.asin(max(-1, min(1, (y - YC) / (R - 0.03)))); z = ZS + (R - 0.035) * math.cos(a); pts = [(x0 + (x1 - x0) * i / (n * 2), y, z - sag * (i % 2)) for i in range(n * 2 + 1)]; b.tube(pts, 0.011, m, 5); [b.box(p[0] - 0.02, p[0] + 0.02, y - 0.02, y + 0.02, z - 0.015, z + 0.03, m) for p in pts[::2]]


def wall_mouth(st, look):
    """Gate in an old town wall: two half towers, battlements, an arch of light and dark stones, a panel above it, lanterns, ivy."""
    b = B('mouth', st['seed']); q = np.random.default_rng(st['seed']); sd = st['seed']; night = P.night(); wall = rustic('gate_wall', st['stone'], st['brick'], sd); trim = S.stone('gate_trim', 'smooth', (st['stone'][0], st['stone'][2]), seed=sd + 1, dirt=0.45, chip=1.3); trim2 = S.stone('gate_trim2', 'smooth', (st['brick'] or (st['stone'][3], st['stone'][1])), seed=sd + 2, dirt=0.4, chip=1.4); cope = S.stone('gate_cope', 'smooth', (st['stone'][1], st['stone'][3]), seed=sd + 3, dirt=0.6, moss=0.45, chip=1.5); iron = S.metal('gate_iron', '#2b2a29', 0.3, 3, gloss=0.3); dark = P.plain('gate_dark', '#0d0c0b', 0.95, 0.05)
    glow = P.lampglass('gate_glass', '#ffcf8a', 6.0, '#f3e6c4'); X = lambda y: 10 - y; a, c, zt = X(YB), X(YA), 8.55; xc = (a + c) / 2; D = 0.55
    with b.at(rot=-90, y=10):          # from here on: x along the wall from the left end as the rider sees it, y into it
        for x0, x1 in ((0, a), (c, 18)):
            for z0, z1 in ((-4, 0), (0, 4.3), (4.3, zt)): b.quad((x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1), wall)
        arc = [(X(y), z) for y, z in outline()[0][::-1]][3:-3]
        for p, r in zip(arc, arc[1:]): b.quad((p[0], 0, p[1]), (r[0], 0, r[1]), (r[0], 0, zt), (p[0], 0, zt), wall)
        # the arch: wedge stones, light and dark in turn (all alike in Mardin), long and short
        nv = 23
        for i in range(nv):
            t0, t1 = math.pi * (i + 0.02) / nv, math.pi * (i + 0.98) / nv; long = i % 2 == 0; r1 = R + (0.70 if long else 0.58); pr = -0.11 if long else -0.07; k = i == nv // 2; r1 += 0.16 * k; pr -= 0.08 * k; pts = [(xc - r * math.cos(t), ZS + r * math.sin(t)) for r, t in ((R - 0.03, t0), (r1, t0), (r1, (t0 + t1) / 2), (r1, t1), (R - 0.03, t1), (R - 0.03, (t0 + t1) / 2))]; b.prism(pts[::-1], pr, D, trim if long else trim2, caps='near')
        for s, x in ((-1, a), (1, c)):
            for i in range(6): w = 0.66 if i % 2 else 0.46; x0, x1 = (x - w, x + 0.03) if s < 0 else (x - 0.03, x + w); rbox(b, x0, x1, -0.075 - 0.03 * (i % 2), D, 0.45 * i - (0.4 if i == 0 else 0), 0.45 * i + 0.44, trim if i % 2 else trim2, 0.016, 'b' + ('' if i else 'u'))
            x0, x1 = (x - 0.76, x + 0.06) if s < 0 else (x - 0.06, x + 0.76); rbox(b, x0, x1, -0.17, D, ZS - 0.02, ZS + 0.13, trim, 0.02, 'b')
            with b.at(x=x - s * -0.33, y=-0.30): turn(b, [(0.26, -0.3), (0.25, 0.10), (0.20, 0.42), (0.13, 0.62), (0.05, 0.70), (0, 0.71)], trim, 12)          # stones that keep wheels away from the corner
        with b.at(x=xc, y=-0.20, z=ZS + R + 0.36, rx=90): turn(b, [(0.27, -0.02), (0.27, 0.02), (0.23, 0.045), (0.20, 0.02), (0.07, 0.02), (0.06, 0.055), (0, 0.065)], trim, 20); [turn_petal(b, TAU * i / 8, trim) for i in range(8)]
        # half towers
        for tx in (a - 2.02, c + 2.02):
            f = [(tx - 1.20, 0.02), (tx - 0.78, -1.02), (tx + 0.78, -1.02), (tx + 1.20, 0.02)]; g = lambda o, f=f, tx=tx: [(x + o * (-1 if x < tx else 1), y - (o if y < 0 else 0)) for x, y in f]
            for z0, z1, o, m in ((-4, 0, 0.10, wall), (0, 0.85, 0.10, wall), (0.98, 7.55, 0.0, wall), (7.72, 9.05, 0.10, wall)): prism_open(b, g(o), z0, z1, m)
            taper(b, g(0.10), g(0.0), 0.85, 0.98, cope); taper(b, g(0.0), g(0.10), 7.55, 7.72, trim)
            for sx, y0, y1 in ((-0.62, -1.14, -0.66), (0.62, -1.14, -0.66)): merlon(b, tx + sx - 0.33, tx + sx + 0.33, y0, y1, 9.05, 0.78, trim2 if st['brick'] else trim, cope)
            for sx in (-1, 1): merlon(b, tx + sx * 1.02 - 0.22, tx + sx * 1.02 + 0.22, -0.52, -0.02, 9.05, 0.78, trim2 if st['brick'] else trim, cope)
            b.quad((tx - 1.25, -1.1, 9.04), (tx + 1.25, -1.1, 9.04), (tx + 1.25, 0.8, 9.04), (tx - 1.25, 0.8, 9.04), cope)
            for z in (3.05, 5.75): rbox(b, tx - 0.20, tx + 0.20, -1.09, -1.0, z - 0.10, z + 0.98, trim, 0.012, 'b'); b.box(tx - 0.065, tx + 0.065, -1.095, -1.0, z, z + 0.82, dark, 'b'); [b.box(tx - 0.075, tx + 0.075, -1.115, -1.088, z + k, z + k + 0.03, iron) for k in (0.22, 0.52)]
        # edge of the wall with battlements
        b.cornice(0, 18, 0, zt - 0.20, [(0, 0), (0.10, 0.05), (0.14, 0.10), (0.14, 0.20), (0, 0.22)], trim, False, False); b.quad((0, -0.14, zt + 0.01), (18, -0.14, zt + 0.01), (18, 1.2, zt + 0.01), (0, 1.2, zt + 0.01), cope)
        for i, x in enumerate((0.45, 1.55, *(a - 0.40 + 1.12 * k for k in range(8)), 16.45, 17.55)):
            if i != 7: merlon(b, x - 0.36, x + 0.36, -0.12, 0.34, zt, 0.86, wall, cope)
            else: b.prism([(x - 0.36, zt), (x + 0.36, zt), (x + 0.33, zt + 0.22), (x + 0.12, zt + 0.40), (x - 0.10, zt + 0.34), (x - 0.36, zt + 0.52)], -0.12, 0.34, wall)          # one has lost its head
        # panel in a moulded frame
        px, pz, pw, ph = xc, ZS + R + 1.62, 3.3, 0.92; b.quad((px - pw / 2, -0.035, pz - ph / 2), (px + pw / 2, -0.035, pz - ph / 2), (px + pw / 2, -0.035, pz + ph / 2), (px - pw / 2, -0.035, pz + ph / 2), P.printed('gate_panel', tiles(st['panel']), 0.22, 0.30 if st['panel'] == 'tile' else 0.8, 0.25 if st['panel'] == 'tile' else 0.0))
        for x0, x1, z0, z1 in ((px - pw / 2 - 0.13, px + pw / 2 + 0.13, pz + ph / 2, pz + ph / 2 + 0.13), (px - pw / 2 - 0.13, px + pw / 2 + 0.13, pz - ph / 2 - 0.13, pz - ph / 2), (px - pw / 2 - 0.13, px - pw / 2, pz - ph / 2, pz + ph / 2), (px + pw / 2, px + pw / 2 + 0.13, pz - ph / 2, pz + ph / 2)): rbox(b, x0, x1, -0.10, 0, z0, z1, trim, 0.02, 'b')
        for s, x in ((-1, a - 0.62), (1, c + 0.62)): lantern(b, x + s * 0.02, -0.02, 4.55, glow, iron, look, 0.55, night)
        sign = canvas(512, 150, '#1f4f8a'); from PIL import ImageDraw; ImageDraw.Draw(sign).rounded_rectangle([8, 8, 503, 141], 16, outline='#f4f2ea', width=6); P.write(sign, 'TÜNEL', (256, 78), 104, '#f4f2ea', 'BarlowCondensed-700', spacing=8, max_width=430); rbox(b, a - 2.52, a - 1.52, -1.065, -1.025, 2.18, 2.48, P.plain('sign_back', '#1b3f6c', 0.4, 0.5), 0.004, 'b'); b.quad((a - 2.52, -1.067, 2.18), (a - 1.52, -1.067, 2.18), (a - 1.52, -1.067, 2.48), (a - 2.52, -1.067, 2.48), P.printed('gate_sign', sign, 0.35, 0.3, 0.5))
        green(b, a, c, zt, sd)
    low = course(S.stone('gate_low', 'ashlar', st['inside'], '#8c7e66', 0.70, 0.45, 0.016, 0.6, 0.15, sd + 5, 1.3)); vault = course(S.brick('gate_vault', *st['vault'], '#a8967a', 0.30, 0.092, 0.4, sd + 6)) if st['vault'] else course(S.stone('gate_vault', 'ashlar', st['inside'], '#8c7e66', 0.52, 0.31, 0.010, 0.4, 0.0, sd + 6, 1.0)); st['low'], st['arch'], st['rib'] = low, vault, course(S.stone('gate_rib', 'ashlar', st['stone'][:3], '#8c7e66', 0.6, 0.40, 0.012, 0.45, 0.0, sd + 7, 1.2))
    lining(b, 0.02, DEEP, low, vault, nx=4); lamp(b, DEEP - RING / 2, look, 5.50); [rib(b, x0, x1, 0.16, st['rib']) for x0, x1 in ((4.35, 4.85), (DEEP - 0.25, DEEP))]; floor(b, 0.0, DEEP, look); walk(b, 0.0, DEEP, st); cable(b, D + 0.1, DEEP, YC + 0.55, iron, n=5); b.extras = dict(kind='gate', top=True); return b


def turn_petal(b, a, m):
    with b.at(x=0.135 * math.cos(a), y=0.135 * math.sin(a), z=0.022, rot=math.degrees(a), scale=(1.7, 0.9, 0.7)): turn(b, [(0.036, 0), (0.030, 0.026), (0.014, 0.040), (0, 0.044)], m, 8)


def prism_open(b, f, z0, z1, m):
    """Upright faces of a half tower; its footprint runs from the left foot to the right one."""
    for p, q in zip(f, f[1:]): b.quad((*p, z0), (*q, z0), (*q, z1), (*p, z1), m)


def taper(b, f, g, z0, z1, m):
    for i in range(len(f) - 1): b.quad((*f[i], z0), (*f[i + 1], z0), (*g[i + 1], z1), (*g[i], z1), m)


def merlon(b, x0, x1, y0, y1, z, h, m, cope):
    """Tooth of the battlements with a hipped stone on top."""
    b.box(x0, x1, y0, y1, z, z + h - 0.12, m, 'u'); e = 0.05; r = b.r.uniform(-0.02, 0.02); f = [(x0 - e, y0 - e), (x1 + e, y0 - e), (x1 + e, y1 + e), (x0 - e, y1 + e)]; t = [(x0 + 0.16, y0 + 0.14), (x1 - 0.16, y0 + 0.14), (x1 - 0.16, y1 - 0.14), (x0 + 0.16, y1 - 0.14)]
    for i in range(4): j = (i + 1) % 4; b.quad((*f[i], z + h - 0.13), (*f[j], z + h - 0.13), (*f[j], z + h - 0.06 + r), (*f[i], z + h - 0.06 + r), cope); b.quad((*f[i], z + h - 0.06 + r), (*f[j], z + h - 0.06 + r), (*t[j], z + h + 0.06 + r), (*t[i], z + h + 0.06 + r), cope)
    b.face([(*p, z + h + 0.06 + r) for p in t], cope); b.face([(*p, z + h - 0.13) for p in f[::-1]], cope)


def green(b, a, c, zt, seed):
    """Ivy down the left tower and out of the wall, weeds along the foot and between the teeth."""
    from kit_galata import ivy_wall, leafmass
    ivy = S.leaf('gate_ivy', '#3f6a33', '#86a94c', 8); ivy.mass = leafmass('gate_ivy_m', '#3a6330', '#789a46', 0.060); wd = S.wood('gate_stem', '#6b5238', 'v', 0, 0.6, 3); gr = S.leaf('gate_weed', '#5d7a34', '#a3ad5a', 9)
    class K: pass
    k = K(); k.ivy, k.woodh = ivy, wd; ivy_wall(b, [(0.9, zt + 0.1), (0.7, 6.3), (1.2, 4.2), (0.8, 2.4)], -0.02, k, ivy, 20, 0.75); ivy_wall(b, [(c + 3.6, zt + 0.1), (c + 4.1, 7.0), (c + 3.7, 5.6)], -0.02, k, ivy, 14, 0.70); ivy_wall(b, [(c - 1.2, zt + 0.15), (c - 1.0, 7.7), (c - 1.35, 7.1)], -0.10, k, ivy, 9, 0.42)
    from kit_balat import grass
    for x0, x1, y, z, n, h in ((0.1, a - 0.8, -0.02, 0.0, 26, 0.26), (c + 0.8, 17.9, -0.02, 0.0, 26, 0.26), (a - 3.2, a - 0.85, -1.10, 0.0, 14, 0.24), (c + 0.85, c + 3.2, -1.10, 0.0, 14, 0.24), (0.2, 17.8, -0.05, zt + 0.02, 34, 0.24)): grass(b, x0, x1, y, z, gr, n, h)


def concrete_mouth(st, look):
    """Portal of a harbour tunnel: board-marked concrete, a thick rounded frame with a warning edge, pipes, floodlights, a railing above."""
    from PIL import ImageDraw
    b = B('mouth', st['seed']); sd = st['seed']; wall = S.concrete('gate_conc', '#b3afa6', boards=0.0, panel=1.5, stain=0.85, seed=sd); frame = S.concrete('gate_frame', '#c5c1b7', boards=0.0, panel=0.0, stain=0.5, seed=sd + 1, holes=False); iron = S.metal('gate_iron', '#2b2a29', 0.3, 3, gloss=0.3); steel = P.shine('gate_steel', '#7d8184', 0.35, 3.2, 0.5); yel = P.plain('gate_yellow', '#e6a916', 0.5, 0.45, 0.15, vary=0.1, dirt=0.5); X = lambda y: 10 - y; a, c, zt = X(YB), X(YA), 8.2; xc = (a + c) / 2; D = 0.55
    with b.at(rot=-90, y=10):
        for x0, x1 in ((0, a), (c, 18)):
            for z0, z1 in ((-4, 0), (0, 4.1), (4.1, zt)): b.quad((x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1), wall)
        arc = [(X(y), z) for y, z in outline()[0][::-1]]
        for p, r in list(zip(arc, arc[1:]))[3:-3]: b.quad((p[0], 0, p[1]), (r[0], 0, r[1]), (r[0], 0, zt), (p[0], 0, zt), wall)
        # frame: a thick band around the opening whose inner edge is painted yellow and black
        haz = canvas(2048, 64, '#f0b21a'); d = ImageDraw.Draw(haz); [d.polygon([(x, 64), (x + 52, 64), (x + 116, 0), (x + 64, 0)], fill='#1a1a1b') for x in range(-128, 2100, 104)]; hz = P.printed('gate_hazard', haz, 0.45, 0.6); L = [0.0]
        for p, r in zip(arc, arc[1:]): L.append(L[-1] + math.hypot(r[0] - p[0], r[1] - p[1]))
        def off(p, k): x, z = p; return (x + (-k if x < xc else k), z) if z <= ZS else (xc + (x - xc) * (R + k) / R, ZS + (z - ZS) * (R + k) / R)
        prof = ((-0.02, D), (-0.02, -0.16), (0.03, -0.22), (0.24, -0.22), (0.62, -0.22), (0.70, -0.14), (0.70, 0.0)); rows = [[(*off(p, k)[:1], y, off(p, k)[1]) for k, y in prof] for p in arc]
        for i in range(len(arc) - 1):
            for j in range(len(prof) - 1): m = hz if j == 2 else frame; q = (rows[i][j], rows[i][j + 1], rows[i + 1][j + 1], rows[i + 1][j]); u0, u1 = L[i] / L[-1], L[i + 1] / L[-1]; b.face(q, m, ((u0, 0), (u0, 1), (u1, 1), (u1, 0)) if j == 2 else None, 0.5, True)
        for x in (a - 2.35, c + 2.35): rbox(b, x - 0.42, x + 0.42, -0.42, 0, -4, zt + 0.35, frame, 0.05, 'bu'); rbox(b, x - 0.52, x + 0.52, -0.52, 0.2, zt + 0.35, zt + 0.55, frame, 0.03, 'b')
        rbox(b, 0, 18, -0.20, 0.5, zt - 0.02, zt + 0.22, frame, 0.03, 'blr'); [b.tube([(x, 0.05, zt + 0.2), (x, 0.05, zt + 1.25)], 0.025, yel, 7) for x in np.linspace(0.3, 17.7, 13)]; [b.tube([(0.1, 0.05, zt + z), (17.9, 0.05, zt + z)], 0.022, yel, 7) for z in (0.72, 1.24)]
        for k, x in enumerate((0.55, 0.85, 1.05)): b.tube([(x, -0.14, -4), (x, -0.14, zt - 0.3), (x, 0.1, zt - 0.1)], (0.10, 0.055, 0.055)[k], (steel, S.metal('pipe_red', '#a8321f', 0.35, 4, gloss=0.4), steel)[k], 10); [rbox(b, x - 0.13, x + 0.13, -0.17, 0, z, z + 0.05, iron, 0.004, 'b') for z in (0.9, 3.2, 5.6)]
        n = canvas(560, 560, '#b3afa6'); dn = ImageDraw.Draw(n); P.write(n, '7', (280, 292), 620, '#e9e4d8', 'BarlowCondensed-800i'); nn = P.printed('gate_no', n, 0.55, 0.85); b.quad((c + 3.3, -0.006, 2.2), (c + 5.1, -0.006, 2.2), (c + 5.1, -0.006, 4.0), (c + 3.3, -0.006, 4.0), nn)
        for s, x in ((-1, a - 1.25), (1, c + 1.25)):          # floodlights
            with b.at(x=x, y=-0.34, z=5.2, rx=26): rbox(b, -0.24, 0.24, -0.10, 0.10, -0.16, 0.16, iron, 0.02); b.quad((-0.21, -0.105, -0.13), (0.21, -0.105, -0.13), (0.21, -0.105, 0.13), (-0.21, -0.105, 0.13), S.flat('flood', '#f4f4ee', 0.2, emit=1.2, dirt=0))
            b.tube([(x, 0, 5.3), (x, -0.30, 5.3)], 0.02, iron, 6)
        sign = canvas(900, 220, '#1f6b4a'); ds = ImageDraw.Draw(sign); ds.rounded_rectangle([10, 10, 889, 209], 22, outline='#f4f2ea', width=8); P.write(sign, 'LİMAN TÜNELİ', (450, 114), 150, '#f4f2ea', 'BarlowCondensed-700', max_width=800); rbox(b, xc - 1.8, xc + 1.8, -0.16, -0.10, 7.12, 8.0, iron, 0.01); b.quad((xc - 1.8, -0.165, 7.12), (xc + 1.8, -0.165, 7.12), (xc + 1.8, -0.165, 8.0), (xc - 1.8, -0.165, 8.0), P.printed('gate_sign', sign, 0.3, 0.35, 0.3))
        gr = S.leaf('gate_weed', '#5d7a34', '#a3ad5a', 9); from kit_balat import grass; grass(b, 0.1, a - 0.8, -0.03, 0, gr, 22, 0.22); grass(b, c + 0.8, 17.9, -0.03, 0, gr, 22, 0.22)
    st['low'] = course(S.concrete('gate_low', '#c9c6bd', boards=0.0, panel=0.0, stain=0.7, seed=sd + 2, holes=False)); st['arch'] = course(S.concrete('gate_vault', '#a9a59c', boards=0.16, panel=0.0, stain=0.6, seed=sd + 3)); st['rib'] = course(S.concrete('gate_rib', '#b8b4aa', boards=0.0, panel=0.0, stain=0.4, seed=sd + 4, holes=False))
    lining(b, 0.02, DEEP, st['low'], st['arch'], nx=4); lamp(b, DEEP - RING / 2, look, 5.50, shade='#8a8f92'); [rib(b, x0, x1, 0.14, st['rib']) for x0, x1 in ((4.35, 4.85), (DEEP - 0.25, DEEP))]; stripes(b, D, DEEP); floor(b, 0.0, DEEP, look); walk(b, 0.0, DEEP, st); [b.tube([(D, y, z), (DEEP, y, z)], r, m, 8) for y, z, r, m in ((YB - 0.16, 2.35, 0.07, steel), (YB - 0.13, 2.12, 0.035, S.metal('pipe_red', '#a8321f', 0.35, 4, gloss=0.4)))]; cable(b, D + 0.1, DEEP, YC + 0.55, iron, n=5); b.extras = dict(kind='gate', top=True); return b


def stripes(b, x0, x1):
    """White band with a yellow line along both walls."""
    w, y = P.plain('band_w', '#efece2', 0.6, 0.3, dirt=0.6), P.plain('band_y', '#e0a51a', 0.6, 0.3, dirt=0.5)
    for z0, z1, m in ((0.55, 1.05, w), (1.05, 1.17, y)): b.quad((x1, YA + 0.004, z0), (x0, YA + 0.004, z0), (x0, YA + 0.004, z1), (x1, YA + 0.004, z1), m); b.quad((x0, YB - 0.004, z0), (x1, YB - 0.004, z0), (x1, YB - 0.004, z1), (x0, YB - 0.004, z1), m)


def rough(seed, k=0.30):
    """Uneven rock: moves a point of the vault outwards or inwards; the same at both ends of a ring and there on both sides, so that the rings fit together, turned round as well."""
    def move(q):
        x, y, z = q; a = TAU * x / RING; w = (0.5 + 0.5 * math.cos(a)) ** 6; g = lambda v: float(fbm(np.array([[math.cos(a) * 1.1 + 3, math.sin(a) * 1.1 + v * 0.55, z * 0.55]], np.float32), 0.9, 4, 0.55, seed)[0]); d = (g(y) * (1 - w) + g(YC + abs(y - YC)) * w - 0.36) * 2 * k; c = np.array((0, y - YC, max(0.0, z - ZS))); n = np.linalg.norm(c); return (x, y + c[1] / max(n, 1e-6) * max(d, -0.04), z + (c[2] / max(n, 1e-6)) * max(d, -0.04)) if z > 0 else q
    return move


def rock_mouth(st, look):
    """Mountain: a hole in the grey rock, shored with logs; moss, ferns, roots, a signpost."""
    import kit_uludag_rocks as K
    b = B('mouth', st['seed']); sd = st['seed']; rk = K.granite('gate_rock', moss=st['moss'], soil=0.45, seed=sd); inn = K.granite('gate_inn', lichen=0.10, c=('#5f6162', '#75756f', '#88857a'), moss=st['moss'] * 0.35, soil=0.5, seed=sd + 1); wd = P.timber('gate_log', st['timber'], 0.7, sd, knots=1.4); iron = S.metal('gate_iron', '#2b2a29', 0.3, 3, gloss=0.3); q = np.random.default_rng(sd); X = lambda y: 10 - y
    mv = rough(sd); arc = [mv((0.0, y, z)) for y, z in outline()[0][::-1]]; arc = [(X(y), z) for _, y, z in arc]; xc, nj, nk = X(YC), len(arc), 13
    with b.at(rot=-90, y=10):
        O = []
        for j in range(nj):          # outer edge: the foot of the rock left and right, its uneven back above
            t = j / (nj - 1)
            if t < 0.16: k = t / 0.16; o = (-0.6 + 0.5 * k, -4 + 8.2 * k)
            elif t > 0.84: k = (1 - t) / 0.16; o = (18.6 - 0.5 * k, -4 + 7.6 * k)
            else: k = (t - 0.16) / 0.68; a = math.pi * k; o = (9 - 9.1 * math.cos(a), 4.2 + (4.6 + 0.8 * math.sin(k * 9.0) + 0.5 * math.sin(k * 23 + 1)) * math.sin(a) ** 0.7 - 0.6 * k)
            O.append(o)
        rows = []
        for k in range(nk + 1):
            t = k / nk; row = []
            for j in range(nj):
                p, o = arc[j], O[j]; s = t ** 1.15; x, z = p[0] + (o[0] - p[0]) * s, p[1] + (o[1] - p[1]) * s; f = np.array([[x * 0.42, z * 0.42, sd]], np.float32); big = float(fbm(f, 1, 5, 0.55, sd)[0]) - 0.5; led = abs((z * 0.55 + big * 1.5) % 1 - 0.5); y = -0.35 - 1.35 * math.sin(math.pi * min(1, t * 1.05)) ** 0.8 * (1.1 - 0.05 * z) - 1.5 * big + 0.55 * led + 0.085 * max(0, z) ** 1.35 * t; row.append((x, y if k else min(y, 0.0) - 0.15, z))
            rows.append(row)
        rows.insert(0, [(x, 0.03, z) for x, z in arc])          # from the ragged edge back to the first ring of the tunnel: no gap between rock and vault
        sid = b._sid()
        for k in range(nk + 1):
            for j in range(nj - 1):
                u = (rows[k][j], rows[k][j + 1], rows[k + 1][j + 1], rows[k + 1][j]); tri = ((0, 1, 2), (0, 2, 3)) if (k + j) % 2 else ((0, 1, 3), (1, 2, 3))
                for f in tri: b.face([u[i] for i in f], rk, None, 0.4, False, sid)
        e = rows[-1]; bk = [(x, y + 2.4, z + 0.5) for x, y, z in e]; skin(b, [e, bk], rk)          # its back, seen above the edge
        for x, z, r_ in ((2.0, 0.0, 0.95), (3.7, 0.0, 0.55), (15.2, 0.0, 1.05), (13.9, 0.0, 0.50), (16.9, 0.0, 0.8), (0.4, 0.0, 0.7)): K.rockform(b, x, -1.9 + 0.3 * math.sin(x * 3), z + r_ * 0.25, r_, r_ * 0.8, r_ * 0.8, rk, int(300 + x * 10), 3 if r_ > 0.6 else 2, 15, 0.11, rot=x * 77, low=-0.4)
        moss_(b, rows, sd, st)
    lining(b, 0.0, DEEP, inn, inn, nx=8, move=mv); [shoring(b, x, wd, iron, sd + int(x * 10)) for x in (0.35, 4.6)]; lamp(b, DEEP - RING / 2, look, 4.95, shade='#3a3d3f'); floor(b, -0.6, DEEP, look, '#7a5f47'); cable(b, 0.4, DEEP, YC + 0.55, iron, n=5); st['low'] = st['arch'] = inn; st['log'], st['iron'], st['move'] = wd, iron, mv; walk(b, -0.2, DEEP, st); b.extras = dict(kind='gate', top=True); return b


def shoring(b, x, wd, iron, seed=0):
    """A set of logs that holds the roof: two posts, two struts, a cap, iron clamps."""
    r = np.random.default_rng(seed); p = [(YA + 0.20, 0.0), (YA + 0.24, 3.05), (YC - 1.62, 5.42), (YC + 1.62, 5.42), (YB - 0.24, 3.05), (YB - 0.20, 0.0)]
    for i, (u, v) in enumerate(zip(p, p[1:])): d = np.array(v) - np.array(u); d = d / np.linalg.norm(d); e = 0.10 if i in (1, 2, 3) else 0.0; k = 0.115 + r.uniform(-.008, .008); log_(b, (x + r.uniform(-.02, .02), *(np.array(u) - d * e)), (x + r.uniform(-.02, .02), *(np.array(v) + d * e)), k, wd)
    for y, z in p[1:-1]: b.box(x - 0.135, x + 0.135, y - 0.03, y + 0.03, z - 0.05, z + 0.05, iron)


def log_(b, p, q, r, m):
    p, q = np.array(p, float), np.array(q, float); b.tube([p + (q - p) * t for t in (0, 0.33, 0.66, 1)], [r, r * 1.03, r * 0.98, r * 0.96], m, 10, caps=True)


def moss_(b, rows, seed, st):
    """Ferns, grass and a few hanging roots on the ledges of the rock."""
    from kit_balat import fern, grass
    q = np.random.default_rng(seed + 3); gr = S.leaf('gate_weed', '#4f6f2e', '#8fa34a', 9); fe = S.leaf('gate_fern', '#3f6a2c', '#7fa044', 10)
    class K: pass
    k = K(); k.woodh = S.wood('gate_stem', '#6b5238', 'v', 0, 0.6, 3)
    for i in range(26):
        a, j = int(q.integers(4, 13)), int(q.integers(3, len(rows[0]) - 3)); x, y, z = rows[a][j]
        if z < 0.3: continue
        grass(b, x - 0.25, x + 0.25, y - 0.05, z + 0.02, gr, 9, 0.30)
    for i in range(12):
        a, j = int(q.integers(7, 13)), int(q.integers(5, len(rows[0]) - 5)); x, y, z = rows[a][j]
        try: fern(b, x, y - 0.12, z + 0.05, k, fe, 8, 0.5, i)
        except TypeError: pass
    grass(b, 0.2, 4.6, -2.1, 0.0, gr, 34, 0.34); grass(b, 13.4, 17.8, -2.1, 0.0, gr, 34, 0.34)


def vault(st, look):
    """Ring of the tunnel, 4.6 m, the lamp in its middle."""
    b = B('vault', st['seed'] + 50); iron = S.metal('gate_iron', '#2b2a29', 0.3, 3, gloss=0.3)
    if st['kind'] == 'rock': lining(b, 0, RING, st['low'], st['arch'], nx=4, move=st['move']); shoring(b, RING, st['log'], st['iron'], 77); lamp(b, RING / 2, look, 4.95, shade='#3a3d3f')
    else: lining(b, 0, RING, st['low'], st['arch'], nx=2); rib(b, 0, 0.25, 0.16 if st['kind'] == 'wall' else 0.14, st['rib']); rib(b, RING - 0.25, RING, 0.16 if st['kind'] == 'wall' else 0.14, st['rib']); lamp(b, RING / 2, look, 5.50, shade='#2f4a3c' if st['kind'] == 'wall' else '#8a8f92')
    if st['kind'] == 'concrete': stripes(b, 0, RING); steel = P.shine('gate_steel', '#7d8184', 0.35, 3.2, 0.5); b.tube([(0, YB - 0.16, 2.35), (RING, YB - 0.16, 2.35)], 0.07, steel, 8); b.tube([(0, YB - 0.13, 2.12), (RING, YB - 0.13, 2.12)], 0.035, S.metal('pipe_red', '#a8321f', 0.35, 4, gloss=0.4), 8)
    chev(b, st); floor(b, 0, RING, look, '#7a5f47' if st['kind'] == 'rock' else None); walk(b, 0, RING, st); cable(b, 0, RING, YC + 0.55, iron, n=3); b.extras = dict(kind='gate', top=True); return b


def chev(b, st):
    """Painted arrows on both walls: this way out."""
    m = P.plain('gate_arrow', '#ee4a14', 0.75, 0.2, dirt=0.45, vary=0.1) if st['kind'] != 'rock' else None
    if m is None: return
    for x in (1.25, 1.80):
        for y, s in ((YA + 0.006, 1), (YB - 0.006, -1)):
            for z0, z1, d0, d1 in ((1.45, 1.75, 0.0, 0.24), (1.75, 2.05, 0.24, 0.0)): q = [(x + d0, y, z0), (x + d0 + 0.20, y, z0), (x + d1 + 0.20, y, z1), (x + d1, y, z1)]; b.face(q[::-1] if s > 0 else q, m)


# ---------------------------------------------------------------------------------------------------- picture
def moved(m, dx): o = object.__new__(Mesh); o.__dict__.update(m.__dict__); o.V = m.V + np.array([dx, 0, 0]); o.lights = [(tuple(np.add(l[0], (dx, 0, 0))), tuple(np.add(l[1], (dx, 0, 0))), *l[2:]) for l in getattr(m, 'lights', ())]; return o


def end(x): g = B('end'); g.quad((x, YA - 1, -1), (x, YB + 1, -1), (x, YB + 1, 7), (x, YA - 1, 7), P.plain('gate_dark', '#0d0c0b', 0.95, 0.05)); g.quad((x, YB + 1, -1), (x, YA - 1, -1), (x, YA - 1, 7), (x, YB + 1, 7), P.plain('gate_dark', '#0d0c0b', 0.95, 0.05)); return g.mesh()


def cams(kind):
    o = [(x, y, z) for x in ((-34, -18, -9, -4, 0.5, 3, 6) if kind == 'mouth' else (-9, -4, 0.5, 2.3)) for y in (-1.3, 1.1, 3.4) for z in (1.3, 3.0, 4.6)] + [(x, y, z) for x in ((15, 9.5, 6, 3) if kind == 'mouth' else (9, 4.4)) for y in (-1.3, 1.1, 3.4) for z in (1.3, 3.0, 4.6)]; return np.array(o, np.float32)


def build(look, scale=1.0, sun=6, sky=14):
    st = dict(STYLES[look.name]); P.Now.look = look; P.Now.lit = look.lit; tuff = st['kind'] == 'tuff'
    if tuff: import kit_gate_tuff as T
    m = (T.mouth if tuff else dict(wall=wall_mouth, concrete=concrete_mouth, rock=rock_mouth)[st['kind']])(st, look).mesh(); v = (T.ring if tuff else vault)(st, look).mesh(); g = B('gr'); g.quad((-30, -14, -.003), (0, -14, -.003), (0, 14, -.003), (-30, 14, -.003), S.asphalt('gr', look.d['street'], cracks=0.2), 0.5)
    kw = dict(n_sun=sun, n_sky=sky, gloss=4, rounded=True, relief=P.night() or tuff, indoor=True); W, H = (2048, 1536) if st['kind'] != 'rock' else (2048, 1280)
    a = bake(m, look, int(W * scale), int(H * scale), extra=[g.mesh(), moved(v, DEEP), moved(v, DEEP + RING), end(DEEP + 2 * RING)], cams=cams('mouth'), eye=np.array([(-9.0, 1.1, 3.4)], np.float32), low=0.35, **kw)
    c = bake(v, look, int(1024 * scale), int(1024 * scale), extra=[moved(v, RING), moved(v, -RING), end(-RING), end(2 * RING)], cams=cams('vault'), eye=np.array([(-6.0, 1.1, 3.0)], np.float32), low=0.8, **{**kw, 'n_sun': 1, 'n_sky': sky + 6}); return [a, c]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--look', default='balat'); ap.add_argument('--draft', action='store_true'); ap.add_argument('--sheet', default=''); ap.add_argument('--out', default=''); q = ap.parse_args(); look = Look(q.look); ms = build(look, *((0.5, 3, 8) if q.draft else ())); 
    if q.sheet:
        os.makedirs(q.sheet, exist_ok=True); row = [(0, 0, 0, 0), *[(1, DEEP + RING * i, 0, 0) for i in range(5)]]
        for tag, e, at, fov in (('far', (-17, 1.3, 3.6), (0, 1.1, 3.9), 50), ('near', (-6.5, 0.6, 3.3), (4, 1.1, 2.9), 62), ('in', (3.2, 0.9, 3.2), (14, 1.1, 2.3), 62), ('side', (-13, 7.5, 3.0), (0, 0.5, 4.2), 46)): show(ms, os.path.join(q.sheet, f'gate_{q.look}_{tag}.png'), eye=e, at=at, fov=fov, size=(560, 900), bg='#a9c8ea', places=row)
    if not q.draft or q.out: save_kit(q.out or os.path.join(ROOT, 'assets', 'models', f'kit_gate_{q.look}.glb'), ms)


if __name__ == '__main__': sys.modules['kit_gate'] = sys.modules['__main__']; main()
