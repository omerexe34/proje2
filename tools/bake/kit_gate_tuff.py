"""The gate tunnel of Cappadocia (style 'tuff' of kit_gate.py): a passage cut by hand through a ridge of tuff.

Outside a cliff worn by rain with fairy chimneys on it, a smoothed front with an ochre zigzag round the mouth, a window, pigeon holes under painted lime;
inside a vault with the strokes of the pick, ribs that were left standing, benches of rock, niches with jars and oil lamps, signs in red ochre.
Same sizes as every gate (kit_gate.outline)."""
import math
import numpy as np
import kit_gate as G
import kit_kapadokya_parts as KP
import kit_kapadokya_rock as KR
import kit_kapadokya_tunnel as KT
import kit_mardin_parts as MP
import kit_street_parts as P
import surf as S
from kit_kapadokya_less import fewer
from kit_kapadokya_rain import Land
from kit_kapadokya_rock import Face, hat
from kit_street_race import over
from noise import fbm, step
from shape import B

YC, R, ZS, YA, YB, RING, DEEP = G.YC, G.R, G.ZS, G.YA, G.YB, G.RING, G.DEEP
RIB, OUT = .26, .10          # half the width of the rib at the joint of two rings; so far the vault between the ribs lies behind the clear passage


def signs(q):
    """Ochre zigzag between two lines round the mouth, washed out by the rain."""
    y, z = np.abs(q.y - YC), q.z - ZS; up = z > 0; d = np.where(up, np.hypot(y, z), y) - R; t = np.where(up, np.arctan2(z, y) * R, z); w = np.abs((t / .40) % 1 - .5) * 2; e = .012
    m = np.maximum(step(np.abs(d - .50), .024 + e, .024), step(np.abs(d - .90), .024 + e, .024)); m = np.maximum(m, step(d, .54, .54 + e) * step((d - .54) / .30 - w, .06, -.02)); worn = .62 + .38 * step(q.fbm(2.2, 4, .62, 77), .34, .50); return [(m * worn * (np.abs(q.NG[:, 0]) > .7) * step(q.z, .2, .9), '#a2472a', .55)]


def frieze(q):
    """Along the foot of the vault: a row of triangles between two lines, in the same red; the pattern repeats with the ring."""
    z = q.z - (ZS - .30); w = np.abs((q.x / (RING / 14)) % 1 - .5) * 2; e = .010; m = np.maximum(step(np.abs(z), .018 + e, .018), step(np.abs(z - .27), .018 + e, .018)); m = np.maximum(m, step(z, .03, .03 + e) * step(z / .235 - w, .06, -.02)); worn = .55 + .45 * step(q.fbm(1.9, 4, .62, 78), .36, .52); return [(m * worn, '#a2472a', .60)]


def mats(st):
    sd = st['seed']; soot = [(x + RING * i, y, 1.75, .70) for i in (-1, 0, 1, 2) for x, y in ((3.55, YB + .1), (1.05, YA - .1))]
    wall = KR.tuff('gate_tuff', sd, cut=1.0, crust=0, lichen=0, dust=.7, pitch=.085, fine=1.7, soot=soot, contrast=.9); dress = KR.tuff('gate_dress', sd + 1, cut=.55, crust=.10, lichen=.25, dust=.7, pitch=.055); return wall, dress


def arch(b, x0, x1, t, m, seed, near=True, far=True):
    """A rib left standing, cut by eye: the clear passage gets t narrower. Without its near or far side it ends flat: there the next ring goes on."""
    r = np.random.default_rng(seed); c = .05; p = [q if q[1] < ZS + 1e-6 else w for q, w in zip(G.outline(-OUT - .06)[0], G.outline(-OUT - .17)[0])]; n = len(p); S_ = [(x0, None), (x0, c - t), (x0 + (c if near else 0), -t), (x1 - (c if far else 0), -t), (x1, c - t), (x1, None)]; Q = np.zeros((n, 6, 3))
    for j, (x, e) in enumerate(S_):
        q = p if e is None else G.outline(-e)[0]; jx, je = (r.normal(0, .010, n), r.normal(0, .009, n)) if 0 < j < 5 and (near or j != 2) and (far or j != 3) else (np.zeros(n), np.zeros(n))
        for i, (y, z) in enumerate(q): k = 1 if y > YC else -1; up = max(0, z - ZS); L = math.hypot(y - YC, up) or 1; Q[i, j] = (x + jx[i], y + (y - YC) / L * je[i], z + up / L * je[i])
    for j, to in ((0, (-1, 0, 0)), (1, (-1, 0, 0)), (2, None), (3, (1, 0, 0)), (4, (1, 0, 0))):
        if (j < 2 and not near) or (j > 2 and not far): continue
        KT.grid(b, Q[:, j:j + 2], m, (lambda q: (0, YC - q[1], 2.4 - q[2])) if to is None else (lambda q, to=to: (to[0], (YC - q[1]) * .3, (2.4 - q[2]) * .3)))


def bench(b, x0, x1, m, seed=3):
    """Low bench of rock along both walls (it covers the pavement of the street); worn, the same section at both ends of a ring."""
    n = max(2, int(round((x1 - x0) / .77))); X = np.linspace(x0, x1, n + 1); r = np.random.default_rng(seed); J = r.normal(0, .014, (2, 7, 2)); J[:, 0] = J[:, 6] = 0
    for s in (0, 1):
        g = 1 if s else -1; Q = [[(x, YC + g * (k + (J[s, i % 6, 0] if j < 3 else 0)), z + (J[s, i % 6, 1] if j else 0)) for j, (k, z) in enumerate(((2.46, -.06), (2.47, .13), (2.53, .185), (2.95, .20), (3.75, .22)))] for i, x in enumerate(X)]; KT.grid(b, Q, m, lambda p: (0, YC - p[1], 2.4 - p[2]))
        for i, d in ((0, -1), (-1, 1)): c = np.array(Q[i] + [(Q[i][-1][0], Q[i][-1][1], -.06)], float); a = np.cross(c[2] - c[0], c[-1] - c[0]); b.face(c if a[0] * d > 0 else c[::-1], m, None, .5)


def niche(b, x, z, w, h, d, k, m, jars=()):
    """Arched niche in the wall with clay jars. → opening"""
    o = (x - w / 2, x + w / 2, z, z + h, w / 2, None, d); KT.back(b, o, m); [MP.jar(b, x + dx, d * .5, z, k, s, 7, handles=False) for dx, s in jars]; return o


def side(b, x0, x1, s, k, m, bay):
    """Upright wall between two ribs with its niches. s: 1 = left, -1 = right."""
    w = x1 - x0; o = RING * math.floor(x0 / RING); at = (lambda x: x + o - x0) if s > 0 else (lambda x: x1 - x - o)          # x: metres from the joint before this bay
    with b.at(x=x0 if s > 0 else x1, y=YC + s * (R + OUT), rot=0 if s > 0 else 180):
        H = []
        if s > 0:
            if bay % 2 == 0: H = [niche(b, at(1.55), .46, 1.15, 1.55, .52, k, m, ((-.24, .62), (.25, .46))), KT.lamp(b, at(3.55), k, m, 1.30)]
            else: H = [niche(b, at(1.10), .95, .62, .78, .38, k, m, ((0, .34),)), niche(b, at(2.05), .95, .62, .78, .38, k, m, ((0, .30),)), KT.lamp(b, at(3.55), k, m, 1.30)]
        else:
            H = ([KT.lamp(b, at(1.05), k, m, 1.30)] if x0 - o < .7 else []) + [niche(b, at(2.95), .46, 1.15, 1.55, .52, k, m, ((-.22, .44), (.24, .60)) if bay % 2 == 0 else ((0, .74),))]
            if x0 > .5 and bay % 2: H = H[:1]; KP.painted(b, at(3.75), at(2.15), 1.02, 1.62, 0, 4)
        KT.front(b, w, -.4, ZS, H, m, m)


def crown(b, x0, x1, m, seed, n=6):
    """The vault between two ribs: uneven, with the strokes of the pick."""
    p = [q for q in G.outline(-OUT, 14)[0] if q[1] >= ZS - 1e-6]; X = np.linspace(x0, x1, n + 1); V = np.array([[(x, y, z) for x in X] for y, z in p]); N = np.array([(y - YC, z - ZS) for y, z in p]); N /= np.linalg.norm(N, axis=1, keepdims=True); W = (V.reshape(-1, 3) - (x0, 0, 0)).astype(np.float32)
    d = (.16 * (fbm(W, .8, 3, .55, seed) - .42) + .09 * (fbm(W, 2.3, 2, .5, seed + 1) - .5)).reshape(len(p), -1); d[0] = d[-1] = 0; V[:, :, 1] += N[:, None, 0] * d; V[:, :, 2] += N[:, None, 1] * d; KT.grid(b, V, m, lambda q: (0, YC - q[1], 2.4 - q[2]))


def bay(b, x0, x1, k, wall, paint, i):
    for s in (1, -1): side(b, x0, x1, s, k, paint, i)
    crown(b, x0, x1, wall, 31 + i)


def floor(b, x0, x1, look): G.floor(b, x0, x1, look, '#c3a581')


def lamp(b, x, look): G.lamp(b, x, look, 5.45, shade='#8a5634')


def mouth(st, look):
    sd = st['seed']; TOP = 7.0; b = MP.MB('mouth', sd); wall, dress = mats(st); face = over(dress, 'gate_front', signs); paint = over(wall, 'gate_paint', frieze); D = 5.4
    L = Land(-2.8, D + 1.6, -11.4, 13.6, .10, floor=-4.6, seed=sd + 40); L.block(-.75, D + .75, -9.3, 11.5, -4.6, 13.6, r=1.9, batter=.045, k=.5, lobes=.30, seed=3)
    for x, y, h, rr, neck, c, cap in ((3.0, 8.6, 13.4, 3.5, .13, 41, None), (3.3, 4.4, 11.2, 2.7, .13, 45, None), (3.1, -3.7, 11.9, 3.1, .72, 42, .80), (3.2, -7.4, 10.9, 2.6, .13, 43, None)): L.cone(x, y, h, rr, neck, c, z0=7.2, lobes=.34, curve=1.06, k=.6, low=9, cap=cap)
    L.weather(KP.LOOK.dir, 1.2, fine=.4, benches=.22, mask=lambda x, y, z: 1 - .72 * np.exp(-((y - YC) / 4.9) ** 4 - np.clip((z - 7.4) / 1.2, 0, 9) ** 2) * (np.abs(x) < 3)); k = KP.KK(sd, crust=.5, land=L, drip=[(3.1, -3.7, 10.2, 1.0)])
    f = Face(b, k.rock, [(D, 11.2), (-.05, 11.2), (-.05, -9.0), (D, -9.0)], sd + 41, .50, r=3.0, depth=3.0, land=L, H=12.4, level=TOP, n=2100); near_ = lambda x, y: float(f.u[np.argmin(np.hypot(f.p[:, 0] - x, f.p[:, 1] - y))]); f.care = lambda V: np.interp(V[:, 2], (-4, -1.2, -.3), (.05, .25, 1.2)) * np.interp(V[:, 0], (1.5, 4.0), (1.0, .30))
    p = f.panel(near_(0, YC), 2 * R + 2.3, -1.0, 6.2 + 1.35, face, side=k.cut, inset=.10, rise=R + 1.0, to=180); p.o = np.array([0.0, YC, 0.0])
    with p.at(b): KP.band(b, -R - .05, -.95, 2 * R + .10, 6.2 + 1.0, R + .05, 0, face, .36, .08)
    p.holes.append((-R, R, -.95, 6.2, R, None, .52))
    p = f.panel(near_(0, 7.35), 1.42, 2.02, 4.30, k.cut, inset=.08, rise=.62)          # window with a light in it
    with p.at(b): p.holes.append(KP.window(b, -.46, 2.30, .92, 1.36, 0, k, 'glow'))
    p = f.panel(near_(0, -5.3), 1.14, 1.90, 3.62, k.cut, inset=.07, rise=.50)
    with p.at(b): p.holes.append(KP.window(b, -.34, 2.14, .68, 1.02, 0, k, 'dark'))
    for y, z, n, w in ((7.5, 5.05, 5, 2.3), (-5.35, 4.55, 5, 2.3)):          # pigeon houses, two rows under painted lime
        p = f.panel(near_(0, y), w, z - .15, z + 1.62, k.cut, inset=.08)
        with p.at(b): hs = [q for j in (0, 1) for q in KP.holes(-w / 2 + .14, w / 2 - .14, z + .02 + .78 * j, n, .19, .27)]; KP.backs(b, hs, 0, k.dark); p.holes += hs; [KP.painted(b, -w / 2 + .10, w / 2 - .10, z + .33 + .78 * j, z + .68 + .78 * j, 0, int(abs(y)) + j, rep=1.0) for j in (0, 1)]
    f.build(-4, f.H); X, Y = np.meshgrid(np.linspace(2.4, D, 12), np.linspace(-6.4, 8.6, 40)); V = np.column_stack([X.ravel(), Y.ravel(), np.maximum(L.at('form', X.ravel(), Y.ravel()) - .03, 6.75)]); i = (np.arange(39)[:, None] * 12 + np.arange(11)).ravel(); T = np.concatenate([np.column_stack([i, i + 1, i + 13]), np.column_stack([i, i + 13, i + 12])]); V, T = fewer(V, T, 160); sid = b._sid(); [b.face(V[t], k.rock, None, .5, False, sid) for t in T]          # the top behind the crest
    hat(b, 3.1, -3.7, float(L.at('form', 3.1, -3.7)) - .12, 1.35, k.basalt, 57, None, (5, -5), 40)
    with b.at(x=-.02, y=YC + R + .72, rot=-90): MP.lantern(b, 0, 0, 3.35, k, 1.5)
    with b.at(x=-.02, y=YC - R - .72, rot=-90): MP.lantern(b, 0, 0, 3.35, k, 1.5)
    r = b.r; KP.stones(b, [(-1.1 - .5 * r.random(), y + r.uniform(-.2, .2), 0, .22 + .30 * r.random()) for y in (5.8, 6.5, 8.4, 9.6, -3.6, -4.6, -6.9, -8.0)], k.rock, 5); KP.tufts(b, [(-1.0 - .5 * r.random(), y, 0) for y in np.concatenate([np.linspace(5.6, 10.6, 11), np.linspace(-3.4, -8.6, 11)])], k, .45)
    arch(b, .45, .98, .07, dress, sd + 60); bay(b, .96, RING - RIB + .02, k, wall, paint, 0); arch(b, RING - RIB, RING + RIB, .02, wall, sd + 61); bay(b, RING + RIB - .02, DEEP - RIB + .02, k, wall, paint, 1); arch(b, DEEP - RIB, DEEP, .02, wall, sd + 62, far=False)
    floor(b, 0.0, DEEP, look); bench(b, .10, DEEP, wall); lamp(b, RING * .62, look); lamp(b, DEEP - RING / 2, look); G.cable(b, .7, DEEP, YC + .55, S.metal('gate_iron', '#2b2a29', .3, 3, gloss=.3), n=5); st['mats'] = (k, wall, paint, dress); b.extras = dict(kind='gate', top=True); return b


def ring(st, look):
    k, wall, paint, _ = st['mats']; b = MP.MB('vault', st['seed'] + 50); arch(b, 0, RIB, .02, wall, st['seed'] + 62, near=False); bay(b, RIB - .02, RING - RIB + .02, k, wall, paint, 0); arch(b, RING - RIB, RING, .02, wall, st['seed'] + 62, far=False)
    floor(b, 0, RING, look); bench(b, 0, RING, wall); lamp(b, RING / 2, look); G.cable(b, 0, RING, YC + .55, S.metal('gate_iron', '#2b2a29', .3, 3, gloss=.3), n=3); b.extras = dict(kind='gate', top=True); return b
