"""Fairy chimneys of the Cappadocia kit: wide cones of tuff under slabs of basalt, alone and in groups, some of them lived in."""
import numpy as np
import kit_kapadokya_parts as P
import kit_kapadokya_rock as R
from surf import Mat
import kit_mardin_parts as MP
from kit_kapadokya_parts import KK, MBK
from kit_kapadokya_rain import Land
from kit_kapadokya_rock import Cone, hat

ALL = (-250., 110.)                                                              # closed all around, the seam lies at the back


def land(D, seed, extra=(), d=.075, k=.45, time=.70, curve=1.03, facet=.95, benches=.46, edge=.075, foot=None, fine=.18, **kw):
    """Land with the cones D (x, y, height, radius at the ground, radius of the neck, number[, hat or None]) and low shoulders without a skin of their own."""
    A = [*D, *extra]; x0, x1 = min(q[0] - q[3] for q in A) - 2.2, max(q[0] + q[3] for q in A) + 2.2; y0, y1 = min(q[1] - q[3] for q in A) - 2.2, max(q[1] + q[3] for q in A) + 2.2; L = Land(x0, x1, y0, y1, d, seed=seed)
    for q in A: L.cone(*q[:6], lobes=.34, curve=curve, k=k, cap=q[4] * 1.02 if len(q) > 6 and q[6] else None, facet=facet)
    return L.weather(P.LOOK.dir, time, fine=fine, benches=benches, edge=edge, foot=dict(seed=seed) if foot is None else foot, **kw)


def cones(b, k, L, D, n, **kw):
    """The skins of these cones on their land; every one ends between it and its neighbours."""
    o = [Cone(b, k.rock, q[0], q[1], min(q[2], float(L.at('form', q[0], q[1])) - .02), neck=q[4], seed=q[5], arc=ALL, step_=.42, land=L, others=[(w[0], w[1], q[3] / (q[3] + w[3])) for w in D if w is not q], n=m, **kw) for q, m in zip(D, n)]
    for c, q in zip(o, D):
        if len(q) > 6 and q[6]: hat(b, q[0] + .03, q[1] - .03, c.H - .16, q[6], k.basalt, q[5], kind=q[7] if len(q) > 7 else 'slab', rot=37 * q[5], tilt=((q[5] * 7) % 11 - 5, (q[5] * 5) % 9 - 4))
        else: c.tip()
    return o


def cell(b, c, deg, z, w, h, k, kind='dark', inset=.06, m=.16, rise=None, base=None, **kw):
    """One window cut into a cone: a small upright face with an opening in it."""
    p = c.panel(deg, w + 2 * m, (z - m * .8) if base is None else base, z + h + m * .9, k.cut, inset=inset, rise=(w / 2 + m) * .9)
    with p.at(b): p.holes.append(P.window(b, -w / 2, z, w, h, 0, k, kind, rise, **kw))
    return p


def dovecote(b, c, deg, z, k, n=4, rows=2, w=1.5, seed=0, inset=.05):
    """Painted front with rows of pigeon holes."""
    h = .62 * rows + .20; p = c.panel(deg, w, z, z + h, k.cut, inset=inset)
    with p.at(b):
        hs = [q for j in range(rows) for q in P.holes(-w / 2 + .14, w / 2 - .14, z + .20 + .62 * j, n, .17, .24)]; P.backs(b, hs, 0, k.dark); p.holes += hs
        for j in range(rows): P.painted(b, -w / 2 + .05, w / 2 - .05, z + .20 + .62 * j + .29, z + .20 + .62 * j + .29 + .22, 0, seed + j)
    return p


def foot(b, c, k, seed, n=7, a0=-200, a1=20):
    """Fallen stones and dry grass around the foot of a cone."""
    r = np.random.default_rng(seed); A = np.linspace(a0, a1, n) + r.uniform(-9, 9, n); Q = [c.on(a, 0.05, .10) for a in A]; P.stones(b, [(x, y, 0, .13 + .26 * r.random() ** 2) for x, y, _ in Q[::2]], k.rock, seed); P.tufts(b, [(x, y, .02) for x, y, _ in Q[1::2]], k)


def cone_a(name='cone_a'):
    """The common one: a broad cone with a shoulder in front, a small room and a dovecote."""
    b = MBK(name, 101); D = [(3.75, 3.85, 8.3, 3.65, .50, 4, 1.42, 'wedge')]; L = land(D, 3, [(1.9, 2.3, 3.3, 1.7, .10, 5), (5.6, 3.0, 2.6, 1.5, .10, 6)]); k = KK(101, land=L, drip=[(3.75, 3.85, 8.1, .9)], soot=[(1.7, 1.2, 5.3, .7)]); c, = cones(b, k, L, D, [1500])
    cell(b, c, -168, 3.0, .62, .88, k); cell(b, c, -80, 3.6, .52, .74, k); dovecote(b, c, -118, 5.0, k, 3, 1, 1.0, 1); c.build(-4, c.H); foot(b, c, k, 1); b.extras = dict(kind='rock'); return b


def cone_b(name='cone_b'):
    """The high one with a smaller sister at its side."""
    b = MBK(name, 102); D = [(4.0, 4.2, 11.2, 4.1, .58, 11, 1.80), (6.2, 2.7, 5.9, 2.4, .36, 12, 1.05, 'wedge')]; L = land(D, 11, [(2.1, 2.2, 4.2, 1.9, .10, 13)]); k = KK(102, land=L, drip=[(4.0, 4.2, 11.0, 1.0), (6.2, 2.7, 5.7, .7)]); c, d = cones(b, k, L, D, [1700, 700])
    cell(b, c, -172, 3.8, .66, .98, k, 'glow'); cell(b, c, -186, 6.2, .5, .7, k); dovecote(b, c, -112, 6.7, k, 4, 1, 1.25, 2); cell(b, d, -100, 1.7, .56, .82, k); c.build(-4, c.H); d.build(-4, d.H); foot(b, c, k, 2, 7, -230, -120); foot(b, d, k, 3, 5, -115, 30); b.extras = dict(kind='rock'); return b


def cone_c(name='cone_c'):
    """Without a hat: it fell long ago and lies at the foot; two sharp points are left, with rooms in them."""
    b = MBK(name, 103); D = [(4.9, 4.2, 10.2, 3.7, .13, 23), (1.8, 2.9, 7.8, 2.5, .11, 25)]; L = land(D, 23, [(6.8, 2.8, 3.6, 1.6, .10, 24)], time=.8, curve=1.16); k = KK(103, land=L, crust=.6); c, d = cones(b, k, L, D, [1350, 550])
    cell(b, d, -160, 1.6, .60, .92, k); cell(b, d, -84, 3.0, .40, .58, k); cell(b, c, -88, 2.7, .56, .84, k); cell(b, c, -118, 5.0, .44, .64, k, 'glow'); hat(b, 3.55, .55, -.12, .90, k.basalt, 5, .42, (14, -10), 20, n=130); c.build(-4, c.H); d.build(-4, d.H); foot(b, c, k, 4); b.extras = dict(kind='rock'); return b


def cone_small(name='cone_small'):
    b = MBK(name, 104); D = [(1.75, 1.75, 3.2, 1.5, .24, 31, .72)]; L = land(D, 31, d=.05, time=.5, creep=.0004, benches=.24, foot=dict(top=.30, seed=31)); k = KK(104, land=L, drip=[(1.75, 1.75, 3.1, .5)]); c, = cones(b, k, L, D, [700]); c.build(-4, c.H); foot(b, c, k, 5, 5); b.extras = dict(kind='rock'); return b


def cone_group_a(name='cone_group_a'):
    """Four that have grown together; in the right one somebody has a store."""
    b = MBK(name, 105); D = [(3.8, 4.1, 8.6, 3.7, .48, 41, 1.42, 'wedge'), (8.8, 6.0, 11.6, 5.0, .62, 42, 1.90), (13.3, 4.3, 7.4, 3.7, .42, 43, 1.25), (6.3, 2.5, 3.9, 2.2, .26, 44, .80, 'wedge')]; L = land(D, 5, d=.085, foot=dict(seed=5, free=[(12.4, .6, 1.4)])); k = KK(105, land=L, drip=[(q[0], q[1], q[2] - .2, q[4] * 1.6) for q in D], soot=[(12.6, 1.4, 3.7, .8)]); a, c, d, e = cones(b, k, L, D, [1250, 1450, 1150, 600])
    cell(b, a, -170, 2.9, .64, .98, k, 'glow'); cell(b, a, -92, 4.6, .52, .74, k); dovecote(b, a, -128, 5.6, k, 3, 1, .95, 3); cell(b, c, -108, 6.0, .66, .98, k); cell(b, c, -78, 7.6, .5, .7, k); dovecote(b, c, -96, 8.6, k, 3, 1, .95, 5)
    p = d.panel(-104, 1.7, -.6, 2.6, k.cut, rise=.5)
    with p.at(b): p.holes.append(P.door(b, -.42, .16, .84, 1.95, 0, k))
    cell(b, d, -72, 3.0, .52, .72, k); cell(b, d, -160, 4.1, .5, .7, k)
    for c_ in (a, c, d, e): c_.build(-4, c_.H)
    foot(b, a, k, 10, 6, -200, -80); foot(b, e, k, 11, 3, -120, -50); foot(b, d, k, 12, 5, -140, 20); b.extras = dict(kind='rock'); return b


def cone_group_b(name='cone_group_b'):
    """Three, one behind the other, with a saddle between them."""
    b = MBK(name, 106); D = [(4.3, 4.7, 10.4, 4.3, .56, 51, 1.70), (9.9, 4.3, 7.0, 3.8, .42, 52, 1.22, 'wedge'), (12.6, 7.6, 9.4, 4.2, .52, 53, 1.55)]; L = land(D, 7, [(2.4, 2.4, 3.5, 1.8, .10, 54)], d=.085); k = KK(106, land=L, drip=[(q[0], q[1], q[2] - .2, q[4] * 1.6) for q in D], crust=.55); a, c, d = cones(b, k, L, D, [1450, 1150, 1000])
    cell(b, a, -158, 2.0, .66, 1.0, k); cell(b, a, -122, 4.6, .6, .85, k, 'glow'); cell(b, a, -84, 5.9, .5, .7, k); dovecote(b, a, -104, 7.3, k, 3, 1, .9, 6); cell(b, c, -100, 2.1, .62, .9, k); dovecote(b, c, -80, 3.7, k, 3, 1, 1.0, 7); cell(b, d, -84, 5.8, .55, .8, k)
    for c_ in (a, c, d): c_.build(-4, c_.H)
    foot(b, a, k, 20, 6, -200, -60); foot(b, c, k, 21, 5, -110, 30); b.extras = dict(kind='rock'); return b


def calm(*spots):
    """Share of the rain for Land.weather: less of it where rooms are cut into the rock (x, y, radius)."""
    return lambda x, y, h: 1 - .75 * np.max([np.exp(-((x - a) ** 2 + (y - c) ** 2) / r ** 2) for a, c, r in spots], 0)


def cone_house_a(name='cone_house_a'):
    """Lived in: blue door up three steps, window with shutters, a wooden balcony above it, stove pipe, flower pots."""
    b = MBK(name, 107); D = [(4.1, 4.4, 10.6, 4.2, .60, 61, 1.75)]; L = land(D, 61, [(6.6, 3.7, 4.0, 1.9, .10, 62), (1.7, 5.2, 4.6, 1.8, .10, 63)], mask=calm((3.4, 1.4, 1.9), (.9, 3.4, 1.0)), foot=dict(seed=61, free=[(3.1, .2, 2.0)])); k = KK(107, door='#3d78a8', shut='#3d78a8', lit=.8, land=L, drip=[(4.1, 4.4, 10.4, 1.0)], soot=[(2.0, 2.4, 6.9, .8)]); c, = cones(b, k, L, D, [2100])
    p = c.panel(-104, 2.7, -.8, 3.0, k.cut, rise=.9, inset=.08); z = .45
    with p.at(b):
        p.holes.append(P.door(b, -.72, z, .98, 2.08, 0, k, lit=.9)); p.holes.append(P.window(b, .56, 1.25, .50, .78, 0, k, 'glass', flowers=1))
        for i in range(3): b.slab(-1.10, .65, -.28 - .30 * (3 - i), 0, .15 * i - (.0 if i else .5), .15 * (i + 1), k.step, .02)
        MP.lantern(b, .42, 0, 2.25, k); MP.clay_pot(b, -1.18, -.95, 0, k, 1.2, 1); MP.clay_pot(b, 1.0, -.50, 0, k, 1.1, 0); MP.tin_pot(b, .42, -.75, .15, k, 1, .8, 1)
    q = c.panel(-100, 2.2, 3.95, 6.25, k.cut, rise=.8, inset=.08)
    with q.at(b): q.holes += [P.door(b, -.76, 4.12, .80, 1.85, 0, k, stepw=0, lit=.8), P.window(b, .34, 4.70, .50, .82, 0, k, 'glass', shut=k.shut)]; P.balcony(b, -1.15, 1.15, 4.12, 0, k, 1.0, k.shut); MP.hang_rug(b, .10, .95, -.97, 5.04, k, 3, .85, sway=.08); MP.tin_pot(b, -.95, -.80, 4.12, k, 2, .9, 1)
    s = c.panel(-171, 1.7, 1.7, 3.5, k.cut, rise=.6, inset=.06)
    with s.at(b): s.holes.append(P.window(b, -.36, 2.05, .72, 1.0, 0, k, 'glass', shut=k.shut, flowers=0))
    cell(b, c, -190, 4.6, .5, .7, k, 'glow'); w = c.panel(-142, .5, 6.6, 7.1, k.cut, inset=.03)
    with w.at(b): P.stovepipe(b, 0, 0, 6.8, k, .40, 1.5)
    dovecote(b, c, -70, 6.5, k, 3, 1, .95, 8); c.build(-4, c.H); foot(b, c, k, 7, 6, -205, -140); foot(b, c, k, 8, 4, -60, 20); b.extras = dict(kind='large', door=round(float(p.spot(-.23, 0)[0]), 2), floors=2, wall=8.0); return b


def cone_house_b(name='cone_house_b'):
    """Two cones grown together: green door at street level, a ladder to the upper room, the higher one without a hat."""
    b = MBK(name, 108); D = [(3.5, 3.9, 8.3, 3.5, .48, 71, 1.40, 'wedge'), (6.9, 5.1, 11.0, 4.2, .14, 72)]; L = land(D, 71, [(8.4, 3.4, 3.8, 1.8, .10, 73)], d=.08, mask=calm((3.0, 1.2, 1.8), (5.9, 2.4, 1.3), (.8, 3.4, .9)), foot=dict(seed=71, free=[(3.0, .3, 2.0), (6.3, 1.0, 1.0)])); k = KK(108, door='#4f8059', shut='#4f8059', lit=.8, land=L, drip=[(3.5, 3.9, 8.1, .9)], soot=[(5.0, 3.3, 7.4, .8)], crust=.40); a, c = cones(b, k, L, D, [1600, 1700])
    p = a.panel(-98, 2.6, -.8, 2.8, k.cut, rise=.9, inset=.08)
    with p.at(b): p.holes += [P.door(b, -.86, .16, .92, 2.02, 0, k, lit=.7), P.window(b, .40, 1.0, .56, .86, 0, k, 'glass', shut=k.shut, flowers=1)]; MP.clay_pot(b, -1.12, -.55, 0, k, 1.2, 1); MP.jar(b, .60, -.60, 0, k, .62); MP.hang_lamp(b, .20, -.18, 2.42, k, '#ffb861', .9, .22, 1.6)
    q = c.panel(-104, 1.9, 3.5, 5.9, k.cut, rise=.8, inset=.08)
    with q.at(b): q.holes.append(P.door(b, -.42, 3.72, .84, 1.86, 0, k, stepw=0, lit=.9)); P.balcony(b, -.85, .85, 3.72, 0, k, .95, k.woodv, slats='bars')
    e = np.array(q.spot(1.02, 3.72, .60)); P.ladder(b, (float(e[0]) + .75, float(e[1]) - 1.55, 0), (float(e[0]), float(e[1]), 4.52), k)
    s = a.panel(-184, 1.45, 1.8, 3.4, k.cut, rise=.6, inset=.06)
    with s.at(b): s.holes.append(P.window(b, -.34, 2.1, .68, .95, 0, k, 'glass', shut=k.shut)); MP.hang_rug(b, -.40, .40, -.02, 2.05, k, 5, .75)
    cell(b, a, -128, 4.5, .46, .66, k); cell(b, c, -84, 6.6, .5, .7, k, 'glow'); dovecote(b, c, -114, 7.7, k, 3, 1, .95, 9); w = c.panel(-140, .5, 6.6, 7.1, k.cut, inset=.03)
    with w.at(b): P.stovepipe(b, 0, 0, 6.8, k, .40, 1.5)
    a.build(-4, a.H); c.build(-4, c.H); foot(b, a, k, 9, 6, -205, -130); foot(b, c, k, 10, 4, -70, 10); b.extras = dict(kind='large', door=round(float(p.spot(-.40, 0)[0]), 2), floors=2, wall=9.6); return b


def worn(m, k):
    """The same stone as it lies on the way: darker and as brown as the earth on it."""
    def f(q): d = dict(m.f(q)); d['c'] = d['c'] * np.asarray(k, np.float32); return d
    return Mat(m.name + '_w', f, avg=np.asarray(m.avg) * np.asarray(k), rough=m.rough, spec=m.spec)


def tuff_rubble(name='tuff_rubble'):
    """What breaks off at the edge of a step: plates and blocks at the outer end (y = 0), smaller and flatter towards the middle of the lane (y = 2.6), where only gravel is left. x = 0: the edge."""
    b = MBK(name, 109); r = np.random.default_rng(12); pale, warm, dark = worn(R.tuff('rub_a', 91, crust=.45, dust=.5), (.80, .71, .61)), worn(R.tuff('rub_b', 92, crust=.75, dust=.6, warm=.6), (.70, .59, .48)), P.once('basalt', lambda: R.basalt('kbasalt', 3)); k = P.KK(109); m = lambda i: (pale, warm, pale, warm, dark)[i % 5]
    for i, (x, y, a, c, h, rot) in enumerate(((-.30, .10, .36, .27, .20, 20), (.16, .34, .27, .21, .13, 75), (-.08, .72, .33, .22, .095, -15), (-.52, .52, .17, .14, .11, 50), (.20, .92, .16, .13, .07, 10), (-.34, 1.08, .24, .17, .055, 35), (.10, 1.30, .22, .15, .046, -40), (-.62, .98, .09, .075, .055, 0), (-.16, 1.62, .15, .11, .034, 60))): R.chunk(b, x, y, h * .30, a, c, h, m(i), 300 + i, 9, rot, .0)
    for i in range(26): y = .15 + 2.5 * r.random() ** .8; s = r.uniform(.018, .052) * (1.15 - .28 * y); R.chunk(b, r.normal(-.12, .24), y, s * .35, s * 1.25, s, s * .8, m(i + int(r.integers(3))), 340 + i, 4, 40 * i, .0)
    P.tufts(b, [(-.50, .22, .0), (.02, .50, .0), (-.72, .74, .0)], k, .26, 8); b.extras = dict(kind='prop'); return b


PROPS = {f.__name__: f for f in (tuff_rubble, cone_a, cone_b, cone_c, cone_small, cone_group_a, cone_group_b, cone_house_a, cone_house_b)}
