"""What is ridden on in the Cappadocia kit: roof terraces of the cave hotel, ledges of rock for the side lines, and the tunnel cut through the tuff.

Riding surfaces lie at z = 0. Terraces: y -1.9 … 5.5 (as terrace_12 of the Mardin kit). side_rock_12: like side_roof_12 (free strip ±1.30, foot at -7,
the street on the side of +y). side_rock_9: like side_wall_9 (±0.75, foot at -5, the stairs on the side of -y). The tunnel: kit_kapadokya_tunnel.py."""
import math
import numpy as np
import kit_kapadokya_parts as P
import kit_kapadokya_rock as R
import kit_mardin_parts as MP
import surf as S
from kit_kapadokya_parts import KK, MBK, once
from kit_kapadokya_rain import Land
from kit_kapadokya_rock import Face, Rock, hat
from kit_kapadokya_tunnel import tuff_tunnel_14, tuff_tunnel_14_r, tunnel_kw
from kit_street_race import over, tyres
from kit_street_walls import arrows
from noise import cells, step
from surf import C, Mat, mix, sc

FRONT, BACK = -1.9, 5.5


# ---------------------------------------------------------------------------------------------------- floors
def flags(name, seed=0, size=.72, path=None, worn=.6, c=('#dcc6a4', '#cfb692', '#e6d3b4', '#c8ad8a', '#d8bd9c')):
    """Terrace of split tuff slabs: irregular pieces, sand in the joints, polished where people walk. path: f(q) → 0..1"""
    pal = np.array([C(x) for x in c], np.float32)

    def f(q):
        n = q.fbm(2.4, 5, .6, seed + 1); fn = q.fbm(18, 4, .62, seed + 2); gr = q.fbm(70, 2, .6, seed + 3); w = np.stack([q.fbm(1.2, 2, .5, seed + 4), q.fbm(1.2, 2, .5, seed + 5)], 1) - .5; X = np.column_stack([q.x + w[:, 0] * .10, q.y + w[:, 1] * .10, np.zeros(q.n)]).astype(np.float32); _, e, r, _ = cells(X, size, .80, seed + 6); k = pal[np.clip(r * 5, 0, 4).astype(int)]; c = sc(k, (.82 + .30 * n) * (.88 + .22 * fn) * (.93 + .14 * gr)); jt = step(e + (fn - .5) * .010, .020, .007); c = mix(c, sc(np.broadcast_to(C('#a98c6b'), (q.n, 3)), .62 + .5 * fn), jt * .92); pt = np.zeros(q.n, np.float32) if path is None else path(q); c = mix(c, c * 1.12 + .02, pt * worn); du = step(q.fbm(.9, 5, .62, seed + 7), .52, .70) * (1 - pt * .7); c = mix(c, sc(np.broadcast_to(C('#d6b896'), (q.n, 3)), .78 + .35 * fn), du * .5); _, e2, r2, _ = cells(X * 1.0 + 4, size * 1.7, .9, seed + 8); cr = step(e2, .006, .001) * (r2 > .45); c = sc(c, 1 - .45 * cr * (1 - jt)); c = mix(c, c * 1.2, q.edge * .4); c = sc(c, 1 - .45 * step(q.ao, .12, .95))
        return dict(c=c, h=.007 * step(e, 0, .05) + .004 * n + .0018 * fn - .009 * jt - .004 * cr, paint=0., rough=.86 - .18 * pt)
    return Mat(name, f, avg='#cdb491', rough=.86, spec=.22)


def lane(q, y0=-1.5, y1=1.7): return step(q.y, y0 - .3, y0 + .3) * (1 - step(q.y, y1 - .4, y1 + .4))


def kerb(b, x0, x1, y0, y1, z, m, r, big=.95, h=.24, side='f'):
    """Edge of thick worn stones, no two alike."""
    x = x0
    while x < x1 - .02:
        w = big * (.7 + .6 * r.random()); w = x1 - x if x1 - x - w < .4 else w; o = .03 * r.random(); b.bevbox(x + .004, x + w - .004, y0 - o, y1, z - h, z + .012 * r.random() - .006, m, .035, 'b'); x += w


def deck(b, w, k, top, seed, cut=None):
    """Slabs of the terrace, thick stones along the front edge and the landing edge."""
    b.quad((.30, FRONT + .34, 0), (w - .02, FRONT + .34, 0), (w - .02, BACK, 0), (.30, BACK, 0), top); kerb(b, 0, w, FRONT - .10, FRONT + .345, 0, k.step, b.r)
    with b.at(x=.305, y=BACK, rot=-90): kerb(b, 0, BACK - FRONT - .30, -.42, 0, 0, k.step, b.r)
    b.extras = dict(kind='roof', top=[[0.0, 0.0], [float(w), 0.0]], surf='stone', wall=float(w))


def mass(x0, x1, y0, y1, z0, z1, seed, d=.085, lobes=.16, batter=.05, time=.7, spots=(), pad=1.0, r=.4, spare=.6, quiet=.15):
    """Land of a body of rock whose level top at z1 reaches from x0, y0 to x1, y1 (below it is wider): rain has cut its sides, the top was levelled by hand. spots: (x, y,
    radius) in front of rooms, where it is smoother; spare: so many metres below the top the rain does less and less, down to the share `quiet`."""
    o = batter * (z1 - z0 + .4) + .8 * lobes + .06; L = Land(x0 - o - pad, x1 + o + pad, y0 - o - pad, y1 + o + pad, d, floor=z0 - .5, seed=seed); L.block(x0 - o, x1 + o, y0 - o, y1 + o, z0 - .4, z1 - z0 + .9, r=r + o, batter=batter, k=.2, lobes=lobes, seed=seed)      # half a metre too high: the skin is cut off at z1
    return L.weather(P.LOOK.dir, time, fine=.2, benches=.34, edge=.08, mask=lambda x, y, z: (1 - (1 - quiet) * step(z, z1 - spare, z1 - .05)) * (1 - .7 * np.max([np.exp(-((x - a) ** 2 + (y - c) ** 2) / q ** 2) for a, c, q in spots], 0) if spots else 1))


class Level(Face):
    """Skin of a body with a level top, the upper edge a little worn: `worn` metres over the last hand's breadth."""
    worn = .045
    def rho(s, u, v): return super().rho(u, v) - s.worn * np.clip((np.asarray(v, float) - s.H + .16) / .16, 0, 1) ** 2


def terrace_rock(b, k, L, w, seed, n, y=FRONT, D=BACK):
    """The rock under a terrace: left end, front, right end; ends just below the kerb stones."""
    f = Level(b, k.rock, [(.16, D), (.16, y + .12), (w - .12, y + .12), (w - .12, D)], seed, .42, r=1.7, depth=1.7, land=L, H=-.16, level=9.0, n=n); f.care = lambda P: np.interp(P[:, 2], (-9, -5.5, -3.5, -.3), (.10, .45, 1.0, 1.1)) * np.where(P[:, 0] > w - .8, .45, 1.0); return f


def land_of(w, seed, spots, **kw): return mass(.10, w - .06, FRONT + .06, BACK + 1.2, -10.0, -.05, seed, spots=spots, **kw)


def under(z): return z                                                       # heights of the rooms below, from the riding line


def tuff_terrace_12(name='tuff_terrace_12'):
    """Breakfast terrace of the cave hotel: arbour with lamps and a low table, cushions along the wall, a small fairy chimney as a room at the back."""
    b = MBK(name, 501); w = 12.0; L = land_of(w, 111, [(2.35, FRONT, 1.0), (6.6, FRONT, 1.0), (10.4, FRONT, .9), (4.6, FRONT, 1.0), (0, 1.0, 1.3), (0, 3.9, 1.0)]); C_ = Land(7.3, 12.7, 2.0, 7.4, .06, floor=-.5, seed=113); C_.cone(10.0, 4.7, 4.45, 2.15, .34, 113, lobes=.36, curve=1.04, cap=.36).weather(P.LOOK.dir, .5, fine=.18, benches=.22, edge=.07, mask=lambda x, y, z: 1 - .75 * np.exp(-((x - 9.6) ** 2 + (y - 3.2) ** 2) / .8)); k = KK(501, 'pale', '#3b78ab', shut='#3b78ab', lit=.8, land=L); peak = R.tuff('k501peak', 501, crust=.45, land=C_, drip=[(10.0, 4.7, 4.2, .5)]); top = over(flags('kflags12', 3, path=lane), 'kflags12t', lambda q: [(tyres(q, .2, 12.2, .42), '#57483b', .85)]); f = terrace_rock(b, k, L, w, 111, 1250)
    for x, z, wd, h, kd in ((2.35, -3.1, .95, 1.55, 'glass'), (6.6, -3.1, .95, 1.55, 'glow'), (10.4, -3.0, .75, 1.15, 'glass')):
        p = f.panel(U_(f, x), wd + 1.0, z - .45, z + h + .55, k.cut, inset=.10, rise=.5)
        with p.at(b): p.holes.append(P.window(b, -wd / 2, z, wd, h, 0, k, kd, shut=k.shut if kd == 'glass' else None, flowers=1 if x < 3 else None))
    p = f.panel(U_(f, 4.6), 1.8, -7.6, -4.6, k.cut, inset=.12, rise=.6)
    with p.at(b): p.holes.append(P.door(b, -.48, -7.4, .96, 2.1, 0, k, nails=False)); b.slab(-.85, .85, -.62, .02, -7.55, -7.42, k.step, .03, '')
    for x, z in ((8.6, -6.6), (1.5, -6.9)):
        p = f.panel(U_(f, x), 1.3, z - .3, z + 1.4, k.cut, inset=.06, rise=.4)
        with p.at(b): p.holes.append(P.window(b, -.33, z, .66, .95, 0, k, 'glow' if x > 8 and x < 9 else 'dark'))
    q = f.panel(UL_(f, 1.0), 2.0, -3.5, -.95, k.cut, inset=.08, rise=.6)
    with q.at(b): q.holes.append(P.window(b, -.44, -3.05, .88, 1.45, 0, k, 'glass', shut=k.shut, flowers=0))
    q = f.panel(UL_(f, 3.9), 1.5, -3.2, -1.3, k.cut, inset=.06, rise=.5)
    with q.at(b): q.holes.append(P.window(b, -.33, -2.85, .66, .95, 0, k, 'glow'))
    f.build(-10, -.16); deck(b, w, k, top, 1); b.quad((.1, FRONT + .1, -.17), (w - .1, FRONT + .1, -.17), (w - .1, BACK, -.17), (.1, BACK, -.17), k.cut)
    # the low wall behind the lane: seat of stone with cushions, rugs over its back
    seat(b, k, 1.0, 7.6, 2.05, (0, 3, 6, 1, 4)); arbour(b, k, 1.2, 7.4, 2.35, 5.2, 2.45, 5); table(b, 3.2, 3.85, k); table(b, 5.6, 3.85, k, 1)
    for x, y, m in ((2.3, 3.9, 0), (4.4, 3.95, 2), (6.6, 3.9, 5), (3.2, 4.72, 7), (5.6, 4.72, 1)): MP.cushion(b, x, y, .0, .62, .62, .20, MP.fabric(m), rot=8 * ((x * 7) % 3 - 1), n=3)
    c = Rock(b, peak, C_, 10.0, 4.7, float(C_.at('form', 10.0, 4.7)) - .02, 7.95, 2.9, neck=.34, seed=113, arc=(-232., 52.), step_=.30, z0=-.2, n=330); hat(b, 10.0, 4.7, c.H - .06, .92, k.basalt, 31, None, (6, -5), 30); p = c.panel(c.front(9.75), 1.25, -.05, 2.05, k.cut, inset=.05, rise=.55)
    with p.at(b): p.holes.append(P.door(b, -.36, .02, .72, 1.72, 0, k, stepw=0, lit=.9, nails=False))
    q = c.panel(c.left(4.7), .62, 1.5, 2.45, k.cut, inset=.04, rise=.31)
    with q.at(b): q.holes.append(P.window(b, -.17, 1.68, .34, .50, 0, k, 'dark'))
    c.build(-.1, c.H); MP.jar(b, 8.35, 2.6, 0, k, .95, 9); MP.jar(b, 8.95, 2.35, 0, k, .65, 8); MP.clay_pot(b, 11.55, 2.45, 0, k, 1.5, 1); MP.clay_pot(b, .55, 2.35, 0, k, 1.4, 0); MP.clay_pot(b, .55, 5.05, 0, k, 1.6, 1); parapet(b, k, 0, w, BACK - .24, .55); return b


def U_(f, x): n = len(f.p) // 5; return float(np.interp(x, f.p[n:-n, 0], f.u[n:-n]))
def UL_(f, y): n = len(f.p) // 3; g = f.p[:n]; i = int(np.argmin(np.abs(g[:, 1] - y) + 9 * (g[:, 0] > g[:, 0].min() + .02))); return float(f.u[i])


def parapet(b, k, x0, x1, y, h): MP.wall_parapet(b, x0, x1, y, 0, k, h, .24)


def seat(b, k, x0, x1, y, rugs=(), h=.40, d=.62):
    """Stone bench with a back of low wall towards the lane: the wall carries rugs, the bench cushions."""
    MP.wall_parapet(b, x0, x1, y - .20, 0, k, .58, .20); b.box(x0 + .05, x1 - .05, y, y + d, 0, h, k.smooth, 'bf'); n = max(2, int((x1 - x0) / 1.15)); t = (x1 - x0 - .2) / n
    for i in range(n): MP.cushion(b, x0 + .1 + t * (i + .5), y + d / 2 + .02, h, t - .06, d - .08, .13, MP.fabric(3 if i % 2 else 0), n=3)
    r = b.r; g = np.linspace(x0 + .5, x1 - 1.3, max(1, len(rugs)))
    for i, (x, s_) in enumerate(zip(g, rugs)): MP.hang_rug(b, x + .15 * r.random(), x + .85 + .15 * r.random(), y - .10, .58, k, s_, .50, over=.30, thick=.14, n=4, fringe=False)


def arbour(b, k, x0, x1, y0, y1, h, n):
    """Poles with a roof of branches and lamps."""
    for x in np.linspace(x0, x1, 3):
        for y in (y0, y1): b.tube([(x, y, 0), (x + .02, y, h)], [.060, .048], k.woodv, 7)
    for y in (y0, y1): b.tube([(x0 - .3, y, h + .03), (x1 + .3, y + .03, h + .05)], .050, k.wood, 6, caps=True)
    for i in range(int((x1 - x0) / .62) + 1): x = x0 - .1 + .62 * i; b.tube([(x, y0 - .35, h + .10), (x + .06 * math.sin(i * 2.1), y1 + .30, h + .13)], .032, k.wood, 4, caps=True)
    for i in range(3): MP.hang_lamp(b, x0 + (x1 - x0) * (i + .5) / 3, (y0 + y1) / 2, h + .02, k, ('#ffb861', '#ff9448', '#ffd48a')[i], 1.15, .30, 1.8, 6)
    MP.vine(b, [(x1 + .08, y1 - .03, 0), (x1 + .10, y1 - .05, 1.2), (x1 + .04, y1 - .08, h + .12)], k, 46, .16, .15, 0, .035, 8, start=.10, rib=.13, out=(-1, 0, 0))
    P.canopy(b, k, [(x1 + .02, y1 - .12, h + .16), (x1 - 1.5, y1 - .85, h + .19), (x1 - 3.1, y1 - 1.35, h + .19), (x1 - 4.6, y0 + .75, h + .19), (x0 - .10, y0 + .15, h + .17)], .50, 150, ((.30, 'l'), (.44, 'r'), (.56, 'l'), (.68, 'r'), (.76, 'l'), (.86, 'r'), (.90, 'l'), (.97, 'e')), 5, 8)


def table(b, x, y, k, seed=0):
    """Low round copper table with breakfast: tea glasses, bread, olives, a small kettle."""
    b.lathe([(.30, 0), (.27, .05), (.15, .12), (.15, .22), (.32, .27)], k.woodv, 7, x, y, 0); MP.tray(b, x, y, .275, .52, k, k.copper, 12, tilt=0); gl = once('kglas', lambda: S.flat('kglas', '#a8432a', .15, .1, spec=.9, dirt=0)); wh = once('kporc', lambda: S.flat('kporc', '#f2ede2', .3, .04, spec=.6, dirt=0)); br = once('kbread', lambda: S.flat('kbread', '#c98a4a', .85, .25, dirt=0)); gr = once('kolive', lambda: S.flat('kolive', '#4a5226', .5, .3, dirt=0)); rd = once('ktomato', lambda: S.flat('ktomato', '#c23a24', .4, .2, dirt=0)); z = .29
    for i in range(4): a = math.radians(45 + 90 * i + 20 * seed); u, v = x + .36 * math.cos(a), y + .36 * math.sin(a); b.lathe([(.060, .006), (0, .008)], wh, 6, u, v, z); b.lathe([(.022, .008), (.027, .10), (0, .095)], gl, 5, u, v, z)
    for i, m in enumerate((gr, rd, wh)): a = math.radians(120 * i + 80 * seed); u, v = x + .17 * math.cos(a), y + .17 * math.sin(a); b.lathe([(.045, 0), (.085, .038), (0, .05)], m if i < 2 else wh, 7, u, v, z)
    b.blob(x - .02, y + .02, z + .05, .13, .10, .05, br, 3, .12, 6, 4); MP.kettle(b, x + .05, y - .22, z, k, .075, k.brass, 6)


def tuff_terrace_8(name='tuff_terrace_8'):
    """Small terrace in front of a carved hall: divan with rugs in an arch of the rock, oil jars, a cat in the morning sun."""
    b = MBK(name, 502); w = 8.0; L = land_of(w, 121, [(4.0, FRONT, 2.6), (0, .9, 1.3), (0, 3.6, 1.1)]); hall = Land(-1.0, 9.2, 2.0, 8.2, .07, floor=-.5, seed=123); hall.block(.35, w - .25, 3.45, 8.0, -.3, 2.3, r=1.2, batter=.10, k=.3, lobes=.20, seed=4).cone(2.5, 5.0, 4.9, 2.4, .13, 5, z0=1.2, lobes=.32, curve=1.05, low=9).cone(5.9, 5.1, 3.9, 2.1, .13, 6, z0=1.2, lobes=.32, curve=1.05, low=9).weather(P.LOOK.dir, .55, fine=.18, benches=.24, edge=.07, mask=lambda x, y, z: 1 - .7 * np.exp(-((x - 4.0) ** 2 + (y - 3.5) ** 2) / 5.0)); k = KK(502, 'honey', '#4d8060', shut='#4d8060', lit=.8, land=L); peak = R.tuff('k502peak', 502, crust=.45, land=hall); top = over(flags('kflags8', 9, .64, path=lane), 'kflags8t', lambda q: [(tyres(q, .2, 8.2, .42), '#57483b', .85)]); f = terrace_rock(b, k, L, w, 121, 1050)
    p = f.panel(U_(f, 4.0), 5.4, -4.0, -.75, k.cut, inset=.10, rise=.7)
    with p.at(b): p.holes += [P.door(b, -.52, -3.6, 1.04, 2.2, 0, k, lit=.9), P.window(b, -2.0, -3.0, .80, 1.3, 0, k, 'glass', shut=k.shut), P.window(b, 1.25, -3.0, .80, 1.3, 0, k, 'glow')]; P.balcony(b, -1.0, 1.0, -3.62, 0, k, .9, k.shut); MP.hang_rug(b, -.45, .45, -.88, -2.7, k, 2, .85)
    for x, z in ((1.5, -7.0), (5.6, -6.6)):
        p = f.panel(U_(f, x), 1.4, z - .3, z + 1.4, k.cut, inset=.06, rise=.45)
        with p.at(b): p.holes.append(P.window(b, -.35, z, .70, 1.0, 0, k, 'dark' if x < 3 else 'glass'))
    q = f.panel(UL_(f, .9), 2.2, -3.5, -.95, k.cut, inset=.08, rise=.6)
    with q.at(b): q.holes.append(P.window(b, -.42, -3.05, .84, 1.40, 0, k, 'glow', flowers=1))
    q = f.panel(UL_(f, 3.6), 1.9, -3.1, -1.5, k.cut, inset=.05)
    with q.at(b): h = P.holes(-.8, .8, -2.85, 4); P.backs(b, h, 0, k.dark); q.holes += h; P.painted(b, -.82, .82, -2.5, -2.1, 0, 2)
    f.build(-10, -.16); deck(b, w, k, top, 2); b.quad((.1, FRONT + .1, -.17), (w - .1, FRONT + .1, -.17), (w - .1, BACK, -.17), (.1, BACK, -.17), k.cut)
    g = Face(b, peak, [(.4, BACK + .1), (.4, 3.7), (4.0, 3.5), (w - .3, 3.8), (w - .3, BACK + .1)], 123, .34, r=1.5, depth=1.5, land=hall, H=5.0, level=2.0, n=620); p = g.panel(U_(g, 4.0), 5.6, -.05, 2.35, k.cut, inset=.10, rise=.7)
    with p.at(b): p.holes += [(-2.35, -.15, .42, 2.15, .85, None, .75), P.door(b, .35, .02, .90, 2.0, 0, k, stepw=0, lit=.9), P.window(b, 1.65, .75, .62, .95, 0, k, 'glass', shut=k.shut)]; b.quad((-2.45, .74, .30), (-.05, .74, .30), (-.05, .74, 2.25), (-2.45, .74, 2.25), P.glow(2.4, 2.0, 1)); [MP.cushion(b, x, .36, .42, .70, .64, .14, MP.fabric(i * 3), n=3) for i, x in enumerate((-1.95, -1.25, -.55))]; MP.hang_rug(b, -1.75, -.75, .02, .44, k, 3, .36, over=.2, thick=.03, fringe=False); MP.lantern(b, .12, 0, 1.95, k)
    g.build(-.05, g.H); MP.wall_parapet(b, .9, 3.4, 2.02, 0, k, .50, .20); MP.hang_rug(b, 1.3, 2.3, 2.12, .50, k, 0, .44, over=.3, n=4, fringe=False); MP.hang_rug(b, 2.45, 3.15, 2.12, .50, k, 4, .44, over=.3, n=4, fringe=False); table(b, 2.2, 2.85, k); MP.jar(b, 7.35, 2.75, 0, k, 1.05, 9); MP.jar(b, 6.75, 2.45, 0, k, .75, 8); MP.clay_pot(b, 4.35, 2.55, 0, k, 1.4, 1); MP.clay_pot(b, .45, 2.2, 0, k, 1.4, 0); MP.clay_pot(b, 5.75, 2.45, 0, k, 1.1, 1); MP.cat(b, 3.75, 2.12, 0, -60); return b


# ---------------------------------------------------------------------------------------------------- ledges beside the street
def trod(name, seed, half, L, arr=(), col='#b5361f', beds=None):
    """Riding surface of a ledge: levelled rock with old strokes of the pick, hollowed by wheels, painted signs at the start."""
    base = R.tuff(name + 'b', seed, cut=.75, crust=.35, lichen=.35, rills=0, tint=0.0, dust=0, worn=lambda q: np.exp(-(q.y / (half * .55)) ** 2) * .9); return over(base, name, arrows(arr, col, .55, half=half * .80, x1=L, rub=.26))


def ledge(b, L, h, foot, seed, crust, n, spots=(), more=.5, **kw):
    """Free-standing rib of rock with a level top, h: half its width. The rain takes about `more` metres off the upper edges of a narrow rib: it begins so much
    broader, so that the top really is as wide as it is ridden. → skin, paint"""
    g = mass(.04 - more, L - .04 + more, -h - more, h + more, -foot, 0.0, seed + 1, d=.065, spots=spots, r=min(.35, h * .5), pad=.9, **kw); k = KK(seed, crust=crust, land=g); m = L / 2; f = Level(b, k.rock, [(m, -h), (L - .04, -h), (L - .04, h), (.04, h), (.04, -h), (m, -h)], seed + 1, .36, r=h * .9, depth=h * .9, land=g, H=0.0, level=9.0, n=n); f.nn[0] = f.nn[-1] = (f.nn[0] + f.nn[-1]) / np.linalg.norm(f.nn[0] + f.nn[-1]); f.T[:, 0] = f.T[:, -1] = (f.T[:, 0] + f.T[:, -1]) / 2; f.care = lambda P: np.interp(P[:, 2], (-foot, -foot * .6, -2.0, -.2), (.15, .5, 1.0, 1.3)); return f, k      # the line ends where it began


def lid(b, at, m, z=0.0):
    """Closes the top of a ledge exactly along the edge of its skin, the faces of which begin at the number `at` in the builder.
    → f(x, side, inset): where the torn edge lies there, so that nothing that is put on it hangs in the air"""
    E = set(); key = lambda p: tuple(np.round(p, 4).tolist())
    for t in b.f[at:]: E |= {(key(b.v[i]), key(b.v[j])) for i, j in zip(t, t[1:] + t[:1])}
    to = {q: p for p, q in E if (q, p) not in E and abs(p[2] - z) < .06 and abs(q[2] - z) < .06}; o = [next(iter(to))]; left = set(to) - {o[0]}      # edges that belong to one triangle only, the other way round
    while left: n = to.get(o[-1]); n = n if n in left else min(left, key=lambda p: math.hypot(p[0] - o[-1][0], p[1] - o[-1][1])); o.append(n); left.discard(n)
    b.face([(x, y, z) for x, y, _ in o], m, None, .5); P_ = np.array([(p[0], p[1]) for p in o]); mid = P_[:, 1].mean()

    def rim(x, side, inset=.08):
        e = P_[(P_[:, 1] - mid) * side > 0]; e = e[np.argsort(e[:, 0])]; near = np.interp(np.linspace(x - .16, x + .16, 7), e[:, 0], e[:, 1]); return float((near * side).min() * side - side * inset)      # the narrowest place within a hand's breadth
    return rim


def side_rock_12(name='side_rock_12'):
    b = MBK(name, 503); L = 12.0; f, k = ledge(b, L, 1.56, 7.0, 503, .45, 1250, [(2.6, 1.6, .7), (6.3, 1.6, .8), (9.6, 1.6, .7), (0, 0, .9)], lobes=.17, batter=.045, quiet=.06); m = trod('ktrod12', 505, 1.3, L, (1.0, 1.85, 2.7)); side_ = f.p[:, 1] > 1.4; ux = lambda x: float(f.u[side_][np.argmin(np.abs(f.p[side_, 0] - x))])
    for x, z, w, h, kd in ((2.6, -2.7, .62, .9, 'dark'), (6.3, -2.9, .70, 1.0, 'glow'), (9.6, -2.5, .55, .8, 'dark')):
        p = f.panel(ux(x), w + .40, z - .22, z + h + .32, k.cut, inset=.06, rise=.4)
        with p.at(b): p.holes.append(P.window(b, -w / 2, z, w, h, 0, k, kd))
    end = (f.p[:, 0] < .1) & (np.abs(f.p[:, 1]) < .3); p = f.panel(float(f.u[end].mean()), 1.5, -2.9, -1.0, k.cut, inset=.05, rise=.5)
    with p.at(b): p.holes.append(P.window(b, -.36, -2.6, .72, 1.05, 0, k, 'glow'))
    at = len(b.f); f.build(-7, 0); rim = lid(b, at, m); P.tufts(b, [(x, rim(x, s_, .07), 0) for x, s_ in ((1.7, 1), (3.9, 1), (4.4, -1), (6.9, 1), (8.3, -1), (10.9, 1))], k, .20, 7); P.stones(b, [(x, rim(x, -1, r_ * .95), -.02, r_) for x, r_ in ((5.4, .10), (9.2, .13), (2.9, .09))], k.rock, 3); b.extras = dict(kind='roof', top=[[0.0, 0.0], [L, 0.0]], surf='stone', half=1.30, body=7.0); return b


def side_rock_9(name='side_rock_9'):
    b = MBK(name, 506); L = 9.0; f, k = ledge(b, L, .75, 5.0, 506, .40, 760, [(5.6, -.8, .6), (7.2, -.8, .6)], lobes=.05, batter=.02, quiet=0, spare=.5, time=1.0, more=.54); m = trod('ktrod9', 508, .75, L, (1.10, 1.95, 2.80)); side_ = f.p[:, 1] < -.6; ux = lambda x: float(f.u[side_][np.argmin(np.abs(f.p[side_, 0] - x))])
    for x, z, w, h in ((5.6, -1.75, .50, .72), (7.2, -2.15, .42, .60)):
        p = f.panel(ux(x), w + .34, z - .20, z + h + .28, k.cut, inset=.04, rise=.35)
        with p.at(b): p.holes.append(P.window(b, -w / 2, z, w, h, 0, k, 'dark', depth=.2))
    at = len(b.f); f.build(-5, 0); rim = lid(b, at, m); P.tufts(b, [(x, rim(x, s_, .06), 0) for x, s_ in ((1.5, 1), (3.6, -1), (4.9, 1), (6.6, 1), (8.2, -1))], k, .16, 6); b.extras = dict(kind='wall', top=[[0.0, 0.0], [L, 0.0]], surf='stone', half=.75, body=5.0); return b


# ---------------------------------------------------------------------------------------------------- how they are baked
def ride_eyes(L, y0=0.0): return np.array([(x, y, z) for x in (-30, -14, -8, -4, 0, 3, 6, 9) for y, z in ((0, 3.4), (-1.0, 2.6), (.9, 4.2))] + [(x, y, z) for x in (-8, 0, L / 2, L, L + 6) for y, z in ((-9, -2), (-11, 2), (-14, 5), (-20, 7))] + [(-12, -4, 1), (-16, -2, -2), (-9, -5, -3)], np.float32)


def side_eyes(L, s):
    """Eyes beside a ledge: s = side of the street."""
    return np.array([(x, y, z) for x in (-42, -24, -13, -7, -3, 1, 5, 9) for y, z in ((0, 3.4), (s * 2.2, 3.0), (s * 3.6, 4.0), (s * 5.5, 4.5))] + [(x, s * 3.0, z) for x in (-9, -3, 3, 8) for z in (-.6, 1.2, 2.0)] + [(-16, s * 2.5, 1.0), (-9, 0, .8), (L + 6, s * 2.5, 2.0), (L + 10, s * 3.5, .5)] + ([] if s > 0 else [(L * t, y, z) for t in (.2, .5, .8) for y, z in ((-4, 1.5), (-10, 4), (-15, 5))]), np.float32)


def side_weight(s):
    def w(d):
        c = d.V[d.tri].mean(1); n = d.fn; k = np.interp(c[:, 2], (-6.5, -4.0, -2.4, -.3), (.40, .58, .85, 1.0)); k = np.where((n[:, 2] > .7) & (c[:, 2] > -.05), 1.7, k); k = np.where(n[:, 0] < -.7, k * 1.25, k); k = np.where(n[:, 1] * s < -.5, k * (.18 if s > 0 else .14), k); return np.where(n[:, 0] > .7, k * .45, k)
    return w


def deck_weight(d):
    """The game lays its own sharp stone tile over the lane (biome: pave) and takes only the soft light from here."""
    m = np.array([x.name.startswith('kflags') for x in d.mats])[d.mat]; c = d.V[d.tri].mean(1); n = d.fn; k = np.where(m & (c[:, 1] < 2.1), .60, 1.05); k = np.where(m & (c[:, 1] > 2.1), .8, k); k = np.where((n[:, 0] < -.55) & (c[:, 2] < 0), 1.35, k); k = np.where((c[:, 2] < -4.4), k * .62, k); return np.where((n[:, 0] > .75), k * .6, k)


def low_ground(z, w=0): return (P.ground_plate(z),)


BAKE = {'tuff_terrace_12': lambda m: dict(cams=ride_eyes(12.0), weight=deck_weight, low=.9, extra=low_ground(-7.6)), 'tuff_terrace_8': lambda m: dict(cams=ride_eyes(8.0), weight=deck_weight, low=.9, extra=low_ground(-7.6)), 'side_rock_12': lambda m: dict(cams=side_eyes(12.0, 1), weight=side_weight(1), low=1.0, rear=True, extra=low_ground(-4.2)), 'side_rock_9': lambda m: dict(cams=side_eyes(9.0, -1), weight=side_weight(-1), low=1.0, extra=low_ground(-3.4)), 'tuff_tunnel_14': tunnel_kw, 'tuff_tunnel_14_r': tunnel_kw}
PROPS = {f.__name__: f for f in (tuff_terrace_12, tuff_terrace_8, side_rock_12, side_rock_9, tuff_tunnel_14, tuff_tunnel_14_r)}
