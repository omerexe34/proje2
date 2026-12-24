"""Cave houses of the Cappadocia kit: the front rooms built of sawn tuff, the back rooms cut into the rock that rises behind them; and the cave hotel."""
import kit_kapadokya_parts as P
import kit_kapadokya_rock as R
import kit_mardin_left as W
import kit_mardin_parts as MP
from kit_kapadokya_parts import KK, MBK
from kit_kapadokya_rain import Land
from kit_kapadokya_rock import hat
from kit_mardin_parts import BASE, arch_pts, block
from noise import step

HOLES = P.holes


def crag(x0, x1, y0, y1, z0, wall, peaks, seed, time=1.3, d=.07, calm=.12, lobes=.10, batter=.09):
    """Land of the rock over a rectangle: upright walls, above them peaks (x, y, height, radius, neck, number[, hat, kind]) that the rain has worked on much longer. calm: how
    much of the rain the walls get, where rooms are cut."""
    L = Land(x0 - 1.3, x1 + 1.3, y0 - 1.3, y1 + 1.3, d, floor=z0 - .7, seed=seed); L.block(x0, x1, y0, y1, z0, wall, r=.7, batter=batter, lobes=lobes, seed=seed); z = z0 + wall
    for q in peaks: L.cone(*q[:6], z0=min(z - .5, q[2] - 3), lobes=.34, curve=1.05, k=.45, cap=q[4] * 1.02 if len(q) > 6 and q[6] else None)
    return L.weather(P.LOOK.dir, time * .6, fine=.18, benches=.24, edge=.08, mask=lambda x, y, h: calm + (1 - calm) * step(h, z - .5, z + .8))


def rock(b, k, L, peaks, x0, y0, z0, n=2000, beside=(), x1=None, y1=None, low=.6, **kw):
    """Its skins: the first peak carries the whole body, the others stand on it; stone hats. beside: axes of another rock on the same land; low: how far under the saddle
    the smaller peaks begin. → rock, to cut rooms into; build() does all of it"""
    q = peaks[0]; S_ = [R.saddle(L, q, w) for w in peaks[1:]]; F_ = [min([z] + [R.saddle(L, g, w) for g in beside]) for w, z in zip(peaks[1:], S_)]; top = lambda w: min(w[2], float(L.at('form', w[0], w[1])) - .02); f = R.Rock(b, k.rock, L, q[0], q[1], top(q), x0, y0, x1, y1, q[4], q[5], n=n, z0=z0 - .1, others=[(w[0], w[1], .5, z - .15) for w, z in zip(peaks[1:], S_)] + list(beside), **kw)
    f.more = [R.Rock(b, k.rock, L, w[0], w[1], top(w), x0, y0, x1, y1, w[4], w[5], arc=(-250., 110.), z0=z - 1.6, n=int(n * .32), others=[(q[0], q[1], .5), *[g[:3] for g in beside]]) for w, z in zip(peaks[1:], F_)]; f.low = [z - low for z in F_]
    for c, w in zip([f, *f.more], peaks):
        if len(w) > 6 and w[6]: hat(b, w[0], w[1], c.H - .16, w[6], k.basalt, w[5], kind=w[7] if len(w) > 7 else 'slab', rot=41 * w[5], tilt=((w[5] * 7) % 11 - 5, (w[5] * 5) % 9 - 4))
        else: c.tip()
    f.v0 = z0; return f


def finish(f):
    """After all rooms have been cut."""
    f.build(f.v0, f.H); [c.build(z, c.H) for c, z in zip(f.more, f.low)]


def U(f, x): return f.front(x)
def UL(f, y): return f.left(y)


def coping(b, x0, x1, y0, y1, z, k, left=True):
    """Low wall of the terrace along the front and the left edge with worn cap stones."""
    MP.wall_parapet(b, x0, x1, y0, z, k, .62, .22)
    if left:
        with b.at(x=x0 + .22, y=y1, rot=-90): MP.wall_parapet(b, 0, y1 - y0 - .22, -.22, z, k, .62, .22)


def cave_house_a(name='cave_house_a'):
    """Blue house: ground floor of sawn stone with a carved portal, terrace on its roof, the rock with two storeys of rooms behind."""
    b = MBK(name, 201); w, D, z1 = 7.2, 6.4, 3.45; zr = 3.2; pk = [(4.4, 5.3, 11.7, 3.5, .46, 21, 1.35), (1.7, 6.0, 8.8, 2.0, .12, 22)]; L_ = crag(.05, w - .05, 1.75, D + 1.6, zr, 1.9, pk, 21); k = KK(201, 'honey', '#3b78ab', shut='#3b78ab', lit=.55, land=L_, drip=[(4.5, 5.0, 10.4, 1.0)], soot=[(5.9, 1.3, 7.6, .8)])
    hs = [MP.portal(b, 2.72, .16, 1.55, 2.75, 0, k, arch_pts, dw=1.0, dh=2.0, pat='rosette', steps=1, deep=.40, fan='star', fw=.16)]
    hs += [MP.arched(b, .72, .95, .92, 1.55, 0, k, arch_pts, ring='vouss', grille=False, open_shut=k.shut), MP.arched(b, 5.40, .95, .92, 1.55, 0, k, arch_pts, ring='vouss', grille=False, open_shut=k.shut)]; P.box_flowers(b, 1.18, -.20, .95, .95, k, 1); P.box_flowers(b, 5.86, -.20, .95, .95, k, 1)
    with W.side(b, 0, D): L = [MP.arched(b, 2.05, 1.15, .82, 1.35, 0, k, arch_pts, ring='vouss', grille=False, open_shut=k.shut), P.window(b, 4.55, 1.85, .50, .70, 0, k, 'glass')]; MP.jar(b, 3.6, -.30, 0, k, .75); MP.clay_pot(b, 5.55, -.28, 0, k, 1.2, 1); W.spout(b, 4.0, z1 - .30, k, .5)
    zc = MP.crown(b, 0, w, 0, z1 - .52, k, 'zig', .15, .20, right=True)
    with W.side(b, 0, D): W.edge(b, D, zc, k, .16)
    block(b, 0, w, 0, D, BASE, zc - .10, k, hs, W.turn(L, D)); b.box(-.03, w + .03, -.04, 0, BASE, .28, k.big, 'b'); z = zc - .10
    f = rock(b, k, L_, pk, .05, 1.75, z - .42, 1900, x1=w - .05, y1=D); c = U(f, 2.2); p = f.panel(c, 3.3, z - .2, z + 2.75, k.cut, inset=.10, rise=.5)
    with p.at(b): p.holes += [P.door(b, -1.30, z + .02, .92, 2.05, 0, k, stepw=0, lit=.7), P.window(b, .25, z + .75, .70, 1.0, 0, k, 'glass', shut=k.shut), P.window(b, 1.12, z + 1.0, .34, .5, 0, k, 'dark', sill=False)]; MP.lantern(b, -.14, 0, z + 2.0, k)
    q = f.panel(U(f, 5.6), 1.5, z + .5, z + 2.3, k.cut, inset=.06, rise=.5)
    with q.at(b): q.holes.append(P.window(b, -.38, z + .85, .76, 1.05, 0, k, 'glow'))
    q = f.panel(U(f, 4.2), 1.8, z + 3.45, z + 4.95, k.cut, inset=.05)
    with q.at(b): hs2 = HOLES(-.76, .76, z + 3.66, 4) + HOLES(-.76, .76, z + 4.36, 4); P.backs(b, hs2, 0, k.dark); q.holes += hs2; P.painted(b, -.84, .84, z + 3.98, z + 4.28, 0, 1); P.painted(b, -.84, .84, z + 4.68, z + 4.90, 0, 4)
    q = f.panel(UL(f, 5.4), 1.2, z + .5, z + 2.05, k.cut, inset=.05, rise=.5)
    with q.at(b): q.holes.append(P.window(b, -.30, z + .72, .60, .90, 0, k, 'glass', shut=k.shut))
    finish(f); coping(b, 0, w, .02, 1.6, z, k); MP.hang_rug(b, 4.05, 5.0, .13, z + .62, k, 2, .44, over=.5, sway=.08); MP.tin_pot(b, .55, .13, z + .62, k, 0, .8, 1); MP.tin_pot(b, 3.35, .13, z + .62, k, 2, .8, 0); MP.clay_pot(b, 6.55, .75, z, k, 1.2, 1)
    P.stovepipe(b, *f.on(U(f, 6.3), z + 2.9), k, .42, 1.6); b.extras = dict(kind='house', door=3.5, floors=3, wall=w); return b


def cave_house_b(name='cave_house_b'):
    """Narrow house cut entirely out of one rock: carved pilasters and blind arches, brown door, wooden balcony, a hat of basalt."""
    b = MBK(name, 202); w, D = 5.8, 6.0; pk = [(3.2, 3.8, 12.2, 3.0, .14, 33), (1.2, 5.0, 9.2, 1.7, .12, 34)]; L_ = crag(.05, w - .05, .42, D + 1.4, 0, 5.4, pk, 33); k = KK(202, 'pale', '#7b4f30', shut='#7b4f30', lit=.6, land=L_, soot=[(1.0, .9, 8.0, .7)], crust=.5); f = rock(b, k, L_, pk, .05, .42, -4.0, 2100, x1=w - .05); p = f.panel(U(f, 2.9), 4.5, -.9, 3.3, k.cut, inset=.10)
    with p.at(b):
        p.holes += [P.door(b, -1.55, .30, 1.02, 2.20, 0, k, lit=.8), P.window(b, .30, 1.10, .74, 1.15, 0, k, 'glass', shut=k.shut, flowers=1)]; [b.slab(-1.95 + .12 * i, -.15 - .12 * i, -.28 - .30 * (1 - i), 0, .15 * i - (.4 if not i else 0), .15 * (i + 1), k.step, .02) for i in range(2)]
        for x in (-2.02, -.22, 1.72): b.bevbox(x - .10, x + .10, -.09, .02, -.5, 2.62, k.cut, .02, 'ub'); b.slab(x - .15, x + .15, -.13, .02, 2.62, 2.74, k.cut, .02, ''); b.slab(x - .14, x + .14, -.12, .02, .0, .22, k.cut, .02, '')
        for a, c in ((-2.02, -.22), (-.22, 1.72)): P.band(b, a + .10, 2.74, c - a - .20, .001 + .42, .42, 0, k.cut, .10, .05, foot=False)
        MP.lantern(b, -.22, -.09, 2.35, k); MP.clay_pot(b, -.10, -.42, 0, k, 1.2, 0); MP.clay_pot(b, 1.75, -.40, 0, k, 1.3, 1)
    q = f.panel(U(f, 2.9), 3.6, 4.1, 6.85, k.cut, inset=.10, rise=.9)
    with q.at(b): q.holes += [P.door(b, -.44, 4.32, .88, 1.95, 0, k, stepw=0, lit=.85), P.window(b, -1.45, 4.95, .55, .85, 0, k, 'glass'), P.window(b, .92, 4.95, .55, .85, 0, k, 'glass')]; P.balcony(b, -1.55, 1.55, 4.32, 0, k, .90, k.sash, slats='bars'); MP.hang_rug(b, -1.35, -.45, -.88, 5.25, k, 1, .85, sway=.08); MP.tin_pot(b, 1.30, -.62, 4.32, k, 0, .9, 1); MP.tin_pot(b, .95, -.66, 4.32, k, 3, .8, 0)
    q = f.panel(U(f, 3.1), 1.6, 7.55, 8.55, k.cut, inset=.05)
    with q.at(b): h = HOLES(-.70, .70, 7.75, 4); P.backs(b, h, 0, k.dark); q.holes += h; P.painted(b, -.74, .74, 8.08, 8.44, 0, 2)
    q = f.panel(UL(f, 3.0), 1.7, 1.2, 3.1, k.cut, inset=.06, rise=.5)
    with q.at(b): q.holes.append(P.window(b, -.38, 1.55, .76, 1.10, 0, k, 'glass', shut=k.shut))
    q = f.panel(UL(f, 5.0), 1.2, 4.6, 6.1, k.cut, inset=.05, rise=.5)
    with q.at(b): q.holes.append(P.window(b, -.30, 4.85, .60, .85, 0, k, 'glow'))
    finish(f); P.stovepipe(b, *f.on(U(f, 1.0), 6.9), k, .40, 1.6); b.extras = dict(kind='house', door=2.0, floors=3, wall=w); return b


def cave_house_c(name='cave_house_c'):
    """House with an open hall: two arches on the street, a stone stair to the roof terrace on the left, vaulted upper room."""
    b = MBK(name, 203); w, D = 8.6, 6.8; zr = 3.45; pk = [(5.5, 5.9, 12.2, 3.7, .13, 47), (2.2, 5.9, 9.7, 2.6, .12, 48)]; L_ = crag(.05, w - .05, 2.6, D + 1.6, zr, 1.9, pk, 47); k = KK(203, 'pale', '#4d8060', shut='#4d8060', lit=.6, land=L_, crust=.5); z1 = 3.75; y1 = 2.3
    hs = [MP.arcade(b, 2.55, w - .45, 0, 1.95, z1 - .55, 0, k, 2, arch_pts, None, .42, .34, .13, .20)]; ih = [(4.55, 5.55, .15, 2.15, 0, None, .22), (3.1, 3.95, 1.0, 2.15, .42, arch_pts, .22), (6.25, 7.1, 1.0, 2.15, .42, arch_pts, .22)]; MP.room(b, 2.35, w - .25, .42, y1, 0, z1 - .55, k, ih, k.wall); b.quad((2.55, 0, .004), (w - .45, 0, .004), (w - .45, .42, .004), (2.55, .42, .004), k.flag); MP.leaves(b, 4.55, 5.55, .15, 2.15, y1 + .12, k); b.slab(4.35, 5.75, y1 - .35, y1, 0, .15, k.step, .02)
    for x in (3.1, 6.25): MP.lights(b, x, x + .85, 1.0, 1.73, y1 + .14, k, .42, arch_pts, rnd=.9 if x > 5 else .2)
    MP.hang_lamp(b, 4.0, 1.1, z1 - .55, k, '#ffb861', 1.2, .55, 3.0); MP.hang_lamp(b, 6.7, 1.1, z1 - .55, k, '#ffb861', 1.2, .55, 3.0); MP.jar(b, 7.75, 1.7, 0, k, 1.0); MP.jar(b, 7.55, 1.1, 0, k, .7); b.box(2.75, 3.95, 1.55, y1, 0, .42, k.smooth, 'bu'); MP.cushion(b, 3.35, 1.92, .42, 1.1, .6, .13, MP.fabric(0), n=3)
    hs += [P.window(b, .75, 1.35, .70, 1.10, 0, k, 'glass', shut=k.shut, flowers=1)]
    with W.side(b, 0, D): L = [P.door(b, 3.75, .16, .95, 2.05, 0, k), P.window(b, 1.6, 1.3, .72, 1.05, 0, k, 'glass', shut=k.shut)]; MP.clay_pot(b, 5.1, -.32, 0, k, 1.2, 1)
    zc = MP.crown(b, 0, w, 0, z1 - .50, k, 'star', .16, .20)
    with W.side(b, 0, D): W.edge(b, D, zc, k, .16)
    z = zc - .10; block(b, 0, w, 0, D, BASE, z, k, hs, W.turn(L, D)); b.box(-.03, 2.55, -.04, 0, BASE, .28, k.big, 'b'); b.box(w - .45, w + .03, -.04, 0, BASE, .28, k.big, 'b')
    f = rock(b, k, L_, pk, .05, 2.6, z - .42, 2100, x1=w - .05, y1=D, low=.9); p = f.panel(U(f, 5.5), 4.5, z - .2, z + 3.0, k.cut, inset=.10, rise=1.1)
    with p.at(b): p.holes += [P.door(b, -1.95, z + .02, .92, 2.05, 0, k, stepw=0, lit=.8), P.window(b, -.55, z + .75, .72, 1.25, 0, k, 'glass', ring=True), P.window(b, .55, z + .75, .72, 1.25, 0, k, 'glass'), P.window(b, 1.65, z + .95, .45, .75, 0, k, 'dark')]
    q = f.panel(U(f, 1.9), 1.25, z + .7, z + 2.3, k.cut, inset=.05, rise=.5)
    with q.at(b): q.holes.append(P.window(b, -.30, z + 1.0, .60, .85, 0, k, 'glow'))
    q = f.panel(U(f, 5.5), 1.9, z + 3.9, z + 4.95, k.cut, inset=.05)
    with q.at(b): h = HOLES(-.85, .85, z + 4.12, 5); P.backs(b, h, 0, k.dark); q.holes += h; P.painted(b, -.88, .88, z + 4.45, z + 4.83, 0, 3)
    q = f.panel(UL(f, 5.9), 1.2, z + .5, z + 2.05, k.cut, inset=.05, rise=.5)
    with q.at(b): q.holes.append(P.window(b, -.30, z + .72, .60, .90, 0, k, 'glass', shut=k.shut))
    finish(f); coping(b, 0, w, .02, 2.4, z, k); MP.hang_rug(b, 1.0, 1.9, .13, z + .62, k, 4, .95, sway=.08); MP.hang_rug(b, 6.1, 7.0, .13, z + .62, k, 0, .44, over=.5, sway=.08); [MP.tin_pot(b, x, .13, z + .62, k, i, .8, i % 2) for i, x in enumerate((2.6, 4.4, 7.6))]; P.fairy_chimney(b, 7.7, 2.2, z, k, .9); MP.clay_pot(b, 3.6, 1.2, z, k, 1.3, 1); b.extras = dict(kind='house', door=5.0, floors=2, wall=w); return b


def cave_house_d(name='cave_house_d'):
    """Two built storeys with green shutters and an arbour of vines on the roof; the rock looks over it."""
    b = MBK(name, 204); w, D = 6.6, 6.2; zr = 6.15; pk = [(3.7, 5.5, 11.9, 3.6, .42, 57, 1.15), (1.3, 6.1, 9.6, 1.9, .12, 58)]; L_ = crag(.05, w - .05, 2.7, D + 1.6, zr, 1.4, pk, 57); k = KK(204, 'honey', '#4c7f58', shut='#4c7f58', lit=.5, land=L_, drip=[(2.6, 5.3, 10.6, .9)]); z1, z2 = 3.25, 6.35
    hs = [MP.plank_door(b, .70, 0, 1.75, 2.45, 0, k, k.door, arch_pts, .87), P.window(b, 3.15, 1.15, .78, 1.20, 0, k, 'glass', shut=k.shut, flowers=1), P.window(b, 5.05, 1.15, .78, 1.20, 0, k, 'glass', shut=k.shut)]; MP.string(b, 0, w, 0, z1 - .28, k, 'rope', .12)
    hs += [P.door(b, 2.80, z1 + .16, .95, 2.15, 0, k, stepw=0, lit=.9), MP.arched(b, .80, z1 + .80, .82, 1.45, 0, k, arch_pts, ring='vouss', grille=False, open_shut=k.shut), MP.arched(b, 4.95, z1 + .80, .82, 1.45, 0, k, arch_pts, ring='vouss', grille=False, open_shut=k.shut)]; P.balcony(b, 2.15, 4.40, z1 + .16, 0, k, 1.0, k.shut); MP.hang_rug(b, 3.35, 4.2, -.98, z1 + 1.09, k, 3, .85, sway=.08); MP.tin_pot(b, 2.45, -.75, z1 + .16, k, 1, .9, 1)
    with W.side(b, 0, D): L = [P.window(b, 3.4, 1.35, .74, 1.10, 0, k, 'glass', shut=k.shut), MP.arched(b, 3.35, z1 + .85, .82, 1.40, 0, k, arch_pts, ring='vouss', grille=False, open_shut=k.shut), P.window(b, 1.2, z1 + 1.1, .60, .85, 0, k, 'glass')]; MP.string(b, 0, D, 0, z1 - .28, k, None, .12, right=False); W.wash_line(b, 1.4, 4.4, z1 + .35, k, 5); W.spout(b, 4.9, z2 - .35, k, .5); MP.jar(b, 5.4, -.30, 0, k, .8)
    zc = MP.crown(b, 0, w, 0, z2 - .45, k, None, 0, .20)
    with W.side(b, 0, D): W.edge(b, D, zc, k, .16)
    z = zc - .10; block(b, 0, w, 0, D, BASE, z, k, hs, W.turn(L, D)); b.box(-.03, .70, -.04, 0, BASE, .28, k.big, 'b'); b.box(2.45, w + .03, -.04, 0, BASE, .28, k.big, 'b'); f = rock(b, k, L_, pk, .05, 2.7, z - .42, 1700, x1=w - .05, y1=D); p = f.panel(U(f, 3.3), 2.6, z - .2, z + 2.5, k.cut, inset=.10, rise=.6)
    with p.at(b): p.holes += [P.door(b, -.95, z + .02, .88, 1.95, 0, k, stepw=0, lit=.7), P.window(b, .35, z + .80, .55, .85, 0, k, 'glow')]
    q = f.panel(U(f, 3.4), 1.7, z + 2.85, z + 3.75, k.cut, inset=.04)
    with q.at(b): h = HOLES(-.75, .75, z + 3.02, 4); P.backs(b, h, 0, k.dark); q.holes += h; P.painted(b, -.78, .78, z + 3.33, z + 3.66, 0, 6)
    finish(f); coping(b, 0, w, .02, 2.5, z, k); [MP.tin_pot(b, x, .13, z + .62, k, i, .8, i % 2) for i, x in enumerate((.9, 5.9))]
    for x in (.35, w - .35):                                                   # arbour
        b.box(x - .05, x + .05, .35, .45, z, z + 2.25, k.woodv, 'u'); b.box(x - .05, x + .05, 2.35, 2.45, z, z + 2.35, k.woodv, 'u'); b.box(x - .05, x + .05, .15, 2.6, z + 2.25, z + 2.35, k.wood, '')
    for i in range(6): y = .30 + .42 * i; b.tube([(.05, y, z + 2.39), (w - .05, y + .05, z + 2.41)], .030, k.wood, 5, caps=True)
    MP.vine(b, [(6.42, -.12, 0), (6.45, -.12, 2.2), (6.38, -.14, 4.6), (6.40, -.10, z + .7), (6.3, .3, z + 2.4)], k, 100, .16, .14, 3, .05, 3, start=.12, rib=.20)
    P.canopy(b, k, [(6.42, .10, z + 2.45), (5.2, .75, z + 2.47), (3.4, .95, z + 2.47), (1.7, .70, z + 2.47), (.12, .42, z + 2.46)], .56, 150, ((.12, 'r'), (.28, 'r'), (.40, 'r'), (.55, 'r'), (.70, 'r'), (.84, 'r'), (.93, 'l'), (.98, 'e')), 5, 5); P.fairy_chimney(b, 5.3, 2.35, z, k, .85); b.extras = dict(kind='house', door=1.6, floors=3, wall=w); return b


def peak_hole(b, c, k):
    p = c.panel(U(c, 6.6), .8, 7.2, 8.2, k.cut, inset=.04, rise=.4)
    with p.at(b): p.holes.append(P.window(b, -.22, 7.4, .44, .6, 0, k, 'dark', sill=False))


def cave_house_e(name='cave_house_e'):
    """Wide farm: stable gate and a store for wood in the rock, painted pigeon front above, two peaks with hats."""
    b = MBK(name, 205); w, D = 9.0, 6.4; pk = [(6.3, 4.1, 11.6, 3.3, .50, 64, 1.45), (2.4, 4.1, 9.6, 2.9, .40, 63, 1.15, 'wedge')]; L_ = crag(.05, w - .05, .45, D + 1.4, 0, 5.4, pk, 61, d=.075); k = KK(205, 'old', '#6f4a2e', shut='#3d7a9c', lit=.55, land=L_, drip=[(6.2, 4.0, 10.6, 1.0), (2.5, 3.9, 8.8, .9)], crust=.45); f = rock(b, k, L_, pk, .05, .45, -4.0, 2300, x1=w - .05, low=1.2)
    p = f.panel(U(f, 2.45), 3.0, -.9, 3.15, k.cut, inset=.08, rise=.6)
    with p.at(b): p.holes.append(MP.plank_door(b, -1.05, 0, 2.1, 2.55, 0, k, k.door, arch_pts, 1.05)); MP.jar(b, 1.28, -.35, 0, k, .85)
    p = f.panel(U(f, 6.35), 3.9, -.9, 2.95, k.cut, inset=.08, rise=.5)
    with p.at(b): p.holes += [P.door(b, -1.55, .16, .92, 2.05, 0, k, m=k.shut, lit=.8), P.window(b, -.15, 1.05, .70, 1.0, 0, k, 'glass', shut=k.shut, flowers=1), MP.stacked_wood(b, 1.0, 0, .85, 1.45, k, arch_pts)]; MP.lantern(b, -.38, 0, 2.15, k); MP.clay_pot(b, -1.85, -.36, 0, k, 1.2, 1)
    q = f.panel(U(f, 4.4), 6.6, 3.65, 5.95, k.cut, inset=.06)
    with q.at(b):
        h = [t for j in range(2) for t in HOLES(-3.05, -.75, 3.95 + .85 * j, 6)] + [t for j in range(2) for t in HOLES(.85, 3.05, 3.95 + .85 * j, 6)]; P.backs(b, h, 0, k.dark); q.holes += h + [P.window(b, -.36, 4.15, .72, 1.1, 0, k, 'glow')]
        for x0, x1, s in ((-3.12, -.68, 1), (.78, 3.12, 5)): P.painted(b, x0, x1, 4.27, 4.72, 0, s); P.painted(b, x0, x1, 5.12, 5.62, 0, s + 1)
    q = f.panel(UL(f, 3.0), 1.5, 1.3, 3.0, k.cut, inset=.05, rise=.5)
    with q.at(b): q.holes.append(P.window(b, -.36, 1.6, .72, 1.0, 0, k, 'glass', shut=k.shut))
    peak_hole(b, f, k); finish(f)
    b.extras = dict(kind='house', door=2.45, floors=2, wall=w); return b


def cave_hotel(name='cave_hotel'):
    """Three terraces one above the other, arches full of lamplight, cushions, lanterns and a stair outside."""
    b = MBK(name, 206); w, D = 17.0, 10.5; z1, z2 = 3.7, 7.2; y1, y2 = 2.9, 5.7; pk = [(5.7, 9.2, 15.8, 4.7, .52, 71, 1.60), (12.9, 9.4, 14.2, 4.3, .14, 73), (9.3, 9.8, 12.3, 2.6, .36, 74, .95, 'wedge'), (1.9, 9.6, 12.0, 2.3, .12, 75)]; L_ = crag(.5, w - .4, y2, D + 2.4, 6.95, 2.2, pk, 71, d=.085, time=1.5); k = KK(206, 'pale', '#7a4c2c', shut='#7a4c2c', lit=.95, land=L_, drip=[(5.6, 9.4, 13.8, 1.2)])
    # street level: portal, glazed arches
    hs = [MP.portal(b, 7.35, .16, 1.75, 2.95, 0, k, arch_pts, dw=1.15, dh=2.1, pat='star', steps=1, deep=.45, fw=.18)]
    for x in (.75, 2.95, 5.15): hs.append(P.window(b, x, .45, 1.55, 2.35, 0, k, 'glass', rise=.77, sill=True))
    hs += [P.window(b, 10.0, .95, .95, 1.60, 0, k, 'glass', shut=k.shut, flowers=1), P.window(b, 15.35, .95, .85, 1.45, 0, k, 'glass', shut=k.shut)]
    with W.side(b, 0, D): L = [P.window(b, D - 1.9, .75, 1.10, 1.95, 0, k, 'glass'), P.window(b, D - 3.9, .75, 1.10, 1.95, 0, k, 'glass'), P.window(b, D - 6.0, .95, .8, 1.35, 0, k, 'glass', shut=k.shut)]; MP.clay_pot(b, D - 2.4, -.35, 0, k, 1.6, 1); MP.clay_pot(b, D - .45, -.35, 0, k, 1.6, 0)
    zc = MP.crown(b, 0, w, 0, z1 - .52, k, 'braid', .16, .20)
    with W.side(b, 0, D): W.edge(b, D, zc, k, .16)
    za = zc - .10; block(b, 0, w, 0, D, BASE, za, k, hs, W.turn(L, D)); b.box(-.03, w + .03, -.04, 0, BASE, .30, k.big, 'b'); MP.stairs(b, 11.3, 14.9, -1.25, -.02, 0, za, 23, k, 'right', ground=BASE); coping(b, 0, 14.6, .02, y1, za, k)
    with b.at(x=6.93, rot=-90):                                                # the sign hangs across the street on an iron arm, the rider reads it from afar
        P.sign(b, .72, 0, 2.36, 'OTEL', k); b.box(.19, 1.25, .004, .05, 2.37, 2.785, k.beam, ''); b.tube([(0, .02, 2.95), (1.30, .02, 2.95)], .016, k.iron, 4, caps=True); b.tube([(0, .02, 2.62), (.10, .02, 2.86), (.34, .02, 2.95)], .011, k.iron, 4); [b.tube([(x, .02, 2.78), (x, .02, 2.95)], .008, k.iron, 4) for x in (.34, 1.10)]
    # first terrace
    with b.at(y=y1): hs = [P.window(b, x, za + .02, 1.25, 2.45, 0, k, kd, rise=.62, sill=False, deep=.34) for x, kd in ((.9, 'glow'), (3.0, 'glass'), (5.1, 'glow'), (7.6, 'glass'), (9.7, 'glow'), (12.4, 'glass'), (14.6, 'glass'))]
    with W.side(b, 0, D): L = [P.window(b, D - y1 - 2.2, za + .6, .9, 1.5, 0, k, 'glass', shut=k.shut)]
    with b.at(y=y1):
        zc = MP.crown(b, .3, w - .3, 0, z2 - .45, k, None, 0, .18)
    zb = zc - .10
    with b.at(y=y1): b.awall(.3, w - .3, za, zb, 0, hs, k.wall, .35, k.smooth)
    with W.side(b, .3, D): b.awall(0, D - y1, za, zb, 0, L, k.side, .30, k.smooth)
    b.quad((w - .3, y1, za), (w - .3, D, za), (w - .3, D, zb), (w - .3, y1, zb), k.side); b.quad((.3, y1, zb), (w - .3, y1, zb), (w - .3, D, zb), (.3, D, zb), k.roof)
    with b.at(x=.3, y=y1): coping(b, 0, w - .6, .02, y2 - y1, zb, k)
    # second terrace: rooms cut into the rock, two peaks
    f = rock(b, k, L_, [pk[0], pk[3], pk[2]], .5, y2, zb - .42, 1450, y1=D, beside=[(12.9, 9.4, .54)]); p = f.panel(U(f, 4.35), 5.6, zb - .2, zb + 3.0, k.cut, inset=.10, rise=.8)
    with p.at(b): p.holes += [P.door(b, -2.2, zb + .02, .95, 2.15, 0, k, stepw=0, lit=.9), P.window(b, -.75, zb + .7, .85, 1.35, 0, k, 'glass'), P.window(b, .55, zb + .7, .85, 1.35, 0, k, 'glow'), P.window(b, 1.80, zb + .9, .5, .85, 0, k, 'glass')]
    g = rock(b, k, L_, [pk[1]], .5, y2, zb - .42, 1080, x1=w - .4, y1=D, beside=[(5.7, 9.2, .5), (9.3, 9.8, .5, 10.9)]); p = g.panel(U(g, 13.1), 4.5, zb - .2, zb + 2.9, k.cut, inset=.10, rise=.8)
    with p.at(b): p.holes += [P.door(b, 1.0, zb + .02, .95, 2.15, 0, k, stepw=0, lit=.9), P.window(b, -.35, zb + .7, .85, 1.35, 0, k, 'glass'), P.window(b, -1.55, zb + .7, .85, 1.35, 0, k, 'glow')]
    for c, x, z, kd in ((f, 4.7, zb + 4.3, 'dark'), (f, 6.6, zb + 3.7, 'glow'), (g, 12.6, zb + 4.0, 'dark')):
        q = c.panel(U(c, x), 1.1, z - .25, z + 1.15, k.cut, inset=.04, rise=.5)
        with q.at(b): q.holes.append(P.window(b, -.30, z, .60, .85, 0, k, kd))
    q = f.panel(UL(f, 9.0), 1.4, zb + .8, zb + 2.5, k.cut, inset=.05, rise=.5)
    with q.at(b): q.holes.append(P.window(b, -.35, zb + 1.1, .70, 1.05, 0, k, 'glow'))
    finish(f); finish(g)
    # life on the terraces
    for z, y, X in ((za, 1.35, (1.6, 4.4, 9.0)), (zb, y1 + 1.35, (2.4, 8.4, 13.6))):
        for i, x in enumerate(X): b.box(x - .95, x + .95, y + .35, y + .95, z, z + .26, k.smooth, 'bu'); [MP.cushion(b, x + dx, y + .65, z + .26, .86, .56, .14, MP.fabric(i * 2 + (dx > 0)), n=3) for dx in (-.46, .46)]; b.lathe([(.26, 0), (.30, .29), (.42, .30), (.42, .34), (0, .345)], k.copper, 10, x, y - .22, z)
    for i, x in enumerate((.55, 2.65, 4.75, 7.0, 9.3, 11.6)): b.tube([(x + .1, y1 + .02, za + 2.90), (x + .1, y1 - .16, za + 3.02), (x + .1, y1 - .34, za + 2.97)], .012, k.iron, 4); b.box(x + .06, x + .14, y1 - .012, y1, za + 2.82, za + 2.98, k.iron, 'b'); MP.hang_lamp(b, x + .1, y1 - .32, za + 2.98, k, ('#ffb861', '#ff9a4a', '#ffd08a')[i % 3], 1.0, .35, 1.4)
    MP.hang_rug(b, 1.4, 2.4, .13, za + .62, k, 1, .50, over=.5, sway=.08, n=4, fringe=False); MP.hang_rug(b, 5.7, 6.7, .13, za + .62, k, 4, .50, over=.5, sway=.08, n=4, fringe=False); MP.hang_rug(b, 4.4, 5.4, y1 + .13, zb + .62, k, 3, .50, over=.5, sway=.08, n=4, fringe=False); [MP.tin_pot(b, x, .13, za + .62, k, i, .85, i % 2) for i, x in enumerate((.5, 3.6, 7.6, 9.9))]; [MP.clay_pot(b, x, y1 + .12, zb + .62, k, .9, i % 2) for i, x in enumerate((1.2, 8.7, 14.8))]; b.extras = dict(kind='large', door=8.2, floors=3, wall=w); return b


PROPS = {f.__name__: f for f in (cave_house_a, cave_house_b, cave_house_c, cave_house_d, cave_house_e, cave_hotel)}
