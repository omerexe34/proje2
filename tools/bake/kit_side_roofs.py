"""Houses of the lower quarter whose flat roofs lie just right of the street, a little below its edge: the rider steers over the open edge onto
them. side_roof_12 and side_roof_9 for the kits balat, mardin and galata.

Origin: left start of the riding line in the middle of the roof, z = 0 is the riding surface. The roof goes from y = -1.6 (far side) to y = +1.6
(the side of the street), the house 7 m down. The camera travels at the street, so it sees the roof, the LEFT END WALL and the long side at
y = +1.6. What stands higher than the kerbs (0.12 m) is fixed outside of the far wall and stays away from the first and last 1.5 m."""
import math
import numpy as np
import houses as H
import kit_balat as KB
import backs as BB
import kit_street_parts as P
import kit_street_walls as W
import surf as S
from kit_street_parts import C, Mat, mix, rand, rbox, sat, sc, step
from kit_street_race import CREAM, over, tyres
from noise import cells

Y1, KERB, DOWN, UP = 1.6, 1.30, -7.0, 7.4                                         # half the width, half the free strip, foot of the house, height by which the weather is lifted
MARKS = (1.25, 2.15, 3.05)


# ---------------------------------------------------------------------------------------------------- roofs
def decktiles(name, size=0.24, pal=('#ad6b4f', '#b67557', '#a56349', '#ba7f61', '#9d5c44', '#b17053'), joint='#b9a88e', seed=0, screed=(), new=0.05, moss=0.35, bond=0.0):
    """Terracotta tiles laid in lime by hand: every tile its own tone and tilt, chipped corners, broken and replaced ones, patches of screed.
    screed: (x, y, w, d) mended places."""
    pal_ = np.array([C(x) for x in pal]); J = C(joint)

    def f(q):
        s = seed * 23 + 3; n = q.fbm(5.5, 5, .62, s); fine = q.fbm(48, 3, .6, s + 1); big = q.fbm(.55, 4, .6, s + 2); w = (q.fbm(1.3, 3, .6, s + 3) - .5) * .030; b_ = np.floor((q.y + w) / size); u = (q.x + w) / size + bond * (b_ % 2); a = np.floor(u); r, r2, r3 = rand(a, b_, seed=s), rand(a, b_, seed=s + 1), rand(a, b_, seed=s + 2); fx, fy = (u - a) * size, (q.y + w) - b_ * size
        ex, ey = np.minimum(fx, size - fx), np.minimum(fy, size - fy); e = np.minimum(ex, ey); chip = (rand(a + (fx > size / 2), b_ + (fy > size / 2), seed=s + 4) > .80) * .035; e = np.minimum(e, (ex + ey) - chip) + (n - .55) * .010; m = step(e, .004, .010); cr = (r3 > .90) * step(np.abs((fx - size / 2) * np.cos(r * 6) + (fy - size / 2) * np.sin(r * 6) + (n - .5) * .05), .0045, .0015)
        c = pal_[(r * len(pal_) * .999).astype(int)]; c = sc(c, (.86 + .20 * r2) * (.74 + .52 * n) * (.92 + .16 * fine)); c = mix(c, c * C('#e9dcc8') * 1.22, step(q.fbm(2.2, 5, .62, s + 5), .54, .74) * .45); c = np.where((r2 < new)[:, None], sc(np.broadcast_to(C('#c9805a'), (q.n, 3)), .85 + .3 * n), c); f1, _, r4, _ = cells(q.P, .030, .95, s + 6); pit = step(f1, .009 * r4, .003 * r4); c = sc(c, 1 - .35 * pit * m)
        jc = sc(np.broadcast_to(J, (q.n, 3)), (.50 + .60 * n) * (.88 + .24 * fine)); c = mix(jc, c, m); c = sc(c, 1 - .65 * cr); h = m * .005 + step(e, 0, .02) * .003 + (r2 - .5) * .003 * m + n * .002 - cr * .004
        for x, y, W_, D in screed: d = np.maximum(np.abs(q.x - x) - W_ / 2, np.abs(q.y - y) - D / 2) + (q.fbm(3, 4, .6, s + 7) - .5) * .16; k = step(d, .008, -.008); sx = sc(np.broadcast_to(C('#a39a8b'), (q.n, 3)), (.70 + .55 * n) * (.88 + .24 * fine)); tr = step(np.abs(np.sin(q.x * 9 + q.y * 31 + n * 7)), .15, .0) * .10; c = mix(c, sc(sx, 1 - tr), k); c = sc(c, 1 - .30 * step(np.abs(d), .014, .003)); h = mix(h[:, None], (.006 + n * .003)[:, None], k)[:, 0]
        c, _ = S.weather(q, c, .45, -20, s, '#6f6152'); edge = step(np.abs(q.y), .95, 1.32); mk = step(q.fbm(3.1, 6, .66, s + 8) + .16 * edge + .08 * (1 - m), .72 - .08 * moss, .82 - .08 * moss) * min(1, 2 * moss); c = mix(c, sc(mix(C('#4b5a2c'), C('#8f9550'), fine), .6 + .7 * n), mk * .8); c = sc(c, 1 - .16 * step(big, .56, .74)); return dict(c=c, h=h + mk * .003, paint=0.0, rough=np.full(q.n, .88, np.float32))
    return Mat(name, f, avg=pal_.mean(0) * .85, rough=.88, spec=.25)


def painted(m, name, L, color=CREAM, wear=.58, rub=.34): return over(m, name, W.arrows(MARKS, color, wear, .62, .135, L, rub=rub))


# ---------------------------------------------------------------------------------------------------- the house
def lift(k):
    """The house stands in the lower quarter: rain dirt and damp are counted from its own foot, not from the height of the riding line."""
    for n, m in list(vars(k).items()):
        if isinstance(m, S.Mat) and n not in ('glass', 'iron', 'dark'): setattr(k, n, KB.raised(m, UP, m.name + '_up'))
    return k


def start(b): return b.at(y=Y1, rot=-90)                                          # end wall at x = 0: x from the street side (0) to the far side (3.2), front = -y
def street(b, L): return b.at(x=L, y=Y1, rot=180)                                 # long side at the street, x from the END of the roof (0) to its start (L)
def far(b): return b.at(y=-Y1)                                                    # far side, x as in the kit
def end(b, L): return b.at(x=L, y=-Y1, rot=90)


def deck(b, L, m, coping, lead=None, h=.095, out=.06, stone=(.8, 1.25), joint=.006):
    """Riding surface, kerbs of single stones along both sides, flat sill stones at both ends."""
    X = np.linspace(0, L, 4); [b.quad((u, -KERB - .04, 0), (v, -KERB - .04, 0), (v, KERB + .04, 0), (u, KERB + .04, 0), m, .5) for u, v in zip(X[:-1], X[1:])]; r = b.r
    for sg in (-1, 1):
        x = -.04
        while x < L + .035:
            n = stone[0] + (stone[1] - stone[0]) * r.random(); n = L + .04 - x if L + .04 - x - n < .5 else n; y0, y1 = sorted((sg * (KERB + .02 + .012 * r.random()), sg * (Y1 + out + .010 * r.random()))); hh = h + .012 * r.random(); rbox(b, x + joint / 2, x + n - joint / 2, y0, y1, -.10, hh, coping, .020, 'u', 'x'); x += n
    for x0, x1 in ((-out, .24), (L - .24, L + out)):                                # worn sill stones that carry the edge at both ends, flush with the deck
        y = -KERB
        while y < KERB - .01: n = .72 + .3 * r.random(); n = KERB - y if KERB - y - n < .45 else n; rbox(b, x0, x1, y + .004, y + n - .004, -.12, .002, coping, .014, 'b', 'y'); y += n


def finish(b, L, surf): b.v = [(x, y, min(z, .115)) if y > -1.32 else (x, y, z) for x, y, z in b.v]; b.anim = [(0.0, 0.0, 0.0)] * len(b.anim); b.mats = [KB.as_(m, f'{m.name}_{int(L)}') if m.name.startswith('sr_') else m for m in b.mats]; b.extras = dict(kind='roof', top=[[0.0, 0.0], [float(L), 0.0]], surf=surf, half=KERB, body=7.0); return b


def last(b, L, k, things, m, depth, reveal, wall='wall'):
    """End wall: the rider sees it in the mirror right after the roof. things(): its windows and pipes in the axes of end() → holes. Floor of the house, seen from the street far below."""
    with end(b, L):
        with BB.own(b, int(L)): hs = things(); b.cornice(0, 2 * Y1, 0, -.37, CORNICE, k.trim); b.quad((-.06, -.06, -.10), (2 * Y1 + .06, -.06, -.10), (2 * Y1 + .06, 0, -.10), (-.06, 0, -.10), k.trim); getattr(b, wall)(0, 2 * Y1, DOWN, 0, 0, hs, m, depth, reveal)
    BB.foot(b, 0, L, -Y1, Y1, DOWN)


def shell(b, L, m, holes=(), sides=(), reveal=None, depth=.16, rough=None, k=None, things=None):
    """Walls: start (holes), street side (sides), end (things), far side plain."""
    with start(b): b.wall(0, 2 * Y1, DOWN, 0, 0, list(holes), m, depth, reveal)
    with street(b, L): b.wall(0, L, DOWN, 0, 0, list(sides), m, depth, reveal)
    with far(b): b.quad((0, 0, DOWN), (L, 0, DOWN), (L, 0, 0), (0, 0, 0), rough or m, .5)
    last(b, L, k, things, rough or m, depth, reveal)


CORNICE = [(0, 0), (.03, .02), (.035, .08), (.075, .11), (.10, .17), (.105, .22), (.06, .24), (.06, .27)]


def tank(b, x, k, m, s=1.0):
    """Water tank on a bracket of angle iron outside of the far wall; pipe with a tap."""
    y = -Y1 - .46 * s
    for u in (-.40, .40): b.box(x + u - .02, x + u + .02, y - .36, -Y1, -.06, -.02, k.iron); b.tube([(x + u, -Y1, -.62), (x + u, y - .30, -.05)], .018, k.iron, 4)
    b.box(x - .48, x + .48, y - .38, y + .38, -.02, .015, k.iron)
    with b.at(x=x, y=y, z=.015): b.lathe([(.42 * s, 0), (.425 * s, .22), (.405 * s, .25), (.425 * s, .28), (.425 * s, .55), (.38 * s, .64), (.17 * s, .70), (.16 * s, .75), (0, .76)], m, 13)
    b.tube([(x + .30, y + .30, .08), (x + .52, y + .40, .08), (x + .52, -Y1 - .03, .02), (x + .52, -Y1 - .03, -.9)], .016, k.zinc, 5)


def dish(b, x, k, rot=150, s=1.0, z=-.2):
    """Satellite dish on an arm at the far wall; its hollow side looks to the start of the roof."""
    b.tube([(x, -Y1, z), (x, -Y1 - .26, z), (x, -Y1 - .26, z + .55)], .022, k.zinc, 6); b.box(x - .07, x + .07, -Y1 - .02, -Y1, z - .09, z + .09, k.zinc)
    with b.at(x=x, y=-Y1 - .26, z=z + .62, rot=rot, scale=s):
        with b.at(rx=66): b.lathe([(0, -.014), (.16, .008), (.295, .058), (.39, .118), (.39, .128), (.38, .128), (.29, .072), (.16, .022), (0, 0)], k.white, 14); b.tube([(0, -.36, .11), (0, -.04, .42)], .011, k.grey, 4); b.lathe([(0, 0), (.036, 0), (.040, .08), (0, .09)], k.grey, 8, 0, -.03, .38)


def washing(b, x0, x1, k, seed, z=1.05, out=.40, cloths=None):
    """Washing line between two poles that stand on brackets outside of the far wall."""
    y = -Y1 - out
    for x in (x0, x1): b.tube([(x, -Y1, -.35), (x, y, -.12), (x, y, z + .10)], .020, k.iron, 5); b.tube([(x, -Y1, -.05), (x, y, -.02)], .014, k.iron, 4); b.tube([(x, y - .16, z), (x, y + .16, z)], .012, k.iron, 4)
    BB.laundry(b, (x0, y, z), (x1, y, z), k, seed, cloths, sag=.05)


def petals(b, k, f, *a, **kw):
    """A plant beside the riding line: its leaves and flowers have a back."""
    with BB.both(b, only=(*k.leafs, *k.flowers)): return f(b, *a, **kw)


def boxes(b, xs, k, y=-Y1 - .13, w=.72):
    """Flower boxes hooked on the outside of the far kerb."""
    for i, x in enumerate(xs):
        with BB.both(b, only=(*k.leafs, *k.flowers)): KB.flower_box(b, x, x + w, y, -.12, k, i % 3)          # (the rider sees them from behind)
        [b.tube([(x + u, -Y1 + .02, .105), (x + u, y - .10, .10), (x + u, y - .10, -.10)], .009, k.iron, 4) for u in (.08, w - .08)]


def chimney(b, x, y, k, m, h=1.0, w=.52, d=.42, pots=2, cap=None):
    """Chimney breast outside of the far wall."""
    b.box(x, x + w, y - d, y, -3.4, h, m, 'u'); b.prism([(y - d, -3.4), (y, -3.9), (y, -3.4)], x, x + w, m, 'x'); [b.box(x - o, x + w + o, y - d - o, y + o * (y < -Y1 - .01), h + z0, h + z1, cap or k.marble) for o, z0, z1 in ((.03, 0, .06), (.07, .06, .13))]; [b.lathe([(.085, 0), (.075, .20), (.095, .22), (.095, .27), (.06, .27), (.055, .12)], k.terra, 9, x + w * (i + .5) / pots, y - d / 2, h + .13) for i in range(pots)]


# ---------------------------------------------------------------------------------------------------- balat
def balat(name, L, seed):
    big = L > 10; b = KB.B(name, seed); G = W.G(); k = KB.Kit(seed, '#f2cb98' if big else '#e8bda2', '#f2ebdd', .46 if big else .58, '#3f6a72' if big else '#7a3f33', under='brick', peel=1.15, lit=.25); lift(k); shut = KB.as_(KB.paint('sr_shut', '#4f7d74' if big else '#8c4a3a', 'v', .42, seed, board=.09), 'sr_shut'); cope = W.quarry('sr_cope', ('#b7ad9b', '#a89d8a', '#c6bcaa', '#9b917f'), seed, .28, .30, vary=.26, warm=.25)
    if big: top = painted(decktiles('sr_tiles', .235, seed=4, screed=((5.25, .35, 1.25, .80), (9.25, -.80, .95, .62), (3.9, -1.0, .5, .42))), 'sr_deck', L)
    else: top = painted(W.castin('sr_screed', 6, '#96907f', broom=.25, repair=((4.55, .45, 1.05, .72), (6.75, -.55, .72, .95), (2.0, -.95, .6, .42)), puddle=((5.7, -.35, .42),)), 'sr_deck', L, rub=.42)
    deck(b, L, top, cope); wall = KB.stained(k.wall, [(.42, -.3, .20, 2.4), (2.86, -.3, .16, 1.6)] if big else [(1.62, -.35, .22, 2.2)], 'sr_wall'); iv, ib = G.ivy, G.ivyb; wis = S.leaf('sr_wis', '#8f74c4', '#c3aee6', 4, dead=0)
    with start(b):
        if big:                                                                 # two tall windows with shutters, a French window with a balcony below
            hs = [KB.sash_window(b, x, -2.42, .78, 1.62, 0, k, frame=.10, hood='cornice', shutters=shut, open_=.55) for x in (.42, 1.98)]; hs += [KB.sash_window(b, 1.16, -5.62, .92, 2.12, 0, k, frame=.10, hood='flat', sill=False, rows=3), KB.bath_window(b, 2.52, -4.75, k)]; KB.side_balcony(b, .72, 2.52, -5.62, k, k.marble, .46); KB.flower_box(b, .46, 1.16, -.13, -2.42, k, 0); KB.flower_box(b, 2.02, 2.72, -.13, -2.42, k, 1); b.cornice(0, 3.2, 0, -3.02, KB.STRING, k.trim); KB.quoins(b, k.marble, -6.98, -.42, .34, .33, .028, 0, 1); KB.pipe(b, 3.05, 0, -.30, DOWN, k); KB.wires(b, .1, 3.0, -2.82, k)
            KB.creeper(b, [(.28, -7.0, .5), (.30, -5.9, .8), (.22, -4.7, 1.0), (.36, -3.6, .8), (.24, -2.6, .6)], k, iv, ib, .26, 46, .10, stem=.03, thick=.10); KB.stove(b, 1.60, -3.55, k, .9)
        else:                                                                   # timber bay on struts
            hs = [KB.sash_window(b, .30, -2.30, .66, 1.42, 0, k, frame=.09, hood='flat', shutters=shut, open_=.3), KB.sash_window(b, .42, -5.40, .80, 1.62, 0, k, frame=.10, hood='flat', grille=True), KB.sash_window(b, 1.98, -5.40, .80, 1.62, 0, k, frame=.10, hood='flat', grille=True)]; bd = KB.siding('sr_bay', '#efe8da', .15, .5, seed + 2, .9)
            with b.at(x=1.34): KB.bay(b, KB.rect(0, 1.62, .40), -2.95, -.48, k, (1, 2, 1), ww=.56, wh=1.30, sill=.74, under='mould', m=KB.raised(bd, UP, 'sr_bay_up'), fh=.60); [KB.strut(b, x, 0, -2.98, .38, .55, k.post, .10, .09) for x in (.12, 1.50)]
            KB.ac_unit(b, .16, 0, -3.45, k); KB.pipe(b, 3.06, 0, -.30, DOWN, k); KB.wires(b, .1, 1.3, -.62, k, n=3); KB.creeper(b, [(1.62, -7.0, .5), (1.58, -5.9, .9), (1.68, -4.8, 1.0), (1.55, -3.9, .7)], k, S.leaf('sr_wl', '#5d8038', '#94ad55', 5), ib, .24, 44, .10, stem=.03, thick=.10, flower=wis, share=.35)
        b.cornice(0, 3.2, 0, -.37, CORNICE, k.trim)
    with street(b, L):
        V = lambda x, z=-2.42, hh=1.5, **kw: KB.sash_window(b, x, z, .80, hh, 0, k, frame=.10, **{**dict(hood='flat'), **kw})
        if big: sd = [V(.95), V(3.55, flowers=True), V(6.25), KB.closed_shutters(b, 8.35, -2.42, .80, 1.5, 0, k, shut, .10), V(10.35, shutters=shut, open_=.5)]; KB.ac_unit(b, 4.72, 0, -1.60, k); KB.pipe(b, 7.55, 0, -.30, DOWN, k); KB.waste(b, 2.55, -.55, DOWN, ((-1.7, .4),)); KB.wires(b, .3, 11.7, -.62, k, n=7); KB.creeper(b, [(5.72, -3.6, .6), (5.55, -2.6, 1.0), (5.70, -1.6, 1.1), (5.60, -.70, .7)], k, iv, ib, .34, 44, .11, thick=.12); KB.stove(b, 9.72, -1.35, k, .8)
        else: sd = [V(.95), V(3.35, shutters=shut, open_=.4), KB.blind(b, 5.35, -2.42, .74, 1.4, k), V(7.35, flowers=True)]; KB.pipe(b, 4.72, 0, -.30, DOWN, k); KB.wires(b, .3, 8.7, -.62, k, n=5); KB.ac_unit(b, 2.18, 0, -1.55, k); KB.hang(b, 5.25, 6.9, -2.75, k, 5, .34, False)
        b.cornice(0, L, 0, -.37, CORNICE, k.trim)

    def things():
        KB.pipe(b, 3.05, 0, -.30, DOWN, k)
        if big: KB.wires(b, .1, 3.0, -2.82, k, n=3); return [KB.sash_window(b, .42, -2.42, .78, 1.5, 0, k, frame=.10, hood='flat'), KB.closed_shutters(b, 1.92, -2.42, .78, 1.5, 0, k, shut, .10), KB.blind(b, 1.16, -5.45, .80, 1.5, k)]
        return [KB.sash_window(b, 1.10, -2.42, .80, 1.5, 0, k, frame=.10, hood='flat'), KB.bath_window(b, 2.30, -1.75, k, .5, .6), KB.blind(b, .42, -5.45, .74, 1.4, k)]
    shell(b, L, wall, hs, sd, k.trim, .16, k.plain, k, things); tk = S.flat('sr_tank', '#d9dcd9' if big else '#3f7fae', .42, dirt=.45); fur = KB.fur('sr_cat', '#b9824c', '#85522b', bib=.4) if big else KB.fur('sr_cat2', '#8b8880', '#55524d', bib=.5)
    if big: chimney(b, 3.55, -Y1, k, k.brick2, .92); tank(b, 5.35, k, tk); dish(b, 6.75, k, -128); washing(b, 7.55, 10.05, k, 4); boxes(b, (1.70, 2.62), k); KB.cat(b, 4.62, -1.47, .105, fur, 150, 'sit', .92)
    else: tank(b, 3.15, k, tk, .92); boxes(b, (4.20, 5.12), k); dish(b, 6.45, k, -122, .92); chimney(b, 6.92, -Y1, k, k.brick2, .72, .44, .40, 1); KB.cat(b, 5.98, -1.47, .105, fur, 165, 'loaf', .92)
    [W.weeds(b, x, x + .5, sg * (KERB - .01), 0, G, 7, .13) for x, sg in (((2.4, 1), (6.8, 1), (8.6, -1), (10.1, 1)) if big else ((1.9, 1), (5.4, 1), (7.0, 1)))]; return finish(b, L, 'tile' if big else 'concrete')


# ---------------------------------------------------------------------------------------------------- mardin
def mardin(name, L, seed):
    import kit_mardin_parts as MP
    big = L > 10; b = MP.MB(name, seed); G = W.G(); k = MP.K(seed, 'honey' if big else 'pale', '#7a4a30' if big else '#2f6d94', shut='#44809b' if big else '#3f86ab', lit=.35); lift(k); cope = W.quarry('sr_cope', MP.PALE, seed, .06, .10, tool=.5, vary=.18, skin='#b09067', warm=.4); clo = '#b5361f'
    top = painted(MP.screed('sr_flags' if big else 'sr_earth', seed, slabs=.56 if big else 0, age=.55, tint=0.0), 'sr_deck', L, clo, .52, .26)
    if not big: top = painted(earth_roof('sr_earth', 9), 'sr_deck', L, clo, .50, .30)
    deck(b, L, top, cope, stone=(.62, 1.05)); y = 0.0
    with start(b):
        if big:                                                                 # twin window in a carved frame; below a door between two lamps' niches
            hs = [MP.twin(b, .62, -2.72, 1.96, 1.72, y, k, frame='braid', n=2, fw=.16, sillout=.12), MP.arched(b, .42, -5.75, .82, 1.72, y, k, ring='rope'), MP.arched(b, 1.96, -5.75, .82, 1.72, y, k, ring='rope', grille=False, open_shut=k.shut)]; MP.string(b, 0, 3.2, y, -3.42, k, 'zig', .15); MP.tin_pot(b, .92, -.12, -2.72, k, 0, .7, 0, n=14); MP.tin_pot(b, 2.32, -.12, -2.72, k, 3, .7, 1, n=14); MP.lantern(b, 1.60, 0, -4.35, k)
            MP.caper(b, 2.92, -3.95, .85, 5, 0)
        else:
            hs = [MP.arched(b, .36, -2.62, .84, 1.66, y, k, MP.arch_pts, ring='rope', grille=False, open_shut=k.shut), MP.arched(b, 1.98, -2.62, .84, 1.66, y, k, MP.arch_pts, ring='rope', grille=False, closed=True), MP.arched(b, 1.06, -5.90, 1.08, 2.05, y, k, ring='rope')]; MP.string(b, 0, 3.2, y, -3.35, k, 'net', .15); star_panel(b, 1.60, -4.02 + .28, .20, k, MP); MP.tin_pot(b, .78, -.12, -2.62, k, 2, .7, 3, n=14); MP.caper(b, .46, -4.25, .9, 8, 0)
        MP.string(b, 0, 3.2, y, -.42, k, 'palm' if big else 'rope', .20, .06)
    with street(b, L):
        A = lambda x, **kw: MP.arched(b, x, -2.55, .80, 1.55, y, k, **{**dict(ring='rope', grille=False), **kw}); sd = [A(.9, open_shut=k.shut), A(3.4), A(6.0, closed=True), A(8.4, open_shut=k.shut), A(10.5)] if big else [A(1.0), A(3.9, open_shut=k.shut), A(7.0, closed=True)]; MP.string(b, 0, L, y, -.42, k, 'palm' if big else 'rope', .20, .06)
        for x in ((2.6, 7.6) if big else (2.75, 5.9)): W.spout(b, x, -.72, 0, k.trim, G, .34, .10)
        MP.vine(b, [(5.25, -.10, -3.6), (5.18, -.12, -2.5), (5.30, -.12, -1.5), (5.2, -.12, -.7)] if big else [(5.15, -.10, -3.4), (5.05, -.12, -2.2), (5.2, -.12, -1.0)], k, 60, .22, .12, 0, .03, 22, start=.06, rib=.26, **({} if big else dict(mats=MP.BOUG, share=(.45, .30, .25), mm=MP.BMASS)))
    with start(b): b.awall(0, 2 * Y1, DOWN, 0, 0, hs, k.wall, .30, k.smooth)
    with street(b, L): b.awall(0, L, DOWN, 0, 0, sd, k.wall, .30, k.smooth)
    with far(b): b.quad((0, 0, DOWN), (L, 0, DOWN), (L, 0, 0), (0, 0, 0), k.side, .5)

    def things():
        W.spout(b, 2.72, -.72, 0, k.trim, G, .34, .10)
        return [MP.arched(b, .44, -2.55, .80, 1.55, y, k, ring='rope', grille=False), MP.arched(b, 1.96, -2.55, .80, 1.55, y, k, ring='rope', grille=False, closed=True)] if big else [MP.arched(b, 1.2, -2.55, .80, 1.55, y, k, ring='rope', grille=False, open_shut=k.shut)]
    last(b, L, k, things, k.side, .30, k.smooth, 'awall')
    if big: tank(b, 5.6, k, S.flat('sr_tank', '#3d7fb5', .45, dirt=.4)); washing(b, 7.1, 9.7, k, 17, cloths=[S.cloth(f'sr_l{i}', *q) for i, q in enumerate((('#f1ece0', '#c9d6de', 'band', 6), ('#7f9fb8', '#e9e4d8', 'stripe', 7), ('#b85c4a', '#efe4cd', 'band', 5)))]); shelf(b, 2.1, 4.5, k); [petals(b, k, MP.tin_pot, x, -Y1 - .17, -.10, k, i, .8, (0, 3, 1)[i], n=16) for i, x in enumerate((2.4, 3.15, 4.2))]; MP.jar(b, 3.72, -Y1 - .19, -.10, k, .62); MP.pigeon(b, 6.65, -1.46, .105, 200, 1.05); MP.pigeon(b, 6.95, -1.44, .105, 40, 1.05, False); roller(b, 10.15, k)
    else: shelf(b, 4.6, 6.9, k); [petals(b, k, MP.tin_pot, x, -Y1 - .17, -.10, k, i + 1, .8, (3, 0)[i], n=16) for i, x in enumerate((4.9, 6.6))]; MP.jar(b, 5.45, -Y1 - .19, -.10, k, .66); MP.jar(b, 6.0, -Y1 - .19, -.10, k, .50); dish(b, 3.35, k, -128, .95); MP.pigeon(b, 2.75, -1.45, .105, 170, 1.05); MP.pigeon(b, 7.35, -1.45, .105, 20, 1.05, False); chimney(b, 3.95, -Y1, k, k.side, .55, .46, .40, 1, cope)
    [W.weeds(b, x, x + .4, sg * (KERB - .01), 0, G, 5, .12) for x, sg in (((3.4, 1), (8.0, 1), (9.2, -1)) if big else ((2.2, 1), (6.4, 1)))]; return finish(b, L, 'cobble' if big else 'dirt')


def star_panel(b, x, z, r, k, MP):
    c = k.carve('star', 2 * r); b.face(((x - r, -.012, z - r), (x + r, -.012, z - r), (x + r, -.012, z + r), (x - r, -.012, z + r)), c, ((0, 0), (2 * r, 0), (2 * r, 1), (0, 1)), 0.0)


def shelf(b, x0, x1, k):
    """Stone shelf on corbels outside of the far wall, for jars and pots."""
    rbox(b, x0, x1, -Y1 - .40, -Y1 + .02, -.19, -.10, k.trim, .015, '')
    for x in np.arange(x0 + .25, x1, .62): b.prism([(-Y1, -.52), (-Y1 - .34, -.19), (-Y1, -.19)][::-1], x - .06, x + .06, k.trim, 'x')


def roller(b, x, k):
    """Stone roller that presses the roof after rain, at rest in the kerb zone at the far side."""
    with b.at(x=x, y=-1.44, z=.225, ry=90): P.turn(b, [(0, -.36), (.105, -.36), (.120, -.34), (.120, .34), (.105, .36), (0, .36)], k.step, 14)
    b.tube([(x - .40, -1.44, .225), (x - .40, -1.60, .36), (x + .40 - .02, -1.60, .36), (x + .40, -1.44, .225)], .014, k.iron, 5)


def earth_roof(name, seed=0):
    """Beaten earth and lime with chopped straw, rolled smooth; hair cracks, mended places, small stones that come through."""
    A, B_ = C('#b99f74'), C('#cdb68c')

    def f(q):
        s = seed * 19 + 2; big = q.fbm(.5, 4, .6, s); n = q.fbm(3.6, 5, .62, s + 1); fine = q.fbm(46, 3, .62, s + 2); c = sc(mix(A, B_, step(big, .3, .72)), (.76 + .44 * n) * (.90 + .20 * fine)); st = q.fbm((60, 9, 9), 3, .6, s + 3); st2 = q.fbm((9, 60, 9), 3, .6, s + 4); hay = step(np.maximum(st, st2), .74, .82); c = mix(c, C('#e0c98f'), hay * .55)
        w = np.stack([q.fbm(1.9, 4, .6, s + j) for j in (5, 6, 7)], 1) - .5; _, e, r, _ = cells(q.P + w * .7, .85, .9, s + 8); k = step(e, .010, .002) * step(q.fbm(1.1, 3, .6, s + 9), .46, .60); c = sc(c, 1 - .55 * k); mend = (r > .82) * step(n, .30, .50); c = mix(c, sc(np.broadcast_to(C('#ddcaa2'), (q.n, 3)), .82 + .3 * n), mend * .75)
        f1, _, r1, _ = cells(q.P, .085, .95, s + 10); peb = step(f1, .020 * r1, .014 * r1) * (r1 > .45); c = mix(c, sc(mix(C('#a8977a'), C('#d9cbaa'), r1), .7 + .5 * n), peb * .85); roll = np.sin(q.x * 2 * math.pi / .62 + q.fbm(.8, 2, .5, s + 11) * 5); c = sc(c, 1 + .035 * roll); c, _ = S.weather(q, c, .45, -20, s, '#8a7350'); return dict(c=c, h=n * .006 + fine * .0016 - .005 * k + .004 * peb + .0015 * hay, paint=0.0, rough=np.full(q.n, .95, np.float32))
    return Mat(name, f, avg=(A + B_) * .45, rough=.95, spec=.12)


# ---------------------------------------------------------------------------------------------------- galata: old han at night
def galata(name, L, seed):
    import kit_galata as GA
    big = L > 10; b = KB.B(name, seed); G = W.G(); k = GA.RK(seed, '#e9cfa6' if big else '#d9b49c', '#efe8da', lit=.85, wood='#31504f' if big else '#6a3730'); q = KB.Kit(seed, '#e9cfa6'); [setattr(k, n, m) for n, m in vars(q).items() if not hasattr(k, n)]; lift(k); eye = (-8.0, -10.0, 4.0); k.glass = GA.night_glass(f'sr{seed}_g', .80, seed + 2, (1.6, -13.0, 5.5), w=.8, h=1.6, sill=.8, power=1.25); cope = W.quarry('sr_cope', ('#a9a090', '#bbb19f', '#968d7e', '#b1a48e'), seed, .25, .25, vary=.24); han = KB.raised(KB.banded('sr_han', 4), UP, 'sr_han_up') if big else k.wall; arch_m = KB.clay('sr_arch', '#a2614a', '#7a4638')
    if big: top = painted(GA.roofdeck('sr_con', '#8f8a80', 12, 2.4, 1.3, .55), 'sr_deck', L, CREAM, .60, .34)
    else: top = painted(seams('sr_tin', seed), 'sr_deck', L, '#e0a52a', .58, .26)
    deck(b, L, top, cope)

    def win(x, z, w=.80, h=1.62, hood='arch', **kw):
        o = KB.sash_window(b, x, z, w, h, 0, k, arch=.22 if hood == 'arch' else 0, frame=.09, hood='none' if hood == 'arch' else hood, **kw)
        if hood == 'arch': KB.brick_arch(b, x - .10, x + w + .10, z + h - .22 + .02, .30, 0, arch_m, .20, 11, .045)
        return o
    with start(b):
        if big: hs = [win(.40, -2.55), win(2.00, -2.55), win(.40, -5.55, h=1.75, grille=True), win(2.00, -5.55, h=1.75, grille=True)]; [KB.tie(b, x, z, k.rust, .26, a) for x, z, a in ((1.60, -1.30, 8), (1.60, -4.45, -10))]; GA.wall_lantern(b, 1.60, -2.75, k, 0, 1.7); b.cornice(0, 3.2, 0, -3.10, KB.STRING, k.kerb); KB.pipe(b, 3.05, 0, -.30, DOWN, k); KB.creeper(b, [(.20, -7.0, .5), (.16, -5.6, .9), (.24, -4.2, 1.0), (.14, -3.0, .6)], k, G.ivy, G.ivyb, .24, 44, .10, stem=.03, thick=.10); KB.flower_box(b, .44, 1.16, -.13, -2.55, k, 0)
        else: hs = [win(.42, -2.50, hood='cornice', shutters=k.door, open_=.5), win(1.98, -2.50, hood='cornice', shutters=k.door, open_=.35), win(1.14, -5.70, .92, 2.05, 'flat', sill=False)]; KB.side_balcony(b, .70, 2.50, -5.70, k, k.kerb, .44); GA.wall_lantern(b, 2.78, -3.85, k, 0, 1.6); KB.quoins(b, k.kerb, -6.98, -.42, .34, .33, .028, 0, 1); b.cornice(0, 3.2, 0, -3.05, KB.STRING, k.trim); KB.pipe(b, 3.07, 0, -.30, DOWN, k); KB.wires(b, .1, 3.0, -2.86, k); KB.flower_box(b, 2.02, 2.74, -.13, -2.50, k, 1)
        b.cornice(0, 3.2, 0, -.37, CORNICE, k.kerb if big else k.trim)
    with street(b, L):
        sd = [win(x, -2.55) for x in (.85, 3.05, 5.60, 7.85, 10.15)] if big else [win(x, -2.45, hood='flat') for x in (.95, 3.30, 5.55, 7.45)]; b.cornice(0, L, 0, -.37, CORNICE, k.kerb if big else k.trim); KB.pipe(b, 4.75 if big else 4.85, 0, -.30, DOWN, k); KB.wires(b, .3, L - .3, -.60, k, n=6 if big else 5); KB.ac_unit(b, 6.72 if big else 2.12, 0, -1.55, k)

    def things():
        KB.pipe(b, 3.05, 0, -.30, DOWN, k); KB.wires(b, .1, 3.0, -2.95, k, n=3)
        if big: return [win(.40, -2.55), win(2.00, -2.55), KB.blind(b, 1.20, -5.45, .80, 1.5, k)]
        return [win(1.10, -2.45, hood='flat'), KB.bath_window(b, 2.30, -1.75, k, .5, .6), KB.blind(b, .42, -5.45, .74, 1.4, k)]
    shell(b, L, han, hs, sd, k.kerb if big else k.trim, .16, k.plain if not big else han, k, things); tk = S.flat('sr_tank', '#8a9299', .5, dirt=.5)
    if big: chimney(b, 2.55, -Y1, k, k.brick2, 1.0); chimney(b, 9.75, -Y1, k, k.brick2, .8, .5, .4, 1); tank(b, 4.75, k, tk); dish(b, 6.05, k, -128); string_lights(b, 6.8, 9.4, k, GA); boxes(b, (3.3,), k); KB.cat(b, 5.55, -1.47, .105, KB.fur('sr_cat', '#4a4650', '#2f2c35', bib=.5), 160, 'sit', .92)
    else: tank(b, 2.35, k, tk, .9); string_lights(b, 3.4, 6.9, k, GA); boxes(b, (4.3, 5.2), k); chimney(b, 7.0, -Y1, k, k.brick2, .75, .46, .40, 1); KB.cat(b, 3.15, -1.47, .105, KB.fur('sr_cat2', '#c08a4a', '#85522b', bib=.4), 165, 'loaf', .92)
    kerb_lamps(b, np.arange(1.6, L - 1, 2.2 if big else 1.95), k); return finish(b, L, 'concrete' if big else 'metal')


def kerb_lamps(b, xs, k):
    """Small lamps in the inner side of the far kerb: they light the riding surface without standing on it."""
    for x in xs: b.box(x - .07, x + .07, -KERB - .03, -KERB + .004, .030, .075, k.bulb); b.light(x, -KERB + .10, .10, '#ffc98a', .42, .04)


def string_lights(b, x0, x1, k, GA, z=1.25):
    """Two poles outside of the far wall with a string of warm bulbs."""
    y = -Y1 - .16
    for x in (x0, x1): b.tube([(x, -Y1, -.45), (x, y, -.25), (x, y, z + .05)], .022, k.iron, 5); b.box(x - .05, x + .05, -Y1 - .02, -Y1, -.52, -.38, k.iron)
    GA.bulbs(b, (x0, y, z), (x1, y, z), 8, k, .30, .55)


def seams(name, seed=0, pitch=.52):
    """Roof of grey sheet metal: standing seams across the riding direction every half metre, folded flat, soldered patches, rust at the nails."""
    A, B_ = C('#7e8a90'), C('#a3adb0')

    def f(q):
        s = seed * 29 + 5; big = q.fbm(.6, 4, .6, s); n = q.fbm(4.2, 5, .62, s + 1); fine = q.fbm(52, 3, .6, s + 2); j = np.floor(q.y / 1.02 + 7.5); a = q.x / pitch + rand(j, seed=s) * .0; i = np.floor(a); r = rand(i, j, seed=s + 3); fx = (a - i) * pitch; c = sc(mix(A, B_, .25 + .5 * r + .4 * (big - .5)), (.80 + .36 * n) * (.94 + .12 * fine)); d = np.minimum(fx, pitch - fx); sm = step(d, .016, .010); fy = np.abs((q.y / 1.02 + 7.5) % 1 - .5) * 1.02; lap = step(.51 - fy, .008, .003); c = sc(c, 1 + .20 * sm - .45 * step(np.abs(d - .020), .006, .002) - .35 * lap)
        t = .55 * n + .25 * q.fbm((.8, 7, 7), 4, .62, s + 4) + .20 * r + .12 * step(d, .05, .0); k = step(t, .645, .73); rc = sc(mix(C('#5a3220'), C('#9c5c34'), fine), .7 + .6 * n); c = mix(c, c * C('#c79a72'), step(t, .56, .66) * .5); c = mix(c, rc, k * .85); r5 = rand(np.floor(q.x / 1.3), j, seed=s + 5); px, py = (q.x / 1.3) % 1, (q.y / 1.02 + 7.5) % 1; pt = (r5 > .72) * step(np.minimum(np.minimum(px, 1 - px) * 1.3, np.minimum(py, 1 - py) * 1.02) + (n - .5) * .02, .24, .25); c = mix(c, sc(np.broadcast_to(C('#5f686d'), (q.n, 3)), .8 + .4 * n), pt * .85); c, _ = S.weather(q, c, .45, -20, s, '#4f4a44')
        return dict(c=c, h=.006 * sm + fine * .0005 + .002 * pt, paint=0.0, rough=mix(np.full(q.n, .46, np.float32), .92, np.maximum(k, .25 * pt)))
    return Mat(name, f, avg=(A + B_) * .42, rough=.5, spec=.5)


STYLES = dict(balat=balat, mardin=mardin, galata=galata)


def make(style): return {f'side_roof_{n}': (lambda name=f'side_roof_{n}', L=float(n), s=s: STYLES[style](name, L, s)) for n, s in ((12, 712), (9, 709))}


# ---------------------------------------------------------------------------------------------------- baking
def eyes(L=12.0):
    """The camera follows the rider along the street and over the roof: from behind, above, on the side of the street; a few looks back."""
    return np.array([(x, y, z) for x in (-42, -24, -13, -7, -3, 1, 5, 9) for y, z in ((0, 3.4), (2.2, 3.0), (3.6, 4.0), (5.5, 4.5))] + [(x, 3.0, z) for x in (-9, -3, 3, 8) for z in (1.2, 2.0)] + [(-16, 2.5, 1.0), (-9, 0, .8), (L + 6, 2.5, 2.0), (L + 10, 3.5, .5), (L + 4, 0, 3.0)], np.float32)


def weight(d):
    """Room in the picture: riding surface, then the end wall at the start and the upper part of the street side; hardly any for the far side."""
    c = d.V[d.tri].mean(1); n = d.fn; w = np.interp(c[:, 2], (-6.5, -4.0, -2.4, -.3), (.42, .58, .82, .95)); w = np.where(c[:, 2] > -.03, 1.15, w); w = np.where((n[:, 2] > .7) & (np.abs(c[:, 2]) < .03) & (np.abs(c[:, 1]) < 1.4), 1.45, w); w = np.where(n[:, 0] < -.8, w * 1.1, w); lone = (np.abs(c[:, 1]) < 1.75)
    big = np.bincount(d.poly, d.area)[d.poly] > .8; w = np.where((c[:, 1] > 1.2) & (n[:, 1] > .5) & big, w * .80, w); w = np.where((c[:, 1] < -1.59) & (n[:, 1] < -.5), .10, w); w = np.where((n[:, 0] > .8) & lone & big, .40, w); w = np.where((n[:, 2] < -.9) & (c[:, 2] < DOWN + .01), .10, w); return w * np.array([min(1.0, getattr(m, 'w', 1.0)) for m in d.mats])[d.mat]


NAMES, SIZE = ('side_roof_12', 'side_roof_9'), (1024, 2048)


def bake_pair(style, look, draft=False, names=NAMES, scale=None):
    """Both roofs of a kit in one picture. style: 'balat' | 'mardin' | 'galata' → baked models."""
    from bake import bake_many
    k = scale or (.5 if draft else 1.0); f = make(style); ms = [f[n]().mesh() for n in names]; print('side roofs', style, {m.name: len(m.tri) for m in ms}, flush=True)
    k *= .875 if style == 'balat' else 1.0      # (its many small things need the room in the file)
    r = bake_many(ms, look, int(SIZE[0] * k), int(SIZE[1] * k), n_sun=6 if draft else 12, n_sky=9 if draft else 24, cams=eyes(), eye=np.array([(-8, 3.5, 4.0)], np.float32), weight=weight, low=1.0, min_vis=0.0, rounded=True, rear=True, relief=style == 'galata', gloss=4 if draft else 8)
    for m in r: m.atlas = f'{style}_side_roofs'
    return r
