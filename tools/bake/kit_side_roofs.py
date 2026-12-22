"""Houses of the lower quarter whose flat roofs lie just right of the street, a little below its edge: the rider steers over the open edge onto
them. side_roof_12 and side_roof_9 for the kits balat, mardin and galata.

Origin: left start of the riding line in the middle of the roof, z = 0 is the riding surface. The roof goes from y = -1.6 (far side) to y = +1.6
(the side of the street), the house 7 m down. The camera travels at the street, so it sees the roof, the LEFT END WALL and the long side at
y = +1.6. What stands higher than the kerbs (0.12 m) is fixed outside of the far wall and stays away from the first and last 1.5 m."""
import math
import numpy as np
import houses as H
import kit_balat as KB
import kit_street_parts as P
import kit_street_walls as W
import surf as S
from kit_street_parts import C, Mat, mix, rand, rbox, sat, sc, step
from kit_street_race import CREAM, over, tyres
from noise import cells

Y1, KERB, DOWN, UP = 1.6, 1.30, -7.0, 7.4                                         # half the width, half the free strip, foot of the house, height by which the weather is lifted
MARKS = (1.25, 2.15, 3.05)


# ---------------------------------------------------------------------------------------------------- roofs
def decktiles(name, size=0.24, pal=('#b06a4c', '#bd7a5a', '#a25d42', '#c58a69', '#96553d', '#b87355'), joint='#b9a88e', seed=0, screed=(), new=0.05, moss=0.35, bond=0.0):
    """Terracotta tiles laid in lime by hand: every tile its own tone and tilt, chipped corners, broken and replaced ones, patches of screed.
    screed: (x, y, w, d) mended places."""
    pal_ = np.array([C(x) for x in pal]); J = C(joint)

    def f(q):
        s = seed * 23 + 3; n = q.fbm(5.5, 5, .62, s); fine = q.fbm(48, 3, .6, s + 1); big = q.fbm(.55, 4, .6, s + 2); w = (q.fbm(1.3, 3, .6, s + 3) - .5) * .030; b_ = np.floor((q.y + w) / size); u = (q.x + w) / size + bond * (b_ % 2); a = np.floor(u); r, r2, r3 = rand(a, b_, seed=s), rand(a, b_, seed=s + 1), rand(a, b_, seed=s + 2); fx, fy = (u - a) * size, (q.y + w) - b_ * size
        ex, ey = np.minimum(fx, size - fx), np.minimum(fy, size - fy); e = np.minimum(ex, ey); chip = (rand(a + (fx > size / 2), b_ + (fy > size / 2), seed=s + 4) > .80) * .035; e = np.minimum(e, (ex + ey) - chip) + (n - .55) * .010; m = step(e, .004, .010); cr = (r3 > .90) * step(np.abs((fx - size / 2) * np.cos(r * 6) + (fy - size / 2) * np.sin(r * 6) + (n - .5) * .05), .0045, .0015)
        c = pal_[(r * len(pal_) * .999).astype(int)]; c = sc(c, (.74 + .40 * r2) * (.74 + .52 * n) * (.92 + .16 * fine)); c = mix(c, c * C('#e9dcc8') * 1.22, step(q.fbm(2.2, 5, .62, s + 5), .54, .74) * .45); c = np.where((r2 < new)[:, None], sc(np.broadcast_to(C('#c9805a'), (q.n, 3)), .85 + .3 * n), c); f1, _, r4, _ = cells(q.P, .030, .95, s + 6); pit = step(f1, .009 * r4, .003 * r4); c = sc(c, 1 - .35 * pit * m)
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
            n = stone[0] + (stone[1] - stone[0]) * r.random(); n = L + .04 - x if L + .04 - x - n < .5 else n; y0, y1 = sorted((sg * (KERB + .02 + .012 * r.random()), sg * (Y1 + out + .010 * r.random()))); hh = h + .012 * r.random(); rbox(b, x + joint / 2, x + n - joint / 2, y0, y1, -.10, hh, coping, .020, '', 'x'); x += n
    for x0, x1 in ((-out, .24), (L - .24, L + out)):                                # worn sill stones that carry the edge at both ends, flush with the deck
        y = -KERB
        while y < KERB - .01: n = .72 + .3 * r.random(); n = KERB - y if KERB - y - n < .45 else n; rbox(b, x0, x1, y + .004, y + n - .004, -.12, .002, coping, .014, 'b', 'y'); y += n


def finish(b, L, surf): b.anim = [(0.0, 0.0, 0.0)] * len(b.anim); b.extras = dict(kind='roof', top=[[0.0, 0.0], [float(L), 0.0]], surf=surf, half=KERB, body=7.0); return b


def shell(b, L, m, holes=(), sides=(), reveal=None, depth=.16, rough=None):
    """Walls: start (holes), street side (sides), end and far side plain."""
    with start(b): b.wall(0, 2 * Y1, DOWN, 0, 0, list(holes), m, depth, reveal)
    with street(b, L): b.wall(0, L, DOWN, 0, 0, list(sides), m, depth, reveal)
    with far(b): b.quad((0, 0, DOWN), (L, 0, DOWN), (L, 0, 0), (0, 0, 0), rough or m, .5)
    with end(b, L): b.quad((0, 0, DOWN), (2 * Y1, 0, DOWN), (2 * Y1, 0, 0), (0, 0, 0), rough or m, .5)


CORNICE = [(0, 0), (.03, .02), (.035, .08), (.075, .11), (.10, .17), (.105, .22), (.06, .24), (.06, .27)]


def tank(b, x, k, m, s=1.0):
    """Water tank on a bracket of angle iron outside of the far wall; pipe with a tap."""
    y = -Y1 - .46 * s
    for u in (-.40, .40): b.box(x + u - .02, x + u + .02, y - .36, -Y1, -.06, -.02, k.iron); b.tube([(x + u, -Y1, -.62), (x + u, y - .30, -.05)], .018, k.iron, 4)
    b.box(x - .48, x + .48, y - .38, y + .38, -.02, .015, k.iron)
    with b.at(x=x, y=y, z=.015): b.lathe([(.42 * s, 0), (.425 * s, .22), (.405 * s, .25), (.425 * s, .28), (.425 * s, .55), (.38 * s, .64), (.17 * s, .70), (.16 * s, .75), (0, .76)], m, 16)
    b.tube([(x + .30, y + .30, .08), (x + .52, y + .40, .08), (x + .52, -Y1 - .03, .02), (x + .52, -Y1 - .03, -.9)], .016, k.zinc, 5)


def dish(b, x, k, rot=150, s=1.0, z=-.2):
    """Satellite dish on an arm at the far wall; its hollow side looks to the start of the roof."""
    b.tube([(x, -Y1, z), (x, -Y1 - .26, z), (x, -Y1 - .26, z + .55)], .022, k.zinc, 6); b.box(x - .07, x + .07, -Y1 - .02, -Y1, z - .09, z + .09, k.zinc)
    with b.at(x=x, y=-Y1 - .26, z=z + .62, rot=rot, scale=s):
        with b.at(rx=66): b.lathe([(0, 0), (.16, .022), (.29, .070), (.38, .125)], k.white, 18); b.lathe([(.39, .125), (.295, .062), (.16, .010), (0, -.012)], k.grey, 18); b.lathe([(.38, .125), (.39, .125)], k.grey, 18); b.tube([(0, -.36, .11), (0, -.04, .42)], .011, k.grey, 4); b.lathe([(0, 0), (.036, 0), (.040, .08), (0, .09)], k.grey, 8, 0, -.03, .38)


def washing(b, x0, x1, k, seed, z=1.05, out=.40, cloths=None):
    """Washing line between two poles that stand on brackets outside of the far wall."""
    y = -Y1 - out
    for x in (x0, x1): b.tube([(x, -Y1, -.35), (x, y, -.12), (x, y, z + .10)], .020, k.iron, 5); b.tube([(x, -Y1, -.05), (x, y, -.02)], .014, k.iron, 4); b.tube([(x, y - .16, z), (x, y + .16, z)], .012, k.iron, 4)
    H.laundry(b, (x0, y, z), (x1, y, z), k, seed, cloths, sag=.05)


def boxes(b, xs, k, y=-Y1 - .13, w=.72):
    """Flower boxes hooked on the outside of the far kerb."""
    for i, x in enumerate(xs): KB.flower_box(b, x, x + w, y, -.12, k, i % 3); [b.tube([(x + u, -Y1 + .02, .105), (x + u, y - .10, .10), (x + u, y - .10, -.10)], .009, k.iron, 4) for u in (.08, w - .08)]


def chimney(b, x, y, k, m, h=1.0, w=.52, d=.42, pots=2, cap=None):
    """Chimney breast outside of the far wall."""
    b.box(x, x + w, y - d, y, -3.4, h, m, 'bu'); b.prism([(y - d, -3.4), (y, -3.9), (y, -3.4)], x, x + w, m, 'x'); [b.box(x - o, x + w + o, y - d - o, y + o * (y < -Y1 - .01), h + z0, h + z1, cap or k.marble) for o, z0, z1 in ((.03, 0, .06), (.07, .06, .13))]; [b.lathe([(.085, 0), (.075, .20), (.095, .22), (.095, .27), (.06, .27), (.055, .12)], k.terra, 9, x + w * (i + .5) / pots, y - d / 2, h + .13) for i in range(pots)]


# ---------------------------------------------------------------------------------------------------- balat
def balat(name, L, seed):
    big = L > 10; b = KB.B(name, seed); G = W.G(); k = KB.Kit(seed, '#f3ede2', '#f2ebdd', .46 if big else .58, '#3f6a72' if big else '#7a3f33', under='brick', peel=1.15, lit=.25); lift(k); shut = KB.as_(KB.paint('sr_shut', '#4f7d74' if big else '#8c4a3a', 'v', .42, seed, board=.09), 'sr_shut'); cope = W.quarry('sr_cope', ('#b7ad9b', '#a89d8a', '#c6bcaa', '#9b917f'), seed, .28, .30, vary=.26, warm=.25)
    if big: top = painted(decktiles('sr_tiles', .235, seed=4, screed=((5.25, .35, 1.25, .80), (9.25, -.80, .95, .62), (3.9, -1.0, .5, .42))), 'sr_deck', L)
    else: top = painted(W.castin('sr_screed', 6, '#96907f', broom=.25, repair=((4.55, .45, 1.05, .72), (6.75, -.55, .72, .95), (2.0, -.95, .6, .42)), puddle=((5.7, -.35, .42),)), 'sr_deck', L, rub=.42)
    deck(b, L, top, cope); wall = KB.stained(k.wall, [(.42, -.3, .20, 2.4), (2.86, -.3, .16, 1.6)] if big else [(1.62, -.35, .22, 2.2)], 'sr_wall'); iv, ib = G.ivy, G.ivyb; wis = S.leaf('sr_wis', '#8f74c4', '#c3aee6', 4, dead=0)
    with start(b):
        if big:                                                                 # two tall windows with shutters, a French window with a balcony below
            hs = [KB.sash_window(b, x, -2.42, .78, 1.62, 0, k, frame=.10, hood='cornice', shutters=shut, open_=.55) for x in (.42, 1.98)]; hs += [KB.sash_window(b, 1.16, -5.62, .92, 2.12, 0, k, frame=.10, hood='flat', sill=False, rows=3), KB.bath_window(b, 2.52, -4.75, k)]; KB.side_balcony(b, .72, 2.52, -5.62, k, k.marble, .46); KB.flower_box(b, .46, 1.16, -.13, -2.42, k, 0); KB.flower_box(b, 2.02, 2.72, -.13, -2.42, k, 1); b.cornice(0, 3.2, 0, -3.02, KB.STRING, k.trim); KB.quoins(b, k.marble, -6.98, -.42, .34, .33, .028, 0, 1); KB.pipe(b, 3.05, 0, -.30, DOWN, k); KB.wires(b, .1, 3.0, -2.82, k)
            KB.creeper(b, [(.28, -7.0, .5), (.30, -5.9, .8), (.22, -4.7, 1.0), (.36, -3.6, .8), (.24, -2.6, .6)], k, iv, ib, .26, 70, .12, stem=.03, thick=.10); KB.stove(b, 1.60, -3.55, k, .9)
        else:                                                                   # timber bay on struts
            hs = [KB.sash_window(b, .30, -2.30, .66, 1.42, 0, k, frame=.09, hood='flat', shutters=shut, open_=.3), KB.sash_window(b, .42, -5.40, .80, 1.62, 0, k, frame=.10, hood='flat', grille=True), KB.sash_window(b, 1.98, -5.40, .80, 1.62, 0, k, frame=.10, hood='flat', grille=True)]; bd = KB.siding('sr_bay', '#efe8da', .15, .5, seed + 2, .9)
            with b.at(x=1.34): KB.bay(b, KB.rect(0, 1.62, .40), -2.95, -.48, k, (1, 2, 1), ww=.56, wh=1.30, sill=.74, under='mould', m=KB.raised(bd, UP, 'sr_bay_up'), fh=.60); [KB.strut(b, x, 0, -2.98, .38, .55, k.post, .10, .09) for x in (.12, 1.50)]
            KB.ac_unit(b, .16, 0, -3.45, k); KB.pipe(b, 3.06, 0, -.30, DOWN, k); KB.wires(b, .1, 1.3, -.62, k, n=3); KB.creeper(b, [(1.62, -7.0, .5), (1.58, -5.9, .9), (1.68, -4.8, 1.0), (1.55, -3.9, .7)], k, S.leaf('sr_wl', '#5d8038', '#94ad55', 5), ib, .24, 60, .12, stem=.03, thick=.10, flower=wis, share=.35)
        b.cornice(0, 3.2, 0, -.37, CORNICE, k.trim)
    with street(b, L):
        V = lambda x, z=-2.42, hh=1.5, **kw: KB.sash_window(b, x, z, .80, hh, 0, k, frame=.10, **{**dict(hood='flat'), **kw})
        if big: sd = [V(.95), V(3.55, flowers=True), V(6.25), KB.closed_shutters(b, 8.35, -2.42, .80, 1.5, 0, k, shut, .10), V(10.35, shutters=shut, open_=.5), V(2.2, -5.5, hood='none'), V(5.2, -5.5, hood='none'), V(9.2, -5.5, hood='none')]; KB.ac_unit(b, 4.72, 0, -1.60, k); KB.pipe(b, 7.55, 0, -.30, DOWN, k); KB.waste(b, 2.55, -.55, DOWN, ((-1.7, .4),)); KB.wires(b, .3, 11.7, -.62, k, n=7); KB.creeper(b, [(5.62, -7.0, .5), (5.72, -5.0, .8), (5.55, -3.2, 1.0), (5.70, -1.8, 1.1), (5.60, -.75, .7)], k, iv, ib, .34, 90, .12, stem=.03, thick=.12); KB.stove(b, 9.72, -1.35, k, .8)
        else: sd = [V(.95), V(3.35, shutters=shut, open_=.4), KB.blind(b, 5.35, -2.42, .74, 1.4, k), V(7.35, flowers=True), V(2.4, -5.5, hood='none'), V(6.2, -5.5, hood='none')]; KB.pipe(b, 4.72, 0, -.30, DOWN, k); KB.wires(b, .3, 8.7, -.62, k, n=5); KB.ac_unit(b, 2.18, 0, -1.55, k); KB.hang(b, 5.25, 6.9, -2.75, k, 5, .34, False)
        b.cornice(0, L, 0, -.37, CORNICE, k.trim)
    shell(b, L, wall, hs, sd, k.trim, .16, k.plain); tk = S.flat('sr_tank', '#d9dcd9' if big else '#3f7fae', .42, dirt=.45); fur = KB.fur('sr_cat', '#c98240', '#8f5222', bib=.4) if big else KB.fur('sr_cat2', '#8b8880', '#55524d', bib=.5)
    if big: chimney(b, 3.55, -Y1, k, k.brick2, .92); tank(b, 5.35, k, tk); dish(b, 6.75, k, 125); washing(b, 7.55, 10.05, k, 4); boxes(b, (1.70, 2.62), k); KB.cat(b, 4.62, -1.47, .105, fur, 150, 'sit', .92)
    else: tank(b, 3.15, k, tk, .92); boxes(b, (4.20, 5.12), k); dish(b, 6.45, k, 130, .92); chimney(b, 6.92, -Y1, k, k.brick2, .72, .44, .40, 1); KB.cat(b, 5.98, -1.47, .105, fur, 165, 'loaf', .92)
    [W.weeds(b, x, x + .5, sg * (KERB - .01), 0, G, 7, .13) for x, sg in (((2.4, 1), (6.8, 1), (8.6, -1), (10.1, 1)) if big else ((1.9, 1), (5.4, 1), (7.0, 1)))]; return finish(b, L, 'tile' if big else 'concrete')


STYLES = dict(balat=balat)


def make(style): return {f'side_roof_{n}': (lambda name=f'side_roof_{n}', L=float(n), s=s: STYLES[style](name, L, s)) for n, s in ((12, 712), (9, 709))}


# ---------------------------------------------------------------------------------------------------- baking
def eyes(L=12.0):
    """The camera follows the rider along the street and over the roof: from behind, above, on the side of the street; a few looks back."""
    return np.array([(x, y, z) for x in (-42, -24, -13, -7, -3, 1, 5, 9) for y, z in ((0, 3.4), (2.2, 3.0), (3.6, 4.0), (5.5, 4.5))] + [(x, 3.0, z) for x in (-9, -3, 3, 8) for z in (1.2, 2.0)] + [(-16, 2.5, 1.0), (-9, 0, .8), (L + 6, 2.5, 2.0), (L + 10, 3.5, .5), (L + 4, 0, 3.0)], np.float32)


def weight(d):
    """Room in the picture: riding surface, then the end wall at the start and the upper part of the street side; hardly any for the far side."""
    c = d.V[d.tri].mean(1); n = d.fn; w = np.interp(c[:, 2], (-6.5, -4.0, -2.4, -.3), (.42, .58, .82, .95)); w = np.where(c[:, 2] > -.03, 1.15, w); w = np.where((n[:, 2] > .7) & (np.abs(c[:, 2]) < .03) & (np.abs(c[:, 1]) < 1.4), 1.45, w); w = np.where(n[:, 0] < -.8, w * 1.1, w); lone = (np.abs(c[:, 1]) < 1.75)
    big = np.bincount(d.poly, d.area)[d.poly] > .8; w = np.where((c[:, 1] > 1.2) & (n[:, 1] > .5) & big, w * .80, w); w = np.where((c[:, 1] < -1.59) & (n[:, 1] < -.5), .10, w); w = np.where((n[:, 0] > .8) & lone & big, .22, w); return w * np.array([min(1.0, getattr(m, 'w', 1.0)) for m in d.mats])[d.mat]
