"""Neck brace, knee and elbow guards, hip pack. They share one atlas, 2048 x 1024 (2 px / mm), so that they can be drawn together."""
from gear_body_parts import *
from gear_body_chest import band



def atlas():
    A = Atlas(2048, 1024, 2.0, 3, 0.42)
    for n, x, y, k in (('kh', 245, 108, 1), ('ku', 590, 100, 1), ('eh', 854, 84, .9), ('ks', 97, 326, 1), ('es', 270, 322, 1), ('st', 467, 511, .9), ('ring', 692, 176, 1), ('strut', 398, 739, 1), ('fs', 972, 756, 1), ('bag', 806, 347, .72), ('wing', 692 - 86, 484, 1), ('bottle', 826, 509, .75), ('roll', 692, 508, .8), ('khp', 420, 446, .62), ('ehp', 972, 440, .62), ('bk', 958, 494, 1.0)): A.chart(n, x, y, k)
    im = A.fill('bk', [(-16, -17), (16, -17), (16, 17), (-16, 17)], 'k', .5); A.grain(im, .03); A.lift(A.fill('bk', round_poly([(-7, -10, 2), (7, -10, 2), (7, 10, 2), (-7, 10, 2)]), 'k', .8), -1.6, .8); A.lift(A.fill('bk', [(-1.6, -12), (1.6, -12), (1.6, 12), (-1.6, 12)], 'm', .3), 1.8, .9)
    for y in (-13, 13): A.line('bk', [(-8, y), (8, y)], 1.4, None, .5)
    # printed elastic: two rows (knee / shin and elbow)
    for r in (0, 1):
        y = 2 + 30 * r; im = A.fill('st', [(0, y - 1), (240, y - 1), (240, y + 27), (0, y + 27)], 'k', .8); A.ribs(im, 2.4, .35, 0)
        for t in (y + 2.2, y + 23.8): A.line('st', [(0, t), (240, t)], 2.2, 0, 0.0, .8)
        for x in (120, 34, 206): [A.field('st', [(x - 19 + 9 * i, y + 6.5), (x - 13 + 9 * i, y + 6.5), (x - 6 + 9 * i, y + 19.5), (x - 12 + 9 * i, y + 19.5)], .5, .8, c, .6) for i, c in enumerate((2, 2, 0, 0))]
        for x in (77, 163): [A.line('st', [(x - 14 + 7 * i, y + 7), (x - 10 + 7 * i, y + 13), (x - 14 + 7 * i, y + 19)], 2.6, 2, .25, .6) for i in range(5)]
    return A


# ---------------------------------------------------------------------------------------------------------------- sleeves
def sleeve(I, chart, sh, top, bot, front, rows, n, rear, first, wt=None):
    """Knitted tube with elastic cuffs; the print sits behind, across the seam."""
    A = I.A; K = 1.36 if chart == 'kh' else 1.0; w = 180 * K
    if first:
        q = [(-w - 4, bot - 2), (w + 4, bot - 2), (w + 4, top + 2), (-w - 4, top + 2)]; im = A.fill(chart, q, 'k', .88); A.knit(im, 1.7, .2)
        for a, b in ((top - 17, top + 2), (bot - 2, bot + 15)): im = A.fill(chart, [(-w - 4, a), (w + 4, a), (w + 4, b), (-w - 4, b)], 1, .8); I.clear(im); A.ribs(im, 3.0, .5, 0)
        for y in (top - 17, bot + 15): A.stitch(chart, [(-w, y), (w, y)], 2, False)
        for s in (1, -1):                                  # breathing mesh behind the joint, side panels
            m = round_poly([(s * w - 46, -34, 14), (s * w + 46, -34, 14), (s * w + 46, 30, 14), (s * w - 46, 30, 14)], 14); im = A.fill(chart, m, 'k', .9); I.clear(im); A.airmesh(im, 4.0, .8); A.stitch(chart, m, 1)
            p = np.array([(front + 6, top - 22), (front + 34, top - 22), (front + 46, 0), (front + 30, bot + 20), (front + 6, bot + 20)]) * [s, 1]; im = A.fill(chart, p, 1, .85); A.knit(im, 1.7, .1); A.stitch(chart, p, 2)
            [A.fill(chart, [(s * w + x - 6, rear - 9), (s * w + x + 2, rear - 9), (s * w + x + 9, rear + 9), (s * w + x + 1, rear + 9)], c, .6, .3) for x, c in ((-26, 2), (-13, 2), (0, 0), (13, 0))]
    return I.tube(sh, chart, rows, n, K, lambda q: shell(sh, 'kaan').weights(q, 'ang', rear='sleeve'))


def knee_hafif(A, sd, first):
    I = Item(A); sh = 'leg' + sd; sleeve(I, 'kh', sh, 104, -118, 66, [(104, -3, .6), (102, 3.0, 1), (88, 3.2, 1), (84, 2.2, 1), (48, 2.2, 1), (16, 2.2, 1), (-16, 2.2, 1), (-50, 2.2, 1), (-98, 2.2, 1), (-103, 3.2, 1), (-116, 3.0, 1), (-118, -3, .6)], 20, -62, first)
    pad = sym([(0, 76, 10), (44, 73, 16), (68, 32, 22), (70, -20, 22), (56, -74, 18), (30, -98, 12), (0, -104, 12)]); cap = sym([(0, 46, 8), (30, 43, 12), (48, 14, 12), (44, -20, 12), (24, -46, 10), (0, -52, 8)]); uv = A.uv('khp'); F = [flip([(8, 34), (25, 32), (36, 10), (33, -16), (17, -36), (8, -40)], s) for s in (1, -1)]
    if first:
        im = A.fill('khp', grown(pad, 4), 'k', .7); I.clear(im); A.grain(im, .04); A.shade('khp', [cap], 5, .5)
        for s in (1, -1):
            for k in range(4): A.field('khp', flip([(51 + .5 * k, 24 - 17 * k), (76, 34 - 17 * k), (76, 22 - 17 * k), (51 + .5 * k, 12 - 17 * k)], s), 1.6, 1.6, 1, .55, [grown(pad, 3)])
            for k in range(3): A.field('khp', flip([(4, -60 - 13 * k), (50 - 8 * k, -47 - 13 * k), (52 - 8 * k, -55 - 13 * k), (4, -69 - 13 * k)], s), 1.6, 1.6, 0 if k == 0 else 1, .55, [grown(pad, 3)])
            A.field('khp', flip([(4, 55), (40, 51), (46, 60), (40, 68), (4, 71)], s), 1.6, 1.6, 1, .55)
        im = A.fill('khp', grown(cap, 2), 0, .42); I.clear(im); A.grain(im, .04); A.line('khp', cap * .93, 1.4, None, -.6, None, True, 1.2)
        for s in (1, -1): A.bands('khp', flip((0, -50), s), flip((52, -14), s), [(0, 9 * s, 0, 13 * s)], 1, [cap], [flip([(0, -99), (0, 99), (99, 99), (99, -99)], -s)]); A.bands('khp', flip((0, -50), s), flip((52, -14), s), [(9 * s, 2 * s, 13 * s, 2.4 * s)], 2, [cap], [flip([(0, -99), (0, 99), (99, 99), (99, -99)], -s)])
        for f in F: A.raised(A.img('khp', [f]), 2.2, 2.6)
        A.line('khp', [(0, 36), (0, -40)], 3.4, None, -.8, None, soft=1.4); A.mark('khp', (0, 4), 9, 3)
    p = I.part(sh); plate(p, pad, lambda q: 11.5 - 2.5 * sstep(20, 66, np.abs(q[:, 0])), 0, size=40, hmax=34, turn=40, uv=uv, prof=[(7, 0), (0, 6)]); c = I.part(sh, rigid=.7); plate(c, cap, lambda q: 18.5 - 4.5 * (np.hypot(q[:, 0], q[:, 1]) / 48) ** 2, 4, size=0, lines=[[(0, 44), (0, 0), (0, -50)]], pts=[(s * 22, y) for s in (1, -1) for y in (20, -14)], hmax=28, turn=40, uv=uv, prof=[(3.4, 0), (0, 3.4)]); return I


def elbow_hafif(A, sd, first):
    I = Item(A); sh = 'arm' + sd; sleeve(I, 'eh', sh, 82, -86, 52, [(82, -3, .6), (80, 3, 1), (67, 3.2, 1), (63, 2.2, 1), (30, 2.2, 1), (0, 2.2, 1), (-32, 2.2, 1), (-68, 2.2, 1), (-72, 3.2, 1), (-84, 3, 1), (-86, -3, .6)], 16, -46, first)
    pad = sym([(0, 56, 10), (34, 52, 16), (52, 16, 18), (50, -24, 18), (34, -64, 12), (0, -72, 12)]); cap = sym([(0, 35, 7), (22, 32, 10), (36, 8, 10), (32, -16, 10), (17, -34, 8), (0, -39, 7)]); uv = A.uv('ehp')
    if first:
        im = A.fill('ehp', grown(pad, 4), 'k', .7); I.clear(im); A.grain(im, .04); A.shade('ehp', [cap], 5, .5)
        for s in (1, -1):
            for k in range(3): A.field('ehp', flip([(39, 16 - 14 * k), (60, 24 - 14 * k), (60, 14 - 14 * k), (39, 6 - 14 * k)], s), 1.4, 1.4, 1, .55, [grown(pad, 3)]); A.field('ehp', flip([(3, -46 - 9 * k), (36 - 5 * k, -36 - 9 * k), (37 - 5 * k, -42 - 9 * k), (3, -52 - 9 * k)], s), 1.4, 1.4, 0 if k == 0 else 1, .55, [grown(pad, 3)])
        im = A.fill('ehp', grown(cap, 2), 0, .42); I.clear(im); A.grain(im, .04); A.line('ehp', cap * .92, 1.4, None, -.6, None, True, 1.2)
        for s in (1, -1): A.bands('ehp', flip((0, -38), s), flip((38, -11), s), [(0, 7 * s, 0, 10 * s)], 1, [cap], [flip([(0, -99), (0, 99), (99, 99), (99, -99)], -s)]); A.bands('ehp', flip((0, -38), s), flip((38, -11), s), [(7 * s, 1.8 * s, 10 * s, 2 * s)], 2, [cap], [flip([(0, -99), (0, 99), (99, 99), (99, -99)], -s)]); A.raised(A.img('ehp', [flip([(6, 25), (18, 24), (27, 8), (24, -10), (12, -26), (6, -29)], s)]), 2.0, 2.4)
        A.mark('ehp', (0, 3), 7.5, 3)
    p = I.part(sh); plate(p, pad, lambda q: 9.5 - 2 * sstep(16, 50, np.abs(q[:, 0])), 0, size=32, hmax=32, turn=42, uv=uv, prof=[(5.4, 0), (0, 5)]); c = I.part(sh, rigid=.7); plate(c, cap, lambda q: 15.5 - 3.6 * (np.hypot(q[:, 0], q[:, 1]) / 36) ** 2, 3, size=0, lines=[[(0, 33), (0, 0), (0, -37)]], pts=[(s * 16, y) for s in (1, -1) for y in (14, -10)], hmax=24, turn=42, uv=uv, prof=[(2.8, 0), (0, 2.8)]); return I


# ------------------------------------------------------------------------------------------------------------- hard guards
def guard(A, sd, first, limb, chart, base, bones, plates, bands, ribs):
    """Padded base with ribbed sides and hard shells. plates: dicts o = outline, h = height, c = colour, bone, seed and optionally fields (moulded steps), vents, slots;
    bands: [(v, row, width)]; ribs: moulded side ribs of the foam [(v, half width of the shell there, colour)]."""
    I = Item(A); sh = limb + sd; lat = 1 if (limb == 'leg') == (sd == 'L') else -1
    if first:
        I.panel(chart, 'front', base, 5.0, -6.0, rim=1, sh=sh, bind=8, size=60, hmax=54, turn=50); q = inset(thin(base, 6, 14), 7); k = 1.0 if limb == 'leg' else .75
        for v, x, c in ribs: [A.field(chart, flip([(x, v), (x + 46 * k, v + 13 * k), (x + 46 * k, v + 4 * k), (x, v - 9 * k)], s), 1.8, 1.6, c, .6, [q]) for s in (1, -1)]
    else: p = I.part(sh); plate(p, base, 5.0, -6.0, size=60, hmax=54, turn=50, uv=A.uv(chart), prof=[(4.5, 0.0), (0.0, 3.6)])
    if first: A.shade(chart, [x['o'] for x in plates], 6, .55)
    for x in plates:
        o, h, bone, f, H = x['o'], x['h'], x['bone'], x.get('fields', ()), x.get('vents', ()); wt = bones[bone] + sd
        if first: I.plate(chart, 'front', o, h, x['c'], base=1.0, holes=H, slots=x.get('slots', ()), seed=x['seed'], sh=sh, weights=wt, size=0, groove=0 if len(f) else 3.6, shade=False, turn=60, rigid=0, rough=.34); I.parts.pop(); x['art'](o, H) if 'art' in x else None
        p = I.part(sh, weights=wt); plate(p, o, h, 1.0, 2.6, H, x.get('lines', ()), 0 if len(f) else 40, 44 if bone == 'shin' else 34, 40, A.uv(chart), fields=f)
    for v, row, w in bands:
        a = 58 if limb == 'leg' else 52; I.elastic(sh, v, a, 360 - a, w, [5.5, 0.8, .5, .5, 0.8, 5.5], 8, row=row, k=1.36 if limb == 'leg' else 1.0, weights=lambda q, sh=sh: shell(sh, 'kaan').weights(q, 'ang', rear='cloth'))
        b = I.part(sh, 'ang', 'PAINT', weights=bones['up' if v > 0 else 'dn'] + sd); f = lambda q, v=v: np.asarray(q, float) * [1 / 1.2, 1] + [lat * (a + 8), v]; plate(b, f(round_poly([(-11, -w * .56, 3), (11, -w * .56, 3), (11, w * .56, 3), (-11, w * .56, 3)], 3)), 9.0, 0, 1.2, size=0, hmax=40, turn=62, uv=lambda q, v=v, w=w: A.uv('bk')((np.asarray(q) - [lat * (a + 8), v]) * [1.2, 28 / w]))
    return I


def cup_art(A, ch, k, mark):
    """Graphic of the hard cups: dark flanks below, keyline, screws, the small mark."""
    def f(o, H):
        for s in (1, -1): h = [*H, flip([(0, -99), (0, 99), (99, 99), (99, -99)], -s)]; A.bands(ch, flip((0, -72 * k), s), flip((66 * k, -18 * k), s), [(0, 17 * k * s, 0, 25 * k * s)], 1, [o], h); A.bands(ch, flip((0, -72 * k), s), flip((66 * k, -18 * k), s), [(17 * k * s, 2.6 * k * s, 25 * k * s, 3 * k * s)], 2, [o], h); A.screw(ch, (s * 47 * k, 29 * k), 3.4)
        [A.line(ch, [(-13 * k + 2 * j, (34 - 5.5 * j) * k), (0, (37 - 5.5 * j) * k), (13 * k - 2 * j, (34 - 5.5 * j) * k)], 1.8 * k, None, -.9, None, soft=1.0) for j in range(3)]; A.mark(ch, (0, 2 * k), mark, 3)
        for s in (1, -1): A.field(ch, flip([(20 * k, 33 * k), (26 * k, 31 * k), (29 * k, 2 * k), (11 * k, -26 * k), (8 * k, -23 * k), (22 * k, 3 * k)], s), -1.3, 1.6)
    return f


def cup_shape(k):
    """Angular cup with a raised shield in the middle: outline, height above the limb, moulded step, vents."""
    o = sym([(0, 56 * k, 6), (32 * k, 54 * k, 9), (57 * k, 30 * k, 9), (62 * k, -4 * k, 10), (48 * k, -42 * k, 9), (24 * k, -66 * k, 7), (0, -72 * k, 6)]); P = [(0, 46), (24, 44), (39, 22), (39, -10), (28, -36), (12, -54), (0, -58)]; f = np.array(P + [(-x, y) for x, y in P[-2:0:-1]]) * k
    return o, f, [vent((s * 50 * k, 18 * k), (s * 46 * k, -24 * k), 10 * k, 8 * k) for s in (1, -1)]


def knee_sert(A, sd, first):
    base = sym([(0, 98, 14), (58, 98, 20), (84, 66, 22), (82, 0, 40), (74, -70, 30), (56, -134, 18), (0, -146, 18)]); cup, fd, H = cup_shape(1.0)
    up = sym([(0, 86, 5), (44, 84, 9), (62, 58, 9), (48, 34, 8), (0, 42, 6)]); dn = sym([(0, -48, 6), (38, -52, 9), (55, -82, 11), (38, -126, 10), (0, -139, 8)])
    def dn_art(o, H): [A.bands('ks', flip((3, -134 + 13 * j), s), flip((50, -112 + 13 * j), s), [(0, 5 * s, 0, 5 * s)], c, [o], H) for s in (1, -1) for j, c in enumerate((0, 0, 2))]
    ch = lambda q: 20.5 - 8.0 * (np.abs(q[:, 0]) / 60) ** 1.6 - 4.0 * (np.abs(q[:, 1] + 6) / 64) ** 2.2
    pl = [dict(o=up, h=lambda q: 11.5 - .05 * np.abs(q[:, 0]), c=1, bone='thigh', seed=71, slots=[vent((s * 12, 60), (s * 44, 68), 7, 9) for s in (1, -1)]), dict(o=dn, h=lambda q: 11.5 - .06 * np.abs(q[:, 0]) - 5.5 * sstep(-84, -56, q[:, 1]), c=1, bone='shin', seed=72, lines=[[(0, -46), (0, -141)]], slots=[vent((s * 20, -86), (s * 44, -74), 7, 9) for s in (1, -1)], art=dn_art), dict(o=cup, h=ch, c=0, bone='knee', seed=73, fields=[(fd, 5.0, 4.5)], vents=H, art=cup_art(A, 'ks', 1.0, 9.5))]
    return guard(A, sd, first, 'leg', 'ks', base, dict(thigh='thigh', shin='shin', knee='knee', up='thigh', dn='shin'), pl, [(78, 0, 28), (-104, 0, 28)], [(30 - 19 * j, 50, 1) for j in range(5)])


def knee_uzun(A, sd, first):
    base = sym([(0, 98, 14), (58, 98, 20), (84, 66, 22), (82, 0, 40), (74, -80, 30), (66, -180, 60), (48, -300, 30), (32, -322, 16), (0, -328, 18)]); cup, fd, H = cup_shape(1.0)
    up = sym([(0, 86, 5), (44, 84, 9), (62, 58, 9), (48, 34, 8), (0, 42, 6)]); mid = sym([(0, -44, 5), (36, -48, 8), (60, -80, 9), (46, -108, 8), (0, -120, 6)]); shin = sym([(0, -92, 6), (44, -96, 9), (57, -132, 14), (49, -220, 40), (33, -294, 12), (0, -316, 8)])
    ch = lambda q: 20.0 - 8.0 * (np.abs(q[:, 0]) / 60) ** 1.6 - 4.0 * (np.abs(q[:, 1] + 6) / 64) ** 2.2; sh_ = lambda q: 11.5 - np.abs(q[:, 0]) * .08 - 2 * sstep(-240, -312, q[:, 1]); rl = [(0, -112), (19, -118), (15, -210), (10, -296), (0, -306)]; rl = rl + [(-x, y) for x, y in rl[-2:0:-1]]
    def art(o, H):
        for s in (1, -1):
            A.bands('ku', flip((14, -318), s), flip((62, -196), s), [(0, 22 * s, 0, 26 * s)], 1, [o], [rl]); A.bands('ku', flip((14, -318), s), flip((62, -196), s), [(22 * s, 2.6 * s, 26 * s, 3 * s)], 2, [o], [rl]); A.dots('ku', flip([(14, -260), (64, -260), (64, -150), (14, -150)], s), flip((50, -230), s), flip((34, -170), s), 1, 4.6, .95, [o], [rl]); [I_slot(A, 'ku', vent((s * (25 - k), -146 - 30 * k), (s * (47 - 3 * k), -132 - 30 * k), 8, 10)) for k in range(4)]
        A.fill('ku', [(-3, -140), (3, -140), (2, -232), (0, -236), (-2, -232)], 3, .35, .5); A.mark('ku', (0, -262), 9, 3)
    pl = [dict(o=up, h=lambda q: 11.5 - .05 * np.abs(q[:, 0]), c=1, bone='thigh', seed=81, slots=[vent((s * 12, 60), (s * 44, 68), 7, 9) for s in (1, -1)]), dict(o=shin, h=sh_, c=0, bone='shin', seed=82, fields=[(rl, 4.0, 4.0)], art=art), dict(o=mid, h=lambda q: 17.0 - .10 * np.abs(q[:, 0]) - 10.0 * sstep(-92, -56, q[:, 1]), c=1, bone='shin', seed=83, lines=[[(0, -42), (0, -122)]], slots=[vent((s * 18, -88), (s * 46, -76), 6, 8) for s in (1, -1)]), dict(o=cup, h=ch, c=0, bone='knee', seed=84, fields=[(fd, 5.0, 4.5)], vents=H, art=cup_art(A, 'ku', 1.0, 9.5))]
    return guard(A, sd, first, 'leg', 'ku', base, dict(thigh='thigh', shin='shin', knee='knee', up='thigh', dn='shin'), pl, [(78, 0, 28), (-124, 0, 28), (-258, 1, 26)], [(30 - 19 * j, 50 - max(0, j - 5) * 1.5, 1) for j in range(13)])


def I_slot(A, chart, q): return Item(A).slot(chart, q)


def elbow_sert(A, sd, first):
    base = sym([(0, 80, 12), (46, 78, 18), (65, 48, 20), (62, -10, 30), (53, -80, 24), (38, -114, 14), (0, -122, 16)]); cup, fd, H = cup_shape(.76); up = sym([(0, 66, 4), (32, 64, 7), (46, 44, 7), (36, 26, 6), (0, 32, 5)]); dn = sym([(0, -36, 5), (28, -40, 7), (43, -66, 9), (28, -103, 8), (0, -113, 6)])
    def dn_art(o, H): [A.bands('es', flip((2, -109 + 11 * j), s), flip((40, -92 + 11 * j), s), [(0, 4 * s, 0, 4 * s)], c, [o], H) for s in (1, -1) for j, c in enumerate((0, 0, 2))]
    ch = lambda q: 16.5 - 6 * (np.abs(q[:, 0]) / 46) ** 1.6 - 3.0 * (np.abs(q[:, 1] + 4) / 48) ** 2.2
    pl = [dict(o=dn, h=lambda q: 10.0 - .06 * np.abs(q[:, 0]) - 4.5 * sstep(-64, -42, q[:, 1]), c=1, bone='foreArm', seed=91, lines=[[(0, -34), (0, -115)]], slots=[vent((s * 15, -68), (s * 34, -58), 6, 7.5) for s in (1, -1)], art=dn_art), dict(o=up, h=9.5, c=1, bone='upperArm', seed=90, slots=[vent((s * 8, 47), (s * 32, 53), 5, 7) for s in (1, -1)]), dict(o=cup, h=ch, c=0, bone='elbow', seed=92, fields=[(fd, 4.0, 3.6)], vents=H, art=cup_art(A, 'es', .76, 7.5))]
    return guard(A, sd, first, 'arm', 'es', base, dict(upperArm='upperArm', foreArm='foreArm', elbow='elbow', up='upperArm', dn='foreArm'), pl, [(60, 1, 25), (-88, 1, 24)], [(24 - 14 * j, 36, 1) for j in range(5)])


# ------------------------------------------------------------------------------------------------------------- neck brace
def neck_karbon(A, over=0.0, first=True):
    """over: extra height, for wearing on top of a chest protector."""
    I = Item(A); n = 20; a = np.linspace(-180, 180, n + 1); ab = np.abs(a); vc = 493 + 34 * np.sin(np.radians(np.clip(ab, 0, 180))) ** 1.3 + 13 * ab / 180; lift = over * (.55 + .45 * np.maximum(sstep(120, 170, ab), sstep(40, 10, ab)))
    wd = 1.0 - .16 * np.sin(np.radians(ab)); sec = [(-23, -5, 0, .6), (-24, 8, 0, 1), None, (-24, 8, 1, .7), (-26, 11, 1, 1), (-22, 19, 1, 1), (-6, 24, 1, 1), (11, 21.5, 1, 1), (17, 11, 1, 1), (15, 8, 1, .7), None, (15, 8, 2, 1), (14, -5, 2, .5)]
    s = 0.0; prev = None; grp = [[]]
    for x in sec:
        if x is None: grp.append([]); continue
        s += 0 if prev is None else math.hypot(x[0] - prev[0], x[1] - prev[1]); prev = x; grp[-1].append((*x, s))
    p = I.part('torso', 'ang'); uv = A.uv('ring')
    for g, G in enumerate(grp):
        Q, H, U, Kk = [], [], [], []
        for d, h, _, k, s in G: Q.append(np.c_[a, vc + d * wd]); H.append(h + lift); U.append(uv(np.c_[ab / 180 * 330, np.full(n + 1, s)])); Kk.append(np.full(n + 1, k))
        F = [f for i in range(len(G) - 1) for j in range(n) for f in ((i * (n + 1) + j, i * (n + 1) + j + 1, (i + 1) * (n + 1) + j), (i * (n + 1) + j + 1, (i + 1) * (n + 1) + j + 1, (i + 1) * (n + 1) + j))]; Q = np.vstack(Q); o = p.add(Q, np.concatenate(H), np.vstack(U), F, g, np.concatenate(Kk))
    st = sym([(0, 514, 8), (36, 512, 12), (40, 478, 14), (26, 440, 20), (22, 392, 16), (18, 356, 12), (0, 348, 12)]); hole = [round_poly([(-9, 474, 5), (9, 474, 5), (6, 436, 4), (-6, 436, 4)], 4)]; fs = sym([(0, 500, 8), (38, 498, 12), (44, 466, 14), (28, 432, 14), (0, 424, 14)]); foot = sym([(0, 384, 10), (30, 384, 12), (30, 338, 14), (0, 332, 14)])
    if first:
        im = A.fill('ring', [(-6, -4), (336, -4), (336, 78), (-6, 78)], 'k', .85); A.airmesh(im, 4.0, .6); s1, s2 = grp[1][0][4], grp[1][-1][4]; im = A.fill('ring', [(-6, s1), (336, s1), (336, s2), (-6, s2)], 'k', .25); I.clear(im); A.carbon(im)
        A.line('ring', [(-6, s1 + 3), (336, s1 + 3)], 3.4, 0, .2, .3); A.fill('ring', [(118, s1 + 9), (212, s1 + 9), (222, s2 - 14), (108, s2 - 14)], 0, .3, .5); [A.fill('ring', [(x, s1 + 12), (x + 7, s1 + 12), (x + 11, (s1 + s2) / 2 - 2), (x + 7, s2 - 17), (x, s2 - 17), (x + 4, (s1 + s2) / 2 - 2)], 2, .35, .4) for x in (124, 136, 148, 174, 186, 198)]; A.stitch('ring', [(0, 5), (330, 5)], 2, False)
        for x in (100, 230): A.line('ring', [(x - 4, s1 + 9), (x + 4, s2 - 14)], 2.6, 2, .3)
        for nm, o in (('strut', st), ('fs', fs)): im = A.fill(nm, grown(o, 4), 'k', .25); A.carbon(im); A.line(nm, inset(thin(o, 5, 12), 1.8), 3.4, 0, .2, .3, True)
        A.field('strut', [(-13, 428), (13, 428), (11, 366), (0, 356), (-11, 366)], .9, 1.4, 0, .3); [A.bands('strut', flip((0, 372 + 9 * j), s), flip((16, 382 + 9 * j), s), [(0, 4 * s, 0, 4 * s)], c, [sym([(0, 428), (13, 428), (11, 366), (0, 356)])]) for s in (1, -1) for j, c in enumerate((1, 1, 2))]; A.mark('strut', (0, 414), 7, 3, .5); A.fill('fs', sym([(0, 484), (24, 482), (28, 464), (16, 444), (0, 440)]), 0, .3, .5); A.bands('fs', (-24, 446), (0, 440), [(0, 4, 0, 4)], 2, [sym([(0, 484), (24, 482), (28, 464), (16, 444), (0, 440)])]); A.bands('fs', (0, 440), (24, 446), [(0, 4, 0, 4)], 2, [sym([(0, 484), (24, 482), (28, 464), (16, 444), (0, 440)])]); A.mark('fs', (0, 458), 7, 3)
    H = lambda q: 13.5 + over - 3 * sstep(480, 380, q[:, 1]) + 8.0 * sstep(470, 505, q[:, 1]); p = I.part('torso', 'back', rigid=.7); plate(p, st, H, 4.0 + over * .6, 2.4, hole, (), 40, 44, 48, A.uv('strut')); p = I.part('torso', 'back', rigid=.7); plate(p, foot, 9.0 + over, -5, size=0, hmax=40, turn=46, uv=lambda q: A.uv('ring')(np.c_[np.abs(q[:, 0]) + 20, np.clip(q[:, 1] - 356 + 5, 1, 11)]), prof=[(5, 0), (0, 4)])
    p = I.part('torso', 'front', rigid=.7); plate(p, fs, lambda q: 13 + over * .9 + 7 * sstep(468, 494, q[:, 1]), 0 + over * .4, 2.4, (), (), 40, 44, 46, A.uv('fs'))
    b = I.part('torso', 'back', 'BLACK', rigid=1.0, centre=(0, 440)); [bolt(b, (x, 494), 5.5, 24.5 + over, 14, deep=False) for x in (-24, 24)]; b = I.part('torso', 'front', 'BLACK', rigid=1.0, centre=(0, 460)); [bolt(b, (x, 484), 5, 22 + over, 12, deep=False) for x in (-27, 27)]
    for x in (90, -90): b = I.part('torso', 'ang', 'BLACK', rigid=1.0); c = np.array([x, 527.0]); plate(b, c + round_poly([(-9, -17, 4), (9, -17, 4), (9, 7, 3), (-9, 7, 3)], 3), 30.0 + over * .55, 6, 1.0, size=0, hmax=40, turn=48, uv=lambda q, c=c: black('grain')((q - c) * [2, 1]))
    return I


# --------------------------------------------------------------------------------------------------------------- hip pack
def pack_kucuk(A, first=True):
    I = Item(A); n = 21; a = np.linspace(-180, 180, n + 1); b = I.part('torso', 'ang', 'BLACK'); L = a * 3.0; m = n + 1
    for g, (d1, h1, v1, d2, h2, v2) in enumerate(((-17, 2.8, 19.2, 17, 2.8, .8), (17, 2.8, 1.6, 16.6, -3, .8), (-16.6, -3, 19.2, -17, 2.8, 18.4))): b.add(np.r_[np.c_[a, 52 + d1 + 0 * a], np.c_[a, 52 + d2 + 0 * a]], np.r_[np.full(m, h1), np.full(m, h2)], np.vstack([bk('web', L, np.full(m, v1)), bk('web', L, np.full(m, v2))]), [f for i in range(n) for f in ((i, i + 1, m + i), (i + 1, m + i + 1, m + i))], g)
    bu = I.part('torso', 'front', 'BLACK', rigid=1.0); buckle(bu, (0, 52), 0, 34, 58, 9.5, -2)
    bag = sym([(0, 98, 20), (66, 98, 26), (92, 80, 22), (94, 38, 22), (78, 4, 20), (0, -2, 20)]); poc = sym([(0, 56, 10), (52, 56, 14), (64, 38, 14), (54, 14, 14), (0, 10, 14)]); wing = round_poly([(88, 24, 6), (150, 28, 16), (196, 38, 12), (196, 68, 12), (150, 78, 16), (88, 84, 6)])
    if first:
        im = A.fill('bag', grown(bag, 50), 0, .8); A.knit(im, 1.5, .12); z = [(-150, 40), (-104, 60), (-60, 74), (0, 78), (60, 74), (104, 60), (150, 40)]; A.line('bag', spline(z), 9, 'k', .3, .7); [A.line('bag', [(x, y - 2), (x, y + 2)], 1.4, 'm', .4, .35) for x, y in ((x, float(np.interp(x, *np.array(spline(z)).T))) for x in np.arange(-140, 141, 3.4))]
        for s in (1, -1): im = A.fill('bag', flip([(80, 150), (150, 150), (150, -50), (70, -50)], s), 1, .85); A.airmesh(im, 4.2, .5, .3); A.stitch('bag', flip([(82, 146), (74, -46)], s), 2, False); A.line('bag', flip([(44, 146), (46, 60)], s), 11, 'k', .5, .8); A.stitch('bag', flip([(40.5, 146), (42.5, 62)], s), 1, False); A.stitch('bag', flip([(47.5, 146), (49.5, 62)], s), 1, False); A.line('bag', flip([(46, 6), (44, -50)], s), 11, 'k', .5, .8)
        A.shade('bag', [poc], 5, .5); im = A.fill('bag', grown(poc, 2), 1, .8); I.clear(im); A.knit(im, 1.5, .12); A.stitch('bag', inset(thin(poc, 6, 14), 4), 2); [A.fill('bag', [(x - 5, 17), (x + 5, 17), (x + 21, 49), (x + 11, 49)], c, .4, .5) for x, c in ((-44, 0), (-29, 0), (-14, 2))]; A.mark('bag', (24, 33), 12, 3, .6); [A.line('bag', [(-150, y), (150, y)], 1.2, None, .4) for y in (100, 106, 112)]
        im = A.fill('wing', grown(wing, 5), 'k', .85); A.airmesh(im); q = thin(ccw(wing), 5, 12); im = A.line('wing', q, 9, 1, 0, .8, True); I.clear(im); A.stitch('wing', inset(q, 3.4), 2)
        # bottle: 0 .. 360 degrees x length
        im = A.fill('bottle', [(-4, -4), (120, -4), (120, 160), (-4, 160)], 3, .32); im = A.fill('bottle', [(-4, -4), (120, -4), (120, 66), (-4, 66)], 'k', .85); A.airmesh(im, 4.4, .6); A.line('bottle', [(-4, 66), (120, 66)], 7, 1, .3, .8); A.fill('bottle', [(-4, 122), (120, 122), (120, 160), (-4, 160)], 2, .4)
        for y in (78, 84, 90): A.line('bottle', [(-4, y), (120, y)], 1.6, None, -.6, None, soft=1.5)
        [A.fill('bottle', [(x, 94), (x + 6, 94), (x + 14, 120), (x + 8, 120)], c, .3, .2) for b in (4, 62) for x, c in ((b, 0), (b + 10, 0), (b + 20, 'k'), (b + 30, 'k'))]; A.ribs(A.img('bottle', [[(-4, 124), (120, 124), (120, 136), (-4, 136)]]), 5, .9, 0)
        im = A.fill('roll', [(-4, -4), (165, -4), (165, 58), (-4, 58)], 1, .8); A.knit(im, 1.5, .14); [A.line('roll', [(x, -4), (x, 58)], 9, 'k', .5, .8) for x in (32, 128)]; [A.fill('roll', [(x - 7, 26), (x + 7, 26), (x + 7, 36), (x - 7, 36)], 'm', .35, .5) for x in (32, 128)]; [A.fill('roll', [(x, 6), (x + 8, 6), (x + 15, 22), (x + 7, 22)], c, .6, .3) for x, c in ((52, 2), (66, 2), (80, 0), (94, 0))]
    p = I.part('torso', 'back', rigid=.9, centre=(0, 52)); H = lambda q: 47 + 7 * (1 - (q[:, 0] / 94) ** 2) - 9 * sstep(55, 98, q[:, 1]); plate(p, bag, H, -4, size=0, hmax=44, turn=40, uv=A.uv('bag'), prof=[(20, 0), (8, 4), (1, 15)], unfold=.9); p = I.part('torso', 'back', rigid=.9, centre=(0, 52)); plate(p, poc, lambda q: 57 + 5 * (1 - (q[:, 0] / 64) ** 2), 40, size=0, hmax=44, turn=44, uv=A.uv('bag'), prof=[(7, 0), (0, 5)])
    for s in (1, -1): p = I.part('torso', 'back', rigid=.3); plate(p, ccw(flip(wing, s)), 6.5, -5, size=0, hmax=44, turn=50, uv=lambda q: A.uv('wing')(np.c_[np.abs(q[:, 0]), q[:, 1]]), prof=[(5, 0), (0, 4)])
    f = A.uv('bottle'); I.cyl('back', (148, 2), 78, 34, [(0, 26), None, (0, 26), (4, 31), (62, 32), None, (62, 30), (110, 30), (120, 24), (124, 15), None, (124, 19), (136, 18.5), (140, 14), (152, 10), None, (152, 10)], 10, lambda t, ph: f(np.c_[ph / 360 * 116, t]), rigid=1.0, centre=(120, 52))
    f = A.uv('roll'); I.cyl('back', (-80, 112), 0, 21, [(0, 13), None, (0, 13), (3, 17.5), (157, 17.5), (160, 13), None, (160, 13)], 9, lambda t, ph: f(np.c_[t, ph / 360 * 54]), rigid=.9, centre=(0, 52)); return I


PAIRS = dict(knee_hafif=knee_hafif, knee_sert=knee_sert, knee_uzun=knee_uzun, elbow_hafif=elbow_hafif, elbow_sert=elbow_sert)


def build():
    """-> atlas, {item name: (Item, material name)}"""
    A = atlas(); out = {}
    for n, f in PAIRS.items():
        for sd in 'RL': out[f'{n}_{sd}'] = (f(A, sd, sd == 'R'), 'Pads')
    out['neck_karbon'] = (neck_karbon(A), 'Neck'); out['neck_karbon_over'] = (neck_karbon(A, 13.0, False), 'Neck'); out['pack_kucuk'] = (pack_kucuk(A), 'Pack'); return A, out
