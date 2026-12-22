"""The four chest protectors. Atlas of each: 2048 x 1024 (2 px / mm); charts: f = front, b = back (both in true millimetres of the shell), extra charts on the right."""
from gear_body_parts import *

qt = lambda v: float(quarter(v))
FRONT, BACK = (205, 566), (625, 566)                                      # atlas position (mm) of u = 0, v = 0


def start(name, sh='torso', rough=0.42):
    A = Atlas(2048, 1024, 2.0, 3, rough); A.chart('f', *FRONT); A.chart('b', *BACK); I = Item(A, sh); I.name = name; return A, I


def straps(I, vs, u0=104, w=25, hf=9.0, hb=7.0, buckles=True, ub=104):
    """Side straps from the front panel to the back panel."""
    for v in vs:
        for s in (1, -1):
            e = 2 * qt(v) - ub; path = flip([(u0, v), (u0 + 30, v), ((u0 + e) / 2, v + 2), (e - 26, v), (e, v)], s); I.web('front', path, w, [hf, 1.6, 0.6, 0.6, 1.6, hb], 9, buckle_at=(*(path[1] * [1, 1]), 7.5) if buckles else None, bang=0 if s > 0 else 180)


BACK_BASE = lambda: sym([(0, 490, 20), (52, 494, 20), (102, 520, 20), (qt(554) + 6, 554, 4), (qt(521) + 6, 521, 4), (176, 492, 18), (166, 440, 26), (150, 360, 40), (132, 290, 40), (116, 220, 40), (98, 150, 36), (80, 92, 26), (44, 60, 20), (0, 54, 20)])
FRONT_BASE = lambda: sym([(0, 446, 16), (46, 452, 20), (84, 484, 26), (qt(553) + 2, 553, 4), (qt(521) + 2, 521, 4), (166, 484, 20), (152, 430, 30), (158, 380, 26), (146, 325, 34), (124, 278, 26), (92, 234, 24), (0, 220, 30)])


def flapend(I, A, code=1):
    """Shoulder closures: the front flap lies over the back one, with a printed pull tab."""
    for s in (1, -1):
        c = np.array([(qt(537) - 14) * s, 531.0]); A.word('f', 'KEÇİ', c + [-8 * s, -22], 9, 3, 0.3, ang=-52 * s)
        p = I.part('torso', 'front', 'BLACK', rigid=1.0); plate(p, local((qt(538) * s - 9 * s, 536), 90)(round_poly([(-15, -7), (15, -7), (15, 7), (-15, 7)], 3)), 8.5, 0, 1.2, size=0, hmax=30, turn=48, uv=black('grain'))


def spine(I, A, vs, half, h0, h1, codes, seed=0, slots=True, rigid=0.8, crease=0.10):
    """Overlapping spine segments, each tucked under the upper one."""
    for i, v in enumerate(vs):
        out = sym([(x, y + v, r) for x, y, r in half]); top, bot = out[:, 1].max(), out[:, 1].min(); f = lambda q, t=top, b=bot: h0 + (h1 - h0) * np.clip((t - q[:, 1]) / (t - b), 0, 1) - np.abs(q[:, 0]) * crease; w = max(x for x, _, _ in half)
        yy = [y + v for _, y, _ in half]; I.plate('b', 'back', out, f, codes[i % len(codes)], base=1.0, rigid=rigid, seed=seed + i, wear=14, size=0, lines=[[(0, top - 6), (0, bot + 6)]], groove=0, hmax=30, turn=34, bevel=2.4,
                slots=[slot_poly((s * w * .56, v - 6), 24, 6.5, 5, 62 * s) for s in (1, -1)] if slots else ())
        A.line('b', [(-w * .30, bot + 17), (0, bot + 11), (w * .30, bot + 17)], 2.2, 2 if codes[i % len(codes)] != 2 else 3, 0.4)


# --------------------------------------------------------------------------------------------------------------------- yaris
def yaris():
    A, I = start('chest_yaris'); bb, fb = BACK_BASE(), FRONT_BASE()
    I.panel('b', 'back', bb, 5.0, rim=1); I.panel('f', 'front', fb, 5.6, rim=1); flapend(I, A)
    # flexible zone painted into the fabric
    for s in (1, -1):
        for k in range(5): I.slot('b', slot_poly((s * (86 - 5 * k), 252 - 0 * k - 26 * k), 34, 5, 3, 14 * s), 1, -1.0)
    # shoulder blades
    sc = [(48, 474, 8), (94, 482, 12), (146, 452, 18), (148, 384, 16), (126, 322, 16), (92, 306, 10), (54, 340, 10), (48, 410, 6)]; vents = [slot_poly((104, 442), 58, 12, 8, 28), slot_poly((104, 414), 62, 12, 8, 24), slot_poly((102, 386), 52, 11, 7, 20)]
    for s in (1, -1):
        o = ccw(flip(round_poly(sc), s)); hs = [ccw(flip(v, s)) for v in vents]; I.plate('b', 'back', o, lambda q: 11.5 - 2.5 * sstep(90, 150, np.abs(q[:, 0])), 0, base=1.0, holes=hs, seed=3 + s, rigid=0.6)
        A.line('b', flip([(60, 350), (92, 322), (122, 334)], s), 3.2, 2, 0.3); A.screw('b', (s * 58, 463), 4.2); A.screw('b', (s * 116, 338), 4.2); A.screw('b', (s * 138, 440), 4.2)
        # lumbar wings
        lw = [(46, 296, 8), (84, 290, 8), (116, 306, 14), (118, 254, 16), (100, 184, 18), (70, 132, 12), (44, 150, 8)]; o = ccw(flip(round_poly(lw), s)); I.plate('b', 'back', o, 10.0, 1, base=1.0, holes=[ccw(flip(slot_poly((84, 262), 40, 11, 7, 24), s)), ccw(flip(slot_poly((80, 236), 36, 10, 7, 24), s))], seed=6 + s, size=36)
        A.word('b', 'KEÇİ' if s > 0 else 'İNİŞ', (s * 78, 200), 15, 3, 0.4, ang=-68 * s if s > 0 else 68); A.screw('b', (s * 58, 282), 4)
    spine(I, A, [112, 172, 232, 292, 352, 412], [(0, 34, 6), (28, 34, 8), (43, 16, 8), (40, -14, 8), (24, -32, 8), (0, -41, 8)], 9.5, 18.0, [0, 1])
    I.plate('b', 'back', sym([(0, 482, 8), (32, 480, 10), (40, 456, 10), (26, 424, 10), (0, 416, 8)]), lambda q: 13 + 5.5 * np.clip((482 - q[:, 1]) / 60, 0, 1) - np.abs(q[:, 0]) * .08, 0, base=1.0, rigid=0.8, size=0, groove=4, turn=30); A.logo('b', (0, 455), 17, 3, 0.7)
    # front: breast plates, sternum, ribs
    pc = [(26, 440, 8), (78, 462, 14), (122, 466, 14), (138, 430, 18), (142, 382, 16), (126, 338, 14), (78, 328, 12), (30, 346, 8)]; fv = [slot_poly((92, 438), 60, 12, 8, 10), slot_poly((94, 410), 62, 12, 8, 6), slot_poly((92, 382), 56, 11, 7, 2)]
    for s in (1, -1):
        o = ccw(flip(round_poly(pc), s)); I.plate('f', 'front', o, lambda q: 11.5 - 2.0 * sstep(80, 140, np.abs(q[:, 0])), 0, base=1.0, holes=[ccw(flip(v, s)) for v in fv], seed=11 + s); A.line('f', flip([(40, 354), (80, 340), (120, 350)], s), 3.2, 2, 0.3)
        A.screw('f', (s * 42, 432), 4.2); A.screw('f', (s * 128, 452), 4.2); A.screw('f', (s * 122, 356), 4.2)
        rb = [(28, 316, 8), (76, 312, 10), (124, 322, 12), (112, 284, 14), (80, 248, 12), (30, 244, 8)]; o = ccw(flip(round_poly(rb), s)); I.plate('f', 'front', o, 9.5, 1, base=1.0, slots=[ccw(flip(slot_poly((72, 296 - 17 * k), 52 - 8 * k, 6, 4, 6), s)) for k in range(3)], seed=14 + s, size=40)
    I.plate('f', 'front', sym([(0, 436, 8), (20, 430, 8), (30, 392, 14), (22, 330, 10), (24, 250, 10), (0, 236, 10)]), lambda q: 15.5 - np.abs(q[:, 0]) * .16, 0, base=1.0, rigid=0.5, size=30, lines=[[(0, 425), (0, 340), (0, 246)]], bevel=2.6)
    A.logo('f', (0, 400), 19, 3, 0.7); A.word('f', 'KEÇİ', (0, 300), 17, 3, 0.4, ang=90)
    straps(I, (292, 248)); return A, I


# --------------------------------------------------------------------------------------------------------------------- hafif
def hexes(I, A, chart, zone, pitch, codes, gap=2.0, mm=0.9, skip=lambda c: False):
    """Flexible armour: rounded hexagonal cells on a rubber web."""
    zone = np.asarray(zone); lo, hi = zone.min(0), zone.max(0); r = pitch / math.sqrt(3); six = np.stack([np.cos(np.arange(6) * math.pi / 3 + math.pi / 6), np.sin(np.arange(6) * math.pi / 3 + math.pi / 6)], 1); by = {}
    nx, ny = int((hi[0] - lo[0]) / pitch / 2) + 2, int((hi[1] - lo[1]) / (r * 1.5)) + 2; cy = (lo[1] + hi[1]) / 2
    for j in range(-ny, ny + 1):
        for i in range(-nx, nx + 1):
            c = np.array([(i + 0.5 * (j % 2)) * pitch, cy + j * r * 1.5]); h = c + six * (r - gap / 2 * 1.155)
            if inside(zone, c[None])[0] and poly_dist(zone, c[None])[0] > r * 0.95 and not skip(c): by.setdefault(codes(c), []).append(ccw(round_poly([tuple(x) for x in h], pitch * .12)))
    for code, P in by.items(): im = A.img(chart, P); A.put(im, code, 0.5); I.clear(im); A.lift(im, mm, 2.2); A.lift(A.img(chart, [inset(p, pitch * .2) for p in P]), mm * .45, 2.0)


def hafif():
    A, I = start('chest_hafif', rough=0.6)
    bb = sym([(0, 496, 20), (52, 500, 20), (100, 524, 20), (qt(552) + 6, 552, 4), (qt(526) + 6, 526, 4), (158, 488, 24), (140, 420, 50), (142, 340, 50), (128, 260, 50), (104, 180, 40), (60, 140, 24), (0, 128, 30)]); fb = sym([(0, 440, 20), (44, 450, 24), (86, 488, 26), (qt(551) + 2, 551, 4), (qt(527) + 2, 527, 4), (150, 486, 24), (136, 430, 34), (146, 370, 34), (134, 310, 40), (100, 256, 30), (0, 238, 30)])
    I.panel('b', 'back', bb, 4.0, rim=1, code='k', fabric='airmesh'); I.panel('f', 'front', fb, 4.6, rim=1); flapend(I, A)
    soft = [(9.0, 0.0), (3.0, 1.6), (0.0, 5.0)]
    def cells_(chart, side, out, h, codes, pitch, seed, **k):
        im = A.fill(chart, grown(out, 1.5), 'k', 0.7); A.shade(chart, [out], 6, .5); I.clear(im); A.grain(im, 0.03); hexes(I, A, chart, out, pitch, codes, 2.6); p = I.plate(chart, side, out, h, 'k', base=0.0, groove=0, tex=None, wear=0, prof=soft, rigid=0.15, size=38, shade=False, hmax=22, turn=26, seed=seed, **k) if False else I.part('torso', side, rigid=0.15); plate(p, out, h, 0.0, size=36, hmax=22, turn=26, uv=A.uv(chart), prof=soft, **k); return p
    # back: one long flexible plate with a raised spine
    cells_('b', 'back', sym([(0, 470, 20), (46, 474, 20), (104, 470, 26), (116, 420, 30), (110, 340, 40), (92, 250, 40), (66, 176, 26), (0, 158, 24)]), 9.5, lambda c: 0 if abs(c[1] - 330) > 34 - abs(c[0]) * .25 else 2, 24.5, 1)
    p = I.plate('b', 'back', sym([(0, 446, 10), (13, 440, 8), (17, 330, 20), (13, 200, 8), (0, 188, 10)]), lambda q: 14.5 - np.abs(q[:, 0]) * .1, 1, base=5.0, rigid=0.0, groove=0, size=34, wear=20, bevel=3.0, prof=[(5.0, 0.0), (1.4, 1.4), (0.0, 4.4)]); [I.slot('b', slot_poly((0, 214 + 26 * i), 17, 6.5, 6.5, 0, 3), 'k', 1.8) for i in range(8)]; A.logo('b', (0, 428), 11, 3, 0.5)
    for s in (1, -1): A.word('b', 'KEÇİ' if s > 0 else 'DİK', (s * 122, 292), 13, 3, 0.35, ang=-80 * s if s > 0 else 80)
    # front: two breast pads and a belly pad, zip between them
    for s in (1, -1): cells_('f', 'front', ccw(flip(round_poly([(14, 420, 10), (52, 436, 16), (102, 452, 20), (122, 420, 24), (126, 370, 24), (108, 330, 20), (14, 330, 10)]), s)), 10.0, lambda c: 0 if c[1] > 352 else 2, 22.0, 2)
    cells_('f', 'front', sym([(0, 318, 6), (104, 318, 14), (100, 290, 20), (72, 262, 18), (0, 254, 16)]), 9.0, lambda c: 1 if abs(c[0]) > 40 else 0, 21.0, 3)
    A.line('f', [(0, 436), (0, 322)], 9, 'k', 0.3, 0.7); [A.line('f', [(-2.2, y), (2.2, y)], 1.6, 'm', 0.5, 0.35) for y in np.arange(326, 432, 3.6)]
    z = I.part('torso', 'front', 'BLACK', rigid=1.0); plate(z, round_poly([(-4, 392), (4, 392), (5, 420), (-5, 420)], 2), 8.0, 4.0, 1.0, size=0, uv=black('metal'), turn=60, hmax=40); A.logo('f', (-s * 0 + 88, 398), 13, 3, 0.4)
    straps(I, (300, 268), 100, 20, 8.5, 6.0, ub=100); return A, I


# --------------------------------------------------------------------------------------------------------------------- retro
def retro():
    """Colour 0 = the white plastic (bodygear.js feeds it with old ivory), 1 = main colour, 2 = second, 3 = accent."""
    A, I = start('chest_retro', rough=0.34); web = dict(rough=0.3, tex=None)
    fo = [(0, 432, 10), (54, 442, 18), (98, 470, 18), (134, 470, 16), (146, 424, 26), (150, 372, 22), (136, 322, 26), (106, 268, 26), (70, 236, 20), (0, 226, 24)]; bo = [(0, 452, 16), (70, 458, 20), (122, 464, 18), (138, 420, 24), (126, 356, 30), (98, 296, 30), (70, 236, 26), (40, 196, 20), (0, 188, 20)]
    I.panel('f', 'front', grown(sym(fo), 5), 6.0, rim='k', fabric='knit', bind=0, prof=[(3.5, 0), (0.6, 1.6), (0, 4)]); I.panel('b', 'back', grown(sym(bo), 5), 6.0, rim='k', fabric='knit', bind=0, prof=[(3.5, 0), (0.6, 1.6), (0, 4)])
    # moulded front shell: raised centre field, louvres left and right
    dome = lambda q: 12.0 + 5.0 * (1 - sstep(36, 52, np.abs(q[:, 0]))) * sstep(240, 262, q[:, 1]) * (1 - sstep(408, 428, q[:, 1])); lv = [slot_poly((98, 416 - 25 * k), 62 - 4 * k, 9.5, 9.5, 7) for k in range(5)]; cx = [np.array([(s * 36, 412), (s * 36, 330), (s * 36, 256)]) for s in (1, -1)] + [np.array([(s * 52, 412), (s * 52, 330), (s * 52, 256)]) for s in (1, -1)]
    lip = [(3.2, 0.0), (0.8, 0.9), (0.0, 3.0)]; I.plate('f', 'front', sym(fo), dome, 0, base=1.0, holes=[ccw(flip(q, s)) for s in (1, -1) for q in lv], lines=cx, seed=21, rigid=0.35, prof=lip, hole_prof=None, wear=60, groove=6, **web) if False else shell_(I, 'f', 'front', sym(fo), dome, [ccw(flip(q, s)) for s in (1, -1) for q in lv], cx, lip, 21)
    for s in (1, -1):
        for k in range(5): A.line('f', flip([(70 - k, 425 - 25 * k), (128 - 4 * k, 432 - 25 * k)], s), 2.0, None, 0.9, None, soft=1.4)
        A.line('f', flip([(44, 420), (44, 330), (44, 248)], s), 6.5, 1, 0.0, 0.32); A.line('f', flip([(53, 420), (53, 330), (53, 254)], s), 3.4, 2, 0.0, 0.32); [A.screw('f', (s * x, y), 5) for x, y in ((112, 455), (128, 338), (78, 252))]
    A.word('f', 'KEÇİ', (0, 372), 26, 1, 0.5, stretch=0.98); A.logo('f', (0, 326), 20, 3, 0.5); A.word('f', 'DİK', (0, 286), 12, 2, 0.3); A.word('f', 'İNİŞ', (0, 268), 12, 2, 0.3)
    # back shell
    dm = lambda q: 11.5 + 4.5 * (1 - sstep(26, 40, np.abs(q[:, 0]))) * sstep(204, 226, q[:, 1]) * (1 - sstep(428, 446, q[:, 1])); lv = [slot_poly((80 - 3 * k, 424 - 26 * k), 56 - 6 * k, 9.5, 9.5, 9) for k in range(6)]; cx = [np.array([(s * a, 430), (s * a, 330), (s * a, 222)]) for s in (1, -1) for a in (26, 40)]
    shell_(I, 'b', 'back', sym(bo), dm, [ccw(flip(q, s)) for s in (1, -1) for q in lv], cx, lip, 23)
    for s in (1, -1): A.line('b', flip([(33, 440), (33, 330), (33, 214)], s), 5.5, 1, 0.0, 0.32); A.line('b', flip([(41, 440), (41, 330), (41, 222)], s), 3.0, 2, 0.0, 0.32); [A.screw('b', (s * x, y), 5) for x, y in ((108, 448), (116, 352), (56, 222))]
    A.word('b', 'KEÇİ', (0, 332), 40, 1, 0.5, ang=90, stretch=.95); A.logo('b', (0, 412), 20, 3, 0.5); A.word('b', '80', (0, 240), 17, 2, 0.3, slant=.1) if False else A.logo('b', (0, 240), 13, 2, 0.4)
    # hinged shoulder flaps of the same plastic, webbing over the shoulders and around the ribs
    for s in (1, -1):
        o = ccw(flip(round_poly([(104, 482, 10), (qt(545) - 8, 545, 12), (qt(516) - 6, 516, 14), (168, 492, 14), (146, 474, 10)]), s)); I.plate('f', 'front', o, lambda q: 11.0 + 0 * q[:, 0], 0, base=1.0, seed=25 + s, rigid=0.7, prof=lip, groove=5, size=30, **web); A.line('f', flip([(122, 482), (qt(520) - 34, 522)], s), 7, 1, 0, .32)
        I.web('front', flip([(118, 452), (124, 490), (qt(530) - 12, 526), (qt(533) + 4, 533)], s), 25, [13, 7, 3, 3], 6); I.web('back', flip([(100, 440), (122, 482), (qt(530) - 14, 524), (qt(533) + 4, 533)], s), 25, [13, 8, 2.4, 2.4], 6)
    straps(I, (306, 262), 100, 25, 13.5, 3.0, ub=92); return A, I


def shell_(I, chart, side, out, h, holes, lines, prof, seed):
    """Glossy vacuum-formed shell with drawn lips."""
    A = I.A; A.shade(chart, [out], 5, .5); im = A.fill(chart, grown(out, 1.4), 0, 0.30); I.clear(im); A.grain(im, 0.02, 3.0); q = thin(ccw(out), 5, 12); A.line(chart, inset(q, 7), 2.2, None, -0.6, None, True, 1.4); A.wear(chart, grown(out, 1.4), seed, 90)
    for x in holes: A.line(chart, inset(thin(ccw(x), 4, 15), -2.6), 2.0, None, 0.5, None, True, 1.2); I.floor(chart, x)
    p = I.part('torso', side, rigid=0.35); plate(p, out, h, 1.0, holes=holes, lines=lines, size=36, hmax=24, turn=27, uv=A.uv(chart), prof=prof, hole_prof=[(1.6, 0.0), (0.0, 1.8)]); return p


# ---------------------------------------------------------------------------------------------------------------------- zirh
def zirh():
    A, I = start('chest_zirh'); bb, fb = BACK_BASE(), FRONT_BASE(); I.panel('b', 'back', bb, 5.0, rim='k', fabric='airmesh'); I.panel('f', 'front', fb, 5.6, rim='k'); flapend(I, A)
    A.chart('cap', 926, 130); A.chart('cup', 926, 300); A.chart('pad', 926, 420, .5); A.fill('pad', [(-90, -110), (90, -110), (90, 90), (-90, 90)], 'k', .85); cut = dict(bevel=3.0, turn=40)
    # back: broad wings that lap over each other, angular spine
    for s in (1, -1):
        for k, (o, c) in enumerate([([(36, 476, 5), (100, 488, 8), (152, 458, 10), (154, 410, 8), (120, 398, 6), (38, 420, 5)], 0), ([(38, 408, 5), (118, 388, 6), (150, 396, 8), (142, 336, 8), (110, 324, 6), (40, 348, 5)], 0), ([(40, 336, 5), (108, 314, 6), (134, 322, 8), (122, 256, 8), (92, 244, 6), (40, 274, 5)], 1), ([(40, 262, 5), (88, 234, 6), (114, 240, 8), (98, 164, 8), (70, 142, 6), (38, 188, 5)], 1)]):
            q = ccw(flip(round_poly(o), s)); y0 = max(p[1] for p in o); I.plate('b', 'back', q, lambda x, y=y0: 10.0 + 4.0 * np.clip((y - x[:, 1]) / 80, 0, 1), c, base=1.0, seed=31 + k * 2 + s, rigid=0.6, size=38, groove=4.5, holes=[ccw(flip(slot_poly((96 - 8 * k, 446 - 78 * k - (k > 0) * 2), 46 - 4 * k, 11, 7, 10 + 6 * k), s))] if k < 3 else (), **cut)
            m = np.mean([p[:2] for p in o], 0); A.line('b', flip([(48, o[-1][1] + 9), (o[-2][0] - 6, o[-2][1] + 9)], s), 2.6, 2, 0.3); A.screw('b', (s * 50, o[0][1] - 16), 4.2)
    spine(I, A, [108, 170, 232, 294, 356, 418], [(0, 36, 3), (22, 36, 3), (38, 14, 3), (30, -20, 3), (14, -34, 3), (0, -43, 3)], 11, 23, [1, 0], 40, crease=0.24); I.plate('b', 'back', sym([(0, 486, 4), (30, 484, 5), (36, 456, 5), (18, 428, 5), (0, 422, 4)]), lambda q: 15 + 6 * np.clip((486 - q[:, 1]) / 64, 0, 1) - np.abs(q[:, 0]) * .2, 0, base=1.0, rigid=0.8, size=0, lines=[[(0, 480), (0, 430)]], **cut); A.logo('b', (0, 460), 15, 3, 0.7)
    # front
    for s in (1, -1):
        q = ccw(flip(round_poly([(16, 438, 5), (76, 462, 8), (126, 468, 10), (144, 418, 10), (142, 366, 10), (96, 338, 8), (34, 356, 6)]), s)); I.plate('f', 'front', q, lambda x: 14.0 - 0.03 * np.abs(np.abs(x[:, 0]) - 60) - 2.5 * sstep(90, 140, np.abs(x[:, 0])), 0, base=1.0, seed=51 + s, holes=[ccw(flip(slot_poly((100, 432 - 27 * k), 50, 12, 8, -12), s)) for k in range(3)], **cut); A.line('f', flip([(40, 366), (96, 350), (134, 374)], s), 3, 2, 0.3); A.screw('f', (s * 60, 442), 4.2); A.screw('f', (s * 128, 384), 4.2)
        for k in range(3): y = 340 - 33 * k; q = ccw(flip(round_poly([(24, y, 5), (92 - 4 * k, y - 16, 6), (134 - 14 * k, y - 4, 8), (122 - 14 * k, y - 34, 8), (88 - 6 * k, y - 46, 6), (24, y - 30, 5)]), s)); I.plate('f', 'front', q, 10.5 + 0.0 * k, 1 if k % 2 == 0 else 0, base=1.0, seed=54 + s + k, size=0, groove=4, wear=10, **cut); A.line('f', flip([(34, y - 23), (84 - 5 * k, y - 38)], s), 2.2, 2, 0.3)
    I.plate('f', 'front', sym([(0, 446, 4), (14, 440, 4), (24, 400, 5), (30, 356, 5), (16, 300, 5), (20, 250, 5), (0, 238, 4)]), lambda q: 19.0 - np.abs(q[:, 0]) * .26, 1, base=1.0, rigid=0.5, size=0, lines=[[(0, 436), (0, 360), (0, 300), (0, 248)]], groove=0, **cut); A.logo('f', (0, 384), 14, 3, 0.7); A.word('f', 'KEÇİ', (0, 306), 13, 3, 0.4, ang=90)
    straps(I, (290, 246))
    # shoulder caps and arm cups (one design, right and left)
    cap = sym([(0, 58, 14), (34, 52, 14), (58, 20, 16), (60, -22, 10), (42, -58, 10), (0, -72, 8)]); cup = sym([(0, 44, 6), (34, 40, 8), (46, 8, 14), (36, -36, 12), (0, -50, 12)]); first = True
    for sd, s in (('R', 1), ('L', -1)):
        W = arm_w(sd); uc = 114 * s; f = lambda q: np.asarray(q) + [uc, 0]
        for nm, o, vc, h, code, hs, wt in (('cup', cup, 176, lambda q: 11.0 - np.abs(q[:, 0] - uc) * .07, 1, [slot_poly((x * 17, 8), 34, 9, 7, 80 * x) for x in (1, -1)], 'upperArm' + sd), ('cap', cap, 268, lambda q: 21.0 - np.abs(q[:, 0] - uc) * .13, 0, [slot_poly((x * 26, 0), 48, 11, 8, 76 * x) for x in (1, -1)], W)):
            g = lambda q, v=vc: np.asarray(q) + [uc, v]; uv = lambda q, v=vc, n=nm: A.uv(n)(np.asarray(q) - [uc, v])
            if first: A.shade(nm, [o]); im = A.fill(nm, grown(o, 1.5), code, .36); I.clear(im); A.grain(im); A.line(nm, inset(thin(o, 5, 12), 5), 1.1, None, -.55, None, True); A.wear(nm, o, 60, 30); [I.floor(nm, ccw(x)) for x in hs]
            p = I.part('arm' + sd, 'front', rigid=0.0, weights=wt); plate(p, g(o), h, -2.0, 3.0, [g(x) for x in hs], [g([(0, 46), (0, 0), (0, -58)])] if nm == 'cap' else [g([(0, 34), (0, -40)])], 34, 26, 38, uv)
            b = I.part('arm' + sd, 'front', weights=wt); plate(b, g(grown(o, 3)), 4.0, -7.0, size=0, hmax=30, turn=40, uv=lambda q, v=vc: A.uv('pad')(np.asarray(q) - [uc, v]), prof=[(3, 0), (0, 2.5)]) if nm == 'cap' else None
        if first: A.logo('cap', (0, 24), 15, 3, .7); A.word('cap', 'KEÇİ', (0, -44), 13, 3, .4); A.line('cap', [(-40, -52), (0, -64), (40, -52)], 2.6, 2, .3); A.logo('cup', (0, -22), 10, 3, .5)
        a = I.part('arm' + sd, 'ang', 'BLACK', weights='upperArm' + sd); ribbon(a, np.c_[np.linspace(90 * s - 40, 90 * s - 320, 30), np.full(30, 168.0)], 20, 1.0, 1.6, 9, dense=True) if False else band(a, 168, 90 * s, 20)
        first = False
    return A, I


def arm_w(sd):
    def f(q): W = np.zeros((len(q), len(BONES))); W[:, BI['upperArm' + sd]] = 0.8; W[:, BI['clav' + sd]] = 0.2; return W
    return f


def band(p, v, a0, w, h=1.2, t=1.6, n=10, gap=34):
    """Webbing around a limb, open under the plate that sits at angle a0."""
    a = np.linspace(a0 + gap, a0 + 360 - gap, n + 1); m = n + 1; s = np.linspace(0, 1, m) * 330
    for g, (d1, h1, v1, d2, h2, v2) in enumerate(((-w / 2, h + t, 19.2, w / 2, h + t, .8), (w / 2, h + t, 1.6, w / 2 - .3, h - 2, .8), (-w / 2 + .3, h - 2, 19.2, -w / 2, h + t, 18.4))): p.add(np.r_[np.c_[a, np.full(m, v + d1)], np.c_[a, np.full(m, v + d2)]], np.r_[np.full(m, h1), np.full(m, h2)], np.vstack([bk('web', s, np.full(m, v1)), bk('web', s, np.full(m, v2))]), [f for i in range(n) for f in ((i, i + 1, m + i), (i + 1, m + i + 1, m + i))], g)
    return p


ALL = dict(chest_hafif=hafif, chest_yaris=yaris, chest_zirh=zirh, chest_retro=retro)
