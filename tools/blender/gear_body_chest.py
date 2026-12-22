"""The four chest protectors. Atlas of each: 2048 x 1024 (2 px / mm); charts: f = front, b = back (both in true millimetres of the shell), extra charts on the right."""
from gear_body_parts import *

qt = lambda v: float(quarter(v))
FRONT, BACK = (205, 566), (625, 566)                                      # atlas position (mm) of u = 0, v = 0


def start(name, sh='torso', rough=0.42):
    A = Atlas(2048, 1024, 2.0, 3, rough); A.chart('f', *FRONT); A.chart('b', *BACK); I = Item(A, sh); I.name = name; return A, I


def straps(I, vs, u0=104, w=25, hf=9.0, hb=7.0, buckles=True, ub=104, n=10, m=5):
    """Side straps from the front panel to the back panel."""
    for v in vs:
        for s in (1, -1):
            e = 2 * qt(v) - ub; path = flip([(u0, v), (u0 + 30, v), ((u0 + e) / 2, v + 2), (e - 26, v), (e, v)], s); I.web('front', path, w, [hf, m, m, m, m, hb], n, small=True, weights=lambda q: on_shirt(q, 'front'), buckle_at=(*(path[1] * [1, 1]), 7.5) if buckles else None, bang=0 if s > 0 else 180)


BACK_BASE = lambda: sym([(0, 494, 20), (52, 498, 20), (108, 510, 20), (qt(533) + 6, 533, 4), (qt(494) + 6, 494, 4), (182, 486, 18), (176, 440, 26), (164, 372, 40), (150, 300, 40), (134, 232, 40), (112, 170, 30), (56, 134, 24), (0, 128, 20)])
FRONT_BASE = lambda: sym([(0, 446, 16), (46, 452, 20), (94, 476, 26), (qt(532) + 2, 532, 4), (qt(494) + 2, 494, 4), (166, 484, 20), (156, 430, 30), (160, 380, 26), (150, 322, 34), (128, 272, 26), (94, 228, 24), (0, 214, 30)])
UC, VC = 208.0, 513.0                                                     # middle of the shoulder on the front chart


def shoulder(I, code, o, h, fields=(), holes=(), slots=(), base=2.0, rigid=0.0, prof=None, rough=.36, art=None, tex='grain'):
    """Hard plate over each shoulder, from the back plate to the front; o, fields, holes: outlines around the middle of the shoulder (x to the back, y to the neck)."""
    A = I.A; A.chart('sh', 930, 40) if 'sh' not in A.charts else None; o = np.asarray(o, float); A.shade('sh', [o]); im = A.fill('sh', grown(o, 1.5), code, rough); I.clear(im); getattr(A, tex)(im) if tex else None
    if art: art(A, 'sh', o, holes)
    A.line('sh', inset(thin(ccw(o), 5, 12), 4), 1.0, None, -.5, None, True); A.wear('sh', o, 5, 20); [I.slot('sh', x) for x in slots]; [I.floor('sh', x) for x in holes]
    for s in (1, -1):
        m = lambda q, s=s: ccw((np.asarray(q, float) + [UC, VC]) * [s, 1]); uv = lambda q, s=s: A.uv('sh')(np.asarray(q, float) * [s, 1] - [UC, VC]); hh = lambda q, s=s: h(np.asarray(q, float) * [s, 1] - [UC, VC]) if callable(h) else np.full(len(q), float(h))
        p = I.part('torso', 'front', rigid=rigid, weights=lambda q: shell('torso', WEAR[0]).weights(q, 'front', True)); plate(p, m(o), hh, base, 2.4, [m(x) for x in holes], (), 0, 30, 56, uv, prof, pts=m([(x, y) for x in range(-80, 100, 16) for y in (-8, 5)]), fields=[(m(f), mm, w) for f, mm, w in fields])


def keel(I, chart, side, segs, h0, h1, codes, crease=.35, seed=0, rigid=.8, ridge=5.0, inlay=3, first=True, hmax=44, turn=56):
    """Spine of overlapping segments with a flat, chamfered ridge; segs: half outlines from the top one down, each tucked under the one above; first: the top one stays free for the mark."""
    A = I.A
    for i, half in reversed(list(enumerate(segs))):
        out = sym(half, 3); top, bot = out[:, 1].max(), out[:, 1].min(); f = lambda q, t=top, b=bot: h0 + (h1 - h0) * np.clip((t - q[:, 1]) / (t - b), 0, 1) - np.maximum(np.abs(q[:, 0]) - ridge, 0) * crease; c = codes[i % len(codes)]
        I.plate(chart, side, out, f, c, base=1.0, rigid=rigid, seed=seed + i, wear=12, size=0, lines=[[(x, top + 4), (x, bot - 4)] for x in (ridge, -ridge)], groove=0, hmax=hmax, turn=turn, bevel=2.2)
        w = max(abs(x[0]) for x in half)
        for s in (1, -1): A.field(chart, flip([(ridge + 4, bot + (top - bot) * .72), (w * .74, bot + (top - bot) * .62), (w * .66, bot + (top - bot) * .44), (ridge + 4, bot + (top - bot) * .50)], s), -1.8, 1.0, 'k', .8, [inset(thin(out, 6, 14), 3)], shade=.35)
        if inlay is not None and (i or not first): A.field(chart, [(-ridge + 1.6, bot + (top - bot) * .34), (0, bot + (top - bot) * .28), (ridge - 1.6, bot + (top - bot) * .34), (ridge - 1.6, top - (top - bot) * .22), (-ridge + 1.6, top - (top - bot) * .22)], .7, .7, inlay, .35)


# --------------------------------------------------------------------------------------------------------------------- yaris
def yaris():
    """Race roost guard: a yoke over the shoulder blades, swept blades below it, a louvred lumbar shell, the spine on top."""
    A, I = start('chest_yaris'); I.panel('b', 'back', BACK_BASE(), 5.0, rim=1, hmax=56, turn=54, size=66); I.panel('f', 'front', FRONT_BASE(), 5.6, rim=1, hmax=56, turn=54, size=66)
    # lumbar shell
    lum = sym([(0, 372, 4), (70, 366, 6), (140, 368, 10), (152, 326, 14), (139, 262, 18), (124, 208, 14), (92, 160, 10), (50, 141, 10), (0, 136, 10)]); H = [vent((60, 296 - 34 * k), (123 - 8 * k, 317 - 34 * k), 12, 15, s) for s in (1, -1) for k in range(4)]
    dome = lambda q: 7.0 + 6.0 * (1 - (np.abs(q[:, 0]) / 150) ** 2) - 3 * sstep(180, 138, q[:, 1]) - 6 * sstep(318, 366, q[:, 1] - np.abs(q[:, 0]) * .2); rib = [(flip([(42, 322), (138, 356), (137, 306), (118, 206), (88, 172), (42, 160)], s), 3.6, 4.0) for s in (1, -1)]
    I.plate('b', 'back', lum, dome, 1, base=1.0, holes=H, fields=rib, rigid=.35, seed=6, size=0, hmax=44, turn=46, rough=.34)
    for s in (1, -1): A.dots('b', flip([(0, 130), (160, 130), (160, 240), (0, 240)], s), flip((122, 166), s), flip((64, 194), s), 0, 4.4, 1.0, [lum], H); [A.screw('b', (s * x, y), 3.8) for x, y in ((52, 336), (52, 172))]
    # swept blades in the accent colour, tucked under the yoke
    for s in (1, -1):
        o = side_([(22, 326, 4), (96, 362, 6), (158, 394, 8), (160, 366, 6), (146, 338, 8), (92, 318, 8), (40, 288, 6), (22, 282, 4)], s); I.plate('b', 'back', o, lambda q: 14.5 - 3.5 * sstep(70, 150, np.abs(q[:, 0])), 2, base=1.0, seed=12 + s, size=0, groove=0, bevel=2.8, rough=.4)
        for k in range(4): A.field('b', flip([(104 + 11 * k, 336 + 5 * k), (109 + 11 * k, 338 + 5 * k), (121 + 11 * k, 372 + 6 * k), (114 + 11 * k, 370 + 6 * k)], s), -1.6, 1.0, 'k', .8, [o], shade=.3)
        A.bands('b', flip((30, 292), s), flip((150, 346), s), [(0, 2.2 * s, 0, 1.6 * s)], 3, [o])
    # yoke
    yo = sym([(0, 488, 6), (40, 492, 8), (104, 504, 12), (156, 494, 14), (173, 452, 16), (170, 398, 12), (150, 378, 10), (96, 352, 8), (46, 318, 6), (0, 300, 6)]); H = [vent((60 + 2 * k, 438 - 29 * k), (146 - k, 473 - 29 * k), 13, 18, s) for s in (1, -1) for k in range(3)]
    I.plate('b', 'back', yo, lambda q: 11.0 + 6.5 * (1 - (np.abs(q[:, 0]) / 175) ** 2) - 2.5 * sstep(470, 502, q[:, 1]), 0, base=3.0, holes=H, rigid=.5, seed=3, size=0, hmax=44, turn=44, bevel=2.8, rough=.3, fields=[(flip([(40, 474), (100, 490), (152, 482), (160, 440), (156, 396), (96, 369), (40, 334)], s), 4.2, 4.5) for s in (1, -1)])
    for s in (1, -1):
        A.dots('b', flip([(100, 380), (176, 380), (176, 470), (100, 470)], s), flip((172, 420), s), flip((128, 440), s), 1, 4.6, .95, [yo], H)
        A.bands('b', flip((36, 322), s), flip((176, 394), s), [(0, 17 * s, 0, 30 * s), (20 * s, 2.2 * s, 34 * s, 2.2 * s)], 1, [yo], H); A.bands('b', flip((36, 322), s), flip((176, 394), s), [(17 * s, 2.6 * s, 30 * s, 3.2 * s)], 3, [yo], H)
        A.bands('b', flip((100, 508), s), flip((176, 466), s), [(0, 40 * s, 0, 40 * s)], 1, [yo], H); A.bands('b', flip((100, 508), s), flip((176, 466), s), [(-3 * s, 3 * s, -3 * s, 3 * s)], 2, [yo], H)
        [A.screw('b', (s * x, y), 4.0) for x, y in ((50, 478), (148, 400), (50, 352))]
    keel(I, 'b', 'back', [[(0, 492), (22, 490), (30, 462), (26, 416), (10, 396), (0, 392)], [(0, 420), (25, 420), (29, 380), (22, 340), (8, 324), (0, 321)], [(0, 346), (24, 346), (28, 308), (20, 270), (8, 254), (0, 251)], [(0, 274), (22, 274), (25, 240), (17, 204), (7, 190), (0, 187)], [(0, 208), (19, 208), (21, 180), (13, 154), (6, 146), (0, 145)]], 17.5, 25.0, ['k', 'k', 'k', 0, 0], .42, 40, inlay=3)
    A.mark('b', (0, 462), 11, 2)
    # shoulders
    so = round_poly([(-60, -12, 7), (-32, -21, 8), (34, -23, 8), (66, -15, 8), (63, 9, 8), (34, 18, 8), (-32, 18, 8), (-60, 9, 7)])
    def art(A, c, o, H): A.bands(c, (-70, -24), (90, -6), [(0, 9, 0, 13)], 1, [o]); A.bands(c, (-70, -24), (90, -6), [(9, 2.2, 13, 2.6)], 3, [o]); [A.field(c, [(-26 + 15 * k, -2), (-19 + 15 * k, -2), (-11 + 15 * k, 15), (-18 + 15 * k, 15)], -1.8, 1.0, 'k', .8, [o], shade=.3) for k in range(4)]
    shoulder(I, 0, so, lambda q: 13.5 - 4.0 * (np.abs(q[:, 0] - 2) / 64) ** 2, art=art)
    # front: split breast plates, bridge, belly shell
    be = sym([(0, 330, 6), (60, 326, 8), (142, 344, 12), (144, 314, 14), (122, 276, 14), (88, 238, 14), (0, 224, 14)]); H = [vent((34, 294 - 21 * k), (112 - 12 * k, 306 - 22 * k), 10, 12, s) for s in (1, -1) for k in range(3)]
    I.plate('f', 'front', be, lambda q: 8.0 + 3.5 * (1 - (np.abs(q[:, 0]) / 145) ** 2), 1, base=1.0, slots=H, seed=14, size=0, hmax=44, turn=46, fields=[(flip([(20, 336), (130, 346), (130, 306), (84, 246), (20, 236)], s), 3.0, 3.5) for s in (1, -1)], rough=.34)
    for s in (1, -1):
        o = side_([(9, 438, 6), (46, 450, 10), (100, 472, 10), (138, 470, 12), (150, 430, 14), (152, 384, 12), (138, 344, 10), (86, 324, 8), (9, 312, 6)], s); H = [vent((48, 418 - 28 * k), (125 + k, 441 - 28 * k), 12, 16, s) for k in range(3)]
        I.plate('f', 'front', o, lambda q: 11.5 + 4.0 * (1 - (np.abs(q[:, 0]) / 150) ** 2), 0, base=1.0, holes=H, seed=11 + s, size=0, hmax=44, turn=44, bevel=2.6, rough=.3, fields=[(flip([(28, 433), (98, 460), (136, 454), (140, 362), (84, 338), (28, 328)], s), 3.6, 4.0)])
        A.bands('f', flip((6, 308), s), flip((156, 360), s), [(0, 15 * s, 0, 24 * s)], 1, [o], H); A.bands('f', flip((6, 308), s), flip((156, 360), s), [(15 * s, 2.4 * s, 24 * s, 3 * s)], 3, [o], H); A.bands('f', flip((92, 480), s), flip((156, 440), s), [(0, 40 * s, 0, 40 * s)], 1, [o], H); A.bands('f', flip((92, 480), s), flip((156, 440), s), [(-3 * s, 3 * s, -3 * s, 3 * s)], 2, [o], H); [A.screw('f', (s * x, y), 3.8) for x, y in ((20, 420), (138, 374), (20, 336))]
    keel(I, 'f', 'front', [[(0, 418), (15, 416), (20, 396), (17, 366), (0, 358)], [(0, 372), (16, 372), (18, 350), (14, 326), (0, 318)]], 15, 19.5, ['k'], .35, 60, rigid=.5, ridge=4, first=False)
    straps(I, (270,), 122, w=38, n=11); return A, I


# --------------------------------------------------------------------------------------------------------------------- hafif
def tris(I, chart, zone, pitch, code, grow, mm=1.3, minus=(), ang=0.0, gap=1.5):
    """Flexible armour: triangular pads on a rubber web. grow(centre) = size of each pad, 0 .. 1 (small ones vanish)."""
    A = I.A; zone = np.asarray(zone, float); lo, hi = zone.min(0), zone.max(0); h = pitch * math.sqrt(3) / 2; c0 = (lo + hi) / 2; n = int(np.ptp(zone, axis=0).max() / h) + 2; R = np.array([[math.cos(ang * RAD), -math.sin(ang * RAD)], [math.sin(ang * RAD), math.cos(ang * RAD)]]); P = []
    for j in range(-n, n):
        for i in range(-n, n):
            o = np.array([(i + .5 * (j % 2)) * pitch, j * h]); a, b, c, d = o, o + [pitch, 0], o + [pitch / 2, h], o + [pitch * 1.5, h]
            for t in ((a, b, c), (b, d, c)):
                t = np.array(t) @ R.T + [0, c0[1]]; m = t.mean(0)
                if inside(zone, m[None])[0] and poly_dist(zone, m[None])[0] > pitch * .30 and not any(inside(z, m[None])[0] for z in minus): P.append((m, t))
    out = {}
    for m, t in P:
        g = grow(m)
        if g > .22: q = m + (t - m) * g * (1 - gap * 3.46 / pitch); k = code(m) if callable(code) else code; out.setdefault(k, []).append(ccw(np.concatenate([[a + (b - a) * .10, a + (b - a) * .90] for a, b in zip(q, np.roll(q, -1, 0))])))
    for k, Q in out.items(): im = A.img(chart, Q); A.put(im, k, .5); A.raised(im, mm, 1.6)


def hafif():
    """Slim vest: bonded mesh, contoured foam fields with triangular pads, thin plates on shoulder blades, spine and breast."""
    A, I = start('chest_hafif', rough=0.6)
    bb = sym([(0, 498, 20), (52, 502, 20), (106, 512, 20), (qt(533) + 6, 533, 4), (qt(494) + 6, 494, 4), (170, 484, 24), (158, 420, 40), (150, 340, 50), (138, 260, 50), (112, 180, 40), (62, 138, 24), (0, 126, 30)]); fb = sym([(0, 440, 20), (44, 450, 24), (94, 478, 26), (qt(532) + 2, 532, 4), (qt(494) + 2, 494, 4), (156, 486, 24), (142, 430, 34), (150, 370, 34), (138, 306, 40), (102, 248, 30), (0, 230, 30)])
    I.panel('b', 'back', bb, 4.0, rim=1, code='k', fabric='airmesh'); I.panel('f', 'front', fb, 4.6, rim=1)
    soft = [(6.0, 0.0), (1.6, 2.4), (0.0, 5.5)]
    def pad(chart, side, out, h, seed, fields=(), code='k', **k):
        im = A.fill(chart, grown(out, 1.5), code, .62); A.shade(chart, [out], 6, .5); I.clear(im); A.grain(im, .03); p = I.part('torso', side, rigid=.15); plate(p, out, h, 0.0, size=0, hmax=40, turn=40, uv=A.uv(chart), prof=soft, fields=fields, **k); return p
    # back: one contoured pad, flex channels between its fields
    o = sym([(0, 478, 16), (52, 482, 18), (118, 484, 22), (146, 452, 20), (142, 392, 30), (132, 312, 40), (120, 240, 40), (92, 172, 26), (44, 148, 20), (0, 144, 20)])
    F = [[(24, 470), (110, 476), (138, 448), (134, 398), (24, 352)], [(24, 342), (133, 388), (124, 308), (24, 262)], [(24, 252), (122, 297), (110, 232), (24, 186)], [(24, 176), (106, 217), (86, 178), (48, 156), (24, 154)]]; fl = [flip(f, s) for s in (1, -1) for f in F]
    pad('b', 'back', o, 7.0, 1, [(f, 4.4, 5.0) for f in fl], pts=[(0, y) for y in range(170, 470, 50)])
    for f in fl: tris(I, 'b', inset(ccw(f), 2.0), 17.0, lambda c: 2 if abs((c[1] - 300) - abs(c[0]) * .42 - 20) < 12 else 0, lambda c: 1.0 - .55 * sstep(300, 150, c[1] - abs(c[0]) * .42) - .15 * sstep(90, 140, abs(c[0])), minus=[side_([(32, 474, 2), (110, 482, 2), (140, 448, 2), (136, 408, 2), (32, 368, 2)], 1), side_([(32, 474, 2), (110, 482, 2), (140, 448, 2), (136, 408, 2), (32, 368, 2)], -1)])
    for s in (1, -1): A.bands('b', flip((24, 347), s), flip((140, 395.5), s), [(-1.4 * s, 2.8 * s, -1.4 * s, 2.8 * s)], 3, [o])
    # hard parts: shoulder blades and a slim spine rail
    for s in (1, -1):
        q = side_([(30, 468, 6), (106, 476, 10), (136, 448, 10), (132, 412, 8), (84, 394, 8), (30, 370, 6)], s); H = [vent((46, 436 - 21 * j), (114, 457 - 21 * j), 9, 12, s) for j in range(2)]; I.plate('b', 'back', q, lambda x: 15.5 - 3 * sstep(60, 130, np.abs(x[:, 0])), 0, base=4.0, holes=H, seed=3 + s, rigid=.4, size=0, groove=4, bevel=2.4, hmax=40, turn=44, rough=.34); A.bands('b', flip((28, 367), s), flip((136, 412), s), [(0, 14 * s, 0, 18 * s)], 1, [q], H); A.bands('b', flip((28, 367), s), flip((136, 412), s), [(14 * s, 2 * s, 18 * s, 2.4 * s)], 2, [q], H)
    keel(I, 'b', 'back', [[(0, 470), (12, 468), (17, 440), (14, 396), (6, 382), (0, 380)], [(0, 398), (14, 398), (17, 360), (13, 310), (6, 298), (0, 296)], [(0, 314), (13, 314), (16, 280), (12, 230), (5, 218), (0, 216)], [(0, 234), (12, 234), (14, 206), (9, 168), (4, 160), (0, 159)]], 13.0, 17.5, ['k', 'k', 0, 0], .32, 70, ridge=3.4, inlay=3); A.mark('b', (0, 446), 8, 2, .4)
    so = round_poly([(-50, -10, 6), (-26, -17, 7), (34, -18, 7), (60, -10, 6), (56, 7, 6), (28, 13, 7), (-26, 13, 7), (-50, 6, 6)])
    def art(A, c, o, H): A.bands(c, (-60, -19), (70, -12), [(0, 7, 0, 11)], 1, [o]); A.bands(c, (-60, -19), (70, -12), [(7, 2, 11, 2.2)], 2, [o]); [A.field(c, [(-26 + 13 * k, -1), (-20 + 13 * k, -1), (-14 + 13 * k, 9), (-20 + 13 * k, 9)], -1.5, 1.0, 'k', .8, [o], shade=.3) for k in range(4)]
    shoulder(I, 0, so, lambda q: 12.0 - 4.0 * (np.abs(q[:, 0] - 4) / 56) ** 2, art=art)
    # front: breast pads, belly pad, zip between them
    fo = sym([(0, 424, 8), (50, 438, 14), (104, 456, 18), (128, 424, 20), (130, 370, 24), (118, 304, 20), (84, 262, 18), (0, 248, 16)]); F = [[(10, 420), (50, 432), (102, 448), (121, 420), (122, 376), (10, 346)], [(10, 336), (121, 366), (112, 308), (92, 284), (10, 262)]]; fl = [flip(f, s) for s in (1, -1) for f in F]; pad('f', 'front', fo, 6.6, 2, [(f, 4.0, 5.0) for f in fl])
    for f in fl: tris(I, 'f', inset(ccw(f), 2.0), 17.0, lambda c: 0, lambda c: 1.0 - .62 * sstep(350, 270, c[1] - abs(c[0]) * .27))
    for s in (1, -1): A.bands('f', flip((10, 341), s), flip((128, 372), s), [(-1.4 * s, 2.8 * s, -1.4 * s, 2.8 * s)], 3, [fo])
    A.line('f', [(0, 436), (0, 252)], 9, 'k', 0.3, 0.7); [A.line('f', [(-2.2, y), (2.2, y)], 1.6, 'm', 0.5, 0.35) for y in np.arange(256, 432, 3.6)]
    z = I.part('torso', 'front', 'BLACK', rigid=1.0); plate(z, round_poly([(-4, 392), (4, 392), (5, 420), (-5, 420)], 2), 10.5, 4.0, 1.0, size=0, uv=black('metal'), turn=60, hmax=40); A.mark('f', (88, 420), 9, 3, .5)
    straps(I, (300, 262), 100, 22, 8.5, 4.0, ub=84); return A, I


# --------------------------------------------------------------------------------------------------------------------- retro
def retro():
    """White nineties motocross plastic. Colour 0 = the plastic (bodygear.js feeds it with old ivory), 1 = main colour, 2 = second, 3 = accent."""
    A, I = start('chest_retro', rough=0.3); lip = [(3.6, 0.0), (1.0, 1.0), (0.0, 3.4)]
    bo = [(0, 470, 14), (60, 478, 20), (128, 492, 22), (160, 470, 24), (164, 412, 30), (150, 330, 50), (130, 256, 50), (100, 190, 34), (52, 158, 24), (0, 152, 20)]; fo = [(0, 436, 12), (50, 446, 18), (100, 474, 18), (138, 474, 18), (152, 424, 28), (154, 366, 26), (138, 304, 30), (104, 248, 28), (60, 222, 20), (0, 214, 20)]
    I.panel('b', 'back', grown(sym(bo), 6), 5.0, rim='k', fabric='knit', bind=0, prof=[(3, 0), (0, 3.4)], hmax=60, turn=56, size=62); I.panel('f', 'front', grown(sym(fo), 6), 5.0, rim='k', fabric='knit', bind=0, prof=[(3, 0), (0, 3.4)], hmax=60, turn=56, size=62)
    # back shield: smooth dome, tall raised centre, five drawn louvres on each side
    ce = [(0, 454, 10), (36, 452, 14), (46, 420, 20), (40, 330, 40), (30, 222, 14), (20, 196, 10), (0, 192, 10)]; cen = thin(sym(ce), 90, 34); lv = [side_([(62 - 2 * k, 432 - 40 * k, 5), (138 - 7 * k, 452 - 40 * k, 5), (136 - 7 * k, 440 - 40 * k, 5), (62 - 2 * k, 421 - 40 * k, 5)], s) for s in (1, -1) for k in range(4)]
    dome = lambda w, hi, lo: lambda q: lo + (hi - lo) * np.sqrt(np.clip(1 - (np.abs(q[:, 0]) / w) ** 2, 0, 1)); o = sym(bo)
    shell_(I, 'b', 'back', o, dome(172, 15, 7), lv, [(cen, 6.5, 7.0)], lip, 23); inv = [sym(ce)]
    for k, (d, w, c) in enumerate(((-3, 18, 1), (19, 9, 1), (32, 4, 2))): 
        for s in (1, -1): A.bands('b', flip((20, 196 + 0), s), flip((170, 300), s), [((d - 8) * s, w * s, (d - 8) * 1.25 * s, w * 1.35 * s)], c, [o], [*lv, *inv], rough=.28)
    for k, (y, w, c) in enumerate(((400, 20, 1), (372, 10, 1), (356, 4, 2))): 
        for s in (1, -1): A.bands('b', flip((0, y - 26), s), flip((60, y + 6), s), [(0, w * s, 0, w * s)], c, inv, rough=.28)
    A.line('b', thin(sym(ce), 5, 12), 2.0, None, -.8, None, True, 1.5); A.mark('b', (0, 300), 17, 1, .5); [A.line('b', [(-26 + k, 236 - 12 * k), (0, 226 - 12 * k), (26 - k, 236 - 12 * k)], 2.4, None, -1.0, None, soft=1.2) for k in range(3)]
    for s in (1, -1): [rivet(A, 'b', (s * x, y)) for x, y in ((128, 474), (148, 372), (100, 208), (52, 176))]
    # front shield, the same family
    ce = [(0, 418, 10), (34, 422, 14), (44, 392, 20), (38, 316, 30), (26, 250, 12), (0, 242, 10)]; cen = thin(sym(ce), 90, 34); lv = [side_([(58 - k, 414 - 34 * k, 5), (128 - 5 * k, 434 - 34 * k, 5), (127 - 5 * k, 423 - 34 * k, 5), (58 - k, 404 - 34 * k, 5)], s) for s in (1, -1) for k in range(4)]; o = sym(fo); inv = [sym(ce)]
    shell_(I, 'f', 'front', o, dome(162, 14, 8), lv[:3] + lv[4:7], [(cen, 5.5, 6.5)], lip, 21); [I.slot('f', x) for x in lv[3:4] + lv[7:]]
    for d, w, c in ((0, 16, 1), (20, 8, 1), (32, 4, 2)):
        for s in (1, -1): A.bands('f', flip((14, 226), s), flip((160, 312), s), [((d - 6) * s, w * s, (d - 6) * 1.2 * s, w * 1.3 * s)], c, [o], [*lv, *inv], rough=.28)
    for y, w, c in ((372, 18, 1), (347, 9, 1), (333, 4, 2)):
        for s in (1, -1): A.bands('f', flip((0, y - 24), s), flip((60, y + 6), s), [(0, w * s, 0, w * s)], c, inv, rough=.28)
    A.line('f', thin(sym(ce), 5, 12), 2.0, None, -.8, None, True, 1.5); A.mark('f', (0, 288), 13, 1, .5)
    for s in (1, -1): [rivet(A, 'f', (s * x, y)) for x, y in ((120, 460), (138, 350), (78, 240))]
    # rounded plates over the shoulders, webbing below them, big round arm shields
    for s in (1, -1): I.web('front', flip([(112, 455), (128, 484), (176, 502)], s), 24, [6, 5, 3], 5); I.web('back', flip([(112, 460), (134, 484), (qt(520) - 32, 505), (qt(514) + 12, 514), (2 * qt(508) - 178, 506)], s), 24, [6, 6, 3.4, 3.4, 3.0], 10)
    so = round_poly([(-62, -12, 10), (-32, -20, 14), (32, -22, 14), (66, -14, 12), (64, 7, 12), (32, 17, 14), (-32, 17, 14), (-62, 8, 10)]); shoulder(I, 0, so, lambda q: 13.5 - 4.0 * (np.abs(q[:, 0] - 2) / 64) ** 2, prof=lip, rough=.28, tex=None, art=lambda A, c, o, H: [A.bands(c, (x - 6, -26), (x + 8, 24), [(0, w, 0, w)], k, [o], rough=.28) for x, w, k in ((-4, 13, 1), (15, 6, 1), (26, 3, 2))])
    cap = round_poly([(-66, 38, 26), (-34, 74, 30), (34, 74, 30), (66, 38, 26), (70, -10, 30), (50, -62, 26), (0, -78, 30), (-50, -62, 26), (-70, -10, 30)]); inn = thin(round_poly([(-40, 34, 20), (40, 34, 20), (42, -8, 20), (0, -52, 16), (-42, -8, 20)]), 60, 40)
    def art2(A, o): [A.bands('cup', a, b, [(0, w, 0, w)], c, [o], rough=.28) for y, w, c in ((-12, 15, 1), (-32, 7, 1), (-43, 3.5, 2)) for a, b in (((-90, y), (0, y - 34)), ((0, y - 34), (90, y)))]; A.line('cup', thin(inn, 5, 12), 2.0, None, -.7, None, True, 1.5); [rivet(A, 'cup', (x, 40)) for x in (-50, 50)]
    lames(I, [(cap, 268, lambda q: 20.0 - 13.0 * (q[:, 0] / 72) ** 2 - 8.0 * sstep(20, 80, np.abs(q[:, 1])), 0, [(inn, 4.0, 5.0)], [], arm_w)], 94, art2, lip, .28, None, 190)
    straps(I, (306, 258), 126, 25, 9.0, 3.0, ub=80); return A, I


def rivet(A, chart, c, r=5.0):
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False); o = np.stack([np.cos(a), np.sin(a)], 1); c = np.asarray(c, float); A.lift(A.img(chart, [c + o * r * 1.3]), -1.0, .8); A.lift(A.fill(chart, c + o * r, 'k', .35), 2.0, 1.4)


def lames(I, L, uc, art, prof, rough, tex, vband, pad=True):
    """Shoulder shields on both arms. L: [(outline, height on the arm, h(local point), colour, fields, vents, weights)] from top to bottom; art paints their common chart."""
    A = I.A; A.chart('cup', 930, 172); A.chart('pad', 890, 420, .5); A.fill('pad', [(-110, -130), (110, -130), (110, 110), (-110, 110)], 'k', .85); v0 = L[0][1]
    for o, v, h, code, fields, H, wt in L[::-1]: g = np.asarray(o) + [0, v - v0]; A.shade('cup', [g]); im = A.fill('cup', grown(g, 1.5), code, rough); I.clear(im); getattr(A, tex)(im) if tex else None; A.line('cup', inset(thin(ccw(g), 5, 12), 5), 1.1, None, -.55, None, True); A.wear('cup', g, 60, 30); [I.floor('cup', np.asarray(x) + [0, v - v0]) for x in H]
    art(A, np.asarray(L[0][0]))
    for sd, s in (('R', 1), ('L', -1)):
        c = lambda v: np.array([uc * s, v]); uv = lambda q: A.uv('cup')((np.asarray(q, float) - c(v0)) * [s, 1])
        for o, v, h, code, fields, H, wt in L:
            m = lambda q, v=v: ccw(np.asarray(q, float) * [s, 1] + c(v)); p = I.part('arm' + sd, 'front', weights=wt(sd)); plate(p, m(o), lambda q, v=v, h=h: h((np.asarray(q, float) - c(v)) * [s, 1]), 2.0, 2.4, [m(x) for x in H], (), 46 if fields else 0, 44, 52, uv, prof, fields=[(m(f), mm, w) for f, mm, w in fields])
        if pad: o, v = L[0][:2]; b = I.part('arm' + sd, 'front', weights=L[0][6](sd)); plate(b, ccw(inset(thin(ccw(np.asarray(o)), 40, 60), -2.5) * [s, 1] + c(v)), 4.0, -7.0, size=0, hmax=60, turn=76, uv=lambda q: A.uv('pad')((np.asarray(q) - c(v))), prof=[(3, 0), (0, 2.5)])
        a = I.part('arm' + sd, 'ang', 'BLACK', weights='upperArm' + sd); band(a, vband, (uc - 14) * s, 22, n=6)


def shell_(I, chart, side, out, h, holes, fields, prof, seed):
    """Glossy vacuum-formed shell with drawn lips."""
    A = I.A; A.shade(chart, [out], 5, .5); im = A.fill(chart, grown(out, 1.4), 0, 0.28); I.clear(im); A.grain(im, 0.02, 3.0); q = thin(ccw(out), 5, 12); A.line(chart, inset(q, 8), 2.4, None, -0.7, None, True, 1.4); A.wear(chart, grown(out, 1.4), seed, 90)
    for x in holes: A.line(chart, inset(thin(ccw(x), 4, 15), -2.6), 2.4, None, 0.7, None, True, 1.4); I.floor(chart, x)
    p = I.part('torso', side, rigid=0.35); plate(p, out, h, 1.0, holes=holes, size=60, hmax=36, turn=30, uv=A.uv(chart), prof=prof, hole_prof=[(2.2, 0.0), (0.0, 2.4)], fields=fields); return p


# ---------------------------------------------------------------------------------------------------------------------- zirh
def zirh():
    """Full armour: lames that lap over each other like a lobster's tail, segmented spine, three-part shoulder cups."""
    A, I = start('chest_zirh'); I.panel('b', 'back', BACK_BASE(), 5.0, rim='k', fabric='airmesh', hmax=72, turn=62, size=0, prof=[(1.8, 0)], extra=[(62, 436), (110, 452), (66, 466), (0, 440), (90, 408)]); I.panel('f', 'front', FRONT_BASE(), 5.6, rim='k', hmax=72, turn=62, size=0, prof=[(1.8, 0)], extra=[(60, 405), (112, 418), (0, 380), (66, 436), (100, 380)]); cut = dict(bevel=3.0, turn=64, hmax=58, size=0, base=1.0)
    T = [([(14, 486, 4), (62, 490, 5), (110, 502, 6), (160, 484, 8), (174, 440, 8), (160, 398, 6), (92, 380, 6), (14, 400, 4)], 0), ([(14, 410, 4), (90, 390, 6), (164, 408, 6), (163, 352, 8), (146, 324, 6), (84, 308, 6), (14, 330, 4)], 0), ([(14, 340, 4), (84, 318, 6), (152, 336, 6), (150, 288, 8), (134, 258, 6), (76, 240, 6), (14, 262, 4)], 1), ([(14, 272, 4), (76, 250, 6), (140, 268, 6), (136, 226, 8), (118, 194, 6), (66, 174, 6), (14, 196, 4)], 1), ([(14, 206, 4), (66, 184, 6), (122, 204, 6), (104, 164, 8), (56, 138, 6), (14, 140, 4)], 1)]
    for k, (o, c) in reversed(list(enumerate(T))):                                       # the two upper lames are split, the lower ones run through under the spine
        y0 = o[0][1]; w = o[2][0] if k else 150; both = [side_(o, 1), side_(o, -1)] if k < 2 else [sym([(0, o[0][1] - 2), *o[1:-1], (0, o[-1][1] - 2)], 4)] * 2
        cuts = [[vent((50, 452), (146, 474), 12, 17, s), vent((50, 426), (150, 446), 12, 16, s)] if k == 0 else [vent((54, y0 - 46), (w - 16 - k, y0 - 32), 11 - k, 15 - k, s)] if k < 4 else [] for s in (1, -1)]
        for j, s in enumerate((1, -1)):
            q, vents = both[j], cuts[j]; f = [(flip([(34, 474), (106, 488), (150, 476), (162, 440), (152, 408), (92, 392), (34, 408)], s), 4.0, 4.0)] if k == 0 else []; f2 = [flip([(34, y0 - 20), (w * .56, y0 - 34), (w + 2, y0 - 12), (w - 2, y0 - 60), (w - 20, y0 - 78), (w * .54, y0 - 90), (34, y0 - 70)], s)] if 0 < k < 4 else []
            if k < 2 or j == 0: I.plate('b', 'back', q, lambda x, y=y0: 8.5 + 6.5 * np.clip((y - x[:, 1]) / 84, 0, 1) - 2.5 * sstep(90, 165, np.abs(x[:, 0])), c, seed=31 + k * 2 + s, rigid=.6, groove=0, rough=.3 if k < 2 else .36, holes=vents if k == 0 else (), fields=f, **cut)
            [A.field('b', x, 3.4, 4.0, clip=[q]) for x in f2]; [I.slot('b', x, deep=3.6) for x in vents if k]
            e0, e1, e2 = np.array(o[-1][:2]), np.array(o[-2][:2]), np.array(o[-3][:2])                              # lower edge: keyline and colour tip
            for a, b in ((e0, e1), (e1, e2)): A.bands('b', flip(a, s), flip(b, s), [(3.4 * s, 2.6 * s, 3.4 * s, 2.6 * s)], 3 if k < 2 else 2, [q], vents)
            if k == 0: A.bands('b', flip((104, 508), s), flip((178, 462), s), [(0, 44 * s, 0, 44 * s)], 1, [q], vents); A.bands('b', flip((104, 508), s), flip((178, 462), s), [(-3.2 * s, 3.2 * s, -3.2 * s, 3.2 * s)], 2, [q], vents)
            if k in (1, 2): A.dots('b', flip([(90, y0 - 110), (176, y0 - 110), (176, y0 + 10), (90, y0 + 10)], s), flip((166, y0 - 40), s), flip((116, y0 - 50), s), 1 if k == 1 else 0, 4.6, .95, [q], vents)
            if k == 4: A.bands('b', flip((30, 146), s), flip((108, 186), s), [((9 + 11 * j) * s, 5 * s, (9 + 11 * j) * s, 5 * s) for j in range(2)], 0, [q])
            if k < 4: A.screw('b', (s * 30, y0 - 22 - 6 * (k == 0)), 3.8)
    sg = [(0, 32), (15, 32), (22, 18), (33, 8), (32, -10), (18, -26), (9, -33), (0, -34)]
    keel(I, 'b', 'back', [[(0, 494), (18, 492), (26, 476), (36, 462), (33, 440), (18, 424), (8, 417), (0, 416)]] + [[(x, y + v) for x, y in sg] for v in (398, 350, 302, 254, 206)] + [[(0, 186), (14, 186), (20, 172), (27, 162), (24, 146), (12, 132), (0, 128)]], 16, 25.5, ['k', 0], .40, 40, inlay=3, hmax=60, turn=70)
    A.mark('b', (0, 464), 10, 2)
    so = round_poly([(-62, -13, 5), (-32, -21, 5), (36, -22, 5), (67, -12, 5), (62, 8, 5), (34, 18, 5), (-32, 18, 5), (-62, 8, 5)])
    def art(A, c, o, H): A.bands(c, (-60, -22), (90, -10), [(0, 9, 0, 14)], 1, [o]); A.bands(c, (-60, -22), (90, -10), [(9, 2.4, 14, 2.6)], 3, [o]); [A.field(c, [(-14 + 16 * k, 0), (-6 + 16 * k, 0), (2 + 16 * k, 14), (-6 + 16 * k, 14)], -1.8, 1.0, 'k', .8, [o], shade=.3) for k in range(4)]
    shoulder(I, 0, so, lambda q: 13.5 - 4.0 * (np.abs(q[:, 0] - 2) / 64) ** 2, art=art)
    # front
    for k in (2, 1, 0):
        for s in (1, -1):
            if k == 0: o = [(9, 440, 4), (52, 454, 6), (104, 474, 8), (140, 468, 8), (154, 426, 8), (152, 378, 8), (128, 344, 6), (80, 332, 6), (9, 346, 4)]; vents = [vent((50, 424 - 28 * j), (130, 442 - 28 * j), 12, 16, s) for j in range(2)]; f = []; f2 = [flip([(26, 432), (100, 460), (136, 454), (142, 382), (122, 356), (80, 346), (26, 356)], s)]
            else: y = 356 - 56 * (k - 1); w = 148 - 16 * (k - 1); o = [(9, y, 4), (80, y - 14, 6), (w, y + 2, 6), (w - 6, y - 36, 8), (w - 30, y - 66, 8), (70, y - 78, 6), (9, y - 66, 4)]; vents = []; f = []; f2 = [flip([(24, y - 18), (78, y - 28), (w - 10, y - 16), (w - 18, y - 38), (w - 38, y - 56), (70, y - 66), (24, y - 56)], s)]
            q = side_(o, s) if k == 0 else sym([(0, o[0][1] - 1), *o[1:-1], (0, o[-1][1] - 2)], 4)
            if k == 0 or s > 0: I.plate('f', 'front', q, lambda x, y=o[0][1]: 9.0 + 5.0 * np.clip((y - x[:, 1]) / 80, 0, 1) - 2.0 * sstep(90, 150, np.abs(x[:, 0])), 0 if k == 0 else 1, seed=51 + s + k, groove=0, holes=vents, fields=f, rough=.3 if k == 0 else .36, **cut)
            [A.field('f', x, 3.4, 4.0, clip=[q], minus=vents) for x in f2]
            for a, b in ((o[-1], o[-2]), (o[-2], o[-3])): A.bands('f', flip(a[:2], s), flip(b[:2], s), [(3.2 * s, 2.4 * s, 3.2 * s, 2.4 * s)], 3 if k == 0 else 2, [q], vents)
            if k == 0: A.bands('f', flip((92, 480), s), flip((160, 436), s), [(0, 40 * s, 0, 40 * s)], 1, [q], vents); A.bands('f', flip((92, 480), s), flip((160, 436), s), [(-3 * s, 3 * s, -3 * s, 3 * s)], 2, [q], vents); I.slot('f', vent((50, 368), (124, 384), 9, 12, s)); A.screw('f', (s * 38, 442), 3.8); A.screw('f', (s * 140, 392), 3.8)
            else: [I.slot('f', vent((50 + 26 * j, y - 48 + 1.5 * j), (62 + 26 * j, y - 30 + 1.5 * j), 7, 7, s)) for j in range(3)]
    keel(I, 'f', 'front', [[(0, 436), (12, 434), (20, 404), (24, 366), (12, 334), (0, 328)], [(0, 344), (12, 344), (21, 306), (17, 262), (7, 240), (0, 238)]], 15, 21, ['k', 0], .38, 60, rigid=.5, ridge=4, first=False)
    straps(I, (268,), 120, w=40, n=6, m=8)
    # shoulder cups: dome and two lames, one design for right and left
    dome = round_poly([(-58, 44, 10), (-30, 70, 12), (30, 70, 12), (58, 44, 10), (74, -4, 12), (64, -40, 8), (0, -56, 6), (-64, -40, 8), (-74, -4, 12)]); la = round_poly([(-64, 26, 6), (64, 26, 6), (66, -10, 6), (52, -32, 6), (0, -48, 4), (-52, -32, 6), (-66, -10, 6)])
    fd = [([(0, 58), (26, 56), (44, 36), (54, 0), (48, -26), (0, -40), (-48, -26), (-54, 0), (-44, 36), (-26, 56)], 4.0, 4.5)]; hv = [ccw(vent((20, 30), (34, -16), 9, 14, s)) for s in (1, -1)]
    def art3(A, o):
        for v, c, c2, y in ((-84, 2, None, -48), (-42, 2, None, -48), (0, 3, 1, -56)):
            for a, b in (((-78, y + 18 + v), (0, y + v)), ((0, y + v), (78, y + 18 + v))): g = [(0, -140 + v), (-100, -140 + v), (-100, 100), (100, 100), (100, -140 + v)]; zone = [np.asarray(o)] if v == 0 else [np.asarray(la) + [0, v]]; block = [np.asarray(o)] + ([np.asarray(la) + [0, -42]] if v == -84 else []) if v else (); A.bands('cup', a, b, [(4, 2.6, 4, 2.6)], c, zone, block)
        for s in (1, -1): A.bands('cup', flip((24, 80), s), flip((84, 16), s), [(0, 50 * s, 0, 50 * s)], 1, [o]); A.bands('cup', flip((24, 80), s), flip((84, 16), s), [(-3 * s, 3 * s, -3 * s, 3 * s)], 2, [o]); A.screw('cup', (s * 62, -26), 3.8)
        A.mark('cup', (0, 4), 12, 3)
    lames(I, [(dome, 284, lambda q: 23.0 - 14.0 * (q[:, 0] / 74) ** 2 - 9.0 * sstep(20, 70, q[:, 1]), 0, fd, hv, arm_w), (la, 242, lambda q: 15.5 - 8.5 * (q[:, 0] / 70) ** 2, 1, [], [], arm_w), (la, 200, lambda q: 11.0 - 5.5 * (q[:, 0] / 70) ** 2, 0, [], [], lambda sd: 'upperArm' + sd)], 94, art3, None, .32, 'grain', 178)
    return A, I


def arm_w(sd):
    def f(q): W = np.zeros((len(q), len(BONES))); W[:, BI['upperArm' + sd]] = 0.8; W[:, BI['clav' + sd]] = 0.2; return W
    return f


def band(p, v, a0, w, h=-2.0, t=1.6, n=10, gap=34):
    """Webbing around a limb, open under the plate that sits at angle a0."""
    a = np.linspace(a0 + gap, a0 + 360 - gap, n + 1); m = n + 1; s = np.linspace(0, 1, m) * 330
    for g, (d1, h1, v1, d2, h2, v2) in enumerate(((-w / 2, h + t, 19.2, w / 2, h + t, .8), (w / 2, h + t, 1.6, w / 2 - .3, h - 2, .8), (-w / 2 + .3, h - 2, 19.2, -w / 2, h + t, 18.4))): p.add(np.r_[np.c_[a, np.full(m, v + d1)], np.c_[a, np.full(m, v + d2)]], np.r_[np.full(m, h1), np.full(m, h2)], np.vstack([bk('web', s, np.full(m, v1)), bk('web', s, np.full(m, v2))]), [f for i in range(n) for f in ((i, i + 1, m + i), (i + 1, m + i + 1, m + i))], g)
    return p


ALL = dict(chest_hafif=hafif, chest_yaris=yaris, chest_zirh=zirh, chest_retro=retro)
