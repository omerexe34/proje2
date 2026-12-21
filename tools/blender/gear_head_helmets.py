"""The six helmets. Every function returns a finished Helm (mesh with vertex AO + paint atlas). Millimetres, game axes."""
from gear_head_base import *


def mix_q(*parts):
    """Collects (domain points, radius) corner lists into one list for round_poly."""
    out = []
    for q, r in parts:
        for i, p in enumerate(np.atleast_2d(q)): out.append((p[0], p[1], r if np.isscalar(r) else r[i]))
    return out


def poly_section(z, u, pts, k):
    """Distance to an open, convex, symmetric polygon section given by corner points (z, u) from the centre outwards; k = edge rounding."""
    d = None
    for (z0, u0), (z1, u1) in zip(pts[:-1], pts[1:]):
        n = np.stack([u0 - u1, z1 - z0]); l = np.hypot(*n); n = n / l; e = n[0] * (z - z0) + n[1] * (u - u0); d = e if d is None else smax(d, e, k)
    return d


# ================================================================================================================== yaris
def yaris(quick=False):
    """World-Cup downhill race helmet: angular shell with raised spine and tail spoiler, long peak, meshed mouth vent."""
    def yc(x): return -86 + 0.17 * (190 - x)               # height of the character line around the chin bar

    def F(p):
        x, y, z = p[..., 0], p[..., 1], np.abs(p[..., 2])
        dome = sell(p, (-12, 12, 0), (147, 126, 133), (2.2, 2.2, 2.15))
        nape = sell(p, (-42, -38, 0), (110, 82, 111), 2.5)
        w = se2(x - 20, z, 170, 112, 1.8); u = y - yc(x)
        chin = smax(0.93 * w + 0.37 * u, 0.85 * w - 0.53 * u, 9.0)
        chin = smax(smax(chin, -y - 133 + 0.03 * x, 26), y + 36 + 0.14 * (x - 100), 45)
        return smin(smin(dome, nape, 50), chin, 44)
    h = Helm('helmet_yaris', F, rough=0.30); B, R, m = h.B, h.R, h.m
    # ---- panels: channels beside the spine, shoulder gills, tail spoiler, nape
    R.add(B.top(round_poly([(118, 15, 5), (60, 17, 60), (-20, 19, 80), (-92, 18, 8), (-104, 40, 10), (-60, 62, 50), (30, 66, 90), (92, 60, 16)])), 5.0, 2.6, hmax=20, turn=34)
    R.add(B.side(round_poly([(33, 48, 4), (-20, 60, 70), (-84, 64, 40), (-136, 53, 8), (-147, 31, 8), (-100, 31, 60), (-20, 34, 60), (18, 38, 8)])), 3.6, 2.4, hmax=20, turn=34)
    lip = B.polar(round_poly([(155, 118), (155, 90, 0), (151, 76, 8), (142, 63, 5), (124, 60, 10), (104, 74, 20), (98, 90, 0), (98, 118)]))
    R.add(lip, lambda X: -11.5 * sstep(-40, -146, X[:, 0]) * sstep(100, 60, np.abs(X[:, 2])), 2.4, hmax=13, turn=30)
    R.add(B.rear(round_poly([(10, -36, 5), (58, -32, 8), (76, -50, 7), (58, -76, 8), (10, -73, 5)])), 3.4, 2.4, hmax=20, turn=34)
    # ---- edges
    port = B.cyl(round_poly([(0, 57), (70, 54, 90), (146, 40, 20), (153, -8, 40), (141, -42, 22), (70, -55, 90), (0, -63)], closed=False))
    bottom = B.cut(lambda x, z: interp(x, [-150, -100, -60, -20, 20, 70, 175], [-90, -93, -101, -115, -126, -129, -121]))
    op = Outline(R, port, False, into=(-20, 20), hmax=16, turn=17); ob = Outline(R, bottom, False, into=(0, 20), hmax=20, turn=24)
    # ---- vents
    V = h.vent
    V(B.top(round_poly([(64, 29, 4), (24, 31, 4), (17, 52, 5), (57, 51, 5)])))
    V(B.top(round_poly([(5, 32, 4), (-40, 32, 4), (-47, 51, 5), (-2, 54, 5)])))
    V(B.side(round_poly([(-88, 57, 3), (-107, 55, 3), (-113, 38, 3), (-94, 38.5, 3)]))); V(B.side(round_poly([(-58, 57.5, 3), (-77, 57.5, 3), (-83, 39, 3), (-64, 39.5, 3)])))
    V(B.rear(round_poly([(12, 33, 3), (12, 52, 3), (44, 53, 4), (52, 38, 4)])), depth=16)                                         # exhaust under the spoiler
    V(B.rear(round_poly([(18, -45, 4), (52, -42, 5), (61, -52, 4), (50, -66, 5), (18, -64, 4)])), depth=12)
    V(B.front(round_poly([(0, -70), (33, -69, 5), (42, -82, 5), (31, -104, 6), (0, -107)], closed=False)), closed=False, into=(20, -40), depth=15, hmax=14, turn=45, draft=3.5, fine=True)
    for x in (137, 103): V(B.side(round_poly([(x + 14, -87 - (x - 103) * .03, 3.5), (x - 13, -82, 3.5), (x - 20, -96, 3.5), (x + 6, -100, 3.5)])))
    wch = lambda p: se2(p[:, 0] - 20, p[:, 2], 170, 112, 1.8); u = lambda p: p[:, 1] - yc(p[:, 0])
    h.lines += crease_lines(B, lambda p: 0.08 * wch(p) + 0.90 * u(p), lambda p: (p[:, 0] > 40) & (np.abs(0.93 * wch(p) + 0.37 * u(p)) < 6), 9.0, hmax=18)
    # ---- lettering on the cheek
    c = B.side([(4, -62)]); X0, n0 = B.P(c)[0], B.N(c)[0]; L = B.local(c, -4)
    h.patch('txt', L(round_poly([(-40, -17), (40, -17), (40, 17), (-40, 17)], 0)), (X0, (1, -.07, 0), (.07, 1, 0)), (540, 840, 3.3))
    h.close_shell(ob, op, size=30)
    print('  shell', h.shell_tris, 'half', len(m.F))
    # ---- trims and lining
    bead(h.mi, op, RUBBER); bead(h.mi, ob, RUBBER_LOW)
    def F_in(p):
        head = smin(sell(p, (-8, -2, 0), (110, 121, 91), 2.15), capsule(p, (-12, -50, 0), (-30, -260, 0), 84), 30)
        return smin(head, sell(p, (72, -84, 0), (92, 58, 84), 2.2), 26)
    In = h.lining(F_in, ob, op, size=46)
    pad(h.mi, In, h.S.side(spline([(60, -36), (68, -62), (34, -92), (-30, -88), (-42, -52), (0, -22), (36, -22)], True)), 11, 14, hmax=22, turn=30, size=30)
    print('  inside', len(h.mi.F))
    # ---- peak: faceted roof whose section flattens towards the tip
    XS = [28, 60, 100, 150, 216]
    ZU = [([0] * 5, [92, 95.5, 99, 102, 101]), ([44, 43, 40, 36, 32], [84, 88, 93, 98, 98.5]), ([88, 84, 77, 68, 58], [64, 67, 74, 82, 88]), ([118, 114, 108, 98, 84], [18, 22, 26, 36, 58]), ([124, 121, 116, 106, 92], [-30, -30, -30, -20, 10])]
    zu = lambda x: [(interp(x, XS, z), interp(x, XS, u)) for z, u in ZU]

    ca, sa = math.cos(-6 * RAD), math.sin(-6 * RAD)        # the whole peak is tilted up by 6 degrees around the side bolts

    def Fp(p):
        dx, dy = p[..., 0] - 46, p[..., 1] - 63; x, u, z = 46 + dx * ca - dy * sa, 23 + dx * sa + dy * ca, np.abs(p[..., 2]); c = zu(x)
        d = poly_section(z, u, c, 2.2); n = np.stack([c[0][1] - c[1][1], c[1][0]]); n = n / np.hypot(*n)
        return smax(d, n[0] * -z + n[1] * (u - c[0][1]), 1.6)
    T = Tunnel(Fp, 40, 1.8, lo=(4, -60), hi=(240, 200), step=0.7); h.T = T
    out = round_poly(mix_q((T.top([(213, 0)]), 0), (T.top([(207, 40), (195, 73)]), (70, 13)), (T.side([(146, 105), (94, 77), (66, 58), (42, 49), (31, 62), (40, 92)]), (90, 90, 16, 9, 10, 22)), (T.top([(60, 62), (52, 24), (43, 0)]), (14, 14, 0))), closed=False)
    win = round_poly(mix_q((T.top([(78, 29), (122, 26), (113, 62), (84, 71)]), (6, 9, 8, 8))))
    pk = h.rect(12, 756, 1.62, (26, 0)); cr = []; h.charts.append((T, pk, (26, 0), (216, 162), 5.0))
    for i, wd in ((1, 5.0), (2, 4.0)):
        for s in (-.5, .5): cr.append(np.array([T.top([(x, interp(x, XS, ZU[i][0]) + s * wd)])[0] for x in np.linspace(40, 208, 9)]))
    plate(m, T, out, 2.8, ('PAINT', pk.uv), ('BLACK', lambda q: bk('grain', q[:, 0], 10 + 0 * q[:, 0])), closed=False, into=(140, 20), bevel=0.9, size=36, holes=[win], lines=cr + [np.array([(x, 4.0) for x in np.linspace(48, 208, 7)])], hmax=28, turn=30, bot_size=70, bend=10)
    print('  peak', len(m.F))
    # ---- hardware
    qb = T.side([(46, 63)]); b, n = T.P(qb)[0], T.N(qb)[0]; bolt(m, b, n, 7.5, 3.0, 12); q0 = np.array([[54., 0]]); bolt(h.mc, T.P(q0)[0], T.N(q0)[0], 6.0, 2.4, 10)
    # ---- paint: 1 = satin lower shell and vents, 2 = speed shards, 3 = logos
    P, C = h.paint, B.cyl; low = [(-100, -30), (-90, -80), (-30, -105), (50, -105), (105, -70)]; rp = lambda pts, r=0: C(round_poly(pts, r, closed=False))
    dark = [(0, -81), (58, -77), (108, -64), (146, -47), (262, -25), (205, -46), (345, -29), (285, -53), (408, -47)]
    lite = [(0, -72), (58, -69), (108, -55), (146, -37), (282, -18), (214, -39), (366, -24), (300, -47), (408, -41)]
    h.fill('G', np.vstack([rp(lite), low]), 0.24); h.fill('R', np.vstack([rp(dark), low]), 0.46)
    h.fill('G', B.side(round_poly([(38, 66), (-40, 82), (-122, 76), (-40, 78.5)], 0)), 0.24)
    for reg in R.reg[:2]: h.fill('R', reg['Q'], 0.46)
    h.fill('R', B.polar(round_poly([(155, 118), (155, 90, 0), (151, 76, 8), (142, 63, 5), (124, 60, 10), (138, 72), (145, 90), (145, 118)], 0)), 0.46)
    P.cut('G', 'R'); h.mark('B', B.side([(-84, -66)]), 25, rough=1); P.mark('B', (0, 0), 13, 0, lambda p: h.tq(B.front(np.c_[p[:, 0], p[:, 1] + 86])), half=True)
    P.poly('R', [(400, 780), (680, 780), (680, 900), (400, 900)]); P.poly('rough', [(400, 780), (680, 780), (680, 900), (400, 900)], 117); P.text('B', 'KEÇİ', (0, -0.5), 20, tf=h.patch_tf('txt')); P.text('rough', 'KEÇİ', (0, -0.5), 20, tf=h.patch_tf('txt'), val=60)
    # peak: dark centre blade with bright edge, dark wing tips, mark on the nose
    tp = lambda xz: pk(T.top(xz)); P.poly('G', tp(round_poly([(36, 0), (36, 16), (110, 18), (214, 34), (222, 0)], 0))); P.poly('R', tp(round_poly([(36, 0), (36, 12), (110, 13.5), (214, 28), (222, 0)], 0)))
    P.poly('R', pk(np.vstack([T.side(round_poly([(24, 62), (60, 68), (110, 92), (196, 124)], 0, closed=False)), [(222, 140), (100, 200), (20, 200)]]))); P.cut('G', 'R')
    P.mark('B', (0, 0), 15, 0, lambda p: pk(T.top(np.c_[172 - p[:, 1], p[:, 0]])), half=True)
    h.finish(not quick)
    return h


# ================================================================================================================== retro
def snap(m, p, n, r=6.2):
    """Press stud: flat ring with a domed cap."""
    lathe(m, p, n, [(r, -0.5, 10), (r - .5, 1.0, 55), (r * .72, 1.3, 90), (r * .62, 1.2, 20), (r * .5, 2.6, 50), (0.01, 3.2, 90)], 12, up=(0, 1, 0))


def retro(quick=False):
    """1980s motocross full-face: round smooth shell, chin bar with upright slots, short snap-on peak, horizontal stripes."""
    def F(p):
        dome = sell(p, (-10, 8, 0), (143, 130, 133), (2.08, 2.08, 2.05)); nape = sell(p, (-38, -40, 0), (108, 80, 112), 2.3)
        chin = sell(p, (26, -84, 0), (153, 50, 111), (2.15, 2.9, 2.0))
        return smin(smin(dome, nape, 55), chin, 56)
    h = Helm('helmet_retro', F, rough=0.16); B, R, m = h.B, h.R, h.m
    # ---- brow band and recessed chin grille
    R.add(B.cyl(round_poly([(-60, 58), (70, 55), (150, 44, 26), (178, 30, 14), (188, 52, 16), (120, 76, 60), (0, 81), (-60, 81)], 0)), -2.6, 2.6, hmax=20, turn=28)
    R.add(B.front(round_poly([(-90, -73), (56, -73, 13), (62, -112, 14), (-90, -112)], 0)) if False else B.cyl(round_poly([(-60, -72), (66, -72, 13), (66, -111, 13), (-60, -111)], 0)), 3.2, 2.6, hmax=20, turn=28)
    port = B.cyl(round_poly([(0, 55), (70, 52, 100), (147, 41, 36), (151, -4, 60), (142, -43, 36), (70, -55, 100), (0, -61)], closed=False))
    bottom = B.cut(lambda x, z: interp(x, [-150, -100, -60, -20, 20, 70, 175], [-92, -95, -103, -115, -124, -128, -124]))
    op = Outline(R, port, False, into=(-20, 20), hmax=16, turn=15); ob = Outline(R, bottom, False, into=(0, 20), hmax=20, turn=22)
    # ---- slots of the chin bar: one in the middle, three on each side
    slot = lambda s, y0, y1, w: B.cyl(capsule2d(y1 - y0, w)[:, ::-1] * [1, 1] + [s, (y0 + y1) / 2])
    c = capsule2d(29, 7.6)[:, ::-1]; c = c[c[:, 0] >= -1e-6]; c = c[np.argsort(-c[:, 1], kind='stable')]
    h.vent(B.cyl(np.vstack([[0, c[0, 1]], c[c[:, 0] > 0.05], [0, c[-1, 1]]]) + [0, -91.5]), closed=False, into=(20, -40), depth=12, hmax=14, turn=48, draft=1.2, nmin=6)
    for s in (16.5, 33, 49.5): h.vent(slot(s, -106, -77, 7.6), depth=12, draft=1.2, turn=52, hmax=30)
    h.vent(B.rear(capsule2d(26, 8) + [34, 88]), depth=11, draft=1.5, turn=50, hmax=30)
    # ---- lettering on the jaw
    c = B.side([(-28, -62)]); X0 = B.P(c)[0]; L = B.local(c, -3)
    h.patch('txt', L(round_poly([(-52, -20), (52, -20), (52, 21), (-52, 21)], 0)), (X0, (1, -.05, 0), (.05, 1, 0)), (560, 850, 2.9))
    h.close_shell(ob, op, size=30); print('  shell', h.shell_tris, 'half', len(m.F))
    bead(h.mi, op, RUBBER); bead(h.mi, ob, RUBBER_LOW)

    def F_in(p):
        head = smin(sell(p, (-8, -2, 0), (110, 121, 91), 2.15), capsule(p, (-12, -50, 0), (-30, -260, 0), 84), 30)
        return smin(head, sell(p, (68, -84, 0), (86, 56, 84), 2.2), 26)
    In = h.lining(F_in, ob, op, size=46)
    pad(h.mi, In, h.S.side(spline([(60, -36), (68, -62), (34, -92), (-30, -88), (-42, -52), (0, -22), (36, -22)], True)), 11, 14, hmax=22, turn=30, size=30)
    # ---- peak: arched sheet that starts on the brow band and is held by three studs
    line = lambda z: 77 - 20 * (z / 92.0) ** 2             # height of the fold on the brow

    def Fp(p):
        x, y, z = p[..., 0], p[..., 1], np.abs(p[..., 2]); return (y - (line(z * interp(x, [110, 210], [1, .80])) + 0.075 * (x - 118) - 0.0011 * np.maximum(x - 118, 0) ** 2)) * 0.96
    T = Tunnel(Fp, 0, 1.4, lo=(20, -60), hi=(240, 140), step=1.0); h.T = T
    out = round_poly(mix_q((T.top([(206, 0)]), 0), (T.top([(203, 34), (190, 71)]), (60, 20)), (T.top([(118, 90), (66, 97), (72, 84), (104, 44), (112, 0)]), (60, 7, 10, 30, 0))), closed=False)
    pk = h.rect(12, 766, 1.7, (62, 0)); h.charts.append((T, pk, (62, 0), (208, 82), 4.0))
    plate(m, T, out, 2.4, ('PAINT', pk.uv), ('BLACK', lambda q: bk('grain', q[:, 0], 10 + 0 * q[:, 0])), closed=False, into=(150, 20), bevel=0.8, size=24, hmax=22, turn=24, bot_size=60, bend=30, lines=[np.array([(x, 9.0) for x in np.linspace(118, 200, 5)])] if False else ())
    # flange that hugs the brow band under the studs
    fl = B.cyl(round_poly([(0, 95), (24, 94, 8), (34, 80.5, 8), (76, 73, 40), (84, 86.5, 8), (106, 82, 9), (112, 66, 6), (90, 63.5, 40), (0, 74)], closed=False)); fr = h.rect(330, 770, 4.0, (0, 0))
    fuv = lambda q: h.uv(q)
    plate(m, Offset(R, 3.4), fl, 3.0, ('PAINT', fuv), ('PAINT', fuv), closed=False, into=B.cyl([(30, 72)])[0], bevel=0.9, size=26, hmax=16, turn=30, bot_size=60)
    S3 = Offset(R, 3.4); qa = B.cyl([(0, 85)]); snap(h.mc, S3.P(qa)[0], S3.N(qa)[0]); qa = B.cyl([(94, 75.5)]); snap(m, S3.P(qa)[0], S3.N(qa)[0])
    # ---- paint: three hoops around the dome, two around the jaw
    P, C = h.paint, B.cyl; rp = lambda pts, r=0: C(round_poly(pts, r, closed=False)); low = [(-100, -30), (-90, -80), (-30, -105), (50, -105), (105, -70)]
    band = lambda a, b, s0=0, s1=408: np.vstack([rp([(s0, a), (s1, a)]), rp([(s1, b), (s0, b)])])
    h.fill('R', band(52, 28, 150)); h.fill('G', band(68, 56)); h.fill('B', band(78, 72))
    h.fill('R', np.vstack([rp([(0, -33), (408, -33)]), low])); h.fill('G', band(-90, -98)); P.text('B', 'KEÇİ', (0, 0), 25, tf=h.patch_tf('txt'), stretch=1.12)
    P.poly('R', [(390, 780), (740, 780), (740, 920), (390, 920)]); P.poly('R', pk(np.array([(60, -5), (240, -5), (240, 100), (60, 100)])))
    tp = lambda xz: pk(T.top(xz)); P.poly('B', tp(round_poly([(178, 0), (178, 90), (188, 90), (188, 0)], 0))); P.poly('G', tp(round_poly([(192, 0), (192, 90), (215, 90), (215, 0)], 0)))
    h.finish(not quick)
    return h


ALL = dict(helmet_yaris=yaris, helmet_retro=retro)
