"""The two race full-faces: `yaris` (downhill flagship) and `karbon` (bare carbon shell, motocross shape). Millimetres, game axes."""
from gear_head_base import *


def H():
    import gear_head_helmets as g; return g


LOW = [(-100, -30), (-90, -80), (-30, -105), (50, -105), (105, -70)]          # corners of the atlas below the shell: closes fills that run out at the bottom edge


def facets(p, c, r, n, faces, w=.5, k=.05, lift=0.0, S=130.0):
    """Superellipsoid whose cross section is part circle, part polygon: flat sides and shoulders with creases that run from front to back.
    faces: (angle from the top, distance); w: share of the polygon; lift: how much the creases rise towards both ends."""
    x, y, z = np.abs(p[..., 0] - c[0]) / r[0], (p[..., 1] - c[1]) / r[1], np.abs(p[..., 2]) / r[2]; e = n[1]; round_ = (np.abs(y) ** e + z ** e + 1e-9) ** (1 / e); y = y - lift * x ** 2; h = None
    for a, d in faces: q = (np.cos(a * RAD) * y + np.sin(a * RAD) * z) / d; h = q if h is None else smax(h, q, k)
    h = np.maximum((1 - w) * round_ + w * h, 1e-4); return ((x ** n[0] + h ** n[0]) ** (1 / n[0]) - 1) * S


def tops(B, *pts, r=0, closed=True): return B.top(round_poly(pts, r, closed=closed))


def over(h, T, pk, out, off=3.4, t=2.4, into=(100, 4), closed=False, bevel=.9, size=34, **k):
    """Second layer of a peak: a sheet that stands clear above the first one. Shares its atlas chart (what lies below is hidden)."""
    S = Offset(T, off); return plate(h.m, S, out, t, ('PAINT', pk.uv), ('BLACK', lambda q: bk('grain', q[:, 0], 10 + 0 * q[:, 0])), closed=closed, into=None if closed else into, bevel=bevel, size=size, hmax=k.pop('hmax', 30), turn=k.pop('turn', 40), bot_size=80, bend=14, round_edge=True, **k)


# ================================================================================================================== yaris
def yaris(quick=False):
    """Downhill race helmet: faceted shell with shoulder crease, raised spine that runs out into a tail wing, scooped cheeks, framed mouth vent, long three-part peak."""
    yc = lambda x: -84 + 0.20 * (190 - x)                  # height of the character line around the chin bar

    def F(p):
        x, y, z = p[..., 0], p[..., 1], np.abs(p[..., 2])
        dome = facets(p, (-12, 12), (147, 126, 131), (2.25, 2.15), ((0, 1.0), (46, .985), (92, 1.0), (136, 1.0)), w=.62, k=.05, lift=.10); nape = sell(p, (-44, -38, 0), (110, 82, 109), 2.6)
        w = se2(x - 20, z, 176, 111, 1.62); u = y - yc(x); chin = smax(0.93 * w + 0.37 * u, 0.85 * w - 0.53 * u, 6.0); chin = smax(smax(chin, -y - 132 + 0.03 * x, 22), y + 36 + 0.14 * (x - 100), 45)
        return smin(smin(dome, nape, 44), chin, 40)
    h = Helm('helmet_yaris', F, rough=0.30); B, R, m, V = h.B, h.R, h.m, h.vent
    # ---- panels: channels beside the spine, shoulder scoop, tail wing, cheek scoop, frame of the mouth vent, nape
    R.add(tops(B, (117, 13, 4), (60, 16), (-20, 18, 80), (-100, 15, 6), (-112, 36, 8), (-62, 58, 30), (30, 60, 90), (88, 52, 12)), 6.0, 3.0, hmax=24, turn=34)
    R.add(B.side(round_poly([(52, 45, 3), (2, 60, 60), (-72, 70, 30), (-128, 62, 6), (-142, 34, 6), (-96, 31, 60), (-20, 32, 60)])), 4.6, 2.8, hmax=24, turn=34)
    R.add(B.polar(round_poly([(155, 118), (155, 90, 0), (150, 74, 6), (140, 60, 5), (122, 62, 8), (103, 77, 16), (98, 90, 0), (98, 118)])), lambda X: -15.0 * sstep(-58, -146, X[:, 0]) * sstep(104, 66, np.abs(X[:, 2])), 2.4, hmax=20, turn=32)
    scoop = B.side(round_poly([(122, -55, 4), (30, -36, 80), (-86, -28, 4), (-112, -42, 5), (-70, -61, 30), (10, -78, 60), (104, -73, 5)])); R.add(scoop, 5.0, 3.0, hmax=24, turn=34)
    mouth = B.cyl(round_poly([(-46, -61, 5), (46, -61, 5), (68, -79, 6), (52, -109, 7), (-52, -109, 7), (-68, -79, 6)])); R.add(mouth, -4.0, 2.6, hmax=22, turn=30)
    R.add(B.rear(round_poly([(9, -34, 4), (62, -29, 6), (80, -50, 6), (58, -80, 7), (9, -76, 4)])), 4.0, 2.6, hmax=22, turn=34)
    # ---- edges
    port = B.cyl(round_poly([(0, 57), (70, 54, 90), (146, 40, 20), (153, -8, 40), (141, -42, 20), (70, -54, 90), (0, -58)], closed=False)); bottom = B.cut(lambda x, z: interp(x, [-150, -100, -60, -20, 20, 70, 175], [-90, -93, -101, -115, -126, -129, -121]))
    op = Outline(R, port, False, into=(-20, 20), hmax=20, turn=19); ob = Outline(R, bottom, False, into=(0, 20), hmax=26, turn=26)
    # ---- vents
    k = dict(hmax=30, turn=66)
    V(tops(B, (66, 25, 4), (22, 27, 4), (12, 47, 5), (54, 46, 5)), **k); V(tops(B, (3, 28, 4), (-46, 28, 4), (-56, 46, 5), (-8, 49, 5)), **k)
    V(B.side(round_poly([(-80, 63, 3), (-106, 59.5, 3), (-117, 38, 3), (-91, 38.5, 3)])), **k); V(B.side(round_poly([(-42, 62, 3), (-68, 62.5, 3), (-79, 39, 3), (-53, 39.5, 3)])), **k)
    V(B.rear(round_poly([(10, 30, 3), (10, 50, 3), (46, 52, 4), (58, 35, 4)])), depth=16)                                        # exhaust under the wing
    V(B.rear(round_poly([(17, -43, 4), (55, -39, 5), (65, -51, 4), (51, -69, 5), (17, -66, 4)])), depth=12)
    V(B.cyl(round_poly([(0, -68), (36, -68, 4), (52, -80, 5), (41, -102, 5), (0, -102)], closed=False)), closed=False, into=(20, -40), depth=15, hmax=20, turn=50, draft=3.5, fine=True)
    V(B.side(round_poly([(62, -49, 3), (8, -39.5, 3), (-4, -57, 3), (44, -65, 3)])), depth=10, draft=1.6, **k)
    wch = lambda p: se2(p[:, 0] - 20, p[:, 2], 176, 111, 1.62); u = lambda p: p[:, 1] - yc(p[:, 0])
    h.lines += crease_lines(B, lambda p: 0.08 * wch(p) + 0.90 * u(p), lambda p: (p[:, 0] > 66) & (np.abs(0.93 * wch(p) + 0.37 * u(p)) < 6), 7.0, hmax=22)
    h.close_shell(ob, op, size=42); print('  shell', h.shell_tris, 'half', len(m.F)); h.inside_full(ob, op, size=60); print('  inside', len(h.mi.F))
    # ---- peak: faceted blade, centre sheet with the adjusting screw, side blades that carry the pivots
    XS = [28, 60, 100, 150, 232]; ZU = [([0] * 5, [90, 94, 98, 102, 104]), ([44, 43, 40, 36, 30], [84, 88, 93, 98, 101]), ([90, 86, 78, 68, 54], [62, 65, 72, 81, 90]), ([119, 115, 109, 98, 78], [16, 20, 25, 35, 60]), ([124, 121, 116, 106, 86], [-30, -30, -30, -20, 12])]
    T, pk = H().visor(h, XS, ZU, [('t', 223, 0, 0), ('t', 228, 20, 8), ('t', 222, 45, 9), ('t', 196, 72, 8), ('t', 180, 74, 6), ('s', 136, 103, 60), ('s', 94, 78, 60), ('s', 66, 58, 14), ('s', 42, 49, 9), ('s', 31, 62, 10), ('s', 40, 92, 22), ('t', 58, 62, 12), ('t', 50, 24, 12), ('t', 43, 0, 0)],
                      win=[[('t', 84, 27, 5), ('t', 150, 23, 6), ('t', 134, 50, 6), ('t', 88, 60, 7)]], hmax=32, size=40, s=1.56, tilt=8)
    over(h, T, pk, round_poly([*[(*T.top([(x, z)])[0], r) for x, z, r in ((52, 0, 0), (52, 15, 5), (100, 17, 40), (150, 14, 30), (196, 20, 5), (184, 0, 0))]], closed=False))
    side = lambda x, y, r: (*T.side([(x, y)])[0], r); over(h, T, pk, round_poly([side(34, 60, 7), side(43, 76, 12), side(84, 86, 40), side(150, 111, 4), side(100, 77, 40), side(66, 54, 10), side(44, 50, 8)]), off=3.0, closed=True)
    S = Offset(T, 3.0); wash = S.P(T.side([(47, 64)]))[0], S.N(T.side([(47, 64)]))[0]; H().screw(h.m, *wash, 7.5); q = np.array([[72., 0]]); S = Offset(T, 3.4); H().screw(h.mc, S.P(q)[0], S.N(q)[0], 5.6, 10)
    # ---- paint: 1 = bare carbon, 2 = slashes, 3 = keylines
    P, C = h.paint, B.cyl; b, z = h.blade, h.zone; T_ = B.top; G, K_ = .24, .4; low = lambda ch, pts, r: z(ch, np.vstack([C(round_poly(pts, 0, closed=False)), LOW]), r)
    b('G', [(34, 96), (-46, 77.5), (-132, 66), (-50, 87)], G, B.side); b('B', [(10, 82), (-60, 73.2), (-104, 68), (-60, 75.4)], G, B.side); h.speed('G', ((-30, 97), (-100, 88)), (50, 11), 4, 3.0, 4.6, .5, .14, B.side)
    # lower half: carbon jaw that shoots up and back in three blades, each with a light twin and a thin keyline
    low('G', [(0, -52), (70, -48), (126, -36), (166, -6), (296, 40), (226, 2), (390, 30), (296, -10), (412, 8), (412, -30)], G)
    low('R', [(0, -57), (70, -53), (128, -45), (164, -22), (258, 18), (202, -14), (352, 18), (268, -24), (412, -5), (412, -36)], K_)
    b('B', [(172, -26), (318, 4), (180, -30)], G); b('B', [(270, -31), (412, -14), (412, -17), (276, -35)], G)
    z('-', h.grow(scoop), G); z('R', B.side(round_poly([(130, -50), (30, -40), (-60, -33), (30, -49), (130, -62)], 0)), K_); P.cut('R', 'G')
    z('-', h.grow(mouth, 1.2), G); b('G', [(-10, -106), (40, -106), (51, -80), (70, -80), (54, -114), (-10, -114)], G)
    z('-', h.grow(R.reg[5]['Q'], 1.0), G)
    for reg in (R.reg[0], R.reg[1]): z('R', h.grow(reg['Q']), K_)
    z('R', B.polar(round_poly([(155, 118), (155, 90, 0), (150, 74, 6), (140, 60, 5), (130, 61), (124, 78), (119, 90), (119, 118)], 0)), K_)
    # crown: light blade outside the channels, spine with a dark core
    b('G', [(104, 58), (40, 66), (-40, 71), (-122, 57), (-128, 44), (-62, 62), (30, 63.5)], G, T_); b('G', [(118, 0), (118, 11), (-96, 13), (-96, 0)], G, T_); b('R', [(118, 0), (118, 5), (-96, 9.5), (-96, 0)], K_, T_); b('B', [(50, 7.6), (-96, 12.4), (-96, 10.6), (50, 6.9)], G, T_)
    b('B', [(146, 58), (196, 41), (150, 55)], G)
    h.edge_groove(op, 9.5); h.edge_groove(ob, 8.5, cut=lambda X: X[:, 0] < 60)
    h.clear()
    # peak: main colour with carbon tips, light diagonal blades, dark centre sheet
    f = h.flat; tp = lambda xz: pk(T.top(np.asarray(round_poly(xz, 0)))); sd = lambda xy: pk(T.side(np.asarray(round_poly(xy, 0))))
    f('G', tp([(70, 34), (150, 47), (236, 6), (236, 22), (204, 48), (150, 60), (80, 76)]), G); f('R', tp([(84, 72), (150, 54), (206, 40), (240, 18), (240, 60), (180, 90), (120, 90)]), K_); f('R', pk(np.vstack([T.side(round_poly([(24, 58), (60, 63), (104, 82), (146, 108)], 0, closed=False)), T.top([(180, 58)]), [(260, 60), (222, 160), (100, 220), (20, 220)]])), K_)
    f('B', tp([(110, 71.5), (150, 62), (206, 47), (150, 64.5)]), G)
    f('G', tp([(46, 0), (46, 18), (100, 20), (150, 17), (200, 24), (200, 0)]), G); f('R', tp([(46, 0), (46, 11.5), (100, 13), (150, 10.5), (186, 15.5), (178, 0)]), K_); f('B', tp([(180, 0), (188, 15.8), (191.5, 17), (184, 0)]), G)
    f('R', sd([(26, 44), (30, 80), (43, 84), (84, 92), (158, 116), (104, 74), (66, 48)]), K_); f('G', sd([(60, 71), (96, 82), (154, 111.6), (98, 78)]), G); f('B', sd([(60, 60), (92, 73), (132, 98), (92, 69.5)]), G)
    h.mark('G', B.side([(-84, -45.5)]), 9.5); h.weave(); 
    h.finish(not quick); return h


# ================================================================================================================== karbon
def karbon(quick=False):
    """The expensive one: bare carbon shell of motocross shape with pointed chin, chevron vents, twin forehead intakes, side ducts, tall peak and a free-standing rear wing."""
    yc = lambda x: -86 + 0.24 * (196 - x)

    def F(p):
        x, y, z = p[..., 0], p[..., 1], np.abs(p[..., 2])
        dome = facets(p, (-12, 13), (147, 128, 131), (2.3, 2.15), ((0, 1.0), (40, .985), (92, .99), (136, 1.0)), w=.75, k=.04, lift=.12); nape = sell(p, (-48, -40, 0), (112, 80, 107), 2.8)
        w = se2(x - 20, z, 187, 111, 1.5); u = y - yc(x); chin = smax(0.95 * w + 0.31 * u, 0.86 * w - 0.51 * u, 5.0); chin = smax(smax(chin, -y - 134 + 0.05 * x, 18), y + 36 + 0.14 * (x - 100), 42)
        return smin(smin(dome, nape, 36), chin, 34)
    h = Helm('helmet_karbon', F, rough=0.24); B, R, m, V = h.B, h.R, h.m, h.vent
    # ---- panels: sunken crown, shoulder blade, raised cheek blade from the chin to the nape, frame of the mouth vent
    R.add(tops(B, (112, -34, 6), (112, 34, 6), (40, 40, 70), (-60, 36, 60), (-112, 28, 8), (-112, -28, 8), (-60, -36, 60), (40, -40, 70)), 5.0, 3.0, hmax=26, turn=34)
    sh = B.side(round_poly([(56, 48, 7), (10, 77, 8), (-70, 86, 40), (-136, 62, 7), (-108, 50, 10), (-40, 36, 60)])); R.add(sh, 4.4, 2.8, hmax=26, turn=34)
    wing = B.side(round_poly([(138, -70, 4), (96, -62, 20), (30, -37, 40), (-92, -26, 4), (-140, -34, 4), (-110, -66, 8), (-30, -74, 40), (60, -94, 30), (128, -92, 5)])); R.add(wing, -4.2, 2.8, hmax=26, turn=34)
    mouth = B.cyl(round_poly([(-40, -62, 5), (40, -62, 5), (56, -82, 5), (40, -112, 6), (-40, -112, 6), (-56, -82, 5)])); R.add(mouth, -4.6, 2.6, hmax=24, turn=32)
    port = B.cyl(round_poly([(0, 58), (70, 55, 90), (147, 42, 18), (154, -8, 34), (140, -44, 18), (70, -56, 90), (0, -58)], closed=False)); bottom = B.cut(lambda x, z: interp(x, [-150, -100, -60, -20, 20, 70, 190], [-86, -91, -101, -116, -128, -131, -122]))
    op = Outline(R, port, False, into=(-20, 20), hmax=20, turn=20); ob = Outline(R, bottom, False, into=(0, 20), hmax=28, turn=28)
    # ---- vents
    k = dict(hmax=34, turn=66)
    for x, w_ in ((82, 27), (28, 29), (-26, 27)): V(tops(B, (x, 0), (x - 19, w_, 4), (x - 41, w_ - 1, 4), (x - 22, 0), closed=False), closed=False, into=tops(B, (x - 14, 4), (x - 15, 5), (x - 14, 6))[0], depth=12, draft=1.8, **k)
    V(B.front(round_poly([(10, 67, 4), (12, 82, 4), (40, 79, 5), (54, 63, 5)])), depth=14, **k)                                  # forehead intakes
    V(B.side(round_poly([(2, 68, 3), (-58, 76, 3), (-76, 60, 3), (-34, 47, 3)])), depth=13, **k)                               # shoulder duct
    V(B.cyl(round_poly([(5, -69, 3), (32, -69, 4), (44, -83, 4), (32, -104, 5), (5, -104, 3)])), depth=15, draft=3.0, **k)
    V(B.side(round_poly([(108, -72, 4), (64, -61, 4), (44, -72, 4), (94, -86, 4)])), depth=11, draft=1.8, **k)                  # side duct of the chin bar
    V(B.rear(round_poly([(12, -44, 4), (50, -40, 5), (62, -52, 4), (48, -70, 5), (12, -67, 4)])), depth=12, **k)
    h.close_shell(ob, op, size=44); print('  shell', h.shell_tris, 'half', len(m.F)); h.inside_full(ob, op, size=64); print('  inside', len(h.mi.F))
    # ---- rear wing: rises off the crown and stands free behind it
    lift = lambda q: 3.4 + 21.0 * sstep(100, 158, np.degrees(np.arctan2(q[:, 1], q[:, 0]))) ** 1.15; W = Offset(B, lift); wo = B.polar(round_poly([(112, 90), (113, 78, 8), (126, 60, 8), (147, 47, 5), (157, 52, 5), (149, 74, 14), (147, 90)], closed=False))
    lo, hi = wo.min(0) - 1, wo.max(0) + 1; wr = h.rect(764, 762, min(256 / (hi[0] - lo[0]), 256 / (hi[1] - lo[1])), lo); h.charts.append((W, wr, lo, hi, 1.6)); print('  wing', wr(hi)[0])
    plate(m, W, wo, 3.0, ('PAINT', wr.uv), ('BLACK', lambda q: bk('grain', q[:, 0] * 2.3, 10 + 0 * q[:, 0])), closed=False, into=B.polar([(130, 80)])[0], bevel=.9, size=34, hmax=22, turn=30, bend=12, round_edge=True)
    q = B.polar([(122, 74)]); H().screw(m, W.P(q)[0], W.N(q)[0], 4.6, 9); q = B.polar([(145, 72)]); a_, n_ = B.P(q)[0], B.N(q)[0]; prism(m, a_ + n_ * 8, unit(np.cross((0, 0, 1.), n_)), n_, round_poly([(-13, -12), (15, -12), (9, 11), (-9, 11)], 2), 4.0, 1.0, bottom=True)
    # ---- tall peak
    XS = [28, 60, 100, 150, 236]; ZU = [([0] * 5, [96, 103, 110, 118, 126]), ([26, 25, 24, 22, 18], [90, 95, 102, 111, 121]), ([84, 80, 73, 64, 50], [70, 76, 84, 95, 111]), ([120, 116, 110, 99, 80], [16, 22, 30, 44, 78]), ([125, 122, 117, 107, 88], [-30, -30, -28, -14, 22])]
    T, pk = H().visor(h, XS, ZU, [('t', 214, 0, 0), ('t', 234, 14, 6), ('t', 230, 42, 8), ('t', 206, 78, 7), ('t', 168, 84, 14), ('s', 136, 111, 40), ('s', 92, 82, 60), ('s', 66, 61, 14), ('s', 42, 50, 9), ('s', 30, 64, 10), ('s', 42, 98, 20), ('t', 62, 58, 12), ('t', 50, 24, 12), ('t', 44, 0, 0)],
                      win=[[('t', 80, 31, 5), ('t', 128, 28, 6), ('t', 118, 50, 6), ('t', 82, 60, 6)], [('t', 142, 27, 5), ('t', 182, 24, 5), ('t', 170, 42, 5), ('t', 134, 48, 5)]], hmax=32, size=42, s=1.5, tilt=5)
    over(h, T, pk, round_poly([*[(*T.top([(x, z)])[0], r) for x, z, r in ((50, 0, 0), (52, 16, 5), (120, 17, 60), (214, 9, 4), (198, 0, 0))]], closed=False), off=5.0, t=3.0); S = Offset(T, 5.0); q = np.array([[70., 0]]); H().screw(h.mc, S.P(q)[0], S.N(q)[0], 5.6, 10); p_ = T.side([(47, 65)]); H().screw(m, T.P(p_)[0], T.N(p_)[0], 7.5)
    # ---- paint: carbon everywhere, main colour on the blades
    P, C = h.paint, B.cyl; b, z = h.blade, h.zone; T_ = B.top; G, K_ = .2, .34; P.poly('R', [(0, 0), (1024, 0), (1024, 1024), (0, 1024)]); P.poly('rough', [(0, 0), (1024, 0), (1024, 1024), (0, 1024)], int(K_ * 255))
    # cheek blade: main colour, split by a carbon wedge, light edge below
    z('-', h.grow(wing, 1.2), G); b('R', [(150, -56), (40, -47), (-70, -41), (40, -58), (150, -76)], K_, B.side); b('G', [(60, -90), (-30, -70), (-118, -57), (-104, -72), (-30, -82), (56, -104)], G, B.side); b('B', [(18, -63), (-60, -50.5), (-118, -42), (-60, -53), (18, -66.5)], G, B.side)
    z('-', h.grow(sh, 1.2), G); b('R', [(80, 40), (-20, 57), (-132, 59), (-100, 36), (-20, 28)], K_, B.side); b('G', [(8, 80), (-60, 81.5), (-140, 62), (-60, 77)], G, B.side)
    z('-', h.grow(mouth, 1.2), G); b('R', [(-10, -108), (60, -86), (60, -120), (-10, -120)], K_)
    # crown: panel in the main colour with light edges, carbon arrow behind every vent
    crown = h.grow(R.reg[0]['Q'], .8); z('-', crown, G); b('G', [(112, 40), (40, 47), (-60, 43), (-112, 34), (-112, 30), (-60, 37.6), (40, 41.6), (112, 35.6)], G, T_)
    for x in (52, -2, -56): b('R', [(x, 0), (x - 21, 31), (x - 27, 31), (x - 6, 0)], K_, T_)
    # back: two blades meet in a V below the wing, a second pair above the bottom edge
    b('-', [(222, 34), (320, 46), (412, 30), (412, 22), (320, 31)], G); b('G', [(262, 31.5), (330, 28), (412, 19), (412, 15), (330, 24)], G)
    b('-', [(300, -29), (412, -26), (412, -33), (340, -37)], G); b('G', [(330, -74), (412, -80), (412, -86), (350, -84)], G)
    h.edge_groove(op, 9.5); h.edge_groove(ob, 8.5, cut=lambda X: X[:, 0] < 60)
    h.clear(); n4 = P.size * P.ss; yy, xx = np.mgrid[0:n4, 0:n4]; o = np.hypot(xx / P.ss - h.CX, yy / P.ss - h.CY) > 95 * h.K; P.ch['R'] = Image.fromarray(np.where(o, 255, np.asarray(P.ch['R'])).astype(np.uint8)); P.ch['rough'] = Image.fromarray(np.where(o, int(K_ * 255), np.asarray(P.ch['rough'])).astype(np.uint8))
    f = h.flat; wp = lambda pts: wr(B.polar(round_poly(pts, 0))); f('-', wp([(108, 92), (108, 74), (122, 56), (150, 42), (142, 66), (138, 92)]), G); f('G', wp([(138, 92), (142, 66), (150, 42), (154, 42), (146, 66), (142, 92)]), G); f('R', wp([(108, 92), (108, 87), (131, 85), (134, 92)]), K_)
    tp = lambda xz: pk(T.top(np.asarray(round_poly(xz, 0)))); sd = lambda xy: pk(T.side(np.asarray(round_poly(xy, 0))))
    f('-', tp([(46, 22), (130, 24), (240, 0), (240, 36), (206, 56), (140, 76), (100, 82), (70, 62), (46, 56)]), G); f('G', tp([(92, 80), (140, 66), (210, 49), (240, 30), (240, 41), (206, 60), (140, 78), (100, 88)]), G); f('B', tp([(84, 71), (140, 60.5), (240, 24), (240, 26.5), (140, 63.5)]), G)
    f('G', sd([(50, 68), (96, 88), (150, 112), (96, 84.5)]), G)
    f('G', tp([(46, 0), (46, 18), (120, 19), (214, 11), (218, 0)]), G); f('R', tp([(46, 0), (46, 12), (120, 12.5), (204, 5), (204, 0)]), K_)
    h.mark('G', B.side([(-108, -46)]), 9.0); h.weave(7)
    h.finish(not quick); return h


ALL_RACE = dict(helmet_yaris=yaris, helmet_karbon=karbon)
