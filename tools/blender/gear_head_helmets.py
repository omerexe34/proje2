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


def visor(h, XS, ZU, outline, tilt=6.0, piv=(46, 63), win=(), px=(12, 756), s=1.62, size=34, t=2.6, ridges=((1, 5.0), (2, 4.0)), y0=40, k=1.8, soft=2.2, into=(140, 20), hmax=24, extra=()):
    """Faceted sheet-metal-like peak. ZU: corner lines [(z over XS, height above y0 over XS), ...] from the centre outwards; outline:
    [('t', x, z, r) seen from the top | ('s', x, y, r) seen from the side]. Returns the surface and its atlas chart."""
    zu = lambda x: [(interp(x, XS, z), interp(x, XS, u)) for z, u in ZU]; ca, sa = math.cos(-tilt * RAD), math.sin(-tilt * RAD); px0, py0 = piv

    def F(p):
        dx, dy = p[..., 0] - px0, p[..., 1] - py0; x, u, z = px0 + dx * ca - dy * sa, py0 - y0 + dx * sa + dy * ca, np.abs(p[..., 2]); c = zu(x)
        d = poly_section(z, u, c, soft); n = np.stack([c[0][1] - c[1][1], c[1][0]]); n = n / np.hypot(*n); return smax(d, n[0] * -z + n[1] * (u - c[0][1]), 1.6)
    G = lambda p: smin(F(p), h.F(p) - (t + 1.0), 5.0)      # the wings ride on the shell with 1 mm of air, they never cut into it
    T = Tunnel(G, y0, k, lo=(XS[0] - 30, -70), hi=(XS[-1] + 30, 220), step=0.7); q = lambda o: [(*(T.top([(o[1], o[2])]) if o[0] == 't' else T.side([(o[1], o[2])]))[0], o[3]) for o in [o]][0]
    out = round_poly([q(o) for o in outline], closed=False); lo, hi = out.min(0) - 2, out.max(0) + 2; lo[1] = 0; pk = h.rect(px[0], px[1], s, (lo[0], 0)); h.charts.append((T, pk, (lo[0], 0), tuple(hi), 4.0)); cr = []
    for i, wd in ridges:
        for e in (-.5, .5): cr.append(np.array([T.top([(x, interp(x, XS, ZU[i][0]) + e * wd)])[0] for x in np.linspace(XS[0] + 2, XS[-1] - 2, 9)]))
    plate(h.m, T, out, t, ('PAINT', pk.uv), ('BLACK', lambda q: bk('grain', q[:, 0], 10 + 0 * q[:, 0])), closed=False, into=into, bevel=0.9, size=size, holes=[round_poly([q(o) for o in w]) for w in win], lines=cr + [np.array([(x, 4.0) for x in np.linspace(XS[0], XS[-1] - 4, 7)])], hmax=hmax, turn=32, bot_size=70, bend=10, round_edge=True)
    print('  peak', len(h.m.F), 'px', pk(lo[None])[0], pk(hi[None])[0]); return T, pk


def bolts(h, T, side=None, mid=None, r=7.5):
    """Side screws and the adjusting screw of a peak, each on a black washer plate."""
    wash = lambda m, p, n, r, k: lathe(m, p, n, [(r + 3.4, -1.2, 0), (r + 3.0, .7, 40), (r + 1.4, 1.1, 90), (r + .6, .5, 60), (r + .4, -.4, 90)], k, uv=lambda P, a, d: bk('grain', a * r, np.full(len(a), 2 + d)))
    if side is not None: q = T.side([side]); wash(h.m, T.P(q)[0], T.N(q)[0], r, 14); bolt(h.m, T.P(q)[0], T.N(q)[0], r, 2.6, 11)
    if mid is not None: q = np.array([[float(mid), 0]]); wash(h.mc, T.P(q)[0], T.N(q)[0], 5.6, 12); bolt(h.mc, T.P(q)[0], T.N(q)[0], 5.6, 2.2, 10)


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
    R.add(lip, lambda X: -11.5 * sstep(-64, -146, X[:, 0]) * sstep(100, 60, np.abs(X[:, 2])), 2.4, hmax=13, turn=30)
    R.add(B.rear(round_poly([(10, -36, 5), (58, -32, 8), (76, -50, 7), (58, -76, 8), (10, -73, 5)])), 3.4, 2.4, hmax=20, turn=34)
    # ---- edges
    port = B.cyl(round_poly([(0, 57), (70, 54, 90), (146, 40, 20), (153, -8, 40), (141, -42, 22), (70, -55, 90), (0, -63)], closed=False))
    bottom = B.cut(lambda x, z: interp(x, [-150, -100, -60, -20, 20, 70, 175], [-90, -93, -101, -115, -126, -129, -121]))
    op = Outline(R, port, False, into=(-20, 20), hmax=16, turn=17); ob = Outline(R, bottom, False, into=(0, 20), hmax=22, turn=26)
    # ---- vents
    V = h.vent
    V(B.top(round_poly([(64, 29, 4), (24, 31, 4), (17, 52, 5), (57, 51, 5)])))
    V(B.top(round_poly([(5, 32, 4), (-40, 32, 4), (-47, 51, 5), (-2, 54, 5)])))
    V(B.side(round_poly([(-88, 57, 3), (-107, 55, 3), (-113, 38, 3), (-94, 38.5, 3)]))); V(B.side(round_poly([(-58, 57.5, 3), (-77, 57.5, 3), (-83, 39, 3), (-64, 39.5, 3)])))
    V(B.rear(round_poly([(12, 33, 3), (12, 52, 3), (44, 53, 4), (52, 38, 4)])), depth=16)                                         # exhaust under the spoiler
    V(B.rear(round_poly([(18, -45, 4), (52, -42, 5), (61, -52, 4), (50, -66, 5), (18, -64, 4)])), depth=12)
    V(B.front(round_poly([(0, -70), (33, -69, 5), (42, -82, 5), (31, -104, 6), (0, -107)], closed=False)), closed=False, into=(20, -40), depth=15, hmax=17, turn=50, draft=3.5, fine=True)
    for x in (137, 103): V(B.side(round_poly([(x + 14, -87 - (x - 103) * .03, 3.5), (x - 13, -82, 3.5), (x - 20, -96, 3.5), (x + 6, -100, 3.5)])), depth=8.5, draft=1.4)
    wch = lambda p: se2(p[:, 0] - 20, p[:, 2], 170, 112, 1.8); u = lambda p: p[:, 1] - yc(p[:, 0])
    h.lines += crease_lines(B, lambda p: 0.08 * wch(p) + 0.90 * u(p), lambda p: (p[:, 0] > 40) & (np.abs(0.93 * wch(p) + 0.37 * u(p)) < 6), 9.0, hmax=18)
    # ---- lettering on the cheek
    c = B.side([(4, -62)]); X0, n0 = B.P(c)[0], B.N(c)[0]; L = B.local(c, -4)
    h.patch('txt', L(round_poly([(-40, -17), (40, -17), (40, 17), (-40, 17)], 0)), (X0, (1, -.07, 0), (.07, 1, 0)), (540, 840, 3.3))
    c = B.side([(-98, -62)]); h.patch('dec', B.local(c, -2)(round_poly([(-17, -14.5), (17, -14.5), (17, 12.5), (-17, 12.5)], 0)), (B.P(c)[0], (1, -.03, .5), (.03, 1, 0)), (880, 930, 4.6))
    h.close_shell(ob, op, size=34); print('  shell', h.shell_tris, 'half', len(m.F))
    h.inside_full(ob, op, size=56); print('  inside', len(h.mi.F))
    # ---- peak: faceted roof whose section flattens towards the tip, one window per side
    XS = [28, 60, 100, 150, 216]
    ZU = [([0] * 5, [92, 95.5, 99, 102, 101]), ([44, 43, 40, 36, 32], [84, 88, 93, 98, 98.5]), ([88, 84, 77, 68, 58], [64, 67, 74, 82, 88]), ([118, 114, 108, 98, 84], [18, 22, 26, 36, 58]), ([124, 121, 116, 106, 92], [-30, -30, -30, -20, 10])]
    T, pk = visor(h, XS, ZU, [('t', 213, 0, 0), ('t', 207, 40, 70), ('t', 195, 73, 13), ('s', 146, 105, 90), ('s', 94, 77, 90), ('s', 66, 58, 16), ('s', 42, 49, 9), ('s', 31, 62, 10), ('s', 40, 92, 22), ('t', 60, 62, 14), ('t', 52, 24, 14), ('t', 43, 0, 0)],
                  win=[[('t', 78, 29, 6), ('t', 122, 26, 9), ('t', 113, 62, 8), ('t', 84, 71, 8)]], hmax=28, size=36)
    bolts(h, T, (46, 63), 92)
    # ---- paint: 1 = satin lower shell and vents, 2 = speed shards, 3 = logos
    P, C = h.paint, B.cyl; low = [(-100, -30), (-90, -80), (-30, -105), (50, -105), (105, -70)]; rp = lambda pts, r=0: C(round_poly(pts, r, closed=False))
    dark = [(0, -81), (58, -77), (108, -64), (146, -47), (262, -25), (205, -46), (345, -29), (285, -53), (408, -47)]
    lite = [(0, -72), (58, -69), (108, -55), (146, -37), (282, -18), (214, -39), (366, -24), (300, -47), (408, -41)]
    h.fill('G', np.vstack([rp(lite), low]), 0.24); h.fill('R', np.vstack([rp(dark), low]), 0.46)
    h.fill('G', B.side(round_poly([(38, 66), (-40, 82), (-122, 76), (-40, 78.5)], 0)), 0.24)
    for reg in R.reg[:2]: h.fill('R', h.grow(reg['Q']), 0.46)
    h.fill('R', B.polar(round_poly([(155, 118), (155, 90, 0), (151, 76, 8), (142, 63, 5), (135, 61), (128, 75), (122, 90), (122, 118)], 0)), 0.46)
    P.mark('B', (0, 0), 13, 0, lambda p: h.tq(B.front(np.c_[p[:, 0], p[:, 1] + 86])), half=True); 
    h.halftone('R', B.side([(0, 40)])[0], B.side([(0, 66)])[0], 1.0, .12, 4.4, B.side([(-128, 44), (-60, 58), (20, 47), (44, 60), (30, 72), (-60, 80), (-128, 72)]), cut='RG')
    for z in (4.0, 8.2): h.line('G', B.top([(x, z) for x in np.linspace(-92, 92, 40)]), 1.6 if z < 5 else .8)
    h.edge_groove(op, 9.5); h.edge_groove(ob, 8.5, cut=lambda X: X[:, 0] < 96); h.groove(C([(152, -30), (190, -26), (250, -22), (318, -24), (408, -26)]), .9, .45)
    h.clear(); h.island('txt', 'R', 0.46); h.island('dec', 'R', 0.46)
    # peak: dark centre blade with bright edge, dark wing tips, mark on the nose
    tp = lambda xz: pk(T.top(xz)); P.poly('G', tp(round_poly([(36, 0), (36, 16), (110, 18), (214, 34), (222, 0)], 0))); P.poly('R', tp(round_poly([(36, 0), (36, 12), (110, 13.5), (214, 28), (222, 0)], 0)))
    P.poly('R', pk(np.vstack([T.side(round_poly([(24, 62), (60, 68), (110, 92), (196, 124)], 0, closed=False)), [(222, 140), (100, 200), (20, 200)]]))); P.cut('G', 'R')
    P.mark('G', (0, 0), 15, 0, lambda p: pk(T.top(np.c_[172 - p[:, 1], p[:, 0]])), half=True)
    P.mark('G', (0, 0), 12.5, 0, lambda p: h.tq(B.polar(np.c_[137 - p[:, 1] / 2.36, 90 - p[:, 0] / 2.36])), half=True)          # on the spoiler
    h.mark('G', B.side([(-60, -70)]), 16.5, rough=1); P.text('G', 'KEÇİ', (0, 1.5), 20, tf=h.patch_tf('txt')); P.text('rough', 'KEÇİ', (0, 1.5), 20, tf=h.patch_tf('txt'), val=60)
    h.label('dec', (-1.0, -6.5), 13); h.logo('dec', 'PATİKA', (3.0, 6.6), 4.6, kind='peak')
    # clear-coated carbon twill wherever the shell keeps the main colour
    yy, xx = np.mgrid[0:1024, 0:1024] + 0.5; rr = np.hypot(xx - h.CX, yy - h.CY) / h.K; P.mm = 2.36 / h.K; P.twill((1 - P.mask().max(-1)) ** 2 * (rr < 91.5), 5)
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
    h = Helm('helmet_retro', F, rough=0.14); B, R, m = h.B, h.R, h.m
    grille = B.cyl(round_poly([(-60, -68), (69, -68, 14), (69, -114, 14), (-60, -114)], 0)); R.add(grille, 3.6, 2.6, hmax=20, turn=28)
    port = B.cyl(round_poly([(0, 55), (70, 52, 100), (147, 41, 36), (151, -4, 60), (142, -43, 36), (70, -55, 100), (0, -61)], closed=False))
    bottom = B.cut(lambda x, z: interp(x, [-150, -100, -60, -20, 20, 70, 175], [-92, -95, -103, -115, -124, -128, -124]))
    op = Outline(R, port, False, into=(-20, 20), hmax=16, turn=15); ob = Outline(R, bottom, False, into=(0, 20), hmax=20, turn=22)
    # ---- upright slots of the chin bar: one in the middle, three on each side; two exhaust slots at the back
    y0, y1, w = -105.5, -76.5, 8.4
    h.vent(B.cyl(round_poly([(0, y1), (w / 2, y1, 2.6), (w / 2, y0, 2.6), (0, y0)], closed=False)), closed=False, into=(20, -40), depth=12, hmax=30, turn=48, draft=1.2, nmin=6)
    for s in (17, 34, 51): h.vent(B.cyl(round_poly([(s - w / 2, y1), (s + w / 2, y1), (s + w / 2, y0), (s - w / 2, y0)], 2.6)), depth=12, draft=1.2, turn=50, hmax=30)
    h.vent(B.rear(capsule2d(26, 8) + [34, 88]), depth=11, draft=1.5, turn=34, hmax=30)
    # ---- lettering on the jaw
    c = B.side([(-28, -62)]); X0 = B.P(c)[0]; L = B.local(c, -3)
    h.patch('txt', L(round_poly([(-52, -20), (52, -20), (52, 21), (-52, 21)], 0)), (X0, (1, -.05, 0), (.05, 1, 0)), (560, 850, 2.9))
    h.close_shell(ob, op, size=20); print('  shell', h.shell_tris, 'half', len(m.F))
    h.inside_full(ob, op, chin=((68, -84, 0), (86, 56, 84)))
    # ---- one-piece snap-on peak: flange that hugs the brow and an arched sheet, three press studs
    line = lambda z: 77 - 20 * (z / 92.0) ** 2             # height of the fold on the brow

    def Fp(p):
        x, y, z = p[..., 0], p[..., 1], np.abs(p[..., 2]); return (y - (line(z * interp(x, [110, 210], [1, .80])) + 0.075 * (x - 118) - 0.0011 * np.maximum(x - 118, 0) ** 2)) * 0.96
    T = Tunnel(Fp, 0, 1.4, lo=(20, -60), hi=(240, 140), step=1.0); h.T = T
    out = round_poly(mix_q((T.top([(206, 0)]), 0), (T.top([(203, 34), (190, 71)]), (60, 20)), (T.top([(118, 90), (66, 97), (72, 84), (104, 44), (112, 0)]), (60, 7, 10, 30, 0))), closed=False)
    pk = h.rect(12, 766, 1.7, (62, 0)); h.charts.append((T, pk, (62, 0), (208, 82), 4.0)); black = ('BLACK', lambda q: bk('grain', q[:, 0], 10 + 0 * q[:, 0]))
    plate(m, T, out, 2.4, ('PAINT', pk.uv), black, closed=False, into=(150, 20), bevel=0.8, size=22, hmax=16, turn=24, bot_size=60, bend=30)
    S3 = Offset(B, 3.2); fl = B.cyl(round_poly([(0, 96), (20, 95, 9), (31, 82, 12), (72, 75, 40), (82, 88, 9), (104, 84, 9), (111, 66, 6), (90, 60, 40), (0, 71)], closed=False)); lo, hi = fl.min(0) - 2, fl.max(0) + 2
    fr = h.rect(330, 778, 3.3, (lo[0], lo[1])); h.charts.append((S3, fr, lo, hi, 2.0)); plate(h.ml, S3, fl, 2.6, ('PAINT', fr.uv), black, closed=False, into=B.cyl([(30, 74)])[0], bevel=0.8, size=22, hmax=14, turn=26, bot_size=60)
    print('  flange px', fr(lo[None])[0], fr(hi[None])[0]); snap(h.mc, *(f(B.cyl([(0, 86)]))[0] for f in (S3.P, S3.N))); snap(m, *(f(B.cyl([(93, 77)]))[0] for f in (S3.P, S3.N)))
    # ---- paint: three hoops around the dome, two around the jaw, light grille
    P, C = h.paint, B.cyl; rp = lambda pts, r=0: C(round_poly(pts, r, closed=False)); low = [(-100, -30), (-90, -80), (-30, -105), (50, -105), (105, -70)]
    band = lambda a, b, s0=0, s1=408: np.vstack([rp([(s0, a), (s1, a)]), rp([(s1, b), (s0, b)])])
    h.fill('R', band(52, 28)); h.fill('G', band(68, 56)); h.fill('B', band(78, 72))
    lane = lambda a, b: B.top([(x, a) for x in np.linspace(-131, 112, 60)] + [(x, b) for x in np.linspace(112, -131, 60)])          # racing stripes over the crown
    h.fill('G', lane(0, 14)); h.fill('B', lane(17.5, 20)); P.mark('R', (0, 0), 12.5, 0, lambda p: h.tq(B.rear(np.c_[p[:, 0], p[:, 1] * 0.7 + 97])), half=True, over='G')
    h.fill('R', np.vstack([rp([(0, -33), (408, -33)]), low])); h.fill('G', band(-31, -26)); h.fill('G', band(-117, -122)); h.fill('R', h.grow(grille), 0.3, 0)
    h.clear(); h.island('txt', 'R'); P.text('G', 'KEÇİ', (0, 0), 25, tf=h.patch_tf('txt'), stretch=1.12)
    P.poly('R', pk(np.array([(60, -5), (240, -5), (240, 100), (60, 100)]))); P.poly('R', fr(np.array([lo, (hi[0], lo[1]), hi, (lo[0], hi[1])])))
    tp = lambda xz: pk(T.top(xz)); P.poly('R', tp(round_poly([(178, 0), (178, 90), (187, 90), (187, 0)], 0)), 0); P.poly('G', tp(round_poly([(192, 0), (192, 90), (215, 90), (215, 0)], 0)))
    h.finish(not quick)
    return h


from gear_head_helmets2 import ALL2
from gear_head_keci import ALL3
ALL = dict(helmet_yaris=yaris, helmet_retro=retro, **ALL2, **ALL3)
