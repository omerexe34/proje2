"""Helmets, second part: ultra-light enduro full-face and the two open lids. Millimetres, game axes."""
from gear_head_base import *
from gear_head_race import LOW, facets, over, tops
from gear_head_tex import hexdist, noise


def H():
    import gear_head_helmets as g; return g


def shell_mm(h, step=2.0):
    """Atlas-wide local coordinates on the shell in mm: along (around the side axis) and across (distance from the symmetry plane)."""
    n = 1024; yy, xx = np.mgrid[0:n, 0:n]; qx, qy = (xx + .5 - h.CX) / h.K, (h.CY - yy - .5) / h.K; th = np.hypot(qx, qy); return np.arctan2(qy, qx) * 116.0, (90 - th) * 2.36, th


def region(h, polys):
    """Soft 0..1 atlas mask of domain polygons."""
    from PIL import Image, ImageDraw
    im = Image.new('L', (2048, 2048), 0); d = ImageDraw.Draw(im)
    for q in polys: d.polygon([tuple(p) for p in h.tq(q) * 2], fill=255)
    return np.asarray(im.resize((1024, 1024), Image.BOX), np.float32) / 255


# ================================================================================================================== hafif
def hafif(quick=False):
    """Light vented full-face: skeleton shell over exposed honeycomb foam (second colour), slim see-through chin bar, short two-part peak."""
    yc = lambda x: -84 + 0.10 * (172 - x)

    def F(p):
        x, y, z = p[..., 0], p[..., 1], np.abs(p[..., 2])
        dome = facets(p, (-12, 10), (143, 124, 125), (2.2, 2.15), ((0, 1.0), (44, .985), (92, 1.0), (136, 1.0)), w=.62, k=.05, lift=.10, S=125); nape = sell(p, (-46, -36, 0), (104, 78, 103), 2.6)
        u = y - yc(x); w = se2(x - 20, z, 156, 105, 1.62); chin = smax(smax(w, 0.86 * w - 0.51 * u - 3, 6), -u - 31, 10); chin = smax(chin, u - 52, 26); return smin(smin(dome, nape, 44), chin, 32)
    h = Helm('helmet_hafif', F, rough=0.30); B, R, m, V = h.B, h.R, h.m, h.vent
    # ---- foam panels: long blades that widen towards the back
    pn = [tops(B, (106, 9, 4), (50, 9), (-40, 10, 60), (-108, 9, 5), (-116, 31, 6), (-52, 41, 30), (40, 36), (100, 26, 6)),
          tops(B, (84, 46, 5), (30, 49), (-40, 53, 60), (-108, 42, 5), (-102, 63, 8), (-40, 80, 40), (30, 78), (66, 68, 8)),
          B.side(round_poly([(-22, 46, 4), (-84, 56, 40), (-132, 47, 5), (-138, 28, 5), (-92, 28, 40), (-50, 30, 6)])),
          B.side(round_poly([(-48, -28, 5), (-100, -26, 40), (-137, -26, 5), (-132, -48, 5), (-98, -58, 30), (-66, -52, 6)]))]
    for q in pn: R.add(q, 5.2, 2.8, hmax=28, turn=36)
    port = B.cyl(round_poly([(0, 56), (70, 53, 90), (148, 41, 18), (154, -6, 36), (141, -45, 18), (70, -56, 90), (0, -61)], closed=False))
    bottom = B.cut(lambda x, z: interp(x, [-150, -100, -60, -20, 20, 70, 120, 172], [-86, -90, -97, -103, -105, -106, -107, -108]))
    op = Outline(R, port, False, into=(-20, 20), hmax=18, turn=18); ob = Outline(R, bottom, False, into=(0, 20), hmax=22, turn=24)
    # ---- vents: walls show the foam colour
    fw = h.foam_uv(892, 770, 124, 44); k = dict(wallpaint=fw, depth=13.5, draft=2.0, hmax=28, turn=64); K2 = {**k, 'depth': 12}
    for a, b, c, d in ((94, 58, 12, 27), (46, 4, 13, 31), (-8, -52, 14, 35), (-64, -102, 13, 34)): V(tops(B, (a, c, 4), (b, c, 4), (b - 9, d, 5), (a - 9, d - 2 if a < 90 else d - 5, 5)), **k)
    for a, b, c, d in ((68, 34, 52, 72), (20, -24, 55, 75), (-38, -84, 55, 72)): V(tops(B, (a, c - 1, 4), (b, c, 4), (b - 10, d, 5), (a - 12, d + 1, 5)), **k)
    V(B.side(round_poly([(-50, 45, 3), (-80, 51, 3), (-94, 33, 3), (-62, 33.5, 3)])), **k); V(B.side(round_poly([(-94, 51, 3), (-122, 45.5, 3), (-129, 32, 3), (-106, 32, 3)])), **{**k, 'depth': 14})
    V(B.rear(round_poly([(9, 30, 3), (9, 55, 4), (36, 57, 5), (50, 34, 5)])), depth=16, hmax=28, turn=60); V(B.side(round_poly([(-66, -33, 3), (-96, -31, 3), (-90, -50, 3), (-74, -48.5, 3)])), **K2); V(B.side(round_poly([(-107, -31, 3), (-130, -31, 3), (-127, -44, 3), (-101, -50, 3)])), **K2)
    V(B.front(round_poly([(10, 65, 4), (13, 81, 4), (38, 77, 4), (53, 63, 4)])), depth=12, hmax=28, turn=60)
    # ---- open chin bar
    h.window(B.front(round_poly([(7, -72, 3), (40, -70, 4), (56, -78, 6), (44, -96, 5), (7, -98, 3)]))); h.window(B.side(round_poly([(130, -71, 4), (86, -62, 5), (66, -72, 5), (80, -91, 5), (118, -96, 4)])))
    h.close_shell(ob, op, size=40); print('  shell', h.shell_tris, 'half', len(m.F))
    h.inside_full(ob, op, size=58, top=117, chin=((66, -84, 0), (92, 50, 90)), strap=False); h.chin_strap([(6, -86, 84), (16, -101, 77), (30, -117, 60), (42, -128, 31), (45, -130.5, 0)], 19, buckle=0.72); print('  inside', len(h.mi.F))
    # ---- short peak: blade with one slot, centre sheet
    XS = [50, 90, 130, 188]; ZU = [([0] * 4, [71, 74, 77, 79]), ([40, 37, 33, 27], [64, 68, 73, 76]), ([84, 77, 65, 50], [45, 52, 61, 69]), ([113, 107, 94, 74], [12, 18, 32, 51]), ([121, 116, 103, 82], [-30, -30, -18, 8])]
    T, pk = H().visor(h, XS, ZU, [('t', 178, 0, 0), ('t', 186, 12, 5), ('t', 181, 38, 7), ('t', 160, 66, 7), ('s', 118, 92, 40), ('s', 88, 70, 60), ('s', 66, 53, 12), ('s', 53, 57, 9), ('s', 58, 78, 14), ('t', 78, 62, 12), ('t', 90, 30, 12), ('t', 86, 0, 0)], tilt=6, piv=(62, 60),
                      win=[[('t', 108, 21, 4), ('t', 146, 18, 5), ('t', 134, 41, 5), ('t', 104, 49, 5)]], into=(130, 50), size=36, hmax=30, s=1.7)
    over(h, T, pk, round_poly([*[(*T.top([(x, z)])[0], r) for x, z, r in ((88, 0, 0), (91, 14, 4), (130, 14, 30), (164, 7, 3), (154, 0, 0))]], closed=False), off=3.2, t=2.2, into=(110, 4)); H().bolts(h, T, (65, 61), None, 6.5)
    # ---- paint: 1 = foam and dark blades, 2 = slashes, 3 = keylines
    P, C = h.paint, B.cyl; b, z, f = h.blade, h.zone, h.flat; Q_, K_ = .24, .46
    foam = region(h, [h.grow(q, -2.8) for q in pn]); a, bb, th = shell_mm(h); d = hexdist(a, bb, 8.6); cell = sstep(0.35, 1.25, d) * foam
    low = lambda ch, pts, r: z(ch, np.vstack([C(round_poly(pts, 0, closed=False)), LOW]), r)
    low('G', [(0, -66), (90, -64), (150, -50), (190, -16), (268, 8), (226, -20), (300, -52), (412, -58)], Q_); low('R', [(0, -72), (90, -70), (150, -58), (188, -26), (244, -8), (212, -30), (290, -62), (412, -68)], K_)
    b('B', [(196, -34), (276, -60), (204, -40)], Q_); b('B', [(300, -66.5), (412, -71.5), (412, -74), (296, -70)], Q_)
    b('G', [(18, 96), (-60, 84), (-140, 58), (-60, 77)], Q_, B.side); b('R', [(40, 93), (-20, 86), (-96, 72.5), (-20, 82)], K_, B.side)
    b('R', [(166, 32), (250, 24), (412, 24), (412, 6), (330, 10), (240, 12), (176, 22)], K_); b('G', [(170, 20), (240, 9.5), (330, 7.5), (412, 3), (412, -1.5), (330, 4), (240, 5.5)], Q_)
    b('G', [(112, 0), (112, 5.6), (-112, 6.6), (-112, 0)], Q_, B.top); b('R', [(112, 0), (112, 2.4), (-112, 3.6), (-112, 0)], K_, B.top)
    for q in pn: z('R', h.grow(q, 1.3), 0.86)
    h.clear(); box = [(888, 766), (1020, 766), (1020, 818), (888, 818)]; P.poly('R', box); P.poly('rough', box, 225); P.mm = 1 / 2.07; P.h -= (2.0 * cell).astype(np.float32); P.h[766:818, 888:1020] += 0.16 * noise((52, 132), 1.6, 4).astype(np.float32)
    tp = lambda xz: pk(T.top(np.asarray(round_poly(xz, 0)))); f('R', pk(np.vstack([T.side(round_poly([(48, 52), (88, 66), (120, 86)], 0, closed=False)), T.top([(150, 60)]), [(230, 60), (200, 160), (90, 200), (40, 200)]])), K_)
    f('G', tp([(96, 58), (134, 44), (196, 12), (196, 26), (160, 48), (108, 72)]), Q_); f('B', tp([(112, 72.5), (160, 51), (196, 29), (196, 31), (160, 54)]), Q_)
    f('G', tp([(84, 0), (88, 17), (130, 17), (170, 9), (170, 0)]), Q_); f('R', tp([(84, 0), (88, 10), (130, 10), (158, 4), (156, 0)]), K_)
    h.mark('G', B.side([(-30, -72)]), 8.5); h.finish(not quick); h.ao *= (1 - 0.55 * cell); return h


# ================================================================================================================== enduro
def enduro(quick=False):
    """Trail half shell: deep faceted rear, raked vents in two sunken channels, wrap-around exhaust, two-part peak, fit dial, Y-straps with buckle."""
    def F(p):
        dome = facets(p, (-13, 13), (139, 118, 118), (2.2, 2.15), ((0, 1.0), (44, .985), (92, 1.0), (134, 1.0)), w=.66, k=.05, lift=.10, S=118); rear = sell(p, (-60, -10, 0), (91, 76, 104), 2.6); return smin(dome, rear, 38)
    h = Helm('helmet_enduro', F, rough=0.32); B, R, m, V = h.B, h.R, h.m, h.vent
    # ---- sculpted channels
    R.add(tops(B, (108, 8, 4), (40, 10), (-50, 11, 60), (-124, 8, 5), (-128, 31, 6), (-52, 40, 40), (40, 36), (100, 26, 6)), 5.0, 3.0, hmax=28, turn=36)
    ch = B.side(round_poly([(82, 57, 4), (28, 77, 40), (-44, 84, 40), (-112, 64, 5), (-120, 40, 5), (-54, 50, 60), (20, 48)])); R.add(ch, 4.6, 3.0, hmax=28, turn=36)
    tail = B.cyl(round_poly([(250, 23, 4), (330, 31, 20), (424, 32), (424, -34), (330, -30, 20), (276, -14, 8)], 0)); R.add(tail, -3.6, 2.8, hmax=26, turn=34)
    edge = B.cyl(round_poly([(0, 54), (62, 52, 60), (118, 40.5, 30), (152, 19, 24), (196, 8, 40), (232, 5, 24), (262, -12, 28), (292, -44, 26), (340, -51, 40), (408, -52)], closed=False)); ob = Outline(R, edge, False, into=(0, 40), hmax=18, turn=18)
    # ---- vents
    k = dict(depth=12.5, draft=2.2, hmax=28, turn=62)
    for a, b, c, d in ((95, 58, 12, 27), (44, 2, 13, 31), (-10, -54, 14, 35), (-68, -112, 13, 32)): V(tops(B, (a, c, 4), (b, c, 4), (b - 9, d, 5), (a - 9, d - 2 if a < 90 else d - 4, 5)), **k)
    V(B.side(round_poly([(66, 58, 3), (32, 70, 4), (18, 55, 4), (52, 51, 3)])), **k); V(B.side(round_poly([(19, 73, 4), (-26, 78, 4), (-42, 57, 4), (5, 55, 4)])), **k); V(B.side(round_poly([(-40, 78, 4), (-84, 70.5, 4), (-101, 49, 4), (-55, 56.5, 4)])), **k)
    V(B.rear(round_poly([(8, 24, 3), (8, -2, 3), (38, -2, 5), (56, 22, 5)])), **k); V(B.rear(round_poly([(8, -11, 3), (8, -26, 3), (40, -25, 5), (52, -10, 5)])), **{**k, 'depth': 11})
    h.close_shell(ob, None, size=36); print('  shell', h.shell_tris, 'half', len(m.F))
    h.inside_open(ob, size=44); h.y_straps((50, 34), (-66, -2), (-2, -60)); h.retention(y=-40, dial=-64); print('  inside', len(h.mi.F))
    # ---- adjustable peak
    XS = [50, 90, 130, 190]; ZU = [([0] * 4, [66, 69, 72, 74]), ([41, 38, 33, 27], [58, 62, 68, 71]), ([86, 78, 65, 50], [39, 45, 55, 64]), ([110, 104, 91, 72], [9, 14, 27, 46]), ([118, 113, 100, 80], [-30, -30, -18, 6])]
    T, pk = H().visor(h, XS, ZU, [('t', 180, 0, 0), ('t', 188, 12, 5), ('t', 183, 38, 7), ('t', 162, 65, 7), ('s', 122, 87, 40), ('s', 90, 66, 60), ('s', 70, 50, 10), ('s', 58, 53, 8), ('s', 64, 70, 14), ('t', 84, 64, 14), ('t', 98, 34, 14), ('t', 94, 0, 0)], tilt=3, piv=(66, 56),
                      win=[[('t', 118, 22, 4), ('t', 150, 19, 5), ('t', 138, 42, 5), ('t', 112, 50, 5)]], into=(130, 50), size=34, hmax=30, s=1.7, t=2.4)
    over(h, T, pk, round_poly([*[(*T.top([(x, z)])[0], r) for x, z, r in ((96, 0, 0), (99, 14, 4), (134, 14, 30), (168, 7, 3), (158, 0, 0))]], closed=False), off=3.2, t=2.2, into=(120, 4)); H().bolts(h, T, (69, 57.5), None, 6.5)
    # ---- paint: 1 = channels, tail and dark blades, 2 = slashes, 3 = keylines
    P, C = h.paint, B.cyl; b, z, f = h.blade, h.zone, h.flat; Q_, K_ = .26, .5
    b('G', [(120, 36), (176, 40), (262, 27), (340, 36), (412, 38), (412, 34), (340, 31), (264, 14), (182, 28), (130, 24)], Q_); b('R', [(128, 24), (182, 27.5), (264, 13), (290, -60), (196, -10), (120, 0)], K_); b('B', [(150, 21.5), (196, 22), (258, 9), (196, 18.5)], Q_)
    b('G', [(40, 100), (-40, 95), (-134, 62), (-40, 88)], Q_, B.side); b('B', [(10, 91), (-40, 86.5), (-104, 70), (-40, 84.5)], Q_, B.side)
    b('-', [(-10, 60), (70, 57), (124, 44), (124, 36), (62, 48), (-10, 50)], Q_); b('G', [(-10, 57.5), (62, 55), (116, 45), (116, 42), (62, 52), (-10, 54.5)], Q_)
    b('G', [(112, 0), (112, 5), (-126, 5.6), (-126, 0)], Q_, B.top); b('R', [(112, 0), (112, 2.2), (-126, 3), (-126, 0)], K_, B.top)
    z('R', h.grow(R.reg[0]['Q']), .6); z('R', h.grow(ch), .6); z('R', h.grow(tail, 1.0), K_)
    b('G', [(262, 21.5), (330, 28), (412, 29), (412, 26), (330, 24.5)], Q_); b('-', [(288, -20), (330, -26), (412, -29), (412, -33), (330, -30.5)], Q_); h.halftone('G', C([(330, 6)])[0], C([(258, 14)])[0], .9, .1, 4.2, C(round_poly([(256, 18), (332, 24), (332, -24), (282, -12)], 0)))
    h.edge_groove(ob, 8, cut=lambda X: X[:, 0] < 120); h.clear()
    tp = lambda xz: pk(T.top(np.asarray(round_poly(xz, 0)))); f('R', pk(np.vstack([T.side(round_poly([(40, 44), (90, 62), (124, 84)], 0, closed=False)), T.top([(152, 60)]), [(230, 60), (200, 160), (100, 200), (20, 200)]])), K_)
    f('G', tp([(104, 58), (138, 45), (198, 12), (198, 26), (162, 48), (112, 72)]), Q_); f('B', tp([(116, 72.5), (162, 51), (198, 29), (198, 31), (162, 54)]), Q_)
    f('G', tp([(92, 0), (96, 17), (134, 17), (174, 9), (174, 0)]), Q_); f('R', tp([(92, 0), (96, 10), (134, 10), (162, 4), (160, 0)]), K_)
    h.mark('G', B.side([(-52, 22)]), 8.0); h.finish(not quick); return h


# ================================================================================================================== pist
def pist(quick=False):
    """Dirt-jump and skate lid: smooth round shell, 11 round vents, thin rim trim, stickers."""
    def F(p):
        dome = sell(p, (-12, 10, 0), (139, 120, 119), (2.2, 2.05, 2.15)); rear = sell(p, (-52, -6, 0), (96, 64, 110), 2.4); return smin(dome, rear, 60)
    h = Helm('helmet_pist', F, rough=0.5); B, R, m, V = h.B, h.R, h.m, h.vent
    edge = B.cyl(round_poly([(0, 53), (70, 51, 80), (134, 38.5, 50), (178, 14, 40), (222, 2, 50), (256, -4, 40), (290, -30, 50), (340, -39, 60), (408, -40)], closed=False)); ob = Outline(R, edge, False, into=(0, 40), hmax=15, turn=15)
    el = lambda c, a, b: np.array([(c[0] + a * math.cos(t), c[1] + b * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 49)[:-1]]); k = dict(depth=13, draft=2.6, hmax=9, turn=25, bevel=2.0, lip=3.4, fine=True)
    for c, a, b in (((78, 27), 12.5, 10.5), ((30, 52), 15, 10.5), ((-36, 55), 15, 10.5), ((-88, 32), 12.5, 10.5)): V(B.top(el(c, a, b)), **k)
    V(B.rear(el((28, 45), 13, 10)), **{**k, 'depth': 13}); t = np.linspace(math.pi / 2, -math.pi / 2, 25); V(B.top(np.c_[-4 + 17 * np.sin(t), 11 * np.cos(t)]), closed=False, into=B.top([(-4, 50)])[0], **k)
    c = B.side([(-27, 55)]); X0 = B.P(c)[0]; L = B.local(c, 0); h.patch('txt', L(round_poly([(-41, -23), (20, -23), (41, -11), (41, 24), (-41, 24)], 0)), (X0, (1, 0, 0), (0, 1, 0)), (560, 860, 3.2))
    h.close_shell(ob, None, size=18); print('  shell', h.shell_tris, 'half', len(m.F))
    h.inside_open(ob, size=44); h.y_straps((44, 30), (-64, -4), (-2, -60)); print('  inside', len(h.mi.F))
    # ---- paint: 1 = sticker plates and rim line, 2 = second sticker colour, 3 = white
    P, C = h.paint, B.cyl; tf = h.patch_tf('txt'); h.island('txt')
    rr = lambda cx, cy, w, hh, r, a=0: (lambda q: np.stack([cx + q[:, 0] * math.cos(a) - q[:, 1] * math.sin(a), cy + q[:, 0] * math.sin(a) + q[:, 1] * math.cos(a)], 1))(round_poly([(-w / 2, -hh / 2), (w / 2, -hh / 2), (w / 2, hh / 2), (-w / 2, hh / 2)], r))
    cir = lambda cx, cy, r: np.array([(cx + r * math.cos(t), cy + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 65)[:-1]])
    st = lambda q, c, ro=0.22: (P.poly(c, q, 255, tf), P.poly('rough', q, int(ro * 255), tf))
    st(cir(-18.5, -1.2, 18.8), 'B'); st(cir(-18.5, -1.2, 17.3), 'R'); P.poly('B', cir(-18.5, -1.2, 17.3), 0, tf); P.mark('G', (-18.5, -1.7), 12.7, 0, tf)
    def band(z0, z1): x = np.linspace(112, -128, 40); return B.top(np.vstack([np.c_[x, np.full(40, z0)], np.c_[x[::-1], np.full(40, z1)]]))
    h.fill('R', band(0, 12.5), 0.3); h.fill('B', band(14.0, 16.4), 0.3)          # rally stripes over the crown
    disc = lambda r: B.rear(np.array([(max(0.0, r * math.sin(t)), 80 + 0.74 * r * math.cos(t)) for t in np.linspace(0, math.pi, 49)]))          # big sticker on the back of the crown
    h.fill('B', disc(23.5), 0.22); h.fill('B', disc(21.5), 0.22, 0); h.fill('R', disc(21.5), 0.22); h.fill('G', disc(14.0), 0.22); h.fill('G', disc(7.0), 0.22, 0)
    a = 7 * RAD; st(rr(21, 4.4, 34, 13.5, 3, a), 'B'); st(rr(21, 4.4, 32, 11.5, 2.2, a), 'G'); P.poly('B', rr(21, 4.4, 32, 11.5, 2.2, a), 0, tf); [P.poly('R', np.array([(u, -4.2), (u + 3.6, -4.2), (u + 6.6, 4.2), (u + 3, 4.2)]) @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + (21, 4.4), 255, tf) for u in (-14.5, -7.5, -.5, 6.5)]; P.cut('G', 'R')
    st(rr(16, -11.2, 23, 8, 1.5, -5 * RAD), 'B'); [P.poly('B', np.array([(6, -12.6 + v), (26 - 5 * v / 3, -14.3 + v), (26 - 5 * v / 3, -13.3 + v), (6, -11.6 + v)]), 0, tf) for v in (0, 2.4)]
    h.fill('R', C(round_poly([(-10, 57), (70, 55, 80), (134, 44, 50), (178, 22, 40), (222, 10, 50), (256, 4, 40), (290, -22, 50), (340, -31, 60), (420, -32), (420, -28.5), (340, -27.5, 60), (290, -18.5, 50), (256, 7.5, 40), (222, 13.5, 50), (178, 25.5, 40), (134, 47.5, 50), (70, 58.5, 80), (-10, 60.5)], 0)), 0.4)
    h.finish(not quick); return h


ALL2 = dict(helmet_hafif=hafif, helmet_enduro=enduro, helmet_pist=pist)
