"""Helmets, second part: ultra-light enduro full-face and the two open lids. Millimetres, game axes."""
from gear_head_base import *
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
    """Ultra-light enduro full-face: skeleton shell over exposed honeycomb foam (second colour), slim see-through chin bar, short peak."""
    yc = lambda x: -84 + 0.07 * (172 - x)

    def F(p):
        x, y, z = p[..., 0], p[..., 1], np.abs(p[..., 2])
        dome = sell(p, (-12, 10, 0), (143, 125, 126), (2.1, 2.15, 2.1)); nape = sell(p, (-44, -36, 0), (104, 78, 105), 2.4)
        u = y - yc(x); chin = smax(smax(se2(x - 20, z, 152, 105, 1.85), -u - 31, 13), u - 52, 26); return smin(smin(dome, nape, 52), chin, 34)
    h = Helm('helmet_hafif', F, rough=0.42); B, R, m, V = h.B, h.R, h.m, h.vent
    # ---- foam panels
    pn = [B.top(round_poly([(104, 10, 5), (50, 10, 60), (-40, 10, 60), (-106, 10, 6), (-112, 28, 9), (-40, 37, 90), (40, 37, 90), (97, 31, 9)])),
          B.top(round_poly([(86, 47, 7), (30, 52, 60), (-40, 52, 60), (-104, 41, 8), (-98, 66, 12), (-40, 82, 80), (26, 82, 80), (70, 72, 12)])),
          B.side(round_poly([(-34, 47, 9), (-84, 53, 40), (-128, 42, 8), (-137, 25, 7), (-92, 27, 40), (-46, 30, 9)])),
          B.side(round_poly([(-62, -30, 8), (-100, -27, 40), (-136, -25, 6), (-134, -44, 7), (-98, -54, 30), (-72, -54, 9)]))]
    for q in pn: R.add(q, 4.6, 2.6, hmax=26, turn=36)
    port = B.cyl(round_poly([(0, 56), (70, 53, 90), (148, 41, 24), (154, -6, 44), (141, -45, 22), (70, -56, 90), (0, -61)], closed=False))
    bottom = B.cut(lambda x, z: interp(x, [-150, -100, -60, -20, 20, 70, 120, 172], [-88, -91, -96.5, -100, -101.5, -103.5, -105, -106]))
    op = Outline(R, port, False, into=(-20, 20), hmax=17, turn=18); ob = Outline(R, bottom, False, into=(0, 20), hmax=20, turn=24)
    # ---- vents: walls show the foam colour
    fw = h.foam_uv(892, 770, 124, 44); k = dict(wallpaint=fw, depth=13.5, draft=2.0, hmax=24, turn=64)
    for a, b in ((92, 60), (46, 8), (-6, -46), (-60, -96)): V(B.top(round_poly([(a, 14, 5), (b, 14, 5), (b + (4 if b > 0 else 0), 30 - (4 if b < -90 or a > 90 else 0), 6), (a - 2, 31 - (5 if a > 90 else 0), 6)])), **k)
    for a, b in ((68, 36), (20, -20), (-36, -80)): V(B.top(round_poly([(a, 56 - (2 if b < -70 else 0), 5), (b, 56 - (8 if b < -70 else 0), 5), (b + 2, 72 - (6 if b < -70 else 0), 7), (a - 4, 76 - (6 if a > 60 else 0), 7)])), **k)
    V(B.side(round_poly([(-54, 46, 4), (-82, 48.5, 4), (-90, 33, 4), (-60, 34, 4)])), **k); V(B.side(round_poly([(-94, 48, 4), (-120, 41.5, 4), (-126, 30, 4), (-99, 33, 4)])), **{**k, 'depth': 14})
    V(B.rear(round_poly([(9, 32, 4), (9, 56, 5), (38, 55, 6), (44, 37, 6)])), depth=16); V(B.side(round_poly([(-76, -34.5, 4), (-102, -32.5, 4), (-98, -48, 4), (-80, -48.5, 4)])), **{**k, 'depth': 12}); V(B.side(round_poly([(-111, -32, 4), (-128, -30.5, 4), (-127, -40.5, 4), (-107, -46, 4)])), **{**k, 'depth': 12})
    V(B.front(round_poly([(12, 64, 4), (13, 78, 5), (39, 76, 6), (47, 64, 5)])), depth=12)
    # ---- open chin bar
    h.window(B.front(round_poly([(8, -71, 4), (40, -70, 6), (54, -76, 8), (47, -94, 6), (8, -96, 4)]))); h.window(B.side(round_poly([(128, -70, 5), (90, -65, 7), (78, -73, 7), (86, -89, 6), (122, -94, 6), (134, -86, 6)])))
    c = B.side([(-2, -56)]); X0 = B.P(c)[0]; L = B.local(c, -3); h.patch('txt', L(round_poly([(-46, -17), (46, -17), (46, 17), (-46, 17)], 0)), (X0, (1, -.05, 0), (.05, 1, 0)), (560, 850, 3.1))
    h.close_shell(ob, op, size=34); print('  shell', h.shell_tris, 'half', len(m.F))
    h.inside_full(ob, op, size=52, top=117, chin=((66, -84, 0), (92, 50, 90)), strap=False); h.chin_strap([(6, -86, 84), (16, -101, 77), (30, -117, 60), (42, -128, 31), (45, -130.5, 0)], 19, buckle=0.72); print('  inside', len(h.mi.F))
    # ---- short peak
    XS = [50, 90, 130, 180]; ZU = [([0] * 4, [71, 72, 73, 72]), ([42, 39, 35, 30], [64, 66, 69, 70]), ([84, 77, 66, 54], [46, 52, 59, 64]), ([113, 107, 95, 78], [14, 20, 32, 47]), ([121, 116, 104, 86], [-30, -30, -18, 6])]
    T, pk = H().visor(h, XS, ZU, [('t', 176, 0, 0), ('t', 171, 34, 60), ('t', 158, 66, 14), ('s', 124, 91, 70), ('s', 88, 69, 60), ('s', 66, 53, 12), ('s', 53, 57, 9), ('s', 58, 78, 14), ('t', 80, 62, 14), ('t', 92, 34, 16), ('t', 90, 0, 0)], tilt=5, piv=(62, 60),
                      win=[[('t', 103, 12, 6), ('t', 140, 11, 6), ('t', 133, 34, 7), ('t', 107, 40, 7)]], into=(130, 50), size=30, s=1.7)
    H().bolts(h, T, (65, 61), None, 6.5)
    # ---- paint: 1 = foam, 2 = accents, 3 = logos
    P, C = h.paint, B.cyl; rp = lambda pts, r=0: C(round_poly(pts, r, closed=False)); low = [(-100, -30), (-90, -80), (-30, -105), (50, -105), (105, -70)]
    foam = region(h, [h.grow(q, -2.8) for q in pn]); a, b, th = shell_mm(h); d = hexdist(a, b, 8.6); cell = sstep(0.35, 1.25, d) * foam
    for q in pn: h.fill('R', h.grow(q, 1.3), 0.86)
    P.poly('R', [(888, 766), (1020, 766), (1020, 818), (888, 818)]); P.poly('rough', [(888, 766), (1020, 766), (1020, 818), (888, 818)], 225); P.mm = 1 / 2.07; P.h -= (2.0 * cell).astype(np.float32); P.h[766:818, 888:1020] += 0.16 * noise((52, 132), 1.6, 4).astype(np.float32)
    h.fill('G', np.vstack([rp([(0, -99), (60, -98), (130, -92), (178, -84), (230, -72), (262, -76), (300, -64), (408, -66)]), low]), 0.5)
    h.fill('G', C(round_poly([(420, 97), (350, 89), (292, 73), (236, 62), (300, 66), (356, 73), (420, 61)], 0)), 0.42); h.fill('B', C(round_poly([(420, 57.5), (356, 69.5), (300, 63), (262, 58.5), (300, 60.5), (356, 66), (420, 54)], 0)), 0.42)
    P.mark('R', (0, 0), 14, 0, lambda p: h.tq(B.rear(np.c_[p[:, 0], p[:, 1] * 0.75 + 79.5])), half=True, over='G')
    h.fill('G', C(round_poly([(158, 17), (236, 18.5), (330, 21), (430, 19), (430, -9), (352, -12), (322, 2), (262, -9), (186, -13), (214, 1), (163, 6)], 0)), 0.42)
    h.fill('B', C(round_poly([(166, 3), (207, -2.5), (178, -14.5), (262, -11.5), (320, -1.0), (350, -14.0), (430, -11.5), (430, -14), (347, -16.0), (318, -4), (263, -14), (166, -17), (196, -4)], 0)), 0.42)
    h.clear(); P.poly('R', [(888, 766), (1020, 766), (1020, 818), (888, 818)]); P.poly('rough', [(888, 766), (1020, 766), (1020, 818), (888, 818)], 225); h.island('txt'); P.text('B', 'KEÇİ', (0, 0), 21, tf=h.patch_tf('txt'), stretch=1.1)
    tp = lambda xz: pk(T.top(xz)); P.poly('G', tp(round_poly([(150, 0), (160, 90), (190, 90), (190, 0)], 0))); P.mark('R', (0, 0), 9.5, 0, lambda p: pk(T.top(np.c_[160 - p[:, 1], p[:, 0]])), half=True, over='G')
    h.finish(not quick); h.ao *= (1 - 0.55 * cell); return h


# ================================================================================================================== enduro
def enduro(quick=False):
    """Open-face trail helmet: deep rear coverage, 18 vents between sculpted ribs, adjustable peak, fit dial, Y-straps with buckle."""
    def F(p):
        x, y, z = p[..., 0], p[..., 1], np.abs(p[..., 2])
        dome = sell(p, (-13, 14, 0), (138, 117, 118), (2.15, 2.15, 2.1)); rear = sell(p, (-58, -10, 0), (91, 74, 106), 2.4)
        return smin(dome, rear, 46)
    h = Helm('helmet_enduro', F, rough=0.36); B, R, m, V = h.B, h.R, h.m, h.vent
    # ---- sculpted channels
    R.add(B.top(round_poly([(108, 9, 5), (40, 11, 60), (-50, 11, 60), (-122, 9, 6), (-126, 29, 9), (-50, 36, 90), (40, 36, 90), (101, 29, 9)])), 4.2, 3.0, hmax=26, turn=36)
    R.add(B.side(round_poly([(76, 62, 8), (30, 78, 60), (-40, 83, 60), (-104, 62, 9), (-112, 42, 9), (-50, 56, 70), (20, 53, 60), (70, 43, 8)])), 3.8, 3.0, hmax=26, turn=36)
    R.add(B.cyl(round_poly([(262, 20, 8), (330, 26, 30), (420, 27), (420, -30), (330, -27, 30), (284, -14, 14)], 0)), 3.0, 2.6, hmax=24, turn=34)
    edge = B.cyl(round_poly([(0, 54), (62, 52, 60), (118, 40.5, 34), (152, 20, 30), (196, 9, 50), (232, 6, 30), (262, -10, 34), (292, -42, 30), (340, -49, 40), (408, -50)], closed=False))
    ob = Outline(R, edge, False, into=(0, 40), hmax=17, turn=18)
    # ---- vents
    k = dict(depth=12.5, draft=2.2, hmax=24, turn=62)
    for a, b in ((93, 58), (44, 6), (-8, -48), (-62, -104)): V(B.top(round_poly([(a, 14 - (2 if a > 90 else 0), 5), (b, 14 - (2 if b < -90 else 0), 5), (b + 3, 30 - (3 if b < -90 else 0), 6), (a - 3, 30 - (3 if a > 90 else 0), 6)])), **k)
    V(B.side(round_poly([(66, 59, 5), (34, 71, 5), (30, 57, 5), (62, 48, 5)])), **k); V(B.side(round_poly([(20, 74, 5), (-22, 78.5, 5), (-26, 61.5, 5), (16, 59.5, 5)])), **k); V(B.side(round_poly([(-36, 78, 5), (-76, 71.5, 5), (-86, 53, 5), (-41, 60.5, 5)])), **k)
    V(B.rear(round_poly([(9, 20, 4), (10, -4, 5), (40, -2, 6), (46, 19, 5)])), **{**k, 'depth': 13}); V(B.rear(round_poly([(10, -12, 4), (11, -24, 4), (36, -23, 5), (43, -11, 5)])), **{**k, 'depth': 11})
    # ---- lettering above the ear
    c = B.side([(-18, 25.5)]); X0 = B.P(c)[0]; L = B.local(c, 0); h.patch('txt', L(round_poly([(-41, -10.5), (39, -10.5), (39, 11.5), (-41, 11.5)], 0)), (X0, (1, 0, 0), (0, 1, 0)), (560, 850, 3.4))
    h.close_shell(ob, None, size=30); print('  shell', h.shell_tris, 'half', len(m.F))
    h.inside_open(ob, size=44); h.y_straps((50, 34), (-66, -2), (-2, -60)); h.retention(y=-40, dial=-64); print('  inside', len(h.mi.F))
    # ---- adjustable peak
    XS = [50, 90, 130, 180]; ZU = [([0] * 4, [66, 67, 68, 67]), ([44, 40, 35, 30], [58, 60, 64, 65]), ([86, 78, 66, 54], [39, 45, 53, 59]), ([110, 104, 92, 76], [10, 15, 27, 43]), ([118, 113, 101, 84], [-30, -30, -18, 6])]
    T, pk = H().visor(h, XS, ZU, [('t', 178, 0, 0), ('t', 174, 32, 60), ('t', 161, 63, 16), ('s', 126, 85, 70), ('s', 90, 65, 60), ('s', 70, 50, 10), ('s', 58, 53, 8), ('s', 64, 70, 14), ('t', 84, 64, 14), ('t', 100, 38, 18), ('t', 97, 0, 0)], tilt=0, piv=(66, 56),
                      win=[[('t', 112, 0.01, 0)]] if False else (), into=(130, 50), size=30, s=1.7, t=2.4)
    H().bolts(h, T, (69, 57.5), None, 6.5)
    # ---- paint: 1 = channels and rear, 2 = wave, 3 = logos
    P, C = h.paint, B.cyl
    for reg in R.reg: h.fill('R', h.grow(reg['Q']), 0.6)
    h.fill('G', C(round_poly([(96, 34), (130, 36), (188, 52), (250, 51), (300, 36), (420, 44), (420, 30), (300, 25), (250, 42), (190, 44), (128, 24), (96, 20)], 0)), 0.3); P.cut('G', 'R')
    h.fill('G', C(round_poly([(420, 53), (372, 56), (300, 74), (232, 78), (300, 67), (372, 49), (420, 46.5)], 0)), 0.3); h.fill('R', C(round_poly([(420, 57), (372, 60), (318, 75), (270, 82), (318, 80), (372, 68), (420, 65)], 0)), 0.3)
    P.mark('B', (0, 0), 14, 0, lambda p: h.tq(B.rear(np.c_[p[:, 0], p[:, 1] * 0.75 + 71])), half=True)
    h.fill('G', C(round_poly([(-10, 57.5), (62, 55), (116, 45), (116, 42), (62, 52), (-10, 54.5)], 0)), 0.3)
    h.topo('R', B.top([(66, 0), (66, 78), (-120, 78), (-120, 0)]), step=.2, w=.07, scale=46, cut='RGB')          # contour lines of a hiking map over the crown
    h.clear(); h.island('txt'); P.text('B', 'DİK İNİŞ', (0, -2.6), 11.8, tf=h.patch_tf('txt'), stretch=1.04);
    tp = lambda xz: pk(T.top(xz)); P.poly('R', pk(np.vstack([T.side(round_poly([(40, 40), (74, 62), (120, 90), (190, 112)], 0, closed=False)), [(222, 140), (100, 200), (20, 200)]]))); P.poly('G', tp(round_poly([(166, 0), (160, 90), (166, 90), (172, 0)], 0)))
    P.mark('B', (0, 0), 11, 0, lambda p: pk(T.top(np.c_[146 - p[:, 1], p[:, 0]])), half=True)
    h.finish(not quick); return h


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
    h.fill('B', disc(23.5), 0.22); h.fill('B', disc(21.5), 0.22, 0); h.fill('R', disc(21.5), 0.22); P.mark('G', (0, 0), 15.5, 0, lambda p: h.tq(B.rear(np.c_[p[:, 0], p[:, 1] * 0.74 + 79.5])), half=True)
    a = 7 * RAD; st(rr(21, 4.4, 34, 13.5, 3, a), 'B'); st(rr(21, 4.4, 32, 11.5, 2.2, a), 'G'); P.poly('B', rr(21, 4.4, 32, 11.5, 2.2, a), 0, tf); P.text('R', 'KEÇİ', (21, 4.4), 6.9, 7, tf, over='G', stretch=1.12)
    st(rr(16, -11.2, 23, 8, 1.5, -5 * RAD), 'B'); P.text('B', 'DİK 34', (16, -11.75), 4.5, -5, tf, val=0, stretch=1.12)
    h.fill('R', C(round_poly([(-10, 57), (70, 55, 80), (134, 44, 50), (178, 22, 40), (222, 10, 50), (256, 4, 40), (290, -22, 50), (340, -31, 60), (420, -32), (420, -28.5), (340, -27.5, 60), (290, -18.5, 50), (256, 7.5, 40), (222, 13.5, 50), (178, 25.5, 40), (134, 47.5, 50), (70, 58.5, 80), (-10, 60.5)], 0)), 0.4)
    h.finish(not quick); return h


ALL2 = dict(helmet_hafif=hafif, helmet_enduro=enduro, helmet_pist=pist)
