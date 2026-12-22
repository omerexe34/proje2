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


def screw(m, p, n, r=7.5, k=12):
    """Screw head on a black washer plate."""
    lathe(m, p, n, [(r + 3.4, -1.2, 0), (r + 2.8, .9, 45), (r + .4, .7, 90)], k, uv=lambda P, a, d: bk('grain', a * r, np.full(len(a), 2 + d))); bolt(m, p, n, r, 2.6, 11)


def bolts(h, T, side=None, mid=None, r=7.5):
    """Side screws and the adjusting screw of a peak, each on a black washer plate."""
    wash = lambda m, p, n, r, k: lathe(m, p, n, [(r + 3.4, -1.2, 0), (r + 2.8, .9, 45), (r + .4, .7, 90)], k, uv=lambda P, a, d: bk('grain', a * r, np.full(len(a), 2 + d)))
    if side is not None: q = T.side([side]); wash(h.m, T.P(q)[0], T.N(q)[0], r, 14); bolt(h.m, T.P(q)[0], T.N(q)[0], r, 2.6, 11)
    if mid is not None: q = np.array([[float(mid), 0]]); wash(h.mc, T.P(q)[0], T.N(q)[0], 5.6, 12); bolt(h.mc, T.P(q)[0], T.N(q)[0], 5.6, 2.2, 10)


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
    h.close_shell(ob, op, size=15); print('  shell', h.shell_tris, 'half', len(m.F))
    h.inside_full(ob, op, chin=((68, -84, 0), (86, 56, 84)))
    # ---- one-piece snap-on peak: flange that hugs the brow and an arched sheet, three press studs
    line = lambda z: 77 - 20 * (z / 92.0) ** 2             # height of the fold on the brow

    def Fp(p):
        x, y, z = p[..., 0], p[..., 1], np.abs(p[..., 2]); return (y - (line(z * interp(x, [110, 210], [1, .80])) + 0.075 * (x - 118) - 0.0011 * np.maximum(x - 118, 0) ** 2)) * 0.96
    T = Tunnel(Fp, 0, 1.4, lo=(20, -60), hi=(240, 140), step=1.0); h.T = T
    out = round_poly(mix_q((T.top([(226, 0)]), 0), (T.top([(222, 34), (206, 70)]), (60, 16)), (T.top([(118, 90), (66, 97), (72, 84), (102, 44), (107, 0)]), (60, 7, 10, 30, 0))), closed=False)
    pk = h.rect(12, 766, 1.7, (62, 0)); h.charts.append((T, pk, (62, 0), (228, 82), 4.0)); black = ('BLACK', lambda q: bk('grain', q[:, 0], 10 + 0 * q[:, 0]))
    plate(m, T, out, 2.4, ('PAINT', pk.uv), black, closed=False, into=(150, 20), bevel=0.8, size=22, hmax=16, turn=24, bot_size=60, bend=30)
    S3 = Offset(B, 3.2); fl = B.cyl(round_poly([(0, 96), (20, 95, 9), (31, 82, 12), (72, 75, 40), (82, 88, 9), (104, 84, 9), (111, 66, 6), (90, 60, 40), (0, 71)], closed=False)); lo, hi = fl.min(0) - 2, fl.max(0) + 2
    fr = h.rect(330, 778, 3.3, (lo[0], lo[1])); h.charts.append((S3, fr, lo, hi, 2.0)); plate(h.ml, S3, fl, 2.6, ('PAINT', fr.uv), black, closed=False, into=B.cyl([(30, 74)])[0], bevel=0.8, size=22, hmax=14, turn=26, bot_size=60)
    print('  flange px', fr(lo[None])[0], fr(hi[None])[0]); snap(h.mc, *(f(B.cyl([(0, 86)]))[0] for f in (S3.P, S3.N))); snap(m, *(f(B.cyl([(93, 77)]))[0] for f in (S3.P, S3.N)))
    # ---- paint: three hoops around the dome, two around the jaw, light grille
    P, C = h.paint, B.cyl; rp = lambda pts, r=0: C(round_poly(pts, r, closed=False)); low = [(-100, -30), (-90, -80), (-30, -105), (50, -105), (105, -70)]
    band = lambda a, b, s0=0, s1=408: np.vstack([rp([(s0, a), (s1, a)]), rp([(s1, b), (s0, b)])])
    h.fill('R', band(52, 28)); h.fill('G', band(68, 56)); h.fill('B', band(78, 72))
    lane = lambda a, b: B.top([(x, a) for x in np.linspace(-131, 99, 60)] + [(x, b) for x in np.linspace(99, -131, 60)])          # racing stripes over the crown
    h.fill('G', lane(0, 14)); h.fill('B', lane(17.5, 20))
    h.fill('R', np.vstack([rp([(0, -33), (408, -33)]), low])); h.fill('G', band(-31, -26)); h.fill('G', band(-117, -122)); h.fill('R', h.grow(grille), 0.3, 0)
    for s0, s1, w_, c in ((96, 116, 15, 'G'), (121, 137, 11, 'G'), (142, 154, 7, 'B'), (159, 168, 4.5, 'G')): h.blade(c, [(s0 + 62, -31), (s0 + 62 + w_, -31), (s0 + w_, -122), (s0, -122)], .12)          # raked bars on the jaw
    h.mark('G', B.side([(-78, -66)]), 9.0); h.clear()
    [P.poly(c, pk(np.array([(60, -5), (240, -5), (240, 100), (60, 100)])), v) for c, v in (('R', 255), ('G', 0), ('B', 0))]; P.poly('R', fr(np.array([lo, (hi[0], lo[1]), hi, (lo[0], hi[1])])))
    tp = lambda xz: pk(T.top(xz)); P.poly('R', tp(round_poly([(166, 0), (152, 90), (161, 90), (175, 0)], 0)), 0); P.poly('G', tp(round_poly([(182, 0), (168, 90), (235, 90), (235, 0)], 0)))
    h.finish(not quick)
    return h


from gear_head_helmets2 import ALL2
from gear_head_race import ALL_RACE
ALL = dict(**ALL_RACE, helmet_retro=retro, **ALL2)
