"""Trees and vines of the kit "mardin": olive, pomegranate and the grapevine pergola. Their leaves are pictures of whole twigs on bent cards
(cut-outs, see kit_street_green.py), so a crown has thousands of leaves, light through its edge and a lively outline for few triangles."""
import copy, math
import numpy as np
import surf as S
import kit_street_green as Q
import kit_mardin_props as G
from kit_street_green import SHAPES, Plant, Spray, _blade, _polar, crown, deep, limb, twigs
from kit_mardin_parts import BL, GRAPE, K, MB, bunch, clay_pot, cushion, frame_rect, fruit, hang_lamp, kilim
from kit_mardin_props import bark, gnarled, rug, stone_ring

SHAPES.setdefault('grape', (_polar([(0, 1.0), (10, 0.86), (20, 0.76), (28, 0.60), (38, 0.76), (50, 0.88), (60, 0.78), (74, 0.58), (86, 0.66), (102, 0.70), (118, 0.60), (140, 0.52), (160, 0.44), (173, 0.24), (180, 0.08)], 2), [(0, 0.95), (50, 0.82), (102, 0.62)], 0.07))
SHAPES.setdefault('nar', (_blade(0.34, 0.25, 0.75), [(0, 0.94)], 0.05))


SHAPES.setdefault('olive_broad', (_blade(0.27, 0.15, 0.7), [(0, 0.95)], 0.05))


def _solid(m):
    """Copy of a material without its paint mask: in a cut-out picture alpha means 'hole', not 'paint'."""
    q = copy.copy(m); f = m.f; q.f = lambda p: {**f(p), 'paint': 0.0}; return q


class GB(Plant, MB):
    """Builder of this kit that also knows leaf cards."""
    def mesh(s, *a, **k): m = super().mesh(*a, **k); m.mats = [x if x.cut else _solid(x) for x in m.mats]; return m


def twig_olive(seed):
    """Olive: stiff twigs with narrow leaves in pairs, silver when their undersides show. Card 0.40 x 0.40 m."""
    s = Spray(0.40, 0.40, 400, seed); r = s.r; A = ('#8d9f6c', '#d0dbab')
    for ly, br in ((0, 0.62), (1, 1.05)):
        for k in range(6 if ly else 5):
            a0 = r.uniform(-68, 68); L = r.uniform(0.21, 0.32); t = math.radians(a0); pts = [np.array([r.uniform(-.04, .04), r.uniform(0.0, 0.08)])]; n = 7
            for i in range(n): t += math.radians(r.normal(0, 5) + 1.5 * np.sign(a0)); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, 0.0026, 0.0012, '#9a947a')
            for i in range(1, n + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1]))
                for sg in ((-1, 1) if i < n else (0,)): s.leaf(*pts[i], g + sg * r.uniform(28, 62), r.uniform(0.060, 0.082), 'olive_broad', *(('#c4cdb4', '#dde3d0') if r.random() < 0.22 else A), br * r.uniform(0.95, 1.25), 1.0, 0.12, 0.01, vein=0.25)
            if ly and k % 2: i = r.integers(2, 6); s.dot(pts[i][0] + 0.012, pts[i][1] - 0.014, 0.011, '#5b6b2a', '#33253a', 1, 0.8)
    return s.done()


def twig_nar(seed):
    """Pomegranate: thin twigs with many small glossy leaves, the young ones reddish, now and then a flower. Card 0.42 x 0.42 m."""
    s = Spray(0.42, 0.42, 400, seed); r = s.r; A = ('#4f8030', '#a9cc58'); Y = ('#c07a3a', '#d8bc58')
    for ly, br in ((0, 0.50), (1, 1.0)):
        for k in range(6 if ly else 5):
            a0 = r.uniform(-75, 75); L = r.uniform(0.22, 0.34); t = math.radians(a0); pts = [np.array([r.uniform(-.04, .04), r.uniform(0.0, 0.08)])]; n = 9
            for i in range(n): t += math.radians(r.normal(0, 6) + 2.5 * np.sign(a0)); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, 0.0024, 0.0010, '#8a6a4c')
            for i in range(1, n + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1])); q = Y if i >= n - 1 and r.random() < 0.45 else A
                for sg in ((-1, 1) if i < n else (0,)): s.leaf(*pts[i], g + sg * r.uniform(30, 66), r.uniform(0.052, 0.076), 'nar', *q, br * r.uniform(0.85, 1.15), r.uniform(0.7, 1.05), 0.16, 0.015, vein=0.3)
        if ly and seed % 3 == 0:
            x, y = r.uniform(-.08, .08), r.uniform(0.18, 0.30); s.dot(x, y - 0.012, 0.011, '#b8301c', '#d8481f', 1.0, 0.8)
            for a in (-50, -18, 14, 48): s.leaf(x, y, a, 0.036, 'petal', '#e2482a', '#f4793a', 1.0, 0.9, 0.1, 0.0, vein=0)
    return s.done()


def twig_grape(seed):
    """Vine shoot with broad lobed leaves on stalks and a tendril; some leaves turn gold in autumn. Card 0.50 x 0.50 m."""
    s = Spray(0.50, 0.50, 400, seed); r = s.r; A = ('#5a8a2e', '#b2d25c'); Y = ('#cdb04a', '#e6cf68'); q = s.twig([(0, 0), (r.uniform(-.03, .03), 0.16), (r.uniform(-.08, .08), 0.34)], 0.0045, 0.0016, '#8a6b42'); n = 0
    for i in range(300):
        x, y = r.uniform(-.20, .20), r.uniform(0.0, 0.42); n += s.leaf(x * 0.8, y, math.degrees(math.atan2(x, y - 0.12)) + r.normal(0, 34), r.uniform(0.11, 0.145), 'grape', *A, 0.48, r.uniform(0.7, 1.0))
        if n > 11: break
    n = 0
    for i in range(400):
        t = r.uniform(0.05, 1); p = q[int(t * (len(q) - 1))]; a = r.uniform(-125, 125) * (1.1 - 0.35 * t); l = r.uniform(0.03, 0.12); e = p + l * np.array([math.sin(math.radians(a)), math.cos(math.radians(a)) - 0.12]); ok = s.leaf(e[0], e[1], a + r.normal(0, 24), r.uniform(0.105, 0.145), 'grape', *(Y if r.random() < 0.10 else A), r.uniform(0.86, 1.12), r.uniform(0.75, 1.0), dead=0.02); n += ok
        if ok and l > 0.05: s.twig([p, (p + e) / 2 + (0, 0.006), e], 0.0017, 0.0012, '#a86a4a')
        if n > 13: break
    return s.done()


def olive_tree():
    """Old olive tree with a twisted double trunk in a ring of stone; silver-green crown in several clouds with sky between them."""
    b = GB('olive_tree', 61); k = K(61, 'old', age=0.6); bk = bark('bark_olive', seed=1); r = b.r; stone_ring(b, 0.74, 1.04, 0.46, 11, k.trim, k.smooth, 3)
    gnarled(b, [(0.02, 0, 0.34), (-0.05, 0, 0.62), (0.07, 0.0, 0.95), (0.0, 0, 1.28), (-0.12, 0, 1.58)], [0.36, 0.235, 0.195, 0.175, 0.12], bk, 12, 9, 0.26, 1.1, 1); gnarled(b, [(0.12, 0.03, 0.42), (0.19, 0.02, 0.85), (0.27, 0.03, 1.20), (0.46, 0.03, 1.62)], [0.21, 0.15, 0.12, 0.09], bk, 9, 7, 0.22, 0.9, 2)
    for P, r0 in (([(-0.10, 0, 1.50), (-0.40, -0.03, 1.80), (-0.78, 0, 2.12), (-1.20, 0, 2.30)], 0.095), ([(-0.10, 0, 1.52), (-0.10, 0.02, 1.95), (-0.02, 0, 2.70)], 0.085), ([(0.44, 0.03, 1.57), (0.70, 0, 1.92), (1.10, 0.02, 2.20)], 0.080), ([(0.44, 0.03, 1.57), (0.42, -0.10, 2.00), (0.58, -0.16, 2.55)], 0.062), ([(-0.36, -0.03, 1.78), (-0.44, -0.24, 2.05), (-0.36, -0.36, 2.35)], 0.045)): b.tube(P, [r0 * (1 - 0.6 * i / (len(P) - 1)) for i in range(len(P))], bk, 6)
    tw = twigs('m_olive', [twig_olive(610 + i) for i in range(6)], soft=0.42, rough=0.45, spec=0.35); dk = deep('m_olive_deep', '#6a7850', '#a3b080', 0.06)
    L = [((-1.18, 0.02, 2.42), (0.56, 0.50, 0.40)), ((-0.62, -0.12, 2.82), (0.60, 0.54, 0.44)), ((0.02, 0.05, 3.12), (0.62, 0.56, 0.46)), ((0.62, -0.10, 2.86), (0.60, 0.54, 0.44)), ((1.16, 0.02, 2.40), (0.54, 0.50, 0.38)), ((-0.30, -0.42, 2.42), (0.46, 0.38, 0.32)), ((0.52, -0.42, 2.40), (0.44, 0.38, 0.30)), ((-0.05, 0.40, 2.75), (0.75, 0.45, 0.50)), ((-0.35, 0.05, 3.36), (0.40, 0.36, 0.28)), ((0.48, 0.05, 3.40), (0.38, 0.36, 0.26))]
    for i, (c, z) in enumerate(L[:8]): b.blob(*c, z[0] * 0.58, z[1] * 0.58, z[2] * 0.58, dk, i, 0.3, 7, 4)
    crown(b, L, 760, tw, 'olive', 0.52, 0.52, (0, 0, 2.4), lambda p: 0.05 + 0.10 * max(0.0, p[2] - 1.8) + 0.05 * abs(p[0]), flat=0.45, low=-0.80, hang=0.08, bend=0.18, spread=0.7)
    for i in range(7): a = r.uniform(-2.8, -0.3); q = r.uniform(0.45, 0.66); s = r.uniform(0.03, 0.06); b.blob(q * math.cos(a), q * math.sin(a), 0.42, s * 1.3, s, s * 0.7, k.smooth, i, 0.3, 6, 4)
    b.extras = dict(kind='tree', trunk=0.35); return b


def pomegranate_tree():
    """Pomegranate with ripe fruit and flowers in a carved stone trough."""
    b = GB('pomegranate_tree', 62); k = K(62, 'honey', age=0.45); bk = bark('bark_nar', '#a08a72', '#5a4637', 2, 1.4); w, h = 0.52, 0.62
    b.slab(-w, w, -w, w, 0.10, h - 0.10, k.trim, 0.02, 'u'); b.slab(-w - 0.05, w + 0.05, -w - 0.05, w + 0.05, -0.3, 0.10, k.big, 0.02, ''); [b.slab(x0, x1, y0, y1, h - 0.10, h, k.trim, 0.02, '') for x0, x1, y0, y1 in ((-w - 0.04, w + 0.04, -w - 0.04, -w + 0.09), (-w - 0.04, w + 0.04, w - 0.09, w + 0.04), (-w - 0.04, -w + 0.09, -w + 0.09, w - 0.09), (w - 0.09, w + 0.04, -w + 0.09, w - 0.09))]
    for t in (0, 1):
        with b.at(x=-w if t else 0, y=0 if t else -w, rot=-90 if t else 0): frame_rect(b, -w + 0.07, w - 0.07, 0.17, h - 0.17, 0, k, 'rope', 0.05, 0.018, 0.012); b.face([(-w + 0.12, -0.004, 0.22), (w - 0.12, -0.004, 0.22), (w - 0.12, -0.004, h - 0.22), (-w + 0.12, -0.004, h - 0.22)], k.carve('star', 0.22), ((0, 0), (0.80, 0), (0.80, 1), (0, 1)), 0.2 + 0.5 * t)
    b.quad((-w, -w, h - 0.05), (w, -w, h - 0.05), (w, w, h - 0.05), (-w, w, h - 0.05), BL.setdefault('soil', S.flat('soil', '#6b5238', 0.95, 0.30, dirt=0)))
    for i, (P, r0) in enumerate((([(-0.03, 0, 0.5), (-0.10, 0, 0.95), (-0.34, -0.02, 1.45), (-0.60, 0, 1.90)], 0.058), ([(0.04, 0.02, 0.5), (0.06, 0.0, 1.05), (0.02, 0, 1.6), (0.10, 0, 2.3)], 0.064), ([(0.10, -0.02, 0.5), (0.22, 0, 0.95), (0.47, 0, 1.45), (0.66, 0, 1.85)], 0.052))): gnarled(b, P, [r0 * (1 - 0.5 * j / (len(P) - 1)) for j in range(len(P))], bk, 7, 6, 0.15, 1.0, i)
    tw = twigs('m_nar', [twig_nar(620 + i) for i in range(6)], soft=0.45, rough=0.38, spec=0.4); dk = deep('m_nar_deep', '#466a2c', '#7fa448', 0.06)
    L = [((-0.58, 0, 2.02), (0.50, 0.46, 0.42)), ((0.08, 0, 2.52), (0.56, 0.50, 0.44)), ((0.66, 0, 2.04), (0.48, 0.44, 0.40)), ((-0.24, -0.30, 1.86), (0.42, 0.34, 0.34)), ((0.34, -0.28, 1.98), (0.40, 0.34, 0.34)), ((0.05, 0.30, 2.1), (0.62, 0.36, 0.45)), ((-0.42, 0.02, 2.56), (0.36, 0.34, 0.30))]
    for i, (c, z) in enumerate(L[:6]): b.blob(*c, z[0] * 0.60, z[1] * 0.60, z[2] * 0.60, dk, i, 0.3, 7, 4)
    crown(b, L, 430, tw, 'nar', 0.44, 0.44, (0, 0, 2.0), lambda p: 0.05 + 0.10 * max(0.0, p[2] - 1.4) + 0.05 * abs(p[0]), flat=0.50, low=-0.80, hang=0.35, bend=0.22, spread=0.6)
    for x, y, z, q in ((-0.72, -0.52, 1.78, 0.066), (-0.34, -0.70, 1.62, 0.074), (0.00, -0.70, 2.08, 0.064), (0.22, -0.68, 1.70, 0.072), (0.50, -0.64, 1.96, 0.066), (0.84, -0.48, 1.76, 0.070), (-1.06, -0.24, 1.98, 0.062), (0.12, -0.58, 2.56, 0.060), (1.06, -0.30, 2.04, 0.058), (-0.55, -0.46, 2.36, 0.060)): b.tube([(x, y + 0.10, z + 0.20), (x, y + 0.02, z + q)], 0.005, bk, 3); fruit(b, x, y, z, q, k)
    b.extras = dict(kind='tree', trunk=0.15); return b


def vine_pergola():
    """Grapevine over a wooden frame on four stone columns; a stone bench with cushions in its shade."""
    b = GB('vine_pergola', 64); k = K(64, 'honey', age=0.5); X, Y = 1.55, 0.95; zt = 2.30; bm = S.wood('pg_u', '#8d6844', 'u', 0, 0.6, 7); r = np.random.default_rng(6)
    for x in (-X, X):
        for y in (-Y, Y): b.slab(x - 0.17, x + 0.17, y - 0.17, y + 0.17, -0.3, 0.30, k.trim, 0.025, ''); b.lathe([(0.135, 0.30), (0.145, 0.34), (0.115, 0.39), (0.108, 0.42), (0.100, zt - 0.24), (0.122, zt - 0.22), (0.105, zt - 0.19), (0.150, zt - 0.10), (0.155, zt - 0.05)], k.smooth, 10, x, y); b.slab(x - 0.17, x + 0.17, y - 0.17, y + 0.17, zt - 0.06, zt, k.trim, 0.015, 'u')
    for y in (-Y, Y): b.box(-X - 0.42, X + 0.42, y - 0.055, y + 0.055, zt, zt + 0.13, bm)
    for i in range(9): x = -X - 0.22 + (2 * X + 0.44) * i / 8; b.box(x - 0.035, x + 0.035, -Y - 0.38, Y + 0.38, zt + 0.13, zt + 0.21, bm)
    y1 = Y + 0.12; b.slab(-X + 0.22, X - 0.22, 0.42, y1, 0.36, 0.45, k.trim, 0.02, ''); b.slab(-X + 0.30, X - 0.30, 0.50, y1, -0.1, 0.36, k.big, 0.015, 'u')
    rug(b, lambda u, v: (-0.98 + 1.96 * u, 0.40 - 0.03 * (v < 0.15) + 0.62 * max(0, v - 0.30) / 0.70, 0.17 + min(v / 0.30, 1) * 0.295), 6, 6, kilim(3)); [cushion(b, x, y1 - 0.14, 0.47, 0.44, 0.14, 0.36, m, 0, 3) for x, m in ((-0.68, S.cloth('pc_a', '#a8322a', '#e9c98c', 'band', 4)), (0.0, S.cloth('pc_b', '#1f4f6b', '#e4d3a6', 'dots', 6)), (0.68, S.cloth('pc_c', '#c98a35', '#7a2430', 'stripe', 8)))]
    st = bark('bark_vine', '#86694c', '#4a382a', 3, 1.6); gnarled(b, [(-X + 0.16, -Y - 0.10, -0.1), (-X + 0.20, -Y - 0.16, 0.6), (-X - 0.14, -Y - 0.14, 1.3), (-X + 0.02, -Y - 0.17, 1.9), (-X + 0.10, -Y - 0.05, 2.45)], [0.058, 0.045, 0.040, 0.036, 0.028], st, 7, 10, 0.2, 1.5, 3); gnarled(b, [(X + 0.18, Y - 0.05, -0.1), (X + 0.16, Y - 0.16, 1.0), (X - 0.10, Y - 0.10, 2.45)], [0.05, 0.042, 0.03], st, 7, 7, 0.2, 1.3, 4)
    for y in (-0.7, 0.1, 0.8): b.tube([(x, y + 0.10 * math.sin(x * 2.3 + y), zt + 0.25 + 0.02 * math.sin(x * 4)) for x in np.linspace(-1.9, 1.9, 9)], 0.014, st, 4)
    tw = twigs('m_grape', [twig_grape(640 + i) for i in range(7)], soft=0.55, rough=0.5, spec=0.25); wd = lambda p: 0.10 + 0.25 * max(0.0, zt - p[2])
    for i in range(230):                                                       # roof of leaves: denser at the front edge, holes of light between the rafters
        x, y = r.uniform(-2.0, 2.0), r.uniform(-1.32, 1.35); z = zt + 0.30 + 0.09 * math.sin(x * 2.2 + 1) * math.cos(y * 2.4) + r.uniform(-0.05, 0.10); a = r.uniform(0, 6.28); g = np.array([math.cos(a), math.sin(a), r.uniform(-0.15, 0.35)]); s = r.uniform(0.85, 1.25) * 0.50; b.card(np.array([x, y, z]) - g * s * 0.5, g, (r.normal(0, 0.35), r.normal(-0.25, 0.35), 1), s, s, tw, 'grape', out=(0.1 * x, 0.25 * y - 0.2, 1), bend=0.22, wind=wd)
    for i in range(120):                                                       # curtain along the front and the left end
        if i % 5 < 3: x, y, n = r.uniform(-2.0, 2.0), -1.34 + r.normal(0, 0.05), np.array([r.normal(0, 0.35), -1, 0.45])
        else: x, y, n = -2.02 + r.normal(0, 0.05), r.uniform(-1.35, 1.2), np.array([-1, r.normal(-0.2, 0.35), 0.45])
        s = r.uniform(0.75, 1.15) * 0.48; z = zt + 0.40 - 0.34 * r.random() ** 1.5; g = np.array([r.normal(0, 0.45), 0.0, -1.0]); b.card((x, y, z), g, n, s, s, tw, 'grape', out=n + (0, 0, 0.5), bend=-0.10, wind=wd)
    for x, y, L in ((-1.42, -1.36, 0.62), (0.92, -1.36, 0.46), (1.92, -1.20, 0.66), (-2.0, -0.85, 0.56), (-2.0, 0.45, 0.42)):         # hanging shoots
        n = int(L / 0.17) + 1
        for j in range(n): s = 0.40 * (1 - 0.12 * j); b.card((x + 0.05 * math.sin(3 * j + x), y - 0.02, zt + 0.22 - 0.17 * j), (r.normal(0, 0.2), 0, -1), (r.normal(-0.4, 0.3), -1, 0.3), s, s, tw, 'grape', out=(-0.4, -1, 0.4), bend=-0.12, wind=wd)
    with b.moving(wind=0.25):
        for i in range(12): bunch(b, np.array([-1.7 + 3.4 * (i + 0.5 * r.random()) / 11.5, -1.20 + (0.9 if i % 3 == 1 else 0) + 0.10 * r.random(), zt + 0.0 - 0.14 * r.random()]), 1.0 + 0.35 * r.random(), GRAPE[int(r.random() < 0.35)], r)
    hang_lamp(b, 0.30, -0.10, zt + 0.12, k, '#ffb14a', 1.0, 0.28); clay_pot(b, -1.18, 0.10, 0, k, 1.25, 0); b.extras = dict(kind='pergola'); return b


GROUPS = dict(olive=26, nar=24, grape=30)
BUDGET = dict(olive_tree=3400, pomegranate_tree=2900, vine_pergola=4600)
TREES = dict(olive_tree=olive_tree, pomegranate_tree=pomegranate_tree, vine_pergola=vine_pergola)


def bake_trees(look, w, h, **o): return Q.bake_green([f() for f in TREES.values()], look, w, h, GROUPS, BUDGET, gloss=0, **o)
