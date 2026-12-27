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
    s = Spray(0.40, 0.40, 400, seed); r = s.r; A = ('#6f8450', '#a9bb80')
    for ly, br in ((0, 0.62), (1, 1.05)):
        for k in range(6 if ly else 5):
            a0 = r.uniform(-68, 68); L = r.uniform(0.21, 0.32); t = math.radians(a0); pts = [np.array([r.uniform(-.04, .04), r.uniform(0.0, 0.08)])]; n = 7
            for i in range(n): t += math.radians(r.normal(0, 5) + 1.5 * np.sign(a0)); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, 0.0026, 0.0012, '#9a947a')
            for i in range(1, n + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1]))
                for sg in ((-1, 1) if i < n else (0,)): s.leaf(*pts[i], g + sg * r.uniform(28, 62), r.uniform(0.060, 0.082), 'olive_broad', *(('#a9b898', '#c3cfae') if r.random() < 0.15 else A), br * r.uniform(0.85, 1.15), 1.0, 0.12, 0.01, vein=0.25)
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
        x, y = r.uniform(-.20, .20), r.uniform(0.0, 0.42); n += s.leaf(x * 0.8, y, math.degrees(math.atan2(x, y - 0.12)) + r.normal(0, 34), r.uniform(0.075, 0.10), 'grape', *A, 0.48, r.uniform(0.7, 1.0))
        if n > 24: break
    n = 0
    for i in range(400):
        t = r.uniform(0.05, 1); p = q[int(t * (len(q) - 1))]; a = r.uniform(-125, 125) * (1.1 - 0.35 * t); l = r.uniform(0.03, 0.12); e = p + l * np.array([math.sin(math.radians(a)), math.cos(math.radians(a)) - 0.12]); ok = s.leaf(e[0], e[1], a + r.normal(0, 24), r.uniform(0.072, 0.098), 'grape', *(Y if r.random() < 0.10 else A), r.uniform(0.86, 1.12), r.uniform(0.75, 1.0), dead=0.02); n += ok
        if ok and l > 0.05: s.twig([p, (p + e) / 2 + (0, 0.006), e], 0.0017, 0.0012, '#a86a4a')
        if n > 27: break
    return s.done()


def twig_boug(seed):
    """Bougainvillea: arching shoots full of papery bracts, always three round a tiny cream flower, small green leaves between and behind them. Card 0.46 x 0.46 m."""
    s = Spray(0.46, 0.46, 420, seed); r = s.r; G = ('#47702c', '#93b352'); B_ = (('#b01f68', '#e2559c'), ('#c92f7e', '#ee86b8'), ('#9a1a5a', '#cf3f88')); n = 0
    for i in range(260):
        x, y = r.uniform(-.19, .19), r.uniform(0.0, 0.38); n += s.leaf(x, y, math.degrees(math.atan2(x, y - 0.10)) + r.normal(0, 38), r.uniform(0.045, 0.065), 'laurel', *G, 0.50, r.uniform(0.7, 1.0), vein=0.25)
        if n > 34: break
    for ly, br, m in ((0, 0.58, 8), (1, 1.0, 9)):
        for k in range(m):
            a0 = -74 + 148 * (k + r.uniform(0.2, 0.8)) / m; L = r.uniform(0.24, 0.40); t = math.radians(a0); pts = [np.array([r.uniform(-.05, .05), r.uniform(0.0, 0.10)])]; N = 9
            for i in range(N): t += math.radians(r.normal(0, 6) + 3.0 * np.sign(a0)); pts.append(pts[-1] + L / N * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, 0.0026, 0.0012, '#7a5a40')
            for i in range(1, N + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1])); full = r.random() < 0.40 + 0.55 * i / N
                if not full or r.random() < 0.22: s.leaf(*pts[i], g + r.choice([-1, 1]) * r.uniform(30, 70), r.uniform(0.042, 0.060), 'laurel', *G, br * r.uniform(0.85, 1.15), r.uniform(0.7, 1.0), vein=0.3)
                if full:
                    c = pts[i] + r.normal(0, 0.010, 2); q = r.uniform(0, 120); z = r.uniform(0.027, 0.036); w = br * r.uniform(0.82, 1.16); col = B_[int(r.choice(3, p=(0.5, 0.3, 0.2)))]
                    if abs(c[0]) < 0.192 and 0.036 < c[1] < 0.42: [s.leaf(c[0], c[1], q + 120 * j, z, 'petal', *col, w * r.uniform(0.9, 1.1), r.uniform(0.75, 1.0), 0.20, 0.0, vein=0) for j in range(3)]; s.dot(c[0], c[1], 0.0036, '#f6ecc8', '#e2b9a0', w)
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


# ==================================================================================================== pots and the arbour on the terraces: second models that hold nothing but leaves, blossoms and grapes
SHAPES.setdefault('herb', (_blade(0.52, 0.10, 0.62), [(0, 0.94), (40, 0.45)], 0.06))


def twig_herb(seed):
    """Basil and small peppers: stalks with broad glossy leaves in pairs, tufts at the tips; on every third picture small red and green peppers. Card 0.24 x 0.24 m."""
    s = Spray(0.24, 0.24, 420, seed); r = s.r; hot = seed % 3 == 0; A = ('#3f7a2a', '#8fc04c') if not hot else ('#35692a', '#74a83c')
    for ly, br in ((0, 0.50), (1, 1.0)):
        for k in range(6 if ly else 5):
            a0 = r.uniform(-62, 62); L = r.uniform(0.12, 0.17); t = math.radians(a0); pts = [np.array([r.uniform(-.02, .02), r.uniform(0.0, 0.03)])]; n = 5
            for i in range(n): t += math.radians(r.normal(0, 6) - 1.0 * np.sign(a0)); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, 0.0019, 0.0010, '#7c9a48')
            if hot and ly and k % 2 == 0: i = int(r.integers(2, 5)); s.leaf(*pts[i], 180 + r.uniform(-16, 16), r.uniform(0.052, 0.068), 'nar', *(('#b31c14', '#e2412a') if r.random() < 0.7 else ('#6f9a2c', '#b6c64a')), 1.05, 0.95, 0.10, 0.0, True, 0.0)
            for i in range(1, n + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1]))
                for sg in ((-1, 1) if i < n else (-1, 0, 1)): s.leaf(*pts[i], g + sg * r.uniform(34, 70), r.uniform(0.040, 0.056) * (0.8 if i == n and sg else 1), 'herb', *A, br * r.uniform(0.85, 1.15), r.uniform(0.7, 1.0), 0.20, 0.01, vein=0.4)
    return s.done()


def grape_bunch(seed):
    """Ripe bunch, hanging from the middle of the upper edge. Card 0.17 x 0.27 m. Dark blue with bloom, every third one golden green."""
    W, H_ = 0.17, 0.27; s = Spray(W, H_, 420, seed); r = s.r; gold = seed % 3 == 2; s.twig([(0, H_), (r.uniform(-.004, .004), H_ - 0.03), (0, H_ - 0.06)], 0.0026, 0.0020, '#7d8a46')
    for sg in (-1, 1): s.twig([(0, H_ - 0.035), (sg * 0.022, H_ - 0.045), (sg * 0.040, H_ - 0.060)], 0.0018, 0.0012, '#7d8a46')
    L = H_ - 0.065; pal = (('#7f9a34', '#c8c95c'), ('#a7b244', '#ddd377')) if gold else (('#2a1c3c', '#54336a'), ('#39305c', '#6d5688'))
    for ly, br, m in ((0, 0.42, 34), (1, 0.72, 40), (2, 1.0, 38)):
        P = []
        for i in range(m * 9):
            t = r.uniform(0, 1); w = 0.062 * (1 - t) ** 0.62 * (0.92 + 0.13 * math.sin(t * 6 + seed)) + 0.007; x, y = r.uniform(-1, 1) * w * (1 - 0.10 * ly), L * (1 - t) - 0.004 + 0.012
            if all((x - a) ** 2 + (y - c) ** 2 > 0.0155 ** 2 for a, c in P): P.append((x, y))
            if len(P) >= m: break
        for x, y in sorted(P, key=lambda q: -q[1]): s.dot(x, y, r.uniform(0.0098, 0.0118), *pal[int(r.random() < 0.4)], br * r.uniform(0.85, 1.2), 1.0, 0.75)
    return s.done()


CAMS = np.array([-0.80, -0.25, 0.52]); GOLD = 2.399963
FLOWERS = (('red', '#b81c18', '#f0432e'), ('pink', '#d8407c', '#f8a4c0'), ('salmon', '#e8683c', '#fbb48a'), ('red', '#b81c18', '#f0432e'))
_mt = {}


def climbing(b, pts, kind, wide, start, seed, grapes, **_):
    """Leaves of a plant that climbs along the way pts on a wall (its street side is -y): a dark layer close to the wall, sprays above it that overlap downwards like tiles, sides that end in single shoots of different length, tendrils
    that hang from every level stretch; now and then a gap in which one sees the wall and the stems. Vine with bunches of grapes, or bougainvillea."""
    M = mats_(); g = 'grape' if kind == 'grape' else 'boug'; tw = M[g]; r = np.random.default_rng(seed * 7 + 11); P = np.array(pts, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); at = lambda t: np.array([np.interp(t, L, P[:, i]) for i in range(3)]); T0, T1 = start * L[-1], L[-1]; o = np.array([0, -1.0, 0]); wob = r.uniform(0, 6.28, 4)
    side = lambda t: _un(np.cross(_un(at(min(T1, t + 0.10)) - at(max(0, t - 0.10))), o)); half = lambda t, sg: wide * (0.62 + 0.42 * math.sin(2.3 * t + wob[0] + sg) + 0.26 * math.sin(5.1 * t + wob[1] + 2 * sg)) * min(1.0, 0.35 + (t - T0) / 0.6, 0.35 + (T1 - t) / 0.5); size = lambda z: (0.40 if g == 'boug' else 0.44) * (1 + 0.10 * min(4.0, max(0.0, z - 1.5))); wd = 0.10 if g == 'boug' else 0.14; t = T0
    while t < T1:                                                              # close to the wall
        c = at(t); s = size(c[2]) * r.uniform(0.9, 1.1); e = side(t)
        for sg in (-1, 1): h = half(t, sg); d = e * sg * 0.75 + np.array([0, 0, r.uniform(-0.9, 0.3)]); b.card(c + e * sg * 0.10 * wide + o * 0.05 - _un(d) * 0.06, d, o + r.normal(0, 0.16, 3), s, max(0.24, min(s, h + 0.18)), tw, g, out=o + (0, 0, 0.5), bend=0.05, seg=1, wind=wd * 0.4)
        t += s * 0.62
    t = T0 + 0.05
    while t < T1:                                                              # sprays that stand out from it
        c = at(t); s = size(c[2]); e = side(t)
        for x in (r.uniform(-0.95, -0.35), r.uniform(-0.35, 0.35), r.uniform(0.35, 0.95)):
            h = half(t, 1 if x > 0 else -1); q = s * r.uniform(0.78, 1.12); d = np.array([0, 0, -1.0]) * r.uniform(0.5, 1.0) + e * (0.95 * x + r.normal(0, 0.25)) + o * r.uniform(0.10, 0.50); up = np.array([0, 0, 0.55]); b.card(c + e * x * h + o * (0.07 + 0.10 * (1 - x * x)) + np.array([0, 0, 0.42 * q]) + r.normal(0, 0.03, 3), d, o + up + np.array([-0.45, 0, 0]) + r.normal(0, 0.22, 3), q, q, tw, g, out=o + up + np.array([-0.3, 0, 0]), bend=-0.14, seg=2, wind=wd)
        t += s * 0.46
    t = T0 + 0.15
    while t < T1:                                                              # single shoots over the edge
        c = at(t); e = side(t); sg = 1 if r.random() < 0.5 else -1; h = half(t, sg); q = size(c[2]) * r.uniform(0.55, 0.85); d = e * sg + np.array([0, 0, r.uniform(-0.5, 0.75)]) + o * r.uniform(0.0, 0.5); b.card(c + e * sg * h * 0.80 + o * r.uniform(0.04, 0.14), d, o + np.array([-0.4, 0, 0.3]) + r.normal(0, 0.2, 3), q * 0.8, q, tw, g, out=o + (0, 0, 0.6), bend=r.uniform(-0.1, 0.25), seg=1, wind=wd * 1.3); t += r.uniform(0.22, 0.60)
    t = T0 + 0.2
    while t < T1:                                                              # hanging tendrils where the plant runs level
        c = at(t); e = side(t)
        if abs(e[2]) > 0.75:
            n = int(r.integers(2, 5)) if g == 'grape' else int(r.integers(1, 3)); w = r.uniform(0, 6.28)
            for j in range(n): q = size(2.0) * (0.80 - 0.13 * j); b.card(c + np.array([0.05 * math.sin(1.9 * j + w), 0, -0.10 - 0.20 * j]) + o * (0.12 + 0.03 * math.cos(1.7 * j + w)), (r.normal(0, 0.25), -0.05, -1), o + np.array([-0.55, 0, 0.3]), q * 0.8, q, tw, g, out=o + np.array([-0.4, 0, 0.5]), bend=-0.10, seg=1, wind=wd * 1.6)
        t += r.uniform(0.35, 0.80)
    for i in range(grapes):                                                    # ripe bunches that hang free in front of the leaves
        t = T0 + (T1 - T0) * (0.30 + 0.68 * (i + 0.5 * r.random()) / grapes); c = at(t) + side(t) * r.uniform(-0.4, 0.4) * wide + o * (0.24 + 0.05 * r.random()) + np.array([0, 0, -0.06 - 0.10 * r.random()]); s = r.uniform(1.15, 1.45); k = int(r.integers(6))
        for n in (np.array([-0.55, -0.85, 0.12]), np.array([0.85, -0.55, 0.12])): b.card(c, (0, 0, 1), n, 0.17 * s, 0.27 * s, M['bunch'], 'bunch', out=(-0.5, -0.8, 0.35), seg=1, wind=0.14, pic=k, hang=True)


def _un(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-9)


def climber(house, build):
    """The model <house>_leaf: all climbing plants of a house, in the place of the house."""
    b = GB(house + '_leaf', 93)
    for c in build().climb:
        with b.at(m=c['M']): climbing(b, **{k: v for k, v in c.items() if k != 'M'})
    b.extras = dict(kind='prop'); return b


def mats_():
    """The materials of all pots and arbours: made once, so that every model of the set uses the same pictures."""
    if not _mt: _mt.update(gera=twigs('m_gera', [Q.twig_geranium(700 + i) for i in range(7)], soft=0.45, rough=0.50, spec=0.28), herb=twigs('m_herb', [twig_herb(660 + i) for i in range(6)], soft=0.45, rough=0.42, spec=0.35), bunch=twigs('m_bunch', [grape_bunch(680 + i) for i in range(6)], soft=0.30, rough=0.35, spec=0.45), grape=twigs('m_grape', [twig_grape(640 + i) for i in range(7)], soft=0.55, rough=0.5, spec=0.25), boug=twigs('m_boug', [twig_boug(720 + i) for i in range(6)], soft=0.50, rough=0.55, spec=0.18), dk=deep('m_pot_deep', '#33561f', '#5f8a34', 0.035), **{'um_' + n: twigs('m_um_' + n, [Q.umbel(20 + 7 * j + len(n), a, c) for j in range(3)], soft=0.42, rough=0.55, spec=0.20) for n, a, c in FLOWERS[:3]})
    return _mt


def pot_green(b, c, r, kind, color, seed):
    """Crown of a pot plant of radius r round c: overlapping sprays of real leaves that hang over the rim; on a geranium round heads on stalks above them."""
    M = mats_(); q = np.random.default_rng(seed + 71); c = np.array(c, float); wd = 0.10; ger = kind == 'geranium'; g = 'gera' if ger else 'herb'; b.blob(c[0], c[1], c[2] - 0.34 * r, 0.60 * r, 0.60 * r, 0.40 * r, M['dk'], seed % 97, 0.25, 6, 3); s0 = np.clip(1.30 * r, 0.17, 0.32); a0 = q.uniform(0, 6.28)
    for i in range(12):
        el = math.radians((74, 58, 62)[i] if i < 3 else (12, 30, 20)[i % 3] + q.uniform(-5, 6)); az = a0 + i * GOLD + q.normal(0, 0.12); h = np.array([math.cos(az), math.sin(az), 0]); d = h * math.cos(el) + np.array([0, 0, math.sin(el)]); n = -h * math.sin(el) + np.array([0, 0, math.cos(el)]) + CAMS * 0.30 + q.normal(0, 0.12, 3); s = s0 * q.uniform(0.88, 1.14) * (0.92 if i < 3 else 1.0)
        b.card(c + h * 0.16 * r - np.array([0, 0, 0.30 * r]), d, n, s, s, M[g], g, out=d * 0.6 + np.array([0, 0, 0.7]), bend=0.30, seg=2 if i > 2 else 1, wind=wd)
    for i in range(3): az = a0 + 0.6 + i * 2.1; h = np.array([math.cos(az), math.sin(az), 0]); s = s0 * q.uniform(0.80, 0.95); b.card(c - h * 0.42 * s + np.array([0, 0, (0.06 if ger else 0.20) * r]), h * 0.90 + np.array([0, 0, 0.30 if ger else 0.42]), np.array([0, 0, 1.0]) - h * 0.42 + CAMS * 0.25, s, s, M[g], g, out=np.array([0, 0, 1.0]), bend=0.25, seg=1, wind=wd)
    if ger:
        f = 'um_' + FLOWERS[color % 4][0]
        for i in range(6 if r > 0.2 else 5):                                   # each head on two cards through its middle: one lies back so that it shows its face to the rider above, one stands along his view
            az = a0 + 1.0 + i * GOLD; e = (0.20 + 0.55 * ((i * 0.618) % 1)) * r; lean = np.array([math.cos(az), math.sin(az), 0]); s = float(np.clip(0.80 * r, 0.125, 0.18)) * q.uniform(0.9, 1.12); H = c + lean * e * 1.35 + np.array([0, 0, 0.10 * r + 0.92 * s - 0.35 * e]); back = np.array([-CAMS[0], -CAMS[1], 0]) / math.hypot(CAMS[0], CAMS[1])
            for d, n in ((back * 0.66 + np.array([0, 0, 0.75]) + lean * 0.12, -back * 0.75 + np.array([0, 0, 0.66]) + q.normal(0, 0.10, 3)), (lean * 0.45 + np.array([0, 0, 1.0]), np.cross(back, (0, 0, 1.0)) + q.normal(0, 0.15, 3))): d = d / np.linalg.norm(d); b.card(H - d * 0.90 * s, d, n, s, s * 1.21, M[f], f, out=CAMS + np.array([0, 0, 0.6]), seg=1, wind=wd * 1.5)


def vine_green(b, x0, x1, y0, y1, z, seed, trunk):
    """Leaves of an arbour: sprays that stand up towards the rider like tiles, in clouds with gaps through which one sees rafters and the floor in spots of light; a ragged curtain along the front and the left end, long shoots, bunches of grapes."""
    M = mats_(); tw, bu = M['grape'], M['bunch']; r = np.random.default_rng(seed + 5); wd = lambda p: 0.08 + 0.30 * max(0.0, z - p[2]) + 0.12 * max(0.0, p[2] - z - 0.2); hill = lambda x, y: 0.10 * math.sin(x * 2.1 + 0.6) * math.cos(y * 2.3 + 0.4) + 0.05 * math.sin(x * 4.7 + y * 3.1); thin = lambda x, y: math.sin(x * 1.75 + 1.9 * math.sin(y * 1.3 + 0.7)) * math.cos(y * 1.9 - 0.8 * x + 0.5)
    nx, ny = int(round((x1 - x0) / 0.40)), int(round((y1 - y0) / 0.42))
    for i in range(nx):
        for j in range(ny):
            x, y = x0 + (x1 - x0) * (i + 0.5 + r.uniform(-.38, .38)) / nx, y0 + (y1 - y0) * (j + 0.5 + r.uniform(-.38, .38)) / ny; edge = min(x - x0, x1 - x, y - y0, y1 - y) < 0.35
            if thin(x, y) > (0.62 if edge else 0.50): continue
            a = r.uniform(0, 6.28); d = np.array([0.75 * math.cos(a) + 0.35, 0.75 * math.sin(a), r.uniform(0.10, 0.62)]); s = r.uniform(0.46, 0.62); b.card((x - d[0] * 0.18, y - d[1] * 0.18, z + 0.02 + hill(x, y) * 0.8 + r.uniform(-.03, .05)), d, np.array([-0.62, -0.34, 0.85]) + r.normal(0, 0.30, 3), s, s, tw, 'grape', out=(-0.5, -0.3, 1.0), bend=0.24, seg=2, wind=wd)
    for i in range(34):                                                        # curtain: front edge and the end towards the rider
        if i % 3: x, y, n = r.uniform(x0, x1), y0 - 0.02 + r.normal(0, 0.05), np.array([r.normal(-0.45, 0.3), -1.0, 0.45])
        else: x, y, n = x0 - 0.02 + r.normal(0, 0.05), r.uniform(y0, y1), np.array([-1.0, r.normal(-0.3, 0.3), 0.45])
        s = r.uniform(0.36, 0.54); b.card((x, y, z + r.uniform(-0.02, 0.14)), (r.normal(0, 0.40), r.normal(0, 0.2), -1.0), n, s, s, tw, 'grape', out=n + (0, 0, 0.6), bend=-0.16, seg=2, wind=wd)
    for x, y, L in ((x0 + 0.35, y0 - 0.06, 0.85), (x0 + 1.55, y0 - 0.08, 0.60), (x0 + 2.75, y0 - 0.06, 1.00), (x1 - 0.55, y0 - 0.08, 0.72), (x0 - 0.06, y0 + 0.9, 0.80), (x0 - 0.05, y1 - 0.8, 0.62)):          # long shoots
        n = int(L / 0.19) + 1; w = r.uniform(0, 6.28)
        for j in range(n): s = 0.40 * (1 - 0.11 * j); b.card((x + 0.06 * math.sin(1.9 * j + w), y + 0.03 * math.cos(1.7 * j + w), z - 0.04 - 0.19 * j), (r.normal(0, 0.28), r.normal(0, 0.15), -1), (r.normal(-0.75, 0.25), -0.75, 0.35), s, s, tw, 'grape', out=(-0.6, -0.6, 0.5), bend=-0.12, seg=1, wind=wd)
    for i in range(9):                                                         # young shoots that reach up and out over the edge
        x, y = (r.uniform(x0, x1), y0 + r.uniform(-.05, .4)) if i % 3 else (x0 + r.uniform(-.05, .3), r.uniform(y0, y1)); a = r.uniform(0, 6.28); d = np.array([0.8 * math.cos(a) - 0.2, 0.8 * math.sin(a) - 0.3, r.uniform(0.6, 1.1)]); s = r.uniform(0.30, 0.42); b.card((x, y, z + 0.10 + hill(x, y)), d, (-0.8, -0.5, 0.3), s * 0.9, s, tw, 'grape', out=(-0.5, -0.4, 0.9), bend=0.25, seg=1, wind=wd)
    X, Y = trunk
    for i in range(7): h = 0.75 + 0.22 * i; a = i * GOLD; d = np.array([math.cos(a), math.sin(a) - 0.4, -0.35]); s = r.uniform(0.26, 0.36); b.card((X + 0.09 * math.cos(a), Y + 0.09 * math.sin(a), h), d, (-0.6, -0.5, 0.8), s, s, tw, 'grape', out=(-0.6, -0.5, 0.7), bend=0.2, seg=1, wind=0.10)
    for i in range(15):                                                        # grapes: below the front beam and at the left end, where the light catches them
        if i % 4: x, y = x0 + 0.25 + (x1 - x0 - 0.5) * (i + r.random() * 0.7) / 15, y0 + (-0.15 if i % 2 else 0.30) + r.uniform(-.04, .04)
        else: x, y = x0 - 0.14 + r.uniform(-.04, .05), y0 + 0.3 + (y1 - y0 - 0.5) * i / 15
        s = r.uniform(1.0, 1.35); k = int(r.integers(6)); h = z - 0.10 - r.uniform(0, 0.22); t = r.uniform(-0.4, 0.4)
        for n in (np.array([-0.75, -0.65 + t, 0.12]), np.array([0.65 - t, -0.75, 0.12])): b.card((x, y, h), (0, 0, 1), n, 0.17 * s, 0.27 * s, bu, 'bunch', out=(-0.7, -0.6, 0.35), seg=1, wind=0.16, pic=k, hang=True)


LEAVES = dict(vine_roof=None, flower_red=('geranium', 0, 1), flower_pink=('geranium', 1, 2), flower_herb=('basil', 0, 4))      # what the game hangs over the terrace and puts into the pots of houses, terraces, ramps and roofs


def leaves(name, terrace):
    """One of LEAVES as a builder: the plants with a crown of 0.20 m round the origin, the vine in the place of its terrace."""
    b = GB(name, 90)
    if name == 'vine_roof': vine_green(b, *terrace().vine)
    else: pot_green(b, (0, 0, 0), 0.20, *LEAVES[name])
    b.extras = dict(kind='prop'); return b


def pot_under(seed):
    """Pot and floor below a plant: only for its light."""
    import kit_mardin_parts as KP
    b = MB('pot_under', seed); s = 0.20 / 0.225; k = K(seed, 'old')
    with b.at(z=-0.385 * s): clay_pot(b, 0, 0, 0, k, s, 0); b.quad((-1.6, -1.6, 0), (1.6, -1.6, 0), (1.6, 1.6, 0), (-1.6, 1.6, 0), k.trim)
    return b.mesh()


def shade_of(b):
    """The leaves that will stand on a finished builder, as meshes: they shade it while it is baked."""
    if not any(getattr(b, n, None) for n in ('green', 'vine', 'vine_as', 'climb')): return []
    g = GB(b.name + '_leaves', 91); [pot_green(g, p, r, kind, color, i) for i, (p, r, kind, color) in enumerate(getattr(b, 'green', None) or ())]
    if getattr(b, 'vine', None): vine_green(g, *b.vine)
    for c in getattr(b, 'climb', None) or ():
        with g.at(m=c['M']): climbing(g, **{k: v for k, v in c.items() if k != 'M'})
    if not getattr(b, 'vine_as', None): return [g.mesh()]
    x, y, z, s, vine = b.vine_as; v = GB(b.name + '_vine', 92); vine_green(v, *vine); v = v.mesh(); v.V = v.V * s + np.array([x, y, z]); return [g.mesh(), v] if getattr(b, 'green', None) else [v]


GROUPS = dict(olive=26, nar=24, boug=14, grape=30, gera=16, herb=9, um_red=5, um_pink=5, bunch=8)
DENSE = dict(grape=1.70, boug=1.55, gera=1.75, herb=1.6, um_red=2.1, um_pink=2.1, bunch=1.8)          # what hangs beside the rider's head is sharper than the crown of a tree
BUDGET = dict(house_round_leaf=400, house_stair_leaf=760, house_iwan_leaf=300, house_blue_leaf=780, garden_wall_leaf=260, olive_tree=3300, pomegranate_tree=2640, vine_pergola=3000, vine_roof=1150, flower_red=90, flower_pink=90, flower_herb=80)
TREES = dict(olive_tree=olive_tree, pomegranate_tree=pomegranate_tree, vine_pergola=vine_pergola)


def bake_trees(look, w, h, terrace, houses=None, **o):
    """terrace: builder of the terrace over which the vine hangs; houses: name -> builder of the houses with climbing plants."""
    Q.P.Now.look = look; P = [f() for f in TREES.values()]; G = [None] * len(P)
    for i, n in enumerate(LEAVES): P.append(leaves(n, terrace)); m = terrace().mesh() if n == 'vine_roof' else pot_under(i); G.append(Q.K._shift(m, np.array([(len(P) - 1) * 44.0, 0, 0])))
    for n, f in (houses or {}).items(): P.append(climber(n, f)); G.append(Q.K._shift(f().mesh(), np.array([(len(P) - 1) * 44.0, 0, 0])))
    return Q.bake_green(P, look, w, h, GROUPS, BUDGET, ground=G, bare=('olive_tree', 'pomegranate_tree'), dense=DENSE, gloss=0, **o)
