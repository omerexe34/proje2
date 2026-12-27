"""Plants and stones of the Karadeniz kit: rhododendron, alder, chestnut, hazel, big ferns, butterbur, maize, kale, mossy and ivy-clad rocks, dry wall.
Leaves are painted one by one into pictures of whole twigs; hundreds of bent cards share a few dozen baked pictures (see kit_uludag_green.bake_cards)."""
import math
import numpy as np
import kit_street_green as Q
import kit_uludag_green as G
import surf as S
from kit_street_green import SHAPES, Spray, _blade, _polar, crown, limb
from kit_street_parts import C, Mat, mix, sc, skin, step
from kit_uludag_green import Green, Paint, W_, blend, col, path, rgb, spot
from kit_uludag_rocks import granite, rockform
from noise import cells, fbm

TAU = 2 * math.pi
SHAPES.setdefault('rhodo', (_blade(.34, -.05, .85, 11), [(0, .96)], .05))
SHAPES.setdefault('round', (_blade(.86, -.25, 1.05, 11), [(0, .92), (38, .74), (66, .52)], .06))
SHAPES.setdefault('kestane', (_blade(.30, .02, .8, 13), [(0, .95), (24, .55), (40, .30)], .05))
SHAPES.setdefault('hazelleaf', (_blade(.80, -.15, 1.1, 11), [(0, .93), (34, .72), (58, .50)], .06))


class Leafy(Green):
    """Most leaf cards of a tree or a bush are flat (two triangles), some are bent."""
    flatshare = .62
    def card(s, *a, **k):
        if 'seg' not in k and len(a) < 11 and s.r.random() < s.flatshare: k['seg'] = 1
        return Green.card(s, *a, **k)


# ==================================================================================================== rhododendron
def floret(s, x, y, R, a, b, br, tilt=0.0):
    """One open bell: five wavy petals, pale throat, dark dots on the upper petal, long stamens."""
    r = s.r; g = r.uniform(0, 72)
    for k in range(5): s.leaf(x, y, g + 72 * k + r.normal(0, 5), R * r.uniform(.92, 1.08), 'petal', a, b, br * r.uniform(.86, 1.12), 1.05, .25, 0., vein=.10)
    s.dot(x, y, R * .24, '#f0dcef', b, br); q = math.radians(g)
    for k in range(4): s.dot(x + R * (.34 + .10 * k % .3) * math.sin(q + .25 * (k - 1.5)), y + R * .40 * math.cos(q + .25 * (k - 1.5)), R * .035, '#8a4a2e', None, br, hi=0)
    for k in range(4): t = q + 2.6 + k * .28; s.dot(x + R * .62 * math.sin(t), y + R * .62 * math.cos(t), R * .055, '#f3e2b8', None, br * 1.05)


def twig_rhodo(seed, bloom=1.0, W=.62):
    """Ends of three or four twigs seen from outside: whorls of long leathery leaves around a round head of violet flowers."""
    s = Spray(W, W, 460, seed); r = s.r; L_ = ('#24502a', '#5b8a45'); heads = [(-.13, .17), (.14, .20), (.0, .41), (-.17, .42), (.19, .42)]; r.shuffle(heads); heads = heads[:4]
    for i in range(46): x, y = r.uniform(-W / 2, W / 2), r.uniform(0, W); s.leaf(x * .8, y * .85, math.degrees(math.atan2(x, y - W * .4)) + r.normal(0, 40), r.uniform(.10, .15), 'rhodo', *L_, .48, r.uniform(.6, 1.), .16, .01, vein=.4)
    for i, (hx, hy) in enumerate(heads):
        hx += r.normal(0, .02); hy += r.normal(0, .02); n = r.integers(9, 13); g = r.uniform(0, 360); fl = r.random() < bloom
        for ly, br, l in ((0, .78, 1.0), (1, 1.0, .86)):
            for k in range(n if not ly else n - 3): a = g + 360 * (k + .5 * ly + r.uniform(-.2, .2)) / n; t = math.radians(a); s.leaf(hx + .016 * math.sin(t), hy + .016 * math.cos(t), a, r.uniform(.115, .165) * l, 'rhodo', *L_, br * (1.0 + .16 * math.cos(t)) * r.uniform(.86, 1.12), r.uniform(.70, 1.02), .30, .015, vein=.45)
        if fl:
            R = r.uniform(.066, .082); pal = ('#9a5cba', '#d3a2e2') if r.random() < .7 else ('#b273c8', '#e6c2ee')
            for ly, br, m, q in ((0, .60, 13, 1.0), (1, .84, 11, .80), (2, 1.10, 9, .54)):
                for k in range(m): t = k * 2.39996 + seed + ly; e = R * q * (math.sqrt((k + .6) / m) if ly == 2 else r.uniform(.8, 1.05)); floret(s, hx + e * math.sin(t), hy + .006 + e * math.cos(t) * .94, r.uniform(.024, .031), *pal, br * (1 + .14 * math.cos(t)))
        else:
            for k in range(5): t = r.uniform(0, TAU); s.leaf(hx, hy, math.degrees(t), .035, 'rhodo', '#8db255', '#b9d070', 1.05, .8, .2, 0)
            s.dot(hx, hy, .011, '#93b45a', '#c0cf7a')
    return s.done()


def truss(seed, W=.27):
    """A round head of some thirty open bells, seen from outside: lit in the middle, darker where it turns away."""
    s = Spray(W, W, 300, seed); r = s.r; pal = ('#8f52b4', '#cf9ae0') if seed % 3 else ('#a968c4', '#e4c0ee')
    for n, e, q, br in ((14, .090, .033, .60), (10, .064, .035, .82), (6, .036, .036, 1.02), (2, .010, .036, 1.16)):
        g = r.uniform(0, TAU)
        for k in range(n): t = g + TAU * (k + r.uniform(-.25, .25)) / n; d = e * r.uniform(.88, 1.10); floret(s, d * math.sin(t), W / 2 + d * math.cos(t), q * r.uniform(.88, 1.08), *pal, br * (1 + .12 * math.cos(t)))
    return s.done()


def whorl(seed, W=.60):
    """The end of a twig from above: long leathery leaves around a bud."""
    s = Spray(W, W, 420, seed); r = s.r; L_ = ('#234d29', '#5f8f48'); c = W / 2
    for i in range(26): t = r.uniform(0, TAU); d = r.uniform(.02, .16); s.leaf(d * math.sin(t), c + d * math.cos(t), math.degrees(t) + r.normal(0, 38), r.uniform(.11, .16), 'rhodo', *L_, r.uniform(.40, .58), r.uniform(.7, 1.), .16, .01, vein=.4)
    for n, br, l in ((11, .76, .245), (9, .98, .215), (6, 1.14, .135)):
        g = r.uniform(0, 360)
        for k in range(n): a = g + 360 * (k + r.uniform(-.24, .24)) / n; t = math.radians(a); s.leaf(.014 * math.sin(t), c + .014 * math.cos(t), a, l * r.uniform(.80, 1.08), 'rhodo', *L_, br * (1 + .12 * math.cos(t)) * r.uniform(.84, 1.14), r.uniform(.78, 1.10), .30, .012, vein=.45)
    for k in range(5): t = r.uniform(0, TAU); s.leaf(0, c, math.degrees(t), .036, 'rhodo', '#8db255', '#b9d070', 1.05, .8, .2, 0)
    return s.done()


def dome(b, p, up, R, m, group, net, wind=0., pic=None):
    """A picture laid over a small dome. net 1: four triangles (leaves that droop around the end of a twig), 2: ten (a head of flowers: round from every side). R: half its width."""
    p, up = np.asarray(p, float), np.asarray(up, float); up = up / np.linalg.norm(up); g = b.r.normal(0, 1, 3); g -= up * (g @ up); g /= np.linalg.norm(g); s_ = np.cross(g, up); k = int(b.r.integers(m.n)) if pic is None else pic; f0 = len(b.f); sid = b._sid(); rn = float(b.r.random()); old = b._an; b._an = (wind, 0, 0)
    at = lambda u, v, z: p + (s_ * u + g * v) * R + up * R * z
    if net == 1:
        Q = [(-1, -1), (1, -1), (1, 1), (-1, 1)]; C_ = at(0, 0, .16); X = [at(u, v, -.30 + b.r.uniform(-.10, .10)) for u, v in Q]
        for i in range(4): j = (i + 1) % 4; b.face((X[i], X[j], C_), m, ((2 * k + (Q[i][0] + 1) / 2, (Q[i][1] + 1) / 2), (2 * k + (Q[j][0] + 1) / 2, (Q[j][1] + 1) / 2), (2 * k + .5, .5)), rn, False, sid)
    else:
        # a flat crown, then steep sides that end in the four corners of the picture (beyond its round edge): from the side a head, no pointed hat
        T_ = [at(.50 * x, .50 * y, .68) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))]; Tu = [(2 * k + .5 + .21 * x, .5 + .21 * y) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))]; B_ = [at(1.06 * x, 1.06 * y, -.50) for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))]; Bu = [(2 * k + .5 + .5 * x, .5 + .5 * y) for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        for a, u in (((T_[0], T_[1], T_[2]), (Tu[0], Tu[1], Tu[2])), ((T_[0], T_[2], T_[3]), (Tu[0], Tu[2], Tu[3])), *[((T_[i], B_[i], T_[(i + 1) % 4]), (Tu[i], Bu[i], Tu[(i + 1) % 4])) for i in range(4)], *[((T_[i], B_[i - 1], B_[i]), (Tu[i], Bu[i - 1], Bu[i])) for i in range(4)]): b.face(a, m, u, rn, False, sid)
    b._an = old; b.cards.append(dict(f0=f0, f1=len(b.f), out=up, group=group, keep=1., k=k, size=(2 * R, 2 * R)))


def core(b, c, q, m, group, k=.80, n=4):
    """The inside of a mass of leaves: cards that cross each other, dark and with a ragged edge. A closed body showed its flat faces and straight edges wherever one looked in from near."""
    c, q = np.asarray(c, float), np.asarray(q, float); a = b.r.uniform(0, math.pi)
    for i in range(n):
        if i == 2: nrm = np.array([.30 * math.cos(a), .30 * math.sin(a), 1.]); d = np.array([math.cos(a + 1.2), math.sin(a + 1.2), 0.]); w = h = 2 * k * (q[0] + q[1]) / 2; at = c + (0, 0, .12 * q[2])
        else: t = a + (0, 1.57, 0, .78)[i]; nrm = np.array([math.cos(t), math.sin(t), .12]); d = np.array([.10 * math.cos(t + 1.57), .10 * math.sin(t + 1.57), 1.]); w = 2 * k * (q[0] + q[1]) / 2; h = 2 * k * q[2] * 1.15; at = c + b.r.normal(0, .05, 3)
        d = d - nrm * (d @ nrm) / (nrm @ nrm); d /= np.linalg.norm(d); b.card(at - d * h / 2, d, nrm, w, h, m, group, out=nrm * .3 + np.array([0, 0, 1.]), seg=1, wind=.05)


def inside(seed, kind, W=1.5):
    """Leaves in the shade, closed in the middle and ragged at the edge."""
    s = Spray(W, W, 460, seed); r = s.r; shape, l0, l1, L_, n = dict(alder=('round', .085, .125, ('#27521f', '#5c8a36'), 760), kestane=('kestane', .17, .245, ('#2c5a22', '#66903a'), 560), rhodo=('rhodo', .12, .20, ('#1c4022', '#477038'), 620))[kind]; i = tries = 0
    while i < n and tries < 9 * n:
        tries += 1; f = i / n; t = r.uniform(0, TAU); d = W * .47 * math.sqrt(r.random()); i += bool(s.leaf(d * math.sin(t), W / 2 + d * math.cos(t), math.degrees(t) + r.normal(0, 70), r.uniform(l0, l1), shape, *L_, (.58 + .44 * f) * r.uniform(.82, 1.18), r.uniform(.72, 1.05), .18, .01, vein=.35))
    return s.done()


def rhodo(name, seed, lobes, ends, cards, stems, skirt):
    """A sprawling bush: several stems, each with its own mass of leaves, the lowest lie on the ground; at the end of a twig a whorl of leaves, on most of them a round head of flowers."""
    b = Leafy(name, seed); r = b.r; tw = Q.twigs('twig_rhodo', [twig_rhodo(300 + i, 0.) for i in range(4)], soft=.30, rough=.5, spec=.3); wh = Q.twigs('whorl_rhodo', [whorl(320 + i) for i in range(4)], soft=.30, rough=.5, spec=.3); tr = Q.twigs('truss_rhodo', [truss(340 + i) for i in range(5)], soft=.45, rough=.6, spec=.15); ins = Q.twigs('inside_rhodo', [inside(360 + i, 'rhodo') for i in range(2)], soft=.30, rough=.6, spec=.1); bk = Q.bark('rhodo_bark', '#8a7460', '#584838', .006)
    for e in stems: e = np.array(e, float); limb(b, [(e[0] * .12, e[1] * .12, -.15), (e[0] * .45, e[1] * .5, e[2] * .42), e], .036, .012, bk, 4, 2)
    L = [(np.array(c, float), np.array(q, float)) for c, q in lobes]; top = max(c[2] + q[2] for c, q in L); wind = lambda p: .02 + .10 * max(0., p[2]) / top; up = np.array([0, 0, 1.])
    for i, (c, q) in enumerate(L): core(b, c, q, ins, 'rhodo_in', .74 if i < 3 else .60, 3 if i < 3 else 2)
    crown(b, lobes, cards, tw, 'rhodo', .56, .56, (0, 0, top * .3), wind, flat=.45, low=-.80, bend=.24, hang=.35, spread=.8)
    for i in range(skirt):                                                      # the lowest twigs reach the ground: no bush stands on air
        a = TAU * (i + r.uniform(-.3, .3)) / skirt; d = np.array([math.cos(a), math.sin(a), 0.]); R = max(c @ d + q[0] * math.sqrt(max(0., 1 - (np.linalg.norm(c - d * (c @ d) - up * c[2]) / q[0]) ** 2)) for c, q in L if c[2] - q[2] < .35); b.card(d * (R - .30) + up * r.uniform(.30, .40), d * .80 - up * .56, d * .45 + up * .9, .60, .56, tw, 'rhodo', out=d * .4 + up, bend=.16, seg=1, wind=.01)
    P_ = []; tries = 0
    while len(P_) < ends and tries < 6000:
        tries += 1; j = int(r.integers(len(L))); c, q = L[j]; d = r.normal(0, 1, 3); d /= np.linalg.norm(d); p = c + d * q * r.uniform(.94, 1.06)
        if d[2] < -.15 or p[2] < .22 or any(i != j and (((p - c2) / q2) ** 2).sum() < .86 for i, (c2, q2) in enumerate(L)) or any(np.linalg.norm(p - x) < .29 - tries * .00002 for x, _ in P_): continue
        n = d / q; n /= np.linalg.norm(n); n = n * .8 + up * .45 + r.normal(0, .16, 3); n /= np.linalg.norm(n); P_.append((p, n)); dome(b, p, n, r.uniform(.25, .32), wh, 'whorl', 1, wind(p))
        if r.random() < .88: R = r.uniform(.105, .140); dome(b, p + n * (R * .36 + .025), n + r.normal(0, .12, 3), R, tr, 'truss', 2, wind(p))
    b.extras = dict(kind='plant'); return b


def rhododendron_a(): return rhodo('rhododendron_a', 31, [((-.10, .05, 1.22), (.80, .74, .72)), ((-.88, -.22, .74), (.66, .62, .60)), ((.78, .30, .92), (.60, .60, .60)), ((.22, -.72, .52), (.66, .54, .48)), ((-.35, .74, .58), (.64, .54, .52)), ((-1.32, .30, .34), (.46, .44, .36)), ((1.20, -.28, .40), (.50, .46, .40)), ((.38, .02, 1.76), (.40, .36, .36))], 34, 48, [(-.85, -.2, .8), (.75, .28, .95), (.2, -.65, .55), (-.1, .05, 1.35), (.38, .0, 1.7)], 14)
def rhododendron_b(): return rhodo('rhododendron_b', 33, [((-.08, .04, .66), (.58, .54, .50)), ((-.62, .16, .36), (.46, .42, .38)), ((.52, -.20, .42), (.48, .46, .42)), ((.16, .02, 1.02), (.30, .28, .28))], 17, 28, [(-.5, .14, .4), (.42, -.14, .5), (.12, .02, .95)], 10)


# ==================================================================================================== trees
def twig_tree(seed, kind):
    """A leafy branch end, 1.0 × 1.0 m."""
    s = Spray(1.0, 1.0, 460, seed); r = s.r; alder = kind == 'alder'; L_ = ('#2f5f27', '#6f9c40') if alder else ('#35682a', '#7fa644')
    for ly, br in ((0, .46), (1, .76), (2, 1.0)):
        for k in range(7 if alder else 6):
            a0 = r.uniform(-74, 74); L = r.uniform(.5, .86) * (1 - abs(a0) / 260); t = math.radians(a0); pts = [np.array([r.uniform(-.06, .06), r.uniform(0, .12)])]; n = 9 if alder else 7
            for i in range(n): t += math.radians(r.normal(0, 7) + 2 * np.sign(a0)); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, .005, .0016, '#5e5142')
            for i in range(1, n + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1]))
                for sg in ((-1, 1) if i < n else (0,)):
                    if alder: s.leaf(*pts[i], g + sg * r.uniform(36, 68), r.uniform(.080, .115), 'round', *L_, br * r.uniform(.85, 1.15), r.uniform(.7, 1.05), .18, .004, vein=.30)
                    else: s.leaf(*pts[i], g + sg * r.uniform(30, 62), r.uniform(.17, .235), 'kestane', *L_, br * r.uniform(.85, 1.15), r.uniform(.75, 1.05), .16, .006, vein=.35)
            if ly == 2 and alder and r.random() < .6: i = r.integers(4, n); [s.dot(pts[i][0] + r.uniform(-.03, .03), pts[i][1] - r.uniform(0, .03), .011, '#4a3a2a', '#6f7a3a', squash=.75) for _ in range(3)]
            if ly == 2 and not alder and r.random() < .85:                      # long cream catkins
                for q in range(r.integers(2, 5)):
                    g = math.radians(a0 + r.uniform(-50, 50)); p = pts[r.integers(n - 2, n + 1)]
                    for j in range(16): e = p + np.array([math.sin(g), math.cos(g)]) * .0125 * j + (0, -.0009 * j * j * .35); s.dot(*e, .0075 * (1 - j / 30), '#d9d298', '#f0ebc0', r.uniform(.85, 1.1)) if abs(e[0]) < .48 and 0 < e[1] < .985 else None
    return s.done()


def tree(name, seed, H, kind, trunks, lobes, count, size, bark_, bare=False, inner=.80):
    b = Leafy(name, seed); r = b.r; bk = Q.bark(*bark_); tw = Q.twigs('twig_' + kind, [twig_tree(seed * 10 + i, kind) for i in range(5)], soft=.55, rough=.6, spec=.15);
    for w_, (x, y, r0, h, lean) in enumerate(trunks):
        n = 9; rows = []; ph = r.uniform(0, 6)
        for z, k in ((-.5, 1.9), (-.05, 1.45), (.25, 1.14), (.9, 1.0), (h * .5, .84), (h * .8, .66), (h, .45)): u = max(0, z) / h; ax = (x + lean[0] * u ** 1.3 + .05 * math.sin(z * 1.1 + ph), y + lean[1] * u ** 1.3 + .05 * math.cos(z * .9 + ph)); R = r0 * k; rows.append([(ax[0] + (R + .10 * r0 * max(0, k - 1) * 2 * math.cos(4 * TAU * i / n)) * math.cos(TAU * i / n), ax[1] + (R + .10 * r0 * max(0, k - 1) * 2 * math.cos(4 * TAU * i / n)) * math.sin(TAU * i / n), z) for i in range(n)])
        skin(b, rows, bk, True)
        for i, (c, q) in enumerate(lobes):
            if (i % len(trunks) == w_) if bare else c[2] < h * 1.5 and r.random() < .62 / len(trunks) + .25: z0 = h * r.uniform(.45, .95); z0 = max(1.5, min(z0, c[2] - .55 * math.hypot(c[0] - x, c[1] - y))) if bare else z0; p = np.array([x + lean[0] * (z0 / h) ** 1.3, y + lean[1] * (z0 / h) ** 1.3, z0]); e = np.array(c, float) * (.9, .9, 1); limb(b, [p, p + (e - p) * .45 + (0, 0, -.10), e], .36 * r0, .02, bk, 4, 2)
    ins = Q.twigs('inside_' + kind, [inside(seed * 10 + 7 + i, kind) for i in range(2)], soft=.55, rough=.6, spec=.1)
    for i, (c, q) in enumerate(lobes): core(b, c, q, ins, kind + '_in', inner, 4) if i < len(lobes) - 2 else None
    top = max(c[2] + q[2] for c, q in lobes); wind = lambda p: .06 + .22 * max(0., p[2] - 2.2) / top; crown(b, lobes, count, tw, kind, size, size, (0, 0, top * .52), wind, flat=.62, low=-.78, bend=.25); b.extras = dict(kind='tree', trunk=round(trunks[0][2], 2)); return b


def alder():
    """Black alder by the stream: three grey stems out of one root, tall narrow crown, dark round leaves."""
    lobes = [((-1.0, -.35, 3.5), (.98, .95, .66)), ((1.1, .2, 4.0), (.98, .95, .70)), ((-.1, -1.25, 4.75), (1.0, .88, .70)), ((.1, 1.30, 5.0), (1.0, .92, .72)), ((-.95, .1, 6.0), (1.0, .96, .72)), ((.95, -.25, 6.7), (.96, .94, .72)), ((-.1, .55, 7.75), (.96, .92, .74)), ((-1.75, .5, 2.55), (.68, .68, .40)), ((1.8, -.55, 2.85), (.68, .68, .40)), ((.15, -.1, 8.95), (.72, .72, .80))]
    return tree('alder', 41, 9.5, 'alder', [(0, 0, .17, 6.6, (.1, .1)), (-.24, .12, .12, 5.2, (-.75, .15)), (.22, -.10, .11, 5.0, (.8, -.2))], lobes, 335, 1.0, ('bark_alder', '#8f897c', '#565046', .008, .05, .4), bare=True, inner=.82)


def chestnut():
    """Sweet chestnut: thick furrowed trunk, long toothed leaves, cream catkins. The leaves hang in single masses, each at the end of its own branch: between them one sees the trunk and the sky."""
    r = np.random.default_rng(12); lobes = []
    for n, R, z, q, a in ((5, 2.45, 4.25, (1.22, 1.15, .78), .35), (4, 2.10, 6.35, (1.24, 1.16, .84), 1.1), (3, 1.35, 8.45, (1.18, 1.10, .82), .2), (1, .15, 10.15, (1.10, 1.02, .80), 0)):
        for i in range(n): t = TAU * i / n + a; k = r.uniform(.86, 1.12); lobes.append(((R * k * math.cos(t), R * k * math.sin(t), z + r.uniform(-.42, .42)), tuple(v * r.uniform(.86, 1.10) for v in q)))
    lobes += [((.9, -2.9, 5.35), (.62, .60, .40)), ((-.7, 2.7, 7.55), (.60, .62, .42))]
    return tree('chestnut', 43, 10.9, 'kestane', [(0, 0, .35, 8.6, (.25, -.15))], lobes, 435, 1.14, ('bark_kestane', '#8c7a66', '#4c4036', .022, .045), bare=True, inner=.80)


# ==================================================================================================== hazel, ferns, butterbur
def twig_hazel(seed, W=.62):
    """Round toothed leaves, light nuts in frilly green husks."""
    s = Spray(W, W, 480, seed); r = s.r; L_ = ('#2f5f28', '#74a042')
    for ly, br in ((0, .44), (1, .74), (2, 1.0)):
        for k in range(6):
            a0 = r.uniform(-70, 70); L = W * r.uniform(.5, .84) * (1 - abs(a0) / 250); t = math.radians(a0); pts = [np.array([r.uniform(-.04, .04), r.uniform(0, .06)])]; n = 7
            for i in range(n): t += math.radians(r.normal(0, 7)); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, .0035, .0014, '#7a624a')
            for i in range(1, n + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1])); sg = (1 if i % 2 else -1) if i < n else 0; s.leaf(*pts[i], g + sg * r.uniform(34, 66), r.uniform(.060, .094), 'hazelleaf', *L_, br * r.uniform(.82, 1.16), r.uniform(.68, 1.05), .22, .006, vein=.40)
            if ly == 2 and r.random() < .55:
                i = r.integers(2, n); x, y = pts[i] + (r.uniform(-.02, .02), -.012)
                for q in range(r.integers(2, 4)):
                    u, v = x + r.uniform(-.018, .018), y + r.uniform(-.018, .012)
                    for z in range(6): s.leaf(u, v + .006, z * 60 + r.normal(0, 12), .021, 'petal', '#8fae52', '#b9cf78', 1.0, .7, .2, 0, vein=0)
                    s.dot(u, v, .0085, '#c69a5c', '#a87a40', 1.0)
    return s.done()


def hazel_bush():
    b = Green('hazel_bush', 51); r = b.r; m = Q.twigs('twig_hazel', [twig_hazel(510 + i) for i in range(5)], soft=.55, rough=.6, spec=.15); dk = Q.deep('hazel_deep2', '#254a1c', '#58823a', .13); bk = Q.bark('hazel_bark', '#9a8a72', '#6a5a48', .003, spots=.6)
    lobes = [((-.75, -.10, 1.45), (.80, .78, .66)), ((.78, .12, 1.55), (.80, .78, .70)), ((0, -.72, 1.50), (.80, .68, .66)), ((.05, .75, 1.60), (.80, .70, .66)), ((-.25, .0, 2.25), (.82, .80, .62)), ((.38, -.05, 2.45), (.70, .70, .55)), ((-1.05, .35, .85), (.50, .50, .42)), ((1.05, -.35, .90), (.50, .50, .42))]
    for i in range(9): a = TAU * i / 9 + r.uniform(-.2, .2); e = np.array([math.cos(a) * r.uniform(.5, .95), math.sin(a) * r.uniform(.5, .9), r.uniform(1.4, 2.2)]); limb(b, [(math.cos(a) * .10, math.sin(a) * .10, -.12), (e[0] * .42, e[1] * .42, e[2] * .55), e], .034, .010, bk, 4, 2)
    for i, (c, q) in enumerate(lobes[:6]): b.blob(*c, q[0] * .62, q[1] * .62, q[2] * .58, dk, i + 9, .28, 7, 4)
    crown(b, lobes, 190, m, 'hazel', .66, .66, (0, 0, 1.0), lambda p: .03 + .16 * max(0., p[2]) / 3, flat=.55, low=-.7, bend=.2, spread=.65); b.extras = dict(kind='plant'); return b


def frond_big(seed, L=1.30, W=.52, px=560):
    """Leaf of a shield fern: feathers with toothed lobes, fresh green."""
    p = Paint(W, L, px, seed); r = p.r; A, B2, Y = rgb('#2f6a2a'), rgb('#6fa03e'), rgb('#a3c258'); stem = path(r, 0, 0, r.normal(0, 3), L * .97, r.normal(0, 7), 8, 1.0); S_ = np.array(stem); n = 27; tone = r.uniform(.15, .75); at = lambda t: np.array([np.interp(t * 8, np.arange(9), S_[:, 0]), np.interp(t * 8, np.arange(9), S_[:, 1])])
    for i in range(8): p.line(stem[i], stem[i + 1], .011 * (1 - i / 10), col(rgb('#8d9a50' if i > 1 else '#7a6238')), 200)
    for i in range(n):
        t = .12 + .87 * i / (n - 1); q = at(t); l = (W / 2 - .015) * min(1, (t - .03) / .30) ** .7 * (1 - t) ** .55 * 1.24 + .010
        for sg in (-1, 1):
            a = math.radians(sg * (76 - 30 * t) + r.normal(0, 2.5)); d = np.array([math.sin(a), math.cos(a)]); u = np.array([d[1], -d[0]]); m = max(4, int(l / .0125)); c0 = blend(blend(A, B2, tone + r.uniform(-.2, .2)), Y, max(0, t - .72) * 2); w = .021 * (.6 + .4 * (1 - t)); 
            for j in range(m):
                f = (j + .5) / m; e = q + d * l * f + np.array([0, -.03 * l * f * f]); ww = w * (1.12 - f) ** .8 + .003
                for s2 in (-1, 1): br = r.uniform(.88, 1.10) * (1.08 if s2 * sg < 0 else .84); tip = e + u * s2 * ww + d * ww * .7; p.poly([e - d * l / m * .56, e - d * l / m * .30 + u * s2 * ww * .85, tip, e + d * l / m * .56], col(c0, br), 120 + 60 * (s2 * sg < 0))
            p.line(q, q + d * l * .97, .0024, col(blend(c0, Y, .45), 1.05), 220)
    return p.done(.025, 1.1)


_pic = {}
def pics(k, f):
    if k not in _pic: _pic[k] = f()
    return _pic[k]


def ferns(): return pics('fern', lambda: Q.twigs('frond_big', [frond_big(610 + i) for i in range(5)], soft=.62, rough=.6, spec=.2))
def grass(): return pics('grass', lambda: Q.twigs('tuft_k', [G.tuft(620 + i) for i in range(4)], soft=.65, rough=.7, spec=.1))


def fern_at(b, x, y, z, L, n, m, el=(72, 20, -38), y0=None, W=.40, segs=3, spread=.2, group='fern', wind=None):
    r = b.r; y0 = r.uniform(0, 360) if y0 is None else y0
    for i in range(n): l = L * r.uniform(.80, 1.10); a = y0 + 360 * (i + r.uniform(-spread, spread)) / n; k = r.uniform(-9, 9); b.strip((x, y, z), a, l, l * W, m, group, (el[0] + k, el[1] + k, el[2] + r.uniform(-12, 8)), 17, segs, (math.cos(math.radians(a)) * .5, math.sin(math.radians(a)) * .5, 1.), wind or W_(.35), r.normal(0, 6))


def fern_big():
    b = Green('fern_big', 61); m = ferns(); fern_at(b, 0, 0, -.02, 1.22, 11, m, (74, 26, -40)); fern_at(b, .02, .02, .0, .92, 7, m, (82, 52, 4)); fern_at(b, .62, .22, -.02, .80, 8, m); fern_at(b, -.58, -.26, -.02, .84, 8, m); b.extras = dict(kind='plant'); return b


def leaf_butterbur(seed, R=.5):
    """Round leaf as big as an umbrella: rays of veins, wavy rim, notch at the stalk. The stalk joins at the middle."""
    px = 420; n = px; W = 1.0; yy, xx = np.mgrid[0:n, 0:n]; x = (xx + .5) / n * W - W / 2; y = W / 2 - (yy + .5) / n * W; r = np.random.default_rng(seed); a = np.arctan2(x, y); d = np.hypot(x, y); P = np.stack([x.ravel(), y.ravel(), np.full(x.size, seed * 1.7)], 1).astype(np.float32); nz = (fbm(P, 5, 4, .55, seed) - .5).reshape(n, n); fine = (fbm(P, 22, 3, .6, seed + 1) - .5).reshape(n, n)
    rim = .470 * (1 - .055 * np.cos(3 * a + r.uniform(0, 6)) * .5 - .012 * np.sin(23 * a + 3 * nz * 3)); notch = np.abs(np.abs(a) - math.pi) < .30 * np.clip(d / .30, .0, 1.) ** .3; notch &= y < -.02; al = (d < rim) & ~notch
    v = np.zeros_like(d); k = 9
    for i in range(-k // 2 + 1, k // 2 + 1):
        t = i * .62 + r.normal(0, .03); u, w = np.sin(t), np.cos(t); s_ = x * u + y * w; q = x * w - y * u; q = q + .03 * np.sin(s_ * 9 + i); v = np.maximum(v, np.exp(-(q / (.0055 * (1.25 - s_ * 1.6).clip(.3))) ** 2) * (s_ > 0))
        for sg in (-1, 1):
            for j in range(2, 6): s0 = j * .085; e = s_ - s0 - np.abs(q) * .75; v = np.maximum(v, .55 * np.exp(-(e / .0042) ** 2) * (q * sg > 0) * (np.abs(q) < .16) * (s_ > 0))
    A, B2 = C('#2c6426'), C('#72a83f'); t = np.clip(.42 + 1.3 * nz + .25 * (d / .47) + .35 * fine, 0, 1)[..., None]; c = A + (B2 - A) * t; c = c * (1 - .16 * np.exp(-((d - .47) / .02) ** 2))[..., None]; vv = v[..., None] * .55; c = c * (1 - vv) + np.minimum(c * 1.7 + .03, .6) * vv; h = -.010 * v + .018 * nz + .006 * fine; return np.dstack([c, al.astype(np.float32), h]).astype(np.float32)


def plate_leaf(b, p, up, yaw, R, m, group, cup=.18, wind=None, pic=None):
    """Round leaf on a net of 3 × 3 points: the rim droops, the middle lies lower. up: its upper side."""
    p, up = np.asarray(p, float), np.asarray(up, float); up /= np.linalg.norm(up); f = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.]); f = f - up * (f @ up); f /= np.linalg.norm(f); s_ = np.cross(f, up); k = int(b.r.integers(m.n)) if pic is None else pic; f0 = len(b.f); sid = b._sid(); rn = float(b.r.random()); N = 3; g = np.linspace(-1, 1, N); X = [[None] * N for _ in g]
    for i, v in enumerate(g):
        for j, u in enumerate(g): d2 = u * u + v * v; X[i][j] = p + (s_ * u + f * v) * R + up * R * (cup * (1 if 0 < d2 < 1.5 else 0) - cup * 1.1 * (d2 > 1.5) + b.r.normal(0, .035) * (d2 > 0))
    old = b._an; b._an = (wind if wind is not None else 0., 0, 0)
    for i in range(N - 1):
        for j in range(N - 1): u0, u1, v0, v1 = j / 2, (j + 1) / 2, i / 2, (i + 1) / 2; b.face((X[i][j], X[i][j + 1], X[i + 1][j + 1], X[i + 1][j]), m, ((2 * k + u0, v0), (2 * k + u1, v0), (2 * k + u1, v1), (2 * k + u0, v1)), rn, False, sid)
    b._an = old; b.cards.append(dict(f0=f0, f1=len(b.f), out=up, group=group, keep=1., k=k, size=(2 * R, 2 * R)))


def butterbur():
    b = Green('butterbur', 63); r = b.r; m = Q.twigs('butterbur', [leaf_butterbur(630 + i) for i in range(4)], soft=.60, rough=.5, spec=.25); st = Mat('bb_stalk', lambda q: dict(c=sc(mix(C('#7f9a52'), C('#8a6a5a'), step(q.z, .30, 0) * .6), .8 + .4 * q.fbm(30, 2, .6, 3)), h=np.zeros(q.n), paint=0., rough=.6), avg='#76904e', rough=.6, spec=.2); got = []
    for R0, n, h, rr in ((.0, 3, .94, .38), (.40, 7, .78, .36), (.74, 10, .56, .33), (1.00, 11, .34, .28), (1.16, 8, .16, .22)):
        for i in range(n):
            a = TAU * (i + r.uniform(-.25, .25)) / n + R0 * 3; q = R0 * r.uniform(.85, 1.12) + (.12 if R0 == 0 else 0); x, y = q * math.cos(a) * 1.05, q * math.sin(a) * .85; z = h * r.uniform(.88, 1.12); R = rr * r.uniform(.82, 1.16); up = np.array([math.cos(a) * (.20 + .42 * R0), math.sin(a) * (.20 + .42 * R0), 1.]) + r.normal(0, .12, 3); f = (x * .35 + r.normal(0, .05), y * .35 + r.normal(0, .05), -.05); b.tube([f, ((f[0] + x) / 2 + .04, (f[1] + y) / 2, z * .62), (x, y, z - .02)], [.017, .012, .009], st, 3); plate_leaf(b, (x, y, z), up, math.degrees(a), R, m, 'leaf', wind=W_(.12)); got.append((x, y))
    b.extras = dict(kind='plant'); return b


# ==================================================================================================== garden
def blade_corn(seed, L=.95, W=.13):
    """Leaf of maize: long ribbon with a pale middle rib, wavy rim."""
    n0, n1 = 60, 440; yy, xx = np.mgrid[0:n1, 0:n0]; t = 1 - (yy + .5) / n1; x = ((xx + .5) / n0 - .5) * W; r = np.random.default_rng(seed); w = W / 2 * .92 * np.clip(np.sin(np.pi * np.clip(t * .86 + .10, 0, 1)) ** .55, 0, 1) * np.where(t > .55, np.clip((1 - t) / .45, 0, 1) ** .55, 1); a = np.abs(x) < w; f = np.abs(x) / np.maximum(w, 1e-4); nz = (fbm(np.stack([x.ravel() * 9, t.ravel() * 2.2, np.full(x.size, seed * 2.)], 1).astype(np.float32), 2.5, 4, .6, seed) - .5).reshape(n1, n0); A, B2 = C('#3f7a2a'), C('#8fb84c'); c = A + (B2 - A) * np.clip(.45 + 1.4 * nz + .18 * np.sin(x * 900), 0, 1)[..., None]; rib = np.exp(-(x / .0052) ** 2)[..., None] * .7; c = c * (1 - rib) + C('#c5d394') * rib; c = np.where((t > .93)[..., None], C('#b59a55') * .9, c); return np.dstack([c, a.astype(np.float32), -.006 * rib[..., 0] - .008 * f]).astype(np.float32)


def tassel(seed):
    p = Paint(.34, .42, 300, seed); r = p.r
    for i in range(11):
        P = path(r, 0, .03 + .012 * i, r.uniform(-34, 34), r.uniform(.20, .34), r.normal(0, 22), 6, 3.0)
        for j in range(6): p.line(P[j], P[j + 1], .0035, col(rgb('#b7a85c')), 100)
        for j in range(44): q = j / 44 * 6; k = min(5, int(q)); e = P[k] + (P[k + 1] - P[k]) * (q - k); g = r.uniform(0, TAU); p.line(e, e + np.array([math.cos(g), math.sin(g)]) * .010, .0042, col(blend(rgb('#d2bf78'), rgb('#a98a4c'), r.random()), r.uniform(.85, 1.15)), 160)
    return p.done(.01, 1.1)


def cob(b, p, d, m, n=6):
    """Ear in its husk, silk at the tip."""
    p, d = np.asarray(p, float), np.asarray(d, float); d /= np.linalg.norm(d); b.tube([p, p + d * .07, p + d * .17, p + d * .23], [.014, .028, .025, .008], m, n)


def corn_patch():
    b = Green('corn_patch', 71); r = b.r; m = Q.twigs('corn_blade', [blade_corn(710 + i) for i in range(4)], soft=.55, rough=.55, spec=.2); tm = Q.twigs('corn_tassel', [tassel(720 + i) for i in range(3)], soft=.5, rough=.8, spec=.05); st = Mat('corn_stalk', lambda q: dict(c=sc(mix(C('#6f9440'), C('#a8b468'), step(np.abs(np.sin(q.z * 15.7)), .10, .0) * .8), .75 + .5 * q.fbm(26, 3, .6, 2)), h=.004 * step(np.abs(np.sin(q.z * 15.7)), .10, 0), paint=0., rough=.6), avg='#6f8f40', rough=.6, spec=.2); hk = Mat('corn_husk', lambda q: dict(c=sc(mix(C('#7da343'), C('#b9c86e'), q.fbm((50, 50, 5), 3, .6, 4)), .8 + .4 * q.fbm(20, 2, .6, 5)), h=np.zeros(q.n), paint=0., rough=.7), avg='#8fae4e'); so = Q.soil('corn_soil')
    for i, y in enumerate((-.66, 0, .66)):
        for j in range(7):
            x = -1.32 + .44 * j + (.2 if i % 2 else 0) + r.normal(0, .05); yy = y + r.normal(0, .05); H = r.uniform(1.75, 2.12); lean = r.normal(0, .05, 2); top = np.array([x + lean[0], yy + lean[1], H]); b.tube([(x, yy, -.08), (x + lean[0] * .4, yy + lean[1] * .4, H * .5), tuple(top)], [.017, .014, .007], st, 4, False); a0 = r.uniform(0, 180); n = 8
            for k in range(n):
                z = H * (.14 + .78 * k / (n - 1)); q = np.array([x + lean[0] * z / H, yy + lean[1] * z / H, z]); L = .82 * r.uniform(.85, 1.12) * (1 - .45 * abs(k / (n - 1) - .42) ** 1.2 * 1.6); a = a0 + 180 * k + r.normal(0, 16); e = np.interp(k, (0, n - 1), (52, 68)); b.strip(q, a, L, .115, m, 'corn', (e, e - 48 + r.normal(0, 8), -58 + 40 * k / n + r.normal(0, 10)), 20, 3, (math.cos(math.radians(a)) * .5, math.sin(math.radians(a)) * .5, 1.), W_(.10), r.normal(0, 14))
            for a in (0, 90): t = math.radians(a + a0); b.card(top - (0, 0, .03), (lean[0], lean[1], 1), (math.cos(t), math.sin(t), .1), .30, .38, tm, 'tassel', (0, 0, 1.), 0, 1, wind=W_(.12))
            if r.random() < .7: z = H * r.uniform(.42, .52); a = math.radians(a0 + 180 * r.integers(2) + r.normal(0, 25)); cob(b, (x, yy, z), (math.cos(a) * .45, math.sin(a) * .45, 1), hk)
    ridge(b, so, -1.62, 1.62, (-.66, 0, .66), .26, .09); b.extras = dict(kind='plant'); return b


def ridge(b, m, x0, x1, ys, w, h, low=-.12, n=6):
    """Hoed ridges of dark earth."""
    r = b.r
    for y in ys:
        rows = []
        for i in range(n + 1): x = x0 + (x1 - x0) * i / n; k = 1 if 0 < i < n else .5; j = r.uniform(-.02, .02, 5); rows.append([(x, y - w, low), (x + j[0], y - w * .55 + j[1], h * .55 * k + j[2] * .5), (x + j[3], y, h * k + j[4] * .5), (x + j[1], y + w * .55, h * .55 * k + j[0] * .5), (x, y + w, low)])
        for i in range(n):
            for j in range(4): b.face((rows[i][j], rows[i + 1][j], rows[i + 1][j + 1], rows[i][j + 1]), m)


def leaf_kale(seed, L=.52, W=.36):
    """Black cabbage: big puckered blue-green leaf with pale ribs and a curly rim."""
    n0, n1 = 280, 400; yy, xx = np.mgrid[0:n1, 0:n0]; t = 1 - (yy + .5) / n1; x = ((xx + .5) / n0 - .5) * W; r = np.random.default_rng(seed); P = np.stack([x.ravel(), t.ravel() * L, np.full(x.size, seed * 1.3)], 1).astype(np.float32); nz = (fbm(P, 9, 4, .6, seed) - .5).reshape(n1, n0); _, e, q, _ = cells(P * (1, 1, 0) + (0, 0, seed), .034, .9, seed); e, q = e.reshape(n1, n0), q.reshape(n1, n0); body = np.clip((t - .26) / .74, 0, 1); w = W / 2 * .90 * np.sin(np.pi * body ** .72) ** .60 * (1 + .10 * np.sin(t * 58 + 4 * nz) + .14 * nz); w = np.maximum(w, np.where(t < .32, .013, 0)); a = np.abs(x) < w; c = C('#2f5f4a') + (C('#6f9a76') - C('#2f5f4a')) * np.clip(.42 + 1.1 * nz + .30 * (q - .5) + .25 * step(e, 0, .012), 0, 1)[..., None]; v = np.exp(-(x / (.0075 * (1.2 - t))) ** 2)
    for i in range(7): t0 = .30 + i * .095; s_ = t - t0 - np.abs(x) * (1.5 + .1 * i); v = np.maximum(v, .75 * np.exp(-(s_ / .0085) ** 2) * (np.abs(x) < w * .85))
    v = v[..., None] * .75; c = c * (1 - v) + C('#c3d2b0') * v; c = c * (1 + .25 * np.exp(-((np.abs(x) - w) / .006) ** 2))[..., None]; return np.dstack([c, a.astype(np.float32), .014 * step(e, 0, .014) - .012 * v[..., 0] + .012 * nz]).astype(np.float32)


def kale_bed():
    b = Green('kale_bed', 73); r = b.r; m = Q.twigs('kale', [leaf_kale(730 + i) for i in range(4)], soft=.42, rough=.55, spec=.2); st = Mat('kale_stalk', lambda q: dict(c=sc(mix(C('#a9b48a'), C('#8a7f62'), step(q.z, .22, .02)), .75 + .5 * q.fbm(40, 3, .6, 2)), h=.004 * q.fbm(30, 2, .6, 3), paint=0., rough=.7), avg='#96a078'); so = Q.soil('kale_soil')
    for y in (-.33, .33):
        for j in range(5):
            x = -1.0 + .5 * j + (.12 if y > 0 else -.08) + r.normal(0, .03); yy = y + r.normal(0, .03); h = r.uniform(.20, .34); k = r.uniform(.82, 1.12); b.tube([(x, yy, -.05), (x + r.normal(0, .01), yy, h * .6), (x, yy, h + .10)], [.021, .020, .014], st, 5); y0 = r.uniform(0, 360)
            for i in range(12): f = i / 11; a = y0 + 137.5 * i; L = (.50 - .20 * f) * k * r.uniform(.9, 1.1); e = -6 + 76 * f + r.normal(0, 6); b.strip((x, yy, h * (.45 + .6 * f)), a, L, L * .70, m, 'kale', (e + 26, e - 4, e - 46 + 26 * f), 18, 2, (math.cos(math.radians(a)) * .6, math.sin(math.radians(a)) * .6, 1.), W_(.10), r.normal(0, 10))
    ridge(b, so, -1.28, 1.28, (-.33, .33), .28, .06); b.extras = dict(kind='plant'); return b


# ==================================================================================================== stones
def twig_ivy(seed, W=.42, H=.62):
    """Ivy hanging down a rock: the picture grows downwards (its upper edge is held)."""
    s = Spray(W, H, 420, seed); r = s.r; L_ = ('#2c5a2c', '#6d9a48')
    for ly, br in ((0, .5), (1, .8), (2, 1.0)):
        for k in range(4):
            x = r.uniform(-W * .36, W * .36); L = H * r.uniform(.5, .97); pts = [np.array([x, H - .01])]; n = 9
            for i in range(n): pts.append(pts[-1] + np.array([r.normal(0, .012), -L / n]))
            pts = [np.array([np.clip(p[0], -W / 2 + .02, W / 2 - .02), max(p[1], .01)]) for p in pts]; s.twig(pts, .0025, .0014, '#6a5a44')
            for i in range(1, n + 1):
                for sg in (-1, 1): s.leaf(*pts[i], 180 + sg * r.uniform(25, 80), r.uniform(.045, .070), 'ivy', *(L_ if r.random() > .14 else ('#7fa84a', '#a9c866')), br * r.uniform(.85, 1.15), r.uniform(.75, 1.05), .16, .008, vein=.45)
    return s.done()


def mossrock(seed=3): return pics('moss', lambda: granite('mossrock_k', moss=1.15, seed=3, c=('#5f6562', '#777a74', '#8a897e'), soil=.35))


def around(b, pts, fm, gm, fern=.5, L=.50, G_=.34):
    """Small ferns and grass at the foot of a stone."""
    r = b.r
    for x, y in pts:
        if r.random() < fern: fern_at(b, x, y, -.02, L * r.uniform(.8, 1.15), 5, fm, (62, 16, -34), segs=2)
        else:
            for a in (0, 90): t = math.radians(a + r.uniform(0, 90)); b.card((x, y, -.02), (x * .4, y * .4, 1), (math.cos(t), math.sin(t), .3), G_ * 1.25, G_, gm, 'grass', (x * .4, y * .4, 1.), .14, wind=W_(.7))


def boulder(b, x, y, z, rx, ry, rz, mat, seed, tris=460, planes=16, rough=.10, flat=None, rot=0., low=-.25):
    """Like rockform, but a fine rock is made first and then thinned to the given number of triangles, so edges stay where they are. → its points, faces."""
    from kit_crowd_reduce import reduce
    from kit_uludag_rocks import ico
    from shape import B
    P = rockform(B('t', 1), x, y, z, rx, ry, rz, mat, seed, 3, planes, rough, flat, rot, 9e9); V, T = reduce(P, ico(3)[1], tris, None); sid = b._sid(); rn = float(b.r.random()); T = np.array([t for t in T if V[t, 2].max() >= low])
    for t in T: b.face([V[i] for i in t], mat, None, rn, False, sid)
    return V, T


def moss_boulder_a():
    b = Green('moss_boulder_a', 81); m = mossrock(); fm, gm = ferns(), grass(); P, _ = boulder(b, 0, 0, .36, .80, .66, .74, m, 812, 480); rockform(b, .74, -.42, .12, .34, .28, .26, m, 814, 1, 9, .12, low=-.2); rockform(b, -.72, .38, .10, .30, .26, .22, m, 815, 1, 9, .12, low=-.2); around(b, [(-.78, -.30), (.35, -.72), (.88, .20), (-.20, .74), (-.95, .10)], fm, gm, .55); top = P[P[:, 2].argmax()]; fern_at(b, top[0] - .1, top[1], top[2] - .05, .38, 6, fm, (58, 10, -30), segs=2); b.extras = dict(kind='rock'); return b


def moss_boulder_b():
    b = Green('moss_boulder_b', 83); m = mossrock(); fm, gm = ferns(), grass(); boulder(b, 0, 0, .18, .48, .40, .42, m, 831, 240, 14, .12, low=-.2); rockform(b, .42, .22, .08, .22, .19, .17, m, 833, 1, 9, .12, low=-.2); around(b, [(-.50, -.16), (.23, -.47), (.06, .66)], fm, gm, .5, .40, .28); b.extras = dict(kind='rock'); return b


def curtain(b, sc_, n, at, ts, m, W=.44, H=.60, tiers=3, low=.05, drop=.62):
    """Ivy that comes over the upper edge of rocks and hangs down their side. sc_: the rocks (Embree), n: side that is covered (outward, level),
    at: a point in the middle, ts: places along the side. Over a gap between two rocks it hangs straight down, it is never pulled across."""
    r = b.r; n = np.array(n, float); s_ = np.array([-n[1], n[0], 0.]); zs = np.arange(2.3, .1, -.04)

    def hit(t, z):
        o = np.array(at, float) * (1, 1, 0) + s_ * t + n * 5 + (0, 0, z); q = sc_.run(o[None].astype(np.float32), (-n)[None].astype(np.float32), output=1); return None if q['primID'][0] < 0 else o - n * float(q['tfar'][0])
    for t in ts:
        t = t + r.normal(0, .04); top = next((z for z in zs if hit(t, z) is not None), None)
        if top is None: continue
        for j in range(tiers):
            if j and r.random() > .72 - .18 * j: break
            z0 = top + .07 - j * H * drop - r.uniform(0, .10); h = H * r.uniform(.85, 1.15); w = W * r.uniform(.85, 1.15); k = int(r.integers(m.n)); rows = []; last = None; f0 = len(b.f); sid = b._sid()
            for i, f in enumerate((0, .5, 1)):
                z = z0 - h * f; p = hit(t, min(z, top - .02)); p = last if p is None else p; p = p if p is not None else hit(t, top); p = p if last is None else p + n * (np.clip((last - p) @ n, -.16, .16) * -1 + (last - p) @ n); last = p; e = p + n * (.035 + .025 * f + .02 * (tiers - j)) if i else p - n * (.10 if j == 0 else -.03); c = np.array([e[0], e[1], max(z, .0)]); rows.append((c - s_ * w / 2, c + s_ * w / 2))
            for i in range(2): (A, B2), (D, E2) = rows[i], rows[i + 1]; v0, v1 = 1 - i / 2, 1 - (i + 1) / 2; b.face((A, B2, E2, D), m, ((2 * k + 1, v0), (2 * k, v0), (2 * k, v1), (2 * k + 1, v1)), float(r.random()), False, sid)
            b.cards.append(dict(f0=f0, f1=len(b.f), out=(n + (0, 0, .55)) / np.linalg.norm(n + (0, 0, .55)), group='ivy', keep=1., k=k, size=(w, h)))


def ivy_rocks():
    """Low outcrop beside the trail: three weathered blocks, ivy pours over their edges."""
    from trace import Scene
    b = Green('ivy_rocks', 85); r = b.r; m = granite('ivyrock', moss=.85, seed=5, c=('#646966', '#7d7f77', '#918e83'), soil=.5); iv = Q.twigs('twig_ivy', [twig_ivy(850 + i) for i in range(5)], soft=.40, rough=.5, spec=.25); fm, gm = ferns(), grass()
    R_ = [boulder(b, -.62, .12, .46, 1.06, .74, 1.02, m, 851, 360, 13, .09, [((0, 0, 1), .80), ((0, -1, .1), .78)], low=-.3), boulder(b, .72, -.02, .32, .92, .66, .74, m, 852, 300, 13, .10, [((.2, 0, 1), .82), ((0, -1, 0), .80)], low=-.3), boulder(b, .10, -.60, .10, .46, .34, .34, m, 855, 120, 11, .11, low=-.2)]
    rockform(b, 1.52, -.30, .08, .34, .28, .26, m, 853, 1, 9, .12, low=-.2); rockform(b, -1.55, -.35, .06, .28, .24, .22, m, 857, 1, 9, .12, low=-.2); V = np.concatenate([v for v, _ in R_]); T = np.concatenate([t + o for (_, t), o in zip(R_, np.cumsum([0] + [len(v) for v, _ in R_]))]); sc_ = Scene(V, T, np.zeros((len(T), 3))).sc
    curtain(b, sc_, (0, -1, 0), (0, 0, 0), [-1.42, -1.20, -.98, -.74, -.52, .28, .52, .78, 1.02, 1.28], iv); curtain(b, sc_, (-1, 0, 0), (0, .1, 0), [-.36, -.12, .12, .36], iv, tiers=2); curtain(b, sc_, (0, 1, 0), (0, 0, 0), [-1.2, -.8, -.4, .0, .5, .9, 1.3], iv, tiers=2); curtain(b, sc_, (1, 0, 0), (0, .0, 0), [-.3, .0, .3], iv, tiers=2)
    around(b, [(-1.45, -.10), (-.75, -.72), (-.25, -.78), (.62, -.76), (1.20, -.62), (1.72, .10), (.1, .72), (-.9, .84)], fm, gm, .6, .55); b.extras = dict(kind='rock'); return b


def tea_wall():
    """Dry stone wall below a tea terrace, 3 m: rough stones, moss in the joints, ferns out of the gaps, grass on top. The next piece stands at x + 3."""
    b = Green('tea_wall', 87); r = b.r; m = granite('wallstone', moss=.62, seed=7, c=('#666a67', '#7f8079', '#969182'), soil=.5); fm, gm = ferns(), grass(); so = G.deadwood('wallearth', '#4a3d2e', '#2a221a'); b.box(-1.5, 1.5, -.10, .22, -.45, .86, so, skip='z'); H = .92; z = -.24; row = 0
    while z < H - .10:
        h = r.uniform(.17, .25); h = min(h, H - z); x = -1.52 - r.uniform(0, .12)
        while x < 1.5:
            w = r.uniform(.24, .52) * (1.2 if row == 0 else 1); w = min(w, 1.55 - x) if 1.5 - x - w > .12 else 1.53 - x; stone(b, x + w / 2, -.06 + .06 * z + r.uniform(-.03, .03), z + h / 2, w * .54, .20, h * .56, m, r); x += w
        z += h * .97; row += 1
    for i in range(9): x = -1.5 + 3 * (i + r.uniform(.1, .9)) / 9; w = r.uniform(.17, .26); stone(b, x, .10, H + .01, w, .22, .075, m, r)
    for x, z, L in ((-1.2, .30, .42), (-.55, .55, .50), (.10, .20, .40), (.62, .62, .48), (1.18, .38, .44)):
        for i in range(5): a = -90 + (i - 2) * 38 + r.normal(0, 8); b.strip((x, -.20, z), a, L * r.uniform(.8, 1.1), L * .40, fm, 'fern', (42, -6, -52), 16, 2, (math.cos(math.radians(a)), math.sin(math.radians(a)), .6), W_(.2))
    for i in range(13): x = -1.4 + 2.8 * i / 12 + r.normal(0, .05); t = r.uniform(-.5, .5); b.card((x, r.uniform(-.02, .20), H - .02), (r.normal(0, .2), -.25, 1), (math.sin(t), -math.cos(t), .3), .44, .30, gm, 'grass', (0, -.5, 1.), .2, wind=W_(.4))
    around(b, [(-1.25, -.34), (-.3, -.36), (.45, -.34), (1.3, -.36)], fm, gm, .5, .45, .28); b.extras = dict(kind='hedge', span=3.0, high=round(H, 2)); return b


def stone(b, x, y, z, rx, ry, rz, m, r):
    """Roughly squared field stone (about 20 triangles)."""
    from scipy.spatial import ConvexHull
    P = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                c = np.array([sx * rx, sy * ry, sz * rz]) * r.uniform(.84, 1.0, 3)
                for ax in (0, 2): q = c.copy(); q[ax] *= r.uniform(.60, .78); P.append(q)
    P = np.array(P); H = ConvexHull(P, qhull_options='QJ'); g = {}; n = H.equations[:, :3]
    for s_, e in zip(H.simplices, n):
        if e[1] > .6 or e[2] < -.75 or abs(e[0]) > .85 and abs(x) < 1.2: continue          # backs, undersides and joints are never seen
        q = P[s_]; q = q if np.cross(q[1] - q[0], q[2] - q[0]) @ e > 0 else q[::-1]; g.setdefault(tuple(np.round(e, 1)), []).append(q)
    rn = float(r.random()); sid = b._sid()
    for l in g.values():
        for q in l: b.face([tuple(p + (x, y, z)) for p in q], m, None, rn, False, sid)


def wet_rocks():
    """Low dark stones in the water, shining wet."""
    from shape import B
    b = B('wet_rocks', 89); m = wetstone()
    for i, (x, y, q, h) in enumerate(((-.55, .05, .62, .40), (.42, -.18, .50, .30), (.92, .30, .34, .24), (-.10, .52, .34, .22), (-1.05, -.35, .28, .18), (.18, -.62, .24, .14), (1.05, -.42, .20, .12))): rockform(b, x, y, h * .18, q, q * .78, h, m, 890 + i, 2 if q > .4 else 1, 12, .10, rot=i * 50, low=-.3)
    b.extras = dict(kind='rock'); return b


def wetstone():
    """Dark river stone: smooth, wet and shining, moss only on the crown."""
    g = granite('wetgranite', moss=.55, seed=9, c=('#4c5452', '#5f6661', '#6e6c62'), soil=.1)
    def f(q): o = g.f(q); w = step(q.z + .10 * (q.fbm(3, 3, .6, 5) - .5), .34, .12); o['c'] = sc(o['c'], .62 - .22 * w); o['rough'] = np.clip(.34 - .16 * w + .25 * q.fbm(9, 3, .6, 6), .12, .6); o['h'] = o['h'] * .5; return o
    return Mat('wetstone', f, avg=C('#3f4643'), rough=.25, spec=.6)


PLANTS = dict(rhododendron_a=rhododendron_a, rhododendron_b=rhododendron_b, hazel_bush=hazel_bush, fern_big=fern_big, butterbur=butterbur, corn_patch=corn_patch, kale_bed=kale_bed)
TREES = dict(alder=alder, chestnut=chestnut)
STONES = dict(tea_wall=tea_wall, moss_boulder_a=moss_boulder_a, moss_boulder_b=moss_boulder_b, ivy_rocks=ivy_rocks)
GROUPS = dict(rhodo=12, whorl=14, truss=12, rhodo_in=4, alder=18, kestane=18, alder_in=5, kestane_in=5, hazel=18, fern=16, leaf=12, corn=14, tassel=3, kale=10, ivy=14, grass=6)
