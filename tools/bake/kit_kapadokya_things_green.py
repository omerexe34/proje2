"""Kit "kapadokya_things", part 5: what grows on dry tuff: apricot trees, poplars, wild pears, low bush vines, sage, milk vetch, thistles, straw-yellow grass.
Every leaf and blade is painted here; hundreds of bent cards share a few dozen baked pictures (kit_uludag_green.bake_cards)."""
import math
import numpy as np
import kit_kapadokya_things_pots as PO
import kit_street_green as Q
import kit_street_parts as P
import kit_uludag_green as U
import surf as S
from kit_street_green import SHAPES, Spray, _blade, _polar, crown, deep, limb
from kit_uludag_green import Green, Paint, W_, blade, blend, col, path, rgb, spot
from bake import Mesh, _bil
from noise import cells, fbm, step
from scene import bleed
from shape import B
from surf import C, Mat, mix, sat, sc
from trace import Scene

TAU = 2 * math.pi
SHAPES.setdefault('apricot', (_polar([(0, 1.0), (7, .88), (20, .74), (40, .62), (62, .56), (90, .52), (120, .46), (150, .30), (180, .08)], 3), [(0, .92), (38, .52), (74, .44)], .06))
SHAPES.setdefault('poplar', (_polar([(0, 1.0), (10, .80), (28, .62), (52, .56), (80, .56), (108, .50), (140, .26), (180, .06)], 3), [(0, .92), (46, .50)], .06))
SHAPES.setdefault('vineleaf', (_polar([(0, 1.0), (7, .88), (13, .84), (20, .66), (27, .62), (34, .74), (44, .90), (52, .82), (60, .80), (70, .60), (78, .60), (90, .70), (102, .72), (116, .60), (138, .44), (158, .36), (172, .22), (180, .06)], 2), [(0, .95), (44, .84), (100, .64)], .065))
SHAPES.setdefault('pearleaf', (_blade(.42, .0, .75), [(0, .94)], .05))


# ==================================================================================================== twigs
def twig_apricot(seed, G=('#56792b', '#a3b64c'), Y=('#c9a03a', '#d9772c'), fruit=2):
    """Apricot: broad leaves on reddish stalks, a few already golden, ripe fruit in the sun. Card .62 × .62 m."""
    s = Spray(.62, .62, 420, seed); r = s.r; q = s.twig([(0, 0), (r.uniform(-.03, .03), .20), (r.uniform(-.08, .08), .42)], .006, .002, '#6d4a38'); qs = [q]
    for a in (-1, 1): p = q[int(len(q) * r.uniform(.3, .6))]; qs.append(s.twig([p, p + (a * .07, .07), p + (a * r.uniform(.13, .18), r.uniform(.13, .20))], .0035, .0014, '#7a5540'))
    n = 0
    for i in range(400):
        x, y = r.uniform(-.26, .26), r.uniform(.02, .54); n += s.leaf(x * .85, y, math.degrees(math.atan2(x, y - .10)) + r.normal(0, 36), r.uniform(.080, .105), 'apricot', *G, .50, r.uniform(.65, 1.0))
        if n > 26: break
    for i in range(fruit if seed % 2 else 0):
        p = qs[int(r.integers(3))]; p = p[int(r.uniform(.4, .95) * (len(p) - 1))]; s.dot(p[0] + r.choice([-1, 1]) * .02, p[1] - .02, .021, '#e58a24', '#f2b24a', 1.0, 1.0, .45)
    n = 0
    for i in range(700):
        g = qs[int(r.integers(3))]; t = r.uniform(.10, 1); p = g[int(t * (len(g) - 1))]; a = r.uniform(-128, 128) * (1.1 - .4 * t); l = r.uniform(.015, .055); e = p + l * np.array([math.sin(math.radians(a)), math.cos(math.radians(a)) - .15]); yl = r.random() < .13; ok = s.leaf(e[0], e[1], a + r.normal(0, 26), r.uniform(.070, .105), 'apricot', *(Y if yl else G), r.uniform(.82, 1.14), r.uniform(.6, 1.0), dead=.015); n += ok
        if ok and l > .025: s.twig([p, e], .0014, .0010, '#9a5a44')
        if n > 34: break
    return s.done()


def twig_poplar(seed, G=('#6d8a2e', '#c2c451'), Y=('#d9b83a', '#e8cf62')):
    """Lombardy poplar: small rhombic leaves on a steep shoot. Card .46 × .92 m."""
    s = Spray(.46, .92, 480, seed); r = s.r; qs = [s.twig([(0, 0), (r.uniform(-.02, .02), .4), (r.uniform(-.04, .04), .80)], .0055, .0015, '#8a7a5c')]
    for a in (-1, 1, -1): p = qs[0][int(len(qs[0]) * r.uniform(.12, .6))]; qs.append(s.twig([p, p + (a * .05, .12), p + (a * r.uniform(.08, .12), r.uniform(.24, .32))], .003, .0012, '#8a7a5c'))
    for ly, br, N in ((0, .50, 60), (1, .98, 84)):
        n = 0
        for i in range(1400):
            g = qs[int(r.integers(4)) if r.random() < .6 else 0]; t = r.uniform(.05, 1); p = g[int(t * (len(g) - 1))]; a = r.uniform(-118, 118) * (1.05 - .4 * t); l = r.uniform(.01, .045); e = p + l * np.array([math.sin(math.radians(a)), math.cos(math.radians(a))]); n += s.leaf(e[0], e[1], a + r.normal(0, 26), r.uniform(.048, .066), 'poplar', *(Y if r.random() < .22 else G), br * r.uniform(.82, 1.16), r.uniform(.55, 1.0), dead=.01)
            if n > N: break
    return s.done()


def twig_pear(seed, G=('#77865a', '#bcc49a')):
    """Wild pear of the steppe: narrow leaves with silver down, thorny twigs. Card .52 × .52 m."""
    s = Spray(.52, .52, 400, seed); r = s.r; qs = [s.twig([(0, 0), (r.uniform(-.03, .03), .2), (r.uniform(-.06, .06), .40)], .0055, .0018, '#6a5a4c')]
    for i in range(5): a = (-1) ** i; p = qs[0][int(len(qs[0]) * r.uniform(.12, .8))]; qs.append(s.twig([p, p + (a * .05, .04), p + (a * r.uniform(.09, .17), r.uniform(.04, .13))], .003, .0008, '#76665a'))
    for ly, br, N in ((0, .55, 44), (1, 1.0, 70)):
        n = 0
        for i in range(1200):
            g = qs[int(r.integers(6))]; t = r.uniform(.15, 1); p = g[int(t * (len(g) - 1))]; a = r.uniform(-120, 120); n += s.leaf(p[0], p[1], a, r.uniform(.042, .064), 'pearleaf', *G, br * r.uniform(.82, 1.16), r.uniform(.55, 1.0), dead=.05, vein=.2)
            if n > N: break
        if ly == 0 and seed % 2: p = qs[1][-1]; s.dot(p[0], p[1] - .02, .014, '#a8a04a', '#8a6a34')
    return s.done()


def twig_vine(seed, red=.16):
    """Vine shoot of a low bush vine at harvest time: green, yellow and first red leaves. Card .46 × .46 m."""
    s = Spray(.46, .46, 420, seed); r = s.r; A, Y, Rr = ('#547c2a', '#a9bd4c'), ('#cfae3f', '#e2cf66'), ('#a8402a', '#cf7a34'); q = s.twig([(0, 0), (r.uniform(-.03, .03), .14), (r.uniform(-.07, .07), .30)], .0045, .0018, '#8f5a3c'); n = 0
    for i in range(300):
        x, y = r.uniform(-.17, .17), r.uniform(0, .36); n += s.leaf(x * .8, y, math.degrees(math.atan2(x, y - .1)) + r.normal(0, 34), r.uniform(.105, .135), 'vineleaf', *A, .48, r.uniform(.65, 1.0))
        if n > 10: break
    n = 0
    for i in range(500):
        t = r.uniform(.05, 1); p = q[int(t * (len(q) - 1))]; a = r.uniform(-125, 125) * (1.1 - .35 * t); l = r.uniform(.03, .10); e = p + l * np.array([math.sin(math.radians(a)), math.cos(math.radians(a)) - .12]); k = r.random(); ok = s.leaf(e[0], e[1], a + r.normal(0, 24), r.uniform(.10, .14), 'vineleaf', *(Rr if k < red * .5 else Y if k < red * 1.6 else A), r.uniform(.86, 1.12), r.uniform(.7, 1.0), dead=.02, vein=.45); n += ok
        if ok and l > .05: s.twig([p, (p + e) / 2 + (0, .006), e], .0016, .0011, '#b0604a')
        if n > 13: break
    return s.done()


STRAW = [('#8a7440', '#e2cb8a'), ('#9a8148', '#ecd9a0'), ('#7f7a44', '#cfc386'), ('#a58a55', '#f0e0b0')]


def drytuft(seed, W=.62, H=.56, n=84, ears=7, green=.12, feather=False, px=380):
    """Bunch of dry grass: straw, some green at the foot; ears of wild oat or feather grass that catch the low sun."""
    p = Paint(W, H, px, seed); r = p.r
    for ly, br in ((0, .50), (1, .78), (2, 1.0)):
        for i in range(n // 3):
            x = r.normal(0, W * .11); a = np.clip(x / W * 105 + r.normal(0, 15), -56, 56); l = H * r.uniform(.38, .82) * (1 - .25 * abs(x) / W * 2); c0, c1 = (rgb(q) for q in STRAW[r.integers(4)])
            if r.random() < green: c0, c1 = rgb('#66743a'), rgb('#b5b466')
            l = min(l, (W / 2 - .02 - abs(x)) / max(.12, abs(math.sin(math.radians(a * 1.35))))); blade(p, x, 0, a, l, r.uniform(.0022, .0040), c0, c1, a * r.uniform(.4, 1.0), br * r.uniform(.86, 1.12), 60 + 60 * ly)
    for i in range(ears):
        x = r.normal(0, W * .07); a0 = np.clip(x / W * 80 + r.normal(0, 10), -30, 30); Pt = blade(p, x, 0, a0, H * r.uniform(.70, .90), .0012, rgb('#a08c50'), rgb('#e0cb90'), a0 * .6 + r.normal(0, 12), 1.0, 200); e, d = Pt[5], Pt[5] - Pt[4]; d = d / np.linalg.norm(d)
        if feather:
            for j in range(16): t = r.uniform(0, 1); q = e + (Pt[4] - e) * t * 1.3; s2 = r.choice([-1, 1]); p.line(q, q + d * .05 + np.array([s2 * r.uniform(.004, .016), -.004]), .0011, col(rgb('#f4ead0'), r.uniform(.85, 1.05)), 215)
        else:
            for j in range(10): q = e + (Pt[4] - e) * j / 10 * .95; s2 = 1 if j % 2 else -1; p.line(q, q + d * .012 + np.array([s2 * .0065, 0]), .0036, col(rgb('#dcc27e'), r.uniform(.8, 1.12)), 210); p.line(q, q + d * .035 + np.array([s2 * .010, 0]), .0009, col(rgb('#ecdca8')), 205)
    return p.done(.02, 1.15)


def twig_sage(seed, G=('#647a4e', '#b0bc8a'), tip=('#cfa44a', '#b98a3c', '#dfc070'), W=.42, H=.62):
    """Steppe sage: thin wands from one foot, narrow grey-green leaves, a slender plume of ochre buds on top."""
    p = Paint(W, H, 330, seed); r = p.r
    for ly, br in ((0, .46), (1, .76), (2, 1.0)):
        for i in range(10):
            x = r.normal(0, W * .05); a = float(np.clip(x / W * 170 + r.normal(0, 13), -36, 36)); L = min(H * r.uniform(.58, .93), (W / 2 - .03 - abs(x)) / max(.10, math.sin(math.radians(abs(a) * 1.15)))); n = 12; Pt = path(r, x, 0, a, L, a * .2, n, 2.4); c0, c1 = rgb(G[0]), rgb(G[1]); tn = r.uniform(-.05, .30)
            for j in range(n): p.line(Pt[j], Pt[j + 1], .0044 * (1 - .04 * j), col(blend(rgb('#80664a'), c1, j / n), br), 60 + 60 * ly)
            for j in range(1, n):
                for k in range(4 if j < 8 else 2): t = r.random(); d = Pt[j] - Pt[j - 1]; q = Pt[j - 1] + d * t; g = math.atan2(d[0], d[1]) + r.choice([-1, 1]) * r.uniform(.35, .95); l = r.uniform(.024, .044) * (1.1 - .045 * j); p.line(q, q + l * np.array([math.sin(g), math.cos(g)]), .0062, col(blend(c0, c1, tn + .06 * j), br * r.uniform(.84, 1.16)), 70 + 60 * ly)
            if r.random() < .58:
                for k in range(13): t = n - 4.2 * (k / 13) ** .9; m = int(min(n - 1, t)); q = Pt[m] + (Pt[m + 1] - Pt[m]) * (t - m); s_ = r.choice([-1, 1]) * r.uniform(.001, .006 + .009 * k / 13); p.line(q + (s_, 0), q + (s_ * 1.5, .009), .0078, col(rgb(tip[int(r.integers(len(tip)))]), br * r.uniform(.82, 1.14)), 235)
    return p.done(.02, 1.12)


def twig_vetch(seed, W=.38, H=.40):
    """Milk vetch: a sheaf of bleached thorns, green-grey leaflets between them, a few rose flowers."""
    p = Paint(W, H, 360, seed); r = p.r
    for ly, br in ((0, .50), (1, .80), (2, 1.0)):
        for i in range(26):
            x = r.normal(0, W * .09); a = float(np.clip(x / W * 170 + r.normal(0, 14), -46, 46)); L = min(H * r.uniform(.52, .93), (W / 2 - .012 - abs(x)) / max(.10, math.sin(math.radians(abs(a))))); t = math.radians(a); u = np.array([math.sin(t), math.cos(t)]); s_ = np.array([x, 0]); e = s_ + u * L; c = blend(rgb('#97935a'), rgb('#ead9a8'), r.uniform(.3, 1.0)); p.line(s_, e, .0034, col(c, br), 60 + 60 * ly)
            for j in range(11): q = s_ + (e - s_) * r.uniform(.22, .97); g = t + r.choice([-1, 1]) * r.uniform(.45, .95); l = r.uniform(.012, .027); th = r.random() < .5; p.line(q, q + l * np.array([math.sin(g), math.cos(g)]), .0030 if th else .0066, col(rgb('#f0e3bd') if th else blend(rgb('#7f8a4e'), rgb('#b4b476'), r.random()), br * r.uniform(.85, 1.12)), 70 + 60 * ly)
            if ly == 2 and r.random() < .16: [p.line(e + r.normal(0, .005, 2), e + r.normal(0, .005, 2), .005, col(rgb(('#c98a9a', '#dbaab0', '#b8697f')[int(r.integers(3))]), r.uniform(.9, 1.1)), 240) for _ in range(3)]
    return p.done(.02, 1.15)


def twig_thistle(seed, W=.44, H=.98):
    """Tall thistle: ribbed stem, spiny lobed leaves, round heads, some violet, some dry with a crown of golden spines."""
    p = Paint(W, H, 560, seed); r = p.r; stem = path(r, 0, 0, r.normal(0, 3), H * .80, r.normal(0, 8), 8, 2.0); c = rgb('#a99a68')
    def leaf(q, ang, L, br):
        t = math.radians(ang); u = np.array([math.sin(t), math.cos(t)]); v = np.array([u[1], -u[0]]); lo, hi = rgb('#7f8a5a'), rgb('#cfcb98'); g = r.uniform(.2, .8)
        for s2 in (-1, 1):
            for j in range(6): f = j / 6; a, b = q + u * L * f, q + u * L * (f + .20); w = L * .20 * (1 - f * .72); tip = q + u * L * (f + .24) + v * s2 * w * 1.5; p.poly([a, a + v * s2 * w * .55, tip, b], col(blend(lo, hi, g + .05 * j), br * (1.06 if s2 > 0 else .86)), 120); p.line(tip, tip + (u * .4 + v * s2) * .018, .0010, col(rgb('#f1e8c4')), 130)
        p.line(q, q + u * L * 1.05, .0026, col(rgb('#e0dab0'), br), 140)
    def head(e, R, dry, br=1.0):
        for k in range(26): t = -1.45 + 2.9 * k / 25; d = np.array([math.sin(t), math.cos(t) * .8 + .1]); p.line(e, e + d * R * r.uniform(1.25, 1.75), .0013, col(rgb('#e8d49a' if dry else '#c3c08c'), br * r.uniform(.8, 1.1)), 190)
        p.poly([e + R * np.array([math.cos(a) * .92, math.sin(a) * .85 - .12]) for a in np.arange(12) * TAU / 12], col(rgb('#a88f56' if dry else '#7f8c5c'), br), 200)
        for k in range(24): a = r.uniform(0, TAU); q = e + R * .75 * math.sqrt(r.random()) * np.array([math.cos(a), math.sin(a) * .9]); p.line(q, q + (q - e) * .35 + (0, .003), .0022, col(rgb('#d6bf84' if dry else '#aab07a'), br * r.uniform(.75, 1.15)), 215)
        for k in range(30): t = r.uniform(-.95, .95); q = e + (R * .5 * math.sin(t), R * .55); p.line(q, q + R * r.uniform(.45, 1.0) * np.array([math.sin(t) * .9, 1.0]), .0020, col(rgb(('#d9c08a', '#c9a866') [int(r.integers(2))] if dry else ('#8f4fa8', '#b06cc4', '#7a3f98')[int(r.integers(3))]), br * r.uniform(.85, 1.15)), 235)
    for j in range(8): p.line(stem[j], stem[j + 1], .0062 - .0004 * j, col(c, .92), 100); p.line(stem[j] + (.0016, 0), stem[j + 1] + (.0016, 0), .0015, col(rgb('#d8cb9a')), 105)
    for j in range(1, 8): s2 = 1 if (j + seed) % 2 else -1; leaf(stem[j], s2 * r.uniform(48, 82), .20 * (1 - .07 * j) * r.uniform(.8, 1.15), .95); leaf(stem[j] - (0, .03), -s2 * r.uniform(50, 90), .15 * (1 - .07 * j), .85)
    for j, s2 in ((4, -1), (5, 1), (6, -1), (7, 1)):
        a = s2 * r.uniform(24, 42); L = r.uniform(.12, .20); Pt = path(r, *stem[j], a, L, -a * .7, 5, 2.0); [p.line(Pt[k], Pt[k + 1], .0036, col(c, .95), 150) for k in range(5)]; head(np.clip(Pt[5], (-W / 2 + .06, 0), (W / 2 - .06, H - .07)), r.uniform(.022, .030), r.random() < .45)
    head(np.clip(stem[8], (-W / 2 + .07, 0), (W / 2 - .07, H - .08)), .034, seed % 3 == 2); return p.done(.03, 1.15)


# ==================================================================================================== trees
def wood(name, a, d, seed=0, scale=1.0):
    """Bark with long cracks for painted wood: uv = (turns, metres)."""
    A, D = C(a), C(d)
    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; p = np.column_stack([np.cos(u * TAU) * 1.5, np.sin(u * TAU) * 1.5, v * 1.1 + q.rnd * 9]).astype(np.float32); w = fbm(p, 1.6, 3, .5, 3 + seed); g = fbm(p * np.array((1, 1, .5), np.float32) + w[:, None] * .35, 5.0 / scale, 4, .62, 5 + seed, ridged=True); fi = q.fbm(55, 3, .6, 6); k = step(g, .30, .66); c = sc(mix(A, D, k), .74 + .46 * fi); li = step(q.fbm(8, 4, .62, 9), .62, .70); c = mix(c, C('#c0a24e') * .85, li * .35); c = sc(c, 1 - .45 * step(q.ao, .1, .85)); return dict(c=c, h=-.014 * k + .002 * fi, rough=.92, paint=0.0)
    return Mat(name, f, avg=(A + D) * .4, rough=.92, spec=.1)


def limbs(b, base, ends, r0, r1, bk, r, bow=.14, subs=2, n=7):
    """Branches from `base` to the ends with side twigs."""
    base = np.asarray(base, float)
    for i, e in enumerate(ends):
        e = np.asarray(e, float); d = e - base; L = np.linalg.norm(d); q = P.spline([base - d / L * .10, base + d * .30 + r.normal(0, bow * L * .35, 3) * (1, 1, .4) + (0, 0, -.04 * L), base + d * .66 + r.normal(0, bow * L * .35, 3) * (1, 1, .5), e], 3); t = np.linspace(0, 1, len(q)); PO.branch(b, q, list(r0 + (r1 - r0) * t ** .8), bk, n)
        for k in range(subs): j = int((.42 + .22 * k) * (len(q) - 1)); a = np.cross(d, (0, 0, 1.0)); a /= np.linalg.norm(a) + 1e-6; s = 1 if (i + k) % 2 else -1; s0 = (r0 + (r1 - r0) * t[j] ** .8) * .62; PO.branch(b, [q[j], q[j] + a * s * L * .16 + d * .10 + (0, 0, .05 * L), q[j] + a * s * L * .30 + d * .20 + (0, 0, .13 * L)], [s0, s0 * .7, s0 * .35], bk, 5)


def apricot_tree(name='apricot_tree', seed=121):
    """Apricot tree of a valley orchard: short dark trunk that forks low, a wide open crown with sky between the masses, fruit."""
    b = Green(name, seed); r = b.r; bk = wood('bark_apricot', '#6d5646', '#2f2620', 1); tw = Q.twigs('t_apricot', [twig_apricot(1210 + i) for i in range(6)], soft=.50, rough=.55, spec=.25); dk = deep('apricot_deep', '#3f5a22', '#7c8c3c', .10)
    PO.gnarl(b, [(0, 0, -.12), (.0, 0, .04), (.05, .02, .30), (.09, -.02, .60), (.05, .01, .94)], [.27, .205, .160, .150, .175], bk, 10, 7, .7, .13); PO.roots(b, .17, bk, 5, 4, .52)
    limbs(b, (.05, .01, .88), [(-1.35, -.25, 2.25), (-.55, .55, 2.95), (.45, -.45, 3.05), (1.40, .10, 2.35), (.15, -1.20, 2.10), (.20, 1.25, 2.30)], .092, .026, bk, r)
    L = [((-1.38, -.22, 2.36), (.78, .72, .56)), ((-.62, .42, 3.02), (.86, .78, .62)), ((.40, -.30, 3.22), (.88, .80, .62)), ((1.42, .08, 2.46), (.80, .74, .58)), ((.12, -1.18, 2.28), (.80, .62, .54)), ((.18, 1.20, 2.42), (.92, .66, .60)), ((1.02, .52, 3.00), (.58, .54, .44)), ((-1.05, -.86, 2.02), (.50, .44, .38)), ((-.12, .05, 3.62), (.62, .56, .40)), ((1.12, -.78, 2.10), (.50, .44, .38))]
    for i, (c, q) in enumerate(L[:7]): b.blob(*c, q[0] * .58, q[1] * .58, q[2] * .56, dk, i, .30, 7, 4)
    crown(b, L, 420, tw, 'apr', .60, .60, (0, 0, 2.2), lambda p: .06 + .10 * max(0., p[2] - 1.4) + .05 * math.hypot(p[0], p[1]), flat=.50, low=-.85, hang=.22, bend=.22, spread=.65); b.extras = dict(kind='tree', trunk=.24); return b


def poplar(name='poplar', seed=122, H=10.5):
    """Lombardy poplar beside the brook of the valley: steep branches like flames, ragged outline, yellow tips."""
    b = Green(name, seed); r = b.r; bk = wood('bark_poplar', '#9a8c74', '#4f4536', 2, 1.2); tw = Q.twigs('t_poplar', [twig_poplar(1220 + i) for i in range(5)], soft=.60, rough=.50, spec=.25); dk = deep('poplar_deep', '#4a6420', '#8f9a3c', .12); ax = lambda z: np.array([.16 * math.sin(z * .42 + 1) + .02 * z, .10 * math.sin(z * .5), z]); PO.branch(b, [ax(z) for z in (-.12, .10, .7, 1.8, 3.6, 5.6, 7.6, 9.2)], [.24, .175, .135, .12, .098, .072, .045, .018], bk, 8)
    for i in range(15): z = .95 + .52 * i; a = 2.4 * i; p = ax(z); d = np.array([math.cos(a), math.sin(a), 0]); L = 1.75 * (1 - .055 * i); PO.branch(b, [p, p + d * .20 + (0, 0, L * .30), p + d * .40 + (0, 0, L)], [.034, .024, .010], bk, 4)
    R = lambda z: np.interp(z, [.8, 1.6, 3.0, 5.0, 7.0, 8.6, 9.8, H], [.34, .66, .86, .88, .74, .52, .30, .05])
    for i, z in enumerate(np.arange(1.6, 9.2, 1.15)): c = ax(z); b.blob(c[0], c[1], z, R(z) * .52, R(z) * .52, .80, dk, i, .28, 6, 4)
    for i in range(560):
        z = 1.0 + (H - 1.5) * r.random() ** .92; a = r.uniform(0, TAU); g = .16 * math.sin(3 * a + z * 1.9) + .12 * math.sin(5 * a - z * 3.1); q = R(z) * r.uniform(.62, 1.06) * (1 + g); d = np.array([math.cos(a), math.sin(a), 0]); p = ax(z) + d * q; o = d + (0, 0, .25); up = np.array([0, 0, 1.0]) + d * r.uniform(-.10, .42) + r.normal(0, .14, 3); k = r.uniform(.78, 1.2) * np.interp(z, [1, 8.5, H], [1.0, .95, .62]); f = d + r.normal(0, .45, 3); b.card(p - up * .40 * k, up, f, .44 * k, .90 * k, tw, 'pop', out=o, bend=r.uniform(-.05, .12), seg=1, wind=.05 + .035 * z)
    for i in range(5): b.card(ax(H - .95) + r.normal(0, .06, 3), (r.normal(0, .12), r.normal(0, .12), 1), (math.cos(i * 1.3), math.sin(i * 1.3), 0), .34, .85, tw, 'pop', out=(math.cos(i * 1.3), math.sin(i * 1.3), .6), seg=1, wind=.42)
    b.extras = dict(kind='tree', trunk=.18); return b


def wild_pear(name='wild_pear', seed=123):
    """Wild pear that has stood alone on the ridge for a hundred years: crooked, silver, blown to one side."""
    b = Green(name, seed); r = b.r; bk = wood('bark_pear', '#7d7064', '#352c26', 3, .8); tw = Q.twigs('t_pear', [twig_pear(1230 + i) for i in range(5)], soft=.42, rough=.55, spec=.25); dk = deep('pear_deep', '#5c6844', '#98a074', .08)
    PO.gnarl(b, [(0, 0, -.12), (.0, 0, .05), (-.07, .03, .38), (.05, -.02, .80), (.19, .02, 1.12), (.16, .0, 1.38)], [.25, .185, .142, .130, .120, .125], bk, 9, 3, 1.0, .17); PO.roots(b, .15, bk, 5, 6, .46)
    PO.broken(b, (.02, -.05, .74), (-.6, -.7, .55), .17, .050, bk)
    limbs(b, (.16, .0, 1.32), [(-.75, -.15, 2.05), (-.10, .45, 2.75), (.62, -.35, 2.85), (1.42, .05, 2.30), (.55, -.85, 1.95), (.65, .80, 2.10)], .070, .018, bk, r, .22, 3, 6)
    L = [((-.72, -.12, 2.12), (.50, .46, .34)), ((-.08, .40, 2.82), (.54, .50, .38)), ((.64, -.28, 2.95), (.60, .54, .40)), ((1.42, .05, 2.42), (.60, .50, .38)), ((.55, -.82, 2.05), (.48, .40, .32)), ((.66, .78, 2.20), (.56, .44, .34)), ((1.02, .20, 2.92), (.42, .38, .28)), ((1.92, -.08, 2.12), (.34, .30, .22))]
    for i, (c, q) in enumerate(L[:6]): b.blob(*c, q[0] * .56, q[1] * .56, q[2] * .54, dk, i, .30, 7, 4)
    crown(b, L, 330, tw, 'pear', .44, .44, (.4, 0, 2.1), lambda p: .06 + .10 * max(0., p[2] - 1.2) + .05 * math.hypot(p[0], p[1]), flat=.45, low=-.85, hang=.05, bend=.16, spread=.8); b.extras = dict(kind='tree', trunk=.18); return b


# ==================================================================================================== vineyard and undergrowth
def earth(name='vineearth', a='#c9ab84', d='#8d6e4e'):
    A, D = C(a), C(d)
    def f(q): n = q.fbm(5, 5, .62, 1); fi = q.fbm(40, 4, .62, 2); _, e, r, _ = cells(q.P, .030, .95, 3); c = sc(mix(A, D, step(n, .70, .35)), .74 + .5 * fi); c = mix(c, C('#e6d6b8'), (r > .86) * step(e, .001, .005) * .7); c = sc(c, 1 - .45 * step(q.ao, .05, .9)); return dict(c=c, h=.012 * n + .006 * (r > .86), rough=.96, paint=0.0)
    return Mat(name, f, avg=(A + D) * .45, rough=.96, spec=.05)


def bunch(b, x, y, z, s, m):
    """A bunch of grapes under the leaves: a body that tapers down, the berries are painted and raised on it."""
    sid = b._sid(); n = 5; a0 = b.r.uniform(0, TAU); rn = float(b.r.random()); R = [[(x + q * s * math.cos(a0 + TAU * i / n), y + q * s * math.sin(a0 + TAU * i / n), z + h * s) for i in range(n)] for h, q in ((.050, .030), (.014, .058), (-.060, .043))]; tip = (x + .008 * s, y, z - .122 * s)
    for j in (0, 1):
        for i in range(n): k = (i + 1) % n; b.face((R[j + 1][i], R[j + 1][k], R[j][k], R[j][i]), m, None, rn, False, sid)
    for i in range(n): b.face((tip, R[2][(i + 1) % n], R[2][i]), m, None, rn, False, sid)
    b.face(R[0], m, None, rn, False, sid)


def vine_row(name='vine_row', seed=124):
    """Three metres of the old low vineyards: four gnarled stocks on a ridge of pale earth, shoots that fall to the ground, dark grapes under the leaves."""
    b = Green(name, seed); r = b.r; bk = wood('bark_vine', '#7a604a', '#33261c', 4, .6); tw = Q.twigs('t_vine', [twig_vine(1240 + i) for i in range(7)], soft=.55, rough=.5, spec=.25); g = PO.berries('grape_dk', '#3a1734', '#5f2a52'); g2 = PO.berries('grape_gr', '#9aa648', '#c3bd5e', bloom='#e6e6c8'); so = earth()
    b.sheet(lambda u, v: (-1.55 + 3.10 * u, -.52 + 1.04 * v, -.05 + .15 * max(0, math.sin(math.pi * v)) ** 1.4 * (.86 + .14 * math.sin(u * 14 + 3 * v)) * min(1, 9 * min(u, 1 - u) + .25)), 8, 4, so)
    for i, x in enumerate((-1.12, -.38, .38, 1.12)):
        y = r.normal(0, .05); h = r.uniform(.30, .40); PO.branch(b, [(x, y, .02), (x + .03, y + .02, .14), (x - .03, y, .24), (x + .01, y, h)], [.060, .045, .048, .055], bk, 7)
        for k in range(5): a = TAU * k / 5 + r.uniform(-.4, .4); d = np.array([math.cos(a), math.sin(a) * .9, 0]); e = np.array([x, y, h]); L = r.uniform(.26, .40); PO.branch(b, [e, e + d * L * .62 + (0, 0, .15), e + d * L * 1.45 + (0, 0, .04)], [.023, .014, .007], bk, 3)
    wd = lambda p: .35 * max(0., p[2])
    for i in range(190):
        x = r.uniform(-1.52, 1.52); k = np.cos((x + 1.12) / .745 * TAU) * .5 + .5; y = r.normal(0, .27) * (.75 + .35 * k); y = np.clip(y, -.62, .62); o = r.uniform(.55, 1.05); z = .16 + (.40 + .20 * k) * math.sqrt(max(0, 1 - (y / .74) ** 2)) * o; s = r.uniform(.80, 1.2) * .44; a = r.uniform(0, TAU); gd = np.array([math.cos(a) * .8, math.sin(a) * .5 + y * 1.6, r.uniform(-.55, .45)]); gd /= np.linalg.norm(gd); n = np.array([r.normal(0, .4), y * 2.2 + r.normal(0, .3) - .1, .75]); b.card(np.array([x, y, z]) - gd * s * .5, gd, n, s, s, tw, 'vine', out=(0.1 * math.sin(x * 8), y * 1.8, .9), bend=.22, seg=2 if o > .80 else 1, wind=wd)
    for i in range(20):
        x = -1.35 + 2.7 * (i + r.random()) / 20; sd = -1 if i % 3 else 1; y = sd * r.uniform(.30, .44); z = r.uniform(.17, .30); m = g if i % 4 else g2; s = r.uniform(.85, 1.2); bunch(b, x, y, z, s * 1.12, m)
    b.extras = dict(kind='plant'); return b



def fountain(b, c, R, n, tw, group, w, h, wind, tilt=(6, 76), foot=.25, bend=.10, sink=.03):
    """A real shrub: all sprays come out of one root and open like a fan, upright in the middle, lying almost flat at the rim."""
    r = b.r; c = np.asarray(c, float)
    for i in range(n):
        q = (i + .5) / n; a = i * 2.39996 + r.uniform(-.3, .3); e = math.radians(tilt[0] + (tilt[1] - tilt[0]) * q ** .6 + r.uniform(-6, 6)); k = r.uniform(.84, 1.14); o = np.array([math.cos(a), math.sin(a), 0.]); d = o * math.sin(e) + (0, 0, math.cos(e)); side = np.cross(d, o + (0, 0, .001)); side /= np.linalg.norm(side); up = np.cross(side, d); up = up if up[2] > 0 else -up; g = r.uniform(-.75, .75); f = up * math.cos(g) + side * math.sin(g)
        b.card(c + o * R * foot * (.3 + math.sin(e)) - (0, 0, sink), d, f, w * k, h * k, tw, group, out=d * .8 + (0, 0, .5), bend=bend * r.uniform(.2, 1.4), wind=wind)


def dry_bush_a():
    """Steppe sage: three grey-green shrubs grown together, ochre plumes on top."""
    b = Green('dry_bush_a', 125); tw = Q.twigs('t_sage', [twig_sage(1250 + i) for i in range(6)], soft=.62, rough=.75, spec=.1)
    for c, k, n in (((0, .04, 0), 1.0, 40), ((.44, -.10, 0), .74, 24), ((-.42, -.14, 0), .68, 22)): fountain(b, c, .5 * k, n, tw, 'sage', .46 * k, .70 * k, W_(.35))
    b.extras = dict(kind='plant'); return b


def dry_bush_b():
    """Milk vetch: round cushions of pale thorns, like sleeping hedgehogs."""
    b = Green('dry_bush_b', 126); tw = Q.twigs('t_vetch', [twig_vetch(1260 + i) for i in range(6)], soft=.60, rough=.8, spec=.1)
    for c, k, n in (((-.04, .06, 0), 1.0, 40), ((.52, -.04, 0), .72, 26), ((-.50, -.16, 0), .62, 22), ((.16, -.44, 0), .50, 16)): fountain(b, c, .5 * k, n, tw, 'vetch', .40 * k, .43 * k, W_(.08), (4, 84), .40, .05, .02)
    b.extras = dict(kind='plant'); return b


def thistle():
    b = Green('thistle', 127); r = b.r; tw = Q.twigs('t_thistle', [twig_thistle(1270 + i) for i in range(6)], soft=.45, rough=.75, spec=.12); gr = Q.twigs('t_dry', [drytuft(1280 + i) for i in range(6)], soft=.65, rough=.8, spec=.1)
    for i, (x, y, k) in enumerate(((0, 0, 1.08), (.22, .16, .86), (-.24, .10, .94), (.10, -.24, .78), (-.16, -.20, .66), (.40, -.06, .62))):
        a = r.uniform(0, 3.14)
        for j in range(2): t = a + j * 1.57; b.card((x, y, -.03), (r.normal(0, .07), r.normal(0, .07), 1), (math.cos(t), math.sin(t), .1), .44 * k, .98 * k, tw, 'thi', out=(x * .8 + math.cos(t) * .2, y * .8 - .3, .8), bend=.05, wind=W_(.35))
    U.tufts(b, gr, 'dry', 12, .42, .46, .30, W_(1.0), .6); b.extras = dict(kind='plant'); return b


def dry_mat(): return Q.twigs('t_dry', [drytuft(1280 + i) for i in range(6)], soft=.65, rough=.8, spec=.1)


def grass_dry_a():
    b = Green('grass_dry_a', 128); m = Q.twigs('t_feather', [drytuft(1290 + i, .66, .66, 78, 9, .10, True) for i in range(5)], soft=.70, rough=.75, spec=.1); U.tufts(b, m, 'fea', 44, .70, .62, .62, W_(1.0), .45); U.tufts(b, dry_mat(), 'dry', 22, .85, .50, .36, W_(1.0), .6); b.extras = dict(kind='plant'); return b


def grass_dry_b(): b = Green('grass_dry_b', 129); U.tufts(b, dry_mat(), 'dry', 42, .60, .50, .38, W_(1.1), .6); b.extras = dict(kind='plant'); return b


GROUPS = dict(apr=26, pop=22, pear=20, vine=26, sage=9, vetch=9, thi=10, dry=10, fea=8)
MODELS = dict(apricot_tree=apricot_tree, poplar=poplar, wild_pear=wild_pear, vine_row=vine_row, dry_bush_a=dry_bush_a, dry_bush_b=dry_bush_b, thistle=thistle, grass_dry_a=grass_dry_a, grass_dry_b=grass_dry_b)


def ground(z=-.02):
    """Sunny pale tuff under the plants: it brightens them from below."""
    g = B('gr'); g.quad((-9, -9, z), (9, -9, z), (9, 9, z), (-9, 9, z), S.flat('gr_tuff', '#cdb18c'), .5); return g.mesh()


def snap(m, c, f, w, h, W, H, aa=4, layers=18):
    """Picture of a baked plant without perspective: c = middle of the picture, f = direction of view, w × h metres → (H, W, 4) with soft edges in the alpha."""
    f = np.asarray(f, float); f /= np.linalg.norm(f); r = np.cross(f, (0, 0, 1.0)); r /= np.linalg.norm(r); u = np.cross(r, f); T = m.V[m.tri].astype(np.float32); A = m.at.astype(np.float32); sc_ = Scene(T.reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3), np.zeros((len(T), 3))); pic = m.rgba.astype(np.float32) / (255 if m.rgba.dtype == np.uint8 else 1); yy, xx = np.mgrid[0:H, 0:W]; o = np.zeros((H * W, 4), np.float32)
    for k in range(aa * aa):
        x = ((xx.ravel() + (k % aa + .5) / aa) / W - .5) * w; y = (.5 - (yy.ravel() + (k // aa + .5) / aa) / H) * h; org = (np.asarray(c, float) + x[:, None] * r + y[:, None] * u - 8 * f).astype(np.float32); live = np.arange(H * W); d = np.broadcast_to(f.astype(np.float32), org.shape).copy()
        for _ in range(layers):
            q = sc_.sc.run(org, d, output=1); hit = np.nonzero(q['primID'] >= 0)[0]
            if not len(hit): break
            t, a, b = q['primID'][hit], q['u'][hit], q['v'][hit]; e = _bil(pic, A[t, 0] * (1 - a - b)[:, None] + A[t, 1] * a[:, None] + A[t, 2] * b[:, None]); g = e[:, 3] > .5; o[live[hit[g]], :3] += e[g, :3]; o[live[hit[g]], 3] += 1; p = hit[~g]; org = org[p] + d[p] * (q['tfar'][p][:, None] + 1e-3); d = d[p]; live = live[p]
            if not len(p): break
    n = np.maximum(o[:, 3:4], 1); o[:, :3] /= n; o[:, 3] /= aa * aa; return o.reshape(H, W, 4), r, u


def row_far(out, name='vine_row', px=80):
    """<name>_far: the row in a dozen faces for the distance: two pictures of its slopes and one of its end, taken from the finished model and put
    under the picture of the set. (A vineyard has 150 rows in view: 1600 faces each would be more than all the rest of the map.)"""
    m = next(q for q in out if q.name == name); x0, x1 = float(m.V[:, 0].min()), float(m.V[:, 0].max()); y0, y1 = float(m.V[:, 1].min()), float(m.V[:, 1].max()); top = float(m.V[:, 2].max()); h, w = m.rgba.shape[:2]; u8 = m.rgba.dtype == np.uint8; pic = m.rgba.astype(np.float32) / (255 if u8 else 1); band = 112 * w // 1280 // 4 * 4 + 16; px = px * w / 1280; low = np.zeros((band, w, 4), np.float32); V, A, at = [], [], 4
    def card(c, f, cw, ch, seats, bow=0.0):
        nonlocal at; W, H = int(round(cw * px)), min(band - 8, int(round(ch * px))); im, r, u = snap(m, c, f, cw, ch, W, H); low[4:4 + H, at:at + W] = im
        for s in seats:
            for k in range(2 if bow else 1):                                     # a slope bends over at half its height
                P_ = lambda a, b: np.asarray(s, float) + r * (a - .5) * cw + u * (.5 - b) * ch - np.asarray(f, float) / np.linalg.norm(f) * bow * (1 - abs(2 * b - 1)); v = ((0, .5), (.5, 1))[k] if bow else (0, 1); q = [P_(0, v[1]), P_(1, v[1]), P_(1, v[0]), P_(0, v[0])]; t = [(at + a * W, h + 4 + b * H) for a, b in ((0, v[1]), (1, v[1]), (1, v[0]), (0, v[0]))]
                for i in ((0, 1, 2), (0, 2, 3)): V.extend(q[j] for j in i); A.extend(t[j] for j in i)
        at += W + 8
    xm, L = (x0 + x1) / 2, x1 - x0
    for sd in (-1, 1): e = np.array([0, -sd * .70, top + .02]); hh = float(np.linalg.norm(e)) * 1.10; c = np.array([xm, sd * .70, -.02]) + e / np.linalg.norm(e) * hh / 2; card(c, (0, -sd * e[2], e[1] * sd), L, hh, [c], .07)
    c = np.array([xm, (y0 + y1) / 2, (top - .04) / 2]); card(c, (1, 0, 0), y1 - y0, top + .06, [c + (d, 0, 0) for d in (-L * .36, 0, L * .36)])
    low = bleed(low); new = np.concatenate([pic, low]); new = (np.clip(new, 0, 1) * 255 + .5).astype(np.uint8) if u8 else new; H2 = h + band
    o = object.__new__(Mesh); o.__dict__.update(m.__dict__); o.name = name + '_far'; o.V = np.array(V); o.tri = np.arange(len(V)).reshape(-1, 3); o.at = np.array(A).reshape(-1, 3, 2); o.anim = None; o.extras = dict(kind='plant'); o.box = o.V.min(0), o.V.max(0); out = [*out, o]
    for q in out: q.rgba = new; q.uvt = q.at / np.array([w, H2])
    print(o.name, len(o.tri), 'triangles; picture', new.shape, 'used', at, 'of', w, flush=True); return out


def bake_plants(names, look, w, h, sun, sky): o = bake_cards_(names, look, w, h, sun, sky); return row_far(o) if 'vine_row' in names else o


def bake_cards_(names, look, w, h, sun, sky): tree = names[0] in ('apricot_tree', 'poplar', 'wild_pear'); return U.bake_cards([MODELS[n]() for n in names], look, w, h, GROUPS, ground(-.20 if tree else -.03), sun, sky, wood=.50 if tree else .55)


SETS = dict(trees=bake_plants, under=bake_plants)
