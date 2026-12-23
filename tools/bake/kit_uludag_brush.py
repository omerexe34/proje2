"""Undergrowth of the mountain kit (uludag): hazel with stems, juniper, blueberries, turf in several heights, stones with moss. Painted with the tools of kit_uludag_trees.py."""
import math
import numpy as np
import kit_street_green as Q
import kit_uludag_green as G
from kit_street_green import limb
from kit_uludag_green import W_, spot
from kit_uludag_trees import SIZE, Half, Tree, half_bough, half_spray, leafy, rgb, walk

TAU = 2 * math.pi
HAZEL = ('#3d682b', '#578335', '#769d42', '#98ab4c')
JUNIPER = dict(dark=('#2f5240', '#44694c'), lit=('#5f8560', '#86a57c'), new=('#8fae74', '#b2c791'), wood='#7a5f48', nl=.013)
SIZE.update(hz=(.29, .62), hzd=(.20, .42), jun=(.13, .52))


# ==================================================================================================== painting
def poly(p, P, c, z): X = [(e[0] * p.k, (p.H - e[1]) * p.k) for e in P]; p.dc.polygon(X, fill=tuple(int(v) for v in np.clip(c, 0, 255))); p.da.polygon(X, fill=255); p.dh.polygon(X, fill=int(z)); p.any = True


def grassblade(p, x, ang, L, w, c0, c1, bend, br, z, y=0.):
    """Blade from (x, y): tapered, folded along the middle, brighter towards its tip."""
    lo, hi = p.W * .012, p.W * .988
    for _ in range(14):                                                          # (never cut off by the edge of the picture)
        P = walk(p.r, (x, y), ang, L, bend, 6, 1.4)
        if P[:, 0].min() >= lo and P[:, 0].max() <= hi and P[:, 1].max() <= p.H - .006: break
        L *= .93; ang *= .90; bend *= .85
    P[:, 0] = np.clip(P[:, 0], lo, hi); P[:, 1] = np.minimum(P[:, 1], p.H - .006)
    for i in range(6):
        d = P[i + 1] - P[i]; d = d / (np.linalg.norm(d) + 1e-9); u = np.array([d[1], -d[0]]); a, b = w * (1 - (i / 6) ** 1.7), w * (1 - ((i + 1) / 6) ** 1.7) + .0003; c = c0 + (c1 - c0) * ((i + .5) / 6); poly(p, [P[i] - u * a, P[i], P[i + 1], P[i + 1] - u * b], c * br * 1.10, z); poly(p, [P[i], P[i] + u * a, P[i + 1] + u * b, P[i + 1]], c * br * .86, z)
    return P


GREENS = [('#3f6829', '#90b050'), ('#4b762f', '#a3bb5c'), ('#38602a', '#7c9d47'), ('#6d863e', '#bfc276'), ('#507a3a', '#b2c668')]


def turf(seed, W=.62, H=.42, px=330, herbs=False):
    """Dense turf: short blades below, longer ones above them; herbs: leaves of plantain and clover in between."""
    p = Half(W, H, px, seed); r = p.r
    for lay, (n, br, lo, hi) in enumerate(((26, .50, .35, .62), (24, .76, .42, .80), (17, 1.0, .50, .96))):
        for i in range(n): x = np.clip(W / 2 + r.normal(0, W * .155), .03, W - .03); a = np.clip((x - W / 2) / W * 105 + r.normal(0, 14), -60, 60); c0, c1 = (rgb(c) for c in GREENS[r.choice(5, p=(.30, .28, .24, .06, .12))]); grassblade(p, x, a, H * r.uniform(lo, hi) * (1 - .30 * abs(x - W / 2) / W * 2), r.uniform(.0028, .0050), c0, c1, a * r.uniform(.2, .9) + r.normal(0, 14), br * r.uniform(.84, 1.14), 50 + 60 * lay)
        if herbs and lay:
            for i in range(5):                                                   # plantain
                x = W / 2 + r.normal(0, W * .16); leafy(p, np.array([x, r.uniform(.0, .03)]), np.clip((x - W / 2) / W * 150 + r.normal(0, 16), -70, 70), H * r.uniform(.34, .52), br * r.uniform(.85, 1.05), 90 + 60 * lay, ('#4a7a30', '#5f8f38', '#78a344'), .17)
            for i in range(7 if lay == 2 else 5):                                # clover
                x, y = W / 2 + r.normal(0, W * .20), H * r.uniform(.14, .40); x = np.clip(x, .04, W - .04); p.line((W / 2 + (x - W / 2) * .7, 0), (x, y), .0014, rgb('#7a9a50') * br * .8, 70 + 60 * lay); s = r.uniform(.019, .026); o = r.uniform(0, 360)
                for k in range(3): a = math.radians(o + 120 * k); d = np.array([math.sin(a), math.cos(a) * .72]); u = np.array([-d[1], d[0]]); q = np.array([x, y]); c = rgb(('#4f8234', '#659a3c')[int(r.integers(2))]) * br * r.uniform(.9, 1.12); poly(p, [q, q + d * s * .55 + u * s * .46, q + d * s * .98 + u * s * .30, q + d * s * .90, q + d * s * .98 - u * s * .30, q + d * s * .55 - u * s * .46], c, 110 + 60 * lay); poly(p, [q + d * s * .34 + u * s * .26, q + d * s * .62, q + d * s * .34 - u * s * .26, q + d * s * .50], c * 1.28, 112 + 60 * lay)
        p.lay(.50, .010)
    return p.done(.02, 1.12)


def ears(seed, W=.40, H=.72, px=330):
    """Tall, airy stalks with ears: brome, cock's-foot, quaking grass."""
    p = Half(W, H, px, seed); r = p.r; kind = seed % 3
    for i in range(9): x = W / 2 + r.normal(0, W * .10); a = (x - W / 2) / W * 70 + r.normal(0, 13); c0, c1 = (rgb(c) for c in GREENS[int(r.integers(5))]); grassblade(p, x, a, H * r.uniform(.36, .66), r.uniform(.0026, .0040), c0, c1, a * .8 + r.normal(0, 16), r.uniform(.66, .95), 70)
    p.lay(.4, .010)
    for i in range(7):
        x = W / 2 + r.normal(0, W * .11); a = np.clip((x - W / 2) / W * 60 + r.normal(0, 8), -26, 26); L = H * r.uniform(.70, .95); b = r.uniform(.86, 1.12); P = grassblade(p, x, a, L, .0014, rgb('#7f9a48'), rgb('#c2b678'), a * .5 + r.normal(0, 8), b, 160); d = P[6] - P[4]; d = d / np.linalg.norm(d); u = np.array([d[1], -d[0]]); hc = rgb(('#cdbd82', '#b59f78', '#c3a57e')[kind]) * b
        if kind == 0:
            for j in range(12): q = P[6] - d * j * .0090; sg = 1 if j % 2 else -1; p.line(q, q + u * sg * (.007 + .0011 * j) + d * .011 - (0, .0004 * j), .0033, hc * r.uniform(.85, 1.12), 210)
        elif kind == 1:
            for j in range(7): q = P[6] - d * j * .0125; sg = 1 if j % 2 else -1; e = q + u * sg * (.004 + .0020 * j) + d * .005; [p.line(e + r.normal(0, .0035, 2), e + r.normal(0, .0035, 2) + d * .009, .0040, hc * r.uniform(.8, 1.15), 215) for _ in range(5)]
        else:
            for j in range(8): q = P[6] - d * j * .0125; sg = 1 if j % 2 else -1; e = q + u * sg * (.010 + .0028 * j) + (0, .004); p.line(q, e, .0009, hc * .8, 200); poly(p, [e + (0, .005), e + (.0042, 0), e - (0, .007), e - (.0042, 0)], hc * r.uniform(.85, 1.1), 215)
    p.lay(.3, .008); return p.done(.02, 1.18)


def bilberry(seed, W=.34, H=.34, px=400):
    """Sprigs of blueberry: green angular stems, small pointed leaves, some of them red, ripe berries with their pale bloom hanging below them."""
    p = Half(W, H, px, seed); r = p.r; L_ = ('#3f6f2c', '#56883a', '#6f9f40', '#8fb14c'); red = ('#8a3a26', '#a85a2c', '#7d5a2e')
    for lay, (n, br) in enumerate(((7, .50), (6, .78), (5, 1.0))):
        B_ = []
        for k in range(n):
            x = W / 2 + r.normal(0, W * .10); a = np.clip((x - W / 2) / W * 170 + r.normal(0, 22), -62, 62); P = walk(r, (x, 0), a, H * r.uniform(.58, .92) * (1 - abs(a) / 220), r.normal(0, 22), 7, 5.0)
            if P[:, 0].min() < .03 or P[:, 0].max() > W - .03 or P[:, 1].max() > H - .03: continue
            tw = [P] + [walk(r, P[j], a + sg * r.uniform(26, 48), H * r.uniform(.14, .26), -sg * 8, 4, 4.0) for j, sg in ((3, 1), (4, -1), (5, 1)) if r.random() < .8]
            for T in tw:
                for i in range(len(T) - 1): p.line(T[i], T[i + 1], .0021, rgb('#6f8f3e') * br, 60 + 60 * lay)
                m = len(T) * 2; s_ = np.linspace(0, 1, len(T)); fr = r.random() < .16
                for i in range(1 if T is not P else 4, m + 1):
                    f = i / m; q = np.array([np.interp(f, s_, T[:, 0]), np.interp(f, s_, T[:, 1])]); d = T[min(len(T) - 1, int(f * (len(T) - 1)) + 1)] - T[max(0, min(len(T) - 2, int(f * (len(T) - 1)))) ]; h = math.degrees(math.atan2(d[0], d[1] + 1e-6)); l = r.uniform(.022, .032)
                    if .03 < q[0] < W - .03 and q[1] < H - .035: leafy(p, q, h + (1 if i % 2 else -1) * r.uniform(30, 62) * (i < m), l, br * r.uniform(.9, 1.1), 70 + 60 * lay, red if fr and f > .5 else L_, .31)
                    if lay and i % 3 == 1 and r.random() < .27: B_.append(q + (r.uniform(-.006, .006), -r.uniform(.010, .018)))
        for q in B_: berry(p, q, r.uniform(.0066, .0088), br)
        p.lay(.55, .009)
    return p.done(.03, 1.12)


def berry(p, q, R, br):
    c = rgb('#34407a') * br * p.r.uniform(.85, 1.15); t = np.arange(12) * TAU / 12; ring = lambda k, o=(0, 0): [q + np.array(o) * R + R * k * np.array([math.cos(a), math.sin(a)]) for a in t]
    if q[0] < R * 1.3 or q[0] > p.W - R * 1.3 or q[1] < R * 1.2: return
    poly(p, ring(1.0), c * .72, 200); poly(p, ring(.82, (-.10, .12)), c * 1.05, 215); poly(p, ring(.46, (-.26, .30)), c * .5 + rgb('#a9b8e0') * .55 * br, 230); poly(p, ring(.26, (.18, -.42)), c * .42, 214)


# ==================================================================================================== models
_p = {}
def pics(k, f, **kw):
    if k not in _p: _p[k] = Q.twigs(k, f(), **kw)
    return _p[k]


turfs = lambda: pics('turf', lambda: [turf(820), turf(821, herbs=True), turf(822), turf(823, herbs=True), turf(824)], soft=.65, rough=.7, spec=.1)
stalks = lambda: pics('ears', lambda: [ears(830 + i) for i in range(3)], soft=.7, rough=.75, spec=.08)


def patch(b, n, R, w, h, tall, th, wind, lean=.5):
    """Turf: upright tufts, between them others that lie almost flat and close the ground when one looks down on it; above it single tall stalks."""
    r = b.r; m, e = turfs(), stalks()
    for i in range(n):
        x, y = spot(r, R); q = math.hypot(x, y) / R; a = r.uniform(0, TAU); flat = i % 3 == 0; k = r.uniform(.78, 1.16) * (1 - .22 * q); l = r.uniform(1.0, 1.7) if flat else lean * r.uniform(.3, 1.1); d = np.array([x / R * .5 + math.cos(a) * l, y / R * .5 + math.sin(a) * l, 1.0]); f = np.array([math.cos(a + 1.57) * .3 - math.cos(a), math.sin(a + 1.57) * .3 - math.sin(a), 1.2]) if flat else np.array([math.cos(a + 1.57), math.sin(a + 1.57), .35]); b.card((x - d[0] * .05, y - d[1] * .05, -.03), d, f, w * k, h * k, m, 'grass', out=(d[0] * .4, d[1] * .4, 1.0), bend=.14, wind=wind)
    for i in range(tall): x, y = spot(r, R * .82); a = r.uniform(0, TAU); d = np.array([x / R * .30 + r.normal(0, .12), y / R * .30 + r.normal(0, .12), 1.0]); k = r.uniform(.72, 1.12); b.card((x, y, -.03), d, (math.cos(a), math.sin(a), .1), .40 * k, th * k, e, 'tall', out=(d[0] * .4, d[1] * .4, 1.0), bend=.10, wind=wind)


def grass_patch_a(): b = Tree('grass_patch_a', 82); patch(b, 54, .86, .64, .43, 16, .68, W_(.9)); b.extras = dict(kind='plant'); return b
def grass_patch_b(): b = Tree('grass_patch_b', 83); patch(b, 34, .56, .52, .32, 5, .50, W_(1.2), .6); b.extras = dict(kind='plant'); return b


def shrub_a():
    """Hazel: a dozen stems that rise from one foot and arch outwards, leaves in flat sprays along them, light through the gaps."""
    b = Tree('shrub_a', 87); r = b.r; bk = Q.bark('hazel_bark', '#8a7660', '#5c4a3a', 0., spots=.7); bk.dens = .7; m = pics('hazel', lambda: [half_spray(870 + i, .62, .30, 330, HAZEL, (.066, .098), .088, '#7f6a50', .40) for i in range(4)], soft=.6, rough=.6, spec=.15); wind = W_(.18)
    for i in range(9):
        y0 = 40 * i + r.uniform(-14, 14); a = math.radians(y0); h = np.array([math.cos(a), math.sin(a), 0]); R = (.72, .52, .28)[i % 3] * r.uniform(.88, 1.12); H = (.82, 1.10, 1.30)[i % 3] * r.uniform(.92, 1.06); P = limb(b, [h * .05 - (0, 0, .06), h * R * .32 + (0, 0, H * .58), h * R + (0, 0, H)], .017, .005, bk, 3, 2); s_ = np.linspace(0, 1, len(P)); at = lambda t: np.array([np.interp(t, s_, P[:, k]) for k in range(3)])
        for t, off, el in ((1.0, 0, 16), (.94, 62, 10), (.90, -64, 10), (.70, 84, 8), (.66, -88, 6), (.46, 30, -4)): b.bough(at(t), y0 + off + r.normal(0, 12), r.uniform(.48, .62), .275, m, 'hz', (el + 10 + r.normal(0, 7), el - 12, el - 34), 1, (10, 22), wind, r.normal(0, 14), 0, 0, .85)
    b.extras = dict(kind='plant'); return b


def shrub_b():
    """Dwarf juniper: a low mat of feathery sprays that lie on the ground and lift their tips; blue green, light where the young shoots are."""
    b = Tree('shrub_b', 88); r = b.r; m = pics('juniper', lambda: [half_bough(880 + i, .56, .135, 560, JUNIPER, .040, .020, .028, None, .34, .034, .6) for i in range(4)], soft=.4, rough=.8, spec=.08)
    for x, y, q, h, n in ((0, 0, .56, .30, 13), (.58, .20, .42, .23, 10), (-.54, -.16, .43, .24, 10)):
        y0 = r.uniform(0, 360)
        for lay, (u, z, L, el, k) in enumerate(((.36, .10, 1.0, (4, 2, 26), n), (.20, .50, .88, (16, 8, 34), n - 1), (.06, .85, .70, (34, 26, 48), n - 4))):
            for i in range(k): a_ = y0 + 31 * lay + 360 * (i + r.uniform(-.28, .28)) / k; a = math.radians(a_); c = np.array([math.cos(a), math.sin(a)]); L_ = q * L * r.uniform(.82, 1.14); b.bough((x + c[0] * q * u, y + c[1] * q * u, h * z * r.uniform(.85, 1.15)), a_, L_, L_ * .27, m, 'jun', tuple(e + r.normal(0, 6) for e in el), 2 if lay < 2 else 1, (6, 16), W_(.10), r.normal(0, 16), 0, r.normal(0, 26), .9)
    b.extras = dict(kind='plant'); return b


def blueberry():
    b = Tree('blueberry', 89); r = b.r; m = pics('bilberry', lambda: [bilberry(890 + i) for i in range(4)], soft=.55, rough=.6, spec=.18)
    for i in range(94): x, y = spot(r, .84); q = math.hypot(x, y) / .84; a = r.uniform(0, TAU); flat = i % 4 == 0; k = r.uniform(.86, 1.22) * (1.08 - .30 * q); l = r.uniform(.8, 1.4) if flat else r.uniform(.15, .5); b.card((x, y, .13 * (1 - q * q) - .02), (x * .6 + math.cos(a) * l, y * .6 + math.sin(a) * l, 1.0), (-math.cos(a) + .3 * math.sin(a), -math.sin(a), 1.2) if flat else (math.cos(a + 1.5), math.sin(a + 1.5), .5), .36 * k, .36 * k, m, 'bil', out=(x * .6, y * .6, 1.), bend=.12, wind=W_(.3))
    b.extras = dict(kind='plant'); return b


def moss_stones():
    """A few stones under thick moss, fern and grass between them."""
    from kit_uludag_stone import gneiss, layered, shard
    b = Tree('moss_stones', 90); r = b.r; m = gneiss('mossrock', 3, 1.05, beds=.13, joint=.34, soil=.5); m.dens = .75
    for i, (x, y, rx, ry, h, n) in enumerate(((0, .02, .48, .40, .58, 2), (.64, .16, .30, .25, .38, 1), (-.54, .26, .34, .28, .42, 1), (.26, -.42, .23, .19, .28, 1))): layered(b, x, y, -.16, rx, ry, h, m, 905 + i, n, 47 * i, .14, .92, 6 if i < 2 else 5, .022 if i < 2 else .016)
    for i, (x, y, q) in enumerate(((-.42, -.38, .15), (.86, -.22, .13), (-.80, -.06, .10))): shard(b, x, y, -.02, q, m, 950 + i, .7, 60 * i)
    gm = turfs(); fm = pics('frond', lambda: [G.frond(810 + i) for i in range(5)], soft=.6, rough=.65, spec=.15)
    for x, y in ((.36, .14), (-.24, .36), (-.12, -.36), (.62, -.16), (-.74, .04), (.06, .46)):
        for a in (r.uniform(0, 3.1),): b.card((x, y, -.02), (x * .5, y * .5, 1), (math.cos(a), math.sin(a), .3), .44, .30, gm, 'grass', out=(x, y, 1.), bend=.14, wind=W_(.9)); b.card((x, y, -.02), (x * .5, y * .5, 1), (-math.sin(a), math.cos(a), .3), .40, .27, gm, 'grass', out=(x, y, 1.), bend=.14, wind=W_(.9))
    for i in range(7): y_ = 51 * i + 20 + r.normal(0, 9); b.strip((-.34, -.20, 0), y_, .56 * r.uniform(.85, 1.1), .24, fm, 'fern', (62, 16, -30), 16, 3, (0, 0, 1.), W_(.5))
    b.extras = dict(kind='rock'); return b


UNDER = dict(G.UNDER, grass_patch_a=grass_patch_a, grass_patch_b=grass_patch_b, shrub_a=shrub_a, shrub_b=shrub_b, blueberry=blueberry, moss_stones=moss_stones)
GROUPS = dict(G.G_UNDER, grass=14, tall=6, hz=14, jun=16, bil=10)
