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


GREENS = [('#56812f', '#a2c257'), ('#648f36', '#b4cb62'), ('#4c7830', '#90b24d'), ('#849a45', '#cccb7a'), ('#66913f', '#c0d26c')]


def rooted(r, n): t = (np.arange(n) + .3) / n; return .46 + .54 * np.clip(t / r.uniform(.24, .72), 0, 1) ** .8      # how light a blade is on its way up: dark between the roots, some of them higher than others


def blade2(p, x, y, ang, L, w, c0, c1, bend, br, z, dark=1.0):
    """Blade like grassblade(), which grows darker towards its root (the light does not get there: a tussock without a dark foot looks like cut from paper)."""
    P = np.array(walk(p.r, (x, y), ang, L, bend, 6, 1.4)); lo, hi, top = p.W * .012, p.W * .988, p.H - .006
    for _ in range(14):
        if P[:, 0].min() >= lo and P[:, 0].max() <= hi and P[:, 1].max() <= top and P[:, 1].min() >= 0: break
        L *= .93; bend *= .85; P = np.array(walk(p.r, (x, y), ang, L, bend, 6, 1.4))
    P[:, 0] = np.clip(P[:, 0], lo, hi); P[:, 1] = np.clip(P[:, 1], 0, top); f = rooted(p.r, 6)
    for i in range(6):
        d = P[i + 1] - P[i]; d = d / (np.linalg.norm(d) + 1e-9); u = np.array([d[1], -d[0]]); a, b = w * (1 - (i / 6) ** 1.7), w * (1 - ((i + 1) / 6) ** 1.7) + .0003; c = (c0 + (c1 - c0) * ((i + .5) / 6)) * (1 - dark * (1 - f[i])); poly(p, [P[i] - u * a, P[i], P[i + 1], P[i + 1] - u * b], c * br * 1.10, z); poly(p, [P[i], P[i] + u * a, P[i + 1] + u * b, P[i + 1]], c * br * .84, z)
    return P


STRAW = [('#6f5c38', '#a8935c'), ('#7d6a40', '#bca76a'), ('#5f5234', '#8f7e4e')]


def foot(r, W, half=.115):
    """Where a blade stands: (side −1 … 1, x, y). All of them come out of one tuft of roots, a hand wide and rounded below: a row of roots along the lower edge of the picture was a cut made with a ruler."""
    t = float(np.clip(r.normal(0, .46), -1, 1)); return t, W / 2 + t * W * half, .030 * abs(t) ** 1.6 + r.uniform(0, .016)


def turf(seed, W=.62, H=.42, px=330, herbs=False):
    """A tussock: blades fan out from one foot, the outer ones hang over; last year's straw and shade between the roots, short blades below, longer ones above. herbs: a few leaves of plantain and clover in between."""
    p = Half(W, H, px, seed); r = p.r
    for i in range(16): t, x, y = foot(r, W, .15); c0, c1 = (rgb(c) for c in STRAW[int(r.integers(3))]); blade2(p, x, y, t * 78 + r.normal(0, 16), H * r.uniform(.22, .44), r.uniform(.0022, .0036), c0, c1, t * 44 + r.normal(0, 16), r.uniform(.42, .66), 40)
    p.lay(.4, .010)
    for lay, (n, br, lo, hi) in enumerate(((40, .60, .34, .62), (36, .84, .46, .84), (26, 1.06, .56, .98))):
        for i in range(n): t, x, y = foot(r, W); a = np.clip(t * 60 + r.normal(0, 11), -76, 76); c0, c1 = (rgb(c) for c in GREENS[r.choice(5, p=(.30, .28, .24, .06, .12))]); blade2(p, x, y, a, H * r.uniform(lo, hi) * (1 - .16 * abs(t)), r.uniform(.0028, .0050), c0, c1, t * r.uniform(12, 58) + r.normal(0, 13), br * r.uniform(.84, 1.14), 50 + 60 * lay)
        if herbs and lay:
            for i in range(3): t, x, y = foot(r, W); leafy(p, np.array([x, y + .004]), t * 74 + r.normal(0, 14), H * r.uniform(.28, .42), br * r.uniform(.78, .98), 90 + 60 * lay, ('#4a7a30', '#5f8f38', '#78a344'), .125)      # plantain
            for i in range(3):                                                   # clover
                x, y = W / 2 + r.normal(0, W * .20), H * r.uniform(.14, .36); x = np.clip(x, .04, W - .04); p.line((W / 2 + (x - W / 2) * .35, .012), (x, y), .0016, rgb('#7a9a50') * br * .8, 70 + 60 * lay); s = r.uniform(.016, .022); o = r.uniform(0, 360)
                for k in range(3): a = math.radians(o + 120 * k); d = np.array([math.sin(a), math.cos(a) * .72]); u = np.array([-d[1], d[0]]); q = np.array([x, y]); c = rgb(('#4f8234', '#659a3c')[int(r.integers(2))]) * br * r.uniform(.9, 1.12); poly(p, [q, q + d * s * .55 + u * s * .46, q + d * s * .98 + u * s * .30, q + d * s * .90, q + d * s * .98 - u * s * .30, q + d * s * .55 - u * s * .46], c, 110 + 60 * lay); poly(p, [q + d * s * .34 + u * s * .26, q + d * s * .62, q + d * s * .34 - u * s * .26, q + d * s * .50], c * 1.28, 112 + 60 * lay)
        p.lay(.56, .010)
    return p.done(.02, 1.12)


def mat(seed, W=.80, px=300):
    """Short grass around a tussock, seen from above: it creeps out over the bare earth on every side, dark in the middle. Lies on the ground, so that a tuft does not stand there like a figure of cardboard."""
    p = Half(W, W, px, seed); r = p.r; m = W / 2; lobes = [(r.uniform(0, TAU), r.uniform(.10, .24)) for _ in range(6)]; wide = lambda a: .74 + sum(k * max(0., math.cos(a - o)) ** 3 for o, k in lobes) * .62; e = [(m + r.uniform(.20, .27) * W * wide(a) * .62 * math.cos(a), m + r.uniform(.20, .27) * W * wide(a) * .62 * math.sin(a)) for a in np.arange(26) * TAU / 26]; poly(p, e, rgb('#3a3d1d') * .62, 20); p.lay(.2, .012)

    def one(rad, L, w, cols, br, z, spread):
        a = r.uniform(0, TAU); k = wide(a); q = np.array([m + rad * k * math.cos(a), m + rad * k * math.sin(a)]); g = 90 - math.degrees(a) + r.normal(0, spread); P = np.array(walk(r, q, g, L * k, r.normal(0, 34), 5, 3.0))
        if P.min() < .008 or P.max() > W - .008: return
        c0, c1 = (rgb(c) for c in cols)
        for i in range(5):
            d = P[i + 1] - P[i]; d = d / (np.linalg.norm(d) + 1e-9); u = np.array([d[1], -d[0]]); a_, b_ = w * (1 - (i / 5) ** 1.8), w * (1 - ((i + 1) / 5) ** 1.8) + .0003; c = (c0 + (c1 - c0) * ((i + .5) / 5)) * br * (.62 + .38 * min(1, (i + 1) / 3)); poly(p, [P[i] - u * a_, P[i], P[i + 1], P[i + 1] - u * b_], c * 1.1, z); poly(p, [P[i], P[i] + u * a_, P[i + 1] + u * b_, P[i + 1]], c * .82, z)
    for lay, (n, br, r0, r1, L0, L1) in enumerate(((130, .46, .0, .20, .09, .17), (150, .66, .02, .22, .09, .17), (110, .84, .06, .24, .08, .15))):
        for i in range(n): one(W * r.uniform(r0, r1) ** .9, r.uniform(L0, L1), r.uniform(.0026, .0044), STRAW[int(r.integers(3))] if r.random() < .16 else GREENS[r.choice(5, p=(.32, .28, .28, .04, .08))], br * r.uniform(.82, 1.14), 40 + 50 * lay, 34)
        p.lay(.5, .010)
    return p.done(.015, 1.12)


def ears(seed, W=.40, H=.72, px=330):
    """Tall, airy stalks with ears: brome, cock's-foot, quaking grass. Each ear is one closed spike with a ragged rim: made of single grains it fell apart into a handful of bright specks beside the lens."""
    p = Half(W, H, px, seed); r = p.r; kind = seed % 3
    for i in range(11): t, x, y = foot(r, W, .10); c0, c1 = (rgb(c) for c in GREENS[int(r.integers(5))]); blade2(p, x, y, t * 40 + r.normal(0, 11), H * r.uniform(.36, .66), r.uniform(.0026, .0040), c0, c1, t * 40 + r.normal(0, 16), r.uniform(.66, .95), 70)
    p.lay(.4, .010)
    for i in range(5):
        t, x, y = foot(r, W, .10); a = np.clip(t * 24 + r.normal(0, 6), -28, 28); L = H * r.uniform(.68, .95); b = r.uniform(.80, 1.06); P = blade2(p, x, y, a, L, .0020, rgb('#7f9a48'), rgb('#b3a76a'), t * 14 + r.normal(0, 8), b, 160); d = P[6] - P[4]; d = d / np.linalg.norm(d); u = np.array([d[1], -d[0]]); hc = rgb(('#9c9460', '#8c7a4e', '#94824f')[kind]) * b; n, len_, fat = ((11, .080, .0038), (9, .062, .0054), (10, .072, .0046))[kind]; tip = P[6]; q = lambda f, g: tip - d * len_ * f + u * g
        for sg, k in ((-1, .80), (1, 1.12)):                                     # the spike: a light and a dark side, its rim in teeth
            e = [q(0, 0)]
            for j in range(n): f = (j + .5) / n; w = fat * math.sin(math.pi * min(1, .12 + .92 * f)) ** .7 * r.uniform(.8, 1.15); e += [q(f - .35 / n, sg * w * .62), q(f - .10 / n, sg * w * 1.25)]
            poly(p, [*e, q(1, 0)], hc * k, 205 + 8 * (sg > 0))
        for j in range(n): f = (j + .5) / n; sg = 1 if j % 2 else -1; p.line(q(f, 0), q(f - .10, sg * fat * .55), .0014, hc * .62, 216); p.line(q(f, sg * fat * .7), q(f + .11, sg * fat * 2.3), .0013, hc * .92, 208)      # (bristles)
        if kind: [p.line(q(.75 + .1 * j, 0), q(.55 + .1 * j, (1 if j % 2 else -1) * fat * 2.1), .0024, hc * r.uniform(.8, 1.05), 210) for j in range(3)]
    p.lay(.3, .008); return p.done(.02, 1.18)


def bilberry(seed, W=.34, H=.34, px=400):
    """Sprigs of blueberry: green angular stems, small pointed leaves, some of them red, ripe berries with their pale bloom hanging below them."""
    p = Half(W, H, px, seed); r = p.r; L_ = ('#4f8234', '#679b43', '#82b14b', '#a2c257'); red = ('#8a3a26', '#a85a2c', '#7d5a2e')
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


turfs = lambda: pics('turf', lambda: [turf(820), turf(821), turf(822), turf(823, herbs=True), turf(824)], soft=.65, rough=.7, spec=.1)
mats = lambda: pics('mat', lambda: [mat(840 + i) for i in range(3)], soft=.35, rough=.8, spec=.05)
stalks = lambda: pics('ears', lambda: [ears(830 + i) for i in range(3)], soft=.7, rough=.75, spec=.08)


def straight(f):
    """The same plant with straight cards, two triangles each instead of four: a bend of a few centimetres is not seen from the saddle, and hundreds of them stand along the trail."""
    def g():
        old, tw = Q.Plant.card, Q.twigs; Q.Plant.card = lambda s, *a, **k: old(s, *a, **{**k, 'seg': 1}); Q.twigs = lambda n, P, **k: tw(n, [np.concatenate([np.minimum(q[..., :3] * 1.14, .95), q[..., 3:]], -1) for q in P], **k)      # (a straight card catches a little less light)
        try: return f()
        finally: Q.Plant.card, Q.twigs = old, tw
    g.__name__ = f.__name__; return g


def arch(b, p, yaw, L, W, m, group, el, segs, out, wind):
    """Arched frond in one row of faces (strip() has two, with a fold between them). el: its slope at the base, in the middle, at the tip."""
    a = math.radians(yaw); h = np.array([math.cos(a), math.sin(a), 0.]); side = np.array([math.sin(a), -math.cos(a), 0.]); c = [np.asarray(p, float)]; k = int(b.r.integers(m.n)); f0 = len(b.f); rn = float(b.r.random()); sid = b._sid(); old = b._an; b._an = (wind, 0, 0)
    for i in range(segs): t = math.radians(np.interp((i + .5) / segs, (0, .5, 1), el)); c.append(c[-1] + (h * math.cos(t) + np.array([0, 0, math.sin(t)])) * L / segs)
    for i in range(segs): b.face((c[i] - side * W / 2, c[i] + side * W / 2, c[i + 1] + side * W / 2, c[i + 1] - side * W / 2), m, ((2 * k, i / segs), (2 * k + 1, i / segs), (2 * k + 1, (i + 1) / segs), (2 * k, (i + 1) / segs)), rn, False, sid)
    b._an = old; o = np.asarray(out, float); b.cards.append(dict(f0=f0, f1=len(b.f), out=o / np.linalg.norm(o), group=group, keep=1.0, k=k, size=(W, L)))


@straight
def fern_patch():
    """Five ferns, each a funnel of arched fronds, some young ones upright in their middle."""
    b = Tree('fern_patch', 81); r = b.r; m = pics('frond', lambda: [G.frond(810 + i) for i in range(5)], soft=.6, rough=.65, spec=.15)
    for x, y, s_, n in ((0, 0, 1.1, 10), (.62, .28, .92, 7), (-.55, .34, .95, 7), (.25, -.55, .85, 6), (-.48, -.42, .78, 6)):
        y0 = r.uniform(0, 360)
        for i in range(n): young = i % 4 == 3; L = .95 * s_ * r.uniform(.82, 1.08) * (.80 if young else 1); y_ = y0 + 360 * (i + r.uniform(-.2, .2)) / n; e = r.uniform(70, 80) if young else r.uniform(48, 68); arch(b, (x, y, -.02), y_, L, L * .42, m, 'fern', (e, 44 if young else 14, 4 if young else -30), 3, (math.cos(math.radians(y_)) * .5, math.sin(math.radians(y_)) * .5, 1.), W_(.5))
    b.extras = dict(kind='plant'); return b


def carpet(b, places, sizes=(.62, .84), z=.085):
    """Mats of short grass under a patch of plants, lying on the ground, each tilted a little another way."""
    r = b.r; m = mats()
    for x, y in places: a = r.uniform(0, TAU); s = r.uniform(*sizes); d = np.array([math.cos(a), math.sin(a), r.uniform(-.05, .05)]); b.card((x - d[0] * s / 2, y - d[1] * s / 2, z * r.uniform(.8, 1.15) - d[2] * s / 2), d, (r.uniform(-.05, .05), r.uniform(-.05, .05), 1.), s, s, m, 'mat', out=(0, 0, 1.), bend=0, wind=None)


ring = lambda n, R, a0=.4, mid=True: ([(0., 0.)] if mid else []) + [(R * math.cos(a0 + TAU * i / n), R * math.sin(a0 + TAU * i / n)) for i in range(n)]


def patch(b, n, R, w, h, tall, th, wind, lean=.5, rug=()):
    """Turf: upright tussocks, between them others that lean far out and close the ground when one looks down on it; above it single tall stalks, below it mats of short grass."""
    r = b.r; m, e = turfs(), stalks()
    for i in range(n):
        x, y = spot(r, R); q = math.hypot(x, y) / R; a = r.uniform(0, TAU); flat = i % 4 == 0; k = r.uniform(.78, 1.16) * (1 - .22 * q); l = r.uniform(.8, 1.3) if flat else lean * r.uniform(.3, 1.1); d = np.array([x / R * .5 + math.cos(a) * l, y / R * .5 + math.sin(a) * l, 1.0]); f = np.array([math.cos(a + 1.57) * .3 - math.cos(a), math.sin(a + 1.57) * .3 - math.sin(a), 1.2]) if flat else np.array([math.cos(a + 1.57), math.sin(a + 1.57), .35]); b.card((x - d[0] * .05, y - d[1] * .05, -.012), d, f, w * k, h * k, m, 'grass', out=(d[0] * .4, d[1] * .4, 1.0), bend=.14, wind=wind)
    for i in range(tall): x, y = spot(r, R * .82); a = r.uniform(0, TAU); d = np.array([x / R * .30 + r.normal(0, .12), y / R * .30 + r.normal(0, .12), 1.0]); k = r.uniform(.72, 1.12); b.card((x, y, -.012), d, (math.cos(a), math.sin(a), .1), .40 * k, th * k, e, 'tall', out=(d[0] * .4, d[1] * .4, 1.0), bend=.10, wind=wind)
    carpet(b, rug)


@straight
def grass_patch_a(): b = Tree('grass_patch_a', 82); patch(b, 50, .86, .66, .43, 12, .68, W_(.9), rug=ring(6, .62)); b.extras = dict(kind='plant'); return b


@straight
def grass_patch_b(): b = Tree('grass_patch_b', 83); patch(b, 32, .54, .54, .32, 4, .50, W_(1.2), .6, rug=ring(3, .34)); b.extras = dict(kind='plant'); return b


def flowers(name):
    """Meadow flowers in their grass (kit_uludag_green.py) on mats of short grass."""
    seed, spec, group = dict(flowers_yellow=(84, ('butter', ('#f2c41c', '#f8d83a'), 13), 'fy'), flowers_white=(85, ('daisy', ('#f6f3ea', '#fffdf6'), 11), 'fw'), flowers_purple=(86, ('bell', ('#8a5fc4', '#a57ad8', '#7448ae'), 9), 'fp'))[name]

    def f(): b = Tree(name, seed); m = Q.twigs(name, [G.tuft(seed * 10 + i, .56, .46, 360, 42, spec, 0, .74) for i in range(4)], soft=.6, rough=.7, spec=.1); G.tufts(b, m, group, 49, .75, .56, .46, W_(.9), .4); carpet(b, ring(4, .50, mid=False), (.70, .92)); b.extras = dict(kind='plant'); return b
    f.__name__ = name; return straight(f)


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
        for lay, (u, z, L, el, k) in enumerate(((.36, .10, 1.0, (4, 9, 26), n), (.20, .50, .88, (16, 17, 34), n - 1), (.06, .85, .70, (34, 30, 48), n - 4))):
            for i in range(k): a_ = y0 + 31 * lay + 360 * (i + r.uniform(-.28, .28)) / k; a = math.radians(a_); c = np.array([math.cos(a), math.sin(a)]); L_ = q * L * r.uniform(.82, 1.14); b.bough((x + c[0] * q * u, y + c[1] * q * u, h * z * r.uniform(.85, 1.15)), a_, L_, L_ * .27, m, 'jun', tuple(e + r.normal(0, 6) for e in el), 1, (6, 16), W_(.10), r.normal(0, 16), 0, r.normal(0, 26), .9)
    b.extras = dict(kind='plant'); return b


@straight
def blueberry():
    b = Tree('blueberry', 89); r = b.r; m = pics('bilberry', lambda: [bilberry(890 + i) for i in range(4)], soft=.55, rough=.6, spec=.18)
    for i in range(94): x, y = spot(r, .84); q = math.hypot(x, y) / .84; a = r.uniform(0, TAU); flat = i % 4 == 0; k = r.uniform(.86, 1.22) * (1.08 - .30 * q); l = r.uniform(.8, 1.4) if flat else r.uniform(.15, .5); b.card((x, y, .13 * (1 - q * q) - .02), (x * .6 + math.cos(a) * l, y * .6 + math.sin(a) * l, 1.0), (-math.cos(a) + .3 * math.sin(a), -math.sin(a), 1.2) if flat else (math.cos(a + 1.5), math.sin(a + 1.5), .5), .36 * k, .36 * k, m, 'bil', out=(x * .6, y * .6, 1.), bend=.12, wind=W_(.3))
    b.extras = dict(kind='plant'); return b


@straight
def moss_stones():
    """A few stones under thick moss, fern and grass between them."""
    from kit_uludag_stone import gneiss, layered, shard
    b = Tree('moss_stones', 90); r = b.r; m = gneiss('mossrock', 3, .92, beds=.15, joint=.42, soil=.5, pad=.020); m.dens = 1.1
    for i, (x, y, rx, ry, h, n) in enumerate(((0, .02, .50, .42, .60, 2), (.62, .14, .31, .27, .40, 1), (-.55, .24, .35, .30, .44, 1), (.27, -.42, .24, .20, .28, 1))): layered(b, x, y, -.16, rx, ry, h, m, 905 + i, n, 47 * i, .10, .74, 6, .042 if i < 1 else .034)
    for i, (x, y, q) in enumerate(((-.42, -.38, .15), (.86, -.22, .13))): shard(b, x, y, -.02, q, m, 950 + i, .7, 60 * i)
    gm = turfs(); fm = pics('frond', lambda: [G.frond(810 + i) for i in range(5)], soft=.6, rough=.65, spec=.15)
    for x, y in ((.36, .14), (-.24, .36), (-.12, -.36), (.62, -.16), (-.74, .04), (.06, .46)):
        for a in (r.uniform(0, 3.1),): b.card((x, y, -.02), (x * .5, y * .5, 1), (math.cos(a), math.sin(a), .3), .44, .30, gm, 'grass', out=(x, y, 1.), bend=.14, wind=W_(.9)); b.card((x, y, -.02), (x * .5, y * .5, 1), (-math.sin(a), math.cos(a), .3), .40, .27, gm, 'grass', out=(x, y, 1.), bend=.14, wind=W_(.9))
    for i in range(7): y_ = 51 * i + 20 + r.normal(0, 9); arch(b, (-.34, -.20, 0), y_, .56 * r.uniform(.85, 1.1), .24, fm, 'fern', (62, 16, -30), 2, (0, 0, 1.), W_(.5))
    b.extras = dict(kind='rock'); return b


UNDER = dict({k: straight(f) for k, f in G.UNDER.items()}, **{n: flowers(n) for n in ('flowers_yellow', 'flowers_white', 'flowers_purple')}, fern_patch=fern_patch, grass_patch_a=grass_patch_a, grass_patch_b=grass_patch_b, shrub_a=shrub_a, shrub_b=shrub_b, blueberry=blueberry, moss_stones=moss_stones)
GROUPS = dict(G.G_UNDER, grass=14, tall=6, hz=14, jun=16, bil=10, mat=4)
