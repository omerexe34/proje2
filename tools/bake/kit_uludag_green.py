"""Trees and undergrowth of the mountain kit (uludag): firs with layered drooping boughs, beech, dead trunk, ferns, grass, flowers, shrubs.

A bough is ONE picture of a whole branch, painted needle by needle, on a folded and bent strip that hangs from the trunk like a roof shingle
(no flat crossed cards). A tree has 120–190 of them, but only a few dozen pictures are baked: the light on every strip is computed first, then
strips with nearly the same light share a picture (after kit_street_green.py, here also for folded strips and for light from the side)."""
import copy, math
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
import atlas
import bake as K
import surf as S
import kit_street_green as Q
from kit_street_green import SHAPES, Plant, Spray, _blade, crown, limb
from kit_street_parts import C, Mat, mix, sc, skin, spline, step
from noise import cells, fbm
from shape import Mesh
from trace import Scene, light

TAU = 2 * math.pi


def solid(m):
    """Copy of a material without its paint mask: in a cut-out picture alpha means 'hole', not 'paint'."""
    q = copy.copy(m); f = m.f; q.f = lambda p: {**f(p), 'paint': 0.0}; return q


def allround(m, near=6.0, far=16.0, mid=False):
    """Camera places on BOTH sides of the trail: plants, stones and small things stand left and right of the rider."""
    lo, hi = m.V.min(0), m.V.max(0); xm = (lo[0] + hi[0]) / 2; o = []
    for d in (near, far):
        for z in (1.6, 4.0, 7.0):
            for y in (lo[1] - d, hi[1] + d): o += [(x, y, z) for x in (lo[0] - 40, lo[0] - 14, lo[0] - 6, xm, hi[0] + 5)]
    return np.array(o + [(lo[0] - 12, 0.0, 4.0), (lo[0] - 5, 0.0, 3.5)], np.float32)


# ==================================================================================================== painting twigs
class Paint:
    """Fast picture of thousands of needles or blades. Metres; origin at the middle of the lower edge, y up."""
    SS = 3

    def __init__(s, w, h, px, seed=1):
        s.W, s.H = w, h; s.k = px * s.SS / max(w, h); s.n = int(round(w * s.k)) // s.SS * s.SS, int(round(h * s.k)) // s.SS * s.SS; s.ic, s.ia, s.ih = Image.new('RGB', s.n), Image.new('L', s.n, 0), Image.new('L', s.n, 0); s.dc, s.da, s.dh = (ImageDraw.Draw(i) for i in (s.ic, s.ia, s.ih)); s.r = np.random.default_rng(seed)

    def xy(s, p): return ((p[0] + s.W / 2) * s.k, (s.H - p[1]) * s.k)

    def line(s, a, b, w, c, z):
        q = [s.xy(a), s.xy(b)]; w = max(1, int(round(w * s.k))); s.dc.line(q, fill=c, width=w); s.da.line(q, fill=255, width=w); s.dh.line(q, fill=int(z), width=w)

    def poly(s, P, c, z): q = [s.xy(p) for p in P]; s.dc.polygon(q, fill=c); s.da.polygon(q, fill=255); s.dh.polygon(q, fill=int(z))

    def darken(s, k):
        """Everything painted so far moves into the shade of what follows."""
        s.ic = Image.fromarray((np.asarray(s.ic, np.float32) * k).astype(np.uint8)); s.dc = ImageDraw.Draw(s.ic)

    def done(s, relief=0.05, gain=1.0):
        """→ (h, w, 5): linear colour, alpha, relief; colours bleed into the holes."""
        a = np.asarray(s.ia, np.float32) / 255; c = Q.C(np.asarray(s.ic, np.float32) / 255); h = np.asarray(s.ih, np.float32) / 255; iy, ix = nd.distance_transform_edt(a < .5, return_distances=False, return_indices=True); c, h = c[iy, ix], h[iy, ix]; f = lambda q: q.reshape(s.n[1] // s.SS, s.SS, s.n[0] // s.SS, s.SS, *q.shape[2:]).mean((1, 3)); wa = f(a); cc = f(c * a[..., None]) / np.maximum(wa, 1e-6)[..., None]; cc = np.where(wa[..., None] > .02, cc, f(c)); z = nd.gaussian_filter(f(h), 1.0); return np.dstack([cc, np.clip(wa * gain, 0, 1), z * relief]).astype(np.float32)


def rgb(c): return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)
def blend(a, b, t): return a + (b - a) * min(1.0, max(0.0, t))
def col(c, k=1.0): return tuple(int(v) for v in np.clip(c * k, 0, 255))


FIR = dict(old=('#35642f', '#5c8a40'), new=('#8db24a', '#b8cf64'), wood='#6f5a40', nl=0.036)
JUNIPER = dict(old=('#46694a', '#76946a'), new=('#8fab7a', '#b0c290'), wood='#7a5a40', nl=0.022)


def shoot(p, pts, br, pal, fresh=0.10, z=128, dens=1.0, w0=0.006):
    """Twig with needles on both sides and on top; the last centimetres are this year's light green growth."""
    r = p.r; P = np.asarray(pts, float); d = np.linalg.norm(np.diff(P, axis=0), axis=1); L = d.sum(); s = np.concatenate([[0], np.cumsum(d)]); wood = rgb(pal['wood']); o0, o1, n0, n1 = (rgb(c) for c in (*pal['old'], *pal['new'])); nl = pal['nl']
    for i in range(len(P) - 1): p.line(P[i], P[i + 1], w0 * (1 - 0.6 * s[i] / L), col(wood, br * .9), z)
    n = int(L / 0.0046 * dens); t = (np.arange(n) + r.random(n)) / max(1, n) * L; X = np.column_stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]); k = np.clip(np.searchsorted(s, t) - 1, 0, len(d) - 1); D = (np.diff(P, axis=0) / d[:, None])[k]; tone = o0 + (o1 - o0) * r.beta(2, 2); fr = n0 + (n1 - n0) * r.random()
    for i in range(n):
        e = (L - t[i]); g = max(0.0, 1 - e / max(1e-3, min(fresh, L * .5))) ** .7 if fresh else 0.0; side = 1 if r.random() < .5 else -1; top = r.random() < .30; a = math.radians((r.uniform(10, 34) if top else r.uniform(44, 70)) * (1 - .55 * g)) * side; c, q = math.cos(a), math.sin(a); u = np.array([D[i][0] * c - D[i][1] * q, D[i][0] * q + D[i][1] * c]); l = nl * r.uniform(.75, 1.15) * (.8 if top else 1.0) * (1 - .35 * max(0, 1 - e / .03)); b = br * r.uniform(.78, 1.2) * (1.14 if top else 1.0); p.line(X[i], X[i] + u * l, .0042 if g < .5 else .0036, col(blend(tone, fr, g * .85), b), min(255, z + (38 if top else 0)))


def path(r, x, y, ang, L, curve, n=5, wob=4.0):
    """Points of a twig that starts at (x, y) towards ang (degrees clockwise from up) and turns by `curve` degrees."""
    a = math.radians(ang); o = [np.array([x, y])]
    for i in range(n): o.append(o[-1] + L / n * np.array([math.sin(a), math.cos(a)])); a += math.radians(curve / n + r.normal(0, wob))
    return o


def bough(seed, L=2.2, W=1.5, px=520, pal=FIR, step_=0.095, sub=True, fresh=0.10, lean=1.0):
    """A whole fir branch seen from above."""
    p = Paint(W, L, px, seed); r = p.r; stem = path(r, 0, 0.0, r.normal(0, 2), L * 0.95, r.normal(0, 5), 8, 1.2); S_ = np.array(stem); at = lambda t: np.array([np.interp(t * 8, np.arange(9), S_[:, 0]), np.interp(t * 8, np.arange(9), S_[:, 1])]); env = lambda t: min(1.0, (t / 0.24) ** .8 + .10) * (1 - t) ** .62 * 1.18
    for ly, br, z in ((0, .42, 40), (1, .74, 110), (2, 1.0, 190)):
        if ly == 2: shoot(p, stem, .95, pal, fresh, 215, 1.0, .016)
        t = 0.03 + r.random() * .04
        while t < 0.97:
            for sg in (-1, 1):
                if r.random() < (.10 if ly else .25): continue
                q = at(min(.99, t + r.uniform(-.012, .012))); a = (66 - 30 * t) * r.uniform(.82, 1.14); l = min(W * .5 * env(t) * r.uniform(.70, 1.06) * (1.0 if ly < 2 else .88), (W / 2 - .03 - abs(q[0])) / max(.2, math.sin(math.radians(a))) * 1.04)
                if l < .05: continue
                P = path(r, *q, sg * a, l, -sg * r.uniform(8, 30) * lean, 5, 3.0); ok = lambda P: all(abs(v[0]) < W / 2 - .012 and .0 <= v[1] < L - .012 for v in P)
                while not ok(P) and l > .06: l *= .9; P = path(r, *q, sg * a, l, -sg * 14, 5, 2.0)
                if not ok(P): continue
                if sub and l > .22:
                    m = int(l / .085)
                    for j in range(1, m + 1):
                        f = j / (m + 1); e = np.array(P); c = np.array([np.interp(f * 5, np.arange(6), e[:, 0]), np.interp(f * 5, np.arange(6), e[:, 1])]); s2 = 1 if (j + ly) % 2 else -1; l2 = l * r.uniform(.24, .42) * (1.05 - .7 * f); G = path(r, *c, sg * a * .75 + s2 * r.uniform(36, 56), l2, -s2 * 10, 3, 3.0)
                        if ok(G): shoot(p, G, br * r.uniform(.85, 1.05), pal, fresh * .8, z - 14, 1.0, .004)
                shoot(p, P, br * r.uniform(.92, 1.08), pal, fresh, z, 1.0, .007)
            t += step_ / L * r.uniform(.8, 1.2) * (1.25 if ly == 0 else 1.0)
    return p.done(.05, 1.12)


def frond(seed, L=0.95, W=0.40, px=420):
    """Fern leaf: pairs of feathers, each with small lobes."""
    p = Paint(W, L, px, seed); r = p.r; A, B2, Y = rgb('#35642a'), rgb('#6f983e'), rgb('#94b050'); stem = path(r, 0, 0, r.normal(0, 3), L * .97, r.normal(0, 8), 8, 1.0); S_ = np.array(stem); n = 21; tone = r.uniform(.15, .75); hand = 1 if seed % 2 else -1      # (hand: which half lies in the light; that and the dark root are still to be seen when the leaflets are smaller than a pixel)
    for i in range(8): p.line(stem[i], stem[i + 1], .009 * (1 - i / 10), col(rgb('#8a9a50')), 200)
    for i in range(n):
        t = .14 + .85 * i / (n - 1); q = np.array([np.interp(t * 8, np.arange(9), S_[:, 0]), np.interp(t * 8, np.arange(9), S_[:, 1])]); l = (W / 2 - .02) * min(1, (t - .06) / .22) ** .6 * (1 - t) ** .62 * 1.28 + .008
        for sg in (-1, 1):
            a = math.radians(sg * (72 - 26 * t) + r.normal(0, 3)); d = np.array([math.sin(a), math.cos(a)]); u = np.array([d[1], -d[0]]); m = max(3, int(l / .0125)); c0 = blend(blend(A, B2, tone + r.uniform(-.2, .2)), Y, max(0, t - .75) * 2); w = .017 * (.6 + .4 * (1 - t))
            for j in range(m):
                f = (j + .5) / m; e = q + d * l * f; ww = w * (1.15 - f) + .003
                for s2 in (-1, 1): b = r.uniform(.86, 1.12) * (1.06 if s2 * sg < 0 else .88) * (1.12 if sg == hand else .74) * (.68 + .44 * t); tip = e + u * s2 * ww + d * ww * .75; p.poly([e - d * l / m * .55, e - d * l / m * .35 + u * s2 * ww * .8, tip, e + d * l / m * .55], col(c0, b), 120 + 60 * (s2 * sg < 0))
            p.line(q, q + d * l, .0022, col(blend(c0, Y, .4), 1.05 if sg == hand else .74), 220)
    return p.done(.02, 1.1)


def blade(p, x, y, ang, L, w, c0, c1, bend, br=1.0, z=128, dark=0.0):
    """Grass blade: tapered, bent, brighter towards the tip. dark: how much light is missing between the roots."""
    P = path(p.r, x, y, ang, L, bend, 5, 1.5); fade = p.r.uniform(1.4, 3.4) if dark else 1
    for i in range(5):
        d = P[i + 1] - P[i]; d = d / np.linalg.norm(d); u = np.array([d[1], -d[0]]); a, b = w * (1 - (i / 5) ** 1.6), w * (1 - ((i + 1) / 5) ** 1.6) + .0004; c = blend(c0, c1, (i + .5) / 5) * (1 - dark * max(0., 1 - i / fade)); p.poly([P[i] - u * a, P[i], P[i + 1], P[i + 1] - u * b], col(c, br * 1.07), z); p.poly([P[i], P[i] + u * a, P[i + 1] + u * b, P[i + 1]], col(c, br * .88), z)
    return P


GRASS = [('#476f2e', '#93b252'), ('#527c32', '#a2ba5c'), ('#3f682c', '#82a24a'), ('#758c42', '#c4c47a')]


def tuft(seed, W=0.62, H=0.46, px=360, n=70, flowers=None, ears=3, tall=1.0):
    """Grass tuft; flowers: (kind, colours, number)."""
    p = Paint(W, H, px, seed); r = p.r
    for ly, br in ((0, .52), (1, .78), (2, 1.0)):
        for i in range(n // 3 + 4 * (ly == 0)):
            t = float(np.clip(r.normal(0, .46), -1, 1)); x = t * W * .115; y = .030 * abs(t) ** 1.6 + r.uniform(0, .016); a = t * 56 + r.normal(0, 12); l = H * r.uniform(.45, .88) * tall * (1 - .16 * abs(t)); c0, c1 = (rgb(q) for q in GRASS[r.choice(4, p=(.36, .3, .26, .08))]); a = np.clip(a, -52, 52); l = min(l, (W / 2 - .02 - abs(x)) / max(.12, abs(math.sin(math.radians(a * 1.35))))); blade(p, x, y, a, l, r.uniform(.0028, .0048), c0, c1, a * r.uniform(.2, .7), br * r.uniform(.88, 1.12), 60 + 60 * ly, .56)
    for i in range(ears):
        x = r.normal(0, W * .08); P = blade(p, x, 0, x / W * 60 + r.normal(0, 7), H * r.uniform(.82, .95), .0014, rgb('#8fa04e'), rgb('#cdbb7c'), r.normal(0, 12), 1.0, 200)
        for j in range(9): q = P[5] + (P[4] - P[5]) * j / 9 * .8; s2 = 1 if j % 2 else -1; p.line(q, q + np.array([s2 * .006, .010]), .0035, col(rgb('#d8c88c'), r.uniform(.85, 1.1)), 210)
    if flowers: bloom(p, *flowers)
    return p.done(.02, 1.15)


def bloom(p, kind, cols, n):
    """Flowers above the grass: 'butter' (yellow cups), 'daisy', 'bell' (hanging bells), 'thistle'."""
    r = p.r; W, H = p.W, p.H
    for i in range(n):
        x = r.normal(0, W * .15); a = np.clip(x / W * 70 + r.normal(0, 9), -34, 34); L = H * r.uniform(.55, .90); P = blade(p, x * .5, r.uniform(0, .012), a, L, .0021, rgb('#6d9440'), rgb('#8fb258'), r.normal(0, 12), 1.0, 210, .5); e = P[5]; e = np.clip(e, (-W / 2 + .035, 0), (W / 2 - .035, H - .035)); b = r.uniform(.88, 1.1); c = rgb(cols[r.integers(len(cols))])
        if kind == 'butter':
            R = r.uniform(.013, .019)
            for k in range(6): t = k * TAU / 6 + r.random(); d = np.array([math.cos(t), math.sin(t) * .72]); u = np.array([-d[1], d[0]]); p.poly([e, e + d * R * .75 + u * R * .55, e + d * R * 1.2, e + d * R * .75 - u * R * .55], col(c, b * r.uniform(.88, 1.08)), 235)
            p.poly([e + R * .32 * np.array([math.cos(t), math.sin(t) * .8]) for t in np.arange(8) * TAU / 8], col(rgb('#d98f18')), 255)
        elif kind == 'daisy':
            R = r.uniform(.016, .022)
            for k in range(13): t = k * TAU / 13; d = np.array([math.cos(t), math.sin(t) * .75]); p.line(e + d * R * .2, e + d * R, .0052, col(c, b * r.uniform(.86, 1.04)), 235)
            p.poly([e + R * .36 * np.array([math.cos(t), math.sin(t) * .8]) for t in np.arange(9) * TAU / 9], col(rgb('#f0b428')), 255)
        elif kind == 'bell':
            for j in range(r.integers(4, 8)):
                f = 1 - j * .10; q = P[0] + (P[5] - P[0]) * f + np.array([r.uniform(-.014, .014), 0]); R = r.uniform(.009, .014); q = np.clip(q, (-W / 2 + .03, 0), (W / 2 - .03, H - .03)); p.poly([q + (0, R), q + (R * .7, R * .3), q + (R, -R), q + (R * .4, -R * .6), q + (0, -R * 1.1), q + (-R * .4, -R * .6), q + (-R, -R), q + (-R * .7, R * .3)], col(c, b * r.uniform(.85, 1.15)), 235)


SHAPES.setdefault('beechleaf', (_blade(0.56, 0.05, 0.75), [(0, .95), (52, .42), (30, .66)], 0.05))
SHAPES.setdefault('smallleaf', (_blade(0.5, 0.0, 0.8), [(0, .95)], 0.05))


def twig_beech(seed):
    s = Spray(1.0, 1.0, 440, seed); r = s.r; G = ('#4f7e30', '#8cb24c')
    for ly, br in ((0, .50), (1, .78), (2, 1.0)):
        for k in range(7):
            a0 = r.uniform(-72, 72); L = r.uniform(.5, .86) * (1 - abs(a0) / 260); t = math.radians(a0); pts = [np.array([r.uniform(-.06, .06), r.uniform(0, .12)])]; n = 9
            for i in range(n): t += math.radians(r.normal(0, 6) + 2 * np.sign(a0)); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, .0045, .0016, '#7d6a52')
            for i in range(1, n + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1]))
                for sg in ((-1, 1) if i < n else (0,)): s.leaf(*pts[i], g + sg * r.uniform(34, 66), r.uniform(.085, .125), 'beechleaf', *G, br * r.uniform(.85, 1.15), r.uniform(.7, 1.05), .16, .004, vein=.25)
    return s.done()


def twig_small(seed, G=('#4a7a30', '#93bd50'), leaf=.05, berries=None, tips=None, W=.46):
    s = Spray(W, W, 380, seed); r = s.r
    for ly, br in ((0, .52), (1, 1.0)):
        for k in range(7):
            a0 = r.uniform(-66, 66); L = W * r.uniform(.55, .86) * (1 - abs(a0) / 240); t = math.radians(a0); pts = [np.array([r.uniform(-.04, .04), r.uniform(0, .05)])]; n = 7
            for i in range(n): t += math.radians(r.normal(0, 6)); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, .0026, .0012, '#7a5c40')
            for i in range(1, n + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1])); q = tips if tips and i >= n - 1 and r.random() < .6 else G
                for sg in ((-1, 1) if i < n else (0,)): s.leaf(*pts[i], g + sg * r.uniform(32, 62), leaf * r.uniform(.8, 1.2), 'smallleaf', *q, br * r.uniform(.85, 1.15), r.uniform(.75, 1.05), .16, .01, vein=.25)
            if ly and berries and r.random() < .8: i = r.integers(2, 7); [s.dot(pts[i][0] + r.uniform(-.02, .02), pts[i][1] - r.uniform(.005, .02), r.uniform(.008, .011), *berries) for _ in range(2)]
    return s.done()


# ==================================================================================================== materials
def bark_fir(name='bark_fir', c='#8d8274', d='#5a4c40', moss=.5, scale=1.0, lying=False, green=None):
    """Grey fir bark: plates with long cracks, pale lichen, moss at the foot. lying: the trunk lies along x. green: colour of the moss."""
    A, D = C(c), C(d)

    def f(q):
        w = q.fbm(5, 3, .6, 1) - .5; X = (np.column_stack([q.P[:, 0] * .34, q.P[:, 1] - w * .05, q.P[:, 2] + w * .05]) if lying else np.column_stack([q.P[:, 0] + w * .05, q.P[:, 1] - w * .05, q.P[:, 2] * .34])).astype(np.float32); _, e, r, _ = cells(X, .070 * scale, .95, 7); _, e2, r2, _ = cells(X, .030 * scale, .95, 8); n = q.fbm(26, 4, .6, 4); big = q.fbm(1.4, 4, .6, 5); k = step(e, 0, .012 * scale); c = mix(D * .62, mix(A * .82, A * 1.12, r), k); c = sc(c, (.74 + .5 * n) * (.94 + .1 * r2) * (1 - .22 * step(e2, .005, 0))); li = step(q.fbm(6.5, 5, .65, 9) + big * .25, .72, .82); c = mix(c, C('#a9b196'), li * .55); low = step(q.z, 1.3, .0); ms = step(q.fbm(3.2, 5, .62, 6) + (.40 * np.clip(q.N[:, 2], -.6, 1) + .03 if lying else .28 * low + .10 * (q.N[:, 1] > 0)), .72, .86) * moss; c = mix(c, sc(np.broadcast_to(C(green or ('#5c7236' if lying else '#64803a')), (q.n, 3)), .6 + .8 * n), ms); return dict(c=sc(c, 1 - .5 * step(q.ao, .15, .95)), h=.010 * k * (0.5 + r) + .004 * n + .006 * ms, paint=0., rough=.9)
    return Mat(name, f, avg=(A + D) / 2, rough=.9, spec=.1)


def deadwood(name='deadwood', c='#b0a695', d='#6d5f50'):
    """Weathered wood without bark: silver grey, long cracks."""
    A, D = C(c), C(d)
    def f(q): t = q.fbm((22, 22, 1.4), 4, .6, 1); r = q.fbm((55, 55, 2.0), 3, .6, 2, ridged=True); n = q.fbm(2.2, 4, .6, 3); k = step(r, .32, .62); c = mix(D, A, np.clip(t * 1.3 - .1, 0, 1)); c = mix(c, D * .5, k * .7); c = mix(c, C('#8a6a48'), step(n, .55, .75) * .5); return dict(c=sc(c, 1 - .5 * step(q.ao, .15, .95)), h=.004 * t - .006 * k, paint=0., rough=.9)
    return Mat(name, f, avg=(A + D) / 2, rough=.9, spec=.1)


def deepneedles(name='fir_deep', a='#20441f', b='#446c34'):
    """The dark inside of a fir, seen between the boughs."""
    A, B2 = C(a), C(b)
    def f(q): X = (q.P * (1, 1, 2.2)).astype(np.float32); _, e, r, _ = cells(X, .16, .95, 3); n = q.fbm((30, 30, 9), 3, .6, 4); return dict(c=sc(mix(A, B2, r * .7 + (n - .5) * 1.2), (.5 + .5 * step(e, 0, .05)) * .8), h=.03 * r + .02 * n, paint=0., rough=.9, a=np.ones(q.n, np.float32))
    return Mat(name, f, avg=(A + B2) * .3, rough=.9, spec=.05)


# ==================================================================================================== strips
class Green(Plant):
    """Plant that also knows folded, bent strips."""
    def mesh(s): m = super().mesh(); m.mats = [x if x.cut else solid(x) for x in m.mats]; return m

    def strip(s, p, yaw, L, W, m, group, el=(-10, -40, -20), fold=28, segs=3, out=None, wind=None, roll=0.0, pic=None, sag=0.0):
        """Branch strip that starts at p and grows outwards in the direction yaw. el: its slope at the base, in the middle, at the tip (degrees);
        fold: how far both halves hang down from the middle line."""
        p = np.asarray(p, float); a = math.radians(yaw); h = np.array([math.cos(a), math.sin(a), 0.0]); side = np.array([math.sin(a), -math.cos(a), 0.0]); side = side * math.cos(math.radians(roll)) + np.array([0, 0, 1.0]) * math.sin(math.radians(roll)); c = [p]; dirs = []; E = lambda t: np.interp(t, (0, .5, 1), el)
        for i in range(segs): t = math.radians(E((i + .5) / segs)); dirs.append(h * math.cos(t) + np.array([0, 0, 1.0]) * math.sin(t)); c.append(c[-1] + dirs[-1] * L / segs)
        k = int(s.r.integers(m.n)) if pic is None else pic; f0 = len(s.f); sid = s._sid(); rn = float(s.r.random()); f = math.radians(fold); rows = []
        for i in range(segs + 1): d = dirs[min(i, segs - 1)] + dirs[max(0, i - 1)]; d = d / np.linalg.norm(d); up = np.cross(side, d); up = up / np.linalg.norm(up); dn = math.sin(f) * W / 2 * (.55 + .45 * i / segs); w = math.sqrt(max(0, (W / 2) ** 2 - dn ** 2)); rows.append((c[i] - side * w - up * dn, c[i], c[i] + side * w - up * dn))
        old = s._an; s._an = (wind if wind is not None else 0.0, 0, 0)
        for i in range(segs):
            for j in range(2): A, B2, D, E2 = rows[i][j], rows[i][j + 1], rows[i + 1][j + 1], rows[i + 1][j]; u0, u1, v0, v1 = j / 2, (j + 1) / 2, i / segs, (i + 1) / segs; s.face((A, B2, D, E2), m, ((2 * k + u0, v0), (2 * k + u1, v0), (2 * k + u1, v1), (2 * k + u0, v1)), rn, False, sid)
        s._an = old; o = h * .55 + np.array([0, 0, .8]) if out is None else np.asarray(out, float); s.cards.append(dict(f0=f0, f1=len(s.f), out=o / np.linalg.norm(o), group=group, keep=1.0, k=k, size=(W, L))); return c


def bake_cards(plants, look, w, h, groups, ground=None, n_sun=9, n_sky=18, wood=.55, gap=44.0, bumps=1.0, verbose=True):
    """Bakes plants into one cut-out picture. groups: {card group: number of pictures}. ground: mesh (or list) under every plant."""
    n = len(plants); full, info = [], []
    for b in plants: m = b.mesh(); info.append(Q.cards_of(b, m)); full.append(m)
    shift = [np.array([i * gap, 0, 0]) for i in range(n)]; gr = [K._shift(g, o) for g, o in zip(ground if isinstance(ground, list) else [ground] * n, shift) if g is not None] if ground is not None else []
    allm = Mesh.join([K._shift(m, o) for m, o in zip(full, shift)], 'green'); allm.lights = []; sc_ = K.scene_of(allm, gr); aci = np.concatenate(info); part = allm.part; base = np.cumsum([0] + [len(b.cards) for b in plants]); gid = np.where(aci >= 0, aci + base[part], -1); cards = [c for b in plants for c in b.cards]; N = len(cards); cg = np.array([c['group'] for c in cards]); tr = np.nonzero(gid >= 0)[0]; P_, N_, G_, own, W_ = [], [], [], [], []
    for q in ((.62, .19, .19), (.19, .62, .19), (.19, .19, .62)): q = np.array(q); P_.append(np.einsum('ijk,j->ik', allm.V[allm.tri[tr]], q)); a = np.einsum('ijk,j->ik', allm.cn[tr], q); N_.append(a / np.linalg.norm(a, axis=1, keepdims=True)); G_.append(allm.fn[tr]); own.append(gid[tr]); W_.append(np.einsum('ijk,j->ik', allm.uv[tr], q))
    P_, N_, G_, own, W_ = (np.concatenate(a) for a in (P_, N_, G_, own, W_)); G_ = np.where(((G_ * N_).sum(1) < 0)[:, None], -G_, G_); sun, amb, *_ = light(sc_, look, P_, N_, G_, 8, 20, np.full(len(P_), .08), .45, 3); L = look.dir; e = look.sun.mean() / math.pi * np.clip(N_ @ L, 0, 1) * sun; I = np.sqrt((e + amb.mean(1)) * look.exposure); cnt = np.bincount(own, minlength=N).clip(1); av = lambda x: np.bincount(own, x, N) / cnt; mean = av(I); warm = av(e / (e + amb.mean(1) + 1e-3)); d = I - mean[own]; gv = av(d * (W_[:, 1] - .5)); gu = av(d * (W_[:, 0] % 2 - .5)); z = np.array([full[p].V[:, 2].max() for p in range(n)]); sd = mean.std() + 1e-3; F = np.column_stack([mean / sd, warm * 1.5, gv / (gv.std() + 1e-4) * .5, np.abs(gu) / (gu.std() + 1e-4) * .5]); canon = gu < 0; dim = np.zeros(N); hf = np.array([bool(c.get('half')) for c in cards]); canon[hf] = True; F[hf, 3] = gu[hf] / (gu[hf].std() + 1e-4) * .5 if hf.any() else 0      # (halves of boughs have their stem on the left edge: never mirrored)
    for g in np.unique(cg):                                                    # hardly lit strips take the picture of a somewhat brighter one: no black holes between the leaves
        q = cg == g; lo_ = np.median(mean[q]) * (.45 if g in ('big', 'small', 'young', 'under', 'top', 'side', 'twigs', 'hang', 'spire', 'fresh', 'fhang', 'fspire') else .30 if g in ('inner', 'shade', 'core') else .50 if g in ('leaf', 'low', 'fern', 'mat') else .68); dim[q] = np.maximum(0, lo_ - mean[q]); F[q, 0] = np.maximum(mean[q], lo_) / sd
    F = np.column_stack([F, np.zeros(N)]); r = np.random.default_rng(5); rep = np.full(N, -1); del z
    for g in np.unique(cg):                                                    # sort the strips of each group by light
        ids = np.nonzero(cg == g)[0]; k = max(1, min(len(ids), int(groups.get(g, 16)))); X = F[ids]; c = X[r.choice(len(ids), k, False)]
        for _ in range(25):
            a = ((X[:, None] - c[None]) ** 2).sum(2).argmin(1)
            for j in range(k): c[j] = X[a == j].mean(0) if (a == j).any() else X[r.integers(len(ids))]
        D = ((X[:, None] - c[None]) ** 2).sum(2) + (dim[ids] / sd * 40)[:, None]; tk = []
        for j in np.argsort(c[:, 0]): q = D[:, j].copy(); q[tk] = 1e9; tk.append(int(q.argmin()))
        tk = np.array(tk); D = ((X[:, None] - X[tk][None]) ** 2).sum(2) + r.uniform(0, .10, (len(ids), k)); rep[ids] = ids[tk[D.argmin(1)]]; rep[ids[tk]] = ids[tk]
    vis = np.concatenate([K.visibility(m, allround(m)) for m in full]); hard = (gid < 0) & (vis > 0); isrep = np.zeros(N, bool); isrep[np.unique(rep)] = True; km = hard | ((gid >= 0) & isrep[np.maximum(gid, 0)]); bm = object.__new__(Mesh); bm.__dict__.update(allm.__dict__); bm.keep(km); others = object.__new__(Mesh); others.__dict__.update(allm.__dict__); others.keep(~km & (gid >= 0)); others.lights = []; bm.off = np.array(shift)[part[km]]; bm.name = plants[0].name + '_set'; bm.card = gid[km]; size = np.array([c.get('size', (0, 0)) for c in cards], float)
    for i in np.nonzero(size[:, 0] == 0)[0]:                                    # cards of kit_street_green: size from their area and shape
        t = np.nonzero(gid == i)[0]; T = allm.V[allm.tri[t]]; u, v = allm.uv[t][..., 0] % 2, allm.uv[t][..., 1]; b0 = T.reshape(-1, 3)[(v.ravel() < .01)]; wd = np.ptp(b0, 0); wd = float(np.linalg.norm(wd)); size[i] = (wd, allm.area[t].sum() / max(wd, 1e-6)); del u
    wt = np.where(gid[km] >= 0, 1.0, wood * np.array([getattr(x, 'dens', 1.0) for x in bm.mats])[bm.mat]); old = K.visibility, K.unwrap, atlas.islands
    K.visibility = lambda m, *a, **k: np.ones(len(m.tri), np.float32); K.unwrap = lambda m, W, H, vis=None, weight=None, low=1.0, **k: unwrap_cards(m, W, H, size, wt)
    try: d = K.bake(bm, look, w, h, extra=[others, *gr], cull=False, n_sun=n_sun, n_sky=n_sky, local=True, rounded=True, gloss=0, bump=bumps, verbose=verbose)
    finally: K.visibility, K.unwrap, atlas.islands = old
    bg = bm.card; corner = {}
    for t in np.nonzero(bg >= 0)[0]:
        for j in range(3): u, v = d.uv[t, j]; corner[(int(bg[t]), round(float(u % 2), 2), round(float(v), 2))] = d.at[t, j]
    out = []
    for i, (b, m, ci) in enumerate(zip(plants, full, info)):
        q = np.nonzero((d.part == i) & (bg < 0))[0]; c = np.nonzero(ci >= 0)[0]; at = np.zeros((len(c), 3, 2))
        for a, t in enumerate(c):
            g = int(ci[t] + base[i]); p = int(rep[g]); fl = canon[g] != canon[p]
            for j in range(3): u, v = float(m.uv[t, j, 0] % 2), float(m.uv[t, j, 1]); at[a, j] = _corner(corner, p, 1 - u if fl else u, v)
        o = object.__new__(Mesh); o.__dict__.update(d.__dict__); o.V = m.V; o.tri = np.concatenate([d.tri[q] - sum(len(x.V) for x in full[:i]), m.tri[c]]); o.at = np.concatenate([d.at[q], at]); o.uvt = o.at / np.array([w, h]); o.anim = m.anim; o.name = m.name; o.extras = m.extras; o.box = m.V.min(0), m.V.max(0); o.atlas = d.name; o.cut = True
        for x in ('uv', 'poly', 'mat', 'rnd', 'smooth', 'area', 'fn', 'w', 'cn', 'part', 'off', 'isl', 'card'):
            if hasattr(o, x): delattr(o, x)
        out.append(o)
    if verbose: print(f'{d.name}: {int(isrep.sum())} baked strips for {N}; ' + ', '.join(f'{m.name} {len(m.tri)}' for m in out), flush=True)
    return out


def _corner(C_, p, u, v):
    k = (p, round(u, 2), round(v, 2))
    if k in C_: return C_[k]
    h = sorted(x[2] for x in C_ if x[0] == p and x[1] == k[1]); lo = max([x for x in h if x <= v] or h[:1]); hi = min([x for x in h if x >= v] or h[-1:]); t = (v - lo) / (hi - lo) if hi > lo else 0.; C_[k] = C_[(p, k[1], lo)] * (1 - t) + C_[(p, k[1], hi)] * t; return C_[k]


def unwrap_cards(m, w, h, size, wt, margin=2):
    """Layout: strips as whole rectangles (never cut or squeezed), everything else as usual."""
    isl = atlas.islands(m, 48.0); c = m.card; isl = np.where(c >= 0, isl.max() + 1 + c, isl); _, isl = np.unique(isl, return_inverse=True); m.isl = isl; T = m.V[m.tri]; uv = np.zeros((len(m.tri), 3, 2)); rects, parts = [], []; order = np.argsort(isl, kind='stable')
    for ids in np.split(order, np.nonzero(np.diff(isl[order]))[0] + 1):
        k = wt[ids[0]]
        if c[ids[0]] >= 0: W, H = size[c[ids[0]]]; q = np.column_stack([(m.uv[ids].reshape(-1, 3 - 1)[:, 0] % 2) * W, m.uv[ids].reshape(-1, 2)[:, 1] * H]) * k; e = np.array([W, H]) * k; r = q
        else:
            nn = (m.fn[ids] * m.area[ids][:, None]).sum(0); nn /= np.linalg.norm(nn) + 1e-20; t = np.cross((0, 0, 1.), nn) if abs(nn[2]) < .9 else np.array((1., 0, 0)); t = t - nn * (t @ nn); t /= np.linalg.norm(t); b = np.cross(nn, t); p = T[ids].reshape(-1, 3); q = np.stack([p @ t, p @ b], 1) * k; best = None
            for a in np.radians(np.arange(0, 90, 10)):
                x, y = math.cos(a), math.sin(a); r = q @ np.array([[x, -y], [y, x]]); e = np.ptp(r, 0)
                if best is None or e.prod() < best[0]: best = (e.prod(), r - r.min(0), e)
            _, r, e = best; e = e.copy()
        rects.append(e); parts.append((ids, r))
    rects = np.array(rects); lo, hi, good = .5, 600., None
    for _ in range(13):
        s = math.sqrt(lo * hi) if good is None else (lo + hi) / 2; pos = atlas.pack(np.maximum(rects * s, 1.) + 2 * margin, w, h)
        if pos is None: hi = s
        else: lo, good = s, (s, pos)
    s, pos = good
    for (ids, r), (x, y, rot), e in zip(parts, pos, rects):
        q = r * s; q = np.stack([e[1] * s - q[:, 1], q[:, 0]], 1) if rot else q; uv[ids] = (q + (x + margin, y + margin)).reshape(-1, 3, 2)
    m.at = uv; m.dens = s; m.size = (w, h); return s


# ==================================================================================================== trees
def trunk(b, H, r0, bk, z1=None, lean=(0, 0), seed=0, flare=.12, n=9):
    """Fir trunk with root flare → function that gives the axis at height z."""
    q = np.random.default_rng(seed); ph = q.uniform(0, 6.28, 3); ax = lambda z: np.array([lean[0] * z / H + .05 * math.sin(z * .55 + ph[0]) * min(1, z / 2), lean[1] * z / H + .05 * math.sin(z * .47 + ph[1]) * min(1, z / 2)]); rad = lambda z: r0 * max(.06, 1 - z / H) ** .85; rows = []; z1 = z1 or H * .985
    for z, k in ((-.55, 1.9), (-.12, 1.55), (.10, 1.22), (.42, 1.06), (1.1, 1.0), *((v, 1.0) for v in np.linspace(2.2, z1, 5))):
        R = rad(max(0, z)) * k; f = flare * max(0, k - 1.0) * 2.2; rows.append([(ax(max(0, z))[0] + (R + f * r0 * math.cos(4 * TAU * i / n + ph[2])) * math.cos(TAU * i / n), ax(max(0, z))[1] + (R + f * r0 * math.cos(4 * TAU * i / n + ph[2])) * math.sin(TAU * i / n), z) for i in range(n)])
    skin(b, rows, bk, True); return ax, rad


def stub(b, ax, rad, z, yaw, L, m, up=.1, n=4):
    a = math.radians(yaw); d = np.array([math.cos(a), math.sin(a)]); p = np.array([*(ax(z) + d * rad(z) * .6), z]); e = p + np.array([d[0] * L, d[1] * L, up * L]); limb(b, [p, (p + e) / 2 + (0, 0, -.06 * L), e], .028 + .012 * L, .008, m, n, 2)


def fir(name, seed, H, R, foot=1.5, pic=None, small=None, droop=1.0, dense=1.0, slim=1.0, r0=None, gap0=.62, fresh=1.0):
    """Fir of height H with a skirt radius R; foot: bare trunk below the first boughs."""
    b = Green(name, seed); r = b.r; bk = bark_fir(); big, sm = pics_fir(); r0 = r0 or .016 * H + .02; ax, rad = trunk(b, H, r0, bk, seed=seed, lean=(r.normal(0, .10), r.normal(0, .10))); wd = deadwood('deadtwig', '#8b7c6a', '#5a4c40'); dk = deepneedles(); wind = lambda p: .02 + .22 * (max(0., p[2]) / H) ** 1.6 + .05 * min(1., math.hypot(p[0], p[1]) / max(.6, R))
    prof = lambda z: R * (max(0., (H - z) / (H - foot)) ** (.74 * slim)) * min(1.0, .72 + .28 * (z - foot) / 1.6)
    k = 7; zs = np.linspace(foot + .35, H * .86, 6); cr = lambda i: (.18, .36, .33, .28, .20, .06)[i]; rows = [[(ax(z)[0] + prof(z) * cr(i) * (1 + .22 * math.sin(j * 2.4 + i * 1.7)) * math.cos(TAU * j / k), ax(z)[1] + prof(z) * cr(i) * (1 + .22 * math.sin(j * 2.4 + i * 1.7)) * math.sin(TAU * j / k), z - (.18 * (j % 2))) for j in range(k)] for i, z in enumerate(zs)]; skin(b, rows, dk, True)
    for i in range(5): stub(b, ax, rad, r.uniform(.8, foot + .5), r.uniform(0, 360), r.uniform(.25, .9), wd, r.uniform(-.25, .1))
    z = foot; yaw = r.uniform(0, 360)
    while z < H - .75:
        f = (z - foot) / (H - foot); Rz = prof(z); g = gap0 * (1 - .46 * f) / dense * r.uniform(.85, 1.15); m = max(4, int(round((TAU * Rz * .72) / max(.55, Rz * .56)))) if Rz > .7 else 5; m = min(m, 8)
        for i in range(m):
            L = Rz * r.uniform(.74, 1.16) * 1.04; y = yaw + 360 * (i + r.uniform(-.22, .22)) / m; zz = z + r.uniform(-.5, .5) * g; W = np.clip(L * .76, .5, 1.75); e0 = np.interp(f, (0, .5, 1), (-16, -8, 18)) * droop + r.normal(0, 5); e1 = np.interp(f, (0, .5, 1), (-46, -42, -26)) * droop + r.normal(0, 6); e2 = np.interp(f, (0, .5, 1), (-16, -26, -14)) + r.normal(0, 8); a = math.radians(y); p = np.array([*(ax(zz) + np.array([math.cos(a), math.sin(a)]) * rad(zz) * .4), zz]); o = np.array([math.cos(a) * .85, math.sin(a) * .85, .62])
            if L > 1.15: b.strip(p, y, L * 1.06, W, big, 'big', (e0, e1, e2), 30, 3 if L > 1.7 else 2, o, wind, r.normal(0, 7))
            else: b.strip(p, y, L * 1.16, max(.46, L * .84), sm, 'small', (e0, e1, e2), 30, 2, o, wind, r.normal(0, 8))
        z += g; yaw += 47 + r.uniform(-14, 14)
    for q, n, L, el in ((H - .72, 5, .52, 22), (H - .46, 5, .36, 32), (H - .24, 4, .26, 46)):                   # leader
        for i in range(n): b.strip((*ax(q), q), yaw + 360 * i / n + 31 * q, L, L * .62, sm, 'small', (el, el - 10, el), 20, 2, (math.cos(math.radians(yaw + 360 * i / n)), math.sin(math.radians(yaw + 360 * i / n)), .5), wind)
    b.strip((*ax(H - .35), H - .35), 200, .42, .22, sm, 'small', (84, 86, 88), 10, 2, (-.5, -.6, .5), wind); b.strip((*ax(H - .35), H - .35), 300, .42, .22, sm, 'small', (84, 86, 88), 10, 2, (-.5, -.6, .5), wind); b.extras = dict(kind='tree', trunk=round(r0, 2)); return b


_pics = {}
def pics_fir():
    if 'fir' not in _pics: _pics['fir'] = (Q.twigs('bough_big', [bough(700 + i) for i in range(6)], soft=.45, rough=.75, spec=.1), Q.twigs('bough_small', [bough(720 + i, 1.0, .74, 330, FIR, .085, True, .09) for i in range(5)], soft=.5, rough=.75, spec=.1))
    return _pics['fir']


def fir_a(): return fir('fir_a', 11, 15.2, 2.75, 1.7)
def fir_b(): return fir('fir_b', 23, 17.0, 2.25, 2.3, droop=1.25, slim=1.12, gap0=.66)
def fir_c(): return fir('fir_c', 37, 12.4, 2.9, 1.0, gap0=.58)
def fir_d(): return fir('fir_d', 41, 9.4, 1.95, .75, gap0=.50, droop=.8)


def young(name, seed, H, R, gap):
    b = Green(name, seed); r = b.r; big, sm = pics_fir(); bk = bark_fir(); wind = lambda p: .03 + .25 * (max(0., p[2]) / H) ** 1.5; b.tube([(0, 0, -.2), (.01, 0, H * .4), (0, .01, H - .30)], [.045 * H / 2, .03 * H / 2, .010], bk, 5); z = .14; yaw = 0
    while z < H - .28:
        f = z / H; Rz = R * (1 - f) ** .8 + .05; m = 7 if Rz > .4 else 5
        for i in range(m): L = Rz * r.uniform(.85, 1.15); y = yaw + 360 * (i + r.uniform(-.2, .2)) / m; a = math.radians(y); b.strip((0, 0, z + r.uniform(-.04, .04)), y, L * 1.05, max(.24, L * .72), sm, 'young', (np.interp(f, (0, 1), (6, 34)), np.interp(f, (0, 1), (-16, 14)), np.interp(f, (0, 1), (-2, 20))), 24, 2, (math.cos(a) * .8, math.sin(a) * .8, .65), wind, r.normal(0, 7))
        z += gap * (1 - .35 * f); yaw += 41
    for y in (190, 310, 70): b.strip((0, 0, H - .34), y, .36, .20, sm, 'young', (70, 80, 88), 10, 2, (-.4, -.5, .6), wind)
    k = min(1.0, H / 2.2)                                                        # the top: no bare pole but two last whorls of short shoots that reach up, and a leader that is green all round
    for z, m, L, el in ((H - .44 * k, 6, .36 * k, (30, 38, 52)), (H - .27 * k, 5, .25 * k, (42, 52, 66))):
        for i in range(m): y = yaw + 360 * (i + r.uniform(-.15, .15)) / m; a = math.radians(y); b.strip((0, 0, z + r.uniform(-.02, .02)), y, L * r.uniform(.9, 1.1), L * .72, sm, 'young', el, 20, 2, (math.cos(a) * .7, math.sin(a) * .7, .75), wind, r.normal(0, 6))
        yaw += 33
    for y in (25, 115, 205, 295): a = math.radians(y); b.strip((0, 0, H - .42 * k), y, .46 * k, .17 * k, sm, 'young', (86, 88, 89), 6, 2, (math.cos(a) * .7, math.sin(a) * .7, .7), wind)
    b.extras = dict(kind='tree'); return b


def fir_young_a(): return young('fir_young_a', 51, 2.9, 1.10, .26)
def fir_young_b(): return young('fir_young_b', 52, 1.4, .68, .19)


def beech():
    """Beech, 10.5 m, light green against the dark firs."""
    b = Green('beech', 61); r = b.r; bk = Q.bark('bark_beech', '#b3ab9c', '#7f776a', 0., spots=.6); tw = Q.twigs('twig_beech', [twig_beech(610 + i) for i in range(5)], soft=.6, rough=.6, spec=.15); dk = Q.deep('beech_deep', '#33561f', '#6c9438', .20); H = 10.5; ax, rad = trunk(b, H * .8, .21, bk, 5.8, seed=5); top = np.array([*ax(4.2), 4.2])
    for e in ((-1.9, -.5, 5.2), (1.8, -.3, 5.6), (-.6, 1.6, 5.8), (.4, -1.7, 5.4), (-.9, -.3, 8.2), (.9, .3, 8.0)): e = np.array(e); p = np.array([*ax(e[2] * .55), e[2] * .55]); limb(b, [p, p + (e - p) * .4 + (0, 0, -.12), e], .085, .02, bk, 5, 3)
    lobes = [((-1.75, -.3, 5.0), (1.45, 1.35, 1.10)), ((1.7, .1, 5.3), (1.45, 1.35, 1.15)), ((0, -1.5, 5.3), (1.5, 1.2, 1.15)), ((0, 1.5, 5.6), (1.5, 1.3, 1.2)), ((-1.0, .1, 6.9), (1.5, 1.4, 1.2)), ((1.0, -.1, 7.3), (1.45, 1.4, 1.2)), ((0, 0, 8.7), (1.35, 1.3, 1.15)), ((-2.3, .6, 4.1), (.9, .9, .6)), ((2.2, -.6, 4.3), (.9, .9, .6)), ((.2, -.1, 9.6), (.8, .8, .75))]
    for i, (c, q) in enumerate(lobes[:7]): b.blob(*c, q[0] * .66, q[1] * .66, q[2] * .62, dk, i + 3, .28, 7, 4)
    wind = lambda p: .06 + .22 * max(0., p[2] - 2.5) / 8; crown(b, lobes, 380, tw, 'beech', 1.15, 1.15, (0, 0, 5.6), wind, flat=.62, low=-.75, bend=.25); b.extras = dict(kind='tree', trunk=.21); return b


def snag():
    """Dead fir trunk, silver grey, broken off at 6.4 m."""
    b = Green('snag', 71); r = b.r; m = deadwood(); H = 6.4; bk = bark_fir(); ax, rad = trunk(b, 13, .23, m, 5.6, lean=(.35, .1), seed=8); z = 5.6; n = 9; P = [np.array([ax(z)[0] + rad(z) * math.cos(TAU * i / n), ax(z)[1] + rad(z) * math.sin(TAU * i / n), z]) for i in range(n)]; hs = [.75, .35, .12, .22, .5, .9, .42, .2, .55]
    for i in range(n): j = (i + 1) % n; q = (P[i] + P[j]) / 2 * (1, 1, 1) + (0, 0, hs[i]); c = np.array([*ax(z), z]); q2 = q + (c - q) * (.45, .45, 0) - (0, 0, .1); b.face((P[i], P[j], q), m, ((0, 0), (1, 0), (.5, 1))); b.face((P[j], P[i], q2 - (0, 0, .25)), m); b.face((P[j], q2, q), m); b.face((q, q2, P[i]), m)
    for i in range(15): z = r.uniform(1.6, 5.4); stub(b, ax, rad, z, r.uniform(0, 360), r.uniform(.3, 1.35), m, r.uniform(-.35, .15), 4)
    b.extras = dict(kind='tree', trunk=.23); return b


TREES = dict(fir_a=fir_a, fir_b=fir_b, fir_c=fir_c, fir_d=fir_d, fir_young_a=fir_young_a, fir_young_b=fir_young_b)
LEAVES = dict(beech=beech, snag=snag)
G_TREES = dict(big=34, small=20, young=14, beech=26)


# ==================================================================================================== undergrowth
def spot(r, R): a, q = r.uniform(0, TAU), R * math.sqrt(r.random()); return q * math.cos(a), q * math.sin(a)


def tufts(b, m, group, n, R, w, h, wind, lean=.45, pics=None):
    """Tufts in a round patch; each leans away from the middle, so that they also cover the ground when seen from above."""
    r = b.r
    for i in range(n): x, y = spot(r, R); a = r.uniform(0, TAU); k = r.uniform(.8, 1.18) * (1 - .25 * math.hypot(x, y) / R); d = np.array([x / R * .55 + math.cos(a) * lean * .6, y / R * .55 + math.sin(a) * lean * .6, 1.0]); f = np.array([math.cos(a + 1.57), math.sin(a + 1.57), .35]); b.card((x, y, -.03), d, f, w * k, h * k, m, group, out=(d[0] * .5, d[1] * .5, 1.0), bend=.16, wind=wind, pic=None if pics is None else int(pics[r.integers(len(pics))]))


W_ = lambda k: (lambda p: k * max(0., p[2]) ** 1.2)


def fern_patch():
    b = Green('fern_patch', 81); r = b.r; m = Q.twigs('frond', [frond(810 + i) for i in range(5)], soft=.6, rough=.65, spec=.15)
    for x, y, s in ((0, 0, 1.1), (.62, .28, .92), (-.55, .34, .95), (.25, -.55, .85), (-.48, -.42, .78)):
        n = 8; y0 = r.uniform(0, 360)
        for i in range(n): L = .95 * s * r.uniform(.82, 1.08); y_ = y0 + 360 * (i + r.uniform(-.2, .2)) / n; e = r.uniform(48, 68); b.strip((x, y, -.02), y_, L, L * .42, m, 'fern', (e, 14, -30), 16, 3, (math.cos(math.radians(y_)) * .5, math.sin(math.radians(y_)) * .5, 1.), W_(.5))
    b.extras = dict(kind='plant'); return b


def grass_patch_a(): b = Green('grass_patch_a', 82); m = Q.twigs('tuft', [tuft(820 + i) for i in range(5)], soft=.65, rough=.7, spec=.1); tufts(b, m, 'grass', 72, .85, .62, .46, W_(.9)); b.extras = dict(kind='plant'); return b
def grass_patch_b(): b = Green('grass_patch_b', 83); m = Q.twigs('tuft', [tuft(820 + i) for i in range(5)], soft=.65, rough=.7, spec=.1); tufts(b, m, 'grass', 40, .55, .50, .32, W_(1.2), .6); b.extras = dict(kind='plant'); return b


def flowers(name, seed, spec, group):
    b = Green(name, seed); m = Q.twigs(name, [tuft(seed * 10 + i, .56, .46, 360, 42, spec, 0, .74) for i in range(4)], soft=.6, rough=.7, spec=.1); tufts(b, m, group, 52, .75, .56, .46, W_(.9), .4); b.extras = dict(kind='plant'); return b


def flowers_yellow(): return flowers('flowers_yellow', 84, ('butter', ('#f2c41c', '#f8d83a'), 13), 'fy')
def flowers_white(): return flowers('flowers_white', 85, ('daisy', ('#f6f3ea', '#fffdf6'), 11), 'fw')
def flowers_purple(): return flowers('flowers_purple', 86, ('bell', ('#8a5fc4', '#a57ad8', '#7448ae'), 9), 'fp')


def shrub(name, seed, m, group, w, lobes, count, dk, h0):
    b = Green(name, seed); [b.blob(*c, q[0] * .50, q[1] * .50, q[2] * .48, dk, i, .3, 7, 4) for i, (c, q) in enumerate(lobes)]; crown(b, lobes, count, m, group, w, w, (0, 0, h0), W_(.18), flat=.45, low=-.45, hang=-.25, bend=.18, spread=.6); b.extras = dict(kind='plant'); return b


def shrub_a(): return shrub('shrub_a', 87, Q.twigs('hazel', [twig_small(870 + i, ('#4a7230', '#8bae4e'), .085, None, None, .56) for i in range(4)], soft=.55, rough=.6, spec=.15), 'sa', .56, [((0, 0, .62), (.62, .60, .55)), ((.52, .15, .45), (.45, .45, .40)), ((-.50, -.08, .48), (.48, .45, .42)), ((.05, -.45, .42), (.45, .40, .38))], 80, Q.deep('hazel_deep', '#2f4f1e', '#5f8436', .12), .4)


def shrub_b():
    """Dwarf juniper: a low cushion of blue-green needles, its lowest boughs lie on the ground all around."""
    b = Green('shrub_b', 88); r = b.r; m = Q.twigs('juniper', [bough(880 + i, .62, .44, 300, JUNIPER, .055, True, .05, .5) for i in range(4)], soft=.4, rough=.8, spec=.08); lobes = ((0, 0, .54, .26, 15), (.56, .20, .38, .20, 12), (-.52, -.16, .40, .21, 12))
    for x, y, q, h, n in lobes:                          # (no dark core: between the boughs one sees the grass)
        y0 = r.uniform(0, 360)
        for k in range(n): a = y0 + 360 * (k + r.uniform(-.25, .25)) / n; c, s_ = math.cos(math.radians(a)), math.sin(math.radians(a)); L = q * r.uniform(.86, 1.12); b.strip((x + c * q * .30, y + s_ * q * .30, h * r.uniform(.42, .62)), a, L, max(.30, L * .78), m, 'jun', (12, -22, -10), 12, 2, (c * .7, s_ * .7, 1.), W_(.08), r.normal(0, 10))
        for k in range(n + 1): a = y0 + 360 * (k + .5 + r.uniform(-.3, .3)) / (n + 1); c, s_ = math.cos(math.radians(a)), math.sin(math.radians(a)); u = r.uniform(.02, .20); L = q * r.uniform(.72, .98); b.strip((x + c * q * u, y + s_ * q * u, h * .80), a, L, max(.28, L * .80), m, 'jun', (38, 14, 20), 14, 2, (c * .5, s_ * .5, 1.), W_(.12), r.normal(0, 14))
    b.extras = dict(kind='plant'); return b


def blueberry():
    b = Green('blueberry', 89); r = b.r; m = Q.twigs('bilberry', [twig_small(890 + i, ('#4d7730', '#84a648'), .036, ('#2f3a68', '#56629a'), ('#a6b84a', '#c9803c'), .34) for i in range(4)], soft=.55, rough=.6, spec=.15); dk = Q.deep('bil_deep', '#33521f', '#61803a', .06); [b.blob(x, y, .03, q, q, .16, dk, i, .3, 7, 3) for i, (x, y, q) in enumerate(((0, 0, .55), (.5, .2, .38), (-.45, .15, .4), (.05, -.45, .36)))]
    for i in range(74): x, y = spot(r, .78); a = r.uniform(0, TAU); k = r.uniform(.8, 1.15); q = math.hypot(x, y) / .78; b.card((x, y, .10 * (1 - q)), (x * .7 + math.cos(a) * .5, y * .7 + math.sin(a) * .5, .9), (math.cos(a + 1.5), math.sin(a + 1.5), .6), .34 * k, .34 * k, m, 'bil', out=(x * .6, y * .6, 1.), bend=.15, wind=W_(.3))
    b.extras = dict(kind='plant'); return b


def moss_stones():
    from kit_uludag_rocks import granite, rockform
    b = Green('moss_stones', 90); r = b.r; m = granite('mossrock', moss=.95, seed=3)
    for i, (x, y, q, h) in enumerate(((0, 0, .46, .34), (.62, .18, .30, .22), (-.52, .26, .34, .24), (.28, -.42, .24, .17), (-.40, -.38, .20, .15), (.86, -.22, .15, .10))): rockform(b, x, y, h * .35, q, q * .86, h, m, 900 + i, 1, 9, .14)
    gm = Q.twigs('tuft', [tuft(820 + i) for i in range(5)], soft=.65, rough=.7, spec=.1); fm = Q.twigs('frond', [frond(810 + i) for i in range(5)], soft=.6, rough=.65, spec=.15)
    for x, y in ((.36, .12), (-.22, .30), (-.10, -.36), (.60, -.18), (-.72, .02), (.05, .42)): b.card((x, y, -.02), (x * .5, y * .5, 1), (-.4, -1, .3), .42, .30, gm, 'grass', out=(x, y, 1.), bend=.14, wind=W_(.9)); b.card((x, y, -.02), (x * .5, y * .5, 1), (1, -.4, .3), .38, .28, gm, 'grass', out=(x, y, 1.), bend=.14, wind=W_(.9))
    for i in range(6): y_ = 60 * i + 20; b.strip((-.30, -.12, 0), y_, .55, .24, fm, 'fern', (60, 18, -26), 16, 3, (0, 0, 1.), W_(.5))
    b.extras = dict(kind='rock'); return b


UNDER = dict(fern_patch=fern_patch, grass_patch_a=grass_patch_a, grass_patch_b=grass_patch_b, flowers_yellow=flowers_yellow, flowers_white=flowers_white, flowers_purple=flowers_purple, shrub_a=shrub_a, shrub_b=shrub_b, blueberry=blueberry, moss_stones=moss_stones)
G_UNDER = dict(fern=12, grass=12, fy=7, fw=7, fp=7, sa=9, jun=9, bil=9)
