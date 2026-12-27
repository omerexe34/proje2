"""Trees of the mountain kit (uludag): firs, young firs, beech, dead trunk.

A branch of a spruce is two pictures that cross in its stem: the spray as seen from above, and the curtain of twigs that hangs from it as seen from the side. Needles stand apart and twigs have
air between them, so every edge is a fringe; both droop and their tips hang. Steep sprays lie close around the trunk (no bare pole), and the top is a picture of a whole spire, three times across."""
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
import kit_street_green as Q
from kit_street_green import Spray, crown, limb
from kit_street_parts import C, Mat, mix, sc, skin, step
from noise import cells

TAU = 2 * math.pi
rgb = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)


# ==================================================================================================== painting half boughs
class Half:
    """Picture of one half of a bough. Metres; the stem lies on the left edge (x = 0) and grows upwards. Twigs are laid on top of each other in layers, every layer shades the one below."""
    SS = 3

    def __init__(s, w, h, px, seed):
        s.W, s.H = w, h; s.k = px * s.SS; s.n = int(round(w * px)) * s.SS, int(round(h * px)) * s.SS; s.r = np.random.default_rng(seed); s.c = np.zeros((s.n[1], s.n[0], 3), np.float32); s.a = np.zeros((s.n[1], s.n[0]), np.float32); s.h = s.a.copy(); s.new()

    def new(s): s.ic, s.ia, s.ih = Image.new('RGB', s.n), Image.new('L', s.n, 0), Image.new('L', s.n, 0); s.dc, s.da, s.dh = (ImageDraw.Draw(i) for i in (s.ic, s.ia, s.ih)); s.any = False

    def line(s, a, b, w, c, z):
        q = [(a[0] * s.k, (s.H - a[1]) * s.k), (b[0] * s.k, (s.H - b[1]) * s.k)]; w = max(1, int(round(w * s.k))); c = tuple(int(v) for v in np.clip(c, 0, 255)); s.dc.line(q, fill=c, width=w); s.da.line(q, fill=255, width=w); s.dh.line(q, fill=int(z), width=w); s.any = True

    def lay(s, shade=.62, soft=.011):
        """The layer painted so far is put on top of the picture."""
        if not s.any: return
        a = np.asarray(s.ia, np.float32) / 255; b = nd.gaussian_filter(a, soft * s.k); s.c *= (1 - shade * np.clip(b * 1.5, 0, 1) * (1 - a))[..., None]; m = a > .5; s.c[m] = np.asarray(s.ic, np.float32)[m]; s.h[m] = np.asarray(s.ih, np.float32)[m] / 255; s.a = np.maximum(s.a, a); s.new()

    def done(s, relief=.05, gain=1.1):
        s.lay(); a = s.a; c = Q.C(np.clip(s.c, 0, 255) / 255); iy, ix = nd.distance_transform_edt(a < .5, return_distances=False, return_indices=True); c, h = c[iy, ix], s.h[iy, ix]; f = lambda q: q.reshape(s.n[1] // s.SS, s.SS, s.n[0] // s.SS, s.SS, *q.shape[2:]).mean((1, 3)); wa = f(a); cc = f(c * a[..., None]) / np.maximum(wa, 1e-6)[..., None]; cc = np.where(wa[..., None] > .02, cc, f(c)); return np.dstack([cc, np.clip(wa * gain, 0, 1), nd.gaussian_filter(f(h), .8) * relief]).astype(np.float32)


def walk(r, p, ang, L, turn, n, wob=2.0):
    """Points of a twig from p towards ang (degrees clockwise from up); it turns by `turn` degrees."""
    a = math.radians(ang); o = [np.array(p, float)]
    for i in range(n): o.append(o[-1] + L / n * np.array([math.sin(a), math.cos(a)])); a += math.radians(turn / n + r.normal(0, wob))
    return np.array(o)


def brush(p, P, br, pal, z, young=.05, nl=None, dens=1.0, thick=.004, both=True):
    """One shoot: needles like a comb on both sides, shorter ones lie forward on top and catch the light; the last centimetres are this year's light green."""
    r = p.r; d = np.diff(P, axis=0); l = np.linalg.norm(d, axis=1); L = l.sum(); s = np.concatenate([[0], np.cumsum(l)]); d = d / l[:, None]; nl = nl or pal['nl']; dk, lt, nw = ([rgb(c) for c in pal[k]] for k in ('dark', 'lit', 'new')); tone = r.random(); base = dk[0] + (dk[1] - dk[0]) * tone; lit = lt[0] + (lt[1] - lt[0]) * tone; fr = nw[0] + (nw[1] - nw[0]) * r.random(); wood = rgb(pal['wood'])
    for i in range(len(d)): p.line(P[i], P[i + 1], thick * (1 - .5 * s[i] / L), wood * br * .8, z)
    at = lambda t: (np.array([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]), d[min(len(d) - 1, max(0, int(np.searchsorted(s, t)) - 1))])
    n = max(3, int(L / .0030 * dens))
    for i in range(n):                                                             # the comb
        t = (i + r.random()) / n * L; e = L - t; q, u = at(t); g = max(0., 1 - e / young) ** .6 if young else 0.; cl = math.exp(-e / .02)
        for sg in ((-1, 1) if both else (1,)):
            a = math.radians(sg * r.uniform(48, 68) * (1 - .55 * cl)); v = np.array([u[0] * math.cos(a) + u[1] * math.sin(a), -u[0] * math.sin(a) + u[1] * math.cos(a)]); m = nl * r.uniform(.82, 1.12) * (1 - .25 * cl); c = base * (1 - g) + fr * g * .92; b = br * r.uniform(.82, 1.16) * (1.10 if sg * (u[1] + .2) > 0 else .92); h = q + v * m * .45; p.line(q, h, .0028, c * b * .80, z); p.line(h, q + v * m, .0024, (c * .45 + (fr if g > .4 else lit) * .55) * b * 1.10, z + 8)
    for i in range(int(n * .62)):                                                  # on top
        t = (i + r.random()) / (n * .62) * L; e = L - t; q, u = at(t); g = max(0., 1 - e / young) ** .6 if young else 0.; a = math.radians(r.normal(0, 17)); v = np.array([u[0] * math.cos(a) + u[1] * math.sin(a), -u[0] * math.sin(a) + u[1] * math.cos(a)]); p.line(q, q + v * nl * r.uniform(.5, .75), .0026, (lit * (1 - g) + fr * g) * br * r.uniform(.92, 1.22), z + 26)


FIR = dict(dark=('#26533a', '#36703f'), lit=('#4f8b45', '#74b056'), new=('#97c25a', '#b6d56e'), wood='#7a634d')


def twig(p, P, br, pal, z, nl=.030, gap=.0085, w=.0044, young=.03, top=.55, back=1.0):
    """A shoot with its needles. They stand apart and differ in length: the edge is a fringe, never a line."""
    r = p.r; d = np.diff(P, axis=0); l = np.linalg.norm(d, axis=1); L = l.sum(); s = np.concatenate([[0], np.cumsum(l)]); d = d / np.maximum(l, 1e-6)[:, None]; dk, lt, nw = ([rgb(c) for c in pal[k]] for k in ('dark', 'lit', 'new')); tone = r.random(); base, lit, fr = dk[0] + (dk[1] - dk[0]) * tone, lt[0] + (lt[1] - lt[0]) * tone, nw[0] + (nw[1] - nw[0]) * r.random(); wood = rgb(pal['wood'])
    for i in range(len(d)): p.line(P[i], P[i + 1], .0055 * (1 - .4 * s[i] / L), wood * br * .75, z)
    at = lambda t: (np.array([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]), d[min(len(d) - 1, max(0, int(np.searchsorted(s, t)) - 1))]); turn = lambda u, a: np.array([u[0] * math.cos(a) + u[1] * math.sin(a), -u[0] * math.sin(a) + u[1] * math.cos(a)]); n = max(4, int(L / gap))
    for i in range(n):
        t = (i + r.random()) / n * L; e = L - t; q, u = at(t); g = max(0., 1 - e / young) ** .7 if young else 0.; cl = math.exp(-e / .02)
        for sg in (-1, 1):
            if r.random() < .10: continue
            a = math.radians(sg * r.uniform(40, 66) * (1 - .55 * cl)); v = turn(u, a); m = nl * (r.uniform(.62, 1.16) if r.random() < .8 else r.uniform(.35, .6)) * (1 - .15 * cl); c = base * (1 - g) + fr * g * .9; k = br * r.uniform(.78, 1.16) * (1.10 if sg * u[1] - u[0] * .3 > 0 else .90); h = q + v * m * .5; p.line(q, h, w, c * k * .78, z); p.line(h, h + turn(v, -a * .22) * m * .5, w * .82, (c * .42 + (fr if g > .45 else lit) * .58) * k * 1.08, z + 8)
    for i in range(int(n * top)):
        t = (i + r.random()) / (n * top) * L; e = L - t; q, u = at(t); g = max(0., 1 - e / young) ** .7 if young else 0.; p.line(q, q + turn(u, math.radians(r.normal(0, 22))) * nl * r.uniform(.45, .8), w * .85, (lit * (1 - g) + fr * g) * br * r.uniform(.86, 1.18), z + 24)


def feather(p, q, ang, ln, turn_, b, pal, z, sub, ls, nl, young=.03, n=6, skip=.10, ok=None):
    """Twig with short side shoots left and right, like a feather with gaps."""
    r = p.r; P = walk(r, q, ang, ln, turn_, n, 2.6)
    if ok is not None:
        while not ok(P) and ln > .05: ln *= .92; P = walk(r, q, ang, ln, turn_, n, 1.2)
        if not ok(P): return
    s = np.linspace(0, 1, len(P)); m = max(2, int(ln / sub))
    for j in range(m):
        f = (j + .75) / (m + .35); at = np.array([np.interp(f, s, P[:, 0]), np.interp(f, s, P[:, 1])]); g = np.interp(f + .02, s, P[:, 0]) - np.interp(f - .02, s, P[:, 0]), np.interp(f + .02, s, P[:, 1]) - np.interp(f - .02, s, P[:, 1]); h = math.degrees(math.atan2(*g)); l2 = min(ls, ln * .42) * (1.10 - .72 * f) * r.uniform(.70, 1.2) + .008
        for sg in (-1, 1):
            if r.random() < skip: continue
            G_ = walk(r, at, h + sg * r.uniform(38, 58), l2, -sg * r.uniform(6, 24), 3, 2.0)
            if ok is None or ok(G_): twig(p, G_, b * r.uniform(.80, 1.02), pal, z, nl * .86, young=min(young, l2 * .5))
    twig(p, P, b * 1.04, pal, z + 14, nl, young=young)


def spray(seed, L=1.9, W=.92, px=300, pal=FIR, gap=.118, sub=.050, ls=.062, nl=.028, young=.034, wide=.30, below=.55, base=.62):
    """Bough of a spruce from above: stem in the middle, twigs like feathers on both sides, air between them."""
    p = Half(W, L, px, seed); r = p.r; mid = W / 2; ok = lambda P: P[:, 0].min() > .006 and P[:, 0].max() < W - .006 and P[:, 1].max() < L - .005 and P[:, 1].min() > .003; env = lambda t: (base + (1 - base) * min(1., t / wide) ** .8) * max(0., 1 - max(0., t - wide) / (1.02 - wide)) ** .72; T = []
    for sg in (-1, 1):
        t = .012 + r.random() * .035
        while t < .95:
            a = (64 - 26 * t) * r.uniform(.86, 1.14); ln = (W / 2 - .012) * env(t) * (r.uniform(.58, .86) if r.random() < .3 else r.uniform(.86, 1.12)) / math.sin(math.radians(a - 6)); y = t * L
            if ln > .045 and r.random() > .05: T.append((1 + int(r.random() * 2.3), y, sg * a, ln))
            if r.random() < below: T.append((0, y + r.uniform(.3, .7) * gap, sg * a * r.uniform(.85, 1.1), ln * r.uniform(.40, .62)))
            t += gap / L * r.uniform(.78, 1.24)
    for lay in range(4):
        S_ = [q for q in T if q[0] == lay]; r.shuffle(S_)
        for part in (S_[::2], S_[1::2]):
            for _, y, a, ln in part: feather(p, (mid, y), a, ln, -math.copysign(r.uniform(6, 26), a), (.44, .76, .90, 1.0)[lay] * r.uniform(.86, 1.10), pal, (30, 90, 140, 180)[lay], sub, ls, nl, young, ok=ok)
            p.lay(.60 if lay else .4)
    twig(p, walk(r, (mid, 0.004), 0, L - .012, r.uniform(-3, 3), 9, .7), .95, pal, 205, nl, young=young * 1.3, top=.9); p.lay(.55); return p.done(.05, 1.12)


def curtain(seed, L=1.9, W=.68, px=300, pal=FIR, gap=.066, sub=.048, ls=.036, nl=.026, young=.034, wide=.34, base=.50, stem_=.15):
    """The same bough from the side: twigs hang from the stem (which runs along x = stem_ · W, length upwards), short shoots stand on it. Its lower edge is a long fringe."""
    p = Half(W, L, px, seed); r = p.r; x0 = W * stem_; ok = lambda P: P[:, 0].min() > .005 and P[:, 0].max() < W - .006 and P[:, 1].max() < L - .005 and P[:, 1].min() > .003; env = lambda t: (base + (1 - base) * min(1., t / wide) ** .8) * max(0., 1 - max(0., t - wide) / (1.04 - wide)) ** .80; T = []; t = .004
    while t < .955:
        ln = (W - x0 - .012) * env(t) * (r.uniform(.42, .72) if r.random() < .36 else r.uniform(.78, 1.08)); T.append((1 + int(r.random() * 2.2), t * L, ln)); t += gap / L * r.uniform(.72, 1.30)
        if r.random() < .75: T.append((0, (t + r.uniform(-.4, .4) * gap / L) * L, ln * r.uniform(.42, .70)))
    for lay in range(4):
        S_ = [q for q in T if q[0] == lay and .003 < q[1] < L - .03]; r.shuffle(S_)
        for part in (S_[::2], S_[1::2]):
            for _, y, ln in part:                                                  # (90 degrees: straight down)
                a = r.uniform(38, 58); feather(p, (x0, y), a, ln * 1.08, r.uniform(24, 50), (.42, .74, .90, 1.0)[lay] * r.uniform(.86, 1.10), pal, (30, 90, 140, 180)[lay], sub, ls, nl, young, ok=ok)
            p.lay(.58 if lay else .4)
    t = .02
    while t < .95: feather(p, (x0, t * L), -r.uniform(26, 48), min(x0 - .01, .10) * r.uniform(.5, 1.15) * (1 - .5 * t), r.uniform(0, 18), r.uniform(.86, 1.06), pal, 190, .035, .024, nl, young, 4, ok=ok); t += .058 / L * r.uniform(.7, 1.5)
    p.lay(.5); twig(p, walk(r, (x0, .004), 0, L - .012, r.uniform(-2, 2), 9, .5), .92, pal, 205, nl, young=young * 1.3, top=.8); p.lay(.5); return p.done(.05, 1.12)


def spire(seed, L=2.3, W=.98, px=300, pal=FIR, nl=.028):
    """The last two metres of a spruce from the side: the leader, dressed in needles, and whorl upon whorl of shoots around it, each longer than the one above. No bare wood."""
    p = Half(W, L, px, seed); r = p.r; mid = W / 2; ok = lambda P: P[:, 0].min() > .006 and P[:, 0].max() < W - .006 and P[:, 1].max() < L - .004 and P[:, 1].min() > .003; R_ = lambda y: min(W / 2 - .012, .03 + .47 * max(0., 1 - y / (L - .16)) ** 1.12 * (W / .98)); T = []; y = L - .34 * L / 2.3
    while y > .0:
        R = R_(y); f = 1 - y / L; k = 5 if R > .16 else 4
        for sg in (-1, 1):
            for i in range(k): u = (i + r.uniform(.1, .9)) / k; reach = R * (1 - .72 * u ** 1.6) * r.uniform(.78, 1.14); T.append((min(3, int(4 * r.random() * (.5 + u))), y + r.uniform(-.022, .022), sg, reach, u))       # u: how much the shoot points towards us
        y -= (.105 + .115 * f) * r.uniform(.85, 1.15)
    for lay in range(4):
        S_ = [q for q in T if q[0] == lay]; r.shuffle(S_)
        for part in (S_[::3], S_[1::3], S_[2::3]):
            for _, y, sg, reach, u in part:
                f = 1 - y / L; a = np.interp(f, (0, .35, 1), (34, 58, 84)) * r.uniform(.88, 1.12) + 26 * u * f; feather(p, (mid + sg * .004, max(.01, y)), sg * a, reach / max(.45, math.sin(math.radians(min(a, 120)))), sg * r.uniform(-12, 34) * (.3 + f), (.46, .72, .90, 1.02)[lay] * r.uniform(.86, 1.10) * (.86 + .22 * reach / max(R_(y), .05)), pal, (30, 90, 140, 180)[lay], .046, .05 + .02 * f, nl, .034, 5, ok=ok)
            p.lay(.55 if lay else .4)
    y = .02
    while y < L - .42 * L / 2.3: feather(p, (mid + r.uniform(-.012, .012), y), r.uniform(-62, 62), R_(y) * r.uniform(.30, .62) + .03, r.uniform(-30, 30), r.uniform(.70, .98), pal, 190, .044, .05, nl, .034, 4, ok=ok); y += r.uniform(.030, .060)      # those that point towards us, in front of the leader
    p.lay(.5); twig(p, walk(r, (mid, L - .62 * L / 2.3), 0, .60 * L / 2.3, r.uniform(-3, 3), 6, .8), .98, pal, 205, nl * .8, young=.09, top=.7); p.lay(.4); return p.done(.05, 1.12)


def half_bough(seed, L=2.2, W=.72, px=300, pal=None, gap=.118, sub=.044, young=.055, nl=None, wide=.36, comb=.115, below=.45):
    """Half of a fir bough (juniper, kit_uludag_brush.py), from above: narrow twigs like feathers, each with its own comb of short shoots, and air between them: the outline is deeply cut."""
    p = Half(W, L, px, seed); r = p.r; env = lambda t: (min(1., (t + .04) / wide) ** .8) * max(0., 1 - max(0., t - wide) / (1.03 - wide)) ** .78; J = []; t = .015 + r.random() * .03; k = 0; big = r.uniform(-.14, .14)
    while t < .955:
        y = t * L; ln = (W - .015) * env(t) * (r.uniform(.60, .90) if r.random() < .38 else r.uniform(.86, 1.10)) * (1 + big * math.sin(t * 9 + seed)); a = (66 - 26 * t) * r.uniform(.88, 1.12); ln = min(ln / max(.6, math.sin(math.radians(a - 8))) * .92, (W - .012) / max(.25, math.sin(math.radians(a - 8))))
        if ln > .05 and r.random() > .04: J.append((1 + k % 2 + (r.random() < .25), y, a, ln))
        if ln > .16 and r.random() < below: J.append((0, y + r.uniform(.35, .65) * gap, a * r.uniform(.85, 1.1), ln * r.uniform(.45, .74)))      # one more below, in the shade, shorter: the notch stays open
        t += gap / L * r.uniform(.80, 1.22); k += 1
    ok = lambda P: P[:, 0].min() >= -.001 and P[:, 0].max() < W - .008 and P[:, 1].max() < L - .006 and P[:, 1].min() >= 0
    for lay in range(4):
        br = (.46, .78, .92, 1.0)[lay]; z = (30, 90, 140, 180)[lay]; T = [j for j in J if j[0] == lay]; r.shuffle(T)
        for part in (T[::2], T[1::2]):
            for _, y, a, ln in part:
                P = walk(r, (0, y), a, ln, -r.uniform(8, 30), 6, 2.2)
                while not ok(P) and ln > .05: ln *= .93; P = walk(r, (0, y), a, ln, -18, 6, 1.0)
                if not ok(P): continue
                s_ = np.linspace(0, 1, 7); m = max(2, int(ln / sub)); b = br * r.uniform(.88, 1.10)
                for j in range(m):
                    f = (j + .7) / (m + .45); q = np.array([np.interp(f, s_, P[:, 0]), np.interp(f, s_, P[:, 1])]); g = np.interp(f + .02, s_, P[:, 0]) - np.interp(f - .02, s_, P[:, 0]), np.interp(f + .02, s_, P[:, 1]) - np.interp(f - .02, s_, P[:, 1]); h = math.degrees(math.atan2(*g)); l2 = min(comb, ln * .34) * (1.10 - .80 * f ** 1.3) * r.uniform(.72, 1.18) + .012
                    for sg in (-1, 1):
                        if r.random() < .10: continue
                        G_ = walk(r, q, h + sg * r.uniform(40, 56), l2, -sg * r.uniform(6, 20), 3, 2.0)
                        if ok(G_): brush(p, G_, b * r.uniform(.80, 1.02), pal, z, min(young, l2 * .55), nl, .92, .0028)
                brush(p, P, b * 1.04, pal, z + 14, young, nl, 1.0, .0052)
            p.lay(.66 if lay else .4)
    P = np.array([(0, 0), (0, L * .5), (0, L - .010)]); brush(p, P, .95, pal, 205, young * 1.2, nl, 1.0, .014, False); p.lay(.6); return p.done(.05, 1.12)


# ==================================================================================================== building
import kit_uludag_green as G  # noqa: E402
from kit_uludag_green import Green, bark_fir, deadwood, stub  # noqa: E402

SIZE = dict(big=(.72, 2.0), under=(.40, 1.12), small=(.40, 1.0), young=(.225, .60), inner=(.18, .45), top=(.92, 1.9), side=(.68, 1.9), twigs=(.46, .95), core=(.46, .95), hang=(.36, .95), spire=(.98, 2.3), fresh=(.32, .62), fhang=(.24, .62), fspire=(.42, .98))      # room of one picture (metres at the sharpness of the set)


class Tree(Green):
    def tent(s, p, d, n, w, h, m, group, out, fold, wind):
        """A tuft of leaves that arches like a small umbrella: four triangles around a raised middle. Whatever side it is seen from, one of them faces the eye. (A flat card seen from its edge showed nothing but a bundle of straw.)
        p: middle of its lower edge, d: along the twig, n: outwards, fold: how steeply its sides fall away, in degrees."""
        r = s.r; p, d, n = (np.asarray(a, float) for a in (p, d, n)); d = d / np.linalg.norm(d); sd = np.cross(d, n); sd /= np.linalg.norm(sd); n = np.cross(sd, d); f = math.radians(fold); c = math.cos(f); k = int(r.integers(m.n)); f0 = len(s.f); u, v = .5 + r.uniform(-.07, .07), .5 + r.uniform(-.07, .07); at = lambda x, y, z: p + sd * w * c * (x - .5) + d * h * c * y + n * z
        q = [at(x, y, -h * r.uniform(-.05, .05)) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]; top = at(u, v, math.sin(f) * (w + h) / 4); sid = s._sid(); old = s._an; s._an = (wind, 0, 0); uv = ((2 * k, 0), (2 * k + 1, 0), (2 * k + 1, 1), (2 * k, 1))
        for i in range(4): j = (i + 1) % 4; s.face((q[i], q[j], top), m, (uv[i], uv[j], (2 * k + .5, .5)), float(r.random()) if i == 0 else s.rn[-1], False, sid)
        s._an = old; o = np.asarray(out, float); s.cards.append(dict(f0=f0, f1=len(s.f), out=o / np.linalg.norm(o), group=group, keep=1.0, k=k, size=SIZE[group]))

    def axis(s, p, yaw, L, el, segs, bend=0.0):
        p = np.asarray(p, float); c, D = [p], []
        for i in range(segs): t = (i + .5) / segs; e = math.radians(np.interp(t, (0, .5, 1), el)); a = math.radians(yaw + bend * (t - .3)); D.append(np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])); c.append(c[-1] + D[-1] * L / segs)
        S_, U = [], []
        for i in range(segs + 1): d = D[min(i, segs - 1)] + D[max(0, i - 1)]; d /= np.linalg.norm(d); x = np.cross(d, (0, 0, 1.)); x = x / max(1e-6, np.linalg.norm(x)); S_.append(x); U.append(np.cross(x, d))
        return c, S_, U

    def sheet(s, c, side, u0, u1, W, m, group, out, wind, pic=None):
        """One picture along the points c. side: its direction across, there; u0 … u1: how far it reaches to both sides of c (shares of W)."""
        n = len(c) - 1; k = int(s.r.integers(m.n)) if pic is None else pic; f0 = len(s.f); sid = s._sid(); rn = float(s.r.random()); A = [q - x * W * u0 for q, x in zip(c, side)]; B_ = [q + x * W * u1 for q, x in zip(c, side)]; old = s._an; s._an = (wind if wind is not None else 0.0, 0, 0); out = np.asarray(out, float); out = out / np.linalg.norm(out)
        for i in range(n):
            v0, v1 = i / n, (i + 1) / n; q, uv = [A[i], B_[i], B_[i + 1], A[i + 1]], [(2 * k, v0), (2 * k + 1, v0), (2 * k + 1, v1), (2 * k, v1)]
            if np.cross(B_[i] - A[i], A[i + 1] - A[i]) @ out < 0: q, uv = q[::-1], uv[::-1]
            s.face(q, m, uv, rn, False, sid)
        s._an = old; s.cards.append(dict(f0=f0, f1=len(s.f), out=out, group=group, keep=1.0, k=k, size=SIZE[group], half=True))

    def branch(s, p, yaw, L, W, D, ms, groups, el, segs=2, roll=0.0, bend=0.0, wind=None, lift=.6, tilt=0.0):
        """Branch of a spruce: a spray seen from above and, across it, the curtain of twigs that hangs from the same stem. W: width of the spray, D: height of the curtain (0: none)."""
        c, X, U = s.axis(p, yaw, L, el, segs, bend); h = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0]); a = math.radians(roll)
        if W: s.sheet(c, [x * math.cos(a) + u * math.sin(a) for x, u in zip(X, U)], .5, .5, W, ms[0], groups[0], h * .6 + np.array([0, 0, lift]), wind)
        if D: a = math.radians(tilt); s.sheet(c, [-u * math.cos(a) + x * math.sin(a) for x, u in zip(X, U)], .15, .85, D, ms[1], groups[1], h * .55 + X[0] * (.5 if s.r.random() < .5 else -.5) + np.array([0, 0, .15]), wind)
        return c

    # ---- as halves with a stem on their edge: undergrowth (kit_uludag_brush.py)
    def half(s, c, up, side, W, m, group, sg, drop, out, wind, pic=None, taper=1.0):
        """Half of a bough along the points c. up, side: directions there; sg: −1 left, 1 right, 0 below; drop: how far it hangs (degrees at the base, at the tip)."""
        n = len(c) - 1; k = int(s.r.integers(m.n)) if pic is None else pic; f0 = len(s.f); sid = s._sid(); rn = float(s.r.random()); E = []
        for i in range(n + 1): a = math.radians(drop[0] + (drop[1] - drop[0]) * i / n); E.append(c[i] + (side[i] * sg * math.cos(a) - up[i] * math.sin(a)) * W * (1 - (1 - taper) * i / n))
        old = s._an; s._an = (wind if wind is not None else 0.0, 0, 0); out = np.asarray(out, float); out = out / np.linalg.norm(out)
        for i in range(n):
            v0, v1 = i / n, (i + 1) / n; q, uv = [c[i], E[i], E[i + 1], c[i + 1]], [(2 * k, v0), (2 * k + 1, v0), (2 * k + 1, v1), (2 * k, v1)]
            if np.cross(E[i] - c[i], c[i + 1] - c[i]) @ out < 0: q, uv = q[::-1], uv[::-1]
            s.face(q, m, uv, rn, False, sid)
        s._an = old; s.cards.append(dict(f0=f0, f1=len(s.f), out=out, group=group, keep=1.0, k=k, size=SIZE[group], half=True))

    def bough(s, p, yaw, L, W, m, group, el, segs=2, fold=(16, 34), wind=None, roll=0.0, below=.6, bend=0.0, lift=.62, out=None):
        """Bough from p in the direction yaw: el: its slope at the base, in the middle, at the tip (degrees); fold: how far both halves hang; below: width of the hanging half (0: none); bend: sideways (degrees); out: direction its light comes from (else: away from the trunk)."""
        p = np.asarray(p, float); c, D = [p], []
        for i in range(segs): t = (i + .5) / segs; e = math.radians(np.interp(t, (0, .5, 1), el)); a = math.radians(yaw + bend * (t - .3)); D.append(np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])); c.append(c[-1] + D[-1] * L / segs)
        up, side = [], []
        for i in range(segs + 1): d = D[min(i, segs - 1)] + D[max(0, i - 1)]; d /= np.linalg.norm(d); x = np.cross(d, (0, 0, 1.)); x = x / max(1e-6, np.linalg.norm(x)); u = np.cross(x, d); a = math.radians(roll); side.append(x * math.cos(a) + u * math.sin(a)); up.append(u * math.cos(a) - x * math.sin(a))
        h = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0])
        if out is not None: h, lift = np.asarray(out, float) * 1.6, .25
        for sg in (-1, 1): s.half(c, up, side, W, m, group, sg, fold, h * .55 + side[0] * sg * .55 + np.array([0, 0, lift]), wind)
        if below: q = s.r.uniform(-18, 18); s.half(c, up, side, W * below, m, 'under' if group == 'big' else group, 1, (90 + q, 90 + q * .5), h * .5 + side[0] * (.5 if q < 0 else -.5) + np.array([0, 0, .12]), wind)
        return c


def stem(b, H, r0, bk, hid, foot, lean=(0, 0), seed=0, n=10, roots=5, root=1.0, end=None):
    """Trunk of a conifer: below round, with roots that run into the earth; above, between the branches, a plain one that ends (end) where the spire hides it. → axis, radius at height z"""
    q = np.random.default_rng(seed); ph = q.uniform(0, 6.28, 3); wild = q.uniform(.75, 1.3, n); ax = lambda z: np.array([lean[0] * z / H + .05 * math.sin(z * .55 + ph[0]) * min(1, z / 2), lean[1] * z / H + .05 * math.sin(z * .47 + ph[1]) * min(1, z / 2)]); rad = lambda z: r0 * max(.06, 1 - z / H) ** .85; rows = []
    for z, ridge, dip in ((-.40, 2.9, 1.25), (-.06, 2.05, 1.18), (.12, 1.50, 1.10), (.42, 1.18, 1.03), (1.1, 1.02, .99), (foot + .9, 1.0, 1.0)):
        o = ax(max(0, z)); R = rad(max(0, z)); rows.append([(o[0] + R * k * math.cos(TAU * (i + .5 * ph[2]) / n), o[1] + R * k * math.sin(TAU * (i + .5 * ph[2]) / n), z) for i in range(n) for k in ((1 + (ridge - 1) * root * wild[i]) if i % (n // roots) == 0 else (1 + (dip - 1) * root),)])
    skin(b, rows, bk, True); e = end or H * .97; zs = (foot + .6, foot + (e - foot) * .55, e); skin(b, [[(ax(z)[0] + rad(z) * k * math.cos(TAU * i / 5), ax(z)[1] + rad(z) * k * math.sin(TAU * i / 5), z) for i in range(5)] for z, k in zip(zs, (1, .85, .3 if end else 1))], hid, True); return ax, rad


def lifted(m, k=.16):
    """The trunk between the boughs: light that wanders through the crown keeps it brown instead of black."""
    f = m.f; m.f = lambda q: (lambda o: {**o, 'emit': Q.scatter(o['c'], k)})(f(q)); return m


_pics, RAW = {}, {}
def pics(kind):
    if kind not in _pics:
        q = dict(top=lambda: [spray(700 + i, wide=(.30, .24, .38, .32)[i]) for i in range(4)], side=lambda: [curtain(710 + i, wide=(.34, .26, .42)[i]) for i in range(3)], small=lambda: [spray(720 + i, .95, .46, 420, gap=.088, sub=.040, ls=.044, nl=.024, wide=(.30, .22, .38)[i]) for i in range(3)], hang=lambda: [curtain(730 + i, .95, .36, 420, gap=.050, sub=.036, ls=.026, nl=.022, wide=(.34, .26)[i]) for i in range(2)], spire=lambda: [spire(740 + i) for i in range(2)], fresh=lambda: [spray(750 + i, .62, .32, 460, YOUNG, gap=.072, sub=.034, ls=.034, nl=.022, young=.05, wide=(.30, .22, .38)[i]) for i in range(3)], fhang=lambda: [curtain(760 + i, .62, .24, 460, YOUNG, gap=.046, sub=.032, ls=.022, nl=.020, young=.045) for i in range(2)], fspire=lambda: [spire(770 + i, .98, .42, 460, YOUNG, nl=.024) for i in range(2)])[kind](); RAW['needles_' + kind] = q; _pics[kind] = Q.twigs('needles_' + kind, q, soft=.5, rough=.75, spec=.1)
    return _pics[kind]


YOUNG = {**FIR, 'lit': ('#5a9a4b', '#80b85c'), 'new': ('#a3cb62', '#c0dc78')}


def top_(b, ax, H, m, group, wind, h, w, yaw, n=3):
    """The top: pictures of a whole spire that cross in the trunk."""
    c = [np.array([*ax(z), z]) for z in (H - h, H - h * .5, H + .03)]
    for i in range(n): a = math.radians(yaw + 180 * i / n); x = np.array([math.cos(a), math.sin(a), 0]); b.sheet(c, [x] * 3, .5, .5, w, m, group, np.array([-x[1], x[0], .35]) * (1 if i % 2 else -1), wind, i % m.n)


def fir(name, seed, H, R, foot=1.5, droop=1.0, slim=1.0, r0=None, gap0=.60, open_=0.0, top=2.25, wide=.96):
    """Spruce of height H with a skirt radius R; foot: bare trunk below the first branches; open_: share of missing branches (an old tree); top: height of the spire."""
    b = Tree(name, seed); b.R_ = R; r = b.r; bk = bark_fir(); bk.dens = 1.6;  hid = lifted(bark_fir('bark_top', '#5d4d3e', '#3b3027')); hid.dens = .3; r0 = r0 or .016 * H + .02; ax, rad = stem(b, H, r0, bk, hid, foot, (r.normal(0, .10), r.normal(0, .10)), seed, end=H - top * .72); wd = deadwood('deadtwig', '#8b7c6a', '#5a4c40'); P1, P2, S1, S2, SP = (pics(k) for k in ('top', 'side', 'small', 'hang', 'spire')); wind = lambda p: .02 + .22 * (max(0., p[2]) / H) ** 1.6 + .05 * min(1., math.hypot(p[0], p[1]) / max(.6, R)); prof = lambda z: R * (max(0., (H - z) / (H - foot)) ** (.80 * slim)) * min(1.0, .78 + .22 * (z - foot) / 1.6); at = lambda z, y, k=.4: np.array([*(ax(z) + np.array([math.cos(math.radians(y)), math.sin(math.radians(y))]) * rad(z) * k), z])
    for i in range(3): stub(b, ax, rad, r.uniform(.8, foot + .5), r.uniform(0, 360), r.uniform(.25, .9), wd, r.uniform(-.25, .1))
    z = foot; yaw = r.uniform(0, 360); wave = r.uniform(0, 6.28, 2); j = 0
    while z < H - top * .62:
        f = (z - foot) / (H - foot); Rz = prof(z); g = gap0 * (1 - .56 * f) * r.uniform(.85, 1.15); m = 7 if Rz > 1.9 else 6 if Rz > .9 else 5
        for i in range(m):
            if r.random() < open_: continue
            y = yaw + 360 * (i + r.uniform(-.26, .26)) / m; a = math.radians(y); short = r.uniform(.62, .80) if (i + j) % 3 == 2 else 1.0; L = short * Rz * r.uniform(.84, 1.14) * (1 + .09 * math.sin(a * 2 + wave[0]) + .06 * math.sin(z * 1.3 + a + wave[1])); zz = z + r.uniform(-.5, .5) * g + (1 - short) * .3; el = (np.interp(f, (0, .55, 1), (-12, -8, 16)) * droop + r.normal(0, 9), np.interp(f, (0, .55, 1), (-45, -40, -20)) * droop + r.normal(0, 9), np.interp(f, (0, .55, 1), (-30, -36, -26)) + r.normal(0, 12))
            if L > 1.2: b.branch(at(zz, y), y, L * 1.06, np.clip(L * .46, .55, 1.02), np.clip(L * .36, .46, .78), (P1, P2), ('top', 'side'), el, 3 if L > 1.75 else 2, r.normal(0, 13), r.normal(0, 18), wind, tilt=r.normal(0, 14))
            else: b.branch(at(zz, y), y, L * 1.10, max(.36, L * .52), max(.30, L * .46), (S1, S2), ('twigs', 'hang'), el, 2, r.normal(0, 14), r.normal(0, 18), wind, tilt=r.normal(0, 14))
        for i in range(4 if Rz > .7 else 3): y = yaw + 28 + 360 * (i + r.uniform(-.2, .2)) / (4 if Rz > .7 else 3); L = np.clip(g * r.uniform(1.7, 2.1), .55, 1.1); b.branch(at(z + g * r.uniform(.6, 1.1), y, 1.0) + .05 * np.array([math.cos(math.radians(y)), math.sin(math.radians(y)), 0]), y, L, max(.40, rad(z) * 1.9 + .26), 0, (S1, S2), ('core', 'hang'), (-42, -80, -86), 1, r.normal(0, 8), 0, wind, .05)      # close around the trunk, hanging: no bare wood between the whorls
        z += g; yaw += 47 + r.uniform(-14, 14); j += 1
    top_(b, ax, H, SP, 'spire', wind, top, wide, yaw); b.extras = dict(kind='tree', trunk=round(r0, 2)); return b


def fir_a(): return fir('fir_a', 11, 15.2, 2.75, 1.7)
def fir_b(): return fir('fir_b', 23, 17.0, 2.30, 1.9, droop=1.15, slim=1.04, open_=.04)
def fir_d(): return fir('fir_d', 41, 9.4, 1.95, .75, gap0=.50, droop=.85, top=1.9, wide=.84)


def young(name, seed, H, R, gap):
    """Young spruce: whorls that reach up, green down to the grass."""
    b = Tree(name, seed); b.R_ = R; r = b.r; A, B_, C_ = (pics(k) for k in ('fresh', 'fhang', 'fspire')); bk = bark_fir('bark_young'); bk.dens = .6; wind = lambda p: .03 + .25 * (max(0., p[2]) / H) ** 1.5; r1 = .045 * H / 2; b.tube([(0, 0, -.2), (.01, 0, H * .4), (0, .01, H - .30)], [r1, r1 * .66, .008], bk, 5); z = .14; yaw = r.uniform(0, 360); top = .34 * H; wave = r.uniform(0, 6.28)
    while z < H - top * .62:
        f = z / H; Rz = R * (1 - f) ** .85 + .05; m = 7 if Rz > .55 else 6
        for i in range(m): y = yaw + 360 * (i + r.uniform(-.24, .24)) / m; L = Rz * r.uniform(.78, 1.14) * (1 + .08 * math.sin(math.radians(y) + wave)); b.branch((0, 0, z + r.uniform(-.06, .06)), y, L * 1.06, max(.16, L * .50), max(.13, L * .40), (A, B_), ('fresh', 'fhang'), (np.interp(f, (0, 1), (14, 36)) + r.normal(0, 5), np.interp(f, (0, 1), (-16, 14)) + r.normal(0, 6), np.interp(f, (0, 1), (-14, 16)) + r.normal(0, 7)), 2, r.normal(0, 16), r.normal(0, 18), wind, tilt=r.normal(0, 16))
        for i in range(3): y = yaw + 20 + 120 * (i + r.uniform(-.2, .2)); a = math.radians(y); b.branch((.02 * math.cos(a), .02 * math.sin(a), z + gap * r.uniform(.8, 1.2)), y, gap * 1.7, .24, 0, (A, B_), ('fresh', 'fhang'), (-20, -72, -84), 1, r.normal(0, 10), 0, wind, .05)
        z += gap * (1 - .35 * f); yaw += 41
    top_(b, lambda z: np.zeros(2), H, C_, 'fspire', wind, top, top * .44, yaw, 3); b.extras = dict(kind='tree'); return b


def fir_young_a(): return young('fir_young_a', 51, 2.9, 1.10, .21)


TREES = dict(fir_a=fir_a, fir_b=fir_b, fir_d=fir_d, fir_young_a=fir_young_a)
GROUPS = dict(leaf=16, low=6, shade=3, top=12, side=9, twigs=9, core=3, hang=7, spire=4, fresh=7, fhang=4, fspire=2)


# ==================================================================================================== beech and dead trunk
BEECH_LOW = ('#29501f', '#386229', '#4b7433')                                   # undersides of the clumps
BEECH = ('#3c6a2a', '#568435', '#769d42', '#97a94c')                             # (the last one hardly turns to gold in autumn: the shader only colours what is clearly green)


def leafy(p, q, ang, L, br, z, cols, wide=.29):
    """Beech leaf seen from above: oval, one half lighter, straight side veins, a wavy edge."""
    r = p.r; a = math.radians(ang); v = np.array([math.sin(a), math.cos(a)]); u = np.array([v[1], -v[0]]) * r.uniform(.62, 1.0); t = np.linspace(0, 1, 9); w = np.sin(np.pi * t ** .86) ** .82 * wide * L * (1 + .05 * np.cos(t * 40)); m = [q + v * L * k + u * L * .05 * math.sin(k * 3) for k in t]; c = rgb(cols[min(len(cols) - 1, int(r.beta(1.6, 1.6) * len(cols)))]) * br * r.uniform(.84, 1.18); s = 1 if r.random() < .5 else -1; xy = lambda P: [(e[0] * p.k, (p.H - e[1]) * p.k) for e in P]
    for sg, b in ((-s, .86), (s, 1.10)): P = xy(m + [e + u * sg * h for e, h in zip(m, w)][::-1]); f = tuple(int(x) for x in np.clip(c * b, 0, 255)); p.dc.polygon(P, fill=f); p.da.polygon(P, fill=255); p.dh.polygon(P, fill=int(z + (14 if sg == s else 0)))
    for i in range(1, 8):
        for sg in (-1, 1): p.line(m[i - 1] + v * L * .03, m[i] + v * L * .05 + u * sg * w[i] * .86, .0009, c * (.80 if sg == s else .70), z + 4)
    p.line(m[0] - v * L * .12, m[-2], .0018, c * .45 + rgb('#b9c07a') * br * .5, z + 20); p.any = True


def half_spray(seed, L=1.6, W=.74, px=250, cols=BEECH, leaf=(.070, .098), gap=.098, wood='#7d6a55', broad=.29):
    """Half of a flat beech branch: alternate twigs, on each of them leaves to the left and right in one plane."""
    p = Half(W, L, px, seed); r = p.r; env = lambda t: min(1., (t + .10) / .42) ** .7 * max(0., 1 - max(0., t - .42) / .64) ** .62; ok = lambda q, l: 0 <= q[0] < W - l * .55 and l * .2 < q[1] < L - l * .95; J = []; t = .03
    while t < .90: J.append((t, len(J) % 2)); t += gap / L * r.uniform(.8, 1.2)
    for lay, br in ((0, .46), (1, .78), (2, 1.0)):
        for t, odd in J:
            if lay and odd != lay - 1 or not lay and r.random() < .35: continue
            ln = (W - .03) * env(t) * r.uniform(.58, 1.06); P = walk(r, (0, t * L), (66 - 28 * t) * r.uniform(.84, 1.14), ln, -r.uniform(6, 26), 6, 2.4); s_ = np.linspace(0, 1, 7); n = max(2, int(ln / .035))
            for i in range(6): p.line(P[i], P[i + 1], .0042 * (1 - i / 8), rgb(wood) * br, 60 + lay * 50)
            for i in range(n + 1):
                f = min(1., (i + .6) / (n + .4)); q = np.array([np.interp(f, s_, P[:, 0]), np.interp(f, s_, P[:, 1])]); d = P[min(6, int(f * 6) + 1)] - P[min(5, int(f * 6))]; h = math.degrees(math.atan2(*d)); l = r.uniform(*leaf) * (1.05 - .25 * f)
                for sg in ((1 if i % 2 else -1),) if i < n else (0,):
                    if ok(q, l): leafy(p, q, h + sg * r.uniform(38, 60) + r.normal(0, 7), l, br, 60 + lay * 60, cols, broad)
            if len(J) > 6: p.lay(.42, .008)
        for y in np.arange(.02, .95, .10) * L if lay else ():
            l = r.uniform(*leaf) * .95; q = np.array([.004, y + r.uniform(0, .05)])
            if ok(q, l): leafy(p, q, r.uniform(24, 60), l, br, 90 + lay * 60, cols, broad)
        if lay == 1:
            for i in range(8): p.line((0, i / 8 * L * .97), (0, (i + 1) / 8 * L * .97), .012 * (1 - i / 9), rgb(wood) * .95, 150)
        p.lay(.60, .012)
    return p.done(.03, 1.1)


def cluster(seed, W=.95, H=.95, px=270, cols=BEECH, leaf=(.058, .088), wood='#6d5b48', n=8, broad=.30, spread=82):
    """End of a branch: twigs that fan out from the middle of the lower edge, leaves turned every way, thick inside, single leaves and air at the rim. No straight edge anywhere."""
    p = Half(W, H, px, seed); r = p.r; x0 = W / 2; ok = lambda q, l: l * .8 < q[0] < W - l * .8 and l * .4 < q[1] < H - l * .9; inside = lambda P: P[:, 0].min() > .02 and P[:, 0].max() < W - .02 and P[:, 1].max() < H - .02 and P[:, 1].min() > 0; T = []
    for i in range(n): T.append((-spread + 2 * spread * (i + r.uniform(.15, .85)) / n, r.uniform(.56, 1.0)))
    r.shuffle(T); half = max(1, n // 3)
    for lay, br in ((0, .50), (1, .74), (2, .92), (3, 1.04)):
        for a, k in (T[:half] if lay == 0 else T[lay - 1::3]) if lay else [(q, w * .72) for q, w in T]:
            reach = k * (H * .90 if abs(a) < 28 else min(H * .90 / max(.35, math.cos(math.radians(a))), W * .47 / max(.2, math.sin(math.radians(abs(a)))))) ; P = walk(r, (x0 + r.uniform(-.05, .05), r.uniform(.01, .07)), a * .72, reach, a * .45 + r.uniform(-16, 16), 7, 5)
            while not inside(P) and reach > .15: reach *= .92; P = walk(r, (x0, .03), a * .7, reach, a * .4, 7, 3)
            if not inside(P): continue
            s_ = np.linspace(0, 1, 8); at = lambda f: np.array([np.interp(f, s_, P[:, 0]), np.interp(f, s_, P[:, 1])])
            for i in range(7): p.line(P[i], P[i + 1], .0075 * (1 - i / 9), rgb(wood) * br, 60 + lay * 45)
            m = max(4, int(reach / .040))
            for i in range(m):
                f = .16 + .84 * (i + r.random() * .6) / m; q = at(f); d = at(min(1, f + .06)) - at(max(0, f - .06)); h = math.degrees(math.atan2(*d)); sd = 1 if i % 2 else -1; tw = r.uniform(.03, .15) * (1.15 - .75 * f); e = q + tw * np.array([math.sin(math.radians(h + sd * 52)), math.cos(math.radians(h + sd * 52))]); p.line(q, e, .0028, rgb(wood) * br, 60 + lay * 45)
                for j in range(int(r.integers(2, 5))):
                    l = r.uniform(*leaf); g = q + (e - q) * r.uniform(.35, 1.1) + r.normal(0, .016, 2)
                    if ok(g, l): leafy(p, g, h + sd * r.uniform(10, 85) + r.normal(0, 24), l, br, 60 + lay * 50, cols, broad)
            l = r.uniform(*leaf); q = P[-1]
            for j in (-32, 4, 38):
                if ok(q, l): leafy(p, q, math.degrees(math.atan2(*(P[-1] - P[-2]))) + j + r.normal(0, 9), l, br, 70 + lay * 50, cols, broad)
            p.lay(.46, .010)
        p.lay(.5, .012)
    return p.done(.03, 1.12)


SIZE.update(leaf=(.95, .95), low=(.95, .95), shade=(.80, .80))
CLUMPS = [((.10, .05, 9.35), .95), ((-.95, .45, 8.55), 1.05), ((1.05, -.30, 8.35), 1.10), ((-.25, -1.20, 8.00), 1.10), ((.35, 1.35, 7.85), 1.10), ((-2.00, -.55, 6.95), 1.20), ((2.10, .75, 6.75), 1.22), ((.95, -2.05, 6.40), 1.18), ((-1.00, 2.00, 6.45), 1.18), ((-2.50, .85, 5.20), 1.12), ((-1.45, -2.00, 5.00), 1.12), ((2.50, -.95, 5.05), 1.12), ((1.25, 2.15, 4.90), 1.10), ((.05, -.10, 6.00), 1.30)]      # beech: (place, radius); the last one fills the middle


def bark_beech(name='bark_beech', dens=1.5, moss=.8):
    """Old beech: grey-brown, long shallow cracks, corky knots across, pale and rusty spots, moss at the foot and in the forks
    (olive, not green: in autumn the shader turns whatever is leaf green to gold, and the trunk looked as if somebody had painted it yellow)."""
    A, D = C('#978d7c'), C('#574d40')

    def f(q):
        w = q.fbm(4, 3, .6, 1) - .5; X = np.column_stack([q.P[:, 0] + w * .06, q.P[:, 1] - w * .06, q.P[:, 2] * .22]).astype(np.float32); _, e, a, _ = cells(X, .052, .95, 7); Y = np.column_stack([q.P[:, 0], q.P[:, 1], q.P[:, 2] * 3.4]).astype(np.float32); _, e2, a2, _ = cells(Y, .15, .95, 11); n = q.fbm(24, 4, .6, 4); big = q.fbm(1.3, 4, .6, 5); deep = step(q.fbm(2.2, 3, .6, 6) + .45 * step(q.z, 2.6, .1), .42, .74); k = step(e, 0, .010); c = mix(A * .84, A * 1.14, step(big, .3, .7)); c = mix(c, D, (1 - k) * (.35 + .6 * deep)); knot = step(a2, .80, .86) * step(e2, .012, .03) * .6; c = mix(c, D * .8, knot); c = sc(c, .74 + .52 * n); li = step(q.fbm(5.5, 5, .65, 9), .60, .72); c = mix(c, C('#c3c3ae'), li * .50); ru = step(q.fbm(3.1, 4, .6, 12), .64, .76); c = mix(c, C('#94744c'), ru * .35); ms = step(q.fbm(3.4, 5, .62, 6) + .42 * step(q.z, 1.7, -.1) + .10 * (q.N[:, 1] > 0) + .16 * np.clip(q.N[:, 2], 0, 1), .66, .84) * moss; c = mix(c, sc(np.broadcast_to(C('#706b3c'), (q.n, 3)), .55 + .9 * n), ms * .75); return dict(c=sc(c, 1 - .5 * step(q.ao, .15, .95)), h=.009 * k * deep + .004 * n - .004 * knot + .006 * ms, paint=0., rough=.9)
    m = Mat(name, f, avg=(A + D) / 2, rough=.9, spec=.1); m.dens = dens; return m


def beech():
    """Beech, 10.5 m: the trunk stands on spread roots, bends a little and runs on into the crown; limbs leave it at many heights from thick joints and rise into round masses of leaves."""
    b = Tree('beech', 61); r = b.r; bk, tw = bark_beech(), bark_beech('bark_beech_top', .7, .35); m_ = Q.twigs('leaves_beech', [cluster(610 + i, n=(8, 7, 9, 8, 7)[i]) for i in range(5)], soft=.62, rough=.6, spec=.15); lo = Q.twigs('leaves_beech_low', [cluster(620 + i, cols=BEECH_LOW) for i in range(3)], soft=.62, rough=.6, spec=.12); wind = lambda p: .06 + .22 * max(0., p[2] - 2.5) / 8
    ph = 1.1; ax = lambda z: np.array([.16 * math.sin(z * .52 + ph) - .16 * math.sin(ph) + .02 * z, .13 * math.sin(z * .45)]); rad = lambda z: .245 * max(.10, 1 - z / 10.2) ** .72; n = 8; wild = r.uniform(.75, 1.30, n); rows = []
    for z, k, ridge, dip in ((-.40, 1.75, 1.75, .86), (-.08, 1.50, 1.62, .86), (.10, 1.26, 1.42, .90), (.34, 1.10, 1.20, .94), (.80, 1.02, 1.08, .98), (1.7, 1.0, 1.03, 1.0), (2.9, 1.0, 1.02, 1.0), (4.6, 1.0, 1.0, 1.0), (6.6, 1.0, 1.0, 1.0), (8.9, 1.0, 1.0, 1.0)): o = ax(max(0, z)); R = rad(max(0, z)) * k; rows.append([(o[0] + R * (1 + (ridge - 1) * wild[i] if i % 2 == 0 else dip) * math.cos(TAU * (i + .35 * wild[i]) / n), o[1] + R * (1 + (ridge - 1) * wild[i] if i % 2 == 0 else dip) * math.sin(TAU * (i + .35 * wild[i]) / n), z) for i in range(n)])
    skin(b, rows[:7], bk, True); skin(b, rows[6:], tw, True); P = lambda z: np.array([*ax(z), z])

    def arm(p, e, r0, r1, sag, sides=5):                                          # from a thick joint in the wood, first up, then out
        p, e = np.asarray(p, float), np.asarray(e, float); v = e - p; q = [p, p + v * (.20, .20, .10) + (0, 0, .02), p + v * (.55, .55, .48) + (0, 0, sag), e]; t = [1.75, 1.05, .68, .30]; k = range(4) if sides > 4 else (0, 2, 3); b.tube([q[i] for i in k], [max(r1, r0 * t[i]) for i in k], tw, sides); return q
    for k, z0, r0 in ((11, 2.55, .085), (10, 2.95, .080), (9, 3.25, .085), (12, 3.60, .078), (7, 4.10, .072), (5, 4.45, .075), (6, 4.85, .072), (8, 5.25, .066), (3, 5.9, .055), (4, 6.3, .052), (2, 6.8, .046), (1, 7.2, .042)):
        c = np.array(CLUMPS[k][0]); q = arm(P(z0), c - (0, 0, .15), r0, .014, .22 + .1 * r.random(), 5 if z0 < 5 else 4)
        for f, s_ in (((.62, 1 if k % 2 else -1),) if z0 < 5 else ()): o = q[1] + (q[2] - q[1]) * f; v = q[3] - q[2]; sd = np.cross(v, (0, 0, 1.)); sd /= np.linalg.norm(sd) + 1e-6; b.tube([o, o + v * .45 + sd * s_ * .34 + (0, 0, .34), o + v * .75 + sd * s_ * .75 + (0, 0, .62)], [r0 * .42, r0 * .28, .008], tw, 3)
    mid = np.array([.05, 0, 6.5]); flat = np.array([1, 1, .90]); unit = lambda: (lambda v: v / np.linalg.norm(v))(r.normal(0, 1, 3))
    for j, (c, R) in enumerate(CLUMPS):
        c = np.array(c); o = (c - mid) * (1, 1, .8); o = o / max(1.2, np.linalg.norm(o)); n = int(round(24.5 * R ** 2)); a0 = r.uniform(0, TAU)
        for i in range(n):
            t = 1 - (i + .5) / n * 1.72; a = a0 + i * 2.39996 + r.normal(0, .16); d = np.array([math.sqrt(1 - t * t) * math.cos(a), math.sqrt(1 - t * t) * math.sin(a), t]); q = c + d * R * flat * r.uniform(.62, .98)
            if d @ o < -.45 or any(np.linalg.norm((q - e) / flat) < .66 * Q_ for k, (e, Q_) in enumerate(CLUMPS) if k != j): continue
            u = unit(); g = d * .62 + (u - d * (u @ d)) * .85 + np.array([0, 0, -.10]); g /= np.linalg.norm(g); nn = d + unit() * .62; h = r.uniform(.84, 1.18); w = h * r.uniform(.88, 1.10); m, group = (lo, 'low') if t + .25 * o[2] < r.uniform(-.30, .02) else (m_, 'leaf'); out = d * .75 + o * .45 + np.array([0, 0, .15]); fold = r.uniform(30, 47); b.tent(q - g * h * .45 - d * h * .16, g, nn, w, h, m, group, out, fold, wind)
        for i in range(2): u = unit(); g = u * (1, 1, .5); b.tent(c - g * .4 + unit() * R * .25, g, unit(), 1.0, 1.0, m_, 'shade', o + np.array([0, 0, .3]), 40, wind)
    b.extras = dict(kind='tree', trunk=.25); return b


def fungus():
    A, B2 = C('#d9c39a'), C('#7d5a3c')
    def f(q): d = np.hypot(q.P[:, 0], q.P[:, 1]); k = step(np.sin(d * 230) * .5 + .5, .2, .8); return dict(c=sc(mix(B2, A, .35 + .65 * k * step(q.N[:, 2], -.3, .4)), .85 + .3 * q.fbm(30, 3, .6, 2)), h=.003 * k, paint=0., rough=.7)
    return Mat('fungus', f, avg=(A + B2) / 2, rough=.7, spec=.2)


def snag():
    """Dead fir, silver grey, broken off at 6.4 m: the last bark hangs on one side, forked grey twigs, shelves of fungus, a hole of the woodpecker."""
    b = Tree('snag', 71); r = b.r; m = deadwood(); bk = bark_fir('bark_dead', '#7d7062', '#4a3d33', .35); core = deadwood('torn', '#c9a877', '#8a6238'); H = 6.4; ax = lambda z: np.array([.35 * z / 13 + .05 * math.sin(z * .9), .1 * z / 13 + .04 * math.sin(z * .7 + 1)]); rad = lambda z: .23 * (1 - z / 13) ** .85; n = 12; wild = r.uniform(.7, 1.3, n); ring = lambda z, k=1.0, g=0.0: [np.array([ax(max(0, z))[0] + rad(max(0, z)) * k * (1 + g * wild[i] * (i % 3 == 0)) * math.cos(TAU * i / n), ax(max(0, z))[1] + rad(max(0, z)) * k * (1 + g * wild[i] * (i % 3 == 0)) * math.sin(TAU * i / n), z]) for i in range(n)]
    skin(b, [ring(-.35, 1.3, 1.5), ring(-.04, 1.2, .95), ring(.14, 1.1, .45), ring(.5, 1.03, .12), ring(1.6), ring(3.4), ring(5.6)], m, True)
    P = ring(5.6); hs = [.80, .55, .22, .10, .18, .42, .95, .70, .30, .14, .34, .60]; c = np.array([*ax(5.6), 5.6])      # the break: a ragged crown of splinters around a hollow
    for i in range(n): j = (i + 1) % n; q = (P[i] + P[j]) / 2 + (0, 0, hs[i]); lo = (P[i] + P[j]) / 2 * (1, 1, 0) + (0, 0, 5.6 + .05); inn = lo + (c * (1, 1, 0) + (0, 0, 5.66) - lo) * .5; b.face((P[i], P[j], q), m, ((0, 0), (1, 0), (.5, 1))); b.face((P[j], P[i], inn), core); b.face((P[j], inn, q), core); b.face((q, inn, P[i]), core)
    b.face([P[i] * (1, 1, 0) * .9 + c * (1, 1, 0) * .1 + (0, 0, 5.62) for i in range(n)], core)
    for y0, z0, z1, w in ((200, .5, 2.7, 1.5), (95, 1.2, 3.9, 1.1), (320, 2.2, 3.4, .8)):                         # plates of bark that still hold on, standing a little off the wood
        rows = []
        for k, z in enumerate(np.linspace(z0, z1, 4)): ww = w * (.55, 1.0, .85, .35)[k]; rows.append([(ax(z)[0] + (rad(z) + (.012, .030, .034, .055)[k] + .02 * (abs(j - 1.5) < 1)) * math.cos(math.radians(y0) + (j / 3 - .5) * ww), ax(z)[1] + (rad(z) + (.012, .030, .034, .055)[k] + .02 * (abs(j - 1.5) < 1)) * math.sin(math.radians(y0) + (j / 3 - .5) * ww), z + .10 * math.sin(j * 2.3 + k)) for j in range(4)])
        for k in range(3):
            for j in range(3): b.face((rows[k][j], rows[k][j + 1], rows[k + 1][j + 1], rows[k + 1][j]), bk, smooth=True)
    for i in range(11):
        z = 1.5 + 3.9 * (i + r.uniform(0, .8)) / 11; y = 137.5 * i + r.normal(0, 20); a = math.radians(y); d = np.array([math.cos(a), math.sin(a)]); L = r.uniform(.6, 1.65) * (1.15 - .55 * (z - 1.5) / 3.9) * (1 if r.random() > .3 else .35); p = np.array([*(ax(z) + d * rad(z) * .6), z]); dr = r.uniform(-.42, .06); sd = np.array([-d[1], d[0], 0]); e = p + np.array([*(d * L), dr * L]) + sd * r.uniform(-.25, .25) * L; mid = (p + e) / 2 + (0, 0, .07 * L) + sd * r.uniform(-.10, .10) * L; q = limb(b, [p, mid, e], .020 + .014 * L, .006, m, 4, 2)
        if L > .55:
            for f, s_ in ((.55, 1), (.78, -1)): o = q[int(f * (len(q) - 1))]; w = L * r.uniform(.22, .42); b.tube([o, o + np.array([*(d * w * .75), -.18 * w]) + sd * s_ * w * .6], [.010, .004], m, 3)
    fm = fungus()
    for z, y, w in ((1.15, 215, .13), (1.42, 238, .10), (1.62, 206, .075), (2.55, 60, .11), (2.75, 82, .07)):         # shelves of fungus
        a = math.radians(y); o = np.array([*(ax(z) + np.array([math.cos(a), math.sin(a)]) * rad(z) * .94), z]); d = np.array([math.cos(a), math.sin(a), 0]); sd = np.array([-d[1], d[0], 0]); E = [o + sd * w * math.sin(t) + d * w * .92 * math.cos(t) for t in np.linspace(-1.5, 1.5, 6)]; t0, u0 = o + (0, 0, w * .42), o - (0, 0, w * .16)
        for k in range(5): b.face((E[k], E[k + 1], t0), fm, smooth=True); b.face((E[k + 1], E[k], u0), fm)
    b.extras = dict(kind='tree', trunk=.23); return b


def floor_pic(seed, twigs, cones, leaves, W=.64, H=.46, px=330):
    """The ground of the forest from above: forked dry twigs, cones, leaves of last year (tan and ochre: no tint of the trail touches them)."""
    p = Half(W, H, px, seed); r = p.r; wood, tan = rgb('#94806a'), ('#8f6534', '#b07f38', '#c8963f', '#d3a552'); lim = np.array([W - .014, H - .014])
    def twig(a, ang, L, w, d):
        P = walk(r, a, ang, L, r.uniform(-32, 32), 7, 5); n = next((i for i, q in enumerate(P) if not (np.all(q > .014) and np.all(q < lim))), 8) - 1      # (a twig ends before the border of the picture)
        for i in range(n): p.line(P[i], P[i + 1], w * (1 - .70 * i / 7), wood * r.uniform(.66, 1.06), 130 + 25 * d)
        if d < 2:
            for k in range(3 if d == 0 else 2):
                if 2 + k * (2 if d == 0 else 1) < n: twig(P[2 + k * (2 if d == 0 else 1)], ang + (1 if (k + d) % 2 else -1) * r.uniform(28, 55), L * r.uniform(.34, .56), w * .62, d + 1)
    def cone(q, ang):
        a = math.radians(ang); v = np.array([math.sin(a), math.cos(a)]); u = np.array([v[1], -v[0]]); L = r.uniform(.080, .105); f = r.uniform(.85, 1.12)
        for i in range(12):
            t = i / 11; w = .0165 * math.sin(math.pi * (.22 + .70 * t)) ** .8; c = q + v * L * t; p.line(c - u * w, c + u * w, L / 11 * 1.6, rgb('#6e4a2c') * f * (.62 + .20 * (i % 2)), 190)
            for k in (-.80, -.27, .27, .80) if i % 2 else (-.52, 0, .52): e = c + u * w * k; p.line(e - v * .003, e + v * .004, .0060, rgb('#9c774c') * f * r.uniform(.82, 1.12) * (1.1 - .35 * abs(k)), 225)
    spot_ = lambda m: np.array([r.uniform(m, W - m), r.uniform(m, H - m)])
    for br in (.62, 1.0):
        for _ in range(leaves if br == 1.0 else leaves // 2): q, a = spot_(.075), r.uniform(0, 360); d = np.array([math.sin(math.radians(a)), math.cos(math.radians(a))]); leafy(p, q - d * .035, a, r.uniform(.060, .088), br, 110, tan, .30)
        p.lay(.55, .010)
    for i in range(twigs): twig((r.uniform(.02, .06), H * r.uniform(.30, .70)), r.uniform(76, 104), W * r.uniform(.74, .88), .0125, 0); p.lay(.5, .008)
    for i in range(cones): cone(spot_(.09), r.uniform(0, 360)); p.lay(.6, .010)
    for _ in range(leaves // 3): q = spot_(.07); leafy(p, q, r.uniform(0, 360), r.uniform(.055, .078), 1.08, 170, tan, .30)
    return p.done()


def _litter(name, seed, cards, branch):
    """What lies at the edge of the trail, flat on the ground: single pieces, each with a turn and size of its own (in the repeating picture of the ground the same branch came back every few metres)."""
    b = Tree(name, seed); r = b.r; m = deadwood(); m_ = Q.twigs('forest_floor', [floor_pic(640, 1, 1, 3), floor_pic(641, 2, 2, 2), floor_pic(642, 1, 0, 11), floor_pic(643, 0, 1, 15)], soft=.25, rough=.85, spec=.06)
    if branch:
        k = branch; q = limb(b, [(-.62 * k, -.16 * k, .018), (-.10 * k, .03 * k, .050), (.30 * k, -.02 * k, .046), (.74 * k, .13 * k, .016)], .026, .007, m, 4, 2)
        for f, s_, L in ((.36, 1, .46 * k), (.64, -1, .36 * k)): o = q[int(f * (len(q) - 1))]; limb(b, [o, o + (.55 * L, s_ * .46 * L, .018), o + (1.05 * L, s_ * L, -.026)], .013, .004, m, 3, 1)
    for i, (x, y, a, pic) in enumerate(cards): a = math.radians(a + r.normal(0, 10)); d = np.array([math.cos(a), math.sin(a), 0.]); b.card(np.array([x, y, .010 + .004 * (i % 4)]) - d * .23, d, (0, 0, 1), .64, .46, m_, f'floor{pic}', out=(0, 0, 1), seg=1, pic=pic)
    b.extras = dict(kind='plant'); return b


def litter_twigs(): return _litter('litter_twigs', 73, ((-.30, .36, 20, 0), (.34, .44, 205, 1), (.12, -.40, 100, 1), (-.62, -.42, 310, 0), (.78, -.28, 60, 2)), 1.0)
def litter_leaves(): return _litter('litter_leaves', 74, ((0, 0, 15, 3), (.55, .20, 130, 2), (-.50, .28, 250, 3), (.12, .56, 80, 2), (-.18, -.50, 340, 3), (.52, -.40, 200, 2), (-.78, -.22, 60, 0), (.98, -.06, 300, 3), (-.42, .74, 170, 2)), 0)


LEAVES = dict(beech=beech, snag=snag, litter_twigs=litter_twigs, litter_leaves=litter_leaves)
GROUPS.update(floor0=1, floor1=1, floor2=1, floor3=1)
