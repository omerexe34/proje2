"""Trees of the mountain kit (uludag): firs, young firs, beech, dead trunk.

A bough is built like a real one: three halves around its stem (left, right, and one that hangs below), each with its own picture of HALF a bough and its own light. So the picture needs
only half the room (sharper needles), left and right never look mirrored, and a layer of boughs has thickness when it is seen from the side. Between trunk and outer boughs hang short,
steep inner ones: the inside of the tree is dark needles, never a smooth dark body."""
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


FIR = dict(dark=('#1f4a2c', '#2f6236'), lit=('#4b7f3e', '#719f4b'), new=('#8cb351', '#b2ca68'), wood='#7a6650', nl=.025)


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


def half_bough(seed, L=2.2, W=.72, px=300, pal=FIR, gap=.118, sub=.044, young=.055, nl=None, wide=.36, comb=.115, below=.45):
    """Half of a fir bough, from above: narrow twigs like feathers, each with its own comb of short shoots, and air between them: the outline is deeply cut."""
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

SIZE = dict(big=(.72, 2.0), under=(.40, 1.12), small=(.40, 1.0), young=(.225, .60), inner=(.18, .45))      # room of one picture (metres at the sharpness of the set), whatever the size of the bough it is used for


class Tree(Green):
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


def stem(b, H, r0, bk, hid, foot, lean=(0, 0), seed=0, n=10, roots=5, root=1.0):
    """Trunk of a conifer: below round, with roots that run into the earth; above, between the boughs, a plain one. → axis, radius at height z"""
    q = np.random.default_rng(seed); ph = q.uniform(0, 6.28, 3); wild = q.uniform(.75, 1.3, n); ax = lambda z: np.array([lean[0] * z / H + .05 * math.sin(z * .55 + ph[0]) * min(1, z / 2), lean[1] * z / H + .05 * math.sin(z * .47 + ph[1]) * min(1, z / 2)]); rad = lambda z: r0 * max(.06, 1 - z / H) ** .85; rows = []
    for z, ridge, dip in ((-.40, 2.9, 1.25), (-.06, 2.05, 1.18), (.12, 1.50, 1.10), (.42, 1.18, 1.03), (1.1, 1.02, .99), (foot + .9, 1.0, 1.0)):
        o = ax(max(0, z)); R = rad(max(0, z)); rows.append([(o[0] + R * k * math.cos(TAU * (i + .5 * ph[2]) / n), o[1] + R * k * math.sin(TAU * (i + .5 * ph[2]) / n), z) for i in range(n) for k in ((1 + (ridge - 1) * root * wild[i]) if i % (n // roots) == 0 else (1 + (dip - 1) * root),)])
    skin(b, rows, bk, True); zs = (foot + .6, foot + (H - foot) * .5, H * .97); skin(b, [[(ax(z)[0] + rad(z) * math.cos(TAU * i / 5), ax(z)[1] + rad(z) * math.sin(TAU * i / 5), z) for i in range(5)] for z in zs], hid, True); return ax, rad


def lifted(m, k=.16):
    """The trunk between the boughs: light that wanders through the crown keeps it brown instead of black."""
    f = m.f; m.f = lambda q: (lambda o: {**o, 'emit': Q.scatter(o['c'], k)})(f(q)); return m


_pics = {}
def pics(kind):
    if kind not in _pics:
        f = dict(big=lambda: ([half_bough(700 + i, wide=(.36, .30, .42, .34, .46)[i % 5]) for i in range(5)], .45), small=lambda: ([half_bough(720 + i, 1.0, .37, 300, gap=.076, sub=.034, comb=.072, young=.045, nl=.021, wide=(.34, .26, .42, .30)[i % 4]) for i in range(4)], .5), fresh=lambda: ([half_bough(740 + i, .62, .235, 460, gap=.066, sub=.026, comb=.052, young=.045, nl=.0205, wide=(.34, .26, .42, .30)[i % 4], below=.7) for i in range(4)], .5))[kind](); _pics[kind] = Q.twigs('bough_' + kind, f[0], soft=f[1], rough=.75, spec=.1)
    return _pics[kind]


def fir(name, seed, H, R, foot=1.5, droop=1.0, dense=1.0, slim=1.0, r0=None, gap0=.62, open_=0.0):
    """Fir of height H with a skirt radius R; foot: bare trunk below the first boughs; open_: share of missing boughs (an old tree)."""
    b = Tree(name, seed); r = b.r; bk = bark_fir(); bk.dens = 1.6; hid = lifted(bark_fir('bark_top')); hid.dens = .4; big, sm = pics('big'), pics('small'); r0 = r0 or .016 * H + .02; ax, rad = stem(b, H, r0, bk, hid, foot, (r.normal(0, .10), r.normal(0, .10)), seed); wd = deadwood('deadtwig', '#8b7c6a', '#5a4c40'); wind = lambda p: .02 + .22 * (max(0., p[2]) / H) ** 1.6 + .05 * min(1., math.hypot(p[0], p[1]) / max(.6, R)); prof = lambda z: R * (max(0., (H - z) / (H - foot)) ** (.74 * slim)) * min(1.0, .72 + .28 * (z - foot) / 1.6); at = lambda z, y, k=.4: np.array([*(ax(z) + np.array([math.cos(math.radians(y)), math.sin(math.radians(y))]) * rad(z) * k), z])
    for i in range(4): stub(b, ax, rad, r.uniform(.8, foot + .5), r.uniform(0, 360), r.uniform(.25, .9), wd, r.uniform(-.25, .1))
    z = foot; yaw = r.uniform(0, 360); wave = r.uniform(0, 6.28, 2)
    while z < H - 1.25:                                                          # whorls of boughs, never quite in one plane
        f = (z - foot) / (H - foot); Rz = prof(z); g = gap0 * (1 - .46 * f) / dense * r.uniform(.85, 1.15); m = 6 if Rz > 1.5 else 5
        for i in range(m):
            if r.random() < open_: continue
            y = yaw + 360 * (i + r.uniform(-.24, .24)) / m; a = math.radians(y); L = Rz * r.uniform(.76, 1.14) * (1 + .10 * math.sin(a * 2 + wave[0]) + .07 * math.sin(z * 1.3 + a + wave[1])) * 1.04; zz = z + r.uniform(-.5, .5) * g; e0, e1, e2 = np.interp(f, (0, .5, 1), (-14, -4, 24)) * droop + r.normal(0, 6), np.interp(f, (0, .5, 1), (-44, -36, -8)) * droop + r.normal(0, 6), np.interp(f, (0, .5, 1), (-8, -14, 14)) + r.normal(0, 9)
            if L > 1.15: b.bough(at(zz, y), y, L * 1.05, np.clip(L * .345, .36, .86), big, 'big', (e0, e1, e2), 3 if L > 2.0 else 2, (12, 34), wind, r.normal(0, 9), .62 if i % 3 else .8, r.normal(0, 16))
            else: b.bough(at(zz, y), y, L * 1.12, max(.26, L * .47), sm, 'small', (e0, e1, e2), 2, (12, 30), wind, r.normal(0, 10), .7 if L > .5 and i % 2 else 0, r.normal(0, 16))
        if z < H * .82:                                                          # inside: short steep boughs around the trunk, in the dark
            for i in range(3 if Rz > 1.2 else 2): y = yaw + 28 + 360 * (i + r.uniform(-.3, .3)) / 3; L = np.clip(Rz * r.uniform(.42, .62), .35, 1.35); q = z + g * r.uniform(.3, .9); b.bough(at(q, y), y, L, L * .50, sm, 'inner', (-28, -58, -66), 1, (8, 20), wind, 0, 0, 0, .1)
        z += g; yaw += 47 + r.uniform(-14, 14)
    crown_(b, ax, H, sm, wind, 'small', yaw); b.extras = dict(kind='tree', trunk=round(r0, 2)); return b


def crown_(b, ax, H, m, wind, group, yaw, k=1.0):
    """The top: whorls of shoots that reach up, each shorter than the one below, and the straight leader."""
    r = b.r
    for d, n, L, el in ((1.12, 5, .62, (12, 16, 30)), (.80, 5, .46, (22, 26, 40)), (.52, 4, .34, (32, 38, 50))):
        for i in range(n): y = yaw + 360 * (i + r.uniform(-.18, .18)) / n; b.bough((*ax(H - d * k), H - d * k), y, L * k * r.uniform(.88, 1.1), L * k * .40, m, group, el, 2 if d > 1 else 1, (10, 22), wind, r.normal(0, 8), 0)
        yaw += 38
    c = [np.array([*ax(z), z]) for z in (H - .56 * k, H - .02)]; q = r.uniform(0, 120)
    for i in range(3): a = math.radians(q + 120 * i); d = np.array([math.cos(a), math.sin(a), 0]); b.half(c, [np.array([0, 0, 1.])] * 2, [d] * 2, .13 * k, m, group, 1, (0, 0), d + (0, 0, .5), wind, taper=.8)


def fir_a(): return fir('fir_a', 11, 15.2, 2.75, 1.7)
def fir_b(): return fir('fir_b', 23, 17.0, 2.25, 2.3, droop=1.25, slim=1.04, gap0=.62, open_=.05)
def fir_c(): return fir('fir_c', 37, 12.4, 2.9, 1.0, gap0=.60)
def fir_d(): return fir('fir_d', 41, 9.4, 1.95, .75, gap0=.52, droop=.8)


def young(name, seed, H, R, gap):
    """Young fir: whorls that reach up, short shoots between them all along the stem, green down to the grass."""
    b = Tree(name, seed); r = b.r; sm = pics('fresh'); bk = bark_fir('bark_young'); bk.dens = .6; wind = lambda p: .03 + .25 * (max(0., p[2]) / H) ** 1.5; r1 = .045 * H / 2; b.tube([(0, 0, -.2), (.01, 0, H * .4), (0, .01, H - .20)], [r1, r1 * .66, .008], bk, 5); z = .16; yaw = r.uniform(0, 360); k = min(1.0, H / 2.2); ax = lambda z: np.array([.01 * min(1, z / H / .4), .0]); wave = r.uniform(0, 6.28)
    while z < H - .92 * k:
        f = z / H; Rz = R * (1 - f) ** .8 + .05; m = 7 if Rz > .55 else 6
        for i in range(m): y = yaw + 360 * (i + r.uniform(-.22, .22)) / m; L = Rz * r.uniform(.84, 1.14) * (1 + .08 * math.sin(math.radians(y) + wave)); b.bough((0, 0, z + r.uniform(-.05, .05)), y, L * 1.06, max(.14, L * .40), sm, 'young', (np.interp(f, (0, 1), (8, 34)) + r.normal(0, 5), np.interp(f, (0, 1), (-14, 18)) + r.normal(0, 6), np.interp(f, (0, 1), (4, 34)) + r.normal(0, 7)), 2, (12, 26), wind, r.normal(0, 13), .7 if i % 2 else 0, r.normal(0, 18))
        for i in range(4): y = yaw + 40 + 360 * (i + r.uniform(-.3, .3)) / 4; b.bough((0, 0, z + gap * r.uniform(.35, .65)), y, max(.26, Rz * r.uniform(.46, .68)), max(.12, Rz * .27), sm, 'young', (30, 20, 30), 1, (14, 22), wind, r.normal(0, 14), 0)
        z += gap * (1 - .35 * f); yaw += 41
    crown_(b, ax, H, sm, wind, 'young', yaw, .82 * k); b.extras = dict(kind='tree'); return b


def fir_young_a(): return young('fir_young_a', 51, 2.9, 1.10, .27)
def fir_young_b(): return young('fir_young_b', 52, 1.4, .68, .19)


TREES = dict(fir_a=fir_a, fir_b=fir_b, fir_c=fir_c, fir_d=fir_d, fir_young_a=fir_young_a, fir_young_b=fir_young_b)
GROUPS = dict(big=26, under=6, small=20, young=14, inner=5, leaf=17, low=6, shade=4)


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


SIZE.update(leaf=(.56, 1.22), low=(.56, 1.22), shade=(.34, .74))


CLUMPS = [((.05, .0, 9.25), 1.10), ((-1.00, .50, 8.35), 1.15), ((1.05, -.25, 8.15), 1.20), ((-.30, -1.20, 7.90), 1.20), ((.30, 1.35, 7.75), 1.20), ((-1.90, -.50, 6.80), 1.28), ((1.95, .70, 6.60), 1.30),
          ((.95, -1.95, 6.30), 1.25), ((-.95, 1.90, 6.40), 1.25), ((-2.30, .75, 5.10), 1.20), ((-1.40, -1.90, 4.95), 1.22), ((2.30, -.80, 4.95), 1.20), ((1.20, 2.05, 4.85), 1.20), ((.10, -.10, 5.80), 1.45)]      # beech: (place, radius); the last one fills the middle


def beech():
    """Beech, 10.5 m: a smooth grey trunk that forks into three, limbs that rise into a dozen round clumps of leaves."""
    b = Tree('beech', 61); r = b.r; bk = Q.bark('bark_beech', '#b3ab9c', '#7f776a', 0., spots=.6); bk.dens = 1.5; tw = Q.bark('bark_beech_top', '#a39a8a', '#6f675b', 0., spots=.4); tw.dens = .8; m_ = Q.twigs('spray_beech', [half_spray(610 + i) for i in range(4)], soft=.62, rough=.6, spec=.15); lo = Q.twigs('spray_beech_low', [half_spray(620 + i, cols=BEECH_LOW) for i in range(3)], soft=.62, rough=.6, spec=.12); H = 10.5; wind = lambda p: .06 + .22 * max(0., p[2] - 2.5) / 8
    ph = r.uniform(0, 6.28); n = 10; ax = lambda z: np.array([.10 * math.sin(z * .5 + ph) - .10 * math.sin(ph), .08 * math.sin(z * .42)]); wild = r.uniform(.8, 1.25, n); rows = []
    for z, R, ridge in ((-.40, .42, 1.55), (-.05, .34, 1.42), (.14, .272, 1.22), (.50, .232, 1.08), (1.5, .205, 1.0), (2.9, .19, 1.0), (3.5, .185, 1.05)): o = ax(max(0, z)); rows.append([(o[0] + R * (1 + (ridge - 1) * wild[i] * (i % 2 == 0)) * math.cos(TAU * i / n), o[1] + R * (1 + (ridge - 1) * wild[i] * (i % 2 == 0)) * math.sin(TAU * i / n), z) for i in range(n)])
    skin(b, rows, bk, True); top = np.array([*ax(3.4), 3.4])
    for yaw, e, R in ((25, (.55, .35, 9.3), .13), (150, (-.95, .30, 8.6), .115), (265, (.05, -1.05, 8.2), .10)): e = np.array(e); limb(b, [top - (0, 0, .25), top + (e - top) * (.55, .55, .28), top + (e - top) * (.9, .9, .62), e], R, .028, tw, 5, 2)
    # the crown: round clumps of many sizes with air between them. Each is a dome of sprays that leave its middle in all directions and bend over it like shingles, so it has a lit top, a dark
    # underside and a broken round outline; what would end inside another clump is left out
    mid = np.array([.05, 0, 6.3]); flat = np.array([1, 1, .88])
    for j, (c, R) in enumerate(CLUMPS):
        c = np.array(c); o = (c - mid) * (1, 1, .8); o = o / max(1.2, np.linalg.norm(o)); n = int(round(20.6 * R ** 1.6)); ph = r.uniform(0, TAU)
        for i in range(n):
            t = 1 - (i + .5) / n * 1.64; a = ph + i * 2.39996 + r.normal(0, .14); d = np.array([math.sqrt(1 - t * t) * math.cos(a), math.sqrt(1 - t * t) * math.sin(a), t]); tip = c + d * R * flat
            if d @ o < -.42 or any(np.linalg.norm((tip - q) / flat) < .74 * Q_ for k, (q, Q_) in enumerate(CLUMPS) if k != j): continue
            e = math.degrees(math.asin(t)); L = r.uniform(.80, 1.05); g = d * .75 + o * .45; m, group = (lo, 'low') if t + .25 * o[2] < r.uniform(-.22, .10) else (m_, 'leaf'); e2 = e - 15 + r.normal(0, 9); b.bough(c + d * R * r.uniform(.98, 1.12) * flat - np.array([math.cos(a) * math.cos(math.radians(e2)), math.sin(a) * math.cos(math.radians(e2)), math.sin(math.radians(e2))]) * L * .86 + r.normal(0, .07, 3), math.degrees(a) + r.normal(0, 24), L, L * r.uniform(.50, .58), m, group, (e2, e2, e2), 1, (10, 30), wind, r.normal(0, 36), .85 * (i % 2), 0, out=g / np.linalg.norm(g))
        for i in range(2 if j < len(CLUMPS) - 2 else 1): a = ph + 2.1 + i * math.pi + r.normal(0, .4); b.bough(c - (math.cos(a) * R * .35, math.sin(a) * R * .35, .12 * R), math.degrees(a), R * .85, R * .46, m_, 'shade', (10, 0, -12), 1, (4, 14), wind, r.normal(0, 30), 0, 0)
    for k, z0 in ((9, 2.95), (10, 2.75), (11, 3.05), (12, 3.15), (5, 3.4)):      # limbs into the lowest clumps
        p = np.array([*ax(z0), z0]); e = np.array(CLUMPS[k][0]) - (0, 0, .25); limb(b, [p, p + (e - p) * (.42, .42, .62), e], .06, .014, tw, 4, 2)
    b.extras = dict(kind='tree', trunk=.21); return b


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
