"""Rider generator A, part 15: what is printed on the clothes and sewn into them. Every function gets a `Ctx` with garment
coordinates per texel and returns paint layers, a height field in metres (seams, stitches, ribs, weave) and roughness."""
import math
import numpy as np
from rider_a_art import *
from rider_a_sdf import step, bump, ev
from rider_a_body import fold

TAU = 2 * math.pi


def limb(sw, P, up, s0=0.0):
    """Coordinates on a limb: arc length from the joint, and signed distance round it from the outward line towards `up` (metres), plus radius."""
    d, s, u, w = sw.local(fold(P)); x = np.clip(s / (sw.s[1] - sw.s[0]), 0, len(sw.C) - 1.001); i = x.astype(int); f = (x - i)[:, None]; L = lambda A: A[i] * (1 - f) + A[i + 1] * f
    T, U, W = L(sw.T), L(sw.U), L(sw.W); q = u[:, None] * U + w[:, None] * W; o = np.array([0, 1, 0]) - T * T[:, 1:2]; o /= np.linalg.norm(o, axis=1, keepdims=True); t = np.asarray(up, float) - T * (T @ np.asarray(up, float))[:, None]; t -= o * np.einsum('ij,ij->i', t, o)[:, None]; t /= np.linalg.norm(t, axis=1, keepdims=True)
    a = np.arctan2(np.einsum('ij,ij->i', q, t), np.einsum('ij,ij->i', q, o)); r = np.sqrt(u * u + w * w); return s - s0, a, r


class Ctx:
    """b: body, P: rest position in the smooth cut, part: name per texel, i / j: row and column in the template, sg: +1 left / -1 right."""
    def __init__(self, b, at, P, part, i, j, name='', number='07'):
        self.b, self.at, self.P, self.part, self.i, self.j, self.name, self.number = b, at, P, part, i, j, name, number; self.px = at.px; self.n = len(P); self.u, self.v = (at.col + .5) * at.px, (at.row + .5) * at.px; self.sg = np.where(P[:, 1] >= 0, 1.0, -1.0); s = self.s = b.s
        self.x, self.y = P[:, 0] / s, P[:, 1] / s; self.z = (P[:, 2] - b.h[2]) / s
    def is_(self, *names): m = np.zeros(self.n, bool); [np.logical_or(m, np.char.startswith(self.part.astype(str), k), out=m) for k in names]; return m


# ---- sewing ------------------------------------------------------------------------------------------------------------------
def seam(d, along, w=.0011, depth=.00045, off=.0032, stitch=.0030, row=1, both=True):
    """Height of a seam at distance d (m): a groove with puckered edges and a row of stitches beside it."""
    a = np.abs(d); h = -depth * np.exp(-(d / w) ** 2) + depth * .55 * np.exp(-((a - w * 2.0) / (w * 1.5)) ** 2)
    for k in range(row):
        q = (a if both else d) - off - k * .0030; t = np.abs(((along / stitch + .5 * k) % 1) - .5) * 2; h = h + .00030 * np.exp(-(q / .00062) ** 2) * step(.92, .55, t) - .00012 * np.exp(-(q / .0014) ** 2)
    return h


def piping(d, r=.0011): return np.sqrt(np.maximum(r * r - np.minimum(np.abs(d), r) ** 2, 0)) * .55
def ribs(x, period, depth): return depth * (.5 + .5 * np.cos(TAU * x / period))
def dimples(x, y, p, r, depth):
    """Knitted air mesh: a hexagonal grid of small holes."""
    v = y / (p * .866); j = np.floor(v); best = np.full(len(x), 9., np.float32)
    for k in (0, 1): jj = j + k; xx = x / p - .5 * (jj % 2); d = np.hypot((xx - np.round(xx)) * p, (v - jj) * p * .866); best = np.minimum(best, d)
    return -depth * step(r * 1.45, r * .55, best), best


def wrinkle(u, v, per, seed=0, bend=.6, sharp=1.6):
    """Soft fold ridges 0..1 that run along v and repeat every `per` metres of u, wandering and forking a little."""
    g = np.random.default_rng(seed); a = g.uniform(0, TAU, 6); p = u / per + bend * (np.sin(v / per * .55 + a[0]) + .6 * np.sin(v / per * 1.15 + u / per * .7 + a[1])) + .25 * np.sin(v / per * 2.3 + a[2]); m = .5 + .5 * np.sin(u / per * 1.35 + v / per * .8 + a[3]); return (.5 + .5 * np.cos(math.pi * 2 * p * .5)) ** sharp * (.35 + .65 * m)


def race_jersey(c):
    """Tilted sash across chest and back, dark yoke, number and name on the back, wordmark on the chest, forearm mark."""
    b, s, n, px = c.b, c.s, c.n, c.px; L = Layers(n); aa = px * 2.0; x, y, z = c.x * s, c.y * s, c.z * s; body = c.is_('front', 'back'); front = c.is_('front'); back = c.is_('back'); col = c.is_('collar'); slv = c.is_('sleeve'); h = np.zeros(n); rough = np.full(n, .80)
    tilt = .40; zb = (.318 + tilt * (y / s) - .10 * (x / s)) * s; dl = (z - zb) / math.sqrt(1 + tilt * tilt)                                                     # distance above the sash line, continuous round the body
    L.put(1, body * cov(-dl, aa)); L.put(2, body * band(dl, -.034, -.0035, aa)); L.put(3, body * band(dl, -.0455, -.0395, aa)); L.put(1, body * band(dl, -.052, -.0485, aa))
    # flank panel: dark mesh from the armpit down, narrowing to the waist
    ay = np.abs(y); f = x - (-.030 - .02 * (z / s)) * s; wd = (.020 + .055 * np.clip(z / s / .33, 0, 1) ** 1.5) * s; side = body & (ay > .085 * s); L.put(1, side * cov(np.abs(f) - wd, aa) * band(dl, -9, -.055, aa)); mesh_ = side * cov(np.abs(f) - wd + .003, .002) * (dl < -.055)
    # sleeves: the yoke runs on over the shoulder and ends in the same slash
    sa, an, ra = limb(b.arm, c.P, (0, 0, 1), .10 * np.linalg.norm(b.J['foreArmL'] - b.J['upperArmL'])); L1 = np.linalg.norm(b.J['foreArmL'] - b.J['upperArmL']); L2 = np.linalg.norm(b.J['handL'] - b.J['foreArmL']); av = an * np.clip(ra, .02, .07); cut = sa - (.150 + .045 * np.sin(an) + .03 * np.cos(an)) * s; dk = slv
    L.put(1, dk * cov(cut, aa)); L.put(2, dk * band(cut, .0045, .030, aa)); L.put(3, dk * band(cut, .0355, .0415, aa)); L.put(1, dk * band(cut, .0445, .048, aa))
    end = L1 + L2 - sa; cu = end - (.074 + .022 * np.sin(an)) * s; L.put(1, dk * cov(cu, aa)); L.put(2, dk * band(cu, .0035, .0085, aa))
    w = text('KEÇİ'); H = .034 * s; a0 = L1 + .040 * s; xs = np.where(c.sg < 0, sa - a0, a0 + w.width * H - sa) / H; v = av + .004; L.put(2, dk * cov(w.sdf(xs, v / H + .5) * H, aa))
    # chest: wordmark parallel to the sash, high enough to be seen from above
    th = math.atan(tilt); q = (y * math.cos(th) + (z - .432 * s) * math.sin(th)); r = -y * math.sin(th) + (z - .432 * s) * math.cos(th); w = text('DİK İNİŞ'); H = .044 * s; L.put(2, front * cov(w.sdf(q / H + w.width / 2, r / H + .5) * H, aa))
    # back: number with outline, name above
    w = text(c.number, slant=.12); H = .150 * s; d = w.sdf(-y / H + w.width / 2, (z - .175 * s) / H) * H; L.put(1, back * cov(d - .0085, aa)); L.put(2, back * cov(d, aa)); L.put(3, back * band(d, -.0062, -.0042, aa))
    if c.name: w = text(c.name.upper()); H = .030 * s; L.put(2, back * cov(w.sdf(-y / H + w.width / 2, (z - .425 * s) / H) * H, aa))
    g = goat(); H = .040 * s; L.put(2, back * cov(g.sdf(y / H, (z - .075 * s) / H) * H, aa))
    L.put(0, col * 1.0); L.put(2, (col | body) * cov(np.abs(c.i - c.itop) * .0085 - .0016, aa)); ink = L.w[:, 2] + L.w[:, 3]
    # ---- sewing ----
    dj = np.abs(c.j - 15); dist = dj * .0155 * s; h += body * seam(dist, z + x, row=1) * (dj < 2)
    i_hem = c.i * .0175 * s; h += body * (seam(i_hem - .019, x + y, w=.0009, depth=.00035, row=2, both=False)) * (c.i < 4)
    k = c.i; h += slv * seam(k * .0135 * s, c.j * .012, row=2) * (k < 3); kc = end - .0 ; cb = c.b_cuff
    h += slv * (step(cb + .001, cb - .001, end) * ribs(c.j, 26 / 72, .00055) + seam(end - cb, c.j * .009, row=1)); h += slv * seam((np.abs(((c.j - c.jseam + 13) % 26) - 13)) * .010, sa, row=0)
    h += col * ribs(c.j, 30 / 78, .0005) * step(0.02, .3, c.i - c.itop) + (col | body) * seam((c.i - c.itop) * .0075 * s, c.j * .008, row=1, both=False) * (np.abs(c.i - c.itop) < 1.5) * 1.0
    # wrinkles the simulation is too coarse for: across the small of the back, behind the armpits, round the elbow
    lo = step(.20, .10, z / s) * step(-.02, .04, z / s); h += back * (.0020 * lo * wrinkle(z + .25 * np.abs(y), y, .030 * s, 4) + .0014 * step(.06, .13, np.abs(y) / s) * step(.44, .36, z / s) * step(.16, .24, z / s) * wrinkle(z * .8 + np.abs(y) * .9, y, .026 * s, 5)); te = sa - L1; h += slv * (.0022 * np.exp(-(te / (.050 * s)) ** 2) * wrinkle(sa, av, .021 * s, 6) + .0012 * step(.05 * s, .09 * s, te) * wrinkle(sa + .5 * av, av, .026 * s, 7))
    _, _, qu, qw = b.arm.local(fold(c.P)); ph = np.arctan2(qw, -qu); pad = np.maximum(np.abs(te + .004 * s) / (.052 * s), np.abs(ph) / .95); pe = (pad - 1) * .045 * s; pa = slv * step(.0006, -.0006, pe); h += pa * (.0007 + .0007 * np.clip(np.cos(TAU * te / .0105), -.4, .6)) + slv * seam(pe + .001, sa + av, row=1, both=False) * (np.abs(pe) < .008)                    # quilted elbow patch
    dk_ = body * step(.004, .012, dl) + slv * step(-.004, -.012, cut); mm = np.clip(mesh_ + dk_ * (1 - ink), 0, 1); u, vv = c.u, c.v; dm, _ = dimples(u, vv, .0058, .0013, .00042)
    fine = .00005 * np.sin(TAU * (u + vv) / .0027) * np.sin(TAU * (u - vv) / .0027); h += dm * mm + fine * (1 - mm) * (1 - .7 * ink) + .00010 * np.clip(ink, 0, 1)
    rough = .84 - .26 * np.clip(ink, 0, 1); return L, h, rough


def race_pants(c):
    b, s, n, px = c.b, c.s, c.n, c.px; L = Layers(n); aa = px * 2.0; J = b.J; L1 = np.linalg.norm(J['shinL'] - J['thighL']); L2 = np.linalg.norm(J['footL'] - J['shinL']); sl, an, ra = limb(b.leg, c.P, (1, 0, 0), .02 * L1); leg = c.is_('leg'); hip = ~leg; av = an * np.clip(ra, .035, .10); v = av / s; t = sl / s; z = c.z * s
    L.w[:] = 0; L.w[:, 1] = 1                                                                      # dark base
    # outer thigh: long slash that starts at the hip, runs forward over the thigh and ends in front above the knee
    P = lambda *p: np.array(p, float); from_ = lambda poly, x=t, y=v: __import__('rider_a_native').poly(x, y, chaikin2(poly)) * s
    out = np.abs(an) < 2.3; A = from_(P((-.10, -.075), (.050, -.066), (.300, .012), (.352, .060), (.330, .100), (.250, .078), (.060, .030), (-.10, .010))); L.put(0, out * cov(A, aa)); L.put(2, out * band(A, .0035, .0085, aa)); L.put(3, out * band(A, .0125, .0145, aa) * (v < 0))
    # shin: a second blade, from behind the knee to the front of the ankle
    B = from_(P((.500, -.050), (.560, -.058), (.800, .000), (.850, .030), (.800, .040), (.600, .012), (.510, -.020))); L.put(0, out * cov(B, aa)); L.put(2, out * band(B, .003, .007, aa))
    L.put(3, out * cov(from_(P((.470, -.045), (.486, -.047), (.520, .030), (.505, .034))), aa))
    w = text('KEÇİ'); H = .050 * s; a0 = .166 * s; th = .33; xs = np.where(c.sg < 0, sl - a0, a0 + w.width * H - sl); xc = sl - a0 - w.width * H / 2; yy = av - .004 - xc * th; L.put(2, out * leg_or(hip, leg) * cov(w.sdf(xs / H, yy / H + .5) * H, aa))
    # what the camera behind sees: yoke with the crew name, piping down the back of the thigh, a blade and rings on the calf
    y_ = c.y * s; yk = z / s - (-.012 - .20 * np.abs(c.y)); L.put(0, c.is_('back') * cov(-yk * s, aa)); L.put(2, c.is_('back') * band(yk, -.0055, -.0015, aa / s))
    w = text('KEÇİ'); H = .034 * s; L.put(2, c.is_('back') * cov(w.sdf(-y_ / H + w.width / 2, (z - .010 * s) / H) * H, aa))
    iv = (an + 1.5 * math.pi) % TAU - math.pi; bv = iv * np.clip(ra, .03, .10) / s; tk_ = (sl - L1) / s; C_ = from_(P((.085, -.034), (.150, -.046), (.270, -.030), (.352, .000), (.270, .030), (.150, .046), (.085, .034), (.110, .000)), tk_, bv); cf = leg * (tk_ > .05); L.put(0, cf * cov(C_, aa)); L.put(2, cf * band(C_, .0030, .0080, aa)); L.put(3, cf * band(C_, .0120, .0142, aa)); L.put(3, cf * cov(C_ + .0165, aa) * band(np.mod(tk_ + .22 * np.abs(bv), .024), .0035, .0125, aa / s))
    ink = L.w[:, 2] + L.w[:, 3]; h = np.zeros(n)
    # ---- sewing ----
    kn = sl - L1; fr = np.cos(an - math.pi / 2)                                                      # 1 at the front of the leg, -1 behind
    pan = step(.30, .55, fr); r1 = pan * (step(-.105, -.098, kn) * step(-.045, -.052, kn) + step(.066, .073, kn) * step(.112, .105, kn)); rb = step(-.25, -.5, fr) * step(-.062, -.055, kn) * step(.062, .055, kn); rr = np.clip(r1 + rb, 0, 1)
    h += rr * ribs(kn + .010 * (1 - fr), .0088, .0009); edge = lambda q: seam(q, av, row=1)
    for e in (-.103, -.047, .068, .110): h += leg * pan * edge(kn - e)
    from rider_a_native import poly
    f_ = b.leg_front; t_ = J['shinL'] - J['thighL']; q_ = J['footL'] - J['shinL']; up_ = t_ / np.linalg.norm(t_) + q_ / np.linalg.norm(q_); up_ -= f_ * (up_ @ f_); up_ /= np.linalg.norm(up_); q = fold(c.P) - J['shinL']                              # knee cup: a shield drawn in the plane across the knee
    cap = poly(q @ np.cross(f_, up_) / s, q @ up_ / s, chaikin2(np.array([(-.030, -.078), (.030, -.078), (.054, -.048), (.054, .018), (.036, .072), (.016, .094), (-.016, .094), (-.036, .072), (-.054, .018), (-.054, -.048)]))) * s; on = leg & (q @ f_ > -.01); h += on * (seam(cap, sl + av, row=2) + .0009 * step(.0004, -.0030, cap) + .0006 * step(-.012, -.0135, cap))
    h += leg * seam((an) * np.clip(ra, .03, .1) + .040 * s, sl, row=1) * (np.abs(an) < 1.5) * step(L1 - .13, L1 - .15, sl) + leg * seam((np.abs(np.abs(an) - math.pi)) * np.clip(ra, .03, .1), sl, row=1)
    end = L1 + L2 - .012 * s - sl; cb = c.b_cuff; h += leg * (step(cb + .001, cb - .001, end) * ribs(c.j, 36 / 84, .0005) + seam(end - cb, c.j * .007, row=2, both=False)); h += seam(np.abs(A), sl + av, w=.0008, depth=.00025, row=0) * out
    te = sl - L1; h += leg * (.0024 * np.exp(-((te + .004 * s) / (.060 * s)) ** 2) * step(.3, -.4, fr) * wrinkle(sl, av, .022 * s, 11) + .0021 * step(.20 * s, .32 * s, te) * wrinkle(sl + .35 * av, av, .024 * s, 12) + .0013 * step(.12 * s, .03 * s, sl) * step(.2, -.4, fr) * wrinkle(sl * .8 + av * .6, av, .030 * s, 13)); h += c.is_('back') * seam(yk * s, y_, row=2) * (np.abs(yk) < .02)
    u, vv = c.u, c.v; tw = .00006 * np.sin(TAU * (u + vv) / .0030); h += tw * (1 - rr) * (1 - .8 * ink) + .0001 * np.clip(ink, 0, 1); q = out * cov(A + .004, .002) * (1 - ink); dm, _ = dimples(u, vv, .0062, .0013, .0004); h += dm * q * step(.02, .06, sl)
    return L, h, .80 - .22 * np.clip(ink, 0, 1) + .06 * rr


def leg_or(a, b): return np.ones(len(a))
def chaikin2(p):
    from rider_a_sdf import chaikin
    return chaikin(chaikin(p, 1), 1)


def race_gloves(H, at, P, part, X, dig, sf, side_back):
    """P: position in the open hand (hand space, metres), dig: 0-3 fingers, 4 thumb, 5 palm; sf: length along the digit; side_back: 1 on the back of the hand.
    Returns layers, height, roughness."""
    n = len(P); L = Layers(n); aa = at.px * 2.0; x, y, z = P.T; L.w[:] = 0; L.w[:, 1] = 1; bk = side_back > .5; h = np.zeros(n); rough = np.full(n, .82); palm = dig == 5
    # back of the hand: coloured wedge from the wrist to the knuckles, white line, goat
    from rider_a_native import poly
    A = poly(x, y, chaikin2(np.array([(-.004, -.024), (.030, -.030), (.074, -.040), (.090, -.030), (.080, -.006), (.082, .016), (.070, .038), (.030, .030), (-.004, .022)]))); L.put(0, palm * bk * cov(A, aa)); L.put(2, palm * bk * band(A, .0022, .0046, aa))
    g = goat(); H_ = .030; L.put(2, palm * bk * cov(g.sdf((y - .001) / H_, (x - .036) / H_) * H_, aa)); h += palm * bk * seam(A, x * 1.3 + y, row=1, both=False)
    # knuckle guard: four raised rubber lozenges, plus bars on the first two phalanges
    for f, (b, Ls, R, sp) in enumerate(H.FING):
        c = math.radians(sp); own = bk & ((dig == f) | palm); d = np.array([math.cos(c), math.sin(c)]); q = np.stack([x - b[0], y - b[1]], 1); u = q @ d; v = q @ np.array([-d[1], d[0]])
        k = np.maximum(np.abs(u + .001) - .0105, 0) ** 1.0 + np.abs(v) * 1.0 + .35 * np.abs(u + .001) - .0098; h += own * .0016 * step(.0008, -.0012, k); L.put(3 if f == 1 else 1, own * cov(k + .0012, aa) * 0); rough = np.where(own & (k < 0), .45, rough); L.put(2, own * band(k, -.0030, -.0018, aa))
        on = (dig == f) & bk
        for s0, l_, w_ in ((Ls[0] * .54, .0085, .0068), (Ls[0] + Ls[1] * .50, .0055, .0060)):
            for t_ in (-.0042, 0, .0042): k = np.maximum(np.abs(sf - s0 - t_ + .16 * np.abs(v)) - .0012, np.abs(v) - w_); h += on * .0009 * step(.0005, -.0006, k)
            L.put(0, on * cov(np.maximum(np.abs(sf - s0 + .16 * np.abs(v)) - .0064, np.abs(v) - w_ - .0004), aa) if s0 < Ls[0] else 0 * x)
        cr = (dig == f) & ~bk                                                                       # creases inside the finger joints, grippy tips
        for j_, dep in ((Ls[0], .0011), (Ls[0] + Ls[1], .0009)): h -= cr * dep * (np.exp(-((sf - j_ + .0016) / .0009) ** 2) + .7 * np.exp(-((sf - j_ - .0022) / .0009) ** 2))
        h += (dig == f) * (sf > Ls[0] + Ls[1] + .008) * ~bk * .0003 * np.sin(TAU * (sf + v) / .0021) * np.sin(TAU * (sf - v) / .0021)
    # palm: silicone chevrons, perforation
    pf = palm & ~bk; dm, _ = dimples(x, y, .0052, .0011, .0004); h += (pf | ((dig < 5) & ~bk)) * dm * .8; ch = np.abs(((x - .6 * np.abs(y - .004)) / .0085) % 1 - .5) - .24; h += pf * .0005 * step(.06, -.06, ch) * step(.018, .026, x) * step(.085, .078, x); 
    # cuff: elastic with a pull tab
    h += (x < -.004) * ribs(np.arctan2(y, z) * .028, .0031, .0005) * step(-.004, -.007, x) + seam(x + .0045, y + z, row=1); tab = np.maximum(np.abs(x + .016) - .0095, np.abs(y - .002) - .0125) ; L.put(3, bk * cov(tab, aa)); h += bk * (.0009 * step(.0006, -.0006, tab) + seam(tab + .0022, x + y, w=.0004, depth=.0001, off=0, row=1)); w = text('07'); L.put(1, bk * cov(w.sdf((y - .002) / .0115 + w.width / 2, (x + .016) / .0115 + .5) * .0115, aa))
    ink = L.w[:, 2] + L.w[:, 3]; h += .00005 * np.sin(TAU * (x + y) / .0022) * np.sin(TAU * (x - y) / .0022) * (1 - ink); return L, h, np.where(ink > .5, .5, rough)


# ---- hard gear: G is a rider_a_gear.Gear, H the shape object it was made from. Returns layers, height, roughness(, metalness) --------
def race_fullface(H, G, number='07'):
    from rider_a_native import poly
    P, at = G.P, G.at; n = len(P); L = Layers(n); aa = at.px * 2.0; x, y, z = P.T; ay = np.abs(y); h = np.zeros(n); shell, peak = G.on('shell'), G.on('peak'); out = H.volume(P) - H.relief(P)
    skin = shell; w = poly(x, z, H.WING); j = poly(x, z, H.JAW); side = ay > .045; port = poly(x, z, H.PORT)
    # wing: dark, white pinstripe inside, yellow hairline outside
    L.put(1, skin * (ay > .028) * cov(w, aa)); L.put(2, skin * (ay > .028) * band(w, -.0052, -.0024, aa)); L.put(3, skin * (ay > .028) * band(w, .0030, .0044, aa))
    # cranium: broad centre stripe over the ridge with thin companions, running over the ends of the wings
    top = skin & (z > np.where(x < 0, .0405, .0465)); r = ay - (.0245 - .045 * np.clip(x, 0, .2) + .05 * np.clip(-x - .02, 0, .14)); L.put(0, top * cov(r - .0128, aa)); L.put(1, top * cov(r, aa)); L.put(2, top * band(r, .0030, .0068, aa)); L.put(3, top * band(r, .0092, .0106, aa))
    # jaw blade on the sides, dark centre block on the chin
    tr = ay - (.042 + .22 * np.maximum(-.050 - z, 0)); front = skin & (x > .09) & (z < 0); jw = skin & ~(front & (tr < .0052)); L.put(1, jw * cov(j, aa)); L.put(2, jw * band(j, -.0062, -.0030, aa)); L.put(3, jw * band(j, .0026, .0040, aa))
    L.put(1, front * cov(tr, aa)); L.put(2, front * band(tr, .0016, .0044, aa) * (z < -.050)); L.put(1, skin * cov(port - .0085, aa))                 # … and the lip round the eye port
    # lettering: wing front (reads forwards on both sides), number between the rear vents, crew name on the jaw
    sg = np.where(y < 0, 1.0, -1.0); t = text('KEÇİ'); H_ = .0205; cx = .002; L.put(2, skin * side * cov(t.sdf(sg * (x - cx) / H_ + t.width / 2, (z - .0765 + .05 * (x - cx)) / H_ + .5) * H_, aa))
    t = text(number, slant=.12); H_ = .0215; L.put(2, skin * (x < 0) * cov(t.sdf(-y / H_ + t.width / 2, (z + .0500) / H_) * H_, aa) * (ay < .03))
    t = text('DİK İNİŞ'); H_ = .0125; L.put(2, skin * (x > .02) * side * cov(t.sdf(sg * (x - .086) / H_ + t.width / 2, (z + .1035 + .02 * (x - .086)) / H_ + .5) * H_, aa))
    # peak: centre panel that widens towards the tip, stripes, dark underside and edges
    zc = H.peak_height(x, ay); up = peak; r = ay - (.0135 - .035 * (x - .10)); pw = np.interp(x, H.PW[:7, 0], H.PW[:7, 1]); e = -poly(x, y, H.PEAK)
    b_ = r - .0035 - .20 * np.maximum(x - .135, 0); L.put(1, up * cov(b_, aa)); L.put(2, up * band(b_, .0022, .0056, aa)); L.put(1, up * cov(e - .0042, aa)); L.put(2, up * band(e, .0058, .0080, aa) * (x > .15))
    L.put(0, front * band(poly(y, z, H.MOUTH), .0036, .0056, aa))                                                                                  # thin frame around the mouth vent
    L.put(1, G.on('liner', 'wells', 'trim', 'under', 'screw') * 1.0)
    ink = np.clip(L.w[:, 2] + L.w[:, 3], 0, 1); dark = L.w[:, 1]; q = np.where(peak, x, np.arctan2(y, x) * .12); v = np.where(peak, y, z); tw = ((np.floor((q + v) / .0032) + np.floor((q - v) / .0032)) % 2)                                   # carbon twill under the lacquer of the dark panels
    rough = np.where(skin | up, .24 + .10 * tw * dark, .55); rough = np.where(G.on('liner'), .97, rough); rough = np.where(G.on('wells', 'trim'), .8, rough); rough = np.where(G.on('screw'), .38, rough)
    h += (skin | up) * dark * .000035 * np.sin(TAU * (q + v) / .0032) * np.sin(TAU * (q - v) / .0032); lin = G.on('liner'); dm, _ = dimples(np.arctan2(y, x) * .1, z, .0062, .0014, .0007); h += lin * dm
    return L, h, rough, G.on('screw') * .85


def race_goggles(g, G, strap_len, crew='DİK İNİŞ'):
    """Strap coordinates: metres along the strap from the left buckle round the back to the right one, and -1..1 across."""
    P, at = G.P, G.at; n = len(P); L = Layers(n); aa = at.px * 2.0; h = np.zeros(n); fr, st, bk = G.on('frame'), G.on('strap'), G.on('buckle'); a, z, q = g.wrap(P); aa_ = np.abs(a); from rider_a_native import poly
    D = poly(a, z, g.LENS); L.put(2, fr * 1.0); L.put(1, fr * cov(q + .0068, .0008)); L.put(1, fr * cov(.0815 - aa_, aa)); L.put(3, fr * band(aa_, .0790, .0802, aa)); L.put(1, fr * cov(D - .0012, aa)); L.put(0, fr * band(aa_, .0560, .0660, aa) * (D > .0025) * (q > -.0068)); L.put(1, G.on('foam', 'buckle') * 1.0); L.put(0, bk * cov(np.hypot((aa_ - .0985) / .0080, (z - .008) / .0200) - .62, .10))
    dm, _ = dimples(a, z, .0046, .0010, .0003); h += G.on('foam') * dm; rough = np.where(fr, .42, .95)
    c = G.coord('strap', n); s, v = c[:, 0], c[:, 1]; w = .0205; e = (1 - np.abs(v)) * w; L.put(1, st * 1.0); L.put(0, st * cov(.0044 - e, aa) * cov(e - .0078, aa) * 1); L.put(2, st * band(e, .0088, .0098, aa))
    k = s + v * w * .55; per = .0135; f = np.abs(((k / per) % 1) - .5) * per; txt = np.zeros(n)
    for p, word, H_ in ((.245, crew, .0135), (.5, 'KEÇİ', .0165), (.755, crew, .0135)): t = text(word); u = (s - p * strap_len) / H_ + t.width / 2; txt = np.maximum(txt, cov(t.sdf(u, v * w / H_ + .5) * H_, aa)); gap = np.abs(s - p * strap_len) - t.width * H_ / 2 - .006; f = np.where(gap < .0, 1, f)
    L.put(0, st * cov(f - .0022, aa) * cov(.0112 - e, aa)); L.put(2, st * txt)
    h += st * (.00016 * np.sin(TAU * v * w / .0017) * (1 - txt) + .0002 * txt - .0004 * np.exp(-((e - .0016) / .0008) ** 2) + .0002 * step(.92, .5, np.abs((s / .0030) % 1 - .5) * 2) * np.exp(-((e - .0030) / .0006) ** 2)); rough = np.where(st, .86 - .3 * txt, rough); return L, h, rough


def race_shoes(S, G):
    from rider_a_native import poly
    P, at = G.P, G.at; n = len(P); L = Layers(n); aa = at.px * 2.0; x, y, z = P.T; h = np.zeros(n); L.w[:] = 0; L.w[:, 1] = 1; ay = np.abs(y); tong = G.on('tongue'); lace = ~tong & (ev(S.laces, P) - ev(S.outer, P) < -.0002); up = ~lace & ~tong
    pan = poly(x, z, chaikin2(np.array([(.084, .034), (.120, .060), (.158, .080), (.178, .076), (.152, .056), (.146, .034)]))); sd = ay > .018; L.put(0, up * sd * cov(pan, aa)); L.put(2, up * sd * band(pan, -.0040, -.0016, aa))
    p2 = poly(x, z, chaikin2(np.array([(.060, .034), (.090, .058), (.118, .078), (.124, .074), (.100, .056), (.076, .034)]))); L.put(2, up * sd * cov(p2, aa)); toe = x - (.232 + 5.5 * y * y); heel = (.050 - x) + .35 * (z - .05); L.put(0, up * cov(-heel, aa) * band(z, 0, .089, aa)); L.put(2, up * band(heel, .0012, .0034, aa) * band(z, 0, .089, aa)); L.put(3, up * band(toe, .0016, .0032, aa) * (z > .034))
    g = goat(); H_ = .017; L.put(2, tong * (x < .13) * cov(g.sdf((y - .002) / H_, (z - .138) / H_) * H_, aa)); L.put(0, tong * 1.0 * cov(np.abs(y - .002) - .019, aa) * 0); L.put(2, lace * 1.0)
    for d in (toe, -heel, pan): h += up * seam(d + .0022, y + z + x, w=.0006, depth=.0002, off=0, stitch=.0024, row=1)
    dm, _ = dimples(x, np.where(np.abs(G.Nh[:, 2]) > .6, y, z), .0050, .0011, .00045); vent = up & (toe < -.004) & (x > .182) & (z > .040); h += vent * dm + lace * .00022 * np.sin(TAU * (y + (x + z) * .6) / .0022); L.put(1, 0 * x)
    ink = L.w[:, 2] + L.w[:, 0]; h += (up | tong) * .00005 * np.sin(TAU * (x + z) / .0021) * np.sin(TAU * (y - z) / .0021); return L, h, np.where(lace, .9, np.where(ink > .5, .55, np.where(toe > 0, .5, .72)))
